"""Assess proposed moments before rendering and keep the review on disk."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

from clip_selection import trim_to_best
from jsonfile import write_json_atomic
import review_transcript


PLAN_FILE = ".clip-review.json"
STATUS = "review"
MAX_CANDIDATES = 15
MAX_REVIEW_CLIPS = MAX_CANDIDATES + 5
RATINGS = ("hook", "visual_action", "reaction", "clarity", "payoff")
MAX_PARTS = 6  # parts of a watched moment shown to the check, longest first


def text(value, limit):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _valid_span(item, duration):
    if not isinstance(item, dict):
        return False
    start, end = item.get("start"), item.get("end")
    return (type(start) in (int, float) and type(end) in (int, float)
            and 0 <= start < end <= duration)


def read(directory):
    try:
        with open(os.path.join(directory, PLAN_FILE)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    source, duration, shorts = (data.get(key) for key in ("source_video", "source_duration", "shorts"))
    if (not isinstance(source, str) or not source or os.path.basename(source) != source
            or type(duration) not in (int, float) or not 0 < duration < float("inf")
            or not isinstance(shorts, list) or len(shorts) > MAX_REVIEW_CLIPS
            or not all(_valid_span(clip, duration) for clip in shorts)):
        return None
    # An audio-first review names each candidate's range files by its slot
    # (livestream.preview_file / original_file): a small integer, nothing else.
    if data.get("deferred") and not all(
            type(clip.get("preview_slot")) is int and 1 <= clip["preview_slot"] <= MAX_REVIEW_CLIPS
            for clip in shorts):
        return None
    return data


def write(directory, data):
    write_json_atomic(os.path.join(directory, PLAN_FILE), data)


def _preview_offset(clip):
    origin = clip.get("preview_origin")
    if type(origin) not in (int, float) or not 0 <= origin <= clip["start"]:
        return 0
    return round(clip["start"] - origin, 3)


def revision(clip, key="edit_revision"):
    value = clip.get(key)
    return value if type(value) is int and 1 <= value <= 1_000_000_000 else 0


def _gameplay_like(method):
    import framing
    return framing.gameplay_like(method) if isinstance(method, str) else False


def public_result(data, *, directory=None):
    """Expose candidate descriptions and timestamps without the full transcript."""
    from livestream import preview_file, retained_audio
    import llm_backend

    deferred = bool(data.get("deferred"))
    transcript = data.get("transcript") or {}
    duration = data["source_duration"]
    known = sum(end - start for start, end in review_transcript.coverage(transcript, duration))

    def preview_available(clip):
        slot = clip.get("preview_slot")
        return (deferred and type(slot) is int and 1 <= slot <= MAX_REVIEW_CLIPS
                and (directory is None or preview_file(directory, slot, revision(clip, "preview_revision")).is_file()))

    return {
        "candidates": [
            {"id": i, "start": clip["start"], "end": clip["end"],
             "title": text(clip.get("video_title_for_youtube_short"), 100),
             "assessment": clip.get("assessment") or {},
             "signals": clip.get("supporting_signals") or {},
             **({"marker": clip["manual_marker"]} if isinstance(clip.get("manual_marker"), dict) else {}),
             "hype": clip.get("hype") if isinstance(clip.get("hype"), dict) else None,
             "preview": preview_available(clip),
             "revision": revision(clip),
             **({"original_bounds": clip["original_bounds"]} if isinstance(clip.get("original_bounds"), dict) else {}),
             # A judged clip can start after the window its preview file
             # begins at: the page seeks the preview by this much.
             "preview_offset": _preview_offset(clip)}
            for i, clip in enumerate(data["shorts"], start=1)
        ],
        "source_duration": data["source_duration"],
        "source_offset": data.get("source_offset", 0),
        "deferred": deferred,
        # A game framing gets a still of the vertical composition per
        # candidate (/api/jobs/{id}/candidate-layout/{n}).
        "layout_preview": bool(_gameplay_like(data.get("framing_method"))
                               and data.get("output_format") != "horizontal"),
        "signals": data.get("signals"),
        **({"obs_replay": data["obs_replay"]} if isinstance(data.get("obs_replay"), dict) else {}),
        "engine": "hype" if data.get("hype") is True else "transcript",
        "moment_brief": text(data.get("moment_brief"), 240),
        "performance": data.get("performance"),
        "analysis_usage": data.get("analysis_usage"),
        "cost_analysis": data.get("cost_analysis"),
        "transcript_segments": len(transcript.get("segments") or []),
        "transcript_seconds": round(known, 3),
        "transcript_complete": known >= duration - 0.001,
        "transcript_semantic": bool(known >= duration - 0.001 and transcript.get("segments")
                                    and llm_backend.embedding_model()),
        "transcript_can_index": bool(deferred and directory is not None and known < duration - 0.001
                                     and retained_audio(directory, data["deferred"])),
    }


def select(data, ids):
    if (not ids or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 1 or i > len(data["shorts"]) for i in ids)):
        raise ValueError("Select distinct candidate numbers from this review.")
    return {**data, "shorts": [data["shorts"][i - 1] for i in sorted(ids)]}


def _assessment(video, clip, transcript, api_key, frame_origin=0.0):
    import gemini_worker
    import hook_grounding

    start, end = clip["start"], clip["end"]
    times = [start + (end - start) * share for share in (0.06, 0.28, 0.52, 0.76, 0.94)]
    frames = hook_grounding.frames_at(video, [time - frame_origin for time in times], width=640)
    if len(frames) < 3:
        return None
    prompt = gemini_worker.MOMENT_REVIEW_PROMPT.format(
        language=text((transcript or {}).get("language"), 32) or "the source language",
        transcript=hook_grounding.clip_words(transcript, start, end)[:4000] or "(no speech)")
    raw = hook_grounding._ask_gemini(frames, prompt, api_key, schema=gemini_worker.MomentReview)
    return gemini_worker.MomentReview.model_validate(raw)


def _cuts(clip):
    return sorted(float(cut) for cut in clip.get("cuts") or () if type(cut) in (int, float) and cut == cut)


def _payoff(clip):
    value = (clip.get("moment") or {}).get("payoff")
    if type(value) in (int, float) and value == value:
        return min(max(float(value), clip["start"]), clip["end"])
    return (clip["start"] + clip["end"]) / 2


def moment_stills(clip):
    """[(source seconds, part number)] for a watched moment: one still in the
    middle of each part between its cuts, and three around the payoff."""
    import moment_bounds

    start, end = clip["start"], clip["end"]
    pieces = moment_bounds.parts(start, end, _cuts(clip))
    payoff = _payoff(clip)
    longest = sorted(range(len(pieces)), key=lambda i: pieces[i][0] - pieces[i][1])[:MAX_PARTS]
    times = [(pieces[i][0] + pieces[i][1]) / 2 for i in longest]
    if len(pieces) == 1:
        times += [start + 0.3, (start + payoff) / 2]
    times += [payoff - 0.5, payoff + 0.4, payoff + 1.5]
    chosen = []
    for time in sorted(min(max(t, start + 0.1), end - 0.1) for t in times):
        if not chosen or time - chosen[-1] >= 0.2:
            chosen.append(time)
    return [(time, next(n for n, (a, b) in enumerate(pieces, 1) if time <= b or n == len(pieces)))
            for time in chosen]


def _moment_check(video, clip, transcript, api_key, frame_origin=0.0):
    """(GameplayCheck, stills) from one call, or (None, None)."""
    import gemini_worker
    import hook_grounding

    import ai_cache

    stills = moment_stills(clip)
    if not stills:
        return None, None
    listing = f"{max(p for _, p in stills)} part(s).\n" + "\n".join(
        f"Still {n}: {time - clip['start']:.1f} s into the clip, part {part}"
        for n, (time, part) in enumerate(stills, 1))
    moment = clip.get("moment") or {}
    prompt = gemini_worker.GAMEPLAY_CHECK_PROMPT.format(
        stills=listing, parts=max(part for _, part in stills), event=text(moment.get("event"), 240) or "(none)",
        outcome=text(moment.get("outcome"), 160) or "(none)",
        transcript=hook_grounding.clip_words(transcript, clip["start"], clip["end"])[:4000] or "(no speech)")
    times = [time - frame_origin for time, _ in stills]
    # The same stills of the same bytes with the same question were checked
    # before (another job on this footage): that answer, not a new charge.
    digest = ai_cache.digest(video) if ai_cache.enabled() else None
    shared = digest and ai_cache.key("moment-check", os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite",
                                     prompt, [round(t, 3) for t in times], 640, digest)
    kept = ai_cache.get("moment-check", shared) if shared else None
    if kept is not None:
        try:
            return gemini_worker.GameplayCheck.model_validate(kept), stills
        except Exception:
            pass
    frames = hook_grounding.frames_at(video, times, width=640)
    if len(frames) != len(stills) or len(frames) < 3:
        return None, None  # a still missing would shift every label after it
    raw = hook_grounding._ask_gemini(frames, prompt, api_key, schema=gemini_worker.GameplayCheck)
    answer = gemini_worker.GameplayCheck.model_validate(raw)
    if shared:
        cost = getattr(hook_grounding.last, "cost", None)
        ai_cache.put("moment-check", shared, answer.model_dump(), cost_usd=ai_cache.cost_of(cost),
                     model=getattr(hook_grounding.last, "model", None))
    return answer, stills


def continuity(clip, answer, stills, limits=(None, None)):
    """Does the clip show one incident? ``{"verdict": one_incident | uncertain
    | unchecked | corrected | mixed, ...}``. A corrected clip also carries
    ``bounds`` (the parts that show the event) and its ``payoff`` there."""
    import moment_bounds

    start, end = clip["start"], clip["end"]
    pieces = moment_bounds.parts(start, end, _cuts(clip))
    record = {"parts": len(pieces)}
    if answer is None:
        return {**record, "verdict": "unchecked"}
    differences = text(answer.differences, 120)
    if answer.one_incident != "no":
        return {**record, "verdict": "one_incident" if answer.one_incident == "yes" else "uncertain"}
    record["differences"] = differences
    labels = [text(label, 8).upper() for label in answer.part_incidents]
    if stills and len(labels) == len(stills) != len(pieces):
        # Labelled per still: a part takes its stills' letter, and a part whose
        # stills disagree belongs to no incident (it is never kept).
        per_part = {}
        for (_time, part), label in zip(stills, labels):
            per_part.setdefault(part, set()).add(label)
        labels = [next(iter(per_part[n])) if len(per_part.get(n, ())) == 1 else "?" for n in range(1, len(pieces) + 1)]
    wanted = text(answer.event_incident, 8).upper().strip("?")
    chosen = [n for n, label in enumerate(labels, 1) if label == wanted] if wanted else []
    if len(pieces) < 2 or len(labels) != len(pieces) or not chosen or len(chosen) == len(pieces):
        # Two incidents with no cut found between them (a dissolve), parts the
        # answer does not account for, the event in no part or in all of them:
        # there is nothing safe to trim to.
        return {**record, "verdict": "mixed"}
    runs = [[chosen[0]]]
    for n in chosen[1:]:
        if n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    payoff = _payoff(clip)
    home = next(n for n, (a, b) in enumerate(pieces, 1) if payoff <= b or n == len(pieces))
    run = next((r for r in runs if home in r), None) or max(
        runs, key=lambda r: pieces[r[-1] - 1][1] - pieces[r[0] - 1][0])
    a = pieces[run[0] - 1][0] + (moment_bounds.EDGE if run[0] > 1 else 0.0)
    b = pieces[run[-1] - 1][1] - (moment_bounds.EDGE if run[-1] < len(pieces) else 0.0)
    if not a <= payoff <= b:
        # The model put the payoff in the other incident: use the last still
        # of the part that shows the event.
        payoff = max((time for time, part in stills or () if part in run), default=(a + b) / 2)
    low, high = limits
    if high and b - a > high:
        b = min(b, max(payoff + 2.0, a + high))
        a = max(a, b - high)
    if low and b - a < low - moment_bounds.FRAME_SLACK:
        return {**record, "verdict": "mixed", "kept_parts": run}
    return {**record, "verdict": "corrected", "kept_parts": run, "from": [start, end],
            "bounds": [round(a, 3), round(b, 3)], "payoff": round(min(max(payoff, a), b), 3)}


def _assess_moment(video, clip, transcript, api_key, frame_origin=0.0):
    """A moment proposed by a model that watched it move and heard it. Stills
    can refuse it, or find that it joins two incidents; they cannot describe
    it better, and a still that missed the instant is not a verdict."""
    import viral_edit

    answer = stills = None
    if api_key:
        try:
            answer, stills = _moment_check(video, clip, transcript, api_key, frame_origin)
        except Exception as exc:
            # The provider response could contain internal details or credentials.
            print(f"   ⚠️ Could not check a candidate's source frames ({type(exc).__name__}).")
    record = continuity(clip, answer, stills, viral_edit.length_limits())
    out = {**clip}
    if record.get("bounds"):
        out.pop("skip", None)  # trimmed to one incident: its jump was planned for other bounds
        out["start"], out["end"] = record.pop("bounds")
        out["moment"] = {**clip["moment"], "payoff": record.pop("payoff")}
        out["cuts"] = [cut for cut in _cuts(clip) if out["start"] < cut < out["end"]]
        # One answer that splits the parts can be wrong about where the line
        # is (live: a daytime part labelled with the night incident). The
        # trimmed clip is looked at again and kept only as one incident.
        again = None
        try:
            again, _ = _moment_check(video, out, transcript, api_key, frame_origin)
        except Exception as exc:
            print(f"   ⚠️ Could not check a trimmed moment again ({type(exc).__name__}).")
        if again is not None and again.one_incident == "yes":
            record["rechecked"] = True
            print(f"   ✂️ Trimmed a moment to the incident it shows ({record.get('differences') or 'two incidents'}): "
                  f"{clip['start']:.1f}-{clip['end']:.1f}s → {out['start']:.1f}-{out['end']:.1f}s")
        else:
            out = {**clip}
            record = {key: record[key] for key in ("parts", "differences") if key in record}
            record["verdict"] = "mixed"
    out["continuity"] = record
    mixed = record["verdict"] == "mixed"
    # Unsure whether parts with a cut between them are one incident: that is
    # the case the check exists for, so it is not passed as one. A single
    # part (no cut found) the model was unsure of stays, labelled unsure.
    unsure = record["verdict"] == "uncertain" and record.get("parts", 1) >= 2
    if mixed:
        print(f"   ⛔ Dropped a moment that joins two incidents ({record.get('differences') or 'no single incident'}).")
    elif unsure:
        print(f"   ⛔ Set aside a moment of {record['parts']} parts the check could not call one incident.")
    if mixed or (answer and answer.decision == "weak"):
        verdict = "weak"
    elif answer is None or unsure:
        # Nothing looked at its frames (no key, a provider failure, stills
        # that could not be read), or it looked and could not tell: never
        # "supported". An unchecked moment is still delivered when nothing
        # could be checked (holds()), labelled unverified, not validated.
        verdict = "review"
    else:
        verdict = "supported"
    reason = "mixed" if mixed else "uncertain" if unsure else None
    out["assessment"] = {
        "verdict": verdict,
        "event": clip["moment"].get("event") or "", "payoff": clip["moment"].get("outcome") or "",
        "ratings": {key: getattr(answer, key) for key in RATINGS} if answer else {}, "excerpt": "",
        "evidence": answer.evidence if answer else "uncertain",
        "source_captions": bool(answer and answer.source_captions), "checked": answer is not None,
        **({"reason": reason} if reason else {})}
    return out


def assess_clip(video, clip, transcript, api_key, gameplay=False, frame_origin=0.0):
    """Use a single event description across platforms. Unclear moments go to review."""
    if clip.get("moment"):
        return _assess_moment(video, clip, transcript, api_key, frame_origin)
    answer = None
    if api_key:
        try:
            answer = (_assessment(video, clip, transcript, api_key, frame_origin)
                      if frame_origin else _assessment(video, clip, transcript, api_key))
        except Exception as exc:
            # The provider response could contain internal details or credentials.
            print(f"   ⚠️ Could not check a candidate's source frames ({type(exc).__name__}).")

    event = text(answer.event, 240) if answer else ""
    payoff = text(answer.outcome, 160) if answer else ""
    ratings = ({key: getattr(answer, key) for key in RATINGS} if answer else {})
    verdict = "review"
    if answer and answer.decision == "weak":
        verdict = "weak"
    elif (answer and answer.decision == "keep" and answer.evidence != "uncertain"
          and event and payoff and ratings["payoff"] != "weak" and ratings["clarity"] != "weak"):
        verdict = "supported"
    # With uncertain evidence even the draft title can overpromise. Give it a
    # neutral title and leave the opening overlay empty for the editor.
    neutral = "Gameplay moment" if gameplay else "Moment from the video"
    title = (text(answer.title, 100) or event[:100]) if verdict == "supported" else neutral
    summary = event if verdict == "supported" else neutral
    excerpt = ""
    if not event:
        from hook_grounding import clip_words
        excerpt = text(clip_words(transcript, clip["start"], clip["end"]), 200)
    assessed = {
        **clip,
        "video_title_for_youtube_short": title,
        "video_description_for_tiktok": summary,
        "video_description_for_instagram": summary,
        "viral_hook_text": text(answer.opening_title, 80) if verdict == "supported" else "",
        "why": payoff if verdict == "supported" else "",
        "assessment": {"verdict": verdict, "event": event, "payoff": payoff, "ratings": ratings,
                       "excerpt": excerpt,
                       "evidence": answer.evidence if answer else "uncertain",
                       "source_captions": bool(answer and answer.source_captions),
                       # False when the check could not run (no key, too few
                       # frames, the provider failing): no verdict at all.
                       "checked": answer is not None},
    }
    return assessed


def shortlist(shorts, duration):
    return trim_to_best([clip for clip in shorts if _valid_span(clip, duration)], MAX_CANDIDATES)


def rank(clips):
    """Use explicit payoff and evidence first. Supporting cues break editorial ties."""
    levels = {"weak": 0, "clear": 1, "strong": 2}

    def key(clip):
        analysis = clip["assessment"]
        ratings = analysis["ratings"]
        def level(name):
            return -levels.get(ratings.get(name), 0)
        return (analysis["verdict"] != "supported", level("payoff"), level("clarity"),
                analysis["evidence"] != "visible", level("visual_action"), level("hook"),
                level("reaction"), -len(clip.get("supporting_signals") or {}))

    return sorted(clips, key=key)


def holds(clip, manual_review=False):
    """Whether an assessed moment may be delivered. One the model was unsure
    of is dropped (no filler in an empty quota) unless a person reviews them.
    One that could not be checked at all is kept unassessed, with the neutral
    title: with no Gemini key (a local model) or a provider outage, dropping
    those ended every gameplay job as "no highlights"."""
    return clip["assessment"]["verdict"] == "supported" or (
        clip["assessment"]["verdict"] == "review" and (manual_review or not clip["assessment"]["checked"]))


def assess(video, shorts, transcript, duration, *, gameplay, manual_review, signals=None, limit=None):
    """Limit work to the shortlist and avoid filling an empty quota with filler.

    ``limit``: an automatic job's clip count. The proposals are then checked
    best first, only until that many hold up, so a dropped one is replaced by
    the next best instead of leaving a gap."""
    import highlight_signals

    items = ([clip for clip in shorts if _valid_span(clip, duration)] if limit else shortlist(shorts, duration))
    if not items:
        return []
    if limit:
        items = sorted(items, key=lambda clip: -_number(clip.get("predicted_score")))
    print(f"   Checking source evidence for {'up to ' if limit else ''}{len(items)} proposed moment(s)…")
    key = os.environ.get("GEMINI_API_KEY")

    kept, assessed = [], []
    with ThreadPoolExecutor(max_workers=min(2, len(items))) as pool:
        while items and (not limit or len(kept) < limit):
            count = limit - len(kept) if limit else len(items)
            batch, items = items[:count], items[count:]
            checked = list(pool.map(lambda clip: assess_clip(video, clip, transcript, key, gameplay), batch))
            if limit:
                for proposal, clip in zip(batch, checked):
                    proposal["assessment"] = clip["assessment"]  # for the job's report
            assessed.extend(checked)
            kept.extend(clip for clip in checked if holds(clip, manual_review))
    for clip in kept:
        clip["supporting_signals"] = highlight_signals.related(clip["start"], clip["end"], signals)
    unchecked = sum(not clip["assessment"]["checked"] for clip in assessed)
    if unchecked:
        print(f"   ⚠️ {unchecked} moment(s) kept without a source check.")
    if limit and all(clip.get("moment") for clip in kept):
        return kept  # ranked by the score that watched them
    return rank(kept)


def _number(value):
    return float(value) if type(value) in (int, float) and value == value else 0.0
