"""Checks on the finished file of a clip, in words a person can act on.

``export_quality`` and ``composition_check`` answer "did the render do what was
planned". This reads the delivered file once from start to end and reports
what a viewer would notice: a broken frame, a black or frozen stretch, silence,
a length outside what was asked. With a campaign it also proves the watermark
and the ending (``campaigns.verify``).

A green list means the file is sound. It says nothing about whether the clip is
good, and nothing here approves it for a campaign.
"""
import os
import re
import subprocess

import campaigns
import export_quality

RANK = {"pass": 0, "manual": 0, "warn": 1, "fail": 2}
BLACK_SECONDS = 0.7
FROZEN_SECONDS = 4.0
SILENT_SECONDS = 4.0
SIZES = {"vertical": (9, 16), "auto": (9, 16), "square": (1, 1), "horizontal": (16, 9)}


def _row(ident, label, status, detail=""):
    return {"id": ident, "label": label, "status": status, "detail": detail}


def _spans(log, start_key, end_key, total):
    """[(start, end)] from a detector's log lines; one still open at the end
    of the file closes there."""
    spans, opened = [], None
    for key, value in re.findall(rf"({start_key}|{end_key}): ?(-?\d+(?:\.\d+)?)", log):
        if key == start_key:
            opened = max(0.0, float(value))
        elif opened is not None:
            spans.append((opened, float(value)))
            opened = None
    if opened is not None:
        spans.append((opened, total))
    return spans


def scan(path, total, has_audio, timeout=600):
    """Decode the whole file once. ``{"error", "black", "frozen", "silent"}``."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-xerror", "-i", str(path), "-map", "0:v:0",
               "-vf", f"fps=10,scale=160:-2,blackdetect=d={BLACK_SECONDS}:pix_th=0.08:pic_th=0.98,"
                      f"freezedetect=n=0.001:d={FROZEN_SECONDS}"]
    if has_audio:
        command += ["-map", "0:a:0", "-af", f"silencedetect=n=-50dB:d={SILENT_SECONDS}"]
    try:
        run = subprocess.run([*command, "-f", "null", "-"], capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return {"error": True, "black": [], "frozen": [], "silent": []}
    log = run.stderr
    return {"error": bool(run.returncode), "black": _spans(log, "black_start", "black_end", total),
            "frozen": _spans(log, "freeze_start", "freeze_end", total),
            "silent": _spans(log, "silence_start", "silence_end", total)}


def _where(spans):
    return ", ".join(f"{a:.1f}–{b:.1f}s" for a, b in spans[:3])


ZOOM_SPAN = (0.6, 2.3)  # a punch zoom around an emphasis time reads as a cut


def _expected_cuts(clip):
    """Output seconds where the finished clip may change scene: the source cuts
    inside its footage, the joins of its edit, and its punch zooms (spans)."""
    edit = clip.get("viral_edit") or {}
    segments = [s for s in edit.get("segments") or () if isinstance(s, dict)] or [
        {"start": clip.get("start"), "end": clip.get("end")}]
    cuts = [float(c) for c in clip.get("cuts") or () if type(c) in (int, float)]
    points, elapsed = [], 0.0
    for segment in segments:
        a, b = segment.get("start"), segment.get("end")
        if type(a) not in (int, float) or type(b) not in (int, float) or b <= a:
            return None, []
        points += [elapsed + cut - a for cut in cuts if a < cut < b]
        elapsed += b - a
        points.append(elapsed)
    zooms = [float(t) for t in edit.get("peak_out") or () if type(t) in (int, float)]
    return (elapsed, points), zooms


def _check_finished(path, clip, intro_seconds, body_seconds, expected, unseen):
    """Show the one-incident check a still of every part of the finished file,
    cut at the scene changes found in it: "yes", "no", or None (no key, no
    answer). Runs only for a scene change the check before the render missed."""
    import candidate_review

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    payoff = (clip.get("moment") or {}).get("payoff")
    segments = (clip.get("viral_edit") or {}).get("segments") or [{"start": clip.get("start")}]
    offset = segments[0].get("start") if len(segments) == 1 else None
    finished = {"start": 0.0, "end": float(body_seconds),
                "cuts": sorted({*unseen, *(p for p in expected[1] if 0 < p < body_seconds)}),
                "moment": {**(clip.get("moment") or {}),
                           "payoff": payoff - offset if type(payoff) in (int, float) and type(offset) in (int, float)
                           else body_seconds / 2}}
    try:
        answer, _ = candidate_review._moment_check(path, finished, None, key, frame_origin=-float(intro_seconds))
    except Exception as exc:  # the provider's message may hold details: name the type only
        print(f"   ⚠️ Could not check the finished clip's scene change ({type(exc).__name__}).")
        return None
    return answer.one_incident if answer is not None and answer.one_incident in ("yes", "no") else None


def continuity_row(path, clip, intro_seconds, body_seconds):
    """One incident per clip. The verdict comes from the check before the
    render, which saw a still of every part between the cuts; the finished
    file is then read for a scene change that check never saw (a cut or fade
    the source scan missed, which the reframed picture can show)."""
    import moment_bounds

    record = clip.get("continuity") or {}
    verdict = record.get("verdict")
    label = "Shows one incident, not two joined together"
    if verdict == "mixed":
        return _row("continuity", label, "fail", str(record.get("differences") or "two incidents"))
    expected, zooms = _expected_cuts(clip)
    unseen = []
    if expected and abs(expected[0] - body_seconds) <= 0.35:
        frames = moment_bounds.decode(path, intro_seconds, intro_seconds + body_seconds)
        for time, _look in moment_bounds.scene_changes(frames) if frames is not None else ():
            if not moment_bounds.INSIDE < time < body_seconds - moment_bounds.INSIDE:
                continue
            if any(abs(time - point) <= 0.6 for point in expected[1]):
                continue
            if any(z - ZOOM_SPAN[0] <= time <= z + ZOOM_SPAN[1] for z in zooms):
                continue
            unseen.append(time)
    if unseen:
        where = ", ".join(f"{t:.1f}s" for t in unseen[:4])
        verdict_after = _check_finished(path, clip, intro_seconds, body_seconds, expected, unseen)
        if verdict_after == "yes":
            return _row("continuity", label, "pass", f"scene change at {where} checked in the finished file: one incident")
        if verdict_after == "no":
            return _row("continuity", label, "fail", f"scene change at {where}: the finished file shows another incident")
        return _row("continuity", label, "warn", f"scene change at {where} that the check did not see")
    parts = record.get("parts") or len(moment_bounds.parts(
        float(clip.get("start") or 0), float(clip.get("end") or 0), [c for c in clip.get("cuts") or () if type(c) in (int, float)]))
    if verdict == "corrected":
        return _row("continuity", label, "pass", "trimmed to one incident" + (
            f" ({record['differences']})" if record.get("differences") else ""))
    if verdict == "one_incident":
        return _row("continuity", label, "pass", f"{parts} part{'s' if parts != 1 else ''}, one incident")
    if parts <= 1:
        # No cut was found in the source, which is a good sign, not a check:
        # a dissolve or a slow change of scene has no cut to find.
        return _row("continuity", label, "warn", "no cut found in the source; " + (
            "the check was unsure" if verdict == "uncertain" else "the frames were not checked (no Gemini key or the check failed)"))
    return _row("continuity", label, "warn",
                f"{parts} parts; " + ("the check was unsure" if verdict == "uncertain" else "the frames were not checked (no Gemini key or the check failed)"))


# What the finished file is (technical), whether it tells one coherent thing
# (semantic), how good a short it is likely to be (entertainment), whether it
# meets the campaign (campaign), and what only a person can say (manual).
# Five separate answers: a sound file is not a coherent clip, a coherent clip
# is not a good one, and none of them is a campaign's approval.
TECHNICAL = ("integrity", "duration", "size", "aspect", "fps", "audio", "sync", "silence", "black", "frozen")
CAMPAIGN_ROWS = ("watermark", "ending_original", "ending_complete", "ending_position", "ending_audio",
                 "campaign", "campaign_length", "test_assets")
STRONG_SCORE, GOOD_SCORE = 75, 55


def _worst(rows):
    statuses = [row["status"] for row in rows if row["status"] != "manual"]
    if not statuses:
        return None
    return max(statuses, key=lambda status: RANK[status])


def tiers(clip):
    """{"technical", "semantic", "entertainment", "campaign", "manual"} of a
    clip, each with a status and a plain sentence. Read from what was
    measured and checked; nothing here is inferred to be fine because it
    was not looked at."""
    rows = (clip.get("qa") or {}).get("checks") or []
    technical_rows = [row for row in rows if row["id"] in TECHNICAL]
    worst = _worst(technical_rows)
    technical = {"status": worst or "unknown",
                 "detail": ("The file was not checked." if worst is None else
                            "The file plays, has the right size, length and sound." if worst == "pass" else
                            "; ".join(f"{row['label']}: {row['detail'] or row['status']}"
                                      for row in technical_rows if row["status"] != "pass"))}

    assessment = clip.get("assessment") or {}
    continuity = clip.get("continuity") or {}
    row = next((r for r in rows if r["id"] == "continuity"), None)
    watched = bool(clip.get("moment") or continuity)
    if assessment.get("reason") == "mixed" or continuity.get("verdict") == "mixed" or (row and row["status"] == "fail"):
        semantic = {"status": "failed", "detail": (row or {}).get("detail") or "It joins two different incidents."}
    elif not assessment.get("checked"):
        semantic = {"status": "unverified", "detail": "No model looked at this clip's frames (no Gemini key or the check failed). "
                                                       "Watch it before posting."}
    elif assessment.get("verdict") != "supported":
        semantic = {"status": "uncertain", "detail": "The check could not confirm what the clip shows."}
    elif watched and (continuity.get("verdict") == "uncertain" or (row and row["status"] == "warn")):
        semantic = {"status": "uncertain", "detail": (row or {}).get("detail") or "The check was unsure it is one incident."}
    else:
        semantic = {"status": "verified", "detail": "Its frames were checked: " + (
            "one incident" + (", trimmed to it" if continuity.get("verdict") == "corrected" else "") + ", and the event is shown."
            if watched else "they show the moment it is about.")}

    score = clip.get("predicted_score")
    parts = clip.get("score_parts") or []
    if isinstance(score, (int, float)):
        level = "strong" if score >= STRONG_SCORE else "good" if score >= GOOD_SCORE else "weak"
        shares = sorted((p for p in parts if p.get("max")), key=lambda p: p["value"] / p["max"])
        detail = f"{int(score)}/100."
        if shares:
            best, low = shares[-1], shares[0]
            detail += f" Strongest: {best['label'].lower()} ({best['value']:g}/{best['max']:g})."
            if low is not best and low["value"] / low["max"] < 0.6:
                detail += f" Weakest: {low['label'].lower()} ({low['value']:g}/{low['max']:g})."
        entertainment = {"status": level, "score": int(score), "detail": detail + " A ranking within this video, not a view forecast."}
    else:
        entertainment = {"status": "unknown", "score": None, "detail": "This clip was not scored."}

    campaign_rows = [row for row in rows if row["id"] in CAMPAIGN_ROWS or row["id"].startswith("caption:")]
    if not clip.get("campaign"):
        campaign = {"status": "none", "detail": "No campaign."}
    else:
        worst = _worst(campaign_rows)
        failing = [row["label"] for row in campaign_rows if row["status"] in ("fail", "warn")]
        campaign = {"status": worst or "unknown",
                    "detail": ("The campaign's files and caption were checked in the export." if worst == "pass" else
                               "Not checked yet." if worst is None else "; ".join(failing))}
    manual = [row["label"] for row in rows if row["status"] == "manual"]
    return {"technical": technical, "semantic": semantic, "entertainment": entertainment,
            "campaign": campaign, "manual": {"status": "todo" if manual else "none", "items": manual}}


def check(path, *, output_format, body_seconds, intro_seconds=0.0, limits=(None, None), expected_size=None,
          audio_expected=True, campaign=None, body=None, caption="", rights=None, clip=None):
    """The clip's QA record. ``body_seconds``: the footage, without an intro or
    an ending; length and silence are judged on that part only."""
    name = os.path.basename(str(path))
    try:
        data = export_quality.inspect(path)
        video = export_quality.video_track(data)
        width, height = int(video["width"]), int(video["height"])
        total = float(data["format"]["duration"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return {"file": name, "status": "fail", "checks": [_row("integrity", "The file opens and plays to the end", "fail")]}
    sound = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    found = scan(path, total, sound is not None)

    def inside(spans, shortest):
        low, high = intro_seconds, intro_seconds + body_seconds
        cut = [(max(a, low), min(b, high)) for a, b in spans]
        return [(a, b) for a, b in cut if b - a >= shortest]

    rows = [_row("integrity", "The file opens and plays to the end", "fail" if found["error"] else "pass")]
    low, high = limits
    good = (low is None or body_seconds >= low - 0.1) and (high is None or body_seconds <= high + 0.1)
    if low is not None or high is not None:
        wanted = f"{low:g}–{high:g}s" if low is not None and high is not None else f"at least {low:g}s" if low is not None else f"up to {high:g}s"
        rows.append(_row("duration", f"Length is {wanted}", "pass" if good else "fail", f"{body_seconds:.1f}s"))
    if expected_size:
        rows.append(_row("size", f"Picture is {expected_size[0]}×{expected_size[1]}",
                         "pass" if (width, height) == tuple(expected_size) else "fail", f"{width}×{height}"))
    a, b = SIZES.get(output_format, (9, 16))
    if output_format != "horizontal" or expected_size:
        rows.append(_row("aspect", f"Shape is {a}:{b}", "pass" if abs(width * b - height * a) <= max(a, b) * 2 else "fail"))
    fps = export_quality.frame_rate(video)
    rows.append(_row("fps", "Motion is smooth", "pass" if fps and fps >= 23 else "warn", f"{fps:.0f} fps" if fps else "unknown"))
    if audio_expected:
        rows.append(_row("audio", "It has sound", "pass" if sound else "fail"))
    if sound:
        def ends(track):
            start = float(track.get("start_time") or 0)
            return start, start + float(track.get("duration") or total)
        (v0, v1), (a0, a1) = ends(video), ends(sound)
        rows.append(_row("sync", "Sound and picture start and end together",
                         "pass" if abs(v0 - a0) <= 0.1 and abs(v1 - a1) <= 0.25 else "warn" if abs(v0 - a0) <= 0.25 and abs(v1 - a1) <= 0.5 else "fail",
                         f"{abs(v0 - a0) * 1000:.0f} ms apart at the start"))
        silent = inside(found["silent"], SILENT_SECONDS)
        rows.append(_row("silence", "No long silence", "warn" if silent else "pass", _where(silent)))
    black = inside(found["black"], BLACK_SECONDS)
    rows.append(_row("black", "No black stretch", "warn" if black else "pass", _where(black)))
    frozen = inside(found["frozen"], FROZEN_SECONDS)
    rows.append(_row("frozen", "No frozen picture", "warn" if frozen else "pass", _where(frozen)))
    if clip and (clip.get("moment") or clip.get("continuity")):
        rows.append(continuity_row(path, clip, intro_seconds, body_seconds))
    if campaign and body:
        rows += campaigns.verify(path, body, campaign, caption, rights=rights)
        if (campaigns.parse(campaign) or {}).get("settings", {}).get("require_audio"):
            quiet = sum(b - a for a, b in inside(found["silent"], SILENT_SECONDS))
            rows.append(_row("campaign_audio", "The footage keeps its sound, as the campaign asks",
                             "pass" if sound and quiet < body_seconds / 2 else "fail",
                             "No sound track." if not sound else f"{quiet:.0f}s of {body_seconds:.0f}s silent" if quiet else ""))
    worst = max((RANK[row["status"]] for row in rows), default=0)
    return {"file": name, "status": ("pass", "warn", "fail")[worst], "checks": rows}
