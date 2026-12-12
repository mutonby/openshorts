"""Finds gaming moments by watching the footage, not by reading its words.

The transcript picker asks "what was said that would make a short?". In a game
the moment is a crash, an explosion, a plan going wrong, and people are often
silent exactly then. On a 27-minute GTA compilation with 490 spoken words it
returned a police stop and half of an explosion.

Gemini watches a 360p, one-frame-a-second copy of every stretch WITH its sound,
and gets two things measured here as leads: what is said and when, and where
the sound jumps. Each proposal is then fitted between the hard cuts of the
source (``moment_bounds``) so a clip holds one incident, and ranked with a
score whose parts are kept (``clip_score``).
"""
import math
import os
import re

import clip_score
import moment_bounds
from clip_selection import dedupe_overlapping

# Shorter stretches than the silent-footage pass: one call over half an hour
# reports the loudest three events and places them loosely.
STRETCH_SECONDS = 480.0
OVERLAP_SECONDS = 20.0
MAX_STRETCHES = 24
SPEECH_LINES = 160
PEAK_LINES = 25
# The score a moment needs, and the two things a short cannot do without: a
# payoff, and being followable by somebody who saw nothing else. The prompt
# says most footage deserves 3 to 5 out of 10, so 50 is "better than usual".
MIN_SCORE = 50
MIN_PAYOFF, MIN_CLARITY = 5, 4
CUT_MARGIN = 6.0
# What carries a moment (the prompt's KIND), a closed list: the edit and the
# results page read it, so free text from the model never reaches either.
KINDS = ("action", "funny", "reaction", "unexpected", "skill", "cinematic")
# A cinematic shot's payoff is its picture: the visual action stands in for
# the outcome a fail or a crash needs.
VISUAL_KINDS = ("cinematic",)

_CLOCK = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,3}):(\d{1,2}(?:\.\d+)?)\s*$")


def seconds(value):
    """Seconds of "MM:SS.s", "H:MM:SS" or a plain number. None for anything else."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if not isinstance(value, str):
        return None
    match = _CLOCK.match(value)
    if match:
        hours, minutes, secs = match.groups()
        # A clock field past its range ("4:75", "1:75:00") is a misread time,
        # not 5:15: refused like any other unreadable value.
        if float(secs) >= 60 or (hours is not None and int(minutes) >= 60):
            return None
        return int(hours or 0) * 3600 + int(minutes) * 60 + float(secs)
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def clock(value):
    value = max(0.0, float(value))
    return f"{int(value // 60):02d}:{value % 60:04.1f}"


def stretches(duration):
    """Overlapping [start, end] stretches: an incident on a seam is seen whole
    by one of them. Past MAX_STRETCHES they spread over the source with gaps."""
    duration = float(duration)
    if duration <= STRETCH_SECONDS * 1.25:
        return [(0.0, round(duration, 3))]
    step = STRETCH_SECONDS - OVERLAP_SECONDS
    count = math.ceil((duration - OVERLAP_SECONDS) / step)
    if count > MAX_STRETCHES:
        count = MAX_STRETCHES
        step = (duration - STRETCH_SECONDS) / (count - 1)
        length = STRETCH_SECONDS
    else:
        step = (duration - OVERLAP_SECONDS) / count
        length = step + OVERLAP_SECONDS
    return [(round(i * step, 3), round(min(duration, i * step + length), 3)) for i in range(count)]


def leads(transcript, peaks, start, end):
    """What was measured in [start, end], on that stretch's own clock."""
    lines = []
    for segment in (transcript or {}).get("segments") or []:
        # Segments can run for a minute across silence; the words know better.
        words = segment.get("words") or []
        begin = float(words[0]["start"] if words else segment.get("start", 0))
        text = " ".join(str(segment.get("text") or "").split())[:160]
        if text and start <= begin < end:
            lines.append(f"{clock(begin - start)} {text}")
    loud = sorted((p for p in peaks or () if start <= p["time"] < end), key=lambda p: -p.get("change_db", 0))
    loud = sorted(loud[:PEAK_LINES], key=lambda p: p["time"])
    out = ""
    if lines:
        step = max(1, math.ceil(len(lines) / SPEECH_LINES))
        out += "\nSPEECH (automatic, imperfect; the streamer and the game's characters mixed):\n" + "\n".join(lines[::step])
    if loud:
        out += ("\nSUDDENLY LOUD AT (measured; a lead to look at, not proof of anything): "
                + ", ".join(clock(p["time"] - start) for p in loud))
    return out


def kind(value):
    """One of KINDS, or "" for anything else (an older answer has none)."""
    value = str(value or "").strip().lower()
    return value if value in KINDS else ""


def proposals(moments, offset, length, peaks=()):
    """The model's answer as scored clips in source seconds. Anything that does
    not read as a moment of this stretch is left out."""
    out = []
    for moment in moments if isinstance(moments, (list, tuple)) else []:
        if not isinstance(moment, dict):
            continue
        start, payoff, end = (seconds(moment.get(key)) for key in ("start", "payoff", "end"))
        if start is None or end is None or not 0 <= start < end or start >= length:
            continue
        end = min(end, length)
        if payoff is None or not start <= payoff <= end:
            payoff = start + (end - start) * 0.7
        text = {key: " ".join(str(moment.get(key) or "").split()) for key in (
            "setup", "event", "outcome", "viral_hook_text", "video_title_for_youtube_short", "description")}
        rated = clip_score.score(moment, payoff=offset + payoff, peaks=peaks)
        out.append({
            "start": round(offset + start, 3), "end": round(offset + end, 3),
            "predicted_score": rated["total"], "score_parts": rated["parts"],
            "moment": {"payoff": round(offset + payoff, 3), "setup": text["setup"][:240],
                       "event": text["event"][:240], "outcome": text["outcome"][:240],
                       "kind": kind(moment.get("kind"))},
            "viral_hook_text": text["viral_hook_text"][:80],
            "video_title_for_youtube_short": (text["video_title_for_youtube_short"] or text["event"])[:100],
            "video_description_for_tiktok": text["description"][:300],
            "video_description_for_instagram": text["description"][:300],
            "why": text["outcome"][:200],
        })
    return out


def min_score():
    """CLIP_MIN_SCORE (0-100), else MIN_SCORE."""
    try:
        return max(0, min(100, int(os.environ.get("CLIP_MIN_SCORE", ""))))
    except ValueError:
        return MIN_SCORE


def _asks_for_visuals():
    """Only a job whose type asks for cinematic footage judges a shot on its
    picture: anywhere else a moment still needs a payoff, whatever its label."""
    import content_types
    try:
        return content_types.normalize(os.environ.get(content_types.OPTION)) in VISUAL_KINDS
    except ValueError:
        return False


def weak(clip):
    """True when a moment is not worth a short: a low score, no payoff, or
    not followable on its own, whatever its other ratings."""
    rating = {part["key"]: part["value"] * 10.0 / part["max"]
              for part in clip.get("score_parts") or () if part.get("source") == "ai" and part.get("max")}
    payoff = rating.get("payoff_strength", 10)
    if (clip.get("moment") or {}).get("kind") in VISUAL_KINDS and _asks_for_visuals():
        payoff = max(payoff, rating.get("action", 0))
    return (clip["predicted_score"] < min_score() or payoff < MIN_PAYOFF
            or rating.get("clarity", 10) < MIN_CLARITY)


def choose(found, *, limit, words, duration, min_seconds, max_seconds, cuts, dropped):
    """The best ``limit`` distinct moments, fitted to their incident. ``cuts``
    is called only for the ones that are looked at: it decodes footage.
    ``dropped`` counts why the others are not here."""
    def drop(reason):
        dropped[reason] = dropped.get(reason, 0) + 1

    def window(clip):
        # A short moment is stretched to the minimum with its own footage: look
        # for cuts as far as it could reach, or it would run into a neighbour's.
        margin = max(CUT_MARGIN, min_seconds - (clip["end"] - clip["start"]) + 1)
        return clip["start"] - margin, clip["end"] + margin

    kept = []
    for clip in sorted(found, key=lambda c: -c["predicted_score"]):
        if len(kept) >= limit:
            drop("lower_score")
            continue
        if weak(clip):
            drop("weak")
            continue
        found_cuts = cuts(*window(clip))
        payoff = clip["moment"]["payoff"]
        # The whole incident first: told with one jump cut when it runs past
        # the longest clip, instead of losing its setup.
        start, end, problem = moment_bounds.fit(
            clip["start"], clip["end"], payoff, cuts=found_cuts, words=words,
            duration=duration, min_seconds=min_seconds, max_seconds=float("inf"))
        skip = moment_bounds.condense(start, end, payoff, max_seconds, words=words) if not problem else None
        if skip:
            end, jump = skip
            skip = [list(jump)]
        else:
            start, end, problem = moment_bounds.fit(
                clip["start"], clip["end"], payoff,
                cuts=found_cuts, words=words,
                duration=duration, min_seconds=min_seconds, max_seconds=max_seconds)
        if problem:
            drop(problem)
            continue
        clip["proposed"] = [clip["start"], clip["end"]]
        clip["start"], clip["end"] = start, end
        if skip:
            clip["skip"] = skip
        clip["moment"]["payoff"] = min(max(clip["moment"]["payoff"], start), end)
        # The cuts left inside: the check shows it every part between them, so
        # a compilation's next player cannot hide in the middle of a clip.
        clip["cuts"] = [cut for cut in found_cuts if start + moment_bounds.INSIDE < cut < end - moment_bounds.INSIDE]
        if len(dedupe_overlapping([*kept, clip])) <= len(kept):
            drop("duplicate")
            continue
        kept.append(clip)
    return kept


REASONS = {
    "weak": "had no clear event or payoff",
    "duplicate": "showed a moment already chosen",
    "too_short": "ended before your minimum length",
    "too_long": "could not be told within your maximum length",
    "lower_score": "scored lower than the ones delivered",
    "unsupported": "did not hold up when the frames were checked",
    "mixed": "joined two different incidents that could not be cut apart",
    "uncertain": "could not be confirmed as one incident by the check",
}


def report(requested, delivered, considered, dropped, min_seconds, max_seconds):
    """What happened to the request, for the results page."""
    out = {"requested": requested, "delivered": delivered, "considered": considered,
           "min_seconds": min_seconds, "max_seconds": max_seconds,
           "dropped": [{"reason": key, "label": REASONS[key], "count": dropped[key]}
                       for key in REASONS if dropped.get(key)]}
    if requested and delivered < requested:
        why = "; ".join(f"{row['count']} {row['label']}" for row in out["dropped"] if row["reason"] != "lower_score")
        out["message"] = (f"You asked for {requested} clips and this video gave {delivered}. "
                          f"{considered} moment{'s were' if considered != 1 else ' was'} considered"
                          + (f": {why}." if why else ".")
                          + " Nothing weaker was added to fill the number.")
        if dropped.get("too_short", 0) >= max(1, requested - delivered):
            out["message"] += " A shorter length would give more clips."
    return out
