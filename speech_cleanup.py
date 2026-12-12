"""Conservative, reviewable cuts on a finished clip's timeline."""

import math
import re
import subprocess

import recut


QUIET_SECONDS = 0.65
PAUSE_PADDING_MS = 165
MIN_PAUSE_CUT_MS = 400
FILLER_WORDS = frozenset({"um", "umm", "ummm", "uh", "uhh", "uhhh", "uhm", "erm"})
_SILENCE_EVENT = re.compile(r"\bsilence_(start|end):\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", re.I)


def silence_windows(path, duration):
    """Return the spans quiet across the audible channels of the clip body."""
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info",
        "-protocol_whitelist", "file,pipe", "-threads", "2", "-i", str(path),
        "-t", str(duration), "-map", "0:a:0", "-vn", "-sn", "-dn", "-af",
        f"silencedetect=noise=-38dB:duration={QUIET_SECONDS}", "-f", "null", "-",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace", timeout=90, check=True)
    windows = []
    start = None
    for event, timestamp in _SILENCE_EVENT.findall(result.stderr):
        time = min(duration, max(0.0, float(timestamp)))
        if event == "start":
            start = time
        elif start is not None:
            if time > start:
                windows.append((start, time))
            start = None
    if start is not None and start < duration:
        windows.append((start, duration))
    return windows


def _ms(value):
    return round(value * 1000)


def _source_words(transcript):
    return [(w["w"], _ms(w["s"]), _ms(w["e"])) for w in recut.transcript_words(transcript)
            if w["w"] and math.isfinite(w["s"]) and math.isfinite(w["e"]) and 0 <= w["s"] < w["e"]]


def _offer(candidates, kind, index, offset, low, high, start, end, label=None):
    minimum = _ms(recut.MIN_SEGMENT_SECONDS)
    if start - low < minimum or high - end < minimum:
        return
    candidates.append({"kind": kind, "segment": index, "start_ms": start, "end_ms": end,
                       "body_start_ms": offset + start - low, "body_end_ms": offset + end - low,
                       **({"word": label} if label else {})})


def suggestions(segments, transcript, quiet):
    """Plan cuts that fit any selected subset, preserving repeated source spans."""
    words = _source_words(transcript)
    quiet = [(_ms(a), _ms(b)) for a, b in quiet]
    english = str((transcript or {}).get("language") or "").lower().split("-")[0] in ("en", "eng")
    candidates = []
    offset = 0
    for index, segment in enumerate(segments):
        low, high = _ms(segment["start"]), _ms(segment["end"])
        inside = [(word, a, b) for word, a, b in words if a < high and b > low]
        previous_end = low
        for position, (word, start, end) in enumerate(inside):
            # A pause needs speech on both sides and quiet measured in the file.
            if position and start - previous_end >= _ms(QUIET_SECONDS):
                gap_start = offset + previous_end - low
                gap_end = offset + start - low
                for a, b in quiet:
                    left, right = max(a, gap_start) + PAUSE_PADDING_MS, min(b, gap_end) - PAUSE_PADDING_MS
                    if right - left >= MIN_PAUSE_CUT_MS:
                        _offer(candidates, "pause", index, offset, low, high,
                               low + left - offset, low + right - offset)
            if (english and 0 < position < len(inside) - 1 and 115 <= end - start <= 900
                    and word.casefold().strip(".,!?…\"'“”‘’") in FILLER_WORDS
                    and start - previous_end >= 75 and inside[position + 1][1] - end >= 75):
                _offer(candidates, "filler", index, offset, low, high, start - 25, end + 25, word)
            previous_end = max(previous_end, end)
        offset += high - low

    budget = max(0, min(round(offset * 0.35), offset - 2000))
    slots = recut.MAX_SEGMENTS - len(segments)
    selected = []
    # Favor verified quiet pauses. Leave at least a half-second between cuts
    # so selecting all still fits the editor.
    for cut in sorted(candidates, key=lambda c: (c["kind"] != "pause", c["body_start_ms"])):
        length = cut["end_ms"] - cut["start_ms"]
        if cut["kind"] == "pause" and budget >= MIN_PAUSE_CUT_MS:
            maximum = min(budget, 3500)
            if length > maximum:
                left = (length - maximum) // 2
                right = length - maximum - left
                cut = {**cut, "start_ms": cut["start_ms"] + left, "end_ms": cut["end_ms"] - right,
                       "body_start_ms": cut["body_start_ms"] + left, "body_end_ms": cut["body_end_ms"] - right}
                length = maximum
        if len(selected) >= slots or length > budget:
            continue
        if any(other["segment"] == cut["segment"] and
               cut["start_ms"] - other["end_ms"] < 500 and other["start_ms"] - cut["end_ms"] < 500
               for other in selected):
            continue
        selected.append(cut)
        budget -= length
    return [{"id": i, **cut} for i, cut in enumerate(sorted(selected, key=lambda c: c["body_start_ms"]), 1)]


def timelines(segments, cuts):
    """Return source EDL and exact keep spans on the current rendered body."""
    source, body = [], []
    offset = 0
    for index, segment in enumerate(segments):
        low, high = _ms(segment["start"]), _ms(segment["end"])
        cursor = low
        removed = [cut for cut in cuts if cut["segment"] == index]
        for start, end in [(cut["start_ms"], cut["end_ms"]) for cut in removed] + [(high, high)]:
            source.append({"start": cursor / 1000, "end": start / 1000})
            # A join already in the existing picture needs no new encode split.
            first, last = offset + cursor - low, offset + start - low
            if body and _ms(body[-1]["end"]) == first:
                body[-1]["end"] = last / 1000
            else:
                body.append({"start": first / 1000, "end": last / 1000})
            cursor = end
        offset += high - low
    return recut.normalize_segments(source, allowed_short_segments=segments), body
