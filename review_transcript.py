"""Source-clock transcript coverage, stitching and downloads for candidate review."""
from bisect import bisect_right
import math


_EPSILON = 0.001
_CAPTION_PAUSE_SECONDS = 8


def _number(value):
    # Any real number but a bool (numpy's float64 included: in-memory windows
    # from the hype scan are not JSON-loaded and may carry numpy types).
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def merge_ranges(ranges, duration):
    merged = []
    for start, end in sorted((max(0.0, float(lo)), min(float(duration), float(hi))) for lo, hi in ranges
                             if _number(lo) and _number(hi) and lo < hi):
        if start >= end:
            continue
        if merged and start <= merged[-1][1] + _EPSILON:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _stored_ranges(transcript, key, duration):
    if key not in transcript:
        return [[0, duration]]
    ranges = transcript[key]
    return merge_ranges((pair for pair in ranges if isinstance(pair, (list, tuple)) and len(pair) == 2),
                        duration) if isinstance(ranges, list) else []


def caption_ranges(segments, duration):
    """Group neighboring cues across short pauses while preserving larger gaps."""
    groups = []
    for start, end in merge_ranges(((item["start"], item["end"]) for item in segments
                                   if item.get("provider_caption")), duration):
        if groups and start - groups[-1][1] <= _CAPTION_PAUSE_SECONDS:
            groups[-1][1] = end
        else:
            groups.append([start, end])
    return groups


def coverage(transcript, duration, *, native=False):
    if not isinstance(transcript, dict) or not isinstance(transcript.get("segments"), list):
        return []
    if "asr_coverage" not in transcript:
        return _stored_ranges(transcript, "coverage", duration)
    audio = _stored_ranges(transcript, "asr_coverage", duration)
    if native:
        return audio
    # Older reviews stored one interval from the first caption to the last.
    # Use their cue times to recover the gaps while respecting excerpt bounds.
    declared = _stored_ranges(transcript, "coverage", duration)
    bounds = [hi for _, hi in declared]
    cues = []
    for start, end in caption_ranges(_segments(transcript), duration):
        for index in range(bisect_right(bounds, start), len(declared)):
            lo, hi = declared[index]
            if lo >= end:
                break
            cues.append((max(start, lo), min(end, hi)))
    return merge_ranges([*audio, *cues], duration)


def _gaps(start, end, covered, bounds):
    for index in range(bisect_right(bounds, start), len(covered)):
        lo, hi = covered[index]
        if lo >= end:
            break
        if lo > start + _EPSILON:
            yield [start, lo]
        start = max(start, hi)
        if start >= end:
            return
    if start + _EPSILON < end:
        yield [start, end]


def missing(transcript, requested, duration, *, native=False):
    covered = coverage(transcript, duration, native=native)
    bounds = [hi for _, hi in covered]
    return [gap for start, end in merge_ranges(requested, duration)
            for gap in _gaps(start, end, covered, bounds)]


def _segments(transcript):
    items = (transcript or {}).get("segments")
    return [segment for segment in items if isinstance(segment, dict)
            and _number(segment.get("start")) and _number(segment.get("end"))
            and 0 <= segment["start"] < segment["end"]] if isinstance(items, list) else []


def excerpt(transcript, start, end, duration):
    """Keep the words and coverage for a cut on the original recording's clock."""
    segments = [segment for segment in _segments(transcript)
                if segment["start"] < end and segment["end"] > start]
    def clipped(ranges):
        return [[max(start, lo), min(end, hi)] for lo, hi in ranges if lo < end and hi > start]

    result = {"segments": segments, "language": (transcript or {}).get("language"),
              "coverage": clipped(coverage(transcript, duration))}
    if transcript and "asr_coverage" in transcript:
        result["asr_coverage"] = clipped(coverage(transcript, duration, native=True))
    return result


def merge_transcripts(saved, recovered, duration):
    """Include recovered windows and keep the source clock for captions and search."""
    saved = saved or {}
    recovered_ranges = coverage(recovered, duration)
    ranges = merge_ranges([*coverage(saved, duration), *recovered_ranges], duration)
    previous = _segments(saved)
    if "asr_coverage" in saved:
        bounds = [hi for _, hi in recovered_ranges]
        remaining = []
        for item in previous:
            if item.get("provider_caption"):
                remaining.extend({**item, "start": start, "end": end} for start, end in
                                 _gaps(item["start"], item["end"], recovered_ranges, bounds))
            else:
                remaining.append(item)
        previous = remaining
    segments = sorted([*previous, *_segments(recovered)], key=lambda item: (item["start"], item["end"]))
    language = saved.get("language")
    result = {**saved, "segments": segments,
              "text": " ".join(item["text"].strip() for item in segments if isinstance(item.get("text"), str)),
              "language": recovered.get("language") if language in (None, "none", "unknown") else language}
    if ranges and ranges[0][0] <= _EPSILON and ranges[-1][1] >= duration - _EPSILON and len(ranges) == 1:
        result.pop("coverage", None)
    else:
        result["coverage"] = ranges
    if "asr_coverage" in saved:
        result["asr_coverage"] = merge_ranges([*coverage(saved, duration, native=True), *recovered_ranges], duration)
    return result


def export_source(transcript, duration, offset, fmt):
    from subtitles import format_srt_block

    output = []
    for segment in _segments(transcript):
        start, end = segment["start"], min(segment["end"], duration)
        label = " ".join(segment.get("text", "").split()) if isinstance(segment.get("text"), str) else ""
        if not label or start >= end:
            continue
        if fmt == "srt":
            output.append(format_srt_block(len(output) + 1, offset + start, offset + end, label))
        else:
            minutes, seconds = divmod(int(offset + start), 60)
            hours, minutes = divmod(minutes, 60)
            output.append(f"[{hours:02d}:{minutes:02d}:{seconds:02d}] {label}\n")
    return "".join(output)
