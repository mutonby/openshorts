"""Match local video labels to timed speech in the current clip edit."""

from bisect import bisect_left
import math
from pathlib import Path

import broll
import recut
from moment_search import _tokens


MIN_SECONDS = 1.0
MAX_SECONDS = 3.0
MAX_SUGGESTIONS = 4
_IGNORED = frozenset("""
    about also and are asset back been being both but can case clip its just export film first footage from gave
    going gonna good have here into it's keep know last like look made make mode more most mov much next only
    other over pexels picture playing raw real recording really right same said say scene short show some something
    source stock take talk than that them then there these they thing think this those time today track used video
    view want was way webm well went were what when where which while will with would yeah your
""".split())


def _terms(text):
    for word in _tokens(text):
        if len(word) < 3 or not word.isalpha() or word in _IGNORED:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        yield word


def _number(value, default=0.0):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else default


def overlaps(start, end, ranges):
    return any(start < right and end > left for left, right in ranges)


def suggest(clip, segments, transcript, assets):
    """Return short, grounded cutaways in saved playback order.

    Placements use one body timestamp. A repeated source range can be a
    different moment in the edit and must not inherit the proposed cutaway.
    """
    labels = {ident: tuple(dict.fromkeys(_terms(asset.get("description") or Path(asset["name"]).stem)))
              for ident, asset in assets.items() if asset["duration"] >= MIN_SECONDS}
    labels = {ident: terms for ident, terms in labels.items() if terms}
    if not labels:
        return [], "Upload or describe a B-roll video so OpenShorts can match it to the clip."

    words = [word for word in recut.transcript_words(transcript)
             if word["w"] and math.isfinite(word["s"]) and math.isfinite(word["e"]) and word["e"] > word["s"]]
    if not words:
        return [], "This clip needs a timed transcript for B-roll suggestions."
    starts = [word["s"] for word in words]
    tokens = [set(_terms(word["w"])) for word in words]
    glossary = {word for label in labels.values() for word in label}
    layers = clip.get("broll") or []
    if len(layers) >= broll.MAX_LAYERS:
        return [], "This clip already uses all B-roll placements."
    occupied = [(layer["start"], layer["start"] + layer["duration"])
                for layer in broll.active_layers(layers, segments)]
    total = recut.total_duration(segments)
    # Leave the core shot on screen for most of the finished clip.
    budget = min(MAX_SECONDS, total * 0.30 - sum(end - start for start, end in occupied))
    if budget < MIN_SECONDS:
        return [], "There is little room for another cutaway in this edit."

    title = clip.get("auto_hook") or {}
    lead = max(0.8, min(3.0, _number(title.get("duration_seconds"))))
    tail = max(0.9, _number((title.get("cta") or {}).get("duration_seconds")))
    peak = _number((clip.get("hype") or {}).get("peak"),
                   _number((clip.get("viral_edit") or {}).get("peak"), -1))
    protected = [(0.0, lead), (total - tail, total), *occupied]
    protected.extend((row['start'], row['start'] + row['duration']) for row in clip.get('graphics') or [])
    offset = 0.0
    for segment in segments:
        if segment["start"] <= peak < segment["end"]:
            time = offset + peak - segment["start"]
            protected.append((time - 0.85, time + 1.15))
        offset += segment["end"] - segment["start"]

    candidates = []
    offset = 0.0
    for segment in segments:
        start, end = segment["start"], segment["end"]
        for number in range(bisect_left(starts, start), bisect_left(starts, end)):
            if not tokens[number] & glossary:
                continue
            source_time = starts[number]
            cue = offset + source_time - start
            if any(left <= cue < right for left, right in protected):
                continue
            floor = max([offset, cue - 0.55] + [right for _, right in protected if right <= cue])
            ceiling = min([offset + end - start, cue + 3.3] + [left for left, _ in protected if left > cue])
            if ceiling - cue < MIN_SECONDS:
                continue
            stop = min(number + 12, bisect_left(starts, min(end, source_time + 2.65)))
            window = set().union(*tokens[number:stop])
            for ident, terms in labels.items():
                matches = [term for term in terms if term in window]
                if not tokens[number].intersection(matches) or len(matches) < min(2, len(terms)):
                    continue
                duration_cap = min(budget, assets[ident]["duration"])
                duration = min(2.4, duration_cap, ceiling - cue)
                if duration < MIN_SECONDS:
                    continue
                row = {"asset_id": ident, "start": round(cue, 3), "duration": round(duration, 3),
                       "earliest": round(floor, 3), "latest_end": round(ceiling, 3),
                       "max_duration": round(duration_cap, 3), "matches": matches,
                       "quote": " ".join(word["w"] for word in words[number:stop])[:220]}
                candidates.append((len(matches), len(matches) / len(terms), row))
        offset += end - start

    suggestions = []
    used = {layer["asset_id"] for layer in layers}
    ordered = sorted(candidates, key=lambda value: (-value[0], -value[1], value[2]["start"], value[2]["asset_id"]))
    for _, _, row in ordered:
        if row["asset_id"] in used or overlaps(row["start"], row["start"] + row["duration"],
                                               [(item["start"], item["start"] + item["duration"]) for item in suggestions]):
            continue
        used.add(row["asset_id"])
        suggestions.append(row)
        if len(suggestions) == MAX_SUGGESTIONS:
            break
    return (suggestions, "" if suggestions else "No described video matched the speech in an open part of this edit.")
