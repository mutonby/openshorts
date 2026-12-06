"""Independent evidence for discovery, review and editorial ranking."""
from collections import defaultdict
import math
from statistics import median
import subprocess
import threading

import chat_hype


def normalize_replay(entries):
    """Keep only bounded numeric YouTube replay metadata from an extraction."""
    if not isinstance(entries, list):
        return []
    clean = []
    for item in entries[:500]:
        if not isinstance(item, dict):
            continue
        start, end, value = (item.get(k) for k in ("start_time", "end_time", "value"))
        if all(type(x) in (int, float) and -1e6 < x < 1e6 for x in (start, end, value)) and (
                0 <= start < end and 0 <= value <= 1):
            clean.append({"start_time": start, "end_time": end, "value": value})
    return clean


def replay_points(entries, duration, *, offset=0):
    bins = normalize_replay(entries)
    if len(bins) < 3:
        return []
    baseline = median(item["value"] for item in bins)
    points = []
    for item in sorted(bins, key=lambda x: (-x["value"], x["start_time"])):
        value = item["value"]
        if value - baseline < 0.12:
            break
        start, end = max(0, item["start_time"] - offset), min(duration, item["end_time"] - offset)
        if start >= end:
            continue
        time = (start + end) / 2
        if any(abs(time - p["time"]) < 20 for p in points):
            continue
        points.append({"kind": "replay", "time": round(time, 2), "start": round(start, 2),
                       "end": round(end, 2), "interest": round(value - baseline, 3)})
        if len(points) == 30:
            break
    return sorted(points, key=lambda p: p["time"])


def viewer_points(clips, duration):
    points = {}
    for clip in (clips or [])[:60]:
        start, end = clip["start"], clip["end"]
        start, end = max(0, start), min(duration, end)
        if start < end:
            points.setdefault(start, {"kind": "viewer", "time": start, "start": start, "end": end})
    return list(points.values())


def audio_peaks(path, duration):
    """Find changes relative to nearby mixed audio. These are leads, not speaker labels."""
    import numpy as np

    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
               "-map", "0:a:0", "-ac", "1", "-ar", "4000", "-f", "s16le", "-"]
    levels = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as run:
        # read() blocks: a wedged ffmpeg is killed at a deadline far past any
        # real decode (4 kHz mono), and its non-zero exit means "no peaks".
        killer = threading.Timer(900 + 0.5 * float(duration or 4 * 3600), run.kill)
        killer.daemon = True
        killer.start()
        try:
            while block := run.stdout.read(16000):
                samples = np.frombuffer(block[:len(block) // 2 * 2], dtype="<i2").astype("float32")
                if not len(samples):
                    break
                mean_square = float(np.mean(samples * samples)) / (32768 ** 2)
                levels.append(round(10 * math.log10(max(1e-10, mean_square)), 1))
            if run.wait():
                return []
        finally:
            killer.cancel()
    peaks = []
    for i in range(15, len(levels)):
        last = levels[max(0, i - 30):i]
        base = median(last)
        db = levels[i]
        if db >= -35 and db - base >= 8 and db - last[-1] >= 4:
            start = i * 2
            if start < duration:
                peaks.append({"kind": "audio", "time": start, "start": max(0, start - 2),
                              "end": min(duration, start + 4), "change_db": round(db - base, 1)})
    ranked = sorted(peaks, key=lambda p: p["change_db"], reverse=True)[:60]
    return sorted(ranked, key=lambda p: p["time"])


def chat_evidence(path, duration, *, source_id=None, offset=0, window=10, baseline=90,
                  reaction_delay=7.0, emotes=()):
    if not path:
        return {"chat_status": "unavailable", "chat": []}
    try:
        peaks, messages = chat_hype.spikes(
            chat_hype.read_messages(path, source_id=source_id), duration,
            offset=offset, window=window, baseline_seconds=baseline,
            reaction_delay=reaction_delay, emotes=emotes)
    except (OSError, ValueError, TypeError, AttributeError):
        return {"chat_status": "invalid", "chat": []}
    return {"chat_status": "available" if messages else "unavailable", "chat": peaks,
            "chat_messages": messages}


def related(start, end, evidence):
    if not evidence:
        return {}
    out = {}
    for kind, key in (("chat", "ratio"), ("audio", "change_db"), ("replay", "interest")):
        points = [m for m in evidence.get(kind, []) if m["start"] < end and m["end"] > start]
        if points:
            out[kind] = max(points, key=lambda m: m[key])
    return out


def marker_draft(evidence, kind, time, duration):
    """Resolve a saved timeline marker into a source-clock clip range."""
    if not isinstance(evidence, dict) or not 0 <= time <= duration:
        return None
    points = evidence.get(kind)
    if not isinstance(points, list):
        return None
    marker = next((point for point in points if isinstance(point, dict)
                   and point.get("kind") == kind and point.get("time") == time), None)
    if marker is None:
        return None
    start, end = marker.get("start"), marker.get("end")
    if (kind == "viewer" and type(start) in (int, float) and type(end) in (int, float)
            and 0 <= start <= time <= end <= duration and 5 <= end - start <= 45):
        return start, end
    length = min(30, duration)
    start = min(max(0, time - 12), duration - length)
    return start, start + length


def additional_windows(windows, shortlist, evidence, limit=6):
    """Add evidence-led windows without taking places from transcript-led discovery."""
    chosen = {w["id"] for w in shortlist}
    groups = defaultdict(list)
    for w in windows:
        cues = related(w["start"], w["end"], evidence)
        for name, cue in cues.items():
            strength = cue[{"chat": "ratio", "audio": "change_db", "replay": "interest"}[name]]
            groups[name].append((strength, w))
    for items in groups.values():
        items.sort(key=lambda row: -row[0])

    added = []
    while any(groups.values()) and len(added) < limit:
        for name in ("chat", "replay", "audio"):
            if len(added) >= limit:
                break
            while groups[name]:
                _, w = groups[name].pop(0)
                if w["id"] not in chosen:
                    chosen.add(w["id"])
                    added.append(w)
                    break
    return added
