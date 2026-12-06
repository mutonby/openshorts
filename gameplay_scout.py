"""Use the retained audio to find extra gameplay ranges worth inspecting."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from gameplay_signals import scan_preview


PROBE_COUNT = 5
PROBE_BYTES = 8 * 1024 ** 2
PREVIEW_BYTES = 16 * 1024 ** 2
PREVIEW_ENCODE_TIMEOUT = 30
_SAMPLE_SECONDS = 12
_AUDIO_STEP = 0.1


class AudioScout:
    """Collect low-band and speech-band levels from the existing audio decode."""

    def __init__(self, rate):
        from scipy.signal import butter

        self.block = round(rate * _AUDIO_STEP)
        self.filters = [butter(3, band, btype="bandpass", fs=rate, output="sos").astype("float32")
                        for band in ((70, 350), (400, 1700))]
        self.state = [np.zeros((len(filt), 2), dtype="float32") for filt in self.filters]
        self.levels = []
        self.tail = np.empty(0, dtype="float32")

    def feed(self, samples):
        from scipy.signal import sosfilt

        if len(self.tail):
            samples = np.concatenate((self.tail, samples))
        count = len(samples) // self.block * self.block
        self.tail = samples[count:].copy()
        if not count:
            return
        levels = []
        for i, filt in enumerate(self.filters):
            band, self.state[i] = sosfilt(filt, samples[:count], zi=self.state[i])
            mean_square = np.mean(band.reshape(-1, self.block) ** 2, axis=1)
            levels.append(10 * np.log10(np.maximum(1e-12, mean_square)))
        self.levels.append(levels)

    def peaks(self):
        """Local transients with enough bass to warrant a video check."""
        from scipy.ndimage import median_filter
        from scipy.signal import find_peaks

        if not self.levels:
            return []
        low, voice = np.concatenate(self.levels, axis=1)
        rise = low - median_filter(low, size=71)
        bass = np.clip(low - voice, -10, 16)
        strength = rise + 0.25 * np.maximum(low + 36, 0) + 0.45 * bass
        eligible = (low >= -31) & (rise >= 11)
        scores = np.where(eligible, strength, 0)
        peaks, _ = find_peaks(np.pad(scores, 1), height=12, distance=100)
        return [{"time": round(float(i) * _AUDIO_STEP, 3), "strength": float(scores[i])} for i in peaks - 1]


def select_ranges(audio, chat, covered, nearby, duration):
    """Choose a few different parts of the source outside the original slate."""
    candidates = [
        {**point, "cue": cue}
        for cue, points in (("chat", chat), ("audio", audio))
        for point in points
        if 0 <= point["time"] < duration
        and all(not start - 4 <= point["time"] < end + 4 for start, end in covered)
    ]
    if duration < 3 or not candidates:
        return []

    def score(point):
        return 48 + min(point["participants"], 12) if point["cue"] == "chat" else point["strength"]

    ordered = sorted(candidates, key=lambda point: (-score(point), point["time"]))
    picked = []

    def take(points):
        for point in points:
            if all(abs(point["time"] - other["time"]) >= _SAMPLE_SECONDS + 2 for other in picked):
                picked.append(point)
                break

    # One lead near an already verified gameplay sequence gets a look.
    # The other passes cover the beginning, middle and end of the recording.
    take(point for point in ordered if point["cue"] == "chat")
    take(point for point in ordered if any(abs(point["time"] - prior["time"]) <= 150 for prior in nearby))
    for third in range(3):
        lo, hi = duration * third / 3, duration * (third + 1) / 3
        if all(not lo <= point["time"] < hi for point in picked):
            take(point for point in ordered if lo <= point["time"] < hi)
    while len(picked) < PROBE_COUNT:
        count = len(picked)
        take(ordered)
        if len(picked) == count:
            break

    length = min(_SAMPLE_SECONDS, duration)
    return [{**point, "start": (start := round(min(max(0, point["time"] - 0.75 * length), duration - length), 3)),
             "end": min(duration, round(start + length, 3))} for point in picked[:PROBE_COUNT]]


def inspect_ranges(directory, ranges, fetch_range, chat):
    """Fetch bounded video samples, keeping only visually checked moments."""
    spends = []
    started = time.monotonic()
    confirmed = []
    checked = 0
    if ranges:
        with tempfile.TemporaryDirectory(prefix=".gameplay-scout-", dir=directory) as scratch:
            def inspect(item):
                index, cue = item
                start, end = cue["start"], cue["end"]
                try:
                    span = fetch_range(Path(scratch, f"{index}.mkv"), start, end,
                                       bytes_limit=PROBE_BYTES, on_transfer=spends.append)
                    scanned, point = scan_preview(span.path, start, end, span.offset, chat, time.monotonic() + 6)
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    return False, None
                if point is not None and (point["event"] == "defeat" or abs(point["time"] - cue["time"]) <= 4):
                    return scanned, point
                return scanned, None

            with ThreadPoolExecutor(max_workers=min(2, len(ranges))) as pool:
                for scanned, point in pool.map(inspect, enumerate(ranges, 1)):
                    checked += int(scanned)
                    if point is not None:
                        confirmed.append(point)
    return sorted(confirmed, key=lambda point: -point["strength"]), {
        "requested_ranges": len(ranges), "checked_ranges": checked, "confirmed": len(confirmed),
        "probe_bytes": sum(spends), "seconds": round(time.monotonic() - started, 2),
    }
