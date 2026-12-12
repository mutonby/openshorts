"""Local gameplay evidence from the video ranges already fetched for review."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np


_GTA_VI = re.compile(r"\b(?:gta|grand\s+theft\s+auto)\s*[:–-]?\s*(?:6|vi)\b", re.I)
_FPS = 4
_WIDTH, _HEIGHT = 384, 216
FRAME_SIZE = (_WIDTH, _HEIGHT)
_AUDIO_RATE = 4000
_AUDIO_STEP = 0.1
_MAX_WINDOWS = 10
_MAX_SECONDS = 60
_REVIEW_BUDGET = 18


def profile_for(title):
    """Enable the GTA VI profile only for a source identified as that game."""
    return "gta_vi" if _GTA_VI.search(str(title or "")) else None


def _read(path, start, length, args, deadline):
    remaining = min(8.0, deadline - time.monotonic())
    if remaining <= 0:
        return b""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-ss", f"{start:.4f}",
         "-t", f"{length:.4f}", "-i", str(path), *args, "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=remaining,
    )
    return out.stdout


def _minimap(frame):
    """GTA VI tints the pursuit minimap red and blue in the default HUD."""
    b, g, r = frame[182:202, 12:54].astype(np.int16).transpose(2, 0, 1)
    red = (r - g >= 19) & (r - b >= 13) & (r >= 63)
    blue = (b - r >= 23) & (b - g >= 13) & (b >= 67)
    if red.mean() >= 0.70:
        return "red"
    if blue.mean() >= 0.70:
        return "blue"
    return None


@lru_cache(maxsize=1)
def _defeat_templates():
    """Small text masks generated with the bundled Montserrat font."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    path = Path(__file__).with_name("fonts") / "Montserrat-ExtraBold.ttf"
    font = ImageFont.truetype(path, 100)
    text = "wasted"
    x, y, right, bottom = font.getbbox(text)
    mask = Image.new("L", (right - x, bottom - y))
    ImageDraw.Draw(mask).text((-x, -y), text, font=font, fill=255)
    return [cv2.copyMakeBorder(np.asarray(mask.resize((width, height), Image.Resampling.LANCZOS)),
                               2, 2, 2, 2, cv2.BORDER_CONSTANT)
            for width in (132, 140, 148) for height in (30, 33, 36)]


def _defeat_frame(frame):
    import cv2

    r, g, b = frame[35:182, 90:345, ::-1].astype("int16").transpose(2, 0, 1)
    tinted = ((r - g > 35) & (r - b > 19)).mean() >= 0.38
    dark = (r.mean() + g.mean() + b.mean()) / 3 < 22
    if not (tinted or dark):
        return False
    r, g, b = frame[84:134, 102:282, ::-1].astype("int16").transpose(2, 0, 1)
    if tinted:
        letters = (r >= 200) & (g >= 190) & (b >= 185) & (r - np.minimum(g, b) < 66)
    else:
        letters = (r >= 87) & (r - g >= 43) & (r - b >= 20) & (g < 90)
    if not 0.06 <= letters.mean() <= 0.48:
        return False
    mask = letters.astype("uint8") * 255
    return any(cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED).max() >= 0.58
               for template in _defeat_templates())


def defeat(frames, start, end, chat):
    """The defeat title persists in the centre over the game's red transition."""
    streak = 0
    for i, frame in enumerate(frames):
        streak = streak + 1 if _defeat_frame(frame) else 0
        if streak == _FPS:
            when = round(start + (i - streak + 1) / _FPS, 3)
            viewers = max((p["participants"] for p in chat if abs(p["time"] - when) <= 3), default=0)
            return {"kind": "gameplay", "event": "defeat", "time": when, "start": max(start, when - 1),
                    "end": min(end, when + 1), "strength": 0.86 if viewers else 0.72,
                    "impact_db": 0, "chatters": viewers}
    return None


@dataclass(frozen=True)
class PursuitFrame:
    minimap: str | None
    coverage: float
    warm: np.ndarray
    nearby: np.ndarray
    hot_core: np.ndarray
    gray: np.ndarray


def pursuit_frame(frame):
    """Extract the small grids shared by the VOD and live pursuit checks."""
    import cv2

    picture = frame[28:181, 88:350]
    b, g, r = picture.astype(np.int16).transpose(2, 0, 1)
    warm = (r >= 170) & (g >= 72) & (r - g >= 20) & (g - b >= 14) & (r - b >= 55)
    bright = (r >= 220) & (g >= 110) & (g - b >= 24) & (r - b >= 75)
    grid = cv2.resize(warm.astype("float32"), (21, 13), interpolation=cv2.INTER_AREA)
    hot = cv2.resize(bright.astype("float32"), (21, 13), interpolation=cv2.INTER_AREA)
    # Nearby tiles keep a pan across a light already in view from becoming an impact.
    nearby = cv2.dilate(grid, np.ones((3, 3), dtype="uint8"))
    gray = cv2.cvtColor(cv2.resize(picture, (36, 20), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.int16)
    return PursuitFrame(_minimap(frame), float(warm.mean()), grid, nearby, cv2.blur(hot, (3, 3)), gray)


def pursuit_flash(frames, index, *, live=False):
    """Require a localized flash, sustained bright core and alternating pursuit tint."""
    import cv2

    if index < _FPS or index + 2 >= len(frames):
        return None
    frame = frames[index]
    states = [sample.minimap for sample in frames[max(0, index - 2 * _FPS):index + 2 * _FPS + 1]]
    if (states.count("red") < 2 or states.count("blue") < 2
            or np.abs(frame.gray - frames[index - 1].gray).mean() >= 60
            or max(sample.coverage for sample in frames[max(0, index - 3 * _FPS):index + 3]) >= 0.20):
        return None
    previous = np.maximum.reduce([sample.nearby for sample in frames[index - _FPS:index]])
    local = cv2.blur(np.maximum(frame.warm - previous, 0), (3, 3))
    row, col = np.unravel_index(local.argmax(), local.shape)
    strength = float(local[row, col])
    if strength < (0.28 if live else 0.24) or frame.hot_core[row, col] < 0.035:
        return None
    # Live capture needs a stronger interior cue before it writes a replay.
    # Edge reflections are particularly common during fast camera movement.
    if live and (row in (0, local.shape[0] - 1) or col in (0, local.shape[1] - 1)):
        return None
    nearby = (slice(max(0, row - 1), row + 2), slice(max(0, col - 1), col + 2))
    return strength if frames[index + 1].hot_core[nearby].max() >= 0.065 else None


def _flashes(frames):
    samples = [pursuit_frame(frame) for frame in frames]
    return [(i / _FPS, strength) for i in range(_FPS, len(samples) - 2)
            if (strength := pursuit_flash(samples, i)) is not None]


def _impacts(path, start, length, deadline):
    """Low-frequency onsets in the same preview. Positions remain clip-relative."""
    from scipy.ndimage import median_filter
    from scipy.signal import butter, sosfilt

    raw = _read(path, start, length, ["-map", "0:a:0", "-ac", "1", "-ar", str(_AUDIO_RATE), "-f", "s16le"],
                deadline)
    samples = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768
    block = round(_AUDIO_RATE * _AUDIO_STEP)
    if len(samples) < 10 * block:
        return ()
    band = butter(3, [70, 350], btype="bandpass", output="sos", fs=_AUDIO_RATE)
    low = sosfilt(band, samples[:len(samples) // block * block]).reshape(-1, block)
    level = 10 * np.log10(np.maximum(1e-12, np.mean(low ** 2, axis=1)))
    rise = level - median_filter(level, size=31, mode="nearest")
    return [(float(i * _AUDIO_STEP), float(rise[i]))
            for i in np.flatnonzero((level >= -36) & (rise >= 5.5))]


def corroborate(flashes, impacts, start, end, chat):
    """Match pursuit flashes with sound or independently aligned chat."""
    points = []
    for relative, visual in flashes:
        when = start + relative
        if when >= end:
            continue
        sound = max((rise for at, rise in impacts if abs(at - relative) <= 0.5), default=0)
        viewers = max((point["participants"] for point in chat if abs(point["time"] - when) <= 3), default=0)
        if not sound and not viewers:
            continue
        # A lamp, menu or regular driving can change the picture. Reward a
        # coincident short game-audio surge or several distinct chat reactions.
        strength = (0.36 * min(1.0, visual / 0.55) + 0.42 * min(1.0, sound / 12)
                    + (0.22 if viewers else 0))
        points.append({
            "kind": "gameplay", "event": "pursuit_impact", "time": round(when, 3),
            "start": round(max(start, when - 1), 3), "end": round(min(end, when + 1), 3),
            "strength": round(strength, 3), "impact_db": round(sound, 1), "chatters": viewers,
        })
    return max(points, key=lambda p: p["strength"], default=None)


def scan_preview(path, start, end, origin, chat, deadline):
    """Inspect a bounded, already available preview. A missing cue is optional."""
    length = end - start
    if not 2 <= length <= _MAX_SECONDS + 0.01 or start < origin or not path.is_file():
        return False, None
    try:
        raw = _read(path, start - origin, length,
                    ["-an", "-vf", f"fps={_FPS},scale={_WIDTH}:{_HEIGHT}:flags=area", "-filter_threads", "1",
                     "-frames:v", str(math.ceil(length * _FPS)), "-pix_fmt", "bgr24", "-threads", "1",
                     "-f", "rawvideo"], deadline)
        frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, _HEIGHT, _WIDTH, 3)
        outcome = defeat(frames, start, end, chat)
        if outcome is not None:
            return True, outcome
        flashes = _flashes(frames)
        if flashes:
            try:
                impacts = _impacts(path, start - origin, length, deadline)
            except (OSError, subprocess.SubprocessError):
                impacts = ()
            return True, corroborate(flashes, impacts, start, end, chat)
        return bool(len(frames)), None
    except (OSError, ValueError, subprocess.SubprocessError):
        return False, None


def attach(clip, point):
    clip["hype"]["signals"]["gameplay"] = point
    label = event_label(point)
    reason = f"{label} with chat reaction" if point["chatters"] else f"{label} on screen"
    clip["assessment"]["reasons"].append(reason)


def event_label(point):
    return "Defeat screen" if point["event"] == "defeat" else "Pursuit impact"


def review(shorts, preview_path, profile, chat):
    """Attach at most one confirmed cue per preview and merge overlapping markers."""
    began = time.monotonic()
    deadline = began + _REVIEW_BUDGET

    def examine(clip):
        start, end = clip["start"], clip["end"]
        if end - start > _MAX_SECONDS:
            peak = clip["hype"].get("peak") or (start + end) / 2
            start = min(max(start, peak - _MAX_SECONDS / 2), end - _MAX_SECONDS)
            end = start + _MAX_SECONDS
        return scan_preview(preview_path(clip["hype_slot"]), start, end, clip["preview_origin"], chat, deadline)

    points = []
    checked = 0
    shortlist = shorts[:_MAX_WINDOWS]
    if shortlist:
        with ThreadPoolExecutor(max_workers=min(len(shortlist), 2)) as pool:
            for clip, (scanned, point) in zip(shortlist, pool.map(examine, shortlist)):
                checked += int(scanned)
                if point is not None:
                    attach(clip, point)
                    points.append(point)

    unique = []
    for point in sorted(points, key=lambda p: -p["strength"]):
        if all(abs(point["time"] - p["time"]) > 4 for p in unique):
            unique.append(point)
    return sorted(unique, key=lambda point: point["time"]), {
        "profile": profile, "windows": checked, "requested_windows": len(shortlist),
        "seconds": round(time.monotonic() - began, 2),
    }
