"""Find unusual picture changes in the provider's small seek thumbnails."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import math
import time
from urllib.parse import urlsplit

import ssrf_guard


MAX_SHEETS = 24
MAX_IMAGE_BYTES = 512 * 1024
MAX_SCAN_SECONDS = 9
MAX_INTERVAL = 15


def _trusted_url(url, provider):
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        suffixes = (".ytimg.com",) if provider == "youtube" else (".cloudfront.net", ".ttvnw.net", ".jtvnw.net")
        return (parsed.scheme == "https" and host.endswith(suffixes) and parsed.port in (None, 443)
                and parsed.username is None and parsed.password is None)
    except ValueError:
        return False


def _format(formats, provider):
    options = []
    for fmt in formats:
        if not isinstance(fmt, dict) or fmt.get("protocol") != "mhtml" or fmt.get("format_note") != "storyboard":
            continue
        fps = fmt.get("fps")
        if type(fps) not in (int, float) or not 1 / MAX_INTERVAL <= fps <= 2:
            continue
        w, h, rows, cols = (fmt.get(key) for key in ("width", "height", "rows", "columns"))
        if not all(type(x) is int and 0 < x <= 512 for x in (w, h, rows, cols)):
            continue
        fragments = fmt.get("fragments")
        if (w < 32 or h < 18 or rows * cols > 200 or w * cols * h * rows > 2_000_000
                or not isinstance(fragments, list) or not 1 <= len(fragments) <= MAX_SHEETS
                or not all(isinstance(f, dict) and _trusted_url(f.get("url"), provider) for f in fragments)):
            continue
        options.append(fmt)
    # Prefer denser sampling and the least transport among equivalent levels.
    return max(options, key=lambda f: (f["fps"], -len(f["fragments"]), f["width"]), default=None)


def _sheet_bytes(url, deadline):
    import requests

    if (remaining := deadline - time.monotonic()) <= 0:
        return b""
    try:
        with ssrf_guard.guarded(), requests.Session() as session:
            session.trust_env = False
            with session.get(url, stream=True, allow_redirects=False, timeout=min(2.0, remaining)) as response:
                if response.status_code != 200:
                    return b""
                data = bytearray()
                for chunk in response.iter_content(32 * 1024):
                    if len(data) + len(chunk) > MAX_IMAGE_BYTES or time.monotonic() > deadline:
                        return b""
                    data.extend(chunk)
                return data
    except (OSError, requests.RequestException):
        return b""


def _tiles(data, width, height, rows, columns):
    import numpy as np
    from PIL import Image

    if not data:
        return []
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "WEBP", "PNG"]) as image:
            if image.width != width * columns or image.height % height or not 0 < image.height <= height * rows:
                return []
            image = image.convert("L")
            return [np.asarray(image.crop((x * width, y * height, (x + 1) * width, (y + 1) * height))
                               .resize((32, 18), Image.Resampling.BOX), dtype="float32")
                    for y in range(image.height // height) for x in range(columns)]
    except (OSError, ValueError, Image.DecompressionBombError):
        return []


def visual_points(frames, duration, interval):
    """Rank persistent changes above the surrounding picture-change baseline."""
    import numpy as np

    images = dict(frames)
    changes = {}
    for i, current in sorted(images.items()):
        previous = images.get(i - 1)
        if previous is not None and min(previous.std(), current.std()) >= 8:
            diff = current - previous
            changes[i] = float(np.abs(diff - np.median(diff)).mean())

    ranked = []
    for i, change in changes.items():
        if change < 22 or i - 1 not in changes or i + 1 not in changes:
            continue
        vicinity = [changes[j] for j in range(i - 7, i + 8) if j != i and j in changes]
        if len(vicinity) < 4:
            continue
        baseline = float(np.median(vicinity))
        if change < max(22, 1.65 * baseline, baseline + 13):
            continue
        after = images[i + 1] - images[i - 1]
        before = images[i] - images[i - 2]
        # Reject both edges of a brief flash that returns to the same shot.
        if min(np.abs(after - np.median(after)).mean(), np.abs(before - np.median(before)).mean()) < 0.57 * change:
            continue
        when = round((i - 0.5) * interval, 2)
        if 0 <= when < duration:
            strength = min(1, (change - baseline) / 55)
            ranked.append({"kind": "visual", "time": when, "start": round((i - 1) * interval, 2),
                           "end": round(min(duration, i * interval), 2), "strength": round(strength, 3)})

    points = []
    for point in sorted(ranked, key=lambda p: -p["strength"]):
        if all(abs(point["time"] - p["time"]) >= 35 for p in points):
            points.append(point)
            if len(points) >= 36:
                break
    return sorted(points, key=lambda p: p["time"])


def scan(formats, provider, duration):
    """Fetch only a bounded storyboard level. Keep the summary free of URLs/images."""
    fmt = _format(formats, provider)
    if not fmt:
        return {"status": "unavailable", "points": [], "bytes": 0, "samples": 0}
    frames = []
    fetched = 0
    interval = 1 / fmt["fps"]
    tile_count = fmt["rows"] * fmt["columns"]
    total_frames = round(duration * fmt["fps"])
    start = time.monotonic()
    deadline = start + MAX_SCAN_SECONDS
    pool = ThreadPoolExecutor(max_workers=4)
    pending = {pool.submit(_sheet_bytes, fragment["url"], deadline): i
               for i, fragment in enumerate(fmt["fragments"])}
    try:
        for future in as_completed(pending, timeout=MAX_SCAN_SECONDS):
            payload = future.result()
            fetched += len(payload)
            first = pending[future] * tile_count
            tiles = _tiles(payload, fmt["width"], fmt["height"], fmt["rows"], fmt["columns"])
            frames.extend((i, tile) for i, tile in enumerate(tiles, first) if i < total_frames)
    except TimeoutError:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    status = "partial" if 0 < len(frames) < total_frames else "available" if frames else "unavailable"
    return {"status": status, "bytes": fetched, "samples": len(frames), "expected_samples": total_frames,
            "seconds": round(time.monotonic() - start, 3), "points": visual_points(frames, duration, interval)}
