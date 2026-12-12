"""Fits a proposed clip to one incident of the footage.

A model names a moment to within a second or two. In a compilation that is
enough to open on the previous fail's death screen, which is what the first
gaming exports did: the result came before the story. The hard cuts around the
proposal are measured here, on the source, and the clip is fitted between them.

``fit`` is pure. ``hard_cuts`` decodes a small copy of the stretch.
"""
import subprocess

FPS = 15
WIDTH, HEIGHT = 48, 27     # what TransNetV2 reads
CUT_PROBABILITY = 0.45
CUT_CORRELATION = 0.45     # without it: pictures either side of a cut look less alike than this
STEADY_CORRELATION = 0.80  # and each side looks like itself (an explosion does not)
SNAP_BEFORE = 2.0          # a cut this close before the proposed start is its start
LEAD_TRIM = 5.0            # a cut this soon after it ends somebody else's moment
TAIL_REACH = (3.0, 1.5)    # a cut this close before / after the proposed end is its end
MIN_LEAD = 1.5             # seconds of setup kept before the payoff, whatever the cuts
TAIL_GUARD = 0.6           # a cut sooner than this after the payoff is part of it
EDGE = 0.08                # stay this far off a cut: no frame of the other side
FRAME_SLACK = 0.05
WORD_REACH = 1.2           # how far an edge moves to finish a spoken word
FADE_DARK = 0.35           # a fade passes through a picture this much darker than both sides
FADE_REACH = 1.0           # seconds either side of the darkest picture that are compared
FADE_LIGHT = 18.0          # both sides brighter than this (0-255): a dark scene is not a fade
SAME_CUT = 0.4             # two detections this close are one cut
LOOK_CHANGE = 0.45         # colour histogram distance (0-1) of a different scene, not a zoom
INSIDE = 0.3               # a cut this close to an edge is the edge
PAD_LIMIT = 3.0            # a short moment is lengthened by at most this, or a fifth of the minimum
CONDENSE_HEAD = (0.35, 3.0, 8.0)  # setup kept of a long moment: share of the longest clip, within (s)
CONDENSE_AFTER = 2.5       # seconds kept after the payoff of a condensed moment
MIN_SKIP = 2.0             # a jump over less than this is not worth a cut
CONDENSE_MIN_SHARE = 0.25  # ...nor one where trimming would lose less than this share of the clip


def _unlike(frames, fps=FPS):
    """Hard cuts by picture correlation: the fallback without TransNetV2. It
    misses cuts between two dark pictures; it invents none from a flash."""
    import numpy as np

    n = len(frames)
    flat = np.asarray(frames, dtype="float32").reshape(n, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norms = np.maximum(np.sqrt((flat ** 2).sum(axis=1)), 1e-6)

    def alike(a, b):
        return float(flat[a] @ flat[b] / (norms[a] * norms[b]))

    found = []
    for i in range(3, n - 2):
        # Compared across the cut at two distances: a flash returns to the
        # picture it interrupted, a cut does not.
        if max(alike(i - 1, i), alike(i - 2, i + 1), alike(i - 3, i + 2)) >= CUT_CORRELATION:
            continue
        if min(alike(i - 2, i - 1), alike(i, i + 1)) < STEADY_CORRELATION:
            continue
        if not found or i - found[-1] >= round(0.4 * fps):
            found.append(i)
    return found


def _fades(frames, fps=FPS):
    """Cuts that pass through black (fade out, fade in): the darkest frame of
    the dip, when the pictures either side of it are different scenes. Neither
    TransNetV2 nor the correlation fallback reliably reports these."""
    import numpy as np

    n = len(frames)
    reach = max(2, round(FADE_REACH * fps))
    if n < 2 * reach + 1:
        return []
    light = np.asarray(frames, dtype="float32").reshape(n, -1).mean(axis=1)
    found, i = [], reach
    while i < n - reach:
        sides = min(light[i - reach], light[i + reach])
        if (sides >= FADE_LIGHT and light[i] <= FADE_DARK * sides
                and light[i] <= light[i - reach:i + reach + 1].min()
                and look_change(frames[i - reach], frames[i + reach]) >= LOOK_CHANGE / 2):
            found.append(i)
            i += reach
            continue
        i += 1
    return found


def look_change(a, b):
    """0 (same colours) to 1 (nothing in common): how different two pictures'
    colour histograms are. A zoom, a flash's aftermath or a camera turn in
    the same place stay low; night to day, or another player's game, do not."""
    import numpy as np

    def hist(picture):
        picture = np.asarray(picture, dtype="uint8").reshape(-1, 3) // 32
        codes = picture[:, 0].astype("int32") * 64 + picture[:, 1] * 8 + picture[:, 2]
        counts = np.bincount(codes, minlength=512).astype("float32")
        return counts / max(counts.sum(), 1.0)

    return float(np.abs(hist(a) - hist(b)).sum() / 2)


def _merge(*groups, fps=FPS):
    out = []
    for i in sorted(i for group in groups for i in group):
        if not out or i - out[-1] > round(SAME_CUT * fps):
            out.append(i)
    return out


def cuts_in(frames, fps=FPS):
    """Indices of the first frame after each cut in (n, 27, 48, 3) frames:
    hard cuts, and fades through black."""
    if len(frames) < 6:
        return []
    fades = _fades(frames, fps)
    try:
        from scene_detection import _predict
        chance = _predict(frames)
    except Exception:  # no torch, no weights: the proposal still gets fitted
        return _merge(_unlike(frames, fps), fades, fps=fps)
    return _merge([i + 1 for i in range(1, len(chance) - 1)
                   if chance[i] >= CUT_PROBABILITY and chance[i] >= chance[i - 1] and chance[i] > chance[i + 1]],
                  fades, fps=fps)


def decode(source, start, end, *, timeout=180):
    """(n, 27, 48, 3) uint8 frames at ``FPS`` from [start, end], or None."""
    import numpy as np

    start = max(0.0, float(start))
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{float(end) - start:.3f}",
               "-i", str(source), "-an", "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT}",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    try:
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    size = WIDTH * HEIGHT * 3
    n = len(run.stdout) // size
    if run.returncode or n < 6:
        return None
    return np.frombuffer(run.stdout[:n * size], dtype=np.uint8).reshape(n, HEIGHT, WIDTH, 3).copy()


def scene_changes(frames, fps=FPS, offset=0.0):
    """[(seconds, look change)] for every cut in the frames: how much the
    picture half a second after the cut differs from half a second before."""
    reach = max(1, round(0.5 * fps))
    out = []
    for i in cuts_in(frames, fps):
        before, after = frames[max(0, i - reach)], frames[min(len(frames) - 1, i + reach - 1)]
        out.append((round(offset + i / fps, 3), round(look_change(before, after), 3)))
    return out


def parts(start, end, cuts):
    """The stretches between the cuts inside [start, end], as [(a, b)]."""
    inner = sorted(float(cut) for cut in cuts if start + INSIDE < float(cut) < end - INSIDE)
    edges = [float(start), *inner, float(end)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def hard_cuts(source, start, end, *, timeout=180):
    """Source seconds of the cuts in [start, end]. [] when unreadable."""
    start = max(0.0, float(start))
    frames = decode(source, start, end, timeout=timeout)
    if frames is None:
        return []
    return [round(start + i / FPS, 3) for i in cuts_in(frames)]


def _finish_words(start, end, words, floor, ceiling):
    """Move an edge that falls inside a spoken word off it, never across a cut."""
    for word in words:
        if word["s"] < start < word["e"]:
            if word["s"] >= floor and start - word["s"] <= WORD_REACH:
                start = word["s"]
            elif word["e"] - start <= WORD_REACH:
                start = word["e"]
            break
    for word in words:
        if word["s"] < end < word["e"]:
            if word["e"] <= ceiling and word["e"] - end <= WORD_REACH:
                end = word["e"]
            elif end - word["s"] <= WORD_REACH:
                end = word["s"]
            break
    return start, end


def fit(start, end, payoff, *, cuts=(), words=(), duration, min_seconds, max_seconds):
    """(start, end, reason). ``reason`` is None, or why the moment cannot be a
    clip of the requested length (then the bounds are the best that was found).
    """
    start, end = max(0.0, float(start)), min(float(duration), float(end))
    payoff = min(max(float(payoff), start), end)
    cuts = sorted(float(cut) for cut in cuts)

    opening = [cut for cut in cuts if start - SNAP_BEFORE <= cut <= start + LEAD_TRIM and cut <= payoff - MIN_LEAD]
    if opening:
        start = opening[-1] + EDGE
    # The first cut after the payoff near the proposed end. In a compilation
    # the next cut is the next player: taking the cut closest to the model's
    # end ran a helicopter clip on into somebody else's death screen.
    closing = [cut for cut in cuts if max(payoff + TAIL_GUARD, end - TAIL_REACH[0]) <= cut <= end + TAIL_REACH[1]]
    if closing:
        end = closing[0] - EDGE

    floor = max([cut + EDGE for cut in cuts if cut <= start], default=0.0)
    ceiling = min([cut - EDGE for cut in cuts if cut >= end], default=float(duration))
    start, end = _finish_words(start, end, words, floor, ceiling)

    # Aim a frame inside the band: the cut is rounded to whole frames later,
    # and 14.98 seconds is not the 15 that was asked for.
    low = min_seconds + FRAME_SLACK
    high = max(low, max_seconds - FRAME_SLACK)
    if end - start > high:
        # The payoff and what follows it stay; the setup gives way.
        end = min(end, max(payoff + 2.0, start + high))
        start = max(start, end - high)
        inside = [word for word in words if word["s"] < start < word["e"]]
        if inside and inside[0]["e"] <= payoff - MIN_LEAD:
            start = inside[0]["e"]
    if end - start < low and low - (end - start) <= pad_limit(min_seconds):
        # Room on the same side of the cuts only: more of the same incident,
        # never the neighbour's footage. A little: a moment much shorter than
        # the minimum is reported short, not padded with seconds where
        # nothing happens.
        start = max(floor, start - (low - (end - start)))
        if end - start < low:
            end = min(ceiling, start + low)
    start, end = round(start, 3), round(end, 3)
    if end - start < min_seconds:
        return start, end, "too_short"
    if end - start > max_seconds:
        return start, end, "too_long"
    return start, end, None


def pad_limit(min_seconds):
    """Seconds a moment shorter than the minimum may be lengthened by."""
    return max(PAD_LIMIT, 0.2 * float(min_seconds or 0))


def condense(start, end, payoff, max_seconds, *, words=()):
    """A moment longer than ``max_seconds`` told whole: its setup, then one
    jump cut, then the run-up to the payoff and the payoff itself. Keeping
    only the last seconds before the payoff (what ``fit`` does) cut a car
    fire's start away and left thirteen seconds of a burning wreck.

    Returns (end, (jump_from, jump_to)) in source seconds, the clip running
    [start, end] minus the jump, or None when there is nothing worth leaving
    out (the moment fits, or the jump would be under MIN_SKIP)."""
    start, end, payoff = float(start), float(end), min(max(float(payoff), float(start)), float(end))
    high = float(max_seconds) - FRAME_SLACK
    if end - start <= high:
        return None
    share, shortest, longest = CONDENSE_HEAD
    head = min(max(high * share, shortest), longest)
    new_end = min(end, payoff + CONDENSE_AFTER)
    # What trimming would lose instead. A few seconds off the start is a
    # better clip than a jump of a few seconds, which reads as a stutter: on
    # an 18.5 s moment for a 15 s clip the jump was 3.5 s mid-action.
    if new_end - high - start < max(MIN_SKIP, CONDENSE_MIN_SHARE * high):
        return None
    jump_from = start + head
    jump_to = new_end - (high - head)
    # Never mid-word: the setup finishes its word, the run-up starts on one.
    for word in words:
        if word["s"] < jump_from < word["e"] and word["e"] - jump_from <= WORD_REACH:
            shift = word["e"] - jump_from
            jump_from, jump_to = word["e"], jump_to + shift
        if word["s"] < jump_to < word["e"] and jump_to - word["s"] <= WORD_REACH and word["s"] > jump_from:
            # Back to the word's start only while the told clip still fits
            # the maximum; otherwise the run-up starts after that word.
            if (jump_from - start) + (new_end - word["s"]) <= high:
                jump_to = word["s"]
            else:
                jump_to = word["e"]
    if jump_to - jump_from < MIN_SKIP or payoff - jump_to < MIN_LEAD or jump_to >= new_end:
        return None
    new_end, jump_from, jump_to = round(new_end, 3), round(jump_from, 3), round(jump_to, 3)
    if (jump_from - start) + (new_end - jump_to) > float(max_seconds):
        return None
    return new_end, (jump_from, jump_to)
