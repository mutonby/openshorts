"""Which stretches of a rendered clip use which layout, kept next to the clip.

reframe_v2 decides a layout per scene (TRACK, GENERAL, SPLIT, ...) and renders
it, and nothing downstream used to know. Captions need to: on a SPLIT scene
the two speakers sit one above the other and the seam between the halves is
the emptiest place in the frame, so that is where the captions go (OpusClip
does the same). On every other layout they stay at the bottom.

A WIDE or FIT stretch also records ``content``: the (top, bottom) frame fractions its
picture fills over the blurred backdrop, so the auto-placed hook can sit in
the blur instead of over the action (hook_placement.content_bands).

The ranges travel as a sidecar ``<clip>.layout.json`` written by the render,
because the render happens in four different places (the job pipeline, the
recut/rerender, the manual reframe and the v1 fallback, which writes none)
and a return value would have to be threaded through all of them. Times are
in the CLIP's own timeline, which is also the timeline captions are laid on.
Whoever updates a clip's metadata copies them into ``layout_ranges`` so
/api/subtitle can find them after the sidecar is gone.
"""
import json
import os

SIDECAR_SUFFIX = ".layout.json"


def sidecar_path(video_path):
    return os.fsdecode(video_path) + SIDECAR_SUFFIX


def write(video_path, ranges):
    """``ranges``: iterable of (start_s, end_s, strategy) or (start_s, end_s,
    strategy, content), ``content`` being the (top, bottom) frame fractions
    the picture fills on a layout that floats it over a blurred backdrop
    (WIDE or FIT), or None. Best effort: a failure here must never fail a render that
    already succeeded."""
    payload = entries(ranges)
    try:
        with open(sidecar_path(video_path), "w") as f:
            json.dump({"ranges": payload}, f)
    except OSError:
        pass
    return payload


def entries(ranges):
    """What ``write`` stores for ``ranges``, without writing it: a render
    that lays its hook and captions in the same pass reads its ranges here."""
    payload = []
    for r in ranges:
        s, e, layout = r[:3]
        entry = {"start": round(float(s), 3), "end": round(float(e), 3),
                 "layout": str(layout).lower()}
        band = _band(r[3] if len(r) > 3 else None)
        if band:
            entry["content"] = list(band)
        entry.update(_anchors(r[4] if len(r) > 4 else None))
        payload.append(entry)
    return payload


def read(video_path):
    """The ranges recorded for this file, or [] (no sidecar, v1 render, or
    a file that was never reframed)."""
    try:
        with open(sidecar_path(video_path)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    return normalise(data.get("ranges"))


def _band(value):
    """A valid (top, bottom) content band in frame fractions, or None."""
    try:
        top, bottom = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if 0.0 <= top < bottom <= 1.0:
        return top, bottom
    return None


# Optional per-range fractions of the frame height (0 = top) that a stacked
# layout records: ``seam`` (where its two bands meet, the hook's spot) and
# ``caption_y`` (where the captions are centred). A SPLIT is cut in half, a
# streamer stack wherever composition.py put its seam.
_ANCHORS = ("seam", "caption_y")


def _anchors(value):
    out = {}
    if isinstance(value, dict):
        for key in _ANCHORS:
            try:
                v = float(value.get(key))
            except (TypeError, ValueError):
                continue
            if 0.05 <= v <= 0.95:
                out[key] = round(v, 4)
    return out


def normalise(ranges):
    """Accept the sidecar/metadata shape or bare tuples; drop anything odd
    (an old metadata file, a hand-edited value) instead of raising. A
    ``content`` band is kept when it is valid and dropped otherwise."""
    out = []
    for r in ranges or []:
        try:
            if isinstance(r, dict):
                s, e, layout = r["start"], r["end"], r.get("layout", "")
                band = r.get("content")
                anchors = _anchors(r)
            else:
                s, e, layout = r[:3]
                band = r[3] if len(r) > 3 else None
                anchors = _anchors(r[4] if len(r) > 4 else None)
            s, e = float(s), float(e)
        except (KeyError, TypeError, ValueError):
            continue
        if e > s:
            entry = {"start": s, "end": e, "layout": str(layout).lower()}
            band = _band(band)
            if band:
                entry["content"] = list(band)
            entry.update(anchors)
            out.append(entry)
    return out


def split_ranges(ranges):
    """The stretches whose captions leave the bottom, for
    subtitles.generate_ass: (start, end) on a SPLIT's mid-frame seam, and
    (start, end, y) on a streamer stack, ``y`` being where composition.py
    put its captions (share of the height)."""
    return [(s, e) if abs(y - 0.5) < 1e-3 else (s, e, y) for s, e, y in caption_anchors(ranges)]


def caption_anchors(ranges):
    """(start, end, y) of the stretches whose captions leave the bottom: a
    SPLIT's seam (mid-frame) and a streamer stack's ``caption_y`` (its seam,
    or the blurred fill under the game). ``y`` is a share of the height;
    older STACK sidecars without one use the old fixed seam."""
    out = []
    for r in normalise(ranges):
        if r["layout"] == "split":
            out.append((r["start"], r["end"], 0.5))
        elif r["layout"] == "stack":
            out.append((r["start"], r["end"], r.get("caption_y", r.get("seam", STACK_SEAM_DEFAULT))))
    return out


def seam_of(ranges, t=0.0):
    """The stacked layout's seam (share of the height) at clip time ``t``,
    or None."""
    for r in normalise(ranges):
        if r["start"] - 1e-6 <= t < r["end"]:
            if r["layout"] == "stack":
                return r.get("seam", STACK_SEAM_DEFAULT)
            if r["layout"] == "split":
                return 0.5
            return None
    return None


# Where clips rendered before composition.py put the facecam/game seam.
STACK_SEAM_DEFAULT = 0.40


def remap(ranges, segments):
    """Carry ranges across a cut-and-concat. ``segments`` are the kept
    stretches of the SOURCE file in order ({"start", "end"}); the output is
    those segments back to back, so each range is clipped to every segment it
    overlaps and shifted to where that segment landed. This is what the fast
    rerender needs: it never reframes, so the only layout information it can
    have is the canonical clip's, seen through the new cut."""
    out = []
    offset = 0.0
    ranges = normalise(ranges)
    for seg in segments or []:
        try:
            seg_s, seg_e = float(seg["start"]), float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if seg_e <= seg_s:
            continue
        for r in ranges:
            s, e = max(r["start"], seg_s), min(r["end"], seg_e)
            if e > s:
                out.append({**r, "start": round(s - seg_s + offset, 3),
                            "end": round(e - seg_s + offset, 3)})
        offset += seg_e - seg_s
    return out
