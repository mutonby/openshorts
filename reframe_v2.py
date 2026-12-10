"""Reframe engine v2: analyze in Python, render natively in ffmpeg.

v1 decodes every frame at full resolution in OpenCV, crops/resizes in numpy
and pipes raw frames back into ffmpeg. v2 splits that into:

  1. ANALYSIS — one ffmpeg-decoded pass at <=640px feeding the same detectors
     and the same SmoothedCameraman/SpeakerTracker state machines as v1, so
     the resulting camera trajectory (crop x per frame) is equivalent.
  2. RENDER — one ffmpeg process per scene doing decode -> dynamic crop
     (sendcmd) -> scale -> encode natively (TRACK scenes), or the blurred
     background filtergraph (GENERAL scenes); segments are then concatenated
     with stream copy and the audio mapped straight from the source clip.

No raw-frame piping, no second full-res decode, one less intermediate encode.
Callers must treat any exception as "fall back to the v1 loop".

Pure helpers (sendcmd/concat generation, scene slicing) have no heavy imports
so they stay unit-testable in CI.
"""
import os
import subprocess
import tempfile

import active_speaker
import gpu_decode
import gpu_render
import camera_inset
import punch_in
import screencast_layout
import layout_ranges
import split_layout
from ffmpeg_utils import (video_encode_args, blurred_backdrop, escape_filter_value,
                          QUALITY_FAST, METADATA_SCRUB)

ANALYSIS_MAX_WIDTH = 640


# Short-form platforms (TikTok / Reels / Shorts) expect a 1080-wide vertical
# upload; anything smaller is treated as low quality and re-encoded from the
# already-soft source. The crop region is whatever the source height allows, so
# a 720p input yields a 406x720 crop — we scale that up to the delivery floor
# rather than shipping sub-HD. Sources that already exceed it are left alone
# (never downscale quality the user supplied).
DELIVERY_MIN_WIDTH = 1080


# --- pure helpers (CI-testable) --------------------------------------------

def delivery_size(orig_w, orig_h, aspect_ratio):
    """Output (width, height) for a reframe of this source.

    Picks the largest crop the source allows, then upscales to
    ``DELIVERY_MIN_WIDTH`` if that crop is narrower. Both dimensions come back
    even (x264/NVENC reject odd ones).
    """
    out_h = orig_h
    out_w = int(out_h * aspect_ratio)
    if out_w > orig_w:
        out_w = orig_w
        out_h = int(out_w / aspect_ratio)

    if out_w < DELIVERY_MIN_WIDTH:
        out_w = DELIVERY_MIN_WIDTH
        out_h = int(round(out_w / aspect_ratio))

    return out_w + (out_w % 2), out_h + (out_h % 2)


def source_already_fits(orig_w, orig_h, aspect_ratio, tol=0.01):
    """True when the source is already at (or past) the target aspect.

    Such a source has no width to throw away, so every layout that rearranges
    the frame is a downgrade: GENERAL puts it in a blurred bed, SPLIT stacks
    two crops of an already-narrow frame, SCREENCAST/INSET carve panels out of
    it. TRACK is the only one that leaves it alone — its crop is the whole
    frame — so a vertical upload should pass straight through.
    """
    return orig_w / float(orig_h) <= aspect_ratio * (1 + tol)


def dedupe_sendcmd_lines(xs, fps, target="crop@c"):
    """sendcmd lines setting crop x per frame, deduped to change-points.

    Timestamps are relative to the segment (the render seeks per scene).
    """
    lines = []
    prev = None
    for i, x in enumerate(xs):
        if x != prev:
            lines.append(f"{i / fps:.4f} {target} x {x};")
            prev = x
    return lines


def scene_frame_ranges(scene_boundaries, strategies, total_frames):
    """Clamp scene (start, end) frame ranges to the decoded frame count,
    dropping empty ranges. Each range keeps its strategy so later indices
    can't misalign when a range is dropped."""
    ranges = []
    for i, (start_f, end_f) in enumerate(scene_boundaries):
        strategy = strategies[i] if i < len(strategies) else 'TRACK'
        start_f = max(0, min(start_f, total_frames))
        end_f = max(start_f, min(end_f, total_frames))
        if end_f > start_f:
            ranges.append((start_f, end_f, strategy))
    return ranges


def concat_list_content(segment_paths):
    # Single quotes per concat-demuxer spec; our paths are tempfile-generated
    # (no quotes in them).
    return "".join(f"file '{p}'\n" for p in segment_paths)


# How much of the frame height the real content should fill in GENERAL layout.
#
# Fitting a 16:9 source to the full output width leaves it 608px tall in a
# 1920px frame — the content is 32% of the screen and 68% is blurred filler.
# That reads as a thumbnail floating in soup, and it is what a GENERAL scene
# looked like in real delivered clips (audited 26-jul-2026).
#
# Scaling the content up and letting the sides overflow trades width for
# presence, and the trade has to stay conservative: GENERAL is chosen for group
# shots and landscapes, exactly the material where cropping the sides cuts
# someone out of frame. At 0.42 a 16:9 source keeps ~76% of its width while
# going from 32% to 42% of the frame height. 0.55 was tried and rejected — it
# reaches 55% height but throws away 42% of the width.
#
# GENERAL_CONTENT_HEIGHT_RATIO=0.32 restores the old full-width behaviour.
GENERAL_CONTENT_HEIGHT_RATIO = float(
    os.environ.get("GENERAL_CONTENT_HEIGHT_RATIO", "0.42"))


def full_width_content_height(orig_w, orig_h, out_w):
    """Height the source fills when its FULL width is kept (even)."""
    fg_h = int(round(out_w * orig_h / float(orig_w)))
    return fg_h + (fg_h % 2)


def _wide_crop(input_video, orig_w, orig_h, out_w, out_h, start_f, end_f, focus):
    """The columns an automatic WIDE scene without a narrow reading area shows
    (screencast_layout.wide_crop), centred on the scene's motion, else on the
    shot check's reading area, else on the frame. None keeps the whole width.
    The motion probe is a refinement: if it fails the scene still renders."""
    probe = screencast_layout.wide_crop(orig_w, orig_h, out_w, out_h)
    if not probe:
        return None
    centre = None
    try:
        centre = screencast_layout.wide_action_centre(
            input_video, start_f, end_f, probe[1] / float(orig_w))
    except Exception as e:
        print(f"   ⚠️ WIDE motion probe failed ({e}); centring the crop.")
    if centre is None:
        centre = (focus[0] + focus[1]) / 2.0 if focus else 0.5
    return screencast_layout.wide_crop(orig_w, orig_h, out_w, out_h, centre)


def general_filtergraph(out_w, out_h, content_h=None, orig_w=None, orig_h=None):
    """Blurred-background 'general shot' layout: bg fills the frame (centre-
    cropped, blurred), fg is scaled to a readable share of the height and
    centred, overflowing the sides rather than floating small in the middle.

    ``content_h`` overrides the height ratio. Passing the full-width height
    turns the side-cropping off entirely, which is what a scene full of charts
    or spreadsheets needs: the default 0.42 ratio buys presence by throwing away
    ~24% of the width, and on that material the discarded columns are the point.

    ``orig_w``/``orig_h`` floor the foreground at the height where the source
    fills the output width. The 0.42 ratio buys presence on a LANDSCAPE source
    by overflowing the sides; on a portrait one the same number is a shrink —
    an already-9:16 upload came back as a 453px sliver floating over a blurred
    copy of itself. Filling the width is the floor, never the target.
    """
    fg_h = content_h if content_h else int(out_h * GENERAL_CONTENT_HEIGHT_RATIO)
    if orig_w and orig_h:
        fg_h = max(fg_h, full_width_content_height(orig_w, orig_h, out_w))
    fg_h += fg_h % 2
    return (
        f"[0:v]split=2[bga][fga];"
        f"[bga]{blurred_backdrop(out_w, out_h, 12)}[bg];"
        # Scale by HEIGHT, then trim any overflow to the output width. crop
        # centres by default, and min() makes it a no-op when the scaled source
        # is already narrower than the frame (portrait/square sources).
        f"[fga]scale=-2:{fg_h},crop=w=min(iw\\,{out_w}):h=ih[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y=(H-h)/2,setsar=1[v]"
    )


# --- analysis ---------------------------------------------------------------

def apply_crop_overrides(xs, strategies, scene_boundaries, overrides,
                         crop_w, orig_w, orig_h=None, splits=None):
    """Frame the scenes the user positioned by hand.

    ``overrides`` maps a scene index to either

      * a number — the crop CENTRE as a fraction of the source width, giving a
        single locked 9:16 window for that scene; or
      * ``{"top": v, "bottom": v}`` — two centres, stacking those two regions
        one above the other (the SPLIT layout). Each half is either a bare
        fraction (horizontal only) or ``{"x": f, "y": f}``; SPLIT crops are
        SHORTER than the source, so they carry a vertical centre too.

    Fractions travel instead of pixels because the editor knows where it
    dropped the rectangle, not the source's dimensions, and the same number
    survives a source re-encode at another resolution.

    A hand-framed scene overrides its automatic verdict outright: the single
    form forces TRACK so a scene the detector had sent to GENERAL (blurred
    background) comes back to a vertical crop, and the split form writes
    straight into ``splits``, so the user can stack a scene the detector never
    proposed — no dependency on SPLIT_LAYOUT being switched on.

    Runs after every automatic pass, including the ALTERNATE writes, so a
    manual choice always wins. Unknown scene indices and malformed values are
    skipped rather than rejected: a stale editor tab must not fail the render.
    """
    max_x = max(0, orig_w - crop_w)

    def to_x(fraction):
        return max(0, min(int(round(float(fraction) * orig_w - crop_w / 2)), max_x))

    for raw_idx, value in (overrides or {}).items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if not 0 <= idx < len(scene_boundaries):
            continue
        start_f, end_f = scene_boundaries[idx]
        end_f = min(end_f, len(xs))
        if end_f <= start_f:
            continue

        if isinstance(value, dict):
            # Split: the halves are centres in SOURCE PIXELS, which is what
            # split_filtergraph expects — unlike the single-crop path, there is
            # no crop window to offset by.
            # split_geometry reads centre[0]/centre[1]: each half is a POINT,
            # not a horizontal position, because its crop is shorter than the
            # source and has to be placed vertically as well.
            def point(half):
                if isinstance(half, dict):
                    fx, fy = float(half['x']), float(half.get('y', 0.5))
                else:
                    fx, fy = float(half), 0.5
                return (fx * orig_w, fy * orig_h)

            try:
                centres = (point(value['top']), point(value['bottom']))
            except (KeyError, TypeError, ValueError):
                continue
            if splits is None or not orig_h:
                continue
            splits[start_f] = centres
            strategies[idx] = 'SPLIT'
            continue

        try:
            x = to_x(value)
        except (TypeError, ValueError):
            continue
        xs[start_f:end_f] = [x] * (end_f - start_f)
        strategies[idx] = 'TRACK'
        # A scene taken over by a single locked crop must not also carry a
        # stale split recipe from the detector.
        if splits is not None:
            splits.pop(start_f, None)

    return xs, strategies


# Layouts whose crop is fixed for the whole scene: no camera trajectory.
_STATIC_LAYOUTS = ('GENERAL', 'SPLIT', 'SCREENCAST', 'WIDE', 'INSET', 'ALTERNATE')

# Decode only the frames the trajectory runs a detector on (see
# _detection_frames). SPARSE_TRAJECTORY=0 pipes every frame again.
SPARSE_TRAJECTORY = os.environ.get("SPARSE_TRAJECTORY", "1").strip() != "0"


class _SparseMismatch(Exception):
    """The sparse pass did not see the frames it expected; redo it in full."""


def _analysis_size(orig_w, orig_h):
    small_w = min(ANALYSIS_MAX_WIDTH, orig_w)
    if small_w % 2:
        small_w -= 1
    small_h = max(int(orig_h * small_w / orig_w), 2)
    if small_h % 2:
        small_h += 1
    return small_w, small_h


def _walk_scenes(scenes_boundaries, scene_strategies, n_frames):
    """(frame_number, scene_index, strategy) for every frame, advancing through
    the scenes exactly like the trajectory loop does."""
    current = 0
    for frame_number in range(n_frames):
        if current < len(scenes_boundaries):
            _start_f, end_f = scenes_boundaries[current]
            if frame_number >= end_f and current < len(scenes_boundaries) - 1:
                current += 1
        strategy = (scene_strategies[current]
                    if current < len(scene_strategies) else 'TRACK')
        yield frame_number, current, strategy


def _detection_frames(scenes_boundaries, scene_strategies, n_frames, stride,
                      cut_reset):
    """Frame numbers the trajectory loop hands a detector, in order.

    Every other frame only advances the camera's smoothing, which never looks
    at pixels. With DETECT_STRIDE=4 that is three frames in four, and none at
    all in the scenes with a fixed crop."""
    frames = []
    for frame_number, current, strategy in _walk_scenes(
            scenes_boundaries, scene_strategies, n_frames):
        if strategy in _STATIC_LAYOUTS:
            continue
        is_scene_start = (current < len(scenes_boundaries)
                          and frame_number == scenes_boundaries[current][0])
        if frame_number % stride == 0 or (is_scene_start and cut_reset):
            frames.append(frame_number)
    return frames


def select_expr(frames, stride):
    """ffmpeg select= expression true exactly on ``frames`` (sorted, unique).

    Runs of stride-aligned frames ``stride`` apart collapse into one
    between()*not(mod()) term so a long clip stays a short expression."""
    terms = []
    i = 0
    while i < len(frames):
        j = i
        if frames[i] % stride == 0:
            while j + 1 < len(frames) and frames[j + 1] == frames[j] + stride:
                j += 1
        if j - i >= 2:
            terms.append(f"between(n,{frames[i]},{frames[j]})*not(mod(n,{stride}))")
        else:
            j = i
            terms.append(f"eq(n,{frames[i]})")
        i = j + 1
    return gpu_decode.any_of(terms)


def _trajectory_loop(next_frame, sparse, n_frames, scenes_boundaries,
                     scene_strategies, orig_w, scale, cameraman, tracker):
    """v1's per-frame decision loop. ``next_frame()`` returns the next decoded
    frame (None at the end). Dense: one call per frame, the loop ends with the
    stream. Sparse: ``n_frames`` iterations and a call only where a detector
    runs (``next_frame(frame_number)``)."""
    import main as m

    xs = []
    frame_number = 0
    current_scene_index = 0
    while not sparse or frame_number < n_frames:
        frame = None
        if not sparse:
            frame = next_frame()
            if frame is None:
                break

        if current_scene_index < len(scenes_boundaries):
            start_f, end_f = scenes_boundaries[current_scene_index]
            if frame_number >= end_f and current_scene_index < len(scenes_boundaries) - 1:
                current_scene_index += 1

        strategy = (scene_strategies[current_scene_index]
                    if current_scene_index < len(scene_strategies) else 'TRACK')

        # SPLIT, SCREENCAST and WIDE crops are static (fixed boxes for the
        # whole scene), so like GENERAL they need no camera trajectory.
        # ALTERNATE gets one written in after this pass.
        if strategy in _STATIC_LAYOUTS:
            cameraman.current_center_x = orig_w / 2
            cameraman.target_center_x = orig_w / 2
            xs.append(None)
        else:
            is_scene_start = (
                current_scene_index < len(scenes_boundaries)
                and frame_number == scenes_boundaries[current_scene_index][0])
            cut = is_scene_start and m.SCENE_CUT_RESET
            if cut:
                # New shot: forget the old subject and cut to the new one
                # (see SmoothedCameraman.begin_scene).
                tracker.reset()
                cameraman.begin_scene()

            if frame_number % m.DETECT_STRIDE == 0 or cut:
                if sparse:
                    frame = next_frame(frame_number)
                candidates = m.detect_face_candidates(frame)
                for cand in candidates:
                    cand['box'] = [int(v * scale) for v in cand['box']]
                    cand['score'] = cand['box'][2] * cand['box'][3]
                target_box = tracker.get_target(candidates, frame_number, orig_w)
                if target_box:
                    cameraman.update_target(target_box)
                elif frame_number % m.YOLO_FALLBACK_STRIDE == 0 or cut:
                    person_box = m.detect_person_yolo(frame)
                    if person_box:
                        cameraman.update_target([int(v * scale) for v in person_box])

            x1, _y1, _x2, _y2 = cameraman.get_crop_box(force_snap=is_scene_start)
            xs.append(x1)

        frame_number += 1
    return xs


def _read_frame(stream, frame_bytes, shape):
    import numpy as np
    buf = stream.read(frame_bytes)
    if len(buf) < frame_bytes:
        return None
    return np.frombuffer(buf, dtype=np.uint8).reshape(shape)


def _sparse_trajectory(input_video, n_frames, on_gpu, small_w, small_h,
                       scenes_boundaries, scene_strategies, orig_w, scale,
                       cameraman, tracker):
    """The trajectory decoding only the detector's frames (plus the last one,
    and anything past it, to prove the clip has exactly ``n_frames``)."""
    import main as m

    wanted = _detection_frames(scenes_boundaries, scene_strategies, n_frames,
                               m.DETECT_STRIDE, m.SCENE_CUT_RESET)
    piped = sorted(set(wanted) | {n_frames - 1})
    expr = gpu_decode.any_of([select_expr(piped, m.DETECT_STRIDE), f"gte(n,{n_frames})"])
    chain = f"scale={small_w}:{small_h}"
    vf = (f"select='{expr}',{gpu_decode.DOWNLOAD},{chain}" if on_gpu
          else f"select='{expr}',{chain}")
    frame_bytes = small_w * small_h * 3
    shape = (small_h, small_w, 3)
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", *gpu_decode.input_args(on_gpu),
         "-i", input_video, "-vf", vf, "-fps_mode", "passthrough",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_bytes * 4)
    queue = iter(piped)

    def next_frame(frame_number):
        expected = next(queue, None)
        if expected != frame_number:
            raise _SparseMismatch(f"asked frame {frame_number}, stream has {expected}")
        frame = _read_frame(proc.stdout, frame_bytes, shape)
        if frame is None:
            raise _SparseMismatch(f"stream ended before frame {frame_number}")
        return frame

    try:
        xs = _trajectory_loop(next_frame, True, n_frames, scenes_boundaries,
                              scene_strategies, orig_w, scale, cameraman, tracker)
        for frame_number in queue:  # the last frame, when no detector wanted it
            if _read_frame(proc.stdout, frame_bytes, shape) is None:
                raise _SparseMismatch(f"stream ended before frame {frame_number}")
        if proc.stdout.read(1):
            raise _SparseMismatch(f"clip has more than {n_frames} frames")
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    return xs


def _analyze_trajectory(input_video, scenes_boundaries, scene_strategies,
                        fps, orig_w, orig_h, cameraman, tracker):
    """Replays v1's per-frame decision loop on a downscaled ffmpeg-decoded
    stream. Returns xs: crop x per frame (None on GENERAL frames).

    When the scene pass counted the clip's frames, only the frames a detector
    looks at are decoded and scaled (on the card when it can): same frames,
    same detector calls, same xs. Anything unexpected restores the camera and
    tracker and runs the full pass, itself on the card when it can."""
    import copy

    small_w, small_h = _analysis_size(orig_w, orig_h)
    scale = orig_w / small_w
    n_frames = gpu_decode.decoded_frames(input_video) if SPARSE_TRAJECTORY else None
    on_card = gpu_decode.usable(input_video)
    saved = copy.deepcopy(cameraman.__dict__), copy.deepcopy(tracker.__dict__)

    def restore():
        cameraman.__dict__.clear()
        cameraman.__dict__.update(copy.deepcopy(saved[0]))
        tracker.__dict__.clear()
        tracker.__dict__.update(copy.deepcopy(saved[1]))

    if n_frames:
        for on_gpu in ([True, False] if on_card else [False]):
            try:
                xs = _sparse_trajectory(input_video, n_frames, on_gpu, small_w, small_h,
                                        scenes_boundaries, scene_strategies, orig_w,
                                        scale, cameraman, tracker)
                gpu_decode.note(on_gpu)
                return xs
            except _SparseMismatch as e:
                print(f"   ⚠️ Sparse trajectory pass ({'GPU' if on_gpu else 'CPU'}): {e}")
                if on_gpu:
                    gpu_decode.note(True, failed=True)
                restore()

    # Every frame, as before; decoded on the card when it can (same frames).
    # A card decode that does not end cleanly is thrown away and redone.
    for on_gpu in ([True, False] if on_card and not n_frames else [False]):
        frame_bytes = small_w * small_h * 3
        proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", *gpu_decode.input_args(on_gpu),
             "-i", input_video,
             "-vf", gpu_decode.vf(f"scale={small_w}:{small_h}", on_gpu),
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=frame_bytes * 4)
        try:
            xs = _trajectory_loop(
                lambda: _read_frame(proc.stdout, frame_bytes, (small_h, small_w, 3)),
                False, None, scenes_boundaries, scene_strategies, orig_w, scale,
                cameraman, tracker)
        finally:
            proc.stdout.close()
            rc = proc.wait()
        if not on_gpu:
            return xs
        if rc == 0 and xs:
            gpu_decode.note(True)
            return xs
        gpu_decode.note(True, failed=True)
        print("   ⚠️ GPU trajectory decode failed, decoding on the CPU")
        restore()


# --- render -----------------------------------------------------------------

def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE, timeout=1800)


def _run_segment(input_video, ss, dur, extra_inputs, graph, out_label, seg_path):
    """Encode one scene. The clip is decoded on the card when it can
    (gpu_decode: the same frames, so the same segment) and on the CPU if that
    ffmpeg fails."""
    def build(on_gpu):
        on_gpu = on_gpu and gpu_decode.graph_ok(graph)
        return [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{ss:.4f}", "-t", f"{dur:.4f}",
            *gpu_decode.input_args(on_gpu), "-i", input_video, *extra_inputs,
            "-filter_complex", gpu_decode.graph(graph, on_gpu), "-map", out_label,
            *video_encode_args(QUALITY_FAST), "-an", seg_path,
        ]

    def runner(cmd):
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              timeout=1800)

    result = gpu_decode.run(build, runner, path=input_video)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, result.args,
                                            result.stdout, result.stderr)


def screen_ranges(input_video, scenes, fps, strategies):
    """Which stretches of this clip show a screen, for a screencast job.

    This call is what SCREENCAST_LAYOUT=1 was missing until 6-oct-2026: the
    flag was set (by ``layouts=["screencast"]`` or the layout picker) and
    nothing ever asked for the ranges, so every screen shot fell through to the
    face classifier's TRACK/GENERAL. When the shot check cannot answer, the
    scenes the classifier sent to GENERAL are taken as the screen: the job was
    declared a screencast, and an explicit choice must not silently render
    the blurred-strip layout it was chosen to avoid.
    """
    ranges = screencast_layout.detect_content_ranges(input_video, scenes, fps)
    if ranges is None:
        ranges = screencast_layout.fallback_ranges(scenes, strategies, fps)
        print(f"   🖥️ Screen check unavailable — {len(ranges)} face-less "
              f"scene(s) treated as the screen")
    return ranges


def encode_scenes(input_video, specs, orig_w, orig_h, out_w, out_h, fps,
                  workdir, logo, final_output_video):
    """Encode the scene specs into ``final_output_video`` with the clip's audio.

    The whole clip in one pass on the card when it can (gpu_render);
    otherwise one ffmpeg per scene and a concat, as always."""
    if logo:
        import main as m

    video_in = None
    if gpu_render.usable(input_video):
        gpu_out = os.path.join(workdir, "gpu.mp4")
        mark = None
        if logo:
            mark = {"path": logo,
                    "x": int(out_w * m.WATERMARK_MARGIN_RATIO),
                    "y": int(out_h * m.WATERMARK_Y_RATIO),
                    "w": max(80, int(out_w * m.WATERMARK_WIDTH_RATIO)),
                    "opacity": m.WATERMARK_OPACITY}
        if gpu_render.render(input_video, specs, orig_w, orig_h, out_w, out_h,
                             fps, gpu_out, overlay=mark):
            video_in = ["-i", gpu_out]

    if video_in is None:
        segments = []
        for idx, (ss, dur, graph, _boxes) in enumerate(specs):
            seg_path = os.path.join(workdir, f"seg_{idx:03d}.mp4")
            extra, out_label = [], "[v]"
            if logo:
                extra = ["-i", logo]
                graph += ";" + m.watermark_filter(out_w, out_h, video="[v]", out="[vw]")
                out_label = "[vw]"
            _run_segment(input_video, ss, dur, extra, graph, out_label, seg_path)
            segments.append(seg_path)

        list_path = os.path.join(workdir, "concat.txt")
        with open(list_path, "w") as f:
            f.write(concat_list_content(segments))
        video_in = ["-f", "concat", "-safe", "0", "-i", list_path]

    # Video (stream copy) + audio straight from the clip.
    _run([
        "ffmpeg", "-y", "-loglevel", "error",
        *video_in,
        "-i", input_video,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "copy", *METADATA_SCRUB,
        # +faststart moves the moov atom to the front so the browser <video>
        # can start playing before the whole file downloads. Without it the
        # in-app preview spins forever (download still works) — the moov
        # lands at the end of a plain concat.
        "-movflags", "+faststart",
        final_output_video,
    ])


def render(input_video, final_output_video, aspect_ratio, content_ranges=None,
           force_strategy=None, crop_overrides=None, watermark=False):
    """Full v2 reframe of one clip. Raises on failure (caller falls back).

    ``content_ranges`` pins which stretches (in this clip's timeline) show a
    screen, in screencast_layout's range shape. Left empty, the clip asks for
    them itself whenever the screencast layout is on for the job
    (``screen_ranges``); with the layout off nothing triggers, the default.

    ``force_strategy`` ('WIDE' / 'TRACK' / any layout the render loop knows)
    applies that layout to EVERY scene, skipping the classifier and the layout
    upgrades — the clip editor's whole-clip framing override.

    ``crop_overrides`` maps scene index -> crop centre as a fraction of the
    source width, for scenes the user framed by hand in the editor. Scenes not
    listed keep the automatic camera, so correcting one bad shot never disturbs
    the ones the tracker got right. Applied AFTER force_strategy: a per-scene
    hand position always beats the whole-clip choice for the scenes it names.

    ``watermark`` overlays the free-plan mark (main.watermark_filter) in every
    segment's own encode, instead of main.apply_watermark re-encoding the
    finished clip once more.
    """
    import main as m
    content_ranges = content_ranges or []

    print("   🚀 Reframe engine v2 (ffmpeg-native render)")
    scenes, fps = m.detect_scenes(input_video)
    fps = float(fps)  # PySceneDetect can hand back a Fraction
    orig_w, orig_h = m.get_video_resolution(input_video)

    out_w, out_h = delivery_size(orig_w, orig_h, aspect_ratio)

    if not scenes:
        import cv2
        cap = cv2.VideoCapture(input_video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        from scenedetect import FrameTimecode
        scenes = [(FrameTimecode(0, fps), FrameTimecode(total, fps))]

    scene_boundaries = [(s.get_frames(), e.get_frames()) for s, e in scenes]
    # A source shot vertical is already the output: nothing to reframe. The
    # scene classifier still sends its face-less shots (a slide, a chart, a
    # screen recording) to GENERAL, and GENERAL on such a source shrank the
    # whole frame into the middle of a blurred copy of itself. Skip the
    # classifier and every layout upgrade instead of trying to survive them.
    passthrough = source_already_fits(orig_w, orig_h, aspect_ratio)
    if force_strategy:
        strategies = [force_strategy] * len(scenes)
        content_ranges = []  # no screencast/inset upgrades over an explicit choice
        print(f"   🎯 Framing override: every scene -> {force_strategy}")
    elif passthrough:
        strategies = ['TRACK'] * len(scenes)
        content_ranges = []
        print(f"   ↕️  Source is already {orig_w}x{orig_h} vertical — "
              f"passing it through, no reframe")
    else:
        strategies = m.analyze_scenes_strategy(input_video, scenes)
        if not content_ranges and screencast_layout.ENABLED:
            content_ranges = screen_ranges(input_video, scenes, fps, strategies)

    # SPLIT is an upgrade applied on top of the TRACK/GENERAL verdict, keyed by
    # the scene's START FRAME rather than its index: scene_frame_ranges() drops
    # empty ranges, so indices there don't line up with `scenes`. A surviving
    # range always keeps its original start_f (the clamp only bites on scenes
    # that begin past the last decoded frame, and those get dropped).
    splits = {}
    split_scene_of = {}
    detected_splits = {} if passthrough else split_layout.detect_split_scenes(
        input_video, scenes, strategies)
    for scene_idx, centres in detected_splits.items():
        strategies[scene_idx] = 'SPLIT'
        start_f = scene_boundaries[scene_idx][0]
        splits[start_f] = centres
        split_scene_of[start_f] = scene_idx

    # Geometry alone will stack a scene where one person never speaks. Ask who
    # is actually talking before spending half the frame on the other one.
    alternates = {}
    if splits and active_speaker.ENABLED:
        for start_f in list(splits):
            scene_idx = split_scene_of[start_f]
            end_f = scene_boundaries[scene_idx][1]
            verdicts = active_speaker.verdicts_for_scene(
                input_video, start_f, end_f, fps, splits[start_f])
            if not active_speaker.is_conversation(verdicts):
                a, b = active_speaker.shares(verdicts)
                print(f"   🔇 Scene {scene_idx}: one speaker holds the floor "
                      f"({max(a, b):.0%}) — not stacking")
                del splits[start_f]
                strategies[scene_idx] = 'GENERAL'
            elif active_speaker.CUT_MODE:
                strategies[scene_idx] = 'ALTERNATE'
                alternates[start_f] = (
                    active_speaker.hold(verdicts), splits.pop(start_f))
    if splits:
        print(f"   🪞 SPLIT layout on {len(splits)} scene(s)")
    if alternates:
        print(f"   🎬 Speaker-cut layout on {len(alternates)} scene(s)")

    # SCREENCAST wins over SPLIT on the rare scene that qualifies for both: two
    # faces beside a chart still means the chart is what the shot is about, and
    # stacking the two speakers would crop it away entirely.
    # A screen with a webcam composited into a corner gets its own layout, and
    # the question "is there an inset" is settled geometrically rather than by
    # asking Gemini: offered as a fourth choice it answered "screencast" on all
    # five clips that had one, while camera_inset.detect finds all five with no
    # false positives. The box is fixed for the whole video, so it is found once.
    run_inset = (not force_strategy and not passthrough and camera_inset.ENABLED)
    inset = None
    if (content_ranges and screencast_layout.ENABLED) or run_inset:
        try:
            inset = camera_inset.detect(input_video)
        except Exception as e:
            print(f"   ⚠️ Inset check failed ({e}) — using the screen layouts.")
        if inset:
            print(f"   📹 Webcam inset at {inset}")

    screencasts = {}
    focus_crops = {}
    insets = {}
    wide_count = 0
    inset_count = 0
    screen_handled = set()
    if content_ranges:
        for scene_idx, (plan, centre) in screencast_layout.detect_screencast_scenes(
                input_video, scenes, strategies, content_ranges).items():
            screen_handled.add(scene_idx)
            # An inset beats both screen plans: it is the only one that can show
            # the screen whole AND the person at a readable size. But only on
            # the scenes the camera is actually in: the box is found once per
            # clip, and a tutorial clip mixes shots with and without it.
            start_f, end_f = scene_boundaries[scene_idx]
            box = None
            if inset and camera_inset.present_in_scene(
                    input_video, inset, start_f, end_f):
                box = inset
            elif plan == 'WIDE' and screencast_layout.presenter_cam(
                    start_f / fps, end_f / fps, content_ranges):
                # A full screen with the presenter's camera floating over it
                # anywhere, not only in a corner: show it below, enlarged,
                # instead of leaving it a thumbnail inside the screen. Only
                # where the shot check saw a live webcam window: geometry alone
                # also enlarged game characters, photos on slides and cover art.
                box = camera_inset.detect_in_scene(input_video, start_f, end_f)
            if box:
                plan, centre = 'INSET', None
            strategies[scene_idx] = plan
            splits.pop(start_f, None)
            if plan == 'SCREENCAST':
                screencasts[start_f] = centre  # (face centre, content columns)
            elif plan == 'INSET':
                insets[start_f] = box
                inset_count += 1
            else:
                wide_count += 1
                crop = screencast_layout.focus_crop(
                    orig_w, orig_h, out_w, out_h, centre)
                if not crop:
                    crop = _wide_crop(input_video, orig_w, orig_h, out_w, out_h,
                                      start_f, end_f, centre)
                if crop:
                    focus_crops[start_f] = crop
    if run_inset:
        for scene_idx, (start_f, end_f) in enumerate(scene_boundaries):
            if scene_idx in screen_handled or strategies[scene_idx] in ('SPLIT', 'ALTERNATE'):
                continue
            if inset and camera_inset.present_in_scene(input_video, inset, start_f, end_f):
                strategies[scene_idx] = 'INSET'
                insets[start_f] = inset
                inset_count += 1
            elif strategies[scene_idx] == 'GENERAL':
                strategies[scene_idx] = 'WIDE'
                wide_count += 1
                crop = _wide_crop(input_video, orig_w, orig_h, out_w, out_h,
                                  start_f, end_f, None)
                if crop:
                    focus_crops[start_f] = crop
    if screencasts:
        print(f"   🖥️ SCREENCAST layout on {len(screencasts)} scene(s)")
    if wide_count:
        print(f"   📐 Full-width layout on {wide_count} scene(s)")
    if inset_count:
        print(f"   📹 Camera-inset layout on {inset_count} scene(s)")

    # The crop geometry comes from the SOURCE dims only — SmoothedCameraman
    # derives crop_width/crop_height from video_width/video_height and never
    # reads the output pair. So out_w/out_h being the (possibly upscaled)
    # delivery size doesn't move the camera; only the final scale= uses it.
    cameraman = m.SmoothedCameraman(out_w, out_h, orig_w, orig_h, aspect_ratio=aspect_ratio)
    tracker = m.SpeakerTracker(cooldown_frames=30)

    xs = _analyze_trajectory(input_video, scene_boundaries, strategies, fps,
                             orig_w, orig_h, cameraman, tracker)
    if not xs:
        raise RuntimeError("analysis produced no frames")

    # Beats are found once per clip; each scene takes the ones inside it.
    beats = []
    if punch_in.ENABLED:
        beats = punch_in.emphasis_times(input_video, len(xs) / fps)
        if beats:
            print(f"   🔍 Punch-in on {len(beats)} beat(s)")

    crop_w, crop_h = cameraman.crop_width, cameraman.crop_height

    # ALTERNATE renders through the TRACK path: hard cuts between two speakers
    # are still just a list of crop x values, so no new filtergraph is needed.
    # The trajectory is written here because the analysis pass deliberately
    # skips these scenes rather than tracking a face through them.
    for start_f, (held, centres) in alternates.items():
        end_f = scene_boundaries[split_scene_of[start_f]][1]
        end_f = min(end_f, len(xs))
        if end_f <= start_f:
            continue
        xs[start_f:end_f] = active_speaker.speaker_xs(
            held, centres, crop_w, orig_w, end_f - start_f, fps)

    # Last word on the trajectory: a scene the user framed by hand beats every
    # automatic verdict above, including the ALTERNATE writes.
    if crop_overrides:
        xs, strategies = apply_crop_overrides(
            xs, strategies, scene_boundaries, crop_overrides, crop_w,
            orig_w, orig_h=orig_h, splits=splits)
        print(f"   ✋ Manual framing on {len(crop_overrides)} scene(s)")

    ranges = scene_frame_ranges(scene_boundaries, strategies, len(xs))
    if not ranges:
        raise RuntimeError("no usable scene ranges")
    logo = m.watermark_logo_path() if watermark else None
    if logo and not os.path.exists(logo):
        print(f"   ⚠️ Watermark asset missing ({logo}); clip kept unmarked.")
        logo = None

    workdir = tempfile.mkdtemp(prefix="reframe_v2_")
    try:
        # One spec per scene: (ss, dur, graph, crop boxes). TRACK scenes carry
        # their per-frame crop boxes for the GPU render and a sendcmd file for
        # the ffmpeg one; every other layout is its filtergraph.
        specs = []
        bands = {}  # WIDE scene start -> (top, bottom) of its picture
        for idx, (start_f, end_f, strategy) in enumerate(ranges):
            ss = start_f / fps
            dur = (end_f - start_f) / fps
            boxes = None

            if strategy == 'INSET':
                graph = camera_inset.inset_filtergraph(
                    orig_w, orig_h, out_w, out_h, insets.get(start_f, inset))
            elif strategy == 'SCREENCAST':
                graph = screencast_layout.screencast_filtergraph(
                    orig_w, orig_h, out_w, out_h, *screencasts[start_f])
            elif strategy == 'WIDE' and start_f in focus_crops:
                graph = screencast_layout.focus_filtergraph(
                    orig_w, orig_h, out_w, out_h, focus_crops[start_f])
                bands[start_f] = screencast_layout.content_band(
                    out_h, screencast_layout.crop_content_height(
                        orig_h, out_w, out_h, focus_crops[start_f][1]))
            elif strategy == 'WIDE':
                fg_h = full_width_content_height(orig_w, orig_h, out_w)
                graph = general_filtergraph(out_w, out_h, fg_h)
                bands[start_f] = screencast_layout.content_band(out_h, fg_h)
            elif strategy == 'SPLIT':
                left, right = splits[start_f]
                graph = split_layout.split_filtergraph(
                    orig_w, orig_h, out_w, out_h, left, right)
            elif strategy == 'GENERAL':
                graph = general_filtergraph(out_w, out_h,
                                            orig_w=orig_w, orig_h=orig_h)
            else:
                seg_xs = [x if x is not None else 0 for x in xs[start_f:end_f]]
                cmd_path = os.path.join(workdir, f"cmd_{idx:03d}.txt")
                if beats:
                    zooms = punch_in.zoom_curve(len(seg_xs), fps, beats,
                                                start_offset=ss)
                    boxes = punch_in.crop_boxes(seg_xs, zooms, crop_w, crop_h,
                                                orig_w, orig_h)
                    lines = punch_in.sendcmd_lines(boxes, fps)
                    first = boxes[0]
                    init = f"w={first[0]}:h={first[1]}:x={first[2]}:y={first[3]}"
                else:
                    lines = dedupe_sendcmd_lines(seg_xs, fps)
                    # sendcmd only ever moves x, so y is whatever it starts as.
                    # crop_h equals the source height on any landscape input,
                    # making this 0; it only bites on a source TALLER than the
                    # target, where y=0 threw away the bottom of the frame
                    # instead of trimming both ends.
                    crop_y = max(0, (orig_h - crop_h) // 2)
                    init = f"w={crop_w}:h={crop_h}:x={seg_xs[0]}:y={crop_y}"
                    boxes = [(crop_w, crop_h, x, crop_y) for x in seg_xs]
                with open(cmd_path, "w") as f:
                    f.write("\n".join(lines) + "\n")
                graph = (
                    f"[0:v]sendcmd=f='{escape_filter_value(cmd_path)}',"
                    f"crop@c={init},"
                    f"scale={out_w}:{out_h},setsar=1[v]"
                )
            specs.append((ss, dur, graph, boxes))

        encode_scenes(input_video, specs, orig_w, orig_h, out_w, out_h, fps,
                      workdir, logo, final_output_video)
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)

    # Tell the caption pass which stretches are stacked, and the hook where a
    # WIDE picture sits (see layout_ranges).
    layout_ranges.write(final_output_video,
                        [(s / fps, e / fps, strategy, bands.get(s))
                         for s, e, strategy in ranges])
    print(f"   ✅ Clip saved to {final_output_video}")
    return True


def _analyze_trajectory_from_analysis(analysis, scenes_boundaries, scene_strategies,
                                      cameraman, tracker):
    """Run v1's per-frame camera trajectory loop directly from `ClipAnalysis`
    memoized face detections + ONE batched GPU FP16 YOLO pass for face-less
    frames — zero ffmpeg decode, zero redundant MediaPipe."""
    import main as m

    orig_w = analysis.orig_w
    n_frames = analysis.n_frames

    # Pass 1: run lock-free MediaPipe on all TRACK detection frames and collect
    # the frames where no face was found so YOLO runs in ONE single GPU batch.
    yolo_needed = []
    cur_si = 0
    for fn in range(n_frames):
        if cur_si < len(scenes_boundaries):
            if fn >= scenes_boundaries[cur_si][1] and cur_si < len(scenes_boundaries) - 1:
                cur_si += 1
        strategy = scene_strategies[cur_si] if cur_si < len(scene_strategies) else 'TRACK'
        if strategy in _STATIC_LAYOUTS:
            continue
        is_scene_start = (cur_si < len(scenes_boundaries) and fn == scenes_boundaries[cur_si][0])
        cut = is_scene_start and m.SCENE_CUT_RESET
        if fn % m.DETECT_STRIDE == 0 or cut:
            candidates = analysis.faces_at(fn, orig_coords=True)
            if not candidates and (fn % m.YOLO_FALLBACK_STRIDE == 0 or cut):
                yolo_needed.append(fn)
    if yolo_needed:
        analysis.prepopulate_yolo_batch(yolo_needed)

    # Pass 2: replay exact tracker + cameraman state machine (all detections cached!).
    xs = []
    current_scene_index = 0
    for frame_number in range(n_frames):
        if current_scene_index < len(scenes_boundaries):
            _start_f, end_f = scenes_boundaries[current_scene_index]
            if frame_number >= end_f and current_scene_index < len(scenes_boundaries) - 1:
                current_scene_index += 1

        strategy = (scene_strategies[current_scene_index]
                    if current_scene_index < len(scene_strategies) else 'TRACK')

        if strategy in _STATIC_LAYOUTS:
            cameraman.current_center_x = orig_w / 2
            cameraman.target_center_x = orig_w / 2
            xs.append(None)
        else:
            is_scene_start = (
                current_scene_index < len(scenes_boundaries)
                and frame_number == scenes_boundaries[current_scene_index][0])
            cut = is_scene_start and m.SCENE_CUT_RESET
            if cut:
                tracker.reset()
                cameraman.begin_scene()

            if frame_number % m.DETECT_STRIDE == 0 or cut:
                candidates = analysis.faces_at(frame_number, orig_coords=True)
                target_box = tracker.get_target(candidates, frame_number, orig_w)
                if target_box:
                    cameraman.update_target(target_box)
                elif frame_number % m.YOLO_FALLBACK_STRIDE == 0 or cut:
                    person_box = analysis.person_yolo_at(frame_number)
                    if person_box:
                        cameraman.update_target(person_box)

            x1, _y1, _x2, _y2 = cameraman.get_crop_box(force_snap=is_scene_start)
            xs.append(x1)
    return xs


def plan_from_analysis(analysis, aspect_ratio, audio_path=None):
    """Build the full osrender scene plan directly from a `ClipAnalysis` cache
    without touching `cut_clip` or decoding the video again.

    Returns a dict `{plan_scenes, expected_frames, layout_entries, out_w, out_h,
    orig_w, orig_h, fps}` or `None` when a layout requires a physical clip file
    (e.g. screencast Gemini check or active-speaker mouth-motion pass), in
    which case the caller falls back seamlessly to `cut_clip` + `render()`.
    """
    import main as m
    import scene_detection

    orig_w, orig_h = analysis.orig_w, analysis.orig_h
    fps = float(analysis.fps)
    out_w, out_h = delivery_size(orig_w, orig_h, aspect_ratio)

    scenes, _ = scene_detection.detect_scenes(
        analysis.source_video,
        precomputed_frames=analysis.tn2_frames,
        precomputed_fps=fps,
    )
    if not scenes:
        from scenedetect import FrameTimecode
        scenes = [(FrameTimecode(0, fps), FrameTimecode(analysis.n_frames, fps))]

    scene_boundaries = [(s.get_frames(), e.get_frames()) for s, e in scenes]
    passthrough = source_already_fits(orig_w, orig_h, aspect_ratio)

    if passthrough:
        strategies = ['TRACK'] * len(scenes)
    else:
        strategies = m.analyze_scenes_strategy(analysis.source_video, scenes, analysis=analysis)
        if screencast_layout.ENABLED:
            # Screencast / inset checks sample full-res frames for Gemini/YOLO.
            return None

    splits = {}
    detected_splits = {} if passthrough else split_layout.detect_split_scenes(
        analysis.source_video, scenes, strategies, analysis=analysis)
    if detected_splits and active_speaker.ENABLED:
        # Active-speaker verification needs dense mouth-region motion frames.
        return None
    for scene_idx, centres in detected_splits.items():
        strategies[scene_idx] = 'SPLIT'
        splits[scene_boundaries[scene_idx][0]] = centres
    if splits:
        print(f"   🪞 SPLIT layout on {len(splits)} scene(s)")

    cameraman = m.SmoothedCameraman(out_w, out_h, orig_w, orig_h, aspect_ratio=aspect_ratio)
    tracker = m.SpeakerTracker(cooldown_frames=30)
    xs = _analyze_trajectory_from_analysis(analysis, scene_boundaries, strategies,
                                           cameraman, tracker)
    if not xs:
        return None

    beats = []
    if punch_in.ENABLED and audio_path:
        beats = punch_in.emphasis_times(audio_path, len(xs) / fps)
        if beats:
            print(f"   🔍 Punch-in on {len(beats)} beat(s)")

    crop_w, crop_h = cameraman.crop_width, cameraman.crop_height
    ranges = scene_frame_ranges(scene_boundaries, strategies, len(xs))
    if not ranges:
        return None

    specs = []
    for start_f, end_f, strategy in ranges:
        ss = start_f / fps
        dur = (end_f - start_f) / fps
        boxes = None
        if strategy == 'SPLIT':
            left, right = splits[start_f]
            graph = split_layout.split_filtergraph(orig_w, orig_h, out_w, out_h, left, right)
        elif strategy == 'GENERAL':
            graph = general_filtergraph(out_w, out_h, orig_w=orig_w, orig_h=orig_h)
        else:
            seg_xs = [x if x is not None else 0 for x in xs[start_f:end_f]]
            if beats:
                zooms = punch_in.zoom_curve(len(seg_xs), fps, beats, start_offset=ss)
                boxes = punch_in.crop_boxes(seg_xs, zooms, crop_w, crop_h, orig_w, orig_h)
            else:
                crop_y = max(0, (orig_h - crop_h) // 2)
                boxes = [(crop_w, crop_h, x, crop_y) for x in seg_xs]
            graph = ""
        specs.append((ss, dur, graph, boxes))

    try:
        plan_scenes, expected_frames = gpu_render.build_plan_scenes(
            specs, orig_w, orig_h, out_w, out_h, fps)
    except gpu_render.Unsupported:
        return None

    layout_entries = [(s / fps, e / fps, strategy, None) for s, e, strategy in ranges]
    return {
        "plan_scenes": plan_scenes,
        "expected_frames": expected_frames,
        "layout_entries": layout_entries,
        "out_w": out_w,
        "out_h": out_h,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "fps": fps,
    }
