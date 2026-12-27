"""Single-pass GPU clip analyzer (`osrender analyze`).

Replaces `cut_clip` (NVENC re-encode) + `scene_detection` (ffmpeg NVDEC) +
`analyze_scenes_strategy` (ffmpeg NVDEC) + `split_layout` (ffmpeg NVDEC) +
`_analyze_trajectory` (ffmpeg NVDEC) + `hook_placement` (OpenCV decode) with
ONE single NVDEC pass directly over `[start, end]` of the source video.

`osrender analyze` decodes the clip window once on the card and runs a tiny
CUDA downscale kernel to emit:
- 48x27 RGB24 thumbnails for every kept frame (for TransNetV2)
- 640px-wide BGR24 frames every `stride` frames (for face/person analysis)

Stored in `/dev/shm` (RAM tmpfs) when available and mmap'd into NumPy with zero
copies, plus per-frame memoization of MediaPipe face detections so strategy,
split detection, trajectory tracking and hook placement never run face
detection on the same frame twice.

`GPU_ANALYZE=0` disables this path and falls back to the legacy `cut_clip` flow.
"""
import bisect
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

import gpu_decode
import gpu_render
import stale_tmp
from confine import confined

ENABLED = os.environ.get("GPU_ANALYZE", "1").strip() != "0"
ANALYSIS_WIDTH = int(os.environ.get("GPU_ANALYZE_WIDTH", "480") or 480)
MIN_SHM_FREE_MB = 512
MIN_TIMEOUT = 120
TIMEOUT_PER_SECOND = 4


def usable(source_video):
    """True when `osrender analyze` can decode `source_video` on the GPU."""
    if not ENABLED:
        return False
    if not (os.path.isfile(gpu_render.BIN) and os.access(gpu_render.BIN, os.X_OK)):
        return False
    return gpu_decode.usable(source_video, render=False)


def _make_workdir():
    """Prefer `/dev/shm` (RAM tmpfs) when it has plenty of room."""
    # A killed job never runs ClipAnalysis.close(): its workdir stays behind.
    # An analysis lives for one clip's render, minutes at most.
    stale_tmp.sweep("osana_", 3 * 3600)
    shm = "/dev/shm"
    if os.path.isdir(shm) and os.access(shm, os.W_OK):
        try:
            st = os.statvfs(shm)
            free_mb = (st.f_bavail * st.f_frsize) / (1024 * 1024)
            if free_mb >= MIN_SHM_FREE_MB:
                return tempfile.mkdtemp(prefix="osana_", dir=shm)
        except OSError:
            pass
    return tempfile.mkdtemp(prefix="osana_")


class ClipAnalysis:
    """In-memory / mmap'd single-pass analysis cache for one clip window."""

    def __init__(self, source_video, start, end, meta, tn2_path, small_path, workdir):
        self.source_video = source_video
        self.start = float(start)
        self.end = float(end)
        self.orig_w = int(meta["orig_w"])
        self.orig_h = int(meta["orig_h"])
        self.src_fps = float(meta["src_fps"])
        self.fps = float(meta["fps"])
        self.keep_every = int(meta["keep_every"])
        self.n_frames = int(meta["frames"])
        self.small_w = int(meta["small_w"])
        self.small_h = int(meta["small_h"])
        self.small_rgb = bool(meta.get("small_rgb", False))
        self.scale = self.orig_w / float(self.small_w)
        self.small_indices = [int(i) for i in meta["small_indices"]]
        self.index_to_slot = {idx: slot for slot, idx in enumerate(self.small_indices)}
        self.pts_us = meta.get("pts_us") or []
        self.color_space = str(meta.get("color_space") or "unknown")
        self.color_range = str(meta.get("color_range") or "unknown")
        self._workdir = workdir

        self.tn2_frames = np.memmap(
            tn2_path, dtype=np.uint8, mode="r", shape=(self.n_frames, 27, 48, 3)
        )
        self.small_frames = np.memmap(
            small_path, dtype=np.uint8, mode="r",
            shape=(len(self.small_indices), self.small_h, self.small_w, 3),
        )
        self._faces_cache = {}
        self._yolo_cache = {}

    def slot_for(self, frame_idx):
        """Nearest cached `small_frames` slot for `frame_idx`."""
        idx = int(frame_idx)
        slot = self.index_to_slot.get(idx)
        if slot is not None:
            return slot
        pos = bisect.bisect_left(self.small_indices, idx)
        if pos <= 0:
            return 0
        if pos >= len(self.small_indices):
            return len(self.small_indices) - 1
        before = self.small_indices[pos - 1]
        after = self.small_indices[pos]
        return pos - 1 if (idx - before) <= (after - idx) else pos

    def _owned_frame(self, slot):
        """A private copy of cached frame ``slot`` for a detector.

        `small_frames` is a view of a file mapped from /dev/shm. MediaPipe
        keeps a pointer to the pixels it is given, and with several clips
        analysed at once a view handed to it made jobs die with a segfault
        in Python's allocator (reproduced 8 runs of 8, none with a copy).
        A copy is a few hundred KB per frame and the detectors' only input.
        """
        return np.array(self.small_frames[slot], copy=True)

    def frame_at(self, frame_idx):
        """Downscaled BGR24 frame (`small_h x small_w x 3`) for `frame_idx`."""
        if not self.small_indices:
            return None
        return self.small_frames[self.slot_for(frame_idx)]

    def faces_at(self, frame_idx, orig_coords=True):
        """Memoized MediaPipe face detections for `frame_idx`.

        When `orig_coords=True`, returns boxes scaled to original source
        resolution (`orig_w x orig_h`). When `False`, returns boxes in
        `small_w x small_h` coordinates.
        """
        import main as m
        slot = self.slot_for(frame_idx)
        cached = self._faces_cache.get(slot)
        if cached is None:
            frame = self._owned_frame(slot)
            # MediaPipe runs on the already-resized RGB frame (no cvtColor or resize!).
            if self.small_rgb and hasattr(m, "detect_face_candidates_rgb"):
                raw = m.detect_face_candidates_rgb(frame)
            else:
                raw = m.detect_face_candidates(frame)
            cached = [
                {"box": list(c["box"]), "score": c["score"]}
                for c in raw
            ]
            self._faces_cache[slot] = cached
        if not orig_coords:
            return [{"box": list(c["box"]), "score": c["score"]} for c in cached]
        sc = self.scale
        out = []
        for c in cached:
            bx = [int(v * sc) for v in c["box"]]
            out.append({"box": bx, "score": bx[2] * bx[3]})
        return out

    def prepopulate_yolo_batch(self, frame_indices):
        """Run ONE batched GPU FP16 YOLO pass for all uncached frame indices."""
        import main as m
        slots = []
        seen = set()
        for idx in frame_indices:
            slot = self.slot_for(idx)
            if slot not in self._yolo_cache and slot not in seen:
                seen.add(slot)
                slots.append(slot)
        if not slots:
            return
        if hasattr(m, "detect_persons_yolo_batch"):
            frames = [
                (self._owned_frame(s)[:, :, ::-1] if self.small_rgb else self._owned_frame(s))
                for s in slots
            ]
            boxes = m.detect_persons_yolo_batch(frames)
            sc = self.scale
            for slot, box in zip(slots, boxes):
                self._yolo_cache[slot] = ([int(v * sc) for v in box] if box is not None else None)
        else:
            for slot in slots:
                self.person_yolo_at(self.small_indices[slot])

    def person_yolo_at(self, frame_idx):
        """Memoized YOLO person box in original coordinates for `frame_idx`."""
        import main as m
        slot = self.slot_for(frame_idx)
        if slot not in self._yolo_cache:
            frame = self._owned_frame(slot)
            if self.small_rgb:
                frame = frame[:, :, ::-1]
            box = m.detect_person_yolo(frame)
            if box is not None:
                sc = self.scale
                box = [int(v * sc) for v in box]
            self._yolo_cache[slot] = box
        res = self._yolo_cache[slot]
        return list(res) if res is not None else None

    def project_faces_for_hook(self, plan_scenes, out_w, out_h,
                               window_start=0.0, window_end=5.0, samples=6):
        """Project already-detected source faces through the reframe layers into
        normalized `(x0, y0, x1, y1)` boxes in the vertical output frame.

        Replaces `hook_placement.detect_faces(reframed_clip)` (which opened the
        finished clip with OpenCV and re-ran MediaPipe) in <0.2ms.
        """
        if not plan_scenes or not self.small_indices or out_w <= 0 or out_h <= 0:
            return None
        total_dur = sum(float(s["dur"]) for s in plan_scenes)
        end = min(float(window_end or 5.0), total_dur) if total_dur > 0 else float(window_end or 5.0)
        start = max(0.0, min(float(window_start), end))
        span = max(end - start, 0.0)
        times = [start + span * (i + 0.5) / samples for i in range(samples)]

        # Output timeline offset of each scene
        offsets = []
        acc = 0.0
        for s in plan_scenes:
            offsets.append((acc, acc + float(s["dur"]), s))
            acc += float(s["dur"])

        projected_frames = []
        for t in times:
            scene = None
            local_t = 0.0
            for s0, s1, sc in offsets:
                if t >= s0 - 1e-4 and (t < s1 - 1e-4 or sc is plan_scenes[-1]):
                    scene = sc
                    local_t = max(0.0, t - s0)
                    break
            if scene is None:
                projected_frames.append([])
                continue
            src_t = float(scene["ss"]) + local_t
            clip_idx = min(max(int(round(src_t * self.fps)), 0), self.n_frames - 1)
            k_scene = max(0, int(round(local_t * self.fps)))
            faces = self.faces_at(clip_idx, orig_coords=True)
            out_boxes = []
            for layer in scene.get("layers") or []:
                if layer.get("blur"):
                    continue  # blurred backdrop is not the subject
                boxes = layer.get("boxes")
                if boxes:
                    sr = boxes[min(k_scene, len(boxes) - 1)]
                else:
                    sr = layer.get("src")
                if not sr:
                    continue
                sx, sy, sw, sh = (float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]))
                dx, dy, dw, dh = (float(v) for v in layer["dst"])
                if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
                    continue
                for f in faces:
                    fx, fy, fw, fh = f["box"]
                    if fw <= 0 or fh <= 0:
                        continue
                    ix0 = max(fx, sx)
                    iy0 = max(fy, sy)
                    ix1 = min(fx + fw, sx + sw)
                    iy1 = min(fy + fh, sy + sh)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    vis = ((ix1 - ix0) * (iy1 - iy0)) / float(fw * fh)
                    if vis < 0.25:
                        continue
                    ox0 = (dx + (ix0 - sx) * (dw / sw)) / out_w
                    oy0 = (dy + (iy0 - sy) * (dh / sh)) / out_h
                    ox1 = (dx + (ix1 - sx) * (dw / sw)) / out_w
                    oy1 = (dy + (iy1 - sy) * (dh / sh)) / out_h
                    out_boxes.append((
                        max(0.0, min(1.0, ox0)),
                        max(0.0, min(1.0, oy0)),
                        max(0.0, min(1.0, ox1)),
                        max(0.0, min(1.0, oy1)),
                    ))
            projected_frames.append(out_boxes)
        return projected_frames

    def close(self):
        with contextlib.suppress(Exception):
            del self.tn2_frames
        with contextlib.suppress(Exception):
            del self.small_frames
        if self._workdir and os.path.isdir(self._workdir):
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def _analysis_size_from_probe(source_video, max_w=640):
    """Return `(small_w, small_h)` from source dimensions (cached by gpu_decode)."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", source_video],
            stderr=subprocess.DEVNULL, timeout=30, text=True).strip()
        w, h = (int(v) for v in out.split(",")[:2])
        if w <= 0 or h <= 0:
            return None
        if w <= max_w:
            return w & ~1, h & ~1
        sh = max(int(round(h * max_w / w)) & ~1, 2)
        return max_w & ~1, sh
    except Exception:
        return None


_size_cache = {}


def _cached_analysis_size(source_video, max_w=640):
    key = (os.path.realpath(source_video), max_w)
    if key not in _size_cache:
        _size_cache[key] = _analysis_size_from_probe(source_video, max_w)
    return _size_cache[key]


def analyze_clip(source_video, start, end, max_fps=None, stride=4, max_width=None):
    """Run one NVDEC GPU pass over `[start, end]` of `source_video`.

    Returns a `ClipAnalysis` object (caller must `.close()` or use as context
    manager), or `None` if GPU analyze is unavailable or fails.
    """
    if not usable(source_video):
        return None
    mw = max_width or ANALYSIS_WIDTH
    dims = _cached_analysis_size(source_video, mw)
    if not dims:
        return None
    small_w, small_h = dims
    workdir = _make_workdir()
    try:
        tn2_path = os.path.join(workdir, "tn2.rgb")
        small_path = os.path.join(workdir, "small.rgb")
        meta_path = os.path.join(workdir, "meta.json")
        spec_path = os.path.join(workdir, "spec.json")
        threads = os.environ.get("FFMPEG_THREADS", "2")
        spec = {
            "input": source_video,
            "ss": float(start),
            "to": float(end),
            "max_fps": float(max_fps) if max_fps else 0.0,
            "tn2_out": tn2_path,
            "small_out": small_path,
            "small_w": small_w,
            "small_h": small_h,
            "small_stride": max(int(stride), 1),
            "small_rgb": True,
            "meta_out": meta_path,
            "threads": int(threads) if threads.isdigit() else 2,
        }
        with open(spec_path, "w") as f:
            json.dump(spec, f)
        dur = max(float(end) - float(start), 1.0)
        timeout = max(MIN_TIMEOUT, TIMEOUT_PER_SECOND * dur)
        started = time.time()
        result = subprocess.run(
            confined([gpu_render.BIN, "analyze", spec_path]),
            capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode != 0 or not os.path.isfile(meta_path):
            why = ((result.stderr or "").strip().splitlines()[-1:] or ["no output"])[0][:200]
            print(f"   ⚠️ GPU analyze failed ({why}); falling back to cut_clip")
            shutil.rmtree(workdir, ignore_errors=True)
            return None
        with open(meta_path) as f:
            meta = json.load(f)
        if int(meta.get("frames", 0)) <= 0:
            shutil.rmtree(workdir, ignore_errors=True)
            return None
        gpu_decode.note(True)
        elapsed = time.time() - started
        print(f"   ⚡ GPU analyze: {meta['frames']} frames ({len(meta['small_indices'])} sampled) in {elapsed:.2f}s")
        return ClipAnalysis(source_video, start, end, meta, tn2_path, small_path, workdir)
    except Exception as e:
        print(f"   ⚠️ GPU analyze failed ({type(e).__name__}: {e}); falling back to cut_clip")
        shutil.rmtree(workdir, ignore_errors=True)
        return None
