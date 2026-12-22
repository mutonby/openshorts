"""MediaPipe Tasks wrappers replacing the legacy ``mp.solutions`` API.

``mediapipe==0.10.14`` (the last build shipping ``mp.solutions`` compatible
with this stack) was removed from PyPI, and ``0.10.15``–``0.10.21`` require
``numpy<2`` which conflicts with the rest of the lock. Current MediaPipe
releases (``1.3.0``) ship only the Tasks API
(``mediapipe.tasks.python.vision.FaceDetector`` and ``ImageSegmenter``).

This module isolates model resolution/download and adapts the Tasks results
back to the normalized ``relative_bounding_box`` and 2D ``segmentation_mask``
shapes used across ``main.py``, ``screencast_layout.py``, ``pro_mode.py``,
and ``hook_placement.py``. Heavy imports (``mediapipe``, ``numpy``) happen
lazily inside runner creation/inference so minimal environments (CI) can import
the module without the ML stack.
"""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from types import SimpleNamespace
from typing import Dict, Optional


# Official MediaPipe Tasks Model Zoo assets + SHA-256 digests:
# - blaze_face_full_range matches legacy FaceDetection(model_selection=1)
# - selfie_segmenter matches legacy SelfieSegmentation(model_selection=0)
MODELS: Dict[str, Dict[str, str]] = {
    "face": {
        "filename": "blaze_face_full_range.tflite",
        "url": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
        "sha256": "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
        "env_path": "MEDIAPIPE_FACE_MODEL_PATH",
    },
    "selfie": {
        "filename": "selfie_segmenter.tflite",
        "url": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
        "sha256": "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b",
        "env_path": "MEDIAPIPE_SELFIE_MODEL_PATH",
    },
}

_DOWNLOAD_LOCK = threading.Lock()


def model_dir() -> str:
    """Directory holding cached MediaPipe ``.tflite`` model files."""
    configured = os.environ.get("MEDIAPIPE_MODEL_DIR", "").strip()
    if configured:
        return configured
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = xdg or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "openshorts", "mediapipe")


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, dest_path: str, expected_sha256: str) -> str:
    """Download ``url`` to ``dest_path`` atomically and verify its SHA-256."""
    parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dest_path}.{os.getpid()}.{threading.get_ident()}.part"
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {os.path.basename(dest_path)}: "
                f"expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp_path, dest_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return dest_path


def resolve_model_path(kind: str, model_path: Optional[str] = None) -> str:
    """Return a verified local ``.tflite`` path for ``kind`` (``face``/``selfie``).

    Explicit ``model_path`` or ``MEDIAPIPE_*_MODEL_PATH`` overrides bypass the
    managed cache check; otherwise the file in ``model_dir()`` is verified
    against its pinned SHA-256 and downloaded if missing or corrupted.
    """
    if kind not in MODELS:
        raise ValueError(f"Unknown MediaPipe model kind: {kind!r}")
    spec = MODELS[kind]

    explicit = (model_path or os.environ.get(spec["env_path"], "")).strip()
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"MediaPipe {kind} model not found: {explicit}")
        return explicit

    target = os.path.join(model_dir(), spec["filename"])
    if os.path.isfile(target) and _file_sha256(target) == spec["sha256"]:
        return target

    with _DOWNLOAD_LOCK:
        if os.path.isfile(target) and _file_sha256(target) == spec["sha256"]:
            return target
        return _download_verified(spec["url"], target, spec["sha256"])


def _import_vision():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    return mp, mp_tasks, vision


class FaceDetector:
    """Adapter around ``mediapipe.tasks.python.vision.FaceDetector``."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        model_path: Optional[str] = None,
        lazy: bool = True,
    ):
        self.min_detection_confidence = float(min_detection_confidence)
        self.model_path = model_path
        self._lock = threading.Lock()
        self._detector = None
        self._mp = None
        if not lazy:
            self._ensure_open()

    def _ensure_open(self):
        if self._detector is not None:
            return self._detector
        mp, mp_tasks, vision = _import_vision()
        resolved = resolve_model_path("face", self.model_path)
        options = vision.FaceDetectorOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=os.fspath(resolved)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=self.min_detection_confidence,
        )
        self._mp = mp
        self._detector = vision.FaceDetector.create_from_options(options)
        return self._detector

    def process(self, rgb_frame):
        """Detect faces in an RGB uint8 ``(H, W, 3)`` array."""
        if rgb_frame is None or getattr(rgb_frame, "size", 0) == 0:
            return SimpleNamespace(detections=[])
        import numpy as np

        rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got shape {rgb.shape}")
        img_h, img_w = rgb.shape[:2]
        if img_h <= 0 or img_w <= 0:
            return SimpleNamespace(detections=[])

        with self._lock:
            detector = self._ensure_open()
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

        detections = []
        for det in getattr(result, "detections", None) or ():
            bbox = det.bounding_box
            rel = SimpleNamespace(
                xmin=bbox.origin_x / float(img_w),
                ymin=bbox.origin_y / float(img_h),
                width=bbox.width / float(img_w),
                height=bbox.height / float(img_h),
            )
            detections.append(
                SimpleNamespace(
                    location_data=SimpleNamespace(relative_bounding_box=rel),
                    categories=list(getattr(det, "categories", None) or ()),
                )
            )
        return SimpleNamespace(detections=detections)

    def close(self) -> None:
        with self._lock:
            if self._detector is not None:
                try:
                    self._detector.close()
                finally:
                    self._detector = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class SelfieSegmenter:
    """Adapter around ``mediapipe.tasks.python.vision.ImageSegmenter``."""

    def __init__(self, model_path: Optional[str] = None, lazy: bool = True):
        self.model_path = model_path
        self._lock = threading.Lock()
        self._segmenter = None
        self._mp = None
        if not lazy:
            self._ensure_open()

    def _ensure_open(self):
        if self._segmenter is not None:
            return self._segmenter
        mp, mp_tasks, vision = _import_vision()
        resolved = resolve_model_path("selfie", self.model_path)
        options = vision.ImageSegmenterOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=os.fspath(resolved)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._mp = mp
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        return self._segmenter

    def process(self, rgb_frame):
        """Return ``SimpleNamespace(segmentation_mask=float32_2d_mask)``."""
        if rgb_frame is None or getattr(rgb_frame, "size", 0) == 0:
            raise ValueError("Cannot segment empty frame")
        import numpy as np

        rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got shape {rgb.shape}")

        with self._lock:
            segmenter = self._ensure_open()
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = segmenter.segment(mp_image)
            masks = getattr(result, "confidence_masks", None) or ()
            if not masks:
                raise RuntimeError("MediaPipe ImageSegmenter returned no confidence masks")
            idx = 1 if len(masks) > 1 else 0
            raw_mask = np.asarray(masks[idx].numpy_view(), dtype=np.float32)
            if raw_mask.ndim == 3 and raw_mask.shape[2] == 1:
                raw_mask = raw_mask[:, :, 0]
            mask = np.ascontiguousarray(raw_mask).copy()

        return SimpleNamespace(segmentation_mask=mask)

    def close(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                try:
                    self._segmenter.close()
                finally:
                    self._segmenter = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_face_detector(
    min_detection_confidence: float = 0.5,
    model_path: Optional[str] = None,
    lazy: bool = True,
) -> FaceDetector:
    """Create a MediaPipe Tasks ``FaceDetector`` wrapper."""
    return FaceDetector(
        min_detection_confidence=min_detection_confidence,
        model_path=model_path,
        lazy=lazy,
    )


def create_selfie_segmenter(
    model_path: Optional[str] = None,
    lazy: bool = True,
) -> SelfieSegmenter:
    """Create a MediaPipe Tasks ``SelfieSegmenter`` wrapper."""
    return SelfieSegmenter(model_path=model_path, lazy=lazy)


def ensure_models(verify_load: bool = False) -> Dict[str, str]:
    """Ensure both ``.tflite`` models are present and optionally smoke-load them."""
    paths = {kind: resolve_model_path(kind) for kind in MODELS}
    if verify_load:
        with create_face_detector(lazy=False):
            pass
        with create_selfie_segmenter(lazy=False):
            pass
    return paths
