"""mediapipe_compat: the legacy objects where ``mp.solutions`` exists, the same
interface over the Tasks API where it does not (Python 3.13 / Colab), and
pinned, hash-checked model downloads. No real mediapipe needed: fakes stand
in for both APIs."""
import hashlib
import io
import sys
import types

import numpy as np
import pytest

import mediapipe_compat as mc


class _FakeLegacyDetector:
    def __init__(self, **kw):
        self.kw = kw


class _FakeLegacySegmenter:
    def __init__(self, **kw):
        self.kw = kw


def _legacy_mp():
    mp = types.ModuleType("mediapipe")
    mp.solutions = types.SimpleNamespace(
        face_detection=types.SimpleNamespace(FaceDetection=_FakeLegacyDetector),
        selfie_segmentation=types.SimpleNamespace(SelfieSegmentation=_FakeLegacySegmenter))
    return mp


class _NoSolutions(types.ModuleType):
    """Like mediapipe >= 0.10.30: the attribute itself raises."""

    def __getattr__(self, name):
        if name == "solutions":
            raise AttributeError("module 'mediapipe' has no attribute 'solutions'")
        raise AttributeError(name)


def _tasks_mp(detections=(), masks=()):
    mp = _NoSolutions("mediapipe")
    mp.ImageFormat = types.SimpleNamespace(SRGB="srgb")
    seen = {}

    class Image:
        def __init__(self, image_format, data):
            seen["image"] = (image_format, data.flags["C_CONTIGUOUS"], data.dtype)
            self.data = data
    mp.Image = Image

    class Detector:
        def detect(self, image):
            return types.SimpleNamespace(detections=list(detections))

        def close(self):
            seen["detector_closed"] = True

    class Segmenter:
        def segment(self, image):
            return types.SimpleNamespace(confidence_masks=[
                types.SimpleNamespace(numpy_view=lambda m=m: m) for m in masks])

        def close(self):
            seen["segmenter_closed"] = True

    def options(**kw):
        seen.setdefault("options", []).append(kw)
        return kw

    vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="image"),
        FaceDetectorOptions=options, ImageSegmenterOptions=options,
        FaceDetector=types.SimpleNamespace(create_from_options=lambda o: Detector()),
        ImageSegmenter=types.SimpleNamespace(create_from_options=lambda o: Segmenter()))
    python = types.ModuleType("mediapipe.tasks.python")
    python.vision = vision
    python.BaseOptions = lambda model_asset_path: {"model": model_asset_path}
    tasks = types.ModuleType("mediapipe.tasks")
    tasks.python = python
    mp.tasks = tasks
    return mp, {"mediapipe": mp, "mediapipe.tasks": tasks, "mediapipe.tasks.python": python}, seen


def _detection(x, y, w, h, score=0.9):
    return types.SimpleNamespace(
        bounding_box=types.SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h),
        categories=[types.SimpleNamespace(score=score)])


@pytest.fixture
def no_download(monkeypatch):
    monkeypatch.setattr(mc, "model_path", lambda name: f"/models/{name}")


def test_legacy_mediapipe_gets_its_own_objects(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", _legacy_mp())
    assert mc.has_legacy()
    det = mc.face_detection(model_selection=1, min_detection_confidence=0.5)
    assert isinstance(det, _FakeLegacyDetector)
    assert det.kw == {"model_selection": 1, "min_detection_confidence": 0.5}
    seg = mc.selfie_segmentation(model_selection=0)
    assert isinstance(seg, _FakeLegacySegmenter) and seg.kw == {"model_selection": 0}


def test_no_solutions_means_tasks(monkeypatch):
    mp, modules, _ = _tasks_mp()
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    assert not mc.has_legacy()
    assert isinstance(mc.face_detection(), mc._TasksFaceDetection)
    assert isinstance(mc.selfie_segmentation(), mc._TasksSelfieSegmentation)


def test_tasks_boxes_become_legacy_frame_fractions(monkeypatch, no_download):
    mp, modules, seen = _tasks_mp(detections=[_detection(100, 50, 40, 80, 0.8)])
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    det = mc.face_detection(model_selection=1, min_detection_confidence=0.5)
    assert "options" not in seen                      # nothing loaded before first use
    frame = np.zeros((200, 400, 3), np.uint8)[:, ::-1]  # a non-contiguous view
    result = det.process(frame)
    (d,) = result.detections
    box = d.location_data.relative_bounding_box
    assert (box.xmin, box.ymin, box.width, box.height) == (0.25, 0.25, 0.1, 0.4)
    assert d.score == [0.8]
    assert seen["image"] == ("srgb", True, np.uint8)
    (opts,) = seen["options"]
    assert opts["base_options"] == {"model": "/models/face_detection_full_range_sparse.tflite"}
    assert opts["min_detection_confidence"] == 0.5
    det.close()
    assert seen["detector_closed"]


def test_short_range_and_no_face_is_none(monkeypatch, no_download):
    mp, modules, seen = _tasks_mp(detections=[])
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    det = mc.face_detection(model_selection=0)
    # The legacy result says None, and callers test `if not results.detections`.
    assert det.process(np.zeros((10, 10, 3), np.uint8)).detections is None
    assert seen["options"][0]["base_options"] == {"model": "/models/blaze_face_short_range.tflite"}


def test_segmentation_mask_is_2d_float32(monkeypatch, no_download):
    person = np.full((6, 8, 1), 0.75, np.float32)
    mp, modules, seen = _tasks_mp(masks=[person])
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    seg = mc.selfie_segmentation(model_selection=0)
    mask = seg.process(np.zeros((6, 8, 3), np.uint8)).segmentation_mask
    assert mask.shape == (6, 8) and mask.dtype == np.float32 and float(mask.mean()) == 0.75
    assert mask.base is not person                    # a copy, not the result's buffer
    assert seen["options"][0]["base_options"] == {"model": "/models/selfie_segmenter.tflite"}
    seg.close()
    assert seen["segmenter_closed"]


def test_every_selection_has_a_pinned_model():
    for name in list(mc.FACE_MODELS.values()) + list(mc.SELFIE_MODELS.values()):
        url, digest = mc.MODELS[name]
        assert url.startswith("https://storage.googleapis.com/") and len(digest) == 64
    # Every caller asks for full range: it must be the file the legacy API ran.
    assert mc.FACE_MODELS[1] == "face_detection_full_range_sparse.tflite"


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _pin(monkeypatch, payload):
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(mc.MODELS, "test.tflite", ("https://example.invalid/test.tflite", digest))


def test_model_is_fetched_once_and_checked(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))
    payload = b"model-bytes" * 1000
    _pin(monkeypatch, payload)
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return _Resp(payload)

    path = mc.model_path("test.tflite", fetch=fetch)
    assert open(path, "rb").read() == payload
    assert mc.model_path("test.tflite", fetch=fetch) == path
    assert calls == ["https://example.invalid/test.tflite"]       # cached the second time
    assert [p.name for p in tmp_path.iterdir()] == ["test.tflite"]  # no part file left


def test_corrupt_cache_is_fetched_again(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))
    payload = b"good"
    _pin(monkeypatch, payload)
    (tmp_path / "test.tflite").write_bytes(b"truncated")
    path = mc.model_path("test.tflite", fetch=lambda url, timeout: _Resp(payload))
    assert open(path, "rb").read() == payload


def test_wrong_download_raises_and_leaves_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))
    _pin(monkeypatch, b"expected")
    with pytest.raises(RuntimeError, match="sha256"):
        mc.model_path("test.tflite", fetch=lambda url, timeout: _Resp(b"something else"))
    assert list(tmp_path.iterdir()) == []
