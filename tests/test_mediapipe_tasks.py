"""MediaPipe Tasks migration: lockfile pins, model caching, and wrapper parity."""
import hashlib
import io
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import hook_placement  # noqa: E402
import mediapipe_tasks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _lock_packages(path: Path) -> dict:
    pkgs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            pkgs[name.lower()] = ver
    return pkgs


class TestDependenciesAndDockerfile:
    def test_mediapipe_pin_matches_across_requirements_and_locks(self):
        req = _lock_packages(ROOT / "requirements.txt")
        cpu = _lock_packages(ROOT / "requirements-cpu.lock")
        gpu = _lock_packages(ROOT / "requirements-gpu.lock")

        assert req["mediapipe"] == "1.3.0"
        assert cpu["mediapipe"] == req["mediapipe"]
        assert gpu["mediapipe"] == req["mediapipe"]

        # mediapipe 1.3.0 direct dependencies must all stay present in both locks.
        for dep in (
            "absl-py",
            "certifi",
            "flatbuffers",
            "matplotlib",
            "numpy",
            "opencv-contrib-python",
            "sounddevice",
        ):
            assert dep in cpu, f"{dep} missing from requirements-cpu.lock"
            assert dep in gpu, f"{dep} missing from requirements-gpu.lock"

    def test_dockerfile_prebakes_mediapipe_models_outside_app(self):
        text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "MEDIAPIPE_MODEL_DIR=/opt/mediapipe-models" in text
        assert "mediapipe_tasks.ensure_models" in text

    def test_dockerfile_installs_gl_libs_mediapipe_tasks_links_against(self):
        # mediapipe >= 1.3.0's mediapipe/tasks/c/libmediapipe.so has hard
        # DT_NEEDED entries for libEGL.so.1 and libGLESv2.so.2 and no longer
        # vendors them (0.10.x shipped mediapipe.libs/), so the image must
        # install the glvnd packages that provide them or face detection dies
        # with "OSError: libGLESv2.so.2: cannot open shared object file".
        text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        for pkg in ("libegl1", "libgles2", "libgl1"):
            assert re.search(rf"^\s*{pkg} \\$", text, re.MULTILINE), \
                f"{pkg} missing from the Dockerfile runtime libs"

    def test_no_legacy_mp_solutions_calls_remain(self):
        for py in ROOT.glob("*.py"):
            src = py.read_text(encoding="utf-8")
            assert "mp.solutions." not in src, f"legacy mp.solutions call left in {py.name}"


class TestModelResolution:
    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="Unknown MediaPipe model"):
            mediapipe_tasks.resolve_model_path("unknown")

    def test_missing_explicit_override_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            mediapipe_tasks.resolve_model_path("face", str(tmp_path / "missing.tflite"))

    def test_explicit_override_returns_existing_file(self, tmp_path, monkeypatch):
        custom = tmp_path / "custom_face.tflite"
        custom.write_bytes(b"custom-model")
        monkeypatch.setenv("MEDIAPIPE_FACE_MODEL_PATH", str(custom))
        assert mediapipe_tasks.resolve_model_path("face") == str(custom)

    def test_uses_cached_file_when_sha256_matches_without_network(self, tmp_path, monkeypatch):
        payload = b"valid-tflite-payload"
        digest = hashlib.sha256(payload).hexdigest()
        spec = dict(mediapipe_tasks.MODELS["face"], sha256=digest)
        monkeypatch.setitem(mediapipe_tasks.MODELS, "face", spec)
        monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))
        (tmp_path / spec["filename"]).write_bytes(payload)

        def fail_download(*_a, **_kw):
            raise AssertionError("cached file with matching sha256 must not download")

        monkeypatch.setattr(mediapipe_tasks.urllib.request, "urlopen", fail_download)
        assert mediapipe_tasks.resolve_model_path("face") == str(tmp_path / spec["filename"])

    def test_downloads_and_verifies_sha256(self, tmp_path, monkeypatch):
        payload = b"downloaded-model-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        spec = dict(mediapipe_tasks.MODELS["selfie"], sha256=digest)
        monkeypatch.setitem(mediapipe_tasks.MODELS, "selfie", spec)
        monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        monkeypatch.setattr(mediapipe_tasks.urllib.request, "urlopen",
                            lambda url, timeout=60: _Resp(payload))
        got = mediapipe_tasks.resolve_model_path("selfie")
        assert Path(got).read_bytes() == payload

    def test_corrupt_download_raises_and_cleans_part_file(self, tmp_path, monkeypatch):
        spec = dict(mediapipe_tasks.MODELS["face"], sha256="0" * 64)
        monkeypatch.setitem(mediapipe_tasks.MODELS, "face", spec)
        monkeypatch.setenv("MEDIAPIPE_MODEL_DIR", str(tmp_path))

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        monkeypatch.setattr(mediapipe_tasks.urllib.request, "urlopen",
                            lambda url, timeout=60: _Resp(b"corrupt"))
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            mediapipe_tasks.resolve_model_path("face")
        assert list(tmp_path.iterdir()) == []


def _install_fake_mediapipe(monkeypatch, face_boxes=(), masks=()):
    """Install lightweight fake ``mediapipe`` Tasks objects for CI."""
    closed = {"face": 0, "seg": 0}
    seen_images = []

    class FakeImageFormat:
        SRGB = "SRGB"

    class FakeImage:
        def __init__(self, image_format, data):
            assert image_format == FakeImageFormat.SRGB
            assert data.flags["C_CONTIGUOUS"]
            assert data.dtype == np.uint8
            self.data = data
            seen_images.append(data.shape)

    class FakeBaseOptions:
        def __init__(self, model_asset_path):
            self.model_asset_path = model_asset_path

    class FakeRunningMode:
        IMAGE = "IMAGE"

    class FakeFaceDetectorOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeFaceDetector:
        @classmethod
        def create_from_options(cls, options):
            return cls()

        def detect(self, mp_image):
            dets = [
                SimpleNamespace(
                    bounding_box=SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h),
                    categories=[SimpleNamespace(score=0.95)],
                )
                for (x, y, w, h) in face_boxes
            ]
            return SimpleNamespace(detections=dets)

        def close(self):
            closed["face"] += 1

    class FakeMask:
        def __init__(self, arr):
            self._arr = arr

        def numpy_view(self):
            return self._arr

    class FakeImageSegmenterOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeImageSegmenter:
        @classmethod
        def create_from_options(cls, options):
            return cls()

        def segment(self, mp_image):
            return SimpleNamespace(confidence_masks=[FakeMask(m) for m in masks])

        def close(self):
            closed["seg"] += 1

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.Image = FakeImage
    fake_mp.ImageFormat = FakeImageFormat

    fake_tasks_py = types.ModuleType("mediapipe.tasks.python")
    fake_tasks_py.BaseOptions = FakeBaseOptions

    fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
    fake_vision.RunningMode = FakeRunningMode
    fake_vision.FaceDetectorOptions = FakeFaceDetectorOptions
    fake_vision.FaceDetector = FakeFaceDetector
    fake_vision.ImageSegmenterOptions = FakeImageSegmenterOptions
    fake_vision.ImageSegmenter = FakeImageSegmenter

    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.ModuleType("mediapipe.tasks"))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", fake_tasks_py)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)
    return closed, seen_images


class TestFaceDetectorWrapper:
    def test_normalizes_pixel_boxes_to_relative_coordinates(self, tmp_path, monkeypatch):
        model_file = tmp_path / "face.tflite"
        model_file.write_bytes(b"ok")
        closed, _ = _install_fake_mediapipe(monkeypatch, face_boxes=[(160, 120, 80, 120)])

        det = mediapipe_tasks.create_face_detector(model_path=str(model_file), lazy=False)
        try:
            # Non-contiguous slice tests ascontiguousarray handling.
            frame = np.zeros((480, 640, 3), dtype=np.uint8)[:, ::2, :]  # (480, 320, 3)
            res = det.process(frame)
            assert len(res.detections) == 1
            box = res.detections[0].location_data.relative_bounding_box
            assert box.xmin == pytest.approx(160 / 320)
            assert box.ymin == pytest.approx(120 / 480)
            assert box.width == pytest.approx(80 / 320)
            assert box.height == pytest.approx(120 / 480)
        finally:
            det.close()
            det.close()  # idempotent
        assert closed["face"] == 1

    def test_empty_frame_returns_no_detections(self, tmp_path, monkeypatch):
        model_file = tmp_path / "face.tflite"
        model_file.write_bytes(b"ok")
        _install_fake_mediapipe(monkeypatch)
        with mediapipe_tasks.create_face_detector(model_path=str(model_file)) as det:
            assert det.process(None).detections == []
            assert det.process(np.zeros((0, 0, 3), dtype=np.uint8)).detections == []


class TestSelfieSegmenterWrapper:
    def test_squeezes_3d_mask_and_returns_owned_2d_float32(self, tmp_path, monkeypatch):
        model_file = tmp_path / "selfie.tflite"
        model_file.write_bytes(b"ok")
        raw = np.full((64, 32, 1), 0.75, dtype=np.float32)
        closed, _ = _install_fake_mediapipe(monkeypatch, masks=[raw])

        with mediapipe_tasks.create_selfie_segmenter(model_path=str(model_file), lazy=False) as seg:
            res = seg.process(np.zeros((64, 32, 3), dtype=np.uint8))
            mask = res.segmentation_mask
            assert mask.shape == (64, 32)
            assert mask.dtype == np.float32
            assert float(mask.mean()) == pytest.approx(0.75)
            # Mutating original buffer does not affect returned copy.
            raw.fill(0.0)
            assert float(mask.mean()) == pytest.approx(0.75)
        assert closed["seg"] == 1

    def test_two_mask_output_picks_foreground_channel(self, tmp_path, monkeypatch):
        model_file = tmp_path / "selfie.tflite"
        model_file.write_bytes(b"ok")
        bg = np.zeros((16, 16), dtype=np.float32)
        fg = np.ones((16, 16), dtype=np.float32)
        _install_fake_mediapipe(monkeypatch, masks=[bg, fg])

        with mediapipe_tasks.create_selfie_segmenter(model_path=str(model_file), lazy=False) as seg:
            mask = seg.process(np.zeros((16, 16, 3), dtype=np.uint8)).segmentation_mask
            assert float(mask.mean()) == pytest.approx(1.0)


class TestCallers:
    def test_hook_placement_detector_uses_tasks_wrapper(self, tmp_path, monkeypatch):
        model_file = tmp_path / "face.tflite"
        model_file.write_bytes(b"ok")
        monkeypatch.setenv("MEDIAPIPE_FACE_MODEL_PATH", str(model_file))
        monkeypatch.setattr(hook_placement, "_DETECTOR", None)
        _install_fake_mediapipe(monkeypatch, face_boxes=[(100, 50, 50, 50)])
        try:
            det = hook_placement._detector()
            res = det.process(np.zeros((100, 200, 3), dtype=np.uint8))
            b = res.detections[0].location_data.relative_bounding_box
            assert (b.xmin, b.ymin, b.width, b.height) == pytest.approx((0.5, 0.5, 0.25, 0.5))
        finally:
            if hook_placement._DETECTOR is not None:
                hook_placement._DETECTOR.close()
            monkeypatch.setattr(hook_placement, "_DETECTOR", None)

    def test_pro_mode_count_faces_accepts_wrapper_detections(self, tmp_path, monkeypatch):
        import pro_mode
        model_file = tmp_path / "face.tflite"
        model_file.write_bytes(b"ok")
        _install_fake_mediapipe(
            monkeypatch,
            face_boxes=[(10, 10, 100, 100), (200, 10, 10, 10)],  # 2nd < 40% of 1st
        )
        with mediapipe_tasks.create_face_detector(model_path=str(model_file), lazy=False) as det:
            res = det.process(np.zeros((480, 270, 3), dtype=np.uint8))
            count, best = pro_mode._count_faces(res.detections)
            assert count == 1
            assert best.width == pytest.approx(100 / 270)


def test_real_mediapipe_tasks_end_to_end_when_installed(tmp_path, monkeypatch):
    """Skipped in minimal CI; exercised when mediapipe>=1.3.0 is installed."""
    mp = pytest.importorskip("mediapipe")
    if not hasattr(mp, "tasks"):
        pytest.skip("mediapipe.tasks unavailable")
    cv2 = pytest.importorskip("cv2")
    gif = ROOT / "screenshots" / "split-before-after.gif"
    if not gif.exists():
        pytest.skip("sample gif absent")

    cap = cv2.VideoCapture(str(gif))
    ok, frame = cap.read()
    cap.release()
    assert ok
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mediapipe_tasks.create_face_detector(lazy=False) as det:
        res = det.process(rgb)
        assert len(res.detections) >= 1
        for d in res.detections:
            b = d.location_data.relative_bounding_box
            assert 0.0 <= b.xmin <= 1.0 and 0.0 <= b.ymin <= 1.0
            assert 0.0 < b.width <= 1.0 and 0.0 < b.height <= 1.0

    with mediapipe_tasks.create_selfie_segmenter(lazy=False) as seg:
        small = cv2.resize(frame, (144, 256))
        srgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res = seg.process(srgb)
        assert res.segmentation_mask.shape == (256, 144)
        assert res.segmentation_mask.dtype == np.float32
        assert 0.0 <= float(res.segmentation_mask.min()) <= float(res.segmentation_mask.max()) <= 1.0
