"""Unit tests for the fused GPU analysis + render + burn pipeline helpers."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import ffmpeg_utils
import gpu_analyze
import gpu_render
import hooks
import transcribe_backends


class TestClipAnalysis:
    def _make_analysis(self, tmp_path, n_frames=20, small_w=480, small_h=270):
        tn2_path = tmp_path / "tn2.raw"
        sm_path = tmp_path / "sm.raw"
        tn2 = np.zeros((n_frames, 27, 48, 3), dtype=np.uint8)
        small_indices = list(range(0, n_frames, 4))
        small = np.zeros((len(small_indices), small_h, small_w, 3), dtype=np.uint8)
        tn2.tofile(tn2_path)
        small.tofile(sm_path)
        meta = {
            "orig_w": 1920, "orig_h": 1080,
            "src_fps": 24.0, "fps": 24.0, "keep_every": 1,
            "frames": n_frames,
            "small_w": small_w, "small_h": small_h, "small_rgb": True,
            "small_indices": small_indices,
            "pts_us": [int(i * 1_000_000 / 24.0) for i in range(n_frames)],
            "color_space": "bt709", "color_range": "tv",
        }
        return gpu_analyze.ClipAnalysis(
            "source.mp4", 0.0, n_frames / 24.0, meta,
            str(tn2_path), str(sm_path), str(tmp_path),
        )

    def test_faces_at_memoizes_per_slot(self, tmp_path, monkeypatch):
        a = self._make_analysis(tmp_path)
        calls = []

        def fake_detect(rgb):
            calls.append(rgb.shape)
            return [{"box": [25, 25, 50, 50], "score": 2500}]

        import sys
        fake_main = SimpleNamespace(detect_face_candidates_rgb=fake_detect)
        monkeypatch.setitem(sys.modules, "main", fake_main)

        # Frame 0 and frame 1 map to nearest slot 0 -> detector runs only once.
        f0 = a.faces_at(0)
        f1 = a.faces_at(1)
        assert f0 == f1
        assert len(calls) == 1
        assert calls[0] == (270, 480, 3)
        # 480x270 -> 1920x1080 is 4x scale
        assert f0[0]["box"] == [100, 100, 200, 200]
        a.close()

    def test_detectors_get_a_copy_not_the_mapped_file(self, tmp_path, monkeypatch):
        a = self._make_analysis(tmp_path)
        seen = []

        def fake_detect(rgb):
            seen.append(rgb)
            return []

        import sys
        monkeypatch.setitem(sys.modules, "main", SimpleNamespace(
            detect_face_candidates_rgb=fake_detect,
            detect_person_yolo=lambda f: seen.append(f),
            detect_persons_yolo_batch=lambda fs: [seen.append(f) for f in fs]))
        a.faces_at(0)
        a.prepopulate_yolo_batch([0])
        a._yolo_cache.clear()
        a.person_yolo_at(0)
        assert len(seen) == 3
        for frame in seen:
            assert not np.shares_memory(frame, a.small_frames)
        a.close()

    def test_project_faces_for_hook_maps_source_box_into_vertical_output(self, tmp_path, monkeypatch):
        a = self._make_analysis(tmp_path, n_frames=48)
        # Put one face dead-center in a 1920x1080 frame: x=860..1060, y=440..640
        monkeypatch.setattr(a, "faces_at",
                            lambda idx, orig_coords=True: [{"box": [860, 440, 200, 200], "score": 40000}])
        # Plan crops center 608x1080 at x=656 into full 1080x1920 output
        plan_scenes = [{
            "ss": 0.0, "dur": 2.0,
            "layers": [{"src": [656.0, 0.0, 608.0, 1080.0], "dst": [0, 0, 1080, 1920]}],
        }]
        frames = a.project_faces_for_hook(plan_scenes, out_w=1080, out_h=1920, window_end=2.0, samples=4)
        assert len(frames) == 4 and len(frames[0]) == 1
        # Center of 1080 height: y0=440/1080≈0.407, y1=640/1080≈0.593
        x0, y0, x1, y1 = frames[0][0]
        assert 0.30 < x0 < 0.40 and 0.60 < x1 < 0.70
        assert abs(y0 - 440 / 1080) < 0.01 and abs(y1 - 640 / 1080) < 0.01
        a.close()

    def test_project_faces_for_hook_ignores_blurred_backdrop_layer(self, tmp_path, monkeypatch):
        a = self._make_analysis(tmp_path, n_frames=24)
        monkeypatch.setattr(a, "faces_at",
                            lambda idx, orig_coords=True: [{"box": [860, 440, 200, 200], "score": 40000}])
        plan_scenes = [{
            "ss": 0.0, "dur": 1.0,
            "layers": [
                {"src": [0.0, 0.0, 1920.0, 1080.0], "dst": [0, 0, 1080, 1920],
                 "blur": {"sigma": 12.0, "w": 270, "h": 480}},
                {"src": [0.0, 0.0, 1920.0, 1080.0], "dst": [0, 656, 1080, 608]},
            ],
        }]
        frames = a.project_faces_for_hook(plan_scenes, out_w=1080, out_h=1920, window_end=1.0, samples=2)
        assert len(frames) == 2 and len(frames[0]) == 1
        # Face should land inside the letterboxed foreground band [656..1264]/1920
        _, y0, _, y1 = frames[0][0]
        assert y0 > 656 / 1920 and y1 < 1264 / 1920
        a.close()


class TestRenderFused:
    def test_render_fused_writes_plan_and_checks_outputs(self, tmp_path, monkeypatch):
        out_clean = tmp_path / "clean.mp4"
        out_mark = tmp_path / "mark.mp4"
        captured = {}

        def fake_run(cmd, capture_output, text, timeout):
            with open(cmd[2]) as f:
                captured["plan"] = json.load(f)
            captured["cmd"] = cmd
            out_clean.write_bytes(b"clean-mp4-data")
            out_mark.write_bytes(b"mark-mp4-data")
            return SimpleNamespace(returncode=0, stderr="osrender: 120 frames\n", stdout="")

        monkeypatch.setattr(gpu_render, "BIN", "/fake/osrender")
        monkeypatch.setattr(gpu_render, "encoder_options", lambda tier=None: [["preset", "p1"], ["cq", "24"]])
        monkeypatch.setattr(subprocess, "run", fake_run)

        ok = gpu_render.render_fused(
            "source.mp4",
            [{"ss": 0.0, "dur": 5.0, "layers": [{"src": [0, 0, 1920, 1080], "dst": [0, 0, 1080, 1920]}]}],
            1080, 1920, 24.0, 120,
            ss_clip=10.0, to_clip=15.0, keep_every=1,
            audio_input="audio.m4a",
            burn={"outputs": [
                {"stage": "clean", "path": str(out_clean)},
                {"stage": "mark", "path": str(out_mark)},
            ]},
        )
        assert ok is True
        assert captured["plan"]["ss_clip"] == 10.0
        assert captured["plan"]["to_clip"] == 15.0
        assert captured["plan"]["audio_input"] == "audio.m4a"
        assert len(captured["plan"]["burn"]["outputs"]) == 2

    def test_render_fused_cleans_up_partial_outputs_on_failure(self, tmp_path, monkeypatch):
        out_clean = tmp_path / "clean.mp4"
        out_mark = tmp_path / "mark.mp4"

        def fake_run(cmd, capture_output, text, timeout):
            out_clean.write_bytes(b"partial")
            return SimpleNamespace(returncode=1, stderr="encode error\n", stdout="")

        monkeypatch.setattr(gpu_render, "BIN", "/fake/osrender")
        monkeypatch.setattr(gpu_render, "encoder_options", lambda tier=None: [["preset", "p1"]])
        monkeypatch.setattr(subprocess, "run", fake_run)

        ok = gpu_render.render_fused(
            "source.mp4",
            [{"ss": 0.0, "dur": 5.0, "layers": []}],
            1080, 1920, 24.0, 120,
            ss_clip=0.0, to_clip=5.0,
            burn={"outputs": [
                {"stage": "clean", "path": str(out_clean)},
                {"stage": "mark", "path": str(out_mark)},
            ]},
        )
        assert ok is False
        assert not out_clean.exists() and not out_mark.exists()


def test_extract_audio_clip_builds_loudnorm_aac_cmd(tmp_path, monkeypatch):
    out_m4a = tmp_path / "aud.m4a"
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        out_m4a.write_bytes(b"a" * 512)
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setenv("AUDIO_NORMALIZE", "1")
    monkeypatch.setattr(subprocess, "run", fake_run)

    res = ffmpeg_utils.extract_audio_clip("in.mp4", str(out_m4a), 12.5, 30.0)
    assert res == str(out_m4a)
    cmd = seen["cmd"]
    assert "-vn" in cmd and "-af" in cmd and ffmpeg_utils.LOUDNORM_FILTER in cmd
    assert "-c:a" in cmd and "aac" in cmd


def test_plan_hook_overlay_uses_precomputed_faces_without_video_decode(tmp_path, monkeypatch):
    hook_img = tmp_path / "hook.png"
    from PIL import Image
    Image.new("RGBA", (600, 120), (255, 255, 255, 255)).save(hook_img)
    monkeypatch.setattr(hooks, "create_hook_image", lambda *a, **k: (str(hook_img), 600, 120))

    spec = hooks.plan_hook_overlay(
        "Test hook title",
        video_width=1080, video_height=1920,
        precomputed_faces=[[(0.3, 0.35, 0.7, 0.55)]],
        duration=4.5,
    )
    assert spec["img_path"].endswith("_clip.png")
    assert spec["scale"] == 1.0
    assert spec["y_frac"] is not None
    assert 0 <= spec["x"] <= 1080 - 600
    assert 0 <= spec["y"] <= 1920 - 120


def test_hf_offline_restores_env_and_constant(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    hfc = None
    try:
        import huggingface_hub.constants as hfc
        monkeypatch.setattr(hfc, "HF_HUB_OFFLINE", False)
    except Exception:
        hfc = None

    with transcribe_backends._hf_offline():
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        if hfc is not None:
            assert hfc.HF_HUB_OFFLINE is True

    assert "HF_HUB_OFFLINE" not in os.environ
    if hfc is not None:
        assert hfc.HF_HUB_OFFLINE is False


def test_hf_offline_leaves_a_first_import_of_the_hub_online(tmp_path, monkeypatch):
    """The hub reads HF_HUB_OFFLINE once, when it is imported. When that first
    import happened inside the block, it stayed offline afterwards and a fresh
    install could not download its Whisper model."""
    pkg = tmp_path / "huggingface_hub"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "constants.py").write_text(
        "import os\nHF_HUB_OFFLINE = os.environ.get('HF_HUB_OFFLINE') == '1'\n")
    for name in [m for m in sys.modules if m.split(".")[0] == "huggingface_hub"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    try:
        with transcribe_backends._hf_offline():
            hub = sys.modules["huggingface_hub.constants"]
            assert hub.HF_HUB_OFFLINE is True
        assert hub.HF_HUB_OFFLINE is False
    finally:
        for name in ("huggingface_hub.constants", "huggingface_hub"):
            sys.modules.pop(name, None)
