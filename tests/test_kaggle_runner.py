"""Unit tests for kaggle/runner.py, kaggle/hermes_trigger.py, and OpenShorts_Kaggle.ipynb."""
import json
import os
from pathlib import Path

import pytest

from kaggle import hermes_trigger, runner

ROOT = Path(__file__).resolve().parent.parent


def test_validate_config_and_defaults():
    cfg = runner.validate_config({
        "source": "https://www.twitch.tv/videos/123",
        "format": "vertical",
        "target_clips": 5,
        "clip_min_seconds": 15,
        "clip_max_seconds": 60,
        "layouts": "auto,punch_in",
        "caption_preset": "hormozi",
        "auto_hook": True,
        "auto_hook_style": "yellow",
    })
    assert cfg["format"] == "vertical"
    assert cfg["target_clips"] == 5
    assert cfg["layouts"] == ["auto", "punch_in"]
    assert cfg["caption_preset"] == "hormozi"
    assert cfg["auto_hook_style"] == "yellow"


def test_validate_config_rejects_bad_values():
    with pytest.raises(ValueError):
        runner.validate_config({"source": ""})
    with pytest.raises(ValueError):
        runner.validate_config({"source": "https://x", "format": "wide"})
    with pytest.raises(ValueError):
        runner.validate_config({"source": "https://x", "target_clips": 99})
    with pytest.raises(ValueError):
        runner.validate_config({"source": "https://x", "clip_min_seconds": 40, "clip_max_seconds": 42})
    with pytest.raises(ValueError):
        runner.validate_config({"source": "https://x", "caption_preset": "unknown"})


def test_job_env_wires_gpu_and_dashboard_controls(tmp_path):
    env = runner.job_env(
        {"PATH": "/usr/bin"},
        {
            "source": "https://youtu.be/abc",
            "target_clips": 6,
            "clip_min_seconds": 20,
            "clip_max_seconds": 55,
            "layouts": ["auto", "split"],
            "captions": True,
            "caption_preset": "hormozi",
            "auto_hook": True,
            "auto_hook_style": "dark",
            "auto_hook_seconds": 4,
            "gemini_model": "gemini-3.5-flash-lite",
        },
        {"GEMINI_API_KEY": " AIzaKey ", "UPLOAD_POST_API_KEY": "up-key"},
        repo=tmp_path / "repo",
        venv=tmp_path / "venv",
        cache=tmp_path / "cache",
        cuda_dirs=["/cuda/lib"],
        gpu=True,
    )
    assert env["TRANSCRIBE_BACKEND"] == "parakeet"
    assert env["ASR_LANGUAGE_PROBE"] == "1"
    assert env["WHISPER_DEVICE"] == "cuda"
    assert env["WHISPER_COMPUTE"] == "float16"
    assert env["WHISPER_MODEL"] == "large-v3-turbo"
    assert env["FFMPEG_ENCODER"] == "auto"
    assert env["FFMPEG_THREADS"] == "4"
    assert env["CLIP_TARGET_MIN"] == "6" and env["CLIP_TARGET_MAX"] == "6"
    assert env["CLIP_MIN_SECONDS"] == "20.0" and env["CLIP_MAX_SECONDS"] == "55.0"
    assert env["AUTO_LAYOUT"] == "1"
    assert env["SPLIT_LAYOUT"] == "1" and env["SPEAKER_SIGNAL"] == "1"
    # Non-default caption_preset disables default auto-captions so preset burns cleanly once.
    assert env["AUTO_CAPTIONS"] == "0"
    assert env["AUTO_HOOK"] == "1" and env["AUTO_HOOK_STYLE"] == "dark"
    assert env["AUTO_HOOK_SECONDS"] == "4"
    assert env["GEMINI_MODEL"] == "gemini-3.5-flash-lite"
    assert env["GEMINI_API_KEY"] == "AIzaKey"
    assert env["UPLOAD_POST_API_KEY"] == "up-key"
    assert env["LD_LIBRARY_PATH"] == "/cuda/lib"


def test_build_manifest_prefers_final_processed_clip(tmp_path):
    (tmp_path / "vod_metadata.json").write_text(json.dumps({
        "shorts": [
            {"video_title_for_youtube_short": "Clip One", "viral_hook_text": "Wait for it",
             "start": 10.0, "end": 40.0, "virality_score": 9.2},
        ],
        "cost_analysis": {"total_cost_usd": 0.01},
    }))
    (tmp_path / "vod_clip_1.mp4").write_bytes(b"raw")
    (tmp_path / "subtitled_123_vod_clip_1.mp4").write_bytes(b"subbed")
    (tmp_path / "preset_hormozi_vod_clip_1.mp4").write_bytes(b"styled-bytes")
    (tmp_path / "vod_clip_1.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nhi\n")

    manifest = runner.build_manifest(tmp_path, {"source": "https://twitch.tv/videos/1"}, zip_path=tmp_path / "clips.zip")
    assert manifest["clip_count"] == 1
    assert manifest["zip_file"] == "clips.zip"
    clip = manifest["clips"][0]
    assert clip["filename"] == "preset_hormozi_vod_clip_1.mp4"
    assert clip["title"] == "Clip One"
    assert clip["hook"] == "Wait for it"
    assert clip["srt_file"] == "vod_clip_1.srt"


def test_hermes_trigger_stages_valid_kaggle_kernel(tmp_path):
    stage = tmp_path / "staged"
    rc = hermes_trigger.main([
        "submit",
        "--kernel", "alice/openshorts-worker",
        "--source", "https://www.twitch.tv/videos/999",
        "--format", "vertical",
        "--target-clips", "4",
        "--layouts", "auto,punch_in",
        "--caption-preset", "hormozi",
        "--auto-hook",
        "--export-srt",
        "--dry-run-dir", str(stage),
        "--json",
    ])
    assert rc == 0
    meta = json.loads((stage / "kernel-metadata.json").read_text())
    assert meta["id"] == "alice/openshorts-worker"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["code_file"] == "run_openshorts.py"
    script = (stage / "run_openshorts.py").read_text()
    assert "https://www.twitch.tv/videos/999" in script
    assert '"caption_preset": "hormozi"' in script
    assert "osk.run_job(JOB_CONFIG" in script


def test_kaggle_notebook_is_valid_json_and_uses_runner():
    nb = json.loads((ROOT / "kaggle" / "OpenShorts_Kaggle.ipynb").read_text())
    assert nb["metadata"]["kaggle"]["isGpuEnabled"] is True
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is True
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "osk.setup()" in code
    assert "osk.run_job(JOB_CONFIG" in code
    assert "job_config.json" in code
