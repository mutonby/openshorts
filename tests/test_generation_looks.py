"""Generation looks stay removable and safe for remote workers."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

import remote_worker
import video_looks


def test_worker_accepts_only_named_generation_looks():
    assert remote_worker.allowed_option("CLIP_COLOR_LOOK", "warm")
    assert not remote_worker.allowed_option("CLIP_COLOR_LOOK", "eq=brightness=1")
    assert not remote_worker.allowed_option("CLIP_COLOR_LOOK", ["warm"])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_generation_look_retains_clean_canonical_and_editor_can_restore_original(tmp_path, monkeypatch):
    import app as api
    monkeypatch.setenv("FFMPEG_ENCODER", "x264")
    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    source = directory / "fixture_clip_1.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x284:r=15:d=2",
                    "-c:v", "libx264", "-threads", "1", str(source)], check=True, timeout=20)
    original = hashlib.sha256(source.read_bytes()).digest()
    clip = {"start": 0, "end": 2}
    derivative = Path(video_looks.generation_copy(str(source), clip, "monochrome"))
    assert hashlib.sha256(source.read_bytes()).digest() == original
    assert derivative.name.startswith("recut_") and clip["color_filter"] == "monochrome"

    def pixel(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", "scale=1:1",
                                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=20)

    gray = pixel(derivative)
    assert max(gray) - min(gray) < 6
    clip["video_url"] = f"/videos/{ident}/{derivative.name}"
    (directory / "fixture_metadata.json").write_text(json.dumps({"shorts": [clip], "output_format": "vertical"}))
    monkeypatch.setattr(api, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.setattr(api, "jobs", {ident: {"status": "completed", "result": {"clips": [clip.copy()]}}})
    response = TestClient(api.app).post("/api/clip/rerender", json={"job_id": ident, "clip_index": 0,
        "segments": [{"start": 0, "end": 2}], "reapply_captions": False, "color_filter": "original"})
    assert response.status_code == 200, response.text
    current = directory / response.json()["new_video_url"].rsplit("/", 1)[-1]
    red = pixel(current)
    assert red[0] > 200 and red[1] < 30 and red[2] < 30
    assert hashlib.sha256(source.read_bytes()).digest() == original
