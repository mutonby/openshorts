"""Exercise the media library through the editor endpoints and FFmpeg."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import uuid

import pytest
from starlette.testclient import TestClient

import broll
import cue_effects
import endcard
import export_quality
import media_library
import music


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Needs FFmpeg")
    monkeypatch.setenv("OPENSHORTS_MEDIA_LIBRARY_DIR", str(tmp_path / "originals"))
    monkeypatch.setenv("FFMPEG_ENCODER", "x264")
    return tmp_path


@pytest.fixture
def clip_job(workspace, monkeypatch):
    api = pytest.importorskip("app")
    ident = str(uuid.uuid4())
    directory = workspace / ident
    directory.mkdir()
    body = directory / "fixture_clip_1.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=180x320:r=30:d=2",
        "-f", "lavfi", "-i", "sine=frequency=400:duration=2", "-c:v", "libx264", "-threads", "1", "-c:a", "aac", str(body),
    ], check=True, timeout=20)
    clip = {"start": 0, "end": 2, "video_url": f"/videos/{ident}/{body.name}"}
    meta = directory / "fixture_metadata.json"
    meta.write_text(json.dumps({"shorts": [clip], "output_format": "vertical", "transcript": {"language": "en", "segments": [
        {"words": [{"word": " Opening", "start": 0.1, "end": 0.6}]},
    ]}}))
    monkeypatch.setattr(api, "OUTPUT_DIR", str(workspace))
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.setattr(api, "jobs", {ident: {"status": "completed", "result": {"clips": [clip.copy()]}}})
    return TestClient(api.app), ident, directory, body, meta


def test_original_catalog_and_imports_keep_provenance_and_reuse_project_assets(clip_job):
    client, ident, directory, _, _ = clip_job
    items = client.get("/api/media-library").json()["items"]
    assert [sum(item["kind"] == kind for item in items) for kind in ("music", "loop", "intro")] == [3, 3, 3]
    assert all(item["attribution"]["license"] == "CC0-1.0" for item in items)
    for kind, slug, view in (("music", "night-transit", music.assets), ("loop", "grid-current", broll.assets)):
        path = f"/api/clip/{ident}/0/library/{kind}/{slug}"
        response = client.post(path)
        assert response.status_code == 201, response.text
        asset = response.json()
        assert view(directory)[asset["id"]]["attribution"]["catalog_id"] == slug
        assert client.post(path).json()["id"] == asset["id"]
        assert client.get(f"/api/media-library/{kind}/{slug}/preview").status_code == 200
    assert client.post(f"/api/clip/{uuid.uuid4()}/0/library/music/night-transit").status_code == 404


def test_intro_and_uploaded_cue_survive_editor_save_and_keep_body_timing(clip_job):
    client, ident, directory, body, meta = clip_job
    original_hash = hashlib.sha256(body.read_bytes()).digest()
    source_sound = media_library.asset_path("music", "morning-glass")
    uploaded = client.post(f"/api/clip/{ident}/0/music/assets", files={"file": ("custom.wav", source_sound.read_bytes())})
    assert uploaded.status_code == 201, uploaded.text
    cue_id = uploaded.json()["id"]
    cue = {"kind": "custom_sound", "asset_id": cue_id, "source_time": 0.4, "duration": 0.3, "volume": 0.5}
    request = {"job_id": ident, "clip_index": 0, "segments": [{"start": 0, "end": 2}], "reapply_captions": False,
               "intro_id": "wait-what", "endcard": {"duration": 1, "sound": "silent"},
               "cue_effects": [cue]}
    response = client.post("/api/clip/rerender", json=request)
    assert response.status_code == 200, response.text
    saved = response.json()
    served = directory / Path(saved["new_video_url"]).name
    assert saved["duration"] == 2 and saved["intro_duration"] == 1.5 and saved["export_duration"] == 4.5
    assert saved["cue_effects"] == [cue]
    ancestor = media_library.intro_body_name(endcard.body_name(served.name))
    assert ancestor.startswith("recut_") and (directory / ancestor).is_file()
    assert hashlib.sha256(body.read_bytes()).digest() == original_hash
    assert export_quality.validate(served, expected_duration=4.5, output_format="vertical", audio_expected=True, decode=True)["valid"]
    clip = json.loads(meta.read_text())["shorts"][0]
    assert clip["intro_id"] == "wait-what" and clip["cue_effects"] == [cue]
    edl = client.get(f"/api/clip/{ident}/0/edl").json()
    assert edl["duration"] == 2 and edl["intro_duration"] == 1.5
    assert "00:00:01,600 --> 00:00:02,100" in client.get(f"/api/clip/{ident}/0/captions").text
    assert client.delete(f"/api/clip/{ident}/0/assets/music/{cue_id}").status_code == 409

    response = client.post("/api/clip/rerender", json={**request, "intro_id": None, "endcard": None, "cue_effects": []})
    assert response.status_code == 200, response.text
    assert response.json()["export_duration"] == 2
    assert client.delete(f"/api/clip/{ident}/0/assets/music/{cue_id}").status_code == 200


def test_custom_sound_and_two_transitions_change_only_the_cued_media(workspace):
    np = pytest.importorskip("numpy")
    body = workspace / "body.mp4"
    raw = workspace / "sound.wav"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=180x320:r=30:d=2",
        "-c:v", "libx264", "-threads", "1", str(body),
    ], check=True, timeout=20)
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=850:duration=0.5", str(raw),
    ], check=True, timeout=20)
    sound = music.prepare(raw, "sound.wav", workspace)
    cues = [{"kind": "custom_sound", "asset_id": sound["id"], "source_time": 0.45, "duration": 0.35, "volume": 0.8},
            {"kind": "dip_to_white", "source_time": 0.85, "duration": 0.4},
            {"kind": "wipe_left", "source_time": 1.30, "duration": 0.50}]
    cue_effects.render(body, cue_effects.placements(cues, [{"start": 0, "end": 2}]))

    def green(at):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", str(at), "-i", str(body), "-frames:v", "1",
            "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], timeout=20)[1]

    assert green(0.1) < 30 and green(1.05) > 200 and green(1.55) > 200 and green(1.9) < 30
    samples = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(body), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "-",
    ], timeout=20), dtype="<f4")
    assert np.max(np.abs(samples[1000:15000])) < 0.005
    assert np.max(np.abs(samples[24000:30000])) > 0.04
    assert np.max(np.abs(samples[48000:])) < 0.005


def test_archive_keeps_bumper_ancestry_and_uploaded_sound_dependency():
    pytest.importorskip("sqlalchemy")
    from cloud.videos import _snapshot_dependencies

    asset_id = "9" * 32
    body = "recut_1_fixture_clip_1.mp4"
    intro = f"intro_deadbeef_{body}"
    name = f"wm_endcard_12345678_{intro}"
    clip = {"video_url": f"/videos/job/{name}", "cue_effects": [{"kind": "custom_sound", "asset_id": asset_id}]}
    rows, dependencies = _snapshot_dependencies("job", "fixture_metadata.json", {"shorts": [clip]})
    assert rows[0][1] == name
    assert {name, intro, body, f"music_asset_{asset_id}.m4a", f"music_asset_{asset_id}.json"} <= dependencies.keys()
