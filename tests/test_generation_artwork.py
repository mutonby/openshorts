"""Reusable artwork is private, snapshotted per job, and survives library removal."""
import asyncio
import io
import json
from pathlib import Path
import shutil
import subprocess

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image

import endcard
import local_endcard_assets
from local_store import Store


def request(app, method, path, **kwargs):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            return await client.request(method, path, **kwargs)
    return asyncio.run(run())


def animation():
    raw = io.BytesIO()
    Image.new("RGB", (60, 60), "red").save(raw, format="GIF", save_all=True,
        append_images=[Image.new("RGB", (60, 60), "green")], duration=[100, 100], loop=0)
    return raw.getvalue()


@pytest.fixture
def api(tmp_path):
    value = FastAPI()
    value.include_router(local_endcard_assets.build_router(lambda: tmp_path))
    return value


def upload(api):
    response = request(api, "POST", "/api/local/endcard-assets", files={"file": ("artwork.gif", animation(), "image/gif")})
    assert response.status_code == 200, response.text
    return response.json()


def test_reusable_artwork_upload_preview_workflow_guard_and_delete(api, tmp_path):
    asset = upload(api)
    assert asset["animated"]
    response = request(api, "GET", "/api/local/endcard-assets")
    assert response.json()["assets"] == [asset]
    preview = request(api, "GET", asset["preview_url"])
    assert preview.status_code == 200 and preview.content.startswith(b"\x89PNG")
    workflow = {"id": "workflow", "clip_settings": {"endcard_settings": {"asset_id": asset["id"]}}}
    store = Store(tmp_path)
    store.put("workflows", "workflow", workflow)
    assert request(api, "DELETE", asset["preview_url"]).status_code == 409
    store.delete("workflows", "workflow")
    assert request(api, "DELETE", asset["preview_url"]).status_code == 200
    assert request(api, "GET", asset["preview_url"]).status_code == 404
    assert request(api, "GET", "/api/local/endcard-assets").json()["assets"] == []


def test_artwork_routes_reject_foreign_browser_and_invalid_images(api, tmp_path):
    response = request(api, "POST", "/api/local/endcard-assets", files={"file": ("x.gif", animation(), "image/gif")},
                       headers={"Origin": "https://foreign.example"})
    assert response.status_code == 403
    response = request(api, "POST", "/api/local/endcard-assets", files={"file": ("x.png", b"not an image", "image/png")})
    assert response.status_code == 400
    assert local_endcard_assets.available(tmp_path) == []


def test_artwork_config_is_explicit_and_remote_worker_does_not_silently_drop_it():
    import remote_worker
    config = {"asset_id": "a" * 32, "text": "Follow", "duration": 1, "sound": "silent"}
    with pytest.raises(endcard.EndCardError):
        endcard.generation_config(config)
    parsed = endcard.generation_config(json.dumps(config), allow_asset=True)
    assert parsed["asset_id"] == config["asset_id"]
    assert not remote_worker.allowed_option("CLIP_ENDCARD_JSON", json.dumps(config))
    for invalid in ("../image.png", "a" * 31, ["a" * 32]):
        with pytest.raises(endcard.EndCardError):
            endcard.generation_config({**config, "asset_id": invalid}, allow_asset=True)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_process_copies_artwork_before_queue_and_library_deletion_cannot_break_export(tmp_path, monkeypatch):
    import app as api
    import export_quality
    output, uploads = tmp_path / "output", tmp_path / "uploads"
    output.mkdir(); uploads.mkdir()
    body = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x284:r=15:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                    "-c:v", "libx264", "-c:a", "aac", "-threads", "1", str(body)], check=True, timeout=30)
    monkeypatch.setattr(api, "OUTPUT_DIR", str(output))
    monkeypatch.setattr(api, "UPLOAD_DIR", str(uploads))
    monkeypatch.setattr(api, "jobs", {})
    monkeypatch.setattr(api, "job_queue", asyncio.PriorityQueue())
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("FFMPEG_ENCODER", "x264")
    asset = upload(api.app)
    config = {"asset_id": asset["id"], "text": "Follow", "handle": "@example", "duration": 1, "sound": "silent"}
    response = request(api.app, "POST", "/api/process", files={"file": ("source.mp4", body.read_bytes(), "video/mp4")},
        data={"acknowledged": "true", "exact_range": "true", "captions": "false", "auto_hook": "false",
              "output_format": "vertical", "framing_method": "legacy", "endcard_settings": json.dumps(config)})
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    job = output / job_id
    copied, manifest = endcard.asset_files(job, asset["id"])
    assert copied.is_file() and manifest.is_file()
    assert json.loads(api.jobs[job_id]["env"]["CLIP_ENDCARD_JSON"]) == config
    resume = json.loads((job / api._RESUME_FILE).read_text())
    assert json.loads(resume["generation_options"]["CLIP_ENDCARD_JSON"]) == config
    assert not api._remote_eligible(job_id, api._queue_mode.FREE_PRIORITY)
    async def valid_url(_url):
        return None
    async def probe(_url, **_kwargs):
        return {"duration": 120, "max_height": 1080}
    monkeypatch.setattr(api, "_validate_source_url", valid_url)
    monkeypatch.setattr(api, "_probe_youtube_quality", probe)
    json_response = request(api.app, "POST", "/api/process", json={"url": "https://www.youtube.com/watch?v=abcdefghijk",
        "exact_range": True, "acknowledged": True, "endcard_settings": config})
    assert json_response.status_code == 200, json_response.text
    second_job = output / json_response.json()["job_id"]
    assert endcard.asset_files(second_job, asset["id"])[0].is_file()
    assert request(api.app, "DELETE", asset["preview_url"]).status_code == 200
    assert copied.is_file() and manifest.is_file()
    canonical = job / "source_clip_1.mp4"
    shutil.copyfile(body, canonical)
    result = endcard.append(canonical, config)
    assert export_quality.validate(result, expected_duration=3, output_format="vertical", audio_expected=True)["valid"]
    # An obsolete library ID is rejected before allocating another project.
    previous = set(api.jobs)
    response = request(api.app, "POST", "/api/process", json={"url": "https://www.youtube.com/watch?v=abcdefghijk",
                       "exact_range": True, "acknowledged": True, "endcard_settings": config})
    assert response.status_code == 400 and set(api.jobs) == previous


def test_cloud_process_rejects_reusable_local_artwork_without_opening_library(tmp_path, monkeypatch):
    import app as api
    monkeypatch.setattr(api, "BILLING_ENABLED", True)
    async def key(_request):
        return "test-key"
    monkeypatch.setattr(api, "resolve_gemini", key)
    response = request(api.app, "POST", "/api/process", json={"url": "https://www.youtube.com/watch?v=abcdefghijk",
                       "acknowledged": True, "endcard_settings": {"asset_id": "a" * 32}})
    assert response.status_code == 400
