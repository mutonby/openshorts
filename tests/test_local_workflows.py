"""Local workflows must survive retries without losing projects or duplicating rewards."""
import asyncio
import json
import os
import time
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import local_automation as automation
import local_marketplace
import local_settings
from local_store import Store


def call(app, method, path, body=None, *, origin=None, host="127.0.0.1"):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(host, 123)), base_url="http://localhost") as client:
            return await client.request(method, path, json=body, headers={"Origin": origin} if origin else {})
    return asyncio.run(run())


def test_provider_keys_are_private_write_only_and_removable(tmp_path, monkeypatch):
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda value: None))
    response = call(app, "PUT", "/api/local/providers/pexels", {"values": {"api_key": "test-private-key"}})
    assert response.status_code == 200 and response.json()["configured"]
    assert "test-private-key" not in response.text
    assert "test-private-key" not in call(app, "GET", "/api/local/providers").text
    assert os.environ["PEXELS_API_KEY"] == "test-private-key"
    assert Store(tmp_path).path.stat().st_mode & 0o777 == 0o600
    assert Store(tmp_path).directory.stat().st_mode & 0o777 == 0o700
    assert call(app, "DELETE", "/api/local/providers/pexels").status_code == 200
    assert "PEXELS_API_KEY" not in os.environ


@pytest.mark.parametrize("origin,host", [("https://foreign.example", "127.0.0.1"), (None, "192.0.2.10"), ("null", "127.0.0.1"),
    ("http://[invalid", "127.0.0.1"), ("ftp://localhost", "127.0.0.1"),
    ("https://user@localhost", "127.0.0.1"), ("http://localhost:invalid", "127.0.0.1"),
    ("http://localhost:0", "127.0.0.1"), ("http://localhost/foreign-path", "127.0.0.1")])
def test_local_admin_rejects_cross_origin_and_remote_writes(tmp_path, origin, host):
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda value: None))
    response = call(app, "PUT", "/api/local/settings", {"keep_projects": True}, origin=origin, host=host)
    assert response.status_code == 403
    assert not Store(tmp_path).path.exists()


def test_store_cannot_follow_a_symlink(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / ".local-workflows").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError):
        Store(tmp_path).put("settings", "desktop", {})


def test_local_admin_rejects_rebound_host_without_origin(tmp_path):
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda value: None))
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rebound.example") as client:
            assert (await client.get("/api/local/providers")).status_code == 403
    asyncio.run(run())


@pytest.mark.parametrize("authority", ["localhost:invalid", "localhost:0", "localhost/foreign-path", "localhost?query", "user@localhost"])
def test_local_admin_rejects_malformed_host_authorities(tmp_path, authority):
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda value: None))
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.get("/api/local/providers", headers={"Host": authority})
            assert response.status_code == 403
    asyncio.run(run())


async def unused(*args, **kwargs):
    raise AssertionError("Unexpected external operation")


def make_runner(tmp_path, **kwargs):
    async def preview(settings, excluded):
        return {"ideas": [{"title": "A new story", "script": "A clear story with enough narration.", "visual_prompt": "Story", "duration_seconds": 10}], "method": "template", "warnings": []}
    values = dict(submit=unused, job_status=unused, publish=unused, render_generated=unused,
                  preview=preview, templates=lambda: [])
    values.update(kwargs)
    return automation.Runner(lambda: tmp_path, **values)


def workflow(runner, **kwargs):
    settings = automation.Workflow(name="Channel", source_url="https://www.youtube.com/@example", rights_acknowledged=True,
                                   **kwargs).model_dump()
    settings.update(id="workflow", created_at="2026-01-01T00:00:00+00:00", next_run_at=0)
    runner.store.put("workflows", settings["id"], settings)
    return settings


def test_channel_claim_survives_restart_and_seen_latest_does_not_starve_next_video(tmp_path):
    submitted = []
    async def submit(body):
        submitted.append(body)
        return {"job_id": str(uuid4())}
    videos = [{"id": str(i), "url": f"https://www.youtube.com/watch?v=abcdefghij{i}", "title": str(i)} for i in range(3)]
    runner = make_runner(tmp_path, submit=submit, list_channel=lambda source: videos)
    workflow(runner)
    asyncio.run(runner.check("workflow", manual=True))
    restarted = make_runner(tmp_path, submit=submit, list_channel=lambda source: videos)
    asyncio.run(restarted.check("workflow", manual=True))
    assert len(submitted) == 2
    assert submitted[0]["url"] != submitted[1]["url"]
    assert len(restarted.store.all("runs")) == 2


def test_long_sources_use_nonoverlapping_bounded_batches(tmp_path):
    submitted = []
    async def submit(body):
        submitted.append(body)
        return {"job_id": str(uuid4())}
    runner = make_runner(tmp_path, submit=submit, list_channel=lambda source: [
        {"id": "long", "title": "Long source", "url": "https://www.youtube.com/watch?v=abcdefghijk", "duration": 125}])
    workflow(runner, batch_minutes=1)
    asyncio.run(runner.check("workflow", manual=True))
    assert [(entry["source_start"], entry["source_end"]) for entry in submitted] == [(0, 60), (60, 125)]


def test_score_gate_holds_unscored_clips_and_does_not_repost(tmp_path):
    posted = []
    async def status(job_id):
        return {"status": "completed", "result": {"clips": [
            {"clip_index": 0}, {"clip_index": 2, "predicted_score": 90}, {"clip_index": 3, "predicted_score": 50}]}}
    async def publish(*args):
        posted.append(args)
        return {"request_id": "accepted"}
    runner = make_runner(tmp_path, job_status=status, publish=publish)
    workflow(runner, enabled=True, autopublish=True, platforms=["youtube"], min_publish_score=80)
    runner.store.put("runs", "run", {"id": "run", "workflow_id": "workflow", "status": "processing", "job_id": "job", "posted": []})
    asyncio.run(runner.reconcile())
    asyncio.run(runner.reconcile())
    assert len(posted) == 1 and posted[0][1] == 2
    assert runner.store.get("runs", "run")["status"] == "completed"


def test_interrupted_submission_or_posting_is_not_replayed(tmp_path):
    runner = make_runner(tmp_path)
    for status in ("submitting", "publishing"):
        runner.store.put("runs", status, {"id": status, "status": status})
    asyncio.run(runner.reconcile())
    assert runner.store.get("runs", "submitting")["status"] == "unconfirmed"
    assert runner.store.get("runs", "publishing")["status"] == "publish_unconfirmed"


def test_preview_queue_is_deduplicated_and_edits_need_reapproval(tmp_path):
    runner = make_runner(tmp_path)
    preview = asyncio.run(runner.make_preview(automation.PreviewRequest(prompt="A story")))
    request = automation.QueueRequest(preview_id=preview["preview_id"], idea_ids=[preview["ideas"][0]["id"]], approved=True)
    first = runner.enqueue(request)["queue"][0]
    assert runner.enqueue(request)["queue"][0]["id"] == first["id"]
    assert len(runner.store.all("queue")) == 1
    app = FastAPI()
    app.include_router(automation.build_router(runner))
    response = call(app, "PATCH", f"/api/local/automation/generated/queue/{first['id']}", {"script": "An improved script"})
    assert response.status_code == 200 and response.json()["status"] == "draft"
    assert response.json()["idea"]["script"] == "An improved script"
    response = call(app, "POST", f"/api/local/automation/generated/queue/{first['id']}/approve", {"scheduled_date": "2026-12-01T15:00:00+02:00"})
    assert response.status_code == 200 and response.json()["scheduled_date"].endswith("13:00:00+00:00")
    with pytest.raises(HTTPException) as error:
        asyncio.run(runner.make_preview(automation.PreviewRequest(prompt="A story")))
    assert error.value.status_code == 409


def test_generated_queue_requires_approval_and_creates_one_project(tmp_path):
    rendered = []
    async def render(*args):
        rendered.append(args)
        return {"video_url": "/videos/job/generated_clip_1.mp4"}
    runner = make_runner(tmp_path, render_generated=render)
    preview = asyncio.run(runner.make_preview(automation.PreviewRequest(prompt="A story")))
    entry = runner.enqueue(automation.QueueRequest(preview_id=preview["preview_id"], idea_ids=[preview["ideas"][0]["id"]]))["queue"][0]
    asyncio.run(runner.process_queue())
    assert not rendered
    entry["status"] = "approved"
    runner.store.put("queue", entry["id"], entry)
    asyncio.run(runner.process_queue())
    asyncio.run(runner.process_queue())
    assert len(rendered) == 1 and rendered[0][0] == entry["job_id"]
    assert runner.store.get("queue", entry["id"])["status"] == "completed"


def test_local_library_keeps_sparse_clip_ids_and_authoritative_files(tmp_path, monkeypatch):
    import app as api
    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    (directory / "base_clip_2.mp4").write_bytes(b"video")
    (directory / "base_metadata.json").write_text(json.dumps({"shorts": [{"quality": {"valid": False}},
        {"title": "Good", "video_url": f"/videos/{ident}/base_clip_2.mp4"}]}))
    monkeypatch.setattr(api, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "jobs", {})
    response = call(api.app, "POST", f"/api/projects/{ident}/restore")
    assert response.status_code == 200 and response.json()["result"]["clips"][0]["clip_index"] == 1
    response = call(api.app, "PUT", f"/api/projects/{ident}/state", {"clips": [{"index": 1, "server_file": "wrong.mp4", "active_layers": {}}]})
    assert response.status_code == 200
    state = json.loads((directory / ".editor-state.json").read_text())
    assert state["clips"][0]["server_file"] == "base_clip_2.mp4"
    assert call(api.app, "GET", "/api/history").json()["videos"][0]["clip_index"] == 1


def test_keep_projects_disables_all_automatic_destructive_sweeps(tmp_path, monkeypatch):
    import app as api
    out, uploads = tmp_path / "out", tmp_path / "uploads"
    out.mkdir(); uploads.mkdir()
    job = out / str(uuid4())
    job.mkdir()
    source = job / "source.mp4"
    source.write_bytes(b"source")
    (job / "base_metadata.json").write_text('{"source_video":"source.mp4","shorts":[]}')
    upload = uploads / "old.mp4"
    upload.write_bytes(b"upload")
    for path in (source, upload, job):
        os.utime(path, (1, 1))
    monkeypatch.setattr(api, "OUTPUT_DIR", str(out))
    monkeypatch.setattr(api, "UPLOAD_DIR", str(uploads))
    monkeypatch.setattr(api, "JOB_RETENTION_SECONDS", 0)
    monkeypatch.setattr(api, "SOURCE_RETENTION_SECONDS", 0)
    monkeypatch.setattr(api, "OUTPUT_MAX_GB", 0.000000001)
    monkeypatch.setattr(api, "UPLOADS_MAX_GB", 0.000000001)
    api._sweep_expired_job_dirs(time.time())
    api._sweep_expired_uploads(time.time())
    assert list(api._sweep_retained_sources()) == []
    api._enforce_output_size_cap(); api._enforce_uploads_size_cap()
    assert source.is_file() and upload.is_file()


def test_campaign_budget_rewards_and_receipts_are_transactional(tmp_path, monkeypatch):
    monkeypatch.setattr(local_marketplace, "public_url", lambda value: value)
    app = FastAPI()
    app.include_router(local_marketplace.build_router(lambda: tmp_path))
    campaign = call(app, "POST", "/api/local/marketplace/campaigns", {"title": "Launch", "brief": "Show the product", "platforms": ["youtube"], "reward_cents": 100, "budget_cents": 100}).json()
    submissions = []
    for index in range(2):
        response = call(app, "POST", f"/api/local/marketplace/campaigns/{campaign['id']}/submissions", {"post_url": f"https://www.youtube.com/watch?v=abcdefghij{index}", "platform": "youtube"})
        assert response.status_code == 200
        submissions.append(response.json()["id"])
    path = f"/api/local/marketplace/submissions/{submissions[0]}"
    duplicate = call(app, "POST", f"/api/local/marketplace/campaigns/{campaign['id']}/submissions",
        {"post_url": "https://youtu.be/abcdefghij0?tracking=other", "platform": "youtube"})
    assert duplicate.status_code == 409
    assert call(app, "PATCH", path, {"status": "approved"}).status_code == 200
    assert call(app, "PATCH", path, {"status": "approved"}).status_code == 200
    assert call(app, "PATCH", f"/api/local/marketplace/submissions/{submissions[1]}", {"status": "approved"}).status_code == 409
    assert call(app, "PATCH", path, {"status": "rejected"}).status_code == 409
    assert call(app, "POST", "/api/local/marketplace/payouts", {"submission_id": submissions[0], "reference": "   "}).status_code == 422
    response = call(app, "POST", "/api/local/marketplace/payouts", {"submission_id": submissions[0], "reference": "bank-receipt-example"})
    assert response.status_code == 200 and response.json()["status"] == "recorded"
    assert call(app, "POST", "/api/local/marketplace/payouts", {"submission_id": submissions[0], "reference": "other"}).status_code == 409
    data = call(app, "GET", "/api/local/marketplace").json()
    assert len(data["earnings"]) == 1 and len(data["payouts"]) == 1
    assert data["campaigns"][0]["committed_cents"] == data["campaigns"][0]["settled_cents"] == 100
    assert not data["capabilities"]["automatic_payouts"] and not data["capabilities"]["funding"]


@pytest.mark.parametrize("settings", [{"color_filter": {}}, {"intro_id": []}, {"auto_hook_style": "unknown"},
    {"captions": "false"}, {"clip_min_seconds": 100}])
def test_automation_rejects_invalid_or_conflicting_generation_settings(settings):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        automation.Workflow(name="Channel", source_url="https://www.youtube.com/@example",
                            rights_acknowledged=True, clip_settings=settings)


def test_workflow_cannot_save_missing_reusable_artwork(tmp_path):
    runner = make_runner(tmp_path)
    app = FastAPI()
    app.include_router(automation.build_router(runner))
    response = call(app, "POST", "/api/local/automation/workflows", {"name": "Channel",
        "source_url": "https://www.youtube.com/@example", "rights_acknowledged": True,
        "clip_settings": {"endcard_settings": {"asset_id": "a" * 32}}})
    assert response.status_code == 400
    assert not runner.store.all("workflows")
