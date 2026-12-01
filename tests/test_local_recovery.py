"""Edits made while local background work awaits I/O must remain authoritative."""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
from fastapi import FastAPI

import local_automation as automation
from local_store import Store
import local_projects


async def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected operation")


def runner(tmp_path, **overrides):
    options = {"submit": forbidden, "job_status": forbidden, "publish": forbidden,
               "render_generated": forbidden, "preview": forbidden, "templates": lambda: []}
    options.update(overrides)
    return automation.Runner(lambda: tmp_path, **options)


def channel_workflow(worker):
    value = automation.Workflow(name="Original name", enabled=True,
        source_url="https://www.youtube.com/@example", rights_acknowledged=True).model_dump()
    value.update(id="workflow", created_at="2026-01-01T00:00:00+00:00", next_run_at=0)
    worker.store.put("workflows", value["id"], value)
    return value


VIDEO = {"id": "video", "url": "https://www.youtube.com/watch?v=abcdefghijk", "title": "Video"}


def queued(ident, order):
    return {"id": ident, "job_id": str(uuid4()), "workflow_id": None, "status": "approved",
        "idea": {"title": ident, "script": "Original approved words", "visual_prompt": "Scene"},
        "settings": {"template_id": "facts", "scenes": 1, "language": "en"},
        "created_at": automation.now_iso(), "scheduled_date": automation.now_iso(), "order": order}


def test_pausing_and_renaming_during_source_submission_is_not_overwritten(tmp_path):
    async def submit(body):
        current = worker.store.get("workflows", "workflow")
        current.update(enabled=False, name="Updated while submitting")
        worker.store.put("workflows", "workflow", current)
        return {"job_id": str(uuid4())}
    worker = runner(tmp_path, submit=submit, list_channel=lambda source: [VIDEO])
    channel_workflow(worker)
    asyncio.run(worker.check("workflow", manual=True))
    saved = worker.store.get("workflows", "workflow")
    assert saved["enabled"] is False
    assert saved["name"] == "Updated while submitting"


def test_deleting_workflow_during_submission_does_not_resurrect_it(tmp_path):
    async def submit(body):
        worker.store.delete("workflows", "workflow")
        return {"job_id": str(uuid4())}
    worker = runner(tmp_path, submit=submit, list_channel=lambda source: [VIDEO])
    channel_workflow(worker)
    asyncio.run(worker.check("workflow", manual=True))
    assert worker.store.get("workflows", "workflow") is None


def test_rescheduling_next_item_while_first_renders_preserves_its_future_schedule(tmp_path):
    rendered = []
    async def render(job_id, idea, settings):
        rendered.append(idea["title"])
        if idea["title"] == "first":
            next_item = worker.store.get("queue", "second")
            next_item["scheduled_date"] = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
            worker.store.put("queue", "second", next_item)
        return {"video_url": "/videos/example/clip.mp4"}
    worker = runner(tmp_path, render_generated=render)
    worker.store.put("queue", "first", queued("first", 0))
    worker.store.put("queue", "second", queued("second", 1))
    asyncio.run(worker.process_queue())
    assert rendered == ["first"]
    assert worker.store.get("queue", "second")["status"] == "approved"


def test_editing_and_reapproving_next_item_renders_current_approved_script(tmp_path):
    rendered = []
    async def render(job_id, idea, settings):
        rendered.append((idea["title"], idea["script"]))
        if idea["title"] == "first":
            next_item = worker.store.get("queue", "second")
            next_item["idea"]["script"] = "New approved words"
            worker.store.put("queue", "second", next_item)
        return {"video_url": "/videos/example/clip.mp4"}
    worker = runner(tmp_path, render_generated=render)
    worker.store.put("queue", "first", queued("first", 0))
    worker.store.put("queue", "second", queued("second", 1))
    asyncio.run(worker.process_queue())
    assert rendered[-1] == ("second", "New approved words")


def test_handover_during_generated_render_keeps_result_without_publishing(tmp_path):
    active = True
    posted = []
    async def render(*args):
        nonlocal active
        active = False
        return {"video_url": "/videos/example/clip.mp4"}
    async def publish(*args):
        posted.append(args)
        return {"request_id": "unexpected"}
    worker = runner(tmp_path, render_generated=render, publish=publish, is_active=lambda: active)
    workflow = channel_workflow(worker)
    workflow.update(autopublish=True, platforms=["youtube"])
    worker.store.put("workflows", workflow["id"], workflow)
    entry = queued("item", 0)
    entry["workflow_id"] = workflow["id"]
    worker.store.put("queue", entry["id"], entry)
    asyncio.run(worker.process_queue())
    assert posted == []
    assert worker.store.get("queue", entry["id"])["status"] == "completed"


def test_handover_during_generated_preview_does_not_enqueue(tmp_path):
    active = True
    async def preview(*args):
        nonlocal active
        active = False
        return {"ideas": [{"title": "Fresh storyboard", "script": "Approved script", "visual_prompt": "Scene"}]}
    worker = runner(tmp_path, preview=preview, is_active=lambda: active)
    workflow = automation.Workflow(name="Generated", kind="generated", enabled=True,
        prompt="A supplied script", require_approval=False).model_dump()
    workflow.update(id="generated", revision=1)
    worker.store.put("workflows", workflow["id"], workflow)
    result = asyncio.run(worker.check(workflow["id"]))
    assert result["queue"] == []
    assert worker.store.all("queue") == []


def test_old_pending_item_is_not_starved_by_a_full_completed_history(tmp_path):
    rendered = []
    async def render(job_id, idea, settings):
        rendered.append(job_id)
        return {"video_url": "/videos/example/clip.mp4"}
    worker = runner(tmp_path, render_generated=render)
    first = queued("old-pending", 0)
    worker.store.put("queue", first["id"], first)
    with worker.store.transaction() as connection:
        for index in range(501):
            value = queued(str(index), index+1)
            value["status"] = "completed"
            Store.write(connection, "queue", value["id"], value)
    asyncio.run(worker.process_queue())
    assert rendered == [first["job_id"]]


def test_concurrent_reconcilers_claim_publishing_only_once(tmp_path):
    posted = []
    async def status(job_id):
        await asyncio.sleep(0)
        return {"status": "completed", "result": {"clips": [{"clip_index": 0}]}}
    async def publish(*args):
        posted.append(args)
        await asyncio.sleep(0)
        return {"request_id": "accepted"}
    first = runner(tmp_path, job_status=status, publish=publish)
    second = runner(tmp_path, job_status=status, publish=publish)
    value = channel_workflow(first)
    value.update(autopublish=True, platforms=["youtube"])
    first.store.put("workflows", value["id"], value)
    first.store.put("runs", "run", {"id": "run", "workflow_id": "workflow", "status": "processing",
        "job_id": str(uuid4()), "posted": []})
    async def reconcile():
        await asyncio.gather(first.reconcile(), second.reconcile())
    asyncio.run(reconcile())
    assert len(posted) == 1


def test_cancellation_during_external_publish_is_refused_as_too_late(tmp_path):
    statuses = []
    async def render(*args):
        return {"video_url": "/videos/example/clip.mp4"}
    async def publish(*args):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            response = await client.post("/api/local/automation/generated/queue/item/cancel")
            statuses.append(response.status_code)
        return {"request_id": "accepted"}
    worker = runner(tmp_path, render_generated=render, publish=publish)
    settings = channel_workflow(worker)
    settings.update(autopublish=True, platforms=["youtube"])
    worker.store.put("workflows", settings["id"], settings)
    entry = queued("item", 0)
    entry["workflow_id"] = "workflow"
    worker.store.put("queue", "item", entry)
    app = FastAPI()
    app.include_router(automation.build_router(worker))
    asyncio.run(worker.process_queue())
    assert statuses == [409]
    assert worker.store.get("queue", "item")["status"] == "completed"


def test_one_corrupt_project_does_not_break_the_rest_of_local_history(tmp_path):
    bad = tmp_path / str(uuid4())
    bad.mkdir()
    (bad / "bad_metadata.json").write_text("[]")
    good = tmp_path / str(uuid4())
    good.mkdir()
    (good / "clip.mp4").write_bytes(b"video")
    (good / "good_metadata.json").write_text(json.dumps({"shorts": [None, {"title": "Retained", "video_url": "clip.mp4"}]}))
    app = FastAPI()
    app.include_router(local_projects.build_router(lambda: tmp_path, lambda *args: "unused.mp4", lambda ident: asyncio.Lock()))
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            return await client.get("/api/history")
    response = asyncio.run(request())
    assert response.status_code == 200
    assert [item["title"] for item in response.json()["videos"]] == ["Retained"]
    assert response.json()["videos"][0]["clip_index"] == 1


def test_old_invalid_editor_state_entries_do_not_block_saving_current_project(tmp_path):
    directory = tmp_path / str(uuid4())
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(b"video")
    (directory / "good_metadata.json").write_text(json.dumps({"shorts": [{"title": "Retained", "video_url": "clip.mp4"}]}))
    (directory / ".editor-state.json").write_text('{"v":1,"clips":[null,{"index":"bad"},{}]}')
    app = FastAPI()
    app.include_router(local_projects.build_router(lambda: tmp_path, lambda *args: "unused.mp4", lambda ident: asyncio.Lock()))
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            return await client.put(f"/api/projects/{directory.name}/state", json={"clips": [{"index": 0, "active_layers": {}}]})
    response = asyncio.run(request())
    assert response.status_code == 200
    saved = json.loads((directory / ".editor-state.json").read_text())
    assert saved["clips"] == [{"index": 0, "original_file": "clip.mp4", "server_file": "clip.mp4", "active_layers": {}}]


def test_foreign_browser_origin_cannot_delete_a_local_project(tmp_path, monkeypatch):
    import app as api
    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    (directory / "base_metadata.json").write_text('{"shorts":[]}')
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.setattr(api, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "jobs", {ident: {"status": "completed", "logs": [], "result": {"clips": []}}})
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://localhost") as client:
            return await client.delete(f"/api/projects/{ident}", headers={"Origin": "https://foreign.example"})
    response = asyncio.run(request())
    assert response.status_code == 403
    assert (directory / "base_metadata.json").is_file()


def test_malformed_project_media_url_does_not_break_the_library(tmp_path):
    directory = tmp_path / str(uuid4())
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(b"video")
    (directory / "good_metadata.json").write_text(json.dumps({"shorts": [{"title": "Recovered", "video_url": "http://[invalid"}]}))
    row = local_projects.read_project(directory, lambda *args: "clip.mp4")
    assert row["videos"][0]["filename"] == "clip.mp4"


def test_saving_project_state_respects_a_deletion_lease(tmp_path):
    import project_files
    directory = tmp_path / str(uuid4())
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(b"video")
    (directory / "good_metadata.json").write_text(json.dumps({"shorts": [{"title": "Saved", "video_url": "clip.mp4"}]}))
    app = FastAPI()
    app.include_router(local_projects.build_router(lambda: tmp_path, lambda *args: "clip.mp4", lambda ident: asyncio.Lock()))
    async def save():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
            return await client.put(f"/api/projects/{directory.name}/state", json={"clips": [{"index": 0, "active_layers": {}}]})
    with project_files.lock(tmp_path, directory.name, exclusive=True):
        response = asyncio.run(save())
    assert response.status_code == 409
    assert not (directory / ".editor-state.json").exists()
    assert asyncio.run(save()).status_code == 200


def test_second_worker_cannot_recover_an_owned_live_render(tmp_path):
    first, second = runner(tmp_path), runner(tmp_path)
    entry = queued("live", 0)
    entry["status"] = "rendering"
    first.store.put("queue", "live", entry)
    async def check():
        lease = first._worker_lease()
        assert lease is not None
        task = asyncio.create_task(second.run())
        await asyncio.sleep(0.05)
        assert first.store.get("queue", "live")["status"] == "rendering"
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        lease.close()
        replacement = second._worker_lease()
        assert replacement is not None
        replacement.close()
    asyncio.run(check())


def test_inactive_worker_does_not_recover_queue_claims(tmp_path):
    worker = runner(tmp_path, is_active=lambda: False)
    entry = queued("live", 0)
    entry["status"] = "publishing"
    worker.store.put("queue", "live", entry)
    async def check():
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0.05)
        assert worker.store.get("queue", "live")["status"] == "publishing"
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    asyncio.run(check())


def test_queue_edits_reject_blank_script_and_voice_options():
    import pytest
    for field in ("script", "title"):
        with pytest.raises(ValueError):
            automation.QueueEdit.model_validate({field: "  \n "})
    with pytest.raises(ValueError):
        automation.PreviewRequest(prompt="A script", voice="voice --extra-option")
