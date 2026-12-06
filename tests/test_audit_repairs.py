"""Regressions at the storage, worker, HTTP, and media boundaries."""
import asyncio
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException
from starlette.responses import PlainTextResponse

import app
import learning
import local_automation
import local_campaign_rewards
import operation_status
import rate_limit
from local_store import Store


def test_wal_reads_can_finish_during_an_open_write(tmp_path):
    store = Store(tmp_path)
    store.put("fixture", "id", {"value": 1})
    with ThreadPoolExecutor(1) as pool:
        with store.transaction() as connection:
            Store.write(connection, "fixture", "id", {"value": 2})
            assert pool.submit(Store(tmp_path).get, "fixture", "id").result(2) == {"value": 1}
    assert store.get("fixture", "id") == {"value": 2}


def test_worker_retries_a_failed_startup_lease(monkeypatch, tmp_path, caplog):
    events = []
    runner = local_automation.Runner(lambda: tmp_path, submit=None, job_status=None,
                                     publish=None, render_generated=None, preview=None, templates=lambda: [])
    async def exercise():
        loop = asyncio.get_running_loop()
        retried = asyncio.Event()

        def lease():
            if not events:
                events.append("locked")
                raise sqlite3.OperationalError("fixture")
            events.append("retry")
            loop.call_soon_threadsafe(retried.set)
            return None

        monkeypatch.setattr(runner, "_worker_lease", lease)
        task = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(retried.wait(), timeout=12)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(exercise())
    assert events == ["locked", "retry"]
    assert "will retry" in caplog.text


def test_metrics_timeout_keeps_refresh_until_observed(tmp_path, monkeypatch):
    store = Store(tmp_path)
    now = [datetime.now(timezone.utc)]
    original_utc = local_campaign_rewards.utc
    monkeypatch.setattr(local_campaign_rewards, "utc", lambda value=None: now[0] if value is None else original_utc(value))
    store.put("campaign_native_posts", "fixture", {
        "id": "fixture", "registered_at": now[0].isoformat(),
        "tracking_ends_at": (now[0] + timedelta(days=1)).isoformat(),
    })
    store.put("campaign_metrics_refresh", "fixture", {"id": "first"})
    observed = []

    async def metrics(_post):
        if not observed and now[0].minute == initial_minute:
            raise TimeoutError
        return {"event_id": "sample", "observed_at": now[0].isoformat(), "total_views": 12}

    initial_minute = now[0].minute
    rewards = SimpleNamespace(store=store, observe=lambda *args, **kw: observed.append(args))
    runner = local_campaign_rewards.Runner(rewards, metrics=metrics)
    asyncio.run(runner._observations())
    assert store.get("campaign_metrics_refresh", "fixture") == {"id": "first"}
    assert "metrics_checked_at" not in store.get("campaign_native_posts", "fixture")
    now[0] += timedelta(minutes=2)
    asyncio.run(runner._observations())
    assert store.get("campaign_metrics_refresh", "fixture") is None
    assert store.get("campaign_native_posts", "fixture")["metrics_checked_at"]
    assert observed[0][1].total_views == 12


def test_rejected_render_releases_the_reservation(monkeypatch, tmp_path):
    monkeypatch.setenv("RENDER_SERVICE_TOKEN", "fixture-renderer-token")
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "_cloud_config", SimpleNamespace(RENDER_MINUTES=1))
    ledger = []
    job_id = str(uuid4())

    async def check(*_args):
        return job_id, 0, False

    async def allowed(*_args):
        return None

    async def reserve(*_args):
        return "fixture"

    async def release(value):
        ledger.append(("release", value))

    async def commit(value):
        ledger.append(("commit", value))

    class Renderer:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_args):
            return None
        async def post(self, *_args, **_kwargs):
            return httpx.Response(429, json={"error": "Busy"})

    for name, replacement in {"_check_render_body": check, "require_managed_entitlement": allowed,
                              "_owner_id": allowed, "reserve_managed_action": reserve}.items():
        monkeypatch.setattr(app, name, replacement)
    monkeypatch.setattr(app, "_metering", SimpleNamespace(commit_reservation=commit, release_reservation=release))
    def renderer_client(**options):
        assert options["headers"] == {"Authorization": "Bearer fixture-renderer-token"}
        assert options["trust_env"] is False
        return Renderer()

    monkeypatch.setattr(app, "httpx", SimpleNamespace(AsyncClient=renderer_client, HTTPError=httpx.HTTPError))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(app.proxy_render(SimpleNamespace(json=allowed)))
    assert exc.value.status_code == 429
    assert ledger == [("release", "fixture")]


def test_finished_render_is_recoverable_from_shared_files(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    project = str(uuid4())
    render_id = str(uuid4())
    directory = tmp_path / project
    directory.mkdir()
    filename = f"remotion_{render_id}.mp4"
    (directory / filename).write_bytes(b"fixture")
    operation_status.save(tmp_path, operation_status.RENDER, render_id,
                          {"user_id": None, "clip_index": 0, "job_id": project, "filename": filename})
    result = asyncio.run(app.proxy_render_status(render_id, object()))
    assert result["outputUrl"] == f"/videos/{project}/{filename}"
    assert result["status"] == "done"


def test_failed_expiry_keeps_job_for_cleanup_retry(monkeypatch, tmp_path):
    project = str(uuid4())
    directory = tmp_path / project
    directory.mkdir()
    os.utime(directory, (10, 10))
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "JOB_RETENTION_SECONDS", 60)
    monkeypatch.setattr(app, "jobs", {project: {"status": "completed"}})

    def unavailable(_path):
        raise PermissionError

    with monkeypatch.context() as fixture:
        fixture.setattr(app.shutil, "rmtree", unavailable)
        app._sweep_expired_job_dirs(3600)
    assert project in app.jobs and directory.exists()
    app._sweep_expired_job_dirs(3600)
    assert project not in app.jobs and not directory.exists()


def test_thumbnail_access_extends_expiry(monkeypatch, tmp_path):
    session = str(uuid4())
    directory = tmp_path / session
    directory.mkdir()
    monkeypatch.setattr(app, "THUMBNAILS_DIR", str(tmp_path))
    monkeypatch.setattr(app, "THUMBNAIL_RETENTION_SECONDS", 60)
    monkeypatch.setattr(app, "thumbnail_sessions", {session: {"last_used": 10}})
    os.utime(directory, (10, 10))
    asyncio.run(app._thumbnail_accessed(f"{session}/preview.png"))
    app._sweep_thumbnail_sessions(time.time())
    assert directory.exists()
    app._sweep_thumbnail_sessions(time.time() + 61)
    assert not directory.exists()
    assert session not in app.thumbnail_sessions


def test_learning_retains_metrics_for_both_publishes(monkeypatch, tmp_path):
    monkeypatch.setenv("LEARNING_DIR", str(tmp_path))
    monkeypatch.setenv("LEARNING", "1")
    clip = {"start": 1, "end": 25}
    learning.record_post("job", clip, "first")
    learning.record_post("job", clip, "second")
    assert learning.sync_views([{"request_id": "first", "views": 20},
                                {"request_id": "second", "views": 9}]) == 1
    assert learning.sync_views([{"request_id": "first", "views": 40}]) == 1
    with learning._db() as connection:
        assert connection.execute("SELECT views FROM examples").fetchone() == (49.0,)


def test_rate_policy_shares_buckets_and_sends_https_headers(monkeypatch, tmp_path):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "1")
    monkeypatch.setenv("RATE_LIMIT_PROCESS", "1/60")
    monkeypatch.setenv("HSTS_HEADER", "max-age=3600")
    first = rate_limit.TrafficPolicy(PlainTextResponse("OK"), lambda: tmp_path)
    second = rate_limit.TrafficPolicy(PlainTextResponse("OK"), lambda: tmp_path)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=first), base_url="https://testserver") as client:
            response = await client.post("/api/process")
            assert response.status_code == 200 and response.headers["strict-transport-security"] == "max-age=3600"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=second), base_url="http://testserver") as client:
            response = await client.post("/api/process")
            assert response.status_code == 429 and "retry-after" in response.headers
            assert "strict-transport-security" not in response.headers

    asyncio.run(run())
