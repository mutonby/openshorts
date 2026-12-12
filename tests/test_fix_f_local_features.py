"""Audit F-12, F-16, F-17, F-18, F-21 and F-23 (c, d, e, h): source retention,
bounded scrapes, finite learning, uploads read after the owner check, strict
settings, stuck automation runs, lowercase project ids, preset deletion and
fal's queue URLs."""
import asyncio
import math

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import local_settings
from local_store import Store


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LOCAL_STATE_DIR", "LOCAL_ALLOW_REMOTE_ADMIN", "LOCAL_ADMIN_PEERS", "SOURCE_RETENTION_SECONDS"):
        monkeypatch.delenv(name, raising=False)


def call(app, method, path, body=None, *, peer="127.0.0.1", **kwargs):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 123)),
                                     base_url="http://localhost") as client:
            return await client.request(method, path, json=body, **kwargs)
    return asyncio.run(run())


# --- F-21 / F-12 -------------------------------------------------------------------

def test_keep_projects_must_be_a_boolean(tmp_path):
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda value: None))
    assert call(app, "PUT", "/api/local/settings", {"keep_projects": "false", "retention_days": 30}).status_code == 422
    assert call(app, "PUT", "/api/local/settings", {"keep_projects": False, "retention_days": 30}).status_code == 200


def test_a_saved_source_retention_survives_a_settings_save(tmp_path):
    Store(tmp_path).put("settings", "desktop", {"keep_projects": False, "retention_days": 30,
                                                 "source_retention_seconds": 3600})
    applied = []
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, applied.append))
    assert call(app, "PUT", "/api/local/settings", {"keep_projects": False, "retention_days": 10}).status_code == 200
    assert Store(tmp_path).get("settings", "desktop")["source_retention_seconds"] == 3600
    assert local_settings.source_retention_seconds(applied[-1], 864000) == 3600


def test_the_source_retention_env_wins_even_with_projects_kept(monkeypatch, capsys):
    assert local_settings.source_retention_seconds({"keep_projects": True}, 0) == 0
    assert local_settings.source_retention_seconds({"keep_projects": False, "retention_days": 1}, 86400) == 86400
    monkeypatch.setenv("SOURCE_RETENTION_SECONDS", "7200")
    assert local_settings.source_retention_seconds({"keep_projects": True}, 0) == 7200
    monkeypatch.setenv("SOURCE_RETENTION_SECONDS", "soon")
    assert local_settings.source_retention_seconds({"keep_projects": True}, 0) == 0
    assert "not a whole number" in capsys.readouterr().out


# --- F-16 / F-23h --------------------------------------------------------------------

def test_the_scraper_refuses_a_page_past_its_cap(monkeypatch):
    import saasshorts
    import security_utils

    def handler(request):
        return httpx.Response(200, content=b"<html><title>t</title>" + b"a" * (saasshorts.MAX_PAGE_BYTES + 10),
                              headers={"content-type": "text/html"})
    real = httpx.Client
    monkeypatch.setattr(saasshorts.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    with pytest.raises(RuntimeError, match="larger than"):
        saasshorts._scrape_website("https://fix-f.example/")


def test_the_scraper_still_reads_an_ordinary_page(monkeypatch):
    pytest.importorskip("bs4")
    import saasshorts
    import security_utils

    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "https://fix-f.example/"})
        return httpx.Response(200, content=b"<html><head><title>Fix F</title></head><body><h1>Hello</h1></body></html>",
                              headers={"content-type": "text/html; charset=utf-8"})
    real = httpx.Client
    monkeypatch.setattr(saasshorts.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    result = saasshorts._scrape_website("https://fix-f.example/old")
    assert result["title"] == "Fix F" and "Hello" in result["headings"]


def test_media_downloads_stop_at_their_cap(tmp_path, monkeypatch):
    import saasshorts
    import security_utils
    monkeypatch.setattr(saasshorts, "MAX_MEDIA_BYTES", 1000)
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    real = httpx.Client
    monkeypatch.setattr(saasshorts.httpx, "Client", lambda **kw: real(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * 5000)), **kw))
    target = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="larger than"):
        saasshorts._download_media("https://cdn.fal.media/x.mp4", str(target), 10)
    assert not target.exists() and not (tmp_path / "out.mp4.part").exists()


def test_fal_queue_urls_outside_fal_are_not_sent_the_key():
    import saasshorts
    fallback = "https://queue.fal.run/m/requests/r/status"
    assert saasshorts._fal_url("https://queue.fal.run/m/requests/r/status", "x") == fallback
    assert saasshorts._fal_url("https://evil.example/collect", fallback) == fallback
    assert saasshorts._fal_url("http://queue.fal.run/x", fallback) == fallback
    assert saasshorts._fal_url("https://user:pw@queue.fal.run/x", fallback) == fallback
    assert saasshorts._fal_url(None, fallback) == fallback


# --- F-17 ------------------------------------------------------------------------------

def test_non_finite_or_negative_views_never_reach_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARNING_DIR", str(tmp_path))
    monkeypatch.setenv("BILLING_ENABLED", "0")
    import learning
    learning._model_cache["mtime"] = None
    for i in range(16):
        learning.record_post("job-fix-f", {"start": i * 10, "end": i * 10 + 30, "hype": {"score": i}}, f"req{i}")
    rows = [{"request_id": f"req{i}", "platform": "tiktok", "post_id": str(i), "views": 100 * (i + 1)} for i in range(14)]
    rows += [{"request_id": "req14", "platform": "tiktok", "post_id": "14", "views": "inf"},
             {"request_id": "req15", "platform": "tiktok", "post_id": "15", "views": -50}]
    learning.sync_views(rows)
    m = learning.model()
    if m is not None:
        assert all(math.isfinite(w) for w in m["weights"])
    for s in (0, 5, 15):
        value = learning.score({"start": 0, "end": 30, "hype": {"score": s}})
        assert value is None or 0.0 <= value <= 1.0


def test_a_model_file_with_non_finite_numbers_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARNING_DIR", str(tmp_path))
    monkeypatch.setenv("BILLING_ENABLED", "0")
    import learning
    learning._model_cache["mtime"] = None
    n = len(learning.FEATURES)
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "model.json").write_text(__import__("json").dumps({
        "kind": "views", "features": list(learning.FEATURES), "mean": [0.0] * n, "std": [1.0] * n,
        "weights": [float("nan")] * (n + 1), "examples": 20, "scale": {"low": 0, "high": 1}}))
    assert learning.model() is None


# --- F-18 ------------------------------------------------------------------------------

def test_an_upload_from_another_computer_is_refused_before_its_body_is_read(tmp_path):
    import local_campaigns
    app = FastAPI()
    app.include_router(local_campaigns.build_router(lambda: tmp_path))
    reads = []

    async def run():
        body = (b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"m.png\"\r\n"
                b"Content-Type: image/png\r\n\r\n" + b"x" * 4096 + b"\r\n--b--\r\n")
        sent = []

        async def receive():
            reads.append(True)
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            sent.append(message)
        scope = {"type": "http", "method": "POST", "path": "/api/local/clip-campaigns/files/watermark",
                 "raw_path": b"/api/local/clip-campaigns/files/watermark", "query_string": b"",
                 "headers": [(b"host", b"localhost"), (b"content-type", b"multipart/form-data; boundary=b"),
                             (b"content-length", str(len(body)).encode())],
                 "client": ("192.168.1.66", 1), "server": ("localhost", 80), "scheme": "http",
                 "http_version": "1.1", "root_path": "", "app": app}
        await app(scope, receive, send)
        return sent[0]["status"]
    assert asyncio.run(run()) == 403
    assert not reads


def test_an_announced_oversize_upload_is_refused_unread(tmp_path):
    import local_campaigns
    import campaigns
    app = FastAPI()
    app.include_router(local_campaigns.build_router(lambda: tmp_path))
    response = call(app, "POST", "/api/local/clip-campaigns/files/watermark", content=b"x",
                    headers={"content-type": "multipart/form-data; boundary=b",
                             "content-length": str(campaigns.MAX_BYTES["watermark"] + 2 * 1024 * 1024)})
    assert response.status_code == 413


def test_an_upload_without_a_file_is_a_clear_error(tmp_path):
    import local_campaigns
    app = FastAPI()
    app.include_router(local_campaigns.build_router(lambda: tmp_path))
    response = call(app, "POST", "/api/local/clip-campaigns/files/watermark", data={"other": "x"})
    assert response.status_code == 422 and "Choose a file" in response.text


def test_campaign_files_are_counted_under_the_library_lock(tmp_path, monkeypatch):
    from PIL import Image
    import io
    import local_campaigns
    import campaigns
    monkeypatch.setattr(campaigns, "MAX_ASSETS", 1)
    app = FastAPI()
    app.include_router(local_campaigns.build_router(lambda: tmp_path))
    image = io.BytesIO()
    Image.new("RGBA", (40, 20), (255, 0, 0, 255)).save(image, "PNG")

    def upload(name):
        return call(app, "POST", "/api/local/clip-campaigns/files/watermark",
                    files={"file": (name, image.getvalue(), "image/png")})
    assert upload("fixf-sponsor.png").status_code == 201
    assert upload("fixf-other.png").status_code == 409


# --- F-23c / d / e ---------------------------------------------------------------------

def test_a_run_whose_job_is_gone_is_marked_for_review(tmp_path):
    import local_automation as automation

    async def unused(*args, **kwargs):
        raise AssertionError("unexpected")

    async def gone(job_id):
        return None
    runner = automation.Runner(lambda: tmp_path, submit=unused, job_status=gone, publish=unused,
                               render_generated=unused, preview=unused, templates=lambda: [])
    Store(tmp_path).put("runs", "r1", {"id": "r1", "status": "processing", "job_id": "j1", "workflow_id": "w1",
                                       "posted": []})
    for _ in range(automation.Runner.MISSING_CHECKS - 1):
        asyncio.run(runner.reconcile())
    assert Store(tmp_path).get("runs", "r1")["status"] == "processing"
    asyncio.run(runner.reconcile())
    assert Store(tmp_path).get("runs", "r1")["status"] == "unconfirmed"

    async def cancelled(job_id):
        return {"status": "cancelled"}
    runner.job_status = cancelled
    Store(tmp_path).put("runs", "r2", {"id": "r2", "status": "processing", "job_id": "j2", "workflow_id": "w1",
                                       "posted": []})
    asyncio.run(runner.reconcile())
    assert "cancelled" in Store(tmp_path).get("runs", "r2")["message"]


def test_project_ids_are_lowercase_only(tmp_path):
    import local_projects
    upper = "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA"
    (tmp_path / upper).mkdir()
    with pytest.raises(HTTPException):
        local_projects.directory(tmp_path, upper)


def test_presets_can_be_deleted_and_keep_a_bounded_history(tmp_path, monkeypatch):
    import local_creation_presets as presets
    monkeypatch.setattr(presets, "MAX_VERSIONS", 3)
    app = FastAPI()
    app.include_router(presets.build_router(lambda: tmp_path))
    created = call(app, "POST", "/api/local/creation-presets/recipes", {"name": "fix-f", "settings": {}})
    assert created.status_code == 201, created.text
    ident, revision = created.json()["id"], created.json()["revision"]
    for n in range(5):
        saved = call(app, "PUT", f"/api/local/creation-presets/recipes/{ident}",
                     {"name": f"fix-f {n}", "settings": {}, "expected_revision": revision})
        assert saved.status_code == 200, saved.text
        revision = saved.json()["revision"]
    history = call(app, "GET", f"/api/local/creation-presets/recipes/{ident}/versions").json()["versions"]
    assert len(history) == 3 and history[0]["revision"] == revision == 6
    assert call(app, "DELETE", f"/api/local/creation-presets/recipes/{ident}").status_code == 200
    assert call(app, "DELETE", f"/api/local/creation-presets/recipes/{ident}").status_code == 404
    assert call(app, "DELETE", f"/api/local/creation-presets/recipes/{ident}", peer="192.168.1.66").status_code == 403
