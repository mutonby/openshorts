"""An unexpected failure answers cloud clients with a plain message: a
provider's error body, a path or ffmpeg's output stays in the log
(``app._failed``). Self-host keeps the text, it is the operator's own."""

import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

app_module = pytest.importorskip("app")
pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parent.parent
LEAK = "400 INVALID_ARGUMENT. {'error': {'message': 'API key not valid. /app/output/x'}}"


def test_cloud_gets_a_plain_message(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    e = app_module._failed(RuntimeError(LEAK), "/api/edit")
    assert e.status_code == 500 and LEAK not in str(e.detail) and "API key" not in str(e.detail)


def test_self_host_keeps_the_text(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    assert app_module._failed(RuntimeError(LEAK), "/api/edit").detail == LEAK


def test_a_routes_own_http_error_goes_out_as_it_is(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    mine = HTTPException(status_code=404, detail="Video file not found")
    assert app_module._failed(mine, "/api/edit") is mine


def test_no_route_hands_an_exceptions_text_to_a_500():
    src = (ROOT / "app.py").read_text()
    code = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]
    assert not [ln for ln in code
                if re.search(r"status_code=50\d, detail=(str\(e\)|f\".*\{e\})", ln)]


JOB_ID = "error-details-test-job"


@pytest.fixture()
def job(tmp_path, monkeypatch):
    out_root = tmp_path / "output"
    job_dir = out_root / JOB_ID
    job_dir.mkdir(parents=True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(out_root))
    clips = [{"start": 0.0, "end": 30.0, "video_url": f"/videos/{JOB_ID}/t_clip_1.mp4"}]
    (job_dir / "t_clip_1.mp4").write_bytes(b"clip")
    (job_dir / "t_metadata.json").write_text(json.dumps({"shorts": clips}))
    app_module.jobs[JOB_ID] = {"status": "completed", "logs": [], "user_id": None,
                               "result": {"clips": clips, "cost_analysis": {}}}

    class Failing:
        def __init__(self, api_key):
            pass

        def upload_video(self, path):
            raise RuntimeError(LEAK)

    monkeypatch.setattr(app_module, "VideoEditor", Failing)
    try:
        yield
    finally:
        app_module.jobs.pop(JOB_ID, None)


def _edit():
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            return await c.post("/api/edit", json={"job_id": JOB_ID, "clip_index": 0},
                                headers={"X-Gemini-Key": "k"})
    return asyncio.run(_do())


def test_the_edit_endpoint_in_cloud(job, monkeypatch):
    async def _key(request):
        return "managed"

    async def _zero(request, job_id=""):
        return 0

    async def _no_reservation(*a, **k):
        return None

    async def _owner(request, job):
        return None

    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    monkeypatch.setattr(app_module, "resolve_gemini", _key)
    monkeypatch.setattr(app_module, "_ai_edit_minutes", _zero)
    monkeypatch.setattr(app_module, "reserve_managed_action", _no_reservation)
    monkeypatch.setattr(app_module, "_assert_job_owner", _owner)
    r = _edit()
    assert r.status_code == 500
    assert "API key" not in r.text and "/app/output" not in r.text


def test_the_edit_endpoint_self_hosted(job):
    r = _edit()
    assert r.status_code == 500 and "API key not valid" in r.json()["detail"]
