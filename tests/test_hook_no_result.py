"""POST /api/hook on a job the server holds in memory without a result yet
(resumed after a redeploy, still queued): the work happens on the files on
disk, so the in-memory bookkeeping must be skipped, not raise KeyError."""

import asyncio
import json

import httpx
import pytest

app_module = pytest.importorskip("app")

JOB_ID = "hook-no-result-test-job"


def _post(body):
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://testserver") as client:
            return await client.post("/api/hook", json=body)
    return asyncio.run(_do())


@pytest.fixture()
def job(tmp_path, monkeypatch):
    out_root = tmp_path / "output"
    job_dir = out_root / JOB_ID
    job_dir.mkdir(parents=True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(out_root))
    (job_dir / "t_clip_1.mp4").write_bytes(b"clip1")
    clip = {"start": 0.0, "end": 30.0, "video_url": f"/videos/{JOB_ID}/t_clip_1.mp4"}
    (job_dir / "t_metadata.json").write_text(json.dumps({"shorts": [clip]}))
    # No 'result' key at all, as a job held from disk after a redeploy (one
    # that stopped: a queued one is refused while it will write again).
    app_module.jobs[JOB_ID] = {"status": "failed", "logs": [], "user_id": None}
    try:
        yield job_dir
    finally:
        app_module.jobs.pop(JOB_ID, None)


def test_hook_on_a_job_without_result_does_not_raise_keyerror(job):
    r = _post({"job_id": JOB_ID, "clip_index": 0, "remove": True})
    assert r.status_code == 200, r.text
    assert r.json()["new_video_url"] == f"/videos/{JOB_ID}/t_clip_1.mp4"


def test_a_queued_job_is_not_edited_while_it_will_write_again(job):
    """B-01: a queued (resumed) job re-renders its clips; an edit made now
    would be overwritten, so it is refused cleanly, not a KeyError either."""
    app_module.jobs[JOB_ID]["status"] = "queued"
    r = _post({"job_id": JOB_ID, "clip_index": 0, "remove": True})
    assert r.status_code == 409
    assert "still being processed" in r.json()["detail"]
