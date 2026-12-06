import asyncio
import json
from pathlib import Path
import shutil
import subprocess

import pytest

import candidate_review
import obs_replay


def _mark(path, *, pre=7, post=3, delay=3.25, marked_at=1796280000):
    Path(str(path) + obs_replay.MARKER_SUFFIX).write_text(json.dumps({
        "version": 1, "marked_at": marked_at, "pre_roll": pre, "post_roll": post, "save_delay": delay,
    }))


def test_replay_import_rejects_unfinished_and_invalid_inputs(tmp_path):
    replay = tmp_path / "Replay.mkv"
    replay.write_bytes(b"a saved recording")
    Path(str(replay) + obs_replay.MARKER_SUFFIX + ".tmp").write_text('{"version": 1')
    assert obs_replay.recent(tmp_path) == []
    _mark(replay, delay=float("nan"))
    assert obs_replay.recent(tmp_path) == []
    _mark(replay)
    capture, = obs_replay.recent(tmp_path)
    assert obs_replay.find(tmp_path, capture.job_id) == capture
    staging = tmp_path / "staging"
    staging.mkdir()
    with pytest.raises(obs_replay.ReplayError, match="larger than the upload limit"):
        obs_replay.prepare(tmp_path, staging, capture, 5)
    replay.rename(tmp_path / "elsewhere.mkv")
    replay.symlink_to(tmp_path / "elsewhere.mkv")
    with pytest.raises(obs_replay.ReplayError, match="recording is unavailable"):
        obs_replay.prepare(tmp_path, staging, capture, 1024)
    assert not list(staging.iterdir())


def test_gameplay_sidecar_keeps_only_supported_events_with_valid_evidence(tmp_path):
    replay = tmp_path / "Game.mkv"
    replay.write_bytes(b"fixture")
    marker = replay.with_name(replay.name + obs_replay.MARKER_SUFFIX)
    _mark(replay)
    data = {**json.loads(marker.read_text()), "trigger": "gameplay", "event": "pursuit_impact"}
    for rise in (0, 5.99, float("nan")):
        marker.write_text(json.dumps({**data, "audio_rise_db": rise}))
        assert obs_replay.recent(tmp_path) == []
    marker.write_text(json.dumps({**data, "audio_rise_db": 12.1}))
    capture, = obs_replay.recent(tmp_path)
    assert capture.gameplay == {"profile": "gta_vi", "event": "pursuit_impact", "audio_rise_db": 12.1}


def test_real_obs_format_preview_approval_and_reopen(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools are unavailable")
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "jobs", {})
    monkeypatch.setenv("LEARNING", "0")
    monkeypatch.delenv("OPENSHORTS_OBS_REPLAY_DIR", raising=False)
    queued = []
    monkeypatch.setattr(app, "_enqueue_job", lambda job_id, priority: queued.append((job_id, priority)))
    directory = obs_replay.inbox(tmp_path)
    directory.mkdir()
    source = directory / "Replay_2026-12-03.mkv"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=14",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=14", "-c:v", "libx264", "-preset", "ultrafast",
        "-threads", "2", "-c:a", "aac", str(source),
    ], check=True, timeout=15)
    _mark(source)

    async def check():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://localhost") as client:
            script = await client.get("/api/local/obs-replays/script")
            assert script.status_code == 200 and "openshorts-replay.lua" in script.headers["content-disposition"]
            records = (await client.get("/api/local/obs-replays")).json()["replays"]
            assert len(records) == 1 and records[0]["opened"] is False
            ident = records[0]["job_id"]
            endpoint = f"/api/local/obs-replays/{ident}/review"
            first, duplicate = await asyncio.gather(client.post(endpoint), client.post(endpoint))
            assert first.status_code == duplicate.status_code == 200, (first.text, duplicate.text)
            assert first.json() == duplicate.json() == {"job_id": ident, "status": "review"}
            assert source.is_file() and not queued
            assert (await client.get("/api/local/obs-replays")).json()["replays"][0]["opened"] is True

            status_path = f"/api/status/{ident}"
            status = (await client.get(status_path)).json()
            result = status["result"]
            assert result["obs_replay"]["pre_roll"] == 7 and result["obs_replay"]["post_roll"] == 3
            assert 10.7 < result["signals"]["obs"][0]["time"] < 10.9
            candidate, = result["candidates"]
            assert candidate["end"] - candidate["start"] == pytest.approx(10)
            view = await client.get(f"/api/source/{ident}", headers={"Range": "bytes=0-127"})
            assert view.status_code == 206 and b"ftyp" in view.content
            blocked = await client.get(f"/api/source/{ident}", headers={"Origin": "https://unrelated.invalid"})
            assert blocked.status_code == 403

            # The independently retained source and manual edits survive an inbox removal and an API restart.
            source.unlink()
            Path(str(source) + obs_replay.MARKER_SUFFIX).unlink()
            edited = await client.patch(f"/api/jobs/{ident}/candidates/1/bounds", json={"start": 4, "end": 12})
            assert edited.status_code == 200, edited.text
            assert (await client.post(endpoint)).json()["status"] == "review"
            approve = f"/api/jobs/{ident}/render-candidates"
            # The bounds edit made it revision 1: approving without saying so is refused.
            assert (await client.post(approve, json={"candidate_ids": [1]})).status_code == 409
            revision = (await client.get(status_path)).json()["result"]["candidates"][0]["revision"]
            approved = await client.post(approve, json={"candidate_ids": [1],
                                                        "candidate_revisions": {"1": revision}})
            assert approved.status_code == 202, approved.text
            assert queued == [(ident, 2)]
            job = app.jobs[ident]
            cmd = job["cmd"]
            assert Path(cmd[cmd.index("-i") + 1]).name == ".obs-recording.mkv"
            assert job["env"]["CLIP_EXACT_RANGE"] == job["env"]["AUTO_CAPTIONS"] == "1"
            app.jobs.pop(ident)
            app._clear_resume_manifest(ident)
            assert (await client.get(status_path)).json()["status"] == "failed"
            assert (await client.post(endpoint)).json()["status"] == "review"
            plan = candidate_review.read(tmp_path / ident)
            assert (plan["shorts"][0]["start"], plan["shorts"][0]["end"]) == (4, 12)

    asyncio.run(check())
