"""Performance and resource guards (2026-12 review): fewer model calls, bounded
memory and disk, and no work left running after a job stops."""
import asyncio
import os
import types
from datetime import datetime, timedelta

import pytest

import chat_recorder


# --------------------------------------------------------------------------- #
# Gemini: a used-up daily quota is not retried; a per-minute one waits its delay
# --------------------------------------------------------------------------- #
class _QuotaError(Exception):
    def __init__(self, text):
        super().__init__(text)
        self.code = 429


class _Refusing:
    def __init__(self, text, then=None):
        self.text, self.then, self.calls = text, then, 0

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.then is not None and self.calls > 1:
            return self.then
        raise _QuotaError(self.text)


def test_a_daily_quota_is_not_retried(monkeypatch):
    main = pytest.importorskip("main")
    slept = []
    monkeypatch.setattr(main.time, "sleep", slept.append)
    models = _Refusing("429 RESOURCE_EXHAUSTED quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    with pytest.raises(_QuotaError):
        main._run_gemini_stage(types.SimpleNamespace(models=models), "m", "prompt", object)
    assert models.calls == 1 and slept == []


def test_a_per_minute_limit_waits_the_delay_it_names(monkeypatch):
    main = pytest.importorskip("main")
    slept = []
    monkeypatch.setattr(main.time, "sleep", slept.append)

    class _Ok:
        parsed = {"windows": []}
        text = "{}"
        candidates = []
        usage_metadata = None

    models = _Refusing("429 RESOURCE_EXHAUSTED PerMinute 'retryDelay': '7s'", then=_Ok())
    main._run_gemini_stage(types.SimpleNamespace(models=models), "m", "prompt", object)
    assert models.calls == 2 and slept == [8.0]


# --------------------------------------------------------------------------- #
# Render workers follow the cores when there is no GPU encoder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("nvenc, cpus, expected", [(True, 8, 6), (False, 8, 2), (False, 32, 6), (False, 2, 1)])
def test_default_clip_workers(monkeypatch, nvenc, cpus, expected):
    main = pytest.importorskip("main")
    import ffmpeg_utils
    monkeypatch.setattr(ffmpeg_utils, "nvenc_available", lambda: nvenc)
    monkeypatch.setattr(main.os, "cpu_count", lambda: cpus)
    assert main.default_clip_workers() == expected


# --------------------------------------------------------------------------- #
# Recorded chat is pruned by day
# --------------------------------------------------------------------------- #
def test_old_chat_days_are_pruned_and_other_files_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_RECORDINGS_DAYS", "30")
    today = datetime(2026, 12, 6)
    names = [(today - timedelta(days=n)).strftime("%Y-%m-%d") + ".jsonl" for n in (0, 29, 30, 31, 400)]
    for name in names + ["notes.txt", "2026-01-01.csv"]:
        (tmp_path / name).write_text("x")
    chat_recorder.prune(tmp_path, today.strftime("%Y-%m-%d"))
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left == sorted(names[:3] + ["notes.txt", "2026-01-01.csv"])


@pytest.mark.parametrize("setting", ["0", None])
def test_by_default_every_recording_is_kept(tmp_path, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("CHAT_RECORDINGS_DAYS", raising=False)
    else:
        monkeypatch.setenv("CHAT_RECORDINGS_DAYS", setting)
    (tmp_path / "2001-01-01.jsonl").write_text("x")
    chat_recorder.prune(tmp_path, "2026-12-06")
    assert (tmp_path / "2001-01-01.jsonl").exists()


def test_the_writer_prunes_when_a_new_day_opens(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_RECORDINGS_DAYS", "7")
    folder = tmp_path / "somechannel"
    folder.mkdir()
    (folder / "2026-11-01.jsonl").write_text("x")
    writer = chat_recorder._Writer(tmp_path)
    try:
        writer.write("somechannel", {"ts": datetime(2026, 12, 6, 12).timestamp(), "text": "hi"})
    finally:
        writer.close()
    assert not (folder / "2026-11-01.jsonl").exists()
    assert len(list(folder.glob("*.jsonl"))) == 1


# --------------------------------------------------------------------------- #
# API: free-disk refusal, finished logs trimmed, a job stopped as a group
# --------------------------------------------------------------------------- #
def test_new_jobs_are_refused_when_the_disk_is_nearly_full(monkeypatch):
    app = pytest.importorskip("app")
    monkeypatch.setenv("MIN_FREE_DISK_GB", "5")
    monkeypatch.setattr(app.shutil, "disk_usage", lambda _p: types.SimpleNamespace(free=2 * 1024 ** 3))
    with pytest.raises(app.HTTPException) as exc:
        app._require_free_disk()
    assert exc.value.status_code == 507
    monkeypatch.setenv("MIN_FREE_DISK_GB", "0")
    app._require_free_disk()


def test_a_finished_log_keeps_its_tail(monkeypatch):
    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "FINISHED_LOG_LINES", 10)
    logs = app._TimedLog([f"line {i}" for i in range(50)])
    job = {"logs": logs}
    app._compact_finished_log(job)
    assert len(logs) == 10 and logs[-1] == "line 49" and "earlier log lines" in logs[0]
    times = getattr(logs, "times", None)
    if times is not None:
        assert len(times) == len(logs)


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_a_stopped_job_takes_its_children_with_it(monkeypatch, tmp_path):
    app = pytest.importorskip("app")
    import subprocess

    marker = tmp_path / "child.pid"
    script = (f"import subprocess,time; p=subprocess.Popen(['sleep','60']); "
              f"open({str(marker)!r},'w').write(str(p.pid)); time.sleep(60)")
    monkeypatch.setattr(app, "_job_nice", lambda: 0)
    monkeypatch.setattr(app, "enqueue_output", lambda out, job_id: out.read())

    async def run():
        task = asyncio.create_task(app._run_main("perf-test", ["python3", "-c", script], dict(os.environ)))
        for _ in range(100):
            if marker.exists() and marker.read_text():
                break
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    child = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        try:   # reap it if it became ours
            os.waitpid(child, os.WNOHANG)
        except ChildProcessError:
            pass
        import time
        time.sleep(0.05)
    else:
        subprocess.run(["kill", "-9", str(child)])
        pytest.fail("the job's child process outlived the job")
