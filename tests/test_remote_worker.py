"""Remote CPU worker.

A second host renders queued free jobs: this API fetches the source, the
worker runs main.py and sends the files back. No credential may cross the
wire, the worker may only write inside its job's directory, a job that the
worker drops must come back to this host, and a remote job must never hold
one of the GPU slots.
"""
import asyncio
import json
import os
import sys
import time
import uuid

import pytest

import remote_worker as rw

# File locking (fcntl) is Linux-only; locking tests are skipped on Windows.
_HAS_FLOCK = sys.platform != "win32"


# --- what crosses the wire --------------------------------------------------

def test_job_options_keep_settings_and_drop_credentials():
    base = {"AUTO_LAYOUT": "1", "FFMPEG_THREADS": "2"}
    job = {"AUTO_LAYOUT": "1", "FFMPEG_THREADS": "2",           # same as the host
           "WATERMARK": "1", "CLIP_TARGET_MAX": "3", "MAX_SOURCE_MINUTES": "20",
           "GEMINI_API_KEY": "k", "PROXY_URL": "http://u:p@h", "STATIC_PROXY_URLS": "x",
           "YOUTUBE_COOKIES": "c", "R2_SECRET_ACCESS_KEY": "s", "DATABASE_URL": "d",
           "SOURCE_START_SECONDS": "90", "NVENC_SLOTS": "4", "PATH": "/x",
           "LD_PRELOAD": "/evil.so", "lower": "x", "BAD NAME": "x"}
    job.update(AUTO_HOOK_STYLE="pill", HF_ENDPOINT="http://evil", LLM_BASE_URL="http://evil",
               GOOGLE_GEMINI_BASE_URL="http://evil", SSL_CERT_FILE="/x", TMPDIR="/x",
               CLIP_EVIL="$(rm -rf /)", AUTO_NEWLINE="a\nb")
    out = rw.job_options(job, base)
    assert out == {"WATERMARK": "1", "CLIP_TARGET_MAX": "3", "MAX_SOURCE_MINUTES": "20",
                   "AUTO_HOOK_STYLE": "pill"}


def test_worker_args_for_a_url_job_and_an_upload():
    cmd = ["/venv/python", "-u", "main.py", "-u", "https://youtu.be/x", "--keep-original",
           "-o", "output/j", "--format", "square"]
    assert rw.worker_args(cmd) == ("https://youtu.be/x", ["--format", "square"])
    assert rw.source_is_url(cmd)
    up = ["python", "-u", "main.py", "-i", "uploads/j_v.mp4", "-o", "output/j"]
    assert rw.worker_args(up) == ("uploads/j_v.mp4", [])
    assert not rw.source_is_url(up)


@pytest.mark.parametrize("extra", [["--transcript", "output/j/t.json"], ["--skip-analysis"],
                                   ["--format", "../x"], ["--some-new-flag"], ["--format"]])
def test_commands_the_worker_cannot_repeat(extra):
    cmd = ["python", "-u", "main.py", "-i", "uploads/v.mp4", "-o", "output/j"] + extra
    assert rw.worker_args(cmd) is None


def test_the_worker_runs_only_the_closed_argument_list():
    assert rw.safe_args([]) == [] and rw.safe_args(["--format", "square"]) == ["--format", "square"]
    for bad in (["-o", "/tmp/x"], ["--format", "square", "-u", "http://x"],
                ["--transcript", "/etc/passwd"], ["--format", "evil"]):
        assert rw.safe_args(bad) is None


@pytest.mark.parametrize("name", [
    "V_clip_1.mp4", "V_metadata.json", "V_clip_1.mp4.layout.json", "autosubs_1_ab.ass",
    "thumb.png", "🎮 title_clip_2.mp4", "hooked_1_V_clip_1.MP4"])
def test_names_the_worker_may_write(name):
    assert rw.safe_relpath(name) == name


@pytest.mark.parametrize("name", [
    "", "/etc/passwd", "../x", "a/../../x", "a//b", "./x", "a\\b", "x\x00y",
    ".owner", ".resume.json", ".remote.json", ".remote.done", ".remote.up.abc",
    ".owner/x", "a/b/c", ".V_metadata.json.abc.tmp", "x" * 300,
    # No subdirectory: one named like a clip or the metadata would outlive a
    # purge and break the run that follows.
    "sub/file.png", "V_metadata.json/x.json", "V_clip_1.mp4/x.json", " lead.mp4", "trail.mp4 ",
    # Dotfiles are this host's: the free-plan mark, encode recipes, checkpoints.
    ".marked", ".hookrecipe_V_clip_1.mp4.json", ".hookrecipe_V_clip_1.mp4.png",
    ".transcript_checkpoint.json", "sub/.hidden.mp4", ".queue_expired",
    # Only what a render produces.
    "run.sh", "evil.py", "V.mp4.range", "noextension", "a.html", "a\nb.mp4"])
def test_names_the_worker_may_not_write(name):
    assert rw.safe_relpath(name) is None


# --- the file protocol ------------------------------------------------------

def test_claim_lifecycle(tmp_path):
    d = str(tmp_path)
    claim = rw.begin(d, "w1")
    assert rw.is_remote(d) and rw.valid(d, claim)["state"] == rw.PREPARING
    assert rw.valid(d, "wrong") is None and rw.valid(d, "") is None
    src = tmp_path / "V.mp4"
    src.write_bytes(b"12345")
    assert rw.set_ready(d, str(src), ["--format", "square"], {"WATERMARK": "1"})
    data = rw.valid(d, claim)
    assert (data["state"], data["source_size"], data["args"]) == (rw.READY, 5, ["--format", "square"])
    rw.append_log(d, ["a"])
    rw.mark_done(d, 0)
    rw.clear(d)
    assert not rw.is_remote(d) and rw.valid(d, claim) is None
    assert sorted(os.listdir(d)) == ["V.mp4"]          # only the job's own file is left


def test_a_worker_with_its_own_card_is_given_the_source_alone(tmp_path):
    d = str(tmp_path)
    claim = rw.begin(d, "w1")
    assert not rw.source_only(d)                        # the default: this host prepares
    claim = rw.begin(d, "gpu", source_only=True)
    assert rw.source_only(d)
    src = tmp_path / "V.mp4"
    src.write_bytes(b"12345")
    assert rw.set_ready(d, str(src), [], {})
    assert rw.source_only(d) and rw.valid(d, claim)     # still known once the source is ready
    assert not rw.source_only(str(tmp_path / "no-such-job"))
    # Nothing is transcribed and no scene pass runs on this host; what the
    # download cache holds for the source still travels.
    assert rw.source_only_env({"PREPARE_TRANSCRIPT": "1", "PREPARE_SCENES": "1"}) == {
        "PREPARE_TRANSCRIPT": "cache", "PREPARE_SCENES": ""}
    assert rw.source_only_env({"PREPARE_TRANSCRIPT": "cache"})["PREPARE_TRANSCRIPT"] == "cache"
    assert rw.source_only_env({}) == {"PREPARE_TRANSCRIPT": "", "PREPARE_SCENES": ""}


def test_a_new_claim_voids_the_old_one(tmp_path):
    d = str(tmp_path)
    old = rw.begin(d, "w1")
    new = rw.begin(d, "w2")
    assert rw.valid(d, old) is None and rw.valid(d, new)


def test_log_is_read_by_complete_lines(tmp_path):
    d = str(tmp_path)
    rw.append_log(d, ["one", " two\nthree ", "", None])
    lines, off = rw.read_log(d, 0)
    assert lines == ["one", "two three", "None"]
    with open(os.path.join(d, rw.LOG_FILE), "a") as f:
        f.write("half")
    assert rw.read_log(d, off) == ([], off)
    with open(os.path.join(d, rw.LOG_FILE), "a") as f:
        f.write(" line\n")
    assert rw.read_log(d, off)[0] == ["half line"]


def _put(d, name, offset, data, size=None, limit=1 << 20, job_limit=None, claim=None):
    if claim is None:
        claim = (rw.read(d) or {}).get("claim") or rw.begin(d, "w")
    rel, tmp, room = rw.open_upload(d, name, offset, limit, job_limit)
    assert len(data) <= room
    with open(tmp, "ab") as f:
        f.write(data)
    if size is not None:
        rw.finish_upload(d, rel, size, claim)
    return rel


def test_chunked_upload_lands_whole(tmp_path):
    d = str(tmp_path)
    _put(d, "V_clip_1.mp4", 0, b"abc")
    assert not os.path.exists(os.path.join(d, "V_clip_1.mp4"))      # never half served
    _put(d, "V_clip_1.mp4", 3, b"def", size=6)
    assert open(os.path.join(d, "V_clip_1.mp4"), "rb").read() == b"abcdef"
    assert [n for n in os.listdir(d) if n.startswith(rw.UPLOAD_PREFIX)] == []


def test_upload_refuses_a_wrong_offset_and_restarts_from_zero(tmp_path):
    d = str(tmp_path)
    _put(d, "a.mp4", 0, b"abc")
    with pytest.raises(rw.UploadError) as e:
        _put(d, "a.mp4", 5, b"x")
    assert e.value.status == 409
    _put(d, "a.mp4", 0, b"xyz", size=3)                 # offset 0 starts over
    assert open(os.path.join(d, "a.mp4"), "rb").read() == b"xyz"
    with pytest.raises(rw.UploadError):
        rw.finish_upload(d, "b.mp4", 3, rw.read(d)["claim"])   # nothing was sent


def test_upload_refuses_protected_names_and_escapes(tmp_path):
    d = str(tmp_path / "job")
    os.makedirs(d)
    for name in (".owner", ".resume.json", "../other/x.mp4", ".remote.json", ".marked",
                 ".hookrecipe_a.mp4.json"):
        with pytest.raises(rw.UploadError) as e:
            rw.open_upload(d, name, 0, 100)
        assert e.value.status == 400
    os.symlink(str(tmp_path / "elsewhere.mp4"), os.path.join(d, "link.mp4"))
    with pytest.raises(rw.UploadError):
        rw.open_upload(d, "link.mp4", 0, 100)            # a link out of the job dir
    _put(d, "big.mp4", 0, b"x" * 100, limit=100)
    with pytest.raises(rw.UploadError) as e:
        rw.open_upload(d, "big.mp4", 100, 100)             # already at the size limit
    assert e.value.status == 413


def test_the_worker_never_replaces_a_file_that_was_there_before_it(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w")
    (tmp_path / "V.mp4").write_bytes(b"the source this host downloaded")
    with pytest.raises(rw.UploadError) as e:
        rw.open_upload(d, "V.mp4", 0, 1000)
    assert e.value.status == 400
    _put(d, "V_clip_1.mp4", 0, b"a", size=1)
    _put(d, "V_clip_1.mp4", 0, b"bb", size=2)              # its own file: yes
    assert (tmp_path / "V_clip_1.mp4").read_bytes() == b"bb"


def test_a_job_has_an_upload_budget(tmp_path, monkeypatch):
    d = str(tmp_path)
    rw.begin(d, "w")
    _put(d, "a.mp4", 0, b"x" * 60, size=60, job_limit=100)
    _rel, _tmp, room = rw.open_upload(d, "b.mp4", 0, 1000, 100)
    assert room == 40                                      # what is left of the job's 100
    _put(d, "b.mp4", 0, b"x" * 40, size=40, job_limit=100)
    with pytest.raises(rw.UploadError) as e:
        rw.open_upload(d, "c.mp4", 0, 1000, 100)
    assert e.value.status == 413
    assert rw.open_upload(d, "a.mp4", 0, 1000, 100)[2] == 60   # replacing frees its bytes
    monkeypatch.setattr(rw, "MAX_FILES", 2)
    with pytest.raises(rw.UploadError):
        rw.open_upload(d, "d.mp4", 0, 1000, 10_000)
    monkeypatch.setattr(rw, "MAX_FILES", 400)
    monkeypatch.setattr(rw, "MAX_OPEN_UPLOADS", 1)
    _put(d, "a.mp4", 0, b"x")                              # a restart left unfinished
    with pytest.raises(rw.UploadError) as e:
        rw.open_upload(d, "e.mp4", 0, 1000, 10_000)
    assert e.value.status == 429


@pytest.mark.skipif(not _HAS_FLOCK, reason="requires fcntl file locking (Linux only)")
def test_only_one_upload_request_per_job_at_a_time(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w")
    with rw.upload_lock(d):
        with pytest.raises(rw.UploadError) as e:
            with rw.upload_lock(d):
                pass
        assert e.value.status == 429
    with rw.upload_lock(d):                               # free again
        pass


def test_the_budget_is_checked_again_on_what_actually_landed(tmp_path):
    """Whatever got appended to the temp file (requests that raced before the
    lock existed, a restart in between), the file only lands within budget."""
    d = str(tmp_path)
    claim = rw.begin(d, "w")
    rel, tmp, room = rw.open_upload(d, "big.mp4", 0, 10, 25)
    open(tmp, "ab").write(b"x" * 80)                      # eight writers' worth
    with pytest.raises(rw.UploadError) as e:
        rw.finish_upload(d, rel, 80, claim, 10, 25)
    assert e.value.status == 413
    assert not os.path.exists(os.path.join(d, "big.mp4")) and not os.path.exists(tmp)
    _put(d, "a.mp4", 0, b"x" * 20, size=20, job_limit=25)
    rel, tmp, room = rw.open_upload(d, "b.mp4", 0, 10, 25)
    open(tmp, "ab").write(b"x" * 9)
    with pytest.raises(rw.UploadError):
        rw.finish_upload(d, rel, 9, claim, 10, 25)        # 20 + 9 > 25


def test_files_the_api_parses_have_a_small_cap(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w")
    huge = 1024 ** 3
    assert rw.open_upload(d, "V_clip_1.mp4", 0, huge)[2] == huge
    for name in ("V_metadata.json", "autosubs_1_a.ass", "a.srt"):
        assert rw.open_upload(d, name, 0, huge)[2] == 8 * 1024 * 1024
    assert rw.open_upload(d, "thumb.png", 0, huge)[2] == 32 * 1024 * 1024


def test_metadata_from_the_worker_is_rewritten_as_data(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w")
    meta = {"shorts": [
        {"title": 7, "video_url": "/videos/another-job/secret.mp4", "start": 1, "end": 9,
         "recipe": {"segments": [[0, 1]] * 5000}, "why": "x" * 9000},
        {"title": "ok", "video_url": "https://evil.example/x.mp4",
         "recipe": {"segments": [[0, 1], [2, 3]]}}],
        "source_video": ".owner", "cost_analysis": {"total": 1}}
    raw = json.dumps(meta).encode()
    _put(d, "V_metadata.json", 0, raw, size=len(raw))
    out = json.load(open(os.path.join(d, "V_metadata.json")))
    assert all("video_url" not in c for c in out["shorts"])
    assert out["shorts"][0]["title"] == "7" and len(out["shorts"][0]["why"]) == 5000
    assert "segments" not in out["shorts"][0]["recipe"]
    assert out["shorts"][1]["recipe"]["segments"] == [[0, 1], [2, 3]]
    assert "source_video" not in out and out["cost_analysis"] == {"total": 1}
    for bad in (b"[1,2]", b"{not json", json.dumps({"shorts": "x"}).encode(),
                json.dumps({"shorts": [1]}).encode(),
                json.dumps({"shorts": [{}] * 100}).encode()):
        with pytest.raises(rw.UploadError) as e:
            _put(d, "W_metadata.json", 0, bad, size=len(bad))
        assert e.value.status == 400
    assert not os.path.exists(os.path.join(d, "W_metadata.json"))


def test_an_upload_held_open_cannot_land_after_the_claim_is_gone(tmp_path):
    d = str(tmp_path)
    old = rw.begin(d, "w")
    rel, tmp, _ = rw.open_upload(d, "V_metadata.json", 0, 1000)
    open(tmp, "ab").write(b"{}")
    rw.clear(d)                                            # the job went back to this host
    rw.begin(d, "w2")
    open(rw._upload_tmp(d, rel), "ab").write(b"{}")
    with pytest.raises(rw.UploadError) as e:
        rw.finish_upload(d, rel, 2, old)
    assert e.value.status == 410
    assert not os.path.exists(os.path.join(d, "V_metadata.json"))


def test_a_failed_remote_run_leaves_none_of_the_workers_files(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w")
    (tmp_path / "V.mp4").write_bytes(b"source")
    (tmp_path / ".owner").write_text("u")
    _put(d, "V_metadata.json", 0, b"{}", size=2)
    _put(d, "V_clip_1.mp4", 0, b"c", size=1)
    _put(d, "half.mp4", 0, b"c")
    rw.clear(d, purge=True)
    assert sorted(os.listdir(d)) == [".owner", "V.mp4"]


def test_the_log_has_a_budget(tmp_path, monkeypatch):
    d = str(tmp_path)
    monkeypatch.setattr(rw, "MAX_LOG_BYTES", 50)
    assert rw.append_log(d, ["x" * 20, "y" * 20, "z" * 20]) == 2
    assert rw.append_log(d, ["more"]) == 1
    assert rw.append_log(d, ["x" * 20]) == 0               # dropped, still a heartbeat
    assert os.path.getsize(os.path.join(d, rw.LOG_FILE)) <= 50
    assert rw.append_log(d, ["a\x00b\x1b[31m"]) == 0


# --- the worker's own guards --------------------------------------------------

def test_worker_refuses_a_job_id_that_is_not_a_uuid():
    worker = pytest.importorskip("worker")
    assert worker.valid_job_id("11111111-1111-1111-1111-111111111111")
    for bad in ("..", ".", "/etc", "../../x", "", None, 7,
                "11111111-1111-1111-1111-111111111111/..", "11111111111111111111111111111111"):
        assert not worker.valid_job_id(bad)


def test_worker_accepts_only_the_jobs_own_source_paths():
    worker = pytest.importorskip("worker")
    j = "11111111-1111-1111-1111-111111111111"
    assert worker.safe_job_path(j, f"output/{j}/V.mp4") == os.path.join("output", j, "V.mp4")
    assert worker.safe_job_path(j, "uploads/x_v.mp4") == os.path.join("uploads", "x_v.mp4")
    for bad in ("/etc/passwd", f"output/{j}/../x", "output/other/V.mp4", "main.py",
                f"output/{j}/a/b.mp4", "uploads/../main.py", None, ""):
        assert worker.safe_job_path(j, bad) is None


def test_worker_env_never_takes_code_paths_or_credentials(monkeypatch):
    worker = pytest.importorskip("worker")
    monkeypatch.setenv("GEMINI_API_KEY", "own")
    monkeypatch.setenv("WORKER_TOKEN", "t")
    env = worker.job_env({"WATERMARK": "1", "PATH": "/evil", "LD_PRELOAD": "x",
                          "PYTHONPATH": "/evil", "GEMINI_API_KEY": "theirs",
                          "PROXY_URL": "p", "WORKER_API_URL": "http://evil",
                          "GOOGLE_GEMINI_BASE_URL": "http://evil", "HF_ENDPOINT": "http://evil",
                          "SSL_CERT_FILE": "/evil", "TMPDIR": "/evil"})
    for name in ("GOOGLE_GEMINI_BASE_URL", "HF_ENDPOINT", "SSL_CERT_FILE"):
        assert env.get(name) == os.environ.get(name)
    assert env["WATERMARK"] == "1" and env["GEMINI_API_KEY"] == "own"
    assert env.get("PATH") == os.environ.get("PATH")
    assert "LD_PRELOAD" not in env and "PROXY_URL" not in env and "WORKER_TOKEN" not in env


def test_the_worker_asks_for_the_source_alone_only_when_told_to(monkeypatch):
    worker = pytest.importorskip("worker")
    monkeypatch.setattr(worker, "NAME", "w1")
    monkeypatch.setattr(worker, "SOURCE_ONLY", False)
    assert worker.claim_body() == {"worker": "w1", "hook_recipes": True, "light_windows": True}
    monkeypatch.setattr(worker, "SOURCE_ONLY", True)
    assert worker.claim_body() == {"worker": "w1", "hook_recipes": True, "light_windows": True, "source_only": True}


# --- inside the API -----------------------------------------------------------

app_module = pytest.importorskip("app")
TOKEN = "t" * 40


@pytest.fixture
def api(tmp_path, monkeypatch):
    root = tmp_path / "output"
    root.mkdir()
    (tmp_path / "uploads").mkdir()
    monkeypatch.chdir(tmp_path)
    m = app_module
    monkeypatch.setattr(m, "OUTPUT_DIR", "output")
    monkeypatch.setattr(m, "UPLOAD_DIR", "uploads")
    monkeypatch.setattr(m, "INSTANCE_ID", "me")
    for name, value in (("_draining", False), ("_stopping", False),
                        ("_running_jobs", set()), ("_remote_jobs", set()),
                        ("_admitting", set()), ("_delivering_jobs", set()),
                        ("jobs", {}), ("job_queue", asyncio.PriorityQueue()),
                        ("concurrency_semaphore", asyncio.Semaphore(2)),
                        ("REMOTE_WORKER_TOKEN", TOKEN), ("REMOTE_WORKER_SLOTS", 2),
                        ("_remote_breaker", {"recent": [], "until": 0.0}),
                        ("REMOTE_LEASE_SECONDS", 180), ("AUTO_RETRY_DELAY_SECONDS", 0)):
        monkeypatch.setattr(m, name, value)
    monkeypatch.setenv("GEMINI_API_KEY", "server-key")

    async def nothing(*a, **k):
        return None
    for attr in ("_settle_reservation", "_archive_managed_job", "_unmark_if_owner_paid",
                 "_autopilot_job_finished", "_notify_job_webhook", "_record_job_alert",
                 "_track_proxy_usage", "_notify_clips_ready", "_notify_clip_activity"):
        monkeypatch.setattr(m, attr, nothing)
    return m


def _queued(m, priority=2, key="server-key", cmd=None, enqueue=True):
    job_id = str(uuid.uuid4())
    d = os.path.join("output", job_id)
    os.makedirs(d)
    cmd = cmd or ["python", "-u", "main.py", "-u", "https://youtu.be/x", "--keep-original",
                  "-o", d]
    with open(os.path.join(d, m._RESUME_FILE), "w") as f:
        json.dump({"cmd": cmd, "priority": priority, "attempts": 0}, f)
    m.jobs[job_id] = {"status": "queued", "logs": [], "cmd": cmd, "output_dir": d,
                      "env": {"GEMINI_API_KEY": key, "WATERMARK": "1", "PROXY_URL": "p"}}
    if enqueue:
        m.job_queue.put_nowait((priority, time.time(), job_id))
    return job_id, d


def _claim(m, monkeypatch):
    """_claim_remote_job without starting the job task."""
    started = []
    monkeypatch.setattr(m, "run_job_wrapper", lambda jid: started.append(jid))
    monkeypatch.setattr(m.asyncio, "create_task", lambda coro: None)
    return m._claim_remote_job("w1"), started


def test_nothing_is_claimed_while_the_gpu_has_room(api, monkeypatch):
    _queued(api)
    assert _claim(api, monkeypatch)[0] is None           # nobody waits for a slot
    assert api.job_queue.qsize() == 1


def test_claim_takes_the_first_free_job_and_no_gpu_slot(api, monkeypatch):
    api._admitting.add("someone-waiting")
    paid, _ = _queued(api, priority=1)
    free, d = _queued(api, priority=2)
    (job_id, claim), _ = _claim(api, monkeypatch)
    assert job_id == free
    assert api._remote_jobs == {free} and free in api._running_jobs
    assert api._local_running() == 0                      # not counted against the card
    assert [e[2] for e in api.job_queue._queue] == [paid]
    assert rw.valid(d, claim)
    api._release_slot(free)
    assert api.concurrency_semaphore._value == 2          # never took one, never returns one
    assert not api._remote_jobs and not api._running_jobs


def test_a_worker_in_reserve_waits_for_the_queue_to_back_up(api, monkeypatch):
    api._admitting.add("someone-waiting")
    monkeypatch.setattr(api, "REMOTE_STANDBY_WORKERS", frozenset({"w1"}))
    monkeypatch.setattr(api, "REMOTE_STANDBY_AFTER_SECONDS", 1800)
    job_id, _ = _queued(api)
    api.jobs[job_id]["submitted_at"] = time.time() - 60
    assert _claim(api, monkeypatch)[0] is None            # the others keep up
    assert api.job_queue.qsize() == 1
    assert not api._remote_standby_idle("another")        # not in reserve: it claims as ever
    api.jobs[job_id]["submitted_at"] = time.time() - 3600
    (claimed, _), _ = _claim(api, monkeypatch)
    assert claimed == job_id


def test_a_job_just_handed_back_or_kept_here_does_not_wake_the_reserve(api, monkeypatch):
    monkeypatch.setattr(api, "REMOTE_STANDBY_WORKERS", frozenset({"w1"}))
    monkeypatch.setattr(api, "REMOTE_STANDBY_AFTER_SECONDS", 1800)
    old = time.time() - 3600
    back, _ = _queued(api)
    api.jobs[back].update(submitted_at=old, last_run=time.time() - 30)    # cut a moment ago
    paid, _ = _queued(api, priority=1)
    api.jobs[paid]["submitted_at"] = old                  # a paid job never leaves this host
    assert api._remote_standby_idle("w1")
    assert not api._remote_standby_idle("w1", now=time.time() + 1800)     # it has waited by then
    assert not api._remote_standby_idle(None) and not api._remote_standby_idle("w2")


@pytest.mark.parametrize("why", ["paid", "own_key", "retried", "transcript", "twitch",
                                 "draining", "off", "full", "short_token", "breaker"])
def test_jobs_that_stay_on_this_host(api, monkeypatch, why):
    api._admitting.add("someone-waiting")
    kw = {}
    if why == "paid":
        kw["priority"] = 1
    if why == "own_key":
        kw["key"] = "callers-own-key"
    if why == "transcript":
        kw["cmd"] = ["python", "-u", "main.py", "-i", "uploads/v.mp4", "--transcript", "t.json",
                     "-o", "output/x"]
    if why == "twitch":
        kw["cmd"] = ["python", "-u", "main.py", "-u", "https://www.twitch.tv/videos/1",
                     "-o", "output/x"]
    job_id, _ = _queued(api, **kw)
    if why == "retried":
        api.jobs[job_id]["auto_retries"] = 1
    if why == "draining":
        monkeypatch.setattr(api, "_draining", True)
    if why == "off":
        monkeypatch.setattr(api, "REMOTE_WORKER_TOKEN", "")
    if why == "full":
        api._remote_jobs.update({"a", "b"})
    if why == "short_token":
        monkeypatch.setattr(api, "REMOTE_WORKER_TOKEN", "t" * 31)
    if why == "breaker":
        monkeypatch.setattr(api, "REMOTE_BREAKER_FAILURES", 2)
        api._remote_outcome(False)
        api._remote_outcome(False)
    assert _claim(api, monkeypatch)[0] is None
    assert api.job_queue.qsize() == 1


@pytest.mark.parametrize("source_only", [False, True])
def test_this_host_prepares_nothing_for_a_worker_that_asked_for_the_source_alone(
        api, monkeypatch, source_only):
    m = api
    job_id, d = _queued(m, enqueue=False)
    m.jobs[job_id]["env"].update(PREPARE_TRANSCRIPT="1", PREPARE_SCENES="1")
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    rw.begin(d, "w1", source_only=source_only)
    seen = {}

    async def run_main(job_id, cmd, env, tick=None):
        seen.update(env)
        return 1                                          # the download failed: enough here
    monkeypatch.setattr(m, "_run_main", run_main)
    asyncio.run(m._run_job_remote(job_id, m.jobs[job_id]))
    assert (seen["PREPARE_TRANSCRIPT"], seen["PREPARE_SCENES"]) == (
        ("cache", "") if source_only else ("1", "1"))
    # The job's own settings are untouched: the retry on this host prepares as usual.
    assert m.jobs[job_id]["env"]["PREPARE_SCENES"] == "1"


def test_the_claim_endpoint_records_a_source_only_worker(api, client, monkeypatch):
    api._admitting.add("someone-waiting")
    monkeypatch.setattr(api, "run_job_wrapper", lambda jid: None)
    monkeypatch.setattr(api.asyncio, "create_task", lambda coro: None)
    _, plain = _queued(api)
    _, own_card = _queued(api)
    headers = {"Authorization": f"Bearer {TOKEN}"}
    first = client.post("/internal/worker/claim", headers=headers, json={"worker": "w1"}).json()
    # Anything but a JSON true is the default: this host prepares.
    second = client.post("/internal/worker/claim", headers=headers,
                         json={"worker": "gpu", "source_only": True}).json()
    dirs = {first["job_id"]: False, second["job_id"]: True}
    assert set(dirs) == {os.path.basename(plain), os.path.basename(own_card)}
    for job_id, expected in dirs.items():
        assert rw.source_only(os.path.join("output", job_id)) is expected


def _fake_prepare(m, monkeypatch, d, returncode=0, source_name="V.mp4"):
    async def run_main(job_id, cmd, env, tick=None):
        assert cmd[-1] == "--prepare-only"
        if returncode == 0:
            with open(os.path.join(d, source_name), "wb") as f:
                f.write(b"source")
            m._handle_job_line(job_id, f"SOURCE_READY {os.path.join(d, source_name)}")
        return returncode
    monkeypatch.setattr(m, "_run_main", run_main)


def test_a_remote_job_ends_like_a_local_one(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    claim = rw.begin(d, "w1")
    _fake_prepare(m, monkeypatch, d)

    async def fast_sleep(_):
        await real_sleep(0)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(m.asyncio, "sleep", fast_sleep)

    async def scenario():
        task = asyncio.ensure_future(m._run_job_remote(job_id, m.jobs[job_id]))
        for _ in range(200):
            await real_sleep(0)
            if (rw.read(d) or {}).get("state") == rw.READY:
                break
        data = rw.valid(d, claim)
        # What the worker is told: the options, never a credential.
        assert data["env"] == {"WATERMARK": "1", "HOOK_LAZY": "0"} and data["args"] == []
        # The worker renders and sends its files, lines and exit code.
        with open(os.path.join(d, "V_metadata.json"), "w") as f:
            json.dump({"shorts": [{"title": "a"}]}, f)
        _put(d, "V_clip_1.mp4", 0, b"clip", size=4)
        _put(d, "wm_V_clip_1.mp4", 0, b"clip", size=4)
        m.jobs[job_id]["watermark"] = True
        rw.append_log(d, ["🎙️ Transcribing… 100% (72s)", "CLIP_READY 0 wm_V_clip_1.mp4",
                          'JOB_CPU {"asr_device": "cpu"}'])
        rw.mark_done(d, 0)
        await task

    asyncio.run(scenario())
    job = m.jobs[job_id]
    assert job["status"] == "completed"
    assert job["ready_files"] == {0: "wm_V_clip_1.mp4"}
    assert job["result"]["clips"][0]["video_url"].endswith("V_clip_1.mp4")
    assert "🎙️ Transcribing… 100% (72s)" in job["logs"]
    assert not any("CLIP_READY" in l or "JOB_CPU" in l for l in job["logs"])
    assert not rw.is_remote(d)                            # the claim ended with the job
    assert os.path.exists(os.path.join(d, "V.mp4"))       # --keep-original: the source stays
    assert os.path.exists(os.path.join(d, "V_clip_1.mp4"))  # a good run keeps its clips
    # Free plan: this host set the mark; the worker could not have.
    assert app_module.watermarked.job_is_marked(d)


def test_a_quiet_worker_gives_the_job_back_as_a_retry(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    rw.begin(d, "w1")
    _fake_prepare(m, monkeypatch, d)
    monkeypatch.setattr(m, "REMOTE_LEASE_SECONDS", 0)

    async def fast_sleep(_):
        await real_sleep(0.01)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(m.asyncio, "sleep", fast_sleep)
    asyncio.run(m._run_job_remote(job_id, m.jobs[job_id]))
    job = m.jobs[job_id]
    assert job["status"] == "failed"
    assert m._should_auto_retry(job)                      # so it is retried, here
    assert not rw.is_remote(d)                            # a late worker call gets 410
    assert m._remote_breaker["recent"] == [False]
    job["auto_retries"] = 1
    assert not m._remote_eligible(job_id, 2)              # and never goes remote again


def _run_remote_with(m, monkeypatch, d, job_id, worker_does):
    """_run_job_remote with a fake download; ``worker_does`` acts as the
    worker once the job is ready."""
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    claim = rw.begin(d, "w1")
    _fake_prepare(m, monkeypatch, d)
    real_sleep = asyncio.sleep

    async def fast_sleep(_):
        await real_sleep(0)
    monkeypatch.setattr(m.asyncio, "sleep", fast_sleep)

    async def scenario():
        task = asyncio.ensure_future(m._run_job_remote(job_id, m.jobs[job_id]))
        for _ in range(200):
            await real_sleep(0)
            if (rw.read(d) or {}).get("state") == rw.READY:
                break
        worker_does(claim)
        await task
    asyncio.run(scenario())
    return claim


def test_what_a_failed_remote_run_printed_decides_nothing(api, monkeypatch):
    """A worker cannot fail a user's video for good by printing a permanent
    error, nor plant text for the alerts: the job is retried here and its log
    starts again from this host's own lines."""
    m = api
    job_id, d = _queued(m, enqueue=False)

    def worker(claim):
        _put(d, "V_clip_1.mp4", 0, b"junk", size=4, claim=claim)
        rw.append_log(d, ["ERROR: Video unavailable", "❌ 407 proxy <a href=x>",
                          "no audio stream found"])
        rw.mark_done(d, 1)
    _run_remote_with(m, monkeypatch, d, job_id, worker)
    job = m.jobs[job_id]
    assert job["status"] == "failed" and job["remote_failed"]
    assert not any("unavailable" in l.lower() or "407" in l or "no audio" in l for l in job["logs"])
    assert m._should_auto_retry(job)
    assert not os.path.exists(os.path.join(d, "V_clip_1.mp4"))     # purged

    async def retry():
        m._schedule_auto_retry(job_id, job)
    asyncio.run(retry())
    assert "remote_failed" not in job and not m._remote_eligible(job_id, 2)


def test_a_job_that_completes_while_the_server_is_stopping_keeps_no_claim(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)

    def worker(claim):
        raw = json.dumps({"shorts": [{"title": "a"}]}).encode()
        _put(d, "V_metadata.json", 0, raw, size=len(raw), claim=claim)
        _put(d, "wm_V_clip_1.mp4", 0, b"clip", size=4, claim=claim)
        rw.append_log(d, ["CLIP_READY 0 wm_V_clip_1.mp4"])
        monkeypatch.setattr(m, "_stopping", True)                  # SIGTERM during the run
        rw.mark_done(d, 0)
    claim = _run_remote_with(m, monkeypatch, d, job_id, worker)
    assert m.jobs[job_id]["status"] == "completed"
    assert rw.valid(d, claim) is None and not rw.is_remote(d)
    assert os.path.exists(os.path.join(d, "wm_V_clip_1.mp4"))      # delivered clips stay


def test_a_free_job_is_marked_before_the_worker_can_send_anything(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    m.jobs[job_id]["watermark"] = True
    seen = {}

    def worker(claim):
        seen["marked_at_ready"] = app_module.watermarked.job_is_marked(d)
        # A clean name announced for a free job is not served.
        rw.append_log(d, ["CLIP_READY 0 V_clip_1.mp4", "CLIP_READY 1 wm_V_clip_2.mp4"])
        rw.mark_done(d, 1)
    _run_remote_with(m, monkeypatch, d, job_id, worker)
    assert seen["marked_at_ready"] is True
    assert m.jobs[job_id].get("ready_files") == {1: "wm_V_clip_2.mp4"}


def test_the_breaker_counts_a_window_not_a_streak(api, monkeypatch):
    m = api
    monkeypatch.setattr(m, "REMOTE_BREAKER_FAILURES", 4)
    for ok in (False, False, False, True, False):           # one good job in between
        m._remote_outcome(ok)
    assert m._remote_breaker["until"] > time.time()


def test_a_worker_restart_does_not_trip_the_breaker(api, monkeypatch):
    """A worker being restarted hands back its jobs: they run again here and
    the worker is not parked for 30 minutes because of them."""
    m = api
    monkeypatch.setattr(m, "REMOTE_BREAKER_FAILURES", 4)
    m._remote_breaker.update(recent=[], until=0.0)
    for _ in range(4):
        job_id, d = _queued(m, enqueue=False)
        _run_remote_with(m, monkeypatch, d, job_id,
                         lambda claim, d=d: rw.mark_done(d, -15, stopping=True))
        assert m.jobs[job_id]["status"] == "failed" and m.jobs[job_id]["remote_failed"]
    assert m._remote_breaker["until"] == 0.0 and m._remote_breaker["recent"] == []
    # Four real failures still do.
    for _ in range(4):
        job_id, d = _queued(m, enqueue=False)
        _run_remote_with(m, monkeypatch, d, job_id, lambda claim, d=d: rw.mark_done(d, 1))
    assert m._remote_breaker["until"] > time.time()


def test_a_restarting_worker_can_hand_back_a_job_that_is_still_preparing(api, client):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    url = f"/internal/worker/jobs/{job_id}/done"
    # Not rendering yet: only a hand-back is taken, never a result.
    assert client.post(url, headers=h, json={"returncode": 0}).status_code == 409
    assert client.post(url, headers=h, json={"returncode": -15}).status_code == 409
    assert client.post(url, headers=h, json={}).status_code == 409
    assert rw.read_done(d) is None
    assert client.post(url, headers=h,
                       json={"returncode": -15, "stopping": True}).status_code == 200
    assert rw.read_done(d) == -15 and rw.read_stopping(d)


@pytest.mark.parametrize("announced,switch,light", [
    (False, "", False), (True, "", True), (True, "0", False), (False, "1", False)])
def test_a_light_job_goes_light_only_to_a_worker_that_asks_for_windows(
        api, monkeypatch, announced, switch, light):
    """A worker build older than light_source.py drops the option and would
    render the light copy: it gets the whole source. REMOTE_LIGHT_SOURCE=0
    sends every worker the whole source."""
    m = api
    monkeypatch.setenv("REMOTE_LIGHT_SOURCE", switch)
    job_id, d = _queued(m, enqueue=False)
    m.jobs[job_id]["env"]["LIGHT_SOURCE"] = "1"
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    rw.begin(d, "w1", light_windows=announced)
    seen = {}

    async def run_main(job_id, cmd, env, tick=None):
        seen.update(env)
        return 1
    monkeypatch.setattr(m, "_run_main", run_main)
    asyncio.run(m._run_job_remote(job_id, m.jobs[job_id]))
    assert (seen.get("LIGHT_SOURCE") == "1") is light
    assert m.jobs[job_id]["env"]["LIGHT_SOURCE"] == "1"     # a retry here still runs light


def test_the_claim_carries_what_the_worker_said(tmp_path):
    rw.begin(str(tmp_path), "w1", light_windows=True)
    assert rw.light_windows(str(tmp_path))
    rw.begin(str(tmp_path), "w1")
    assert not rw.light_windows(str(tmp_path))


def test_a_job_handed_back_while_preparing_does_not_trip_the_breaker(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    outcomes = []
    monkeypatch.setattr(m, "_remote_outcome", outcomes.append)
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    rw.begin(d, "w1")
    rw.mark_done(d, -15, stopping=True)          # the worker left during the prepare
    _fake_prepare(m, monkeypatch, d)
    real_sleep = asyncio.sleep

    async def fast_sleep(_):
        await real_sleep(0)
    monkeypatch.setattr(m.asyncio, "sleep", fast_sleep)
    asyncio.run(m._run_job_remote(job_id, m.jobs[job_id]))
    assert outcomes == []                        # says nothing about the worker
    assert m.jobs[job_id]["status"] != "completed"
    assert not rw.is_remote(d)


def test_the_done_marker_keeps_why_the_worker_gave_up(tmp_path):
    d = str(tmp_path)
    rw.mark_done(d, -15, stopping=True)
    assert rw.read_done(d) == -15 and rw.read_stopping(d) is True
    rw.mark_done(d, 1)
    assert rw.read_stopping(d) is False
    assert rw.read_stopping(str(tmp_path / "nope")) is False


def test_a_failed_download_fails_the_job_without_any_worker(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    rw.begin(d, "w1")
    _fake_prepare(m, monkeypatch, d, returncode=1)
    asyncio.run(m._run_job_remote(job_id, m.jobs[job_id]))
    assert m.jobs[job_id]["status"] == "failed"
    assert (rw.read(d) or {}).get("state") != rw.READY


def test_resuming_a_job_voids_its_remote_claim(api):
    m = api
    job_id, d = _queued(m, enqueue=False)
    del m.jobs[job_id]
    claim = rw.begin(d, "w1")
    m._register_resumed([(job_id, json.load(open(os.path.join(d, m._RESUME_FILE))))])
    assert m.jobs[job_id]["status"] == "queued"
    assert rw.valid(d, claim) is None


def test_jobs_rendered_remotely_do_not_fill_the_card_during_a_deploy(api):
    m = api
    job_id, d = _queued(m, enqueue=False)
    manifest = os.path.join(d, m._RESUME_FILE)
    data = json.load(open(manifest))
    data.update(instance="the-old-container", heartbeat=time.time())
    json.dump(data, open(manifest, "w"))
    assert m._jobs_busy_elsewhere() == 1
    rw.begin(d, "w1")
    assert m._jobs_busy_elsewhere() == 0


# --- the endpoints ------------------------------------------------------------

@pytest.fixture
def client(api):
    from fastapi.testclient import TestClient
    return TestClient(api.app)


AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_endpoints_do_not_exist_without_the_token(api, client, monkeypatch):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    paths = [("post", "/internal/worker/claim"), ("get", f"/internal/worker/jobs/{job_id}"),
             ("get", f"/internal/worker/jobs/{job_id}/source"),
             ("post", f"/internal/worker/jobs/{job_id}/done")]
    for method, path in paths:
        assert getattr(client, method)(path).status_code == 404
        bad = {"Authorization": "Bearer nope", "X-Worker-Claim": claim}
        assert getattr(client, method)(path, headers=bad).status_code == 404
    monkeypatch.setattr(api, "REMOTE_WORKER_SLOTS", 0)       # switched off
    for method, path in paths:
        good = dict(AUTH, **{"X-Worker-Claim": claim})
        assert getattr(client, method)(path, headers=good).status_code == 404


def test_a_claim_that_is_not_the_jobs_is_gone(api, client):
    job_id, d = _queued(api, enqueue=False)
    rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": "0" * 32})
    assert client.get(f"/internal/worker/jobs/{job_id}", headers=h).status_code == 410
    assert client.post(f"/internal/worker/jobs/{job_id}/log", headers=h,
                       json={"lines": ["x"]}).status_code == 410
    assert client.get("/internal/worker/jobs/not-a-uuid", headers=h).status_code == 404
    assert client.get("/internal/worker/jobs/..%2F..%2Fetc", headers=h).status_code == 404


def test_worker_round_trip_over_http(api, client):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    assert client.get(f"/internal/worker/jobs/{job_id}", headers=h).json() == {"state": "preparing"}
    assert client.get(f"/internal/worker/jobs/{job_id}/source", headers=h).status_code == 404
    src = os.path.join(d, "V.mp4")
    open(src, "wb").write(b"source-bytes")
    rw.set_ready(d, src, ["--format", "square"], {"WATERMARK": "1"})
    info = client.get(f"/internal/worker/jobs/{job_id}", headers=h).json()
    assert info == {"state": "ready", "source": src, "source_size": 12,
                    "args": ["--format", "square"], "env": {"WATERMARK": "1"},
                    "transcript_size": 0, "scenes_size": 0}
    assert client.get(f"/internal/worker/jobs/{job_id}/source", headers=h).content == b"source-bytes"
    assert client.get(f"/internal/worker/jobs/{job_id}/transcript", headers=h).status_code == 404

    url = f"/internal/worker/jobs/{job_id}/file"
    assert client.put(url, headers=h, params={"name": "V_clip_1.mp4", "offset": 0},
                      content=b"abc").status_code == 200
    assert client.put(url, headers=h, params={"name": "V_clip_1.mp4", "offset": 9},
                      content=b"x").status_code == 409
    assert client.put(url, headers=h, params={"name": "V_clip_1.mp4", "offset": 3, "size": 6},
                      content=b"def").status_code == 200
    assert open(os.path.join(d, "V_clip_1.mp4"), "rb").read() == b"abcdef"
    for name in (".owner", "../x.mp4", ".resume.json", ".marked", ".hookrecipe_a.mp4.json",
                 "V.mp4", ""):
        assert client.put(url, headers=h, params={"name": name, "offset": 0, "size": 1},
                          content=b"x").status_code == 400, name
    assert not os.path.exists(os.path.join(d, ".owner"))
    assert open(src, "rb").read() == b"source-bytes"        # the source was not replaced
    assert client.put(url, headers=h, params={"offset": "x"}).status_code == 400
    assert client.put(url, params={"offset": "x"}).status_code == 404     # no 422 without auth
    big = {"lines": ["x" * 1000] * 1200}
    assert client.post(f"/internal/worker/jobs/{job_id}/log", headers=h,
                       json=big).status_code == 413

    assert client.post(f"/internal/worker/jobs/{job_id}/log", headers=h,
                       json={"lines": ["hello"]}).status_code == 200
    assert rw.read_log(d, 0)[0] == ["hello"]
    assert client.post(f"/internal/worker/jobs/{job_id}/done", headers=h,
                       json={}).status_code == 400
    assert client.post(f"/internal/worker/jobs/{job_id}/done", headers=h,
                       json={"returncode": 0}).status_code == 200
    assert rw.read_done(d) == 0


def test_the_source_endpoint_serves_only_the_jobs_own_file(api, client, tmp_path):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    secret = tmp_path / "secret.txt"
    secret.write_text("no")
    rw.set_ready(d, str(secret), [], {})
    assert client.get(f"/internal/worker/jobs/{job_id}/source", headers=h).status_code == 404


# --- the transcript this host prepares for the worker ---------------------------

CHECKPOINT = {"source": {"name": "V.mp4", "duration": 58.6},
              "transcript": {"text": "hola", "language": "es",
                             "segments": [{"start": 0.0, "end": 1.0, "text": "hola", "words": []}]}}


@pytest.mark.parametrize("bad", [
    None, [], "x", {},
    {"source": {"name": "V.mp4", "duration": 1.0}},
    {"source": {"name": "V.mp4", "duration": 1.0}, "transcript": {"segments": []}},
    {"source": {"name": "V.mp4", "duration": 1.0}, "transcript": {"segments": ["x"]}},
    {"source": {"name": "../V.mp4", "duration": 1.0}, "transcript": CHECKPOINT["transcript"]},
    {"source": {"name": "a/V.mp4", "duration": 1.0}, "transcript": CHECKPOINT["transcript"]},
    {"source": {"name": "V.mp4", "duration": "1"}, "transcript": CHECKPOINT["transcript"]},
    {"source": {"name": "V.mp4", "duration": True}, "transcript": CHECKPOINT["transcript"]},
    {"source": {"name": "", "duration": 1.0}, "transcript": CHECKPOINT["transcript"]},
])
def test_a_transcript_that_is_not_the_checkpoints_shape_is_refused(bad):
    assert not rw.valid_transcript(bad)
    assert rw.valid_transcript(CHECKPOINT)


def test_the_prepared_transcript_is_announced_and_read_as_data(tmp_path, monkeypatch):
    d = str(tmp_path)
    rw.begin(d, "w1")
    src = os.path.join(d, "V.mp4")
    open(src, "wb").write(b"source")
    assert rw.transcript_path(d) is None and rw.read_transcript(d) is None
    rw.set_ready(d, src, [], {})
    assert rw.read(d)["transcript_size"] == 0
    path = os.path.join(d, rw.TRANSCRIPT_FILE)
    json.dump(dict(CHECKPOINT, extra={"not": "sent"}), open(path, "w"))
    rw.set_ready(d, src, [], {})
    assert rw.read(d)["transcript_size"] == os.path.getsize(path)
    assert json.loads(rw.read_transcript(d)) == CHECKPOINT       # only the two known keys
    open(path, "w").write("{not json")
    assert rw.read_transcript(d) is None
    json.dump({"source": {}, "transcript": {}}, open(path, "w"))
    assert rw.read_transcript(d) is None
    json.dump(CHECKPOINT, open(path, "w"))
    monkeypatch.setattr(rw, "MAX_TRANSCRIPT_BYTES", 10)
    assert rw.transcript_path(d) is None and rw.read_transcript(d) is None
    monkeypatch.undo()
    os.remove(path)
    os.symlink(src, path)
    assert rw.transcript_path(d) is None                          # never through a link
    rw.drop_transcript(d)
    rw.drop_transcript(d)                                         # twice is fine
    assert not os.path.lexists(path)


def test_the_checkpoint_name_is_main_pys_own():
    main = pytest.importorskip("main")      # needs cv2/mediapipe, absent in minimal CI
    assert rw.TRANSCRIPT_FILE == main.TRANSCRIPT_CHECKPOINT


def test_the_transcript_endpoint_needs_a_live_claim_on_a_ready_job(api, client):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    url = f"/internal/worker/jobs/{job_id}/transcript"
    json.dump(CHECKPOINT, open(os.path.join(d, rw.TRANSCRIPT_FILE), "w"))
    assert client.get(url, headers=h).status_code == 404         # still preparing
    src = os.path.join(d, "V.mp4")
    open(src, "wb").write(b"source")
    rw.set_ready(d, src, [], {})
    info = client.get(f"/internal/worker/jobs/{job_id}", headers=h).json()
    assert info["transcript_size"] > 0
    assert client.get(url, headers=h).json() == CHECKPOINT
    assert client.get(url, headers=AUTH).status_code in (404, 410)    # no claim
    assert client.get(url).status_code == 404                         # no token
    # The worker can read it and never write it.
    put = client.put(f"/internal/worker/jobs/{job_id}/file", headers=h,
                     params={"name": rw.TRANSCRIPT_FILE, "offset": 0, "size": 1}, content=b"x")
    assert put.status_code == 400
    assert json.load(open(os.path.join(d, rw.TRANSCRIPT_FILE))) == CHECKPOINT


def test_a_failed_remote_run_keeps_the_prepared_transcript_for_the_retry(api, monkeypatch):
    m = api
    job_id, d = _queued(m, enqueue=False)
    json.dump(CHECKPOINT, open(os.path.join(d, rw.TRANSCRIPT_FILE), "w"))   # --prepare-only left it
    seen = {}

    def worker_does(_claim):
        seen["size"] = rw.read(d)["transcript_size"]
        rw.mark_done(d, 1)                   # the worker's run failed
    _run_remote_with(m, monkeypatch, d, job_id, worker_does)
    assert seen["size"] > 0
    assert os.path.exists(os.path.join(d, rw.TRANSCRIPT_FILE))


# --- end to end: the real worker.py against the real endpoints -----------------

STUB_MAIN = r'''
import json, os, sys, time
a = sys.argv
src, out = a[a.index("-i") + 1], a[a.index("-o") + 1]
assert open(src, "rb").read() == b"source-bytes", "source not fetched whole"
assert "--format" in a and "--keep-original" not in a and "-u" not in a[2:]
os.makedirs(out, exist_ok=True)
json.dump({"shorts": [{"title": "a"}, {"title": "b"}]},
          open(os.path.join(out, "V_metadata.json"), "w"))
open(os.path.join(out, "V_clip_1.mp4"), "wb").write(b"1" * 70000)
print("CLIP_READY 0 V_clip_1.mp4", flush=True)
time.sleep(0.1)
open(os.path.join(out, "V_clip_2.mp4"), "wb").write(b"2" * 10)
open(os.path.join(out, ".marked"), "w").write("1")
print("CLIP_READY 1 V_clip_2.mp4", flush=True)
ck = os.path.join(out, ".transcript_checkpoint.json")
print("TRANSCRIPT %s" % (json.load(open(ck))["transcript"]["segments"][0]["text"]
                         if os.path.exists(ck) else None), flush=True)
print("SEEN watermark=%s proxy=%s key=%s" % (
    os.environ.get("WATERMARK"), os.environ.get("PROXY_URL"),
    os.environ.get("GEMINI_API_KEY")), flush=True)
'''


def test_end_to_end_with_the_real_worker(api, monkeypatch, tmp_path):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    import socket
    import subprocess
    import sys
    import threading
    m = api
    m._admitting.add("someone-waiting-for-the-gpu")
    job_id, d = _queued(m)
    m.jobs[job_id]["cmd"] += ["--format", "square"]

    async def prepare(jid, cmd, env, tick=None):
        with open(os.path.join(d, "V.mp4"), "wb") as f:
            f.write(b"source-bytes")
        m._handle_job_line(jid, f"SOURCE_READY {os.path.join(d, 'V.mp4')}")
        with open(os.path.join(d, rw.TRANSCRIPT_FILE), "w") as f:
            json.dump(CHECKPOINT, f)
        return 0
    monkeypatch.setattr(m, "_run_main", prepare)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(m.app, host="127.0.0.1", port=port,
                                           lifespan="off", log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    host = tmp_path / "workerhost"
    host.mkdir()
    (host / "main.py").write_text(STUB_MAIN)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, WORKER_API_URL=f"http://127.0.0.1:{port}", WORKER_TOKEN=TOKEN,
               WORKER_ALLOW_HTTP="1", WORKER_SLOTS="1", WORKER_POLL_SECONDS="0.05",
               WORKER_READY_POLL_SECONDS="0.05", WORKER_WINDOW_POLL_SECONDS="0.05",
               GEMINI_API_KEY="the-workers-own-key", JOB_NICE="0")
    worker = subprocess.Popen([sys.executable, os.path.join(repo, "worker.py")],
                              cwd=str(host), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 40
        job = m.jobs[job_id]
        while time.time() < deadline and (job["status"] != "completed" or job_id in m._running_jobs):
            time.sleep(0.02)
    finally:
        worker.terminate()
        out = worker.communicate(timeout=30)[0].decode("utf-8", "replace")
        server.should_exit = True
    assert job["status"] == "completed", out + "\n" + "\n".join(map(str, job["logs"]))
    assert [c["video_url"].rsplit("/", 1)[1] for c in job["result"]["clips"]] == [
        "V_clip_1.mp4", "V_clip_2.mp4"]
    assert open(os.path.join(d, "V_clip_1.mp4"), "rb").read() == b"1" * 70000
    assert open(os.path.join(d, ".marked")).read() == "1"   # written by the API, not sent
    # The job's option reached the worker; the API's proxy and model key did not.
    assert "SEEN watermark=1 proxy=None key=the-workers-own-key" in job["logs"]
    # The transcript this host prepared reached the worker's main.py, and
    # once the job is done nothing of it stays here.
    assert "TRANSCRIPT hola" in job["logs"]
    assert not os.path.exists(os.path.join(d, rw.TRANSCRIPT_FILE))
    assert not m._remote_jobs and job_id not in m._running_jobs
    assert m.concurrency_semaphore._value == 2
    assert not rw.is_remote(d)
    assert os.listdir(str(host / "output")) == []          # the worker kept nothing


def test_worker_lines_cannot_set_this_hosts_markers(api):
    m = api
    job_id, d = _queued(m, enqueue=False)
    for line in ("SOURCE_READY /etc/passwd", "PROXY_BYTES=999999999", "PROXY_ROUTE=paid",
                 "CLIP_READY 0 ../other/x.mp4", "CLIP_READY 1 .owner", "CLIP_READY 2 V_clip_3.mp4"):
        m._handle_job_line(job_id, line, remote=True)
    job = m.jobs[job_id]
    assert "remote_source" not in job and "proxy_bytes" not in job and "proxy_route" not in job
    assert job["ready_files"] == {2: "V_clip_3.mp4"}
    assert job["logs"] == []


# --- a worker that fetches the link itself -----------------------------------
#
# A worker with video-site accounts of its own says so in its claim and is
# given the link instead of the source: this host then neither downloads nor
# sends it. No credential crosses for it (the accounts are the ones its
# operator set on that machine), and a link it cannot fetch comes back here
# without counting against the worker.

LINK = "https://www.youtube.com/watch?v=abcdefghijk"
URL_CMD = ["python", "-u", "main.py", "-u", LINK, "--keep-original", "-o", "output/x"]


# --- what crosses the wire --------------------------------------------------

@pytest.mark.parametrize("url", [
    LINK, "https://youtu.be/abcdefghijk", "https://m.youtube.com/watch?v=abcdefghijk&t=3"])
def test_links_a_worker_may_fetch(url):
    assert rw.safe_link(url) == url


@pytest.mark.parametrize("url", [
    "http://www.youtube.com/watch?v=x",                  # not https
    "https://www.twitch.tv/videos/1",                    # not on the closed list
    "https://youtube.com.evil.example/watch?v=x",
    "https://evil.example/?u=youtube.com",
    "https://user:pw@www.youtube.com/watch?v=x",
    "https://www.youtube.com:8443/watch?v=x",
    "https://www.youtube.com/watch?v=x y",
    "https://www.youtube.com/watch?v=x\n--exec",
    "file:///etc/passwd", "", None, 7, "https://www.youtube.com/" + "a" * 2100])
def test_links_a_worker_is_never_sent(url):
    assert rw.safe_link(url) is None


def test_only_a_link_job_has_a_link():
    assert rw.link_of(URL_CMD) == LINK
    assert rw.link_of(["python", "-u", "main.py", "-i", "uploads/v.mp4", "-o", "output/x"]) is None
    assert rw.link_of(["python", "-u", "main.py", "-u", "https://www.twitch.tv/videos/1",
                       "-o", "output/x"]) is None
    # A command the worker cannot repeat has no link either.
    assert rw.link_of(URL_CMD + ["--skip-analysis"]) is None


def test_where_the_stretch_starts_travels_only_with_a_link():
    env = {"SOURCE_START_SECONDS": "120", "MAX_SOURCE_MINUTES": "20", "PROXY_URL": "p",
           "YOUTUBE_COOKIES": "c", "STATIC_PROXY_URLS": "s"}
    assert rw.job_options(env, {}) == {"MAX_SOURCE_MINUTES": "20"}
    assert rw.job_options(env, {}, link=True) == {
        "MAX_SOURCE_MINUTES": "20", "SOURCE_START_SECONDS": "120"}
    assert not rw.allowed_option("SOURCE_START_SECONDS", "120")
    assert rw.allowed_option("SOURCE_START_SECONDS", "120", link=True)
    assert not rw.allowed_option("YOUTUBE_COOKIES", "c", link=True)


def test_the_claim_keeps_that_the_worker_downloads(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w1")
    assert rw.downloads(d) is False
    rw.begin(d, "gpu", source_only=True, downloads=True)
    assert rw.downloads(d) is True and rw.source_only(d) is True
    assert rw.set_ready_link(d, "https://evil.example/v", [], {}) is False
    assert rw.read(d)["state"] == rw.PREPARING
    assert rw.set_ready_link(d, LINK, ["--format", "vertical"], {"WATERMARK": "1"})
    data = rw.read(d)
    assert (data["state"], data["link"], data["source"], data["source_size"]) == (
        rw.READY, LINK, "", 0)
    assert data["args"] == ["--format", "vertical"] and data["env"] == {"WATERMARK": "1"}


def test_a_link_that_could_not_be_fetched_is_no_failure_of_the_worker(tmp_path):
    d = str(tmp_path)
    rw.begin(d, "w1", downloads=True)
    rw.mark_done(d, 1)
    assert rw.read_stopping(d) is False
    rw.mark_done(d, 1, no_source=True)
    assert rw.read_done(d) == 1 and rw.read_stopping(d) is True


# --- the worker ---------------------------------------------------------------

def test_the_worker_says_it_downloads_only_when_told_to(monkeypatch):
    worker = pytest.importorskip("worker")
    monkeypatch.setattr(worker, "NAME", "w1")
    monkeypatch.setattr(worker, "SOURCE_ONLY", True)
    monkeypatch.setattr(worker, "DOWNLOADS", False)
    assert worker.claim_body() == {"worker": "w1", "hook_recipes": True, "light_windows": True, "source_only": True}
    monkeypatch.setattr(worker, "DOWNLOADS", True)
    assert worker.claim_body() == {"worker": "w1", "hook_recipes": True, "light_windows": True, "source_only": True,
                                   "downloads": True}


@pytest.fixture
def links(monkeypatch, tmp_path):
    """A worker told to fetch links, with its counters empty."""
    from collections import deque
    worker = pytest.importorskip("worker")
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    for name in ["YOUTUBE_COOKIES"] + [f"YOUTUBE_COOKIES_{n}" for n in range(2, 10)]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(worker, "NAME", "w1")
    monkeypatch.setattr(worker, "SOURCE_ONLY", False)
    monkeypatch.setattr(worker, "DOWNLOADS", True)
    monkeypatch.setattr(worker, "DOWNLOAD_SLOTS", 2)
    monkeypatch.setattr(worker, "DOWNLOAD_STRIKES", 2)
    monkeypatch.setattr(worker, "DOWNLOAD_PAUSE", 900.0)
    monkeypatch.setattr(worker, "_fetching", set())
    monkeypatch.setattr(worker, "_links", {"recent": deque(maxlen=4), "until": 0.0})
    monkeypatch.setattr(worker, "log", lambda msg: None)
    return worker


def test_the_worker_fetches_only_so_many_links_at_once(links):
    worker = links
    asks = lambda: "downloads" in worker.claim_body()
    assert asks()
    worker.link_claimed("a")
    assert asks()
    worker.link_claimed("b")
    assert not asks()                           # two fetching: the next job is sent its source
    worker.link_settled("a", True)              # a's source is on disk, it renders now
    assert asks()
    worker.link_claimed("c")
    assert not asks()
    worker.link_settled("b")                    # never a link: the API host had the source
    assert asks()
    worker.link_settled("b")                    # settling twice changes nothing
    worker.link_settled("c", True)
    worker.link_settled("c")
    assert worker._fetching == set() and list(worker._links["recent"]) == [True, True]


def test_a_job_the_api_host_prepares_holds_no_fetch(links, monkeypatch):
    """The worker offered to fetch, but the API host sends the source after
    all (it had a copy): the offer is free again while that job waits."""
    worker = links
    job_id = "0b0e6d4c-4f6e-4d51-9a55-0d3a2f6b7c11"
    monkeypatch.setattr(worker, "LINK_GRACE", 0.0)
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    seen = []

    class _Reply:
        status_code = 200

        def json(self):
            return {"state": "preparing"}

    def call(method, path, claim=None, **kw):
        seen.append(job_id in worker._fetching)
        if len(seen) == 3:
            raise worker.Gone()
        return _Reply()
    monkeypatch.setattr(worker, "_call", call)
    worker.link_claimed(job_id)
    worker.link_claimed("another")
    assert "downloads" not in worker.claim_body()
    worker.run_job(job_id, "claim")
    assert seen == [True, False, False]         # free after the first answer that is not "ready"
    assert "downloads" in worker.claim_body()
    assert list(worker._links["recent"]) == []  # and it says nothing about its links


def test_links_that_keep_failing_pause_the_asking(links):
    worker = links
    asks = lambda now: worker.asks_for_a_link(now=now)
    worker.link_settled("a", False, now=1000.0)
    worker.link_settled("b", True, now=1000.0)
    worker.link_settled("c", True, now=1000.0)
    assert asks(1000.0)                         # one in three: carries on
    worker.link_settled("d", False, now=1000.0)
    assert not asks(1000.0) and not asks(1899.0)    # two of the last four: it stops asking
    assert asks(1900.0)                         # and starts again with a clean count
    assert list(worker._links["recent"]) == []
    worker.link_settled("e", False, now=2000.0)
    worker.link_settled("f", None, now=2000.0)  # a job that was sent its source says nothing
    assert asks(2000.0)


def test_no_link_is_asked_for_while_every_account_rests(links, monkeypatch):
    import yt_account
    worker = links
    monkeypatch.setenv("YOUTUBE_COOKIES", "one")
    monkeypatch.setenv("YOUTUBE_COOKIES_2", "two")
    monkeypatch.setattr(yt_account, "REST_STRIKES", 1)
    monkeypatch.setattr(yt_account, "REST_SECONDS", 900.0)
    assert worker.asks_for_a_link()
    yt_account.note_account_limited(0)
    assert worker.asks_for_a_link()             # the other one is awake
    yt_account.note_account_limited(1)
    assert not worker.asks_for_a_link()
    # A state it cannot read never stops the worker.
    monkeypatch.setattr(yt_account, "all_resting", lambda: 1 / 0)
    assert worker.asks_for_a_link()


def test_the_workers_own_accounts_stay_its_own(monkeypatch):
    """The cookies main.py uses on the worker are the operator's: nothing the
    API sends can set or replace them."""
    worker = pytest.importorskip("worker")
    monkeypatch.setenv("YOUTUBE_COOKIES", "operator")
    env = worker.job_env({"YOUTUBE_COOKIES": "theirs", "YOUTUBE_COOKIES_2": "theirs",
                          "PROXY_URL": "p", "STATIC_PROXY_URLS": "s",
                          "SOURCE_START_SECONDS": "90"}, link=True)
    assert env["YOUTUBE_COOKIES"] == "operator" and "YOUTUBE_COOKIES_2" not in env
    assert "PROXY_URL" not in env and "STATIC_PROXY_URLS" not in env
    assert env["SOURCE_START_SECONDS"] == "90"
    assert "SOURCE_START_SECONDS" not in worker.job_env({"SOURCE_START_SECONDS": "90"})


# --- inside the API -----------------------------------------------------------

def _link_job(m, **env):
    job_id, d = _queued(m, enqueue=False, cmd=[
        "python", "-u", "main.py", "-u", LINK, "--keep-original", "-o", "output/x"])
    m.jobs[job_id]["env"].update(env)
    m._running_jobs.add(job_id)
    m._remote_jobs.add(job_id)
    return job_id, d


def test_when_the_worker_is_given_the_link(api, monkeypatch):
    m = api
    job_id, d = _link_job(m)
    env = m.jobs[job_id]["env"]
    cmd = m.jobs[job_id]["cmd"]
    monkeypatch.setattr(m.source_cache, "has", lambda url: False)
    rw.begin(d, "w1", source_only=True)
    assert m._worker_link(d, cmd, env) is None               # it did not ask to download
    rw.begin(d, "gpu", source_only=True, downloads=True)
    assert m._worker_link(d, cmd, env) == LINK
    # A whole copy this host already keeps is sent as before: no account's request.
    monkeypatch.setattr(m.source_cache, "has", lambda url: True)
    assert m._worker_link(d, cmd, env) is None
    # ...but a cut is never served from the cache, so the worker fetches it.
    assert m._worker_link(d, cmd, dict(env, MAX_SOURCE_MINUTES="20")) == LINK
    upload = ["python", "-u", "main.py", "-i", "uploads/v.mp4", "-o", "output/x"]
    assert m._worker_link(d, upload, env) is None
    # A job that already ran here (resumed after a deploy) keeps its video: the
    # worker could not send its own copy back over it, so it is sent this one.
    monkeypatch.setattr(m.source_cache, "has", lambda url: False)
    open(os.path.join(d, ".notes.mp4"), "wb").write(b"x")
    open(os.path.join(d, "V_metadata.json"), "w").write("{}")
    assert m._worker_link(d, cmd, env) == LINK                # neither is a video of the job
    open(os.path.join(d, "V.MP4"), "wb").write(b"x")
    assert m._worker_link(d, cmd, env) is None


def _run_link_job(m, monkeypatch, job_id, d, worker_does):
    claim = rw.begin(d, "gpu", source_only=True, downloads=True)
    monkeypatch.setattr(m.source_cache, "has", lambda url: False)
    prepared = []

    async def run_main(job_id, cmd, env, tick=None):
        prepared.append(cmd)
        return 1
    monkeypatch.setattr(m, "_run_main", run_main)
    real_sleep = asyncio.sleep

    async def fast_sleep(_):
        await real_sleep(0)
    monkeypatch.setattr(m.asyncio, "sleep", fast_sleep)
    seen = {}

    async def scenario():
        task = asyncio.ensure_future(m._run_job_remote(job_id, m.jobs[job_id]))
        for _ in range(200):
            await real_sleep(0)
            if (rw.read(d) or {}).get("state") == rw.READY:
                break
        seen.update(rw.read(d) or {})
        worker_does(claim)
        await task
    asyncio.run(scenario())
    return prepared, seen


def test_this_host_downloads_nothing_for_a_worker_that_fetches_the_link(api, monkeypatch):
    m = api
    job_id, d = _link_job(m, SOURCE_START_SECONDS="60", MAX_SOURCE_MINUTES="20")
    prepared, seen = _run_link_job(m, monkeypatch, job_id, d,
                                   lambda claim: rw.mark_done(d, 1, no_source=True))
    assert prepared == []                                    # no --prepare-only run here
    assert seen["state"] == rw.READY and seen["link"] == LINK and seen["source"] == ""
    # The cut travels, the credentials and this host's routes do not.
    assert seen["env"]["SOURCE_START_SECONDS"] == "60" and seen["env"]["MAX_SOURCE_MINUTES"] == "20"
    assert seen["env"]["HOOK_LAZY"] == "0" and "PROXY_URL" not in seen["env"]
    # Free plan: marked before the worker can send anything, link or not.
    assert os.path.exists(os.path.join(d, ".marked"))


def test_a_link_the_worker_cannot_fetch_runs_here_and_does_not_trip_the_breaker(api, monkeypatch):
    m = api
    monkeypatch.setattr(m, "REMOTE_BREAKER_FAILURES", 4)
    m._remote_breaker.update(recent=[], until=0.0)
    for _ in range(4):
        job_id, d = _link_job(m)
        _run_link_job(m, monkeypatch, job_id, d,
                      lambda claim, d=d: rw.mark_done(d, 1, no_source=True))
        job = m.jobs[job_id]
        # Failed as a remote run: the auto-retry runs it on this host.
        assert job["status"] == "failed" and job["remote_failed"]
    assert m._remote_breaker["until"] == 0.0 and m._remote_breaker["recent"] == []
    # A render that fails after the source was fetched still counts.
    for _ in range(4):
        job_id, d = _link_job(m)
        _run_link_job(m, monkeypatch, job_id, d, lambda claim, d=d: rw.mark_done(d, 1))
    assert m._remote_breaker["until"] > time.time()


def test_the_endpoints_carry_the_link_and_the_reason(api, client, monkeypatch):
    m = api
    m._admitting.add("someone-waiting")
    monkeypatch.setattr(m, "run_job_wrapper", lambda jid: None)
    monkeypatch.setattr(m.asyncio, "create_task", lambda coro: None)
    job_id, d = _queued(m, cmd=["python", "-u", "main.py", "-u", LINK, "--keep-original",
                                "-o", "output/x"])
    headers = {"Authorization": f"Bearer {TOKEN}"}
    got = client.post("/internal/worker/claim", headers=headers,
                      json={"worker": "gpu", "source_only": True, "downloads": True}).json()
    assert got["job_id"] == job_id and rw.downloads(d) is True
    headers["X-Worker-Claim"] = got["claim"]
    assert rw.set_ready_link(d, LINK, [], {"WATERMARK": "1"})
    info = client.get(f"/internal/worker/jobs/{job_id}", headers=headers).json()
    assert info["state"] == rw.READY and info["link"] == LINK and not info["source"]
    r = client.post(f"/internal/worker/jobs/{job_id}/done", headers=headers,
                    json={"returncode": 1, "no_source": True})
    assert r.status_code == 200 and rw.read_stopping(d) is True


STUB_MAIN_LINK = r'''
import json, os, sys, time
a = sys.argv
link, out = a[a.index("-u") + 1], a[a.index("-o") + 1]
assert "-i" not in a and "--keep-original" in a and "--format" in a
os.makedirs(out, exist_ok=True)
print("SEEN link=%s cookies=%s start=%s proxy=%s" % (
    link, os.environ.get("YOUTUBE_COOKIES"), os.environ.get("SOURCE_START_SECONDS"),
    os.environ.get("PROXY_URL")), flush=True)
if os.environ.get("STUB_CANNOT_FETCH"):
    print("FATAL ERROR: YOUTUBE DOWNLOAD FAILED (all strategies)", flush=True)
    sys.exit(1)
open(os.path.join(out, "V.mp4"), "wb").write(b"fetched-by-the-worker")
print('PROXY_ROUTE={"winner": "HD", "paid_bytes": 0, "attempts": []}', flush=True)
json.dump({"shorts": [{"title": "a"}], "source_video": "V.mp4"},
          open(os.path.join(out, "V_metadata.json"), "w"))
open(os.path.join(out, "V_clip_1.mp4"), "wb").write(b"1" * 70000)
print("CLIP_READY 0 V_clip_1.mp4", flush=True)
'''


@pytest.mark.parametrize("fetches", [True, False])
def test_end_to_end_with_a_worker_that_fetches_the_link(api, monkeypatch, tmp_path, fetches):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    import socket
    import subprocess
    import sys
    import threading
    m = api
    m._admitting.add("someone-waiting-for-the-gpu")
    monkeypatch.setattr(m.source_cache, "has", lambda url: False)
    job_id, d = _queued(m, cmd=["python", "-u", "main.py", "-u", LINK, "--keep-original",
                                "-o", "output/x", "--format", "square"])
    m.jobs[job_id]["env"]["SOURCE_START_SECONDS"] = "45"
    prepared = []

    async def prepare(jid, cmd, env, tick=None):
        prepared.append(cmd)                # the retry on this host, if it comes to that
        return 1
    monkeypatch.setattr(m, "_run_main", prepare)
    retried = []
    monkeypatch.setattr(m, "_schedule_auto_retry", lambda jid, job: retried.append(jid))

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(m.app, host="127.0.0.1", port=port,
                                           lifespan="off", log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    host = tmp_path / "workerhost"
    host.mkdir()
    (host / "main.py").write_text(STUB_MAIN_LINK)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, WORKER_API_URL=f"http://127.0.0.1:{port}", WORKER_TOKEN=TOKEN,
               WORKER_ALLOW_HTTP="1", WORKER_SLOTS="1", WORKER_POLL_SECONDS="0.05",
               WORKER_READY_POLL_SECONDS="0.05", WORKER_WINDOW_POLL_SECONDS="0.05",
               WORKER_SOURCE_ONLY="1", WORKER_DOWNLOADS="1", JOB_NICE="0",
               GEMINI_API_KEY="the-workers-own-key", YOUTUBE_COOKIES="the-operators-own")
    if not fetches:
        env["STUB_CANNOT_FETCH"] = "1"
    worker = subprocess.Popen([sys.executable, os.path.join(repo, "worker.py")],
                              cwd=str(host), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 40
        job = m.jobs[job_id]
        while time.time() < deadline and (job["status"] not in ("completed", "failed")
                                          or job_id in m._running_jobs):
            time.sleep(0.02)
    finally:
        worker.terminate()
        out = worker.communicate(timeout=30)[0].decode("utf-8", "replace")
        server.should_exit = True
    told = out + "\n" + "\n".join(map(str, job["logs"]))
    assert prepared == [], told                               # this host fetched nothing
    assert not rw.is_remote(d) and not m._remote_jobs
    assert os.listdir(str(host / "output")) == []            # the worker kept nothing
    if fetches:
        assert job["status"] == "completed", told
        # The worker's own account, the stretch's start, and none of this host's routes.
        assert f"SEEN link={LINK} cookies=the-operators-own start=45 proxy=None" in job["logs"]
        # What it fetched is here for the editor, next to the clip.
        assert open(os.path.join(d, "V.mp4"), "rb").read() == b"fetched-by-the-worker"
        assert open(os.path.join(d, "V_clip_1.mp4"), "rb").read() == b"1" * 70000
        assert m._remote_breaker["recent"] == [True]
    else:
        # Handed back: it runs here next, and says nothing about the worker.
        assert job["status"] == "failed" and job["remote_failed"], told
        assert "the source could not be fetched here" in out
        assert not os.path.exists(os.path.join(d, "V.mp4"))
        assert m._remote_breaker["recent"] == [] and m._remote_breaker["until"] == 0.0


# --- hook recipes instead of the hooked-only picture ---------------------------

PNG = b"\x89PNG\r\n\x1a\n" + b"rest of the image"
HOOKED = "hooked_17_V_clip_1.mp4"


def _recipe(d, data, png=PNG, name=HOOKED):
    raw = json.dumps(data).encode()
    _put(d, f"hookrecipe_{name}.png", 0, png, size=len(png))
    _put(d, f"hookrecipe_{name}.json", 0, raw, size=len(raw))


def test_a_recipe_from_a_worker_that_sends_them_is_adopted_as_data(tmp_path):
    import hooks
    d = str(tmp_path)
    rw.begin(d, "w", hook_recipes=True)
    _recipe(d, {"source": "V_clip_1.mp4", "x": 69, "y": 1085.0, "duration": 5, "extra": "$(rm)"})
    json_path, png_path = hooks.recipe_paths(d, HOOKED)
    assert json.load(open(json_path)) == {"source": "V_clip_1.mp4", "x": 69, "y": 1085,
                                          "duration": 5.0}
    assert open(png_path, "rb").read() == PNG
    assert not [n for n in os.listdir(d) if n.startswith(rw.RECIPE_UPLOAD_PREFIX)]
    assert hooks.has_recipe(d, HOOKED)


@pytest.mark.parametrize("data", [
    {"source": "../V_clip_1.mp4", "x": 1, "y": 1, "duration": 5},
    {"source": ".owner", "x": 1, "y": 1, "duration": 5},
    {"source": "V_clip_1.mp4", "x": "1;drawtext", "y": 1, "duration": 5},
    {"source": "V_clip_1.mp4", "x": True, "y": 1, "duration": 5},
    {"source": "V_clip_1.mp4", "x": 1.5, "y": 1, "duration": 5},
    {"source": "V_clip_1.mp4", "x": 1, "y": 99999, "duration": 5},
    {"source": "V_clip_1.mp4", "x": 1, "y": 1, "duration": "5"},
    {"source": "V_clip_1.mp4", "x": 1, "y": 1, "duration": -1},
    [1, 2],
])
def test_a_recipe_that_does_not_check_out_is_dropped(tmp_path, data):
    import hooks
    d = str(tmp_path)
    rw.begin(d, "w", hook_recipes=True)
    _recipe(d, data)
    assert not os.path.exists(hooks.recipe_paths(d, HOOKED)[0])
    assert not [n for n in os.listdir(d) if n.startswith(rw.RECIPE_UPLOAD_PREFIX)]


def test_no_recipe_for_another_file_or_from_a_worker_that_did_not_say(tmp_path):
    import hooks
    d = str(tmp_path)
    rw.begin(d, "w", hook_recipes=True)
    _recipe(d, {"source": "V_clip_1.mp4", "x": 1, "y": 1, "duration": 5}, name="V_metadata.json.mp4")
    _recipe(d, {"source": "V_clip_1.mp4", "x": 1, "y": 1, "duration": 5}, png=b"GIF89a")
    assert not os.path.exists(hooks.recipe_paths(d, HOOKED)[1])
    e = str(tmp_path / "old")
    os.makedirs(e)
    rw.begin(e, "w")
    _recipe(e, {"source": "V_clip_1.mp4", "x": 1, "y": 1, "duration": 5})
    assert os.listdir(e) and not any(n.startswith((".hookrecipe_", rw.RECIPE_UPLOAD_PREFIX))
                                     for n in os.listdir(e))


def test_the_worker_sends_its_recipes_under_plain_names(tmp_path, monkeypatch):
    import worker
    d = str(tmp_path)
    sent = []
    monkeypatch.setattr(worker, "upload_file", lambda job, claim, out, rel: sent.append(rel) or True)
    for name, data in ((f".hookrecipe_{HOOKED}.png", PNG), (f".hookrecipe_{HOOKED}.json", b"{}"),
                       (".hookrecipe_hooked_2_V_clip_2.mp4.png", PNG),   # its JSON is not there yet
                       ("V_clip_1.mp4", b"v")):
        with open(os.path.join(d, name), "wb") as f:
            f.write(data)
    up = worker.Uploader("job", "claim", d, skip=[])
    up.publish_recipes()
    assert sent == [f"hookrecipe_{HOOKED}.png", f"hookrecipe_{HOOKED}.json"]
    assert os.path.exists(os.path.join(d, ".hookrecipe_hooked_2_V_clip_2.mp4.png"))
    assert worker.claim_body()["hook_recipes"] is True


# --- light-source jobs (light_source.py) ------------------------------------------

def test_the_light_option_travels_and_the_url_is_read_back():
    assert rw.allowed_option("LIGHT_SOURCE", "1")
    assert rw.source_url(["python", "-u", "main.py", "-u", "https://youtu.be/x", "-o", "d"]) \
        == "https://youtu.be/x"
    assert rw.source_url(["python", "-u", "main.py", "-i", "a.mp4"]) is None


def _light_ready(m, d):
    import light_source
    src = os.path.join(d, "V.mp4")
    open(src, "wb").write(b"light-copy")
    open(os.path.join(d, light_source.HANDLE_FILE), "w").write("{}")
    rw.set_ready(d, src, [], {"WATERMARK": "1", "LIGHT_SOURCE": "1"})
    return src


def test_windows_are_asked_for_fetched_here_and_served(api, client, monkeypatch):
    import light_source
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    url = f"/internal/worker/jobs/{job_id}/windows"
    assert client.post(url, headers=h, json={"spans": [[1, 2]]}).status_code == 404  # not ready
    _light_ready(api, d)
    for bad in ([], [[5, 1]], [["a", 2]], [[0, 1]] * 61, "x", [[True, 2]]):
        assert client.post(url, headers=h, json={"spans": bad}).status_code == 400
    started = []

    async def fake_fetch(jid, job_dir):
        started.append(jid)
        win = os.path.join(job_dir, light_source.WINDOW_PREFIX + "0.mp4")
        open(win, "wb").write(b"window-bytes")
        light_source.write_plan(job_dir, os.path.join(job_dir, "V.mp4"),
                                [{"file": win, "start": 10.0, "end": 40.0}])
        api._set_window_fetch_state(job_dir, "ready")
    monkeypatch.setattr(api, "_fetch_windows_for_worker", fake_fetch)
    assert client.post(url, headers=h, json={"spans": [[12, 38]]}).json() == {"state": "running"}
    assert light_source.read_want(d) == [(12.0, 38.0)]
    assert started == [job_id]
    body = client.get(url, headers=h).json()
    assert body["state"] == "ready" and body["source"] == "V.mp4"
    assert body["windows"] == [{"file": light_source.WINDOW_PREFIX + "0.mp4", "start": 10.0,
                                "end": 40.0, "size": len(b"window-bytes")}]
    got = client.get(f"{url}/{light_source.WINDOW_PREFIX}0.mp4", headers=h)
    assert got.status_code == 200 and got.content == b"window-bytes"
    # Asked again: fetched once.
    assert client.post(url, headers=h, json={"spans": [[12, 38]]}).json() == {"state": "ready"}
    assert started == [job_id]
    # Nothing but the plan's windows is served from the job directory.
    for name in ("V.mp4", light_source.HANDLE_FILE, light_source.PLAN_FILE, "..%2F..%2Fx"):
        assert client.get(f"{url}/{name}", headers=h).status_code == 404


def test_a_link_job_or_one_without_a_light_copy_asks_for_nothing(api, client):
    job_id, d = _queued(api, enqueue=False)
    claim = rw.begin(d, "w1")
    h = dict(AUTH, **{"X-Worker-Claim": claim})
    rw.set_ready(d, os.path.join(d, "V.mp4") if open(os.path.join(d, "V.mp4"), "wb").write(b"x")
                 else None, [], {})
    url = f"/internal/worker/jobs/{job_id}/windows"
    assert client.post(url, headers=h, json={"spans": [[1, 2]]}).status_code == 404
    assert client.get(url, headers=h).json() == {"state": "none"}


def test_the_worker_brings_the_windows_in_or_says_it_could_not(tmp_path, monkeypatch):
    import light_source
    worker = pytest.importorskip("worker")
    calls = []

    class R:
        def __init__(self, code, body=None, content=b""):
            self.status_code, self._body, self._content = code, body, content

        def json(self):
            return self._body

        def iter_content(self, n):
            yield self._content

    def fake_call(method, path, claim=None, tries=5, **kw):
        calls.append((method, path))
        if method == "POST":
            return R(200, {"state": "running"})
        if path.endswith("/windows"):
            return R(200, {"state": "ready", "source": "V.mp4", "windows": [
                {"file": light_source.WINDOW_PREFIX + "0.mp4", "start": 10.0, "end": 40.0,
                 "size": 5}]})
        return R(200, content=b"12345")
    monkeypatch.setattr(worker, "_call", fake_call)
    worker.fetch_windows("j", "c", str(tmp_path), [[12.0, 38.0]])
    plan = light_source.read_plan(str(tmp_path))
    assert plan and plan["windows"].locate(12, 38)[1] == 10.0
    assert (tmp_path / (light_source.WINDOW_PREFIX + "0.mp4")).read_bytes() == b"12345"
    assert not (tmp_path / light_source.FAILED_FILE).exists()

    other = tmp_path / "other"
    other.mkdir()

    def bad_name(method, path, claim=None, tries=5, **kw):
        if method == "POST":
            return R(200, {"state": "running"})
        return R(200, {"state": "ready", "windows": [{"file": "../escape.mp4", "start": 0,
                                                       "end": 1, "size": 5}]})
    monkeypatch.setattr(worker, "_call", bad_name)
    worker.fetch_windows("j", "c", str(other), [[0.0, 1.0]])
    assert (other / light_source.FAILED_FILE).exists() and light_source.read_plan(str(other)) is None
    assert not (tmp_path / "escape.mp4").exists()


STUB_LIGHT_MAIN = r'''
import json, os, sys, time
a = sys.argv
src, out = a[a.index("-i") + 1], a[a.index("-o") + 1]
assert open(src, "rb").read() == b"light-copy", "light copy not fetched whole"
assert os.environ.get("LIGHT_SOURCE") == "1", "not told it is a light job"
os.makedirs(out, exist_ok=True)
print("LIGHT_WINDOWS_WANTED [[12.0, 38.0]]", flush=True)
plan = os.path.join(out, ".light.json")
deadline = time.time() + 20
while not os.path.exists(plan) and time.time() < deadline:
    time.sleep(0.02)
w = json.load(open(plan))["windows"][0]
print("WINDOW %s %s %s" % (w["start"], w["end"],
                           open(os.path.join(out, w["file"]), "rb").read().decode()), flush=True)
json.dump({"shorts": [{"title": "a"}]}, open(os.path.join(out, "V_metadata.json"), "w"))
open(os.path.join(out, "V_clip_1.mp4"), "wb").write(b"1" * 70000)
print("CLIP_READY 0 V_clip_1.mp4", flush=True)
'''


def test_end_to_end_a_light_job_on_the_real_worker(api, monkeypatch, tmp_path):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("requests")
    import socket
    import subprocess
    import sys
    import threading
    import light_source
    m = api
    m._admitting.add("someone-waiting-for-the-gpu")
    job_id, d = _queued(m)
    fetched = []

    async def fake_main(jid, cmd, env, tick=None):
        if "--fetch-windows" in cmd:
            fetched.append((rw.source_url(cmd), light_source.read_want(d)))
            win = os.path.join(d, light_source.WINDOW_PREFIX + "0.mp4")
            open(win, "wb").write(b"window-bytes")
            light_source.write_plan(d, os.path.join(d, "V.mp4"),
                                    [{"file": win, "start": 10.0, "end": 40.0}])
            return 0
        open(os.path.join(d, "V.mp4"), "wb").write(b"light-copy")
        open(os.path.join(d, light_source.HANDLE_FILE), "w").write("{}")
        m._handle_job_line(jid, f"SOURCE_READY {os.path.join(d, 'V.mp4')}")
        return 0
    monkeypatch.setattr(m, "_run_main", fake_main)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(m.app, host="127.0.0.1", port=port,
                                           lifespan="off", log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    host = tmp_path / "workerhost"
    host.mkdir()
    (host / "main.py").write_text(STUB_LIGHT_MAIN)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, WORKER_API_URL=f"http://127.0.0.1:{port}", WORKER_TOKEN=TOKEN,
               WORKER_ALLOW_HTTP="1", WORKER_SLOTS="1", WORKER_POLL_SECONDS="0.05",
               WORKER_READY_POLL_SECONDS="0.05", WORKER_WINDOW_POLL_SECONDS="0.05",
               GEMINI_API_KEY="the-workers-own-key", JOB_NICE="0")
    worker = subprocess.Popen([sys.executable, os.path.join(repo, "worker.py")],
                              cwd=str(host), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 40
        job = m.jobs[job_id]
        while time.time() < deadline and (job["status"] != "completed" or job_id in m._running_jobs):
            time.sleep(0.02)
    finally:
        worker.terminate()
        out = worker.communicate(timeout=30)[0].decode("utf-8", "replace")
        server.should_exit = True
    assert job["status"] == "completed", out + "\n" + "\n".join(map(str, job["logs"]))
    # The worker asked for the clip's window; this host fetched it once, for
    # the job's own link, and the worker cut from the very bytes it was sent.
    assert fetched == [("https://youtu.be/x", [(12.0, 38.0)])]
    assert "WINDOW 10.0 40.0 window-bytes" in job["logs"]
    assert open(os.path.join(d, "V_clip_1.mp4"), "rb").read() == b"1" * 70000
    assert os.listdir(str(host / "output")) == []          # the worker kept nothing
