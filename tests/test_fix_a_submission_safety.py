"""Submission safety (audit A-01, A-03, A-04, A-05, A-06, A-08, A-10).

A-01: /api/process refuses an oversize body as it streams, and on cloud a
caller without a plan before any of the body is read.
A-03: a job stopped by LOCAL_MAX_SECONDS is final, not auto-retried.
A-04: the retry clean-up keeps a source whose title contains "clip".
A-05: a submission's failures leave no job dir and no 500; one upload slot
serves one submission.
A-06: max_minutes=nan is a 400.
A-08: a cloud webhook's error is the user's view of the log.
A-10: the scrubber hides passwords with "/" or "@" in them.
"""
import asyncio
import os

import httpx
import pytest
from fastapi import HTTPException

app = pytest.importorskip("app")


def _post(path, **kwargs):
    async def run():
        transport = httpx.ASGITransport(app=app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, **kwargs)
    return asyncio.run(run())


@pytest.fixture()
def dirs(tmp_path, monkeypatch):
    out, up = tmp_path / "output", tmp_path / "uploads"
    out.mkdir()
    up.mkdir()
    monkeypatch.setattr(app, "OUTPUT_DIR", str(out))
    monkeypatch.setattr(app, "UPLOAD_DIR", str(up))
    monkeypatch.setattr(app, "jobs", {})
    monkeypatch.setattr(app, "job_queue", asyncio.PriorityQueue())
    monkeypatch.setattr(app, "_require_free_disk", lambda: None)
    return out, up


# --- A-01 ---------------------------------------------------------------
def test_streamed_body_past_the_cap_is_a_413_and_reads_no_further(dirs, monkeypatch):
    monkeypatch.setattr(app, "PROCESS_BODY_MAX_BYTES", 64 * 1024)
    sent = []

    boundary = "b0undary"

    async def body():
        yield (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
               f"filename=\"v.mp4\"\r\nContent-Type: video/mp4\r\n\r\n").encode()
        for _ in range(64):  # 4 MiB offered, chunked (no Content-Length)
            sent.append(1)
            yield b"x" * 65536
        yield f"\r\n--{boundary}--\r\n".encode()

    response = _post("/api/process", content=body(),
                     headers={"content-type": f"multipart/form-data; boundary={boundary}",
                              "X-Gemini-Key": "k"})
    assert response.status_code == 413
    assert len(sent) < 64, "the guard must stop reading past the cap"
    out, up = dirs
    assert os.listdir(out) == [] and os.listdir(up) == []


def test_declared_oversize_body_is_refused_before_reading(dirs, monkeypatch):
    monkeypatch.setattr(app, "PROCESS_BODY_MAX_BYTES", 1024)
    response = _post("/api/process", content=b"x" * 4096,
                     headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 413
    assert "File too large" in response.json()["detail"]


def test_cloud_caller_without_a_plan_is_refused_from_the_headers(dirs, monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", True)

    async def no_key(request):
        return None
    monkeypatch.setattr(app, "resolve_gemini", no_key)
    monkeypatch.setattr(app, "gemini_missing_error", lambda: HTTPException(
        status_code=402, detail={"error": "no_plan", "message": "needs a plan"}))
    read = []

    async def body():
        read.append(1)
        yield b"--x\r\n"

    response = _post("/api/process", content=body(),
                     headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 402
    assert response.json()["detail"]["error"] == "no_plan"
    assert read == [], "no byte of the body is read for a caller the endpoint refuses"


def test_small_valid_upload_still_reaches_the_endpoint(dirs, monkeypatch):
    """The guard leaves ordinary submissions alone: a small upload goes on to
    the endpoint's own checks (here the missing acknowledgement)."""
    response = _post("/api/process", files={"file": ("clip.mp4", b"\x00" * 100, "video/mp4")},
                     data={"acknowledged": "false"}, headers={"X-Gemini-Key": "k"})
    assert response.status_code not in (413, 402, 500)


# --- A-03 ---------------------------------------------------------------
def test_time_limit_kill_is_not_auto_retried():
    job = {"status": "failed", "cmd": ["python", "main.py"], "timed_out": True,
           "logs": ["Process failed with exit code -9", "killed"]}
    assert app._should_auto_retry(job) is False
    job.pop("timed_out")
    assert app._should_auto_retry(job) is True  # a system kill is still transient


@pytest.mark.parametrize("seconds,words", [(7200, "2 h"), (1800, "30 min"), (5400, "1.5 h"), (45, "45 s")])
def test_time_limit_reads_in_human_units(seconds, words):
    assert app._duration_words(seconds) == words


# --- A-04 ---------------------------------------------------------------
def test_retry_keeps_a_source_named_like_a_clip(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    for name in ("My_funny_clip_compilation.mp4", "My_funny_clip_compilation_transcript.json",
                 "My_funny_clip_compilation_clip_1.mp4", "subtitled_My_funny_clip_compilation_clip_1.mp4",
                 "My_funny_clip_compilation_metadata.json", ".owner", "temp_x.mp4"):
        (job / name).write_bytes(b"x")
    app._clean_for_retry(str(job))
    assert sorted(os.listdir(job)) == [".owner", "My_funny_clip_compilation.mp4",
                                       "My_funny_clip_compilation_transcript.json"]


def test_retry_keeps_a_source_titled_with_a_clip_number(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    for name in ("Best_clip_2.mp4", "Best_clip_2_clip_1.mp4", "wm_Best_clip_2_clip_1.mp4"):
        (job / name).write_bytes(b"x")
    app._clean_for_retry(str(job))
    assert os.listdir(job) == ["Best_clip_2.mp4"]


# --- A-05 ---------------------------------------------------------------
def test_control_characters_in_the_file_name_are_a_400_and_leave_nothing(dirs):
    # Built by hand: httpx percent-escapes control characters in file names.
    body = (b"--x\r\nContent-Disposition: form-data; name=\"acknowledged\"\r\n\r\ntrue\r\n"
            b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\x01b.mp4\"\r\n"
            b"Content-Type: video/mp4\r\n\r\n" + b"\x00" * 10 + b"\r\n--x--\r\n")
    response = _post("/api/process", content=body,
                     headers={"content-type": "multipart/form-data; boundary=x", "X-Gemini-Key": "k"})
    assert response.status_code == 400, response.text
    out, up = dirs
    assert os.listdir(out) == [] and os.listdir(up) == []


def test_a_claimed_upload_slot_is_refused_and_released_on_refusal(dirs, tmp_path):
    out, up = dirs
    source = up / "pending_slot.mp4"
    source.write_bytes(b"x")
    slot = {"path": str(source), "complete": True, "filename": "v.mp4"}
    app.pending_uploads["slot1"] = slot
    try:
        assert app._take_pending_upload("slot1", None) is slot
        slot["claimed_by"] = "job-a"
        with pytest.raises(HTTPException) as refused:
            app._take_pending_upload("slot1", None)
        assert refused.value.status_code == 409
        app._release_upload_claim(slot, "job-b")  # not its claim: kept
        assert slot["claimed_by"] == "job-a"
        app._release_upload_claim(slot, "job-a")
        assert app._take_pending_upload("slot1", None) is slot
    finally:
        app.pending_uploads.pop("slot1", None)


# --- A-06 ---------------------------------------------------------------
@pytest.mark.parametrize("value", ["nan", "inf", "-3", "abc", True, float("nan")])
def test_bad_max_minutes_is_a_400(value):
    with pytest.raises(HTTPException) as refused:
        app._parse_max_minutes(value)
    assert refused.value.status_code == 400


@pytest.mark.parametrize("value,expected", [(None, None), ("", None), ("0", None), (0, None),
                                            ("12", 12.0), (7.5, 7.5)])
def test_valid_max_minutes(value, expected):
    assert app._parse_max_minutes(value) == expected


def test_planner_ignores_non_finite_cuts():
    assert app.plan_partial_minutes(40, 30.0, float("nan")) == (40, None)
    assert app.plan_partial_minutes(40, float("nan"), 20) == (40, None)


# --- A-08 ---------------------------------------------------------------
def test_cloud_webhook_error_is_the_users_view(monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    monkeypatch.setattr(app, "DEBUG_LOGS", False)
    logs = ["Download attempt 1 via residential proxy http://u:p@proxy.example:8080 failed",
            "❌ Error: /app/output/x/source.mp4 yt-dlp extractor broke"]
    text = app._webhook_error_text(logs)
    assert "proxy" not in text.lower() and "/app/output" not in text and "u:p@" not in text
    assert text


def test_self_host_webhook_error_keeps_the_error_lines_scrubbed(monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    text = app._webhook_error_text(["❌ Error: route http://user:pa/ss@proxy.example:8080 refused"])
    assert "Error" in text and "pa/ss" not in text


# --- A-10 ---------------------------------------------------------------
@pytest.mark.parametrize("line,secret", [
    ("via http://user:pa/ss@proxy.example:8080/x", "pa/ss"),
    ("via http://user:p@ss@proxy.example:8080", "p@ss"),
    ("socks5://a:b0b@[::1]:9", "b0b"),
])
def test_scrubber_hides_awkward_passwords(line, secret):
    assert secret not in app._scrub_secrets(line)
    assert "***:***@" in app._scrub_secrets(line)


@pytest.mark.parametrize("line", ["https://www.youtube.com/@channel", "https://host:443/@chan",
                                  "https://www.youtube.com/watch?v=x&t=1"])
def test_scrubber_leaves_ordinary_urls(line):
    assert app._scrub_secrets(line) == line


# --- G-02: Dub with the key saved under Server providers -------------------
def _translate(headers=None):
    return _post("/api/translate", json={"job_id": "00000000-0000-0000-0000-000000000000",
                                         "clip_index": 0, "target_language": "es"},
                 headers=headers or {})


def test_dub_without_any_key_explains_where_to_add_one(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    response = _translate()
    assert response.status_code == 400
    assert "Server providers" in response.json()["detail"]


def test_dub_uses_the_saved_key_when_the_browser_has_none(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "saved-key")
    assert app._provider_key(None, "ELEVENLABS_API_KEY") == "saved-key"
    assert app._provider_key("  ", "ELEVENLABS_API_KEY") == "saved-key"
    assert app._provider_key("browser-key", "ELEVENLABS_API_KEY") == "browser-key"
    response = _translate()
    assert response.status_code != 400 or "ElevenLabs" not in str(response.json().get("detail"))


def test_cloud_never_falls_back_to_a_server_key(monkeypatch):
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "operator-key")
    assert app._provider_key(None, "ELEVENLABS_API_KEY") is None
