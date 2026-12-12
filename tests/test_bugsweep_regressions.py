"""Regressions for bugs found in the service logs and a code sweep (2026-12)."""
import asyncio
import json
import os

import httpx
import pytest


def _client(app_module):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app_module.app), base_url="http://testserver")


# --------------------------------------------------------------------------- #
# /api/social/user: a refused key was answered 500 with the vendor's raw body
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("vendor_status, vendor_body, expected", [
    (401, {"success": False, "message": "Invalid API key"}, 401),
    (503, {"message": "upstream down"}, 502),
])
def test_social_user_keeps_the_vendor_refusal_out_of_a_500(monkeypatch, vendor_status, vendor_body, expected):
    app_module = pytest.importorskip("app")
    import social_platforms

    def fake_client(timeout):
        return httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(vendor_status, json=vendor_body)))
    monkeypatch.setattr(social_platforms, "upload_post_client", fake_client)

    async def call():
        async with _client(app_module) as c:
            return await c.get("/api/social/user", headers={"X-Upload-Post-Key": "bad"})
    response = asyncio.run(call())
    assert response.status_code == expected
    assert "upstream down" not in response.text and "success" not in response.text


def test_social_user_tolerates_malformed_profiles(monkeypatch):
    app_module = pytest.importorskip("app")
    import social_platforms
    body = {"profiles": ["junk", {"username": "me", "social_accounts": "x"},
                        {"username": "you", "social_accounts": {"tiktok": {"handle": "y"}}}]}
    monkeypatch.setattr(social_platforms, "upload_post_client", lambda timeout: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))))

    async def call():
        async with _client(app_module) as c:
            return await c.get("/api/social/user", headers={"X-Upload-Post-Key": "k"})
    response = asyncio.run(call())
    assert response.status_code == 200
    assert response.json()["profiles"] == [{"username": "me", "connected": []},
                                           {"username": "you", "connected": ["tiktok"]}]


# --------------------------------------------------------------------------- #
# Clip judge: a rate limit that outlives the retries is the model's, not the clip's
# --------------------------------------------------------------------------- #
def test_a_persistent_rate_limit_switches_the_judge_model(tmp_path, monkeypatch):
    hype_judge = pytest.importorskip("hype_judge")

    class RateLimited(Exception):
        code = 429

    def refuse(video, prompt, api_key, model):
        raise RateLimited("429 RESOURCE_EXHAUSTED per minute")
    monkeypatch.setattr(hype_judge, "ask_gemini", refuse)
    proxy = tmp_path / "judge.mp4"
    proxy.write_bytes(b"\x00" * 16)
    cand = {"start": 0.0, "end": 30.0, "signals": {}}
    with pytest.raises(hype_judge.JudgeUnavailable):
        hype_judge.judge(str(proxy), cand, language="en", api_key="k", cache_dir=str(tmp_path / "c"),
                         min_secs=15, max_secs=60, model="m")


def test_a_bad_request_still_skips_only_that_candidate(tmp_path, monkeypatch, capsys):
    hype_judge = pytest.importorskip("hype_judge")

    class BadRequest(Exception):
        code = 400

    monkeypatch.setattr(hype_judge, "ask_gemini",
                        lambda *a: (_ for _ in ()).throw(BadRequest("INVALID_ARGUMENT secret detail")))
    proxy = tmp_path / "judge.mp4"
    proxy.write_bytes(b"\x00" * 16)
    assert hype_judge.judge(str(proxy), {"start": 0.0, "end": 30.0, "signals": {}}, language="en",
                            api_key="k", cache_dir=str(tmp_path / "c"), min_secs=15, max_secs=60,
                            model="m") == (None, None)
    out = capsys.readouterr().out
    assert "HTTP 400" in out and "secret detail" not in out


# --------------------------------------------------------------------------- #
# SaaSShorts: a refused media download was saved as the image / video
# --------------------------------------------------------------------------- #
def _mock_httpx_client(monkeypatch, module, handler):
    real = httpx.Client

    def make(*args, **kwargs):
        kwargs.pop("follow_redirects", None)
        return real(transport=httpx.MockTransport(handler), timeout=kwargs.get("timeout", 5.0))
    monkeypatch.setattr(module.httpx, "Client", make)


def test_media_download_refuses_error_answers_and_leaves_no_file(tmp_path, monkeypatch):
    saasshorts = pytest.importorskip("saasshorts")
    _mock_httpx_client(monkeypatch, saasshorts, lambda r: httpx.Response(403, text="<html>expired</html>"))
    target = tmp_path / "actor.png"
    with pytest.raises(RuntimeError, match="HTTP 403"):
        saasshorts._download_media("https://93.184.215.14/a.png", str(target), 5.0)
    assert not target.exists() and not (tmp_path / "actor.png.part").exists()


def test_media_download_refuses_empty_bodies(tmp_path, monkeypatch):
    saasshorts = pytest.importorskip("saasshorts")
    _mock_httpx_client(monkeypatch, saasshorts, lambda r: httpx.Response(200, content=b""))
    with pytest.raises(RuntimeError, match="empty"):
        saasshorts._download_media("https://93.184.215.14/a.mp4", str(tmp_path / "v.mp4"), 5.0)
    assert not (tmp_path / "v.mp4").exists()


def test_media_download_writes_the_file(tmp_path, monkeypatch):
    saasshorts = pytest.importorskip("saasshorts")
    _mock_httpx_client(monkeypatch, saasshorts, lambda r: httpx.Response(200, content=b"PNGDATA"))
    path = saasshorts._download_media("https://93.184.215.14/a.png", str(tmp_path / "a.png"), 5.0)
    assert open(path, "rb").read() == b"PNGDATA"


def test_media_download_refuses_private_addresses(tmp_path, monkeypatch):
    """The guard itself refuses, before any request: any fetch here (the
    network stubbed so that reaching it fails the test) means the guard was
    bypassed. A bare pytest.raises(Exception) also passed with both guards
    removed, as an unreachable metadata address raises on its own."""
    saasshorts = pytest.importorskip("saasshorts")
    from security_utils import UnsafeURLError
    fetched = []

    def network(request):
        fetched.append(str(request.url))
        return httpx.Response(200, content=b"SECRET")
    _mock_httpx_client(monkeypatch, saasshorts, network)
    with pytest.raises(UnsafeURLError):
        saasshorts._download_media("http://169.254.169.254/latest/meta-data", str(tmp_path / "x"), 5.0)
    assert fetched == []
    assert not (tmp_path / "x").exists()


# --------------------------------------------------------------------------- #
# /api/edit: its own 404 came back as a 500 carrying the server path
# --------------------------------------------------------------------------- #
def test_edit_of_a_missing_file_is_a_404_without_the_path(tmp_path, monkeypatch):
    app_module = pytest.importorskip("app")
    job_id = "edit-missing-file-job"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "t_metadata.json").write_text(json.dumps({"shorts": [{"start": 0, "end": 30}]}))
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setitem(app_module.jobs, job_id, {
        "status": "completed", "logs": [], "user_id": None,
        "result": {"clips": [{"start": 0, "end": 30, "video_url": f"/videos/{job_id}/gone.mp4"}]}})

    async def call():
        async with _client(app_module) as c:
            return await c.post("/api/edit", json={"job_id": job_id, "clip_index": 0},
                                headers={"X-Gemini-Key": "k"})
    response = asyncio.run(call())
    assert response.status_code == 404, response.text
    assert str(tmp_path) not in response.text


# --------------------------------------------------------------------------- #
# The job pipeline reads captions without importing the free-tools router
# --------------------------------------------------------------------------- #
def test_caption_helpers_live_outside_free_tools():
    import caption_tracks
    import highlight_context
    free_tools = pytest.importorskip("free_tools")
    assert free_tools.choose_track is caption_tracks.choose_track
    assert free_tools.parse_json3 is caption_tracks.parse_json3
    source = open(highlight_context.__file__, encoding="utf-8").read()
    assert "free_tools" not in source
    assert caption_tracks.parse_json3({"events": [{"tStartMs": 1000, "dDurationMs": 500,
                                                   "segs": [{"utf8": "hi"}]}]}) == \
        [{"start": 1.0, "dur": 0.5, "text": "hi"}]


# --------------------------------------------------------------------------- #
# The test suite itself never writes the developer's output/ stores
# --------------------------------------------------------------------------- #
def test_suite_stores_are_isolated():
    learning = pytest.importorskip("learning")
    root = os.path.abspath(os.environ["OUTPUT_DIR"])
    assert root != os.path.abspath("output")
    assert os.path.abspath(str(learning.directory())).startswith(root + os.sep)


# --------------------------------------------------------------------------- #
# Unexpected failures: no raw exception text reaches the user, the log keeps it
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("exc, hint", [
    (RuntimeError("ElevenLabs TTS error (401): invalid api key /srv/output/x.mp3"), "refused the API key"),
    (RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded at /srv/a"), "quota or credits"),
    (RuntimeError("503 UNAVAILABLE high demand /srv/b"), "unavailable right now"),
    (FileNotFoundError("/srv/output/job/clip.mp4"), "a file it needed is missing"),
    (ValueError("unexpected state in /srv/output/job/meta.json"), ""),
])
def test_failure_answers_without_the_raw_text(exc, hint, capsys):
    app_module = pytest.importorskip("app")
    error = app_module._failure(exc, "Dubbing the clip")
    assert error.status_code == 500
    assert error.detail.startswith("Dubbing the clip failed")
    assert "/srv" not in error.detail and str(exc) not in error.detail
    assert type(exc).__name__ in error.detail and "reference" in error.detail
    assert (hint in error.detail) if hint else (": " not in error.detail.split(".")[0])
    ref = error.detail.split("reference ")[1].split(" ")[0]
    logged = capsys.readouterr().out
    assert ref in logged and str(exc) in logged  # the operator still has everything


# --------------------------------------------------------------------------- #
# Upload-Post refusals: its message, never its status or raw body as ours
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("vendor_status, ours", [(400, 400), (422, 400), (401, 502), (402, 502),
                                                 (403, 502), (429, 502), (500, 502), (503, 502)])
def test_vendor_errors_never_pass_their_status_through(vendor_status, ours):
    app_module = pytest.importorskip("app")
    response = httpx.Response(vendor_status, json={"success": False, "message": "TikTok is not connected",
                                                   "profiles": ["x" * 5000]})
    error = app_module._vendor_error(response, "take the post")
    assert error.status_code == ours
    assert error.detail == "Upload-Post could not take the post: TikTok is not connected"


def test_vendor_error_without_a_message_names_the_status():
    app_module = pytest.importorskip("app")
    error = app_module._vendor_error(httpx.Response(502, text="<html>bad gateway</html>"), "load the data")
    assert error.status_code == 502 and error.detail == "Upload-Post could not load the data (HTTP 502)."


# --------------------------------------------------------------------------- #
# Early audio is only fetched where an audio-only stream exists
# --------------------------------------------------------------------------- #
def test_early_audio_needs_an_audio_only_stream():
    main = pytest.importorskip("main")
    youtube = {"formats": [{"format_id": "18", "vcodec": "avc1", "acodec": "mp4a"},
                           {"format_id": "140", "vcodec": "none", "acodec": "mp4a.40.2"}]}
    twitch_clip = {"formats": [{"format_id": "1080", "height": 1080}, {"format_id": "portrait-720"}]}
    video_only = {"formats": [{"format_id": "x", "vcodec": "none", "acodec": "none"}]}
    assert main.offers_audio_only(youtube)
    assert not main.offers_audio_only(twitch_clip)
    assert not main.offers_audio_only(video_only)
    assert not main.offers_audio_only({}) and not main.offers_audio_only({"formats": None})


# --------------------------------------------------------------------------- #
# Senior review (2026-12-05)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("url, expected", [
    ("https://www.youtube.com/watch?v=x", True), ("https://youtu.be/x", True),
    ("https://youtube.com/shorts/x", True), ("https://rr1---sn.googlevideo.com/v", True),
    ("https://evilyoutube.com/big.mp4", False), ("https://notyoutu.be/x", False),
    ("https://youtube.com.evil.example/x", False), ("https://cdn.example/a.mp4", False),
])
def test_only_youtube_hosts_count_as_youtube(url, expected):
    main = pytest.importorskip("main")
    assert main.is_youtube_url(url) is expected


@pytest.mark.parametrize("job_id", ["pending", "pending_", "thumb", "../uploads"])
def test_source_lookup_needs_a_job_id(tmp_path, monkeypatch, job_id):
    app_module = pytest.importorskip("app")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "pending_0123abcd_private.mp4").write_bytes(b"someone else's upload")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(uploads))
    assert app_module._locate_source(job_id) is None
    if "/" in job_id:
        return  # the client normalises the path to another route

    async def call():
        async with _client(app_module) as c:
            return await c.get(f"/api/source/{job_id}")
    assert asyncio.run(call()).status_code == 404


@pytest.mark.parametrize("code, msg, expected", [
    (503, "UNAVAILABLE", True), (429, "", True), (400, "INVALID_ARGUMENT internal", False),
    (None, "maximum context length is 8192 tokens. However, you requested 9500 tokens", False),
    (None, "input is 1050000 tokens", False), (None, "503 Service Unavailable", True),
    (None, "httpx.ConnectError: refused", True), (None, "1 validation error for DetailResponse", True),
])
def test_only_real_transient_errors_are_retried(code, msg, expected):
    main = pytest.importorskip("main")
    assert main._is_transient_model_error(code, msg) is expected


def test_a_scoped_token_cached_on_an_mcp_route_does_not_answer_other_routes(monkeypatch):
    app_module = pytest.importorskip("app")
    from cloud import owner_cache
    from types import SimpleNamespace
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    owner_cache._entries.clear()
    loads = []

    async def load_user(request):
        loads.append(request.url.path)
        if not app_module._scopes.allows(app_module._scopes.MCP_SCOPE, "GET", request.url.path):
            raise app_module.HTTPException(status_code=403, detail="scope")
        return SimpleNamespace(id="u1")
    monkeypatch.setattr(app_module, "_user_from_request", load_user)

    def request(path):
        return SimpleNamespace(method="GET", headers={"Authorization": "Bearer osk_" + "a" * 40},
                               url=SimpleNamespace(path=path))
    job = "5b2e7c1d-4a3f-4e8b-9c0d-1e2f3a4b5c6d"
    assert asyncio.run(app_module._owner_id_from_request(request(f"/api/status/{job}"))) == "u1"
    with pytest.raises(app_module.HTTPException):
        asyncio.run(app_module._owner_id_from_request(request(f"/api/clip/{job}/0/transcript")))
    assert loads == [f"/api/status/{job}", f"/api/clip/{job}/0/transcript"]
    owner_cache._entries.clear()


def test_a_forwarded_request_is_not_local_administration(monkeypatch):
    import local_store
    from types import SimpleNamespace
    from fastapi import HTTPException
    monkeypatch.delenv("LOCAL_ALLOW_REMOTE_ADMIN", raising=False)

    def request(headers):
        return SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"),
                               headers={"host": "localhost:8000", **headers})
    local_store.require_local_admin(request({}))  # this computer, directly
    # uvicorn already turned "X-Forwarded-For: 127.0.0.1" from a LAN host into
    # client 127.0.0.1: the header left behind is what gives it away.
    with pytest.raises(HTTPException) as refused:
        local_store.require_local_admin(request({"x-forwarded-for": "127.0.0.1"}))
    assert refused.value.status_code == 403


def test_a_handover_never_runs_a_job_twice(tmp_path, monkeypatch):
    app_module = pytest.importorskip("app")
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    job = "5b2e7c1d-4a3f-4e8b-9c0d-1e2f3a4b5c6d"
    (tmp_path / job).mkdir()
    manifest = tmp_path / job / app_module._RESUME_FILE

    def holding(record):
        monkeypatch.setitem(app_module.jobs, job, record)
    # Adopted from a manifest that the other instance has since cleared: done there.
    holding({"status": "queued", "adopted": True})
    assert not app_module._still_ours_to_run(job)
    # The other instance is heartbeating it right now.
    manifest.write_text(json.dumps({"instance": "other-host", "heartbeat": __import__("time").time()}))
    assert not app_module._still_ours_to_run(job)
    # Its heartbeat went stale (that instance died): ours to resume.
    manifest.write_text(json.dumps({"instance": "other-host", "heartbeat": 1.0}))
    assert app_module._still_ours_to_run(job)
    # A job that never had a manifest (an export) is always ours.
    manifest.unlink()
    holding({"status": "queued"})
    assert app_module._still_ours_to_run(job)


def test_the_sweep_leaves_a_project_an_edit_is_using(tmp_path, monkeypatch):
    app_module = pytest.importorskip("app")
    import project_files
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "JOB_RETENTION_SECONDS", 60)
    job = "5b2e7c1d-4a3f-4e8b-9c0d-1e2f3a4b5c6d"
    directory = tmp_path / job
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(b"x")
    os.utime(directory, (1, 1))  # an hour-old project, by its mtime
    edit = project_files.lock(str(tmp_path), job)  # an edit's shared lease
    try:
        app_module._sweep_expired_job_dirs(__import__("time").time())
        assert directory.is_dir(), "the sweep removed a project mid-edit"
    finally:
        edit.close()
    app_module._sweep_expired_job_dirs(__import__("time").time())
    assert not directory.exists()


def test_our_own_forget_does_not_swallow_another_process_forget(tmp_path, monkeypatch):
    from cloud import owner_cache
    monkeypatch.setenv("CACHE_EPOCH_FILE", str(tmp_path / "epoch"))
    owner_cache.clear()
    owner_cache.sync()  # this process starts watching
    owner_cache._remember("banned-credential", "user-x", __import__("time").monotonic())
    # Another process bans user X: it touches the shared file...
    (tmp_path / "epoch").write_text("")
    os.utime(tmp_path / "epoch", ns=(10**18, 10**18))
    # ...and before this process syncs, it forgets someone else itself.
    owner_cache.forget_user("user-y")
    assert "banned-credential" not in owner_cache._entries
    owner_cache.clear()
