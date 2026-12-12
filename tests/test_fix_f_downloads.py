"""Audit F-05, F-06, F-14, F-15, F-22, F-23 (a, b, f, g): account strikes,
the free transcript tool's routes and limits, the non-video allowlist."""
import asyncio
import os
import sys
import time
import types

import httpx
import pytest

import yt_account
import yt_clients

COOKIES = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tfix-f-{}\n"


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(yt_account, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr(yt_account, "REST_SECONDS", 900.0)
    monkeypatch.setattr(yt_account, "REST_STRIKES", 3)
    monkeypatch.setattr(yt_account, "STRIKE_WINDOW", 180.0)
    for name in ["YOUTUBE_COOKIES"] + [f"YOUTUBE_COOKIES_{n}" for n in range(2, 10)]:
        monkeypatch.delenv(name, raising=False)
    for n, name in enumerate(["YOUTUBE_COOKIES", "YOUTUBE_COOKIES_2", "YOUTUBE_COOKIES_3"]):
        monkeypatch.setenv(name, COOKIES.format(n))
    return tmp_path


def test_videos_protected_for_everybody_rest_no_account(accounts):
    for _ in range(5):
        session = yt_account.Session()
        try:
            while session.drm_refused():
                pass
        finally:
            session.close()
    assert yt_account.all_resting() == 0
    assert all(yt_account.resting(i) == 0 for i in range(3))


def test_a_protected_answer_another_account_got_past_still_counts(accounts):
    for _ in range(3):
        session = yt_account.Session()
        first = session.account
        assert session.drm_refused()
        session.ok()                       # another account opened the video
        session.close()
        while yt_account.Session().account != first:
            pass
        # Keep striking the same account: it is the one served DRM only.
        break
    for _ in range(2):
        again = yt_account.Session()
        while again.account != first:
            again.close()
            again = yt_account.Session()
        assert again.drm_refused()
        again.ok()
        again.close()
    assert yt_account.resting(first) > 0


def test_state_dir_follows_output_dir_and_says_when_it_falls_back(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("YT_ACCOUNT_STATE_DIR", raising=False)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    assert yt_account.state_dir() == str(tmp_path)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "missing"))
    monkeypatch.setattr(yt_account, "_told_fallback", [])
    assert yt_account.state_dir() == __import__("tempfile").gettempdir()
    assert "not shared" in capsys.readouterr().out


def test_cookie_files_of_killed_processes_are_swept(tmp_path, monkeypatch):
    monkeypatch.setattr(yt_account.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(yt_account, "_swept", [])
    dead = tmp_path / "yt_ck_999999999_abc.txt"
    alive = tmp_path / f"yt_ck_{os.getpid()}_abc.txt"
    old = tmp_path / "yt_ck_legacy.txt"
    for path in (dead, alive, old):
        path.write_text("cookies")
    os.utime(old, (time.time() - 4 * 86400,) * 2)
    yt_account._sweep_stale_cookie_files()
    assert not dead.exists() and alive.exists() and not old.exists()


@pytest.mark.parametrize("url", ["https://www.youtube-nocookie.com/results?search_query=x",
                                 "https://youtube-nocookie.com/@channel", "https://www.youtube-nocookie.com/"])
def test_nocookie_pages_that_are_not_one_video_are_refused(url):
    assert yt_clients.youtube_non_video_reason(url)


def test_nocookie_embeds_are_still_videos():
    assert yt_clients.youtube_non_video_reason("https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ") is None


# --- the free transcript tool -----------------------------------------------------

class FakeYDL:
    calls = []
    answer = None

    def __init__(self, opts):
        self.opts = opts

    def __enter__(self):
        import ssrf_guard
        FakeYDL.calls.append({"proxy": self.opts.get("proxy"), "cookies": bool(self.opts.get("cookiefile")),
                              "guarded": ssrf_guard.active(), "in_request": IN_REQUEST[0]})
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=False):
        return FakeYDL.answer(len(FakeYDL.calls))


IN_REQUEST = [False]


@pytest.fixture
def ft(monkeypatch, accounts):
    import contextlib
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    FakeYDL.calls = []

    @contextlib.contextmanager
    def request(account=0):
        IN_REQUEST[0] = True
        try:
            yield
        finally:
            IN_REQUEST[0] = False
    monkeypatch.setattr(yt_account, "request", request)
    monkeypatch.delenv("STATIC_PROXY_URLS", raising=False)
    import free_tools
    return free_tools


def test_cookies_go_only_through_an_account_session_and_its_request(ft):
    FakeYDL.answer = lambda n: {"title": "t"}             # degraded every time
    with pytest.raises(ft.TranscriptError):
        ft.fetch_transcript("dQw4w9WgXcQ")
    with_cookies = [c for c in FakeYDL.calls if c["cookies"]]
    assert with_cookies and all(c["in_request"] for c in with_cookies)
    assert all(c["guarded"] for c in FakeYDL.calls)
    assert not [n for n in os.listdir(__import__("tempfile").gettempdir()) if n.startswith("tool_ck_")]


def test_no_cookies_while_the_account_cools_down_or_every_account_rests(ft, monkeypatch):
    FakeYDL.answer = lambda n: {"title": "t"}
    monkeypatch.setattr(yt_account, "cooling_down", lambda now=None: 900.0)
    with pytest.raises(ft.TranscriptError):
        ft.fetch_transcript("dQw4w9WgXcQ")
    assert FakeYDL.calls and not any(c["cookies"] for c in FakeYDL.calls)
    monkeypatch.setattr(yt_account, "cooling_down", lambda now=None: 0.0)
    monkeypatch.setattr(yt_account, "all_resting", lambda count=None, now=None: 600.0)
    FakeYDL.calls = []
    with pytest.raises(ft.TranscriptError):
        ft.fetch_transcript("dQw4w9WgXcQ")
    assert not any(c["cookies"] for c in FakeYDL.calls)


def test_an_empty_answer_asks_the_other_routes_and_one_route_is_not_cached(ft, monkeypatch):
    for name in ["YOUTUBE_COOKIES"] + [f"YOUTUBE_COOKIES_{n}" for n in range(2, 10)]:
        monkeypatch.delenv(name, raising=False)
    empty = {"title": "t", "duration": 600, "formats": [], "subtitles": {}, "automatic_captions": {}}
    FakeYDL.answer = lambda n: empty
    with pytest.raises(ft.TranscriptError) as one:
        ft.fetch_transcript("dQw4w9WgXcQ")
    assert one.value.code == "no_captions" and not one.value.cacheable
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1.invalid:1,http://s2.invalid:1")
    FakeYDL.calls = []
    with pytest.raises(ft.TranscriptError) as two:
        ft.fetch_transcript("dQw4w9WgXcQ")
    assert len(FakeYDL.calls) == 2 and two.value.code == "no_captions" and two.value.cacheable
    # A second route that has the captions wins over the first route's empty answer.
    FakeYDL.calls = []
    FakeYDL.answer = lambda n: empty if n == 1 else {"title": "t", "duration": 600, "formats": [],
                                                      "subtitles": {}, "automatic_captions": {}}
    with pytest.raises(ft.TranscriptError):
        ft.fetch_transcript("dQw4w9WgXcQ")
    assert len(FakeYDL.calls) == 2


def test_ipv6_clients_share_their_64_bucket(ft):
    assert ft.limit_key("2001:db8:1:2:aaaa::1") == ft.limit_key("2001:db8:1:2:bbbb::9") == "2001:db8:1:2::/64"
    assert ft.limit_key("2001:db8:1:3::1") != ft.limit_key("2001:db8:1:2::1")
    assert ft.limit_key("203.0.113.5") == "203.0.113.5"
    assert ft.limit_key("unknown") == "unknown"


def test_self_host_tools_refuse_another_site(ft, monkeypatch):
    from fastapi import FastAPI
    monkeypatch.setenv("BILLING_ENABLED", "0")
    for name in ("ALLOWED_ORIGINS", "LOCAL_ALLOW_PRIVATE_NETWORK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ft, "_limiter", ft.RateLimiter(ft.LIMITS))
    monkeypatch.setattr(ft, "_fetch_with_slot", lambda video_id, lang: {
        "video_id": video_id, "title": "t", "channel": "c", "duration": 1, "languages": [],
        "language": "en", "kind": "manual", "segments": []})
    ft._TRANSCRIPT_CACHE.clear()
    app = FastAPI()
    app.include_router(ft.router)

    async def get(headers, vid):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as c:
            return await c.get("/api/tools/youtube-transcript", params={"url": vid}, headers=headers)
    assert asyncio.run(get({"Sec-Fetch-Site": "cross-site"}, "dQw4w9WgXcQ")).status_code == 403
    assert asyncio.run(get({"Origin": "https://evil.example"}, "dQw4w9WgXcQ")).status_code == 403
    assert asyncio.run(get({"Origin": "http://localhost:5175"}, "dQw4w9WgXcQ")).status_code == 200
    assert asyncio.run(get({}, "aaaaaaaaaaa")).status_code == 200
