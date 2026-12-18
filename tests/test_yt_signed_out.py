"""A YouTube account whose session was ended is set aside, and the video moves on.

18-dec-2026: YouTube rotated the sessions of two of the cookie accounts.
yt-dlp only warned ("cookies are no longer valid"), the requests went out
anonymously, and every video that drew one of the two failed on every route
with "Sign in to confirm you're not a bot" while the other accounts worked:
no move to another account, and the watcher only looked at the first one.
"""
import asyncio
import os
import sys
import types

import pytest

import yt_account

_HEAD = "# Netscape HTTP Cookie File\n"
LIVE = (_HEAD + ".youtube.com\tTRUE\t/\tTRUE\t0\tLOGIN_INFO\tlive\n"
        ".youtube.com\tTRUE\t/\tTRUE\t0\tSAPISID\tlive-sid\n")
DEAD = LIVE.replace("live", "dead")
URL = "https://www.youtube.com/watch?v=FWJVFJXMqPU"
BOT = ("ERROR: [youtube] FWJVFJXMqPU: Sign in to confirm you're not a bot. "
       "This helps protect our community.")


def _signed_out_copy(text):
    """What yt-dlp writes back once YouTube cleared the session."""
    return "".join(ln + "\n" for ln in text.splitlines() if "LOGIN_INFO" not in ln)


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(yt_account, "MIN_INTERVAL", 0.0)
    monkeypatch.setenv("YOUTUBE_COOKIES", DEAD)
    monkeypatch.setenv("YOUTUBE_COOKIES_2", LIVE)
    for i in range(3, yt_account.MAX_ACCOUNTS + 1):
        monkeypatch.delenv(f"YOUTUBE_COOKIES_{i}", raising=False)


def test_a_session_that_kept_login_info_is_not_signed_out(accounts):
    s = yt_account.Session()
    try:
        assert s.signed_out() is False                 # file untouched
        with open(s.path, "w") as f:
            f.write("")                                # nothing written back: no verdict
        assert s.signed_out() is False
        assert yt_account.signed_out_accounts() == []
    finally:
        s.close()


def test_a_signed_out_account_is_set_aside_until_its_cookies_change(accounts, monkeypatch):
    s = yt_account.Session()
    try:
        assert s.account == 0
        with open(s.path, "w") as f:
            f.write(_signed_out_copy(DEAD))
        assert s.signed_out() is True
        assert s.move_on() is True and s.account == 1
        assert open(s.path).read().strip() == LIVE.strip()
    finally:
        s.close()
    assert yt_account.signed_out_accounts() == [1]
    for _ in range(4):                                 # every next video skips it
        nxt = yt_account.Session()
        assert nxt.account == 1
        assert nxt.move_on() is False                  # nowhere else to go
        nxt.close()
    # A fresh export for that account (a redeploy) brings it back.
    monkeypatch.setenv("YOUTUBE_COOKIES", LIVE.replace("live", "fresh"))
    assert yt_account.signed_out(0) is False
    assert sorted(yt_account.pick(count=2) for _ in range(4)) == [0, 0, 1, 1]


def test_every_account_signed_out_means_no_cookies(accounts, monkeypatch):
    monkeypatch.setenv("YOUTUBE_COOKIES_2", DEAD.replace("dead", "dead2"))
    yt_account.note_signed_out(0, os.environ["YOUTUBE_COOKIES"].strip() + "\n")
    yt_account.note_signed_out(1, os.environ["YOUTUBE_COOKIES_2"].strip() + "\n")
    s = yt_account.Session()
    assert s.path is None and s.account is None


def test_a_signed_out_account_is_not_waited_for(accounts, monkeypatch):
    monkeypatch.setattr(yt_account, "REST_SECONDS", 900.0)
    monkeypatch.setattr(yt_account, "REST_STRIKES", 1)
    yt_account.note_signed_out(0, DEAD)
    yt_account.note_account_limited(1)
    assert yt_account.all_resting() > 0                # the live one rests: wait for it
    s = yt_account.Session()
    try:
        assert s.account == 1                          # never the signed-out one
    finally:
        s.close()


# --- the download (main.py) -------------------------------------------------

def _download_env(monkeypatch):
    main = pytest.importorskip("main")
    import security_utils
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1,http://s2,http://s3")
    monkeypatch.setenv("PROXY_URL", "http://paid")
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://bgutil")
    monkeypatch.delenv("DIRECT_FIRST", raising=False)
    monkeypatch.delenv("SOURCE_CACHE_DIR", raising=False)
    calls = []

    class _YDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            # yt-dlp saves the jar on close, LOGIN_INFO gone for a dead session.
            ck = self.opts.get("cookiefile")
            if ck and "dead" in open(ck).read():
                text = open(ck).read()
                with open(ck, "w") as f:
                    f.write(_signed_out_copy(text))
            return False

        def extract_info(self, url, download=False, process=True):
            ck = self.opts.get("cookiefile")
            text = open(ck).read() if ck else ""
            calls.append({"proxy": self.opts.get("proxy"), "live": "live" in text})
            if "live" not in text:
                raise RuntimeError(BOT)
            return {"title": "Clip", "_type": "video", "formats": [{"format_id": "1"}],
                    "duration": 600, "extractor_key": "Youtube"}

        def process_ie_result(self, info, download=True):
            path = self.opts["outtmpl"].replace("%(ext)s", "mp4")
            with open(path, "wb") as f:
                f.write(b"v")
            return info

    fake = types.SimpleNamespace(YoutubeDL=_YDL, version=types.SimpleNamespace(__version__="test"),
                                 utils=sys.modules.get("yt_dlp.utils"))
    monkeypatch.setattr(main, "yt_dlp", fake)
    return main, calls


def test_the_download_moves_off_a_signed_out_account(accounts, monkeypatch, tmp_path, capsys):
    main, calls = _download_env(monkeypatch)
    path, _title = main.download_youtube_video(URL, str(tmp_path))
    assert os.path.exists(path)
    assert calls[0]["live"] is False and calls[-1]["live"] is True
    assert len(calls) == 2                             # one route lost, not all of them
    assert all(c["proxy"] != "http://paid" for c in calls)
    out = capsys.readouterr().out
    assert "ended the session of account 1" in out and "account 2" in out
    assert yt_account.signed_out_accounts() == [1]


# --- the watcher (cloud/alerts.py) --------------------------------------------

def test_the_watcher_names_a_signed_out_account(accounts, monkeypatch):
    from cloud import alerts
    monkeypatch.setenv("YOUTUBE_COOKIES_2", DEAD.replace("dead", "dead2"))
    monkeypatch.delenv("STATIC_PROXY_URLS", raising=False)
    monkeypatch.delenv("PROXY_URL", raising=False)
    for d in (alerts._watch_down, alerts._watch_nag, alerts._watch_strikes):
        d.clear()
    sent = []

    async def fake_alert(subject, body, **kw):
        sent.append((subject, body, kw.get("urgent")))
    monkeypatch.setattr(alerts, "send_admin_alert", fake_alert)
    monkeypatch.setattr(alerts, "_probe_cookies", lambda: None)
    try:
        asyncio.run(alerts.proxy_watch_tick())
        assert sent == []
        yt_account.note_signed_out(1, os.environ["YOUTUBE_COOKIES_2"].strip() + "\n")
        asyncio.run(alerts.proxy_watch_tick())
        assert len(sent) == 1
        subject, body, urgent = sent[0]
        assert "YouTube account 2 signed out" in subject and urgent
        assert "private window" in body
        asyncio.run(alerts.proxy_watch_tick())
        assert len(sent) == 1                          # not again inside the nag window
    finally:
        for d in (alerts._watch_down, alerts._watch_nag, alerts._watch_strikes):
            d.clear()
