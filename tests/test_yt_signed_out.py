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

@pytest.fixture
def watcher(accounts, monkeypatch):
    """The watcher over two accounts and one static; ``pages`` says what the
    watch page answers to each account's cookies."""
    from cloud import alerts
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1")
    monkeypatch.delenv("PROXY_URL", raising=False)
    states = (alerts._watch_down, alerts._watch_nag, alerts._watch_strikes)
    for d in states:
        d.clear()
    sent, probed, pages = [], [], {0: True, 1: True}

    async def fake_alert(subject, body, **kw):
        sent.append((subject, body, kw.get("urgent")))

    async def fake_probe(_url):
        account = alerts._probe_account["index"]
        probed.append(account)
        alerts._session_seen["logged_in"] = pages[account]
        return bool(pages[account]), "" if pages[account] else "LOGIN_REQUIRED"
    monkeypatch.setattr(alerts, "send_admin_alert", fake_alert)
    monkeypatch.setattr(alerts, "_probe_one", fake_probe)
    yield types.SimpleNamespace(
        tick=lambda: asyncio.run(alerts.proxy_watch_tick()),
        sent=sent, probed=probed, pages=pages, alerts=alerts)
    for d in states:
        d.clear()
    alerts._probe_account["index"] = 0


def _set_aside(account):
    yt_account.note_signed_out(account, yt_account.accounts()[account])


@pytest.mark.parametrize("out", [0, 1])
def test_the_watcher_is_silent_while_another_account_works(watcher, out):
    _set_aside(out)
    watcher.pages[out] = False
    for _ in range(3):
        watcher.tick()
    assert watcher.sent == []
    assert set(watcher.probed) == {1 - out}            # never judged by the dead one


def test_a_session_only_the_probe_saw_ended_hands_over_to_the_next(watcher):
    watcher.pages[0] = False
    for _ in range(3):
        watcher.tick()
    assert watcher.sent == []                          # neither cookies nor "pool down"
    assert watcher.probed == [0, 1] * 3


def test_an_account_that_could_not_be_read_is_not_a_dead_one(watcher):
    watcher.pages.update({0: False, 1: None})          # the second page never came
    watcher.tick()
    assert watcher.sent == []


def _cookie_alerts(sent):
    return [a for a in sent if "cookies expired" in a[0]]


@pytest.mark.parametrize("seen_by_jobs", [(0, 1), (0,), ()])
def test_the_watcher_pages_when_no_account_is_left(watcher, seen_by_jobs):
    for i in seen_by_jobs:
        _set_aside(i)
    watcher.pages.update({0: False, 1: False})
    watcher.tick()
    (subject, body, urgent), = _cookie_alerts(watcher.sent)
    assert urgent and "no account left" in subject and "private window" in body
    watcher.tick()
    assert len(_cookie_alerts(watcher.sent)) == 1      # not again inside the nag window


def test_the_page_goes_out_without_static_proxies(watcher, monkeypatch):
    monkeypatch.delenv("STATIC_PROXY_URLS", raising=False)
    _set_aside(0)
    watcher.tick()
    assert watcher.sent == []
    _set_aside(1)
    watcher.tick()
    assert len(_cookie_alerts(watcher.sent)) == 1


def test_the_probe_sends_the_cookies_of_the_account_it_judges(accounts, monkeypatch):
    from cloud import alerts
    monkeypatch.setattr(alerts, "_static_cookie_src", None)
    monkeypatch.setattr(alerts, "_static_cookie_jar", None)
    for index, value in ((0, "dead"), (1, "live")):
        monkeypatch.setitem(alerts._probe_account, "index", index)
        jar = {c.name: c.value for c in alerts._probe_cookies()}
        assert jar["LOGIN_INFO"] == value
