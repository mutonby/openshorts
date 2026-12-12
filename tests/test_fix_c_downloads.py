"""Regression tests for the download findings fixed in main.py (audit F-07,
F-08, F-20): the per-GB proxy only for failures another IP can fix, a
YouTube /clip/ link's second extraction inside the account's slot, and the
ranged-fetch guard where there is no /proc."""
import contextlib
import sys
import types

import pytest

import yt_account

STATICS = ["http://s1", "http://s2"]
REMOVED = "ERROR: [youtube] aaaaaaaaaaa: Video unavailable. This video has been removed by the uploader"
BOT = "ERROR: [youtube] aaaaaaaaaaa: Sign in to confirm you're not a bot"
COOKIES = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tfix-c\n"
IN_REQUEST = [False]


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    import security_utils
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(yt_account, "MIN_INTERVAL", 0.0)
    monkeypatch.setenv("STATIC_PROXY_URLS", ",".join(STATICS))
    monkeypatch.setenv("PROXY_URL", "http://paid")
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://bgutil")
    for name in ("DIRECT_FIRST", "SOURCE_CACHE_DIR", "DOWNLOAD_SKIP_STATICS", "MAX_SOURCE_MINUTES",
                 "SOURCE_CAP_MINUTES"):
        monkeypatch.delenv(name, raising=False)
    for name in ["YOUTUBE_COOKIES"] + [f"YOUTUBE_COOKIES_{n}" for n in range(2, 10)]:
        monkeypatch.delenv(name, raising=False)
    original = yt_account.request

    @contextlib.contextmanager
    def tracked(account=0):
        with original(account):
            IN_REQUEST[0] = True
            try:
                yield
            finally:
                IN_REQUEST[0] = False
    monkeypatch.setattr(yt_account, "request", tracked)
    return tmp_path


def fake_main(monkeypatch, extract, resolve=None):
    main = pytest.importorskip("main")
    seen = []

    class _YDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False, process=True):
            seen.append(("extract", self.opts.get("proxy"), bool(self.opts.get("cookiefile")), IN_REQUEST[0]))
            return extract(self.opts, url)

        def process_ie_result(self, info, download=True):
            if not download:
                seen.append(("resolve", self.opts.get("proxy"), bool(self.opts.get("cookiefile")), IN_REQUEST[0]))
                return resolve(info) if resolve else info
            with open(self.opts["outtmpl"].replace("%(ext)s", "mp4"), "wb") as f:
                f.write(b"v")
            return info

        def download(self, urls):
            seen.append(("download", self.opts.get("proxy"), bool(self.opts.get("cookiefile")), IN_REQUEST[0]))
            with open(self.opts["outtmpl"].replace("%(ext)s", "mp4"), "wb") as f:
                f.write(b"v")

    monkeypatch.setattr(main, "yt_dlp", types.SimpleNamespace(
        YoutubeDL=_YDL, version=types.SimpleNamespace(__version__="test"), utils=sys.modules.get("yt_dlp.utils")))
    monkeypatch.setattr(main, "time", types.SimpleNamespace(**{**vars(main.time), "sleep": lambda s: None}))
    import ssrf_guard
    monkeypatch.setattr(ssrf_guard, "guarded_downloader", lambda cls, opts: cls(opts))
    return main, seen


# ------------------------------------------------------------------ F-07
def test_a_removed_video_never_reaches_the_per_gb_proxy(monkeypatch, tmp_path):
    def extract(opts, url):
        raise RuntimeError(REMOVED)
    main, seen = fake_main(monkeypatch, extract)
    route = {}
    with pytest.raises(RuntimeError):
        main._download_youtube_video("https://www.youtube.com/watch?v=aaaaaaaaaaa", str(tmp_path), route_out=route)
    proxies = [proxy for _, proxy, _, _ in seen]
    assert "http://paid" not in proxies and proxies
    assert any("another IP cannot fix" in (a.get("error") or "") for a in route["attempts"])


def test_a_bot_check_still_goes_to_the_per_gb_proxy(monkeypatch, tmp_path):
    def extract(opts, url):
        if opts.get("proxy") != "http://paid":
            raise RuntimeError(BOT)
        return {"title": "v", "_type": "video", "formats": [{"format_id": "1"}], "duration": 60,
                "extractor_key": "Youtube"}
    main, seen = fake_main(monkeypatch, extract)
    main._download_youtube_video("https://www.youtube.com/watch?v=aaaaaaaaaaa", str(tmp_path))
    assert "http://paid" in [proxy for _, proxy, _, _ in seen]


def test_the_paid_rule_matches_the_cloud_probe():
    main = pytest.importorskip("main")
    metering = pytest.importorskip("cloud.metering")
    assert main.PAID_IP_HINTS == metering._IP_SPECIFIC_HINTS
    assert main.PAID_CONTENT_HINTS == metering._CONTENT_HINTS
    for err in (REMOVED, BOT, "HTTP Error 429", "Private video", "", None, "boom"):
        assert main.static_failure_warrants_paid(err) == metering.static_failure_warrants_paid(err)


# ------------------------------------------------------------------ F-08
def test_a_clip_links_second_extraction_runs_inside_the_account_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_COOKIES", COOKIES)
    monkeypatch.setenv("STATIC_PROXY_URLS", "")
    monkeypatch.delenv("PROXY_URL")

    def extract(opts, url):
        return {"_type": "url_transparent", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                "ie_key": "Youtube", "title": "clip", "extractor_key": "YoutubeClip"}

    def resolve(info):
        return {"_type": "video", "title": "clip", "formats": [{"format_id": "1"}], "duration": 30,
                "extractor_key": "Youtube"}

    main, seen = fake_main(monkeypatch, extract, resolve)
    main._download_youtube_video("https://www.youtube.com/clip/UgkxAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", str(tmp_path))
    cookie_calls = [entry for entry in seen if entry[2]]
    assert cookie_calls and all(entry[3] for entry in cookie_calls), seen
    assert not [entry for entry in seen if entry[0] == "download"]


def test_an_unresolved_link_downloads_inside_the_account_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_COOKIES", COOKIES)
    monkeypatch.setenv("STATIC_PROXY_URLS", "")
    monkeypatch.delenv("PROXY_URL")

    def extract(opts, url):
        return {"_type": "url_transparent", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                "ie_key": "Youtube", "title": "clip", "extractor_key": "YoutubeClip"}

    main, seen = fake_main(monkeypatch, extract, resolve=lambda info: info)
    main._download_youtube_video("https://www.youtube.com/clip/UgkxAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", str(tmp_path))
    downloads = [entry for entry in seen if entry[0] == "download"]
    assert downloads and all(entry[3] for entry in downloads if entry[2])


# ------------------------------------------------------------------ F-20
def test_the_guard_finds_ffmpeg_without_proc(monkeypatch):
    main = pytest.importorskip("main")
    psutil = pytest.importorskip("psutil")
    real_listdir = main.os.listdir

    def no_proc(path):
        if path == "/proc":
            raise FileNotFoundError(path)
        return real_listdir(path)

    class Child:
        def __init__(self, pid, argv):
            self.pid, self._argv = pid, argv

        def cmdline(self):
            return self._argv

    class Me:
        def __init__(self, pid):
            pass

        def children(self, recursive=False):
            return [Child(11, ["/usr/bin/ffmpeg", "-i", "x", "/jobs/abc/out.mp4.part"]),
                    Child(12, ["/usr/bin/ffmpeg", "-i", "x", "/jobs/other/out.mp4"]),
                    Child(13, ["python", "/jobs/abc/x.py"])]

    monkeypatch.setattr(main.os, "listdir", no_proc)
    monkeypatch.setattr(psutil, "Process", Me)
    assert main._own_ffmpeg("/jobs/abc") == [11]


def test_the_guard_says_when_it_cannot_see_ffmpeg(monkeypatch, capsys):
    main = pytest.importorskip("main")
    real_listdir = main.os.listdir
    monkeypatch.setattr(main.os, "listdir",
                        lambda p: (_ for _ in ()).throw(FileNotFoundError(p)) if p == "/proc" else real_listdir(p))
    monkeypatch.setitem(sys.modules, "psutil", None)          # import psutil fails
    monkeypatch.setattr(main, "_GUARD_BLIND_WARNED", False)
    assert main._own_ffmpeg("/jobs/abc") == []
    assert main._own_ffmpeg("/jobs/abc") == []
    assert capsys.readouterr().out.count("cannot be stopped") == 1
