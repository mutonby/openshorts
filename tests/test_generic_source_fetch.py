"""A link of another site is fetched by yt-dlp's own downloaders, never ffmpeg.

In cloud every metered job has a cap on the minutes it may use, and a direct
file has no duration yt-dlp can read: the download used to be ranged, and a
ranged download is ffmpeg's. ffmpeg resolves names, follows redirects and
reads playlists in another program, where the connect-time guard
(ssrf_guard.guarded) cannot see, so a public link could make this host fetch
an address inside the network. Now such a link is never ranged and never
handed to a program (ssrf_guard.native_fetch_only); a capped one stops at a
byte budget sized from its minutes (generic_source.py), and the part that came
in is kept if it plays.

The infrastructure the guard lets through (proxies, the PO-token provider) is
let through on its own port only, and a link of another site reaches none of
it but its own route's proxy.
"""
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import textwrap
import threading

import pytest

import ssrf_guard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg not installed")


@pytest.fixture(autouse=True)
def _no_infrastructure(monkeypatch):
    for var in ("PROXY_URL", "STATIC_PROXY_URLS", "BGUTIL_BASE_URL", "SSRF_ALLOW_HOSTS"):
        monkeypatch.delenv(var, raising=False)


# --- the allowlist: (host, port), narrowed per fetch ---------------------------

def test_a_configured_proxy_resolves_on_its_own_port_only(monkeypatch):
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://user:pw@127.0.0.1:3128")
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://localhost:4416")
    with ssrf_guard.guarded():
        assert socket.getaddrinfo("127.0.0.1", 3128)
        assert socket.getaddrinfo("localhost", "4416")
        for host, port in (("127.0.0.1", 22), ("127.0.0.1", 80), ("localhost", 5432),
                           ("localhost", None)):
            with pytest.raises(socket.gaierror):
                socket.getaddrinfo(host, port)


def test_scheme_default_ports_and_bare_names(monkeypatch):
    monkeypatch.setenv("PROXY_URL", "http://10.0.0.5")
    monkeypatch.setenv("SSRF_ALLOW_HOSTS", "internal.test, 10.0.0.9:8080")
    pairs = ssrf_guard.allowed_pairs()
    assert ("10.0.0.5", 80) in pairs and ("10.0.0.5", 443) not in pairs
    assert {("internal.test", 80), ("internal.test", 443), ("10.0.0.9", 8080)} <= pairs
    assert not any(h == "10.0.0.9" and p != 8080 for h, p in pairs)
    assert ssrf_guard.is_allowed("10.0.0.5", "http")
    assert not ssrf_guard.is_allowed("10.0.0.5", "8080")


def test_a_fetch_of_another_site_reaches_only_its_own_proxy(monkeypatch):
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://127.0.0.1:3128,http://127.0.0.1:3129")
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://127.0.0.1:4416")
    with ssrf_guard.guarded():
        with ssrf_guard.exempt_only(["http://127.0.0.1:3128"]):
            assert socket.getaddrinfo("127.0.0.1", 3128)
            for port in (3129, 4416):
                with pytest.raises(socket.gaierror):
                    socket.getaddrinfo("127.0.0.1", port)
            with ssrf_guard.exempt_only([]):         # nested: narrowed further
                with pytest.raises(socket.gaierror):
                    socket.getaddrinfo("127.0.0.1", 3128)
            assert socket.getaddrinfo("127.0.0.1", 3128)
        with ssrf_guard.exempt_only([]):
            with pytest.raises(socket.gaierror):
                socket.getaddrinfo("127.0.0.1", 4416)
        assert socket.getaddrinfo("127.0.0.1", 4416)  # the YouTube path keeps it


def test_external_downloader_urls_need_the_exact_endpoint(monkeypatch):
    from security_utils import UnsafeURLError
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://127.0.0.1:4416")
    ssrf_guard.assert_public_urls({"url": "http://127.0.0.1:4416/x"})
    for url in ("http://127.0.0.1:8000/x.m3u8", "http://127.0.0.1/x", "https://127.0.0.1/x"):
        with pytest.raises(UnsafeURLError):
            ssrf_guard.assert_public_urls({"url": url})


# --- yt-dlp may not start a program -------------------------------------------

def test_native_fetch_only_refuses_ffmpeg_and_rtmpdump_on_its_thread_only():
    pytest.importorskip("yt_dlp")
    from yt_dlp.downloader.external import FFmpegFD, CurlFD
    from yt_dlp.downloader.rtmp import RtmpFD
    with ssrf_guard.native_fetch_only():
        for cls in (FFmpegFD, CurlFD, RtmpFD):
            with pytest.raises(ssrf_guard.ExternalFetchRefused):
                cls.real_download(object(), "x.mp4", {"url": "http://example.invalid/v"})
        seen = {}

        def other():
            try:
                FFmpegFD.real_download(object(), "x.mp4", {})
            except Exception as e:   # the real downloader, failing on a fake self
                seen["err"] = e
        t = threading.Thread(target=other)
        t.start()
        t.join()
        assert not isinstance(seen.get("err"), ssrf_guard.ExternalFetchRefused)
    assert getattr(ssrf_guard._state, "native_only", 0) == 0


def test_refusals_are_not_oserrors():
    # yt-dlp wraps an OSError raised during a download into its own error;
    # these must come out as they are for the attempt loop to stop on them.
    import generic_source
    assert not issubclass(ssrf_guard.ExternalFetchRefused, OSError)
    assert not issubclass(generic_source.SourceByteCapReached, OSError)


# --- the byte budget --------------------------------------------------------------

def test_the_budget_follows_the_minutes(monkeypatch):
    import generic_source
    monkeypatch.setattr(generic_source, "GENERIC_SOURCE_MBPS", 40.0)
    per_s = 40e6 / 8
    assert generic_source.generic_byte_budget(1260) == int(1260 * per_s)
    assert generic_source.generic_byte_budget(1260, None) == int(1260 * per_s)
    # A known length not far past the cap is fetched whole, like YouTube's.
    assert generic_source.generic_byte_budget(1260, 2000) == int(2000 * per_s)
    # Far past it (or a lie about it): the cap's range.
    assert generic_source.generic_byte_budget(1260, 40000) == int(1260 * per_s)
    assert generic_source.generic_byte_budget(1, None) == int(60 * per_s)


def test_the_hook_stops_at_the_budget_across_streams():
    import generic_source
    hook = generic_source.byte_budget_hook(1000)
    hook({"status": "downloading", "tmpfilename": "v.part", "downloaded_bytes": 600})
    hook({"status": "finished", "tmpfilename": "v.part", "downloaded_bytes": 600})
    hook({"status": "downloading", "tmpfilename": "a.part", "downloaded_bytes": 300})
    with pytest.raises(generic_source.SourceByteCapReached) as e:
        hook({"status": "downloading", "tmpfilename": "a.part", "downloaded_bytes": 401})
    assert set(e.value.files) == {"v.part", "a.part"}


def test_a_long_stream_in_fragments_stops_at_its_minutes():
    import generic_source
    hook = generic_source.byte_budget_hook(10**12, seconds=600)
    muxed = {"duration": 6000, "vcodec": "avc1", "acodec": "mp4a"}

    def frag(i, info):
        hook({"status": "downloading", "tmpfilename": "v.part", "downloaded_bytes": i,
              "fragment_index": i, "fragment_count": 1000, "info_dict": info})
    for i in range(1, 102):
        frag(i, muxed)                         # 100 whole fragments = 600 s
    with pytest.raises(generic_source.SourceByteCapReached):
        frag(102, muxed)
    # One of two separate streams, or a length nobody knows: bytes only.
    for info in ({**muxed, "acodec": "none"}, {**muxed, "vcodec": "none"},
                 {"vcodec": "avc1", "acodec": "mp4a"}):
        hook = generic_source.byte_budget_hook(10**12, seconds=600)
        for i in range(1, 1000, 50):
            hook({"status": "downloading", "tmpfilename": "v.part", "downloaded_bytes": i,
                  "fragment_index": i, "fragment_count": 1000, "info_dict": info})


def _make(path, fmt, seconds=6, extra=()):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size=320x240:rate=25:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    *extra, "-f", fmt, path], check=True, capture_output=True)


def _seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True).stdout
    return float(out.decode().strip() or 0)


@needs_ffmpeg
def test_a_stream_part_is_kept_and_cut(tmp_path):
    import generic_source
    src = str(tmp_path / "src.ts")
    _make(src, "mpegts", seconds=8)
    part = str(tmp_path / "Title.mp4.part")
    with open(src, "rb") as f, open(part, "wb") as out:
        out.write(f.read()[: os.path.getsize(src) * 3 // 4])
    final = str(tmp_path / "Title.mp4")
    generic_source.keep_capped_part([part], final, 3.0)
    assert 0 < _seconds(final) <= 3.5
    assert not os.path.exists(part)
    ssrf_guard.assert_plain_media_file(final)


@needs_ffmpeg
def test_a_part_that_does_not_play_is_refused(tmp_path):
    import generic_source
    src = str(tmp_path / "src.mp4")
    _make(src, "mp4", seconds=8)         # index written at the end
    part = str(tmp_path / "Title.mp4.part")
    with open(src, "rb") as f, open(part, "wb") as out:
        out.write(f.read()[: os.path.getsize(src) // 2])
    with pytest.raises(generic_source.GenericSourceRefused):
        generic_source.keep_capped_part([part], str(tmp_path / "Title.mp4"), 3.0)
    with pytest.raises(generic_source.GenericSourceRefused):
        generic_source.keep_capped_part(["v.part", "a.part"], str(tmp_path / "T.mp4"), 3.0)


# --- a "video" that is a playlist is never opened with the network on --------------

class _Canary(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *a):
        pass


@pytest.fixture()
def canary():
    _Canary.hits = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Canary)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


@needs_ffmpeg
def test_a_playlist_dressed_as_a_video_is_refused_unread(tmp_path, canary):
    hls = tmp_path / "a.mp4"
    hls.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3.0,\n"
                   f"http://127.0.0.1:{canary}/hls-seg.ts\n#EXT-X-ENDLIST\n")
    mpd = tmp_path / "b.mp4"
    mpd.write_text('<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" '
                   'profiles="urn:mpeg:dash:profile:isoff-on-demand:2011" type="static" '
                   'mediaPresentationDuration="PT3S"><Period><AdaptationSet mimeType="video/mp4">'
                   '<Representation id="1" bandwidth="1000">'
                   f'<BaseURL>http://127.0.0.1:{canary}/dash-seg.mp4</BaseURL>'
                   '</Representation></AdaptationSet></Period></MPD>')
    concat = tmp_path / "c.mp4"
    concat.write_text(f"ffconcat version 1.0\nfile 'http://127.0.0.1:{canary}/cc.mp4'\n")
    for path in (hls, mpd, concat):
        with pytest.raises(ValueError):
            ssrf_guard.assert_plain_media_file(str(path))
    assert _Canary.hits == []
    good = str(tmp_path / "good.mp4")
    _make(good, "mp4", seconds=1)
    ssrf_guard.assert_plain_media_file(good)


# --- end to end: the download of a capped link of another site -------------------
# main.py imports the whole ML stack; the child stubs what is not installed
# (none of it is on the network path) and runs the real yt-dlp against local
# listeners: 127.0.0.1 plays a public site, [::1] an address inside the network.

_CHILD = textwrap.dedent(r'''
    import importlib.abc, importlib.machinery, json, os, sys
    from unittest import mock
    ROOT = sys.argv[1]
    sys.path.insert(0, ROOT)

    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            f = sys._getframe(1)
            while f and ("importlib" in f.f_code.co_filename
                         or f.f_code.co_filename.startswith("<frozen")):
                f = f.f_back
            if f and f.f_code.co_filename.startswith(ROOT):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None
        def create_module(self, spec):
            m = mock.MagicMock(name=spec.name); m.__path__ = []; m.__spec__ = spec
            return m
        def exec_module(self, module):
            pass
    sys.meta_path.append(_Stub())

    import security_utils, ssrf_guard
    real = security_utils._ip_is_public
    fake = lambda ip: True if str(ip) == "127.0.0.1" else real(ip)
    security_utils._ip_is_public = fake
    ssrf_guard._ip_is_public = fake

    import yt_dlp
    from yt_dlp.downloader.external import FFmpegFD
    seen = {"ranged": [], "ffmpeg_fetch": 0}
    orig_init = yt_dlp.YoutubeDL.__init__
    def spy_init(self, params=None, *a, **k):
        seen["ranged"].append("download_ranges" in (params or {}))
        orig_init(self, params, *a, **k)
    yt_dlp.YoutubeDL.__init__ = spy_init
    orig_call = FFmpegFD._call_downloader
    def spy_call(self, *a, **k):
        seen["ffmpeg_fetch"] += 1
        return orig_call(self, *a, **k)
    FFmpegFD._call_downloader = spy_call

    import main
    out_dir, url = sys.argv[2], sys.argv[3]
    route = {}
    try:
        path, _ = main.download_youtube_video(url, out_dir, cap_minutes=1, route_out=route)
        seen["path"] = path
        seen["route"] = route
    except BaseException as e:
        seen["error"] = f"{type(e).__name__}: {e}"[:400]
    print("RESULT=" + json.dumps(seen))
''')


class _Site(http.server.BaseHTTPRequestHandler):
    """The public site. ``/later.mp4`` answers the extraction with a video,
    then redirects inside the network; ``/live.mp4`` is a stream; ``/list.mp4``
    is a playlist served as a video."""
    files = {}
    counts = {}
    internal = ""

    def do_GET(self):  # noqa: N802
        p = self.path.split("?")[0]
        type(self).counts[p] = type(self).counts.get(p, 0) + 1
        if p == "/later.mp4" and type(self).counts[p] > 1:
            self.send_response(302)
            self.send_header("Location", type(self).internal + "/via-redirect")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body, ctype = type(self).files.get(p, (b"", "text/plain"))
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def log_message(self, *a):
        pass


@pytest.fixture()
def sites(tmp_path):
    pytest.importorskip("yt_dlp")
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg not installed")
    class _V6(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6
    try:
        internal = _V6(("::1", 0), _Canary)
    except OSError:
        pytest.skip("no IPv6 loopback")
    _Canary.hits = []
    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    for srv in (internal, site):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    ts = str(tmp_path / "src.ts")
    _make(ts, "mpegts", seconds=20, extra=("-b:v", "1500k"))
    mp4 = str(tmp_path / "small.mp4")
    _make(mp4, "mp4", seconds=2, extra=("-movflags", "+faststart"))
    hls = tmp_path / "hls"
    hls.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=25:duration=6", "-f", "lavfi", "-i",
                    "sine=duration=6", "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "50", "-c:a", "aac", "-hls_time", "2", "-hls_playlist_type", "vod",
                    "-f", "hls", str(hls / "index.m3u8")], check=True, capture_output=True)
    _Site.counts = {}
    _Site.internal = f"http://[::1]:{internal.server_address[1]}"
    _Site.files = {
        **{f"/hls/{p.name}": (p.read_bytes(), "application/vnd.apple.mpegurl"
                              if p.suffix == ".m3u8" else "video/mp2t")
           for p in hls.iterdir()},
        "/later.mp4": (open(mp4, "rb").read(), "video/mp4"),
        "/live.mp4": (open(ts, "rb").read(), "video/mp2t"),
        "/small.mp4": (open(mp4, "rb").read(), "video/mp4"),
        "/list.mp4": (("#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3.0,\n"
                       f"{_Site.internal}/hls-seg.ts\n#EXT-X-ENDLIST\n").encode(), "video/mp4"),
    }
    yield f"http://127.0.0.1:{site.server_address[1]}", os.path.getsize(ts)
    for srv in (internal, site):
        srv.shutdown()
        srv.server_close()


def _run(tmp_path, url, mbps="0.05"):
    out = tmp_path / f"out{len(os.listdir(tmp_path))}"
    out.mkdir()
    env = {k: v for k, v in os.environ.items()}
    # Empty, not unset: load_dotenv must not fill them from a developer's .env.
    for var in ("PROXY_URL", "STATIC_PROXY_URLS", "BGUTIL_BASE_URL", "BGUTIL_SCRIPT_PATH",
                "SSRF_ALLOW_HOSTS", "YOUTUBE_COOKIES", "DIRECT_FIRST", "SOURCE_CAP_MINUTES",
                "MAX_SOURCE_MINUTES", "DOWNLOAD_SKIP_STATICS"):
        env[var] = ""
    env.update(GENERIC_SOURCE_MBPS=mbps, SOURCE_CACHE_DIR=str(tmp_path / "cache"),
               YT_ACCOUNT_STATE_DIR=str(tmp_path / "yt"), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-c", _CHILD, ROOT, str(out), url],
                          capture_output=True, text=True, timeout=240, env=env, cwd=str(tmp_path))
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT=")]
    assert lines, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT="):])


def test_a_capped_link_is_never_ranged_nor_fetched_by_ffmpeg(sites, tmp_path):
    base, _ = sites
    res = _run(tmp_path, base + "/later.mp4")
    assert "error" in res                         # the redirect inside was refused
    assert _Canary.hits == []
    assert res["ranged"] and not any(res["ranged"])
    assert res["ffmpeg_fetch"] == 0


def test_the_budget_bounds_a_capped_link_and_keeps_what_plays(sites, tmp_path):
    base, whole = sites
    budget = int(60 * 0.05e6 / 8)                 # a 1-minute cap at 0.05 Mbit/s
    assert whole > 2 * budget, "the test file must be well past the budget"
    res = _run(tmp_path, base + "/live.mp4")
    assert "error" not in res, res
    assert res["ffmpeg_fetch"] == 0 and not any(res["ranged"])
    assert os.path.exists(res["path"])
    got = _seconds(res["path"])
    assert 0 < got < 20                           # a part, and it plays
    assert res["route"]["bytes_total"] < budget + 2 * 1024 * 1024
    ssrf_guard.assert_plain_media_file(res["path"])


def test_a_small_link_downloads_whole(sites, tmp_path):
    base, _ = sites
    res = _run(tmp_path, base + "/small.mp4", mbps="40")
    assert "error" not in res, res
    assert 1.5 < _seconds(res["path"]) < 2.5
    assert res["ffmpeg_fetch"] == 0 and not any(res["ranged"])


def test_a_playlist_served_as_a_video_is_refused(sites, tmp_path):
    base, _ = sites
    res = _run(tmp_path, base + "/list.mp4", mbps="40")
    assert "error" in res and "GenericSourceRefused" in res["error"], res
    assert _Canary.hits == []


def test_an_hls_link_is_fetched_by_yt_dlp_itself(sites, tmp_path):
    base, _ = sites
    res = _run(tmp_path, base + "/hls/index.m3u8", mbps="40")
    assert "error" not in res, res
    assert 5 < _seconds(res["path"]) < 7
    assert res["ffmpeg_fetch"] == 0 and not any(res["ranged"])
    assert sum(n for p, n in _Site.counts.items() if p.endswith(".ts")) == 3
