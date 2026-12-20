"""Connect-time SSRF guard (ssrf_guard.py).

The submit-time check (security_utils.assert_public_url) only sees the URL the
caller sent. yt-dlp follows redirects and resolves every host again when it
connects, so a public page that redirects inside the network, or a DNS answer
that changes after the check, got past it. Inside ``guarded()`` name
resolution itself refuses non-public addresses on that thread.
"""
import http.server
import socket
import threading

import pytest

import ssrf_guard


def test_private_names_do_not_resolve_inside_the_guard():
    with ssrf_guard.guarded():
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("localhost", 80)
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("127.0.0.1", 80)
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("169.254.169.254", 80)
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("100.64.0.1", 80)


def test_nothing_changes_outside_the_guard():
    ssrf_guard.install()
    assert socket.getaddrinfo("127.0.0.1", 80)
    with ssrf_guard.guarded():
        pass
    assert socket.getaddrinfo("127.0.0.1", 80)


def test_guard_is_per_thread():
    seen = {}

    def other():
        seen["infos"] = socket.getaddrinfo("127.0.0.1", 80)

    with ssrf_guard.guarded():
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert seen["infos"]


def test_configured_infrastructure_hosts_still_resolve(monkeypatch):
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://user:pw@127.0.0.1:3128, http://10.0.0.5:8080")
    monkeypatch.setenv("BGUTIL_BASE_URL", "http://localhost:4416")
    with ssrf_guard.guarded():
        assert socket.getaddrinfo("127.0.0.1", 3128)
        assert socket.getaddrinfo("localhost", 4416)


def test_public_addresses_pass():
    with ssrf_guard.guarded():
        assert socket.getaddrinfo("8.8.8.8", 443)


def test_external_downloader_urls_are_checked():
    from security_utils import UnsafeURLError
    with pytest.raises(UnsafeURLError):
        ssrf_guard.assert_public_urls(
            {"formats": [{"url": "http://169.254.169.254/latest/meta-data"}]})
    with pytest.raises(UnsafeURLError):
        ssrf_guard.assert_public_urls({"url": "http://127.0.0.1:8000/x.m3u8"})
    ssrf_guard.assert_public_urls({"formats": [{"url": "https://8.8.8.8/v.mp4"}]})


class _Recorder(http.server.BaseHTTPRequestHandler):
    hits = []
    location = None

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        if type(self).location:
            self.send_response(302)
            self.send_header("Location", type(self).location)
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"internal secret")

    def log_message(self, *a):
        pass


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_yt_dlp_redirect_into_the_network_is_not_followed(monkeypatch):
    """A page the caller may reach (allowlisted here to stand in for a public
    host) redirects to an internal one: yt-dlp must not reach the target."""
    yt_dlp = pytest.importorskip("yt_dlp")

    class Internal(_Recorder):
        hits = []
        location = None

    class Entry(_Recorder):
        hits = []

    internal = _serve(Internal)
    Entry.location = f"http://localhost:{internal.server_port}/latest/meta-data"
    entry = _serve(Entry)
    monkeypatch.setenv("SSRF_ALLOW_HOSTS", f"127.0.0.1:{entry.server_port}")
    try:
        opts = {"quiet": True, "no_warnings": True, "skip_download": True,
                "retries": 0, "extractor_retries": 0, "socket_timeout": 5}
        with ssrf_guard.guarded(), yt_dlp.YoutubeDL(opts) as ydl:
            with pytest.raises(Exception):
                ydl.extract_info(f"http://127.0.0.1:{entry.server_port}/video", download=False)
        assert Entry.hits, "the entry page was never fetched; the test proves nothing"
        assert Internal.hits == []
    finally:
        internal.shutdown()
        entry.shutdown()


# --- URLs handed to ffprobe, and webhook deliveries ---------------------------
# ffprobe resolves and redirects on its own, and the webhook client used to
# resolve a second time after the check: both reached inside the network.

class _Target(http.server.BaseHTTPRequestHandler):
    hits = []
    redirect_to = None

    def _answer(self):
        type(self).hits.append(self.path)
        if self.path.startswith("/redirect") and type(self).redirect_to:
            self.send_response(302)
            self.send_header("Location", type(self).redirect_to)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


@pytest.fixture()
def local_server(monkeypatch):
    """A server on 127.0.0.1 that the tests treat as a public host; 127.0.0.2
    and the rest stay private."""
    import security_utils
    real = security_utils._ip_is_public
    fake = lambda ip: True if str(ip) == "127.0.0.1" else real(ip)  # noqa: E731
    monkeypatch.setattr(security_utils, "_ip_is_public", fake)
    monkeypatch.setattr(ssrf_guard, "_ip_is_public", fake)
    _Target.hits = []
    _Target.redirect_to = None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Target)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_final_public_url_follows_public_redirects(local_server):
    port = local_server
    _Target.redirect_to = f"http://127.0.0.1:{port}/final.mp4"
    assert ssrf_guard.final_public_url(f"http://127.0.0.1:{port}/redirect") == \
        f"http://127.0.0.1:{port}/final.mp4"
    assert ssrf_guard.final_public_url(f"http://127.0.0.1:{port}/plain.mp4") == \
        f"http://127.0.0.1:{port}/plain.mp4"


def test_final_public_url_refuses_a_redirect_into_the_network(local_server):
    from security_utils import UnsafeURLError
    port = local_server
    for target in (f"http://127.0.0.2:{port}/secret", "http://169.254.169.254/latest/meta-data",
                   "http://100.64.0.7:8000/internal", "file:///etc/passwd"):
        _Target.redirect_to = target
        with pytest.raises(UnsafeURLError):
            ssrf_guard.final_public_url(f"http://127.0.0.1:{port}/redirect")


def test_final_public_url_gives_up_on_an_endless_chain(local_server):
    from security_utils import UnsafeURLError
    port = local_server
    _Target.redirect_to = f"http://127.0.0.1:{port}/redirect"
    with pytest.raises(UnsafeURLError):
        ssrf_guard.final_public_url(f"http://127.0.0.1:{port}/redirect", max_hops=3)
    assert len(_Target.hits) == 4


def test_the_duration_probe_reads_no_playlist_and_follows_no_redirect(monkeypatch):
    metering = pytest.importorskip("cloud.metering")
    seen = {}
    monkeypatch.setattr(ssrf_guard, "final_public_url",
                        lambda url, timeout=10: "https://cdn.example/final.mp4")

    import contextlib

    @contextlib.contextmanager
    def fake_relay(url, timeout=10):
        seen["relayed"] = url
        yield "http://127.0.0.1:1/token/media"
    monkeypatch.setattr(ssrf_guard, "local_relay", fake_relay)

    def fake_ffprobe(argv, **kwargs):
        seen["argv"] = argv
        return b"12.5\n"
    monkeypatch.setattr(metering.subprocess, "check_output", fake_ffprobe)
    assert metering._ffprobe_url_seconds("https://short.example/x") == 12.5
    argv = seen["argv"]
    # ffprobe reads the checked address through the relay, never the link.
    assert seen["relayed"] == "https://cdn.example/final.mp4"
    assert argv[-1] == "http://127.0.0.1:1/token/media"
    assert argv[argv.index("-protocol_whitelist") + 1] == "http,tcp"
    assert argv[argv.index("-max_redirects") + 1] == "0"
    formats = argv[argv.index("-format_whitelist") + 1].split(",")
    assert "mp4" in formats and "matroska" in formats
    assert not {"hls", "dash", "concat", "applehttp"} & set(formats)


def test_a_webhook_host_that_rebinds_after_the_check_is_not_reached(local_server, monkeypatch):
    app_module = pytest.importorskip("app")
    port = local_server
    ssrf_guard.install()
    real = ssrf_guard._original_getaddrinfo
    answers = []

    def rebinding(host, port_, *args, **kwargs):
        if host == "rebind.test":
            # Public for the check, the server next door for the connect.
            answers.append("public" if not answers else "private")
            ip = "8.8.8.8" if len(answers) == 1 else "127.0.0.2"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port_ or 0))]
        return real(host, port_, *args, **kwargs)
    monkeypatch.setattr(ssrf_guard, "_original_getaddrinfo", rebinding)

    with pytest.raises(Exception):
        app_module._post_webhook(f"http://rebind.test:{port}/hook", b"{}", {})
    assert answers[:2] == ["public", "private"]
    assert _Target.hits == []


def test_a_webhook_to_a_public_host_is_delivered(local_server):
    app_module = pytest.importorskip("app")
    port = local_server
    assert app_module._post_webhook(f"http://127.0.0.1:{port}/hook", b"{}", {}) == 200
    assert _Target.hits == ["/hook"]


def test_webhook_urls_are_logged_without_their_query():
    app_module = pytest.importorskip("app")
    assert app_module._url_for_log("https://hooks.example/a/b?token=secret#x") == \
        "https://hooks.example/a/b"


# --- ffprobe reads through a loopback relay ------------------------------------
# The address final_public_url checked was only good for that moment: a name
# that answers public to the check and private to ffprobe's own lookup got
# ffprobe inside the network. Behind the relay every one of its requests is
# made by this process, resolved under the guard.

class _Media(http.server.BaseHTTPRequestHandler):
    body = b""
    hits = []

    def _answer(self, head=False):
        type(self).hits.append((self.command, self.path, self.headers.get("Range")))
        body = type(self).body
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            first, _, last = rng[6:].partition("-")
            first = int(first or 0)
            last = min(int(last) if last else len(body) - 1, len(body) - 1)
            chunk = body[first:last + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
        else:
            chunk = body
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        if not head:
            try:
                self.wfile.write(chunk)
            except OSError:
                pass

    def do_GET(self):  # noqa: N802
        self._answer()

    def do_HEAD(self):  # noqa: N802
        self._answer(head=True)

    def log_message(self, *args):
        pass


@pytest.fixture()
def media_server(local_server, tmp_path):
    import shutil
    import subprocess
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=25:duration=4", "-c:v", "libx264",
                    "-preset", "ultrafast", str(src)], check=True, capture_output=True)
    _Media.body = src.read_bytes()      # index at the end: ffprobe seeks for it
    _Media.hits = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Media)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_the_probe_reads_a_public_file_through_the_relay(media_server):
    metering = pytest.importorskip("cloud.metering")
    seconds = metering._ffprobe_url_seconds(f"http://127.0.0.1:{media_server}/v.mp4")
    assert 3.5 < seconds < 4.5
    assert any(r for _c, _p, r in _Media.hits if r and r != "bytes=0-0")   # its range reads


def test_a_name_that_rebinds_after_the_check_is_not_reached_by_the_probe(media_server, monkeypatch):
    metering = pytest.importorskip("cloud.metering")
    ssrf_guard.install()
    real = ssrf_guard._original_getaddrinfo
    answers = []

    def rebinding(host, port_, *args, **kwargs):
        if host == "rebind.test":
            # Public (the test's stand-in) for the check, then inside.
            answers.append(host)
            ip = "127.0.0.1" if len(answers) <= 2 else "127.0.0.2"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port_ or 0))]
        return real(host, port_, *args, **kwargs)
    monkeypatch.setattr(ssrf_guard, "_original_getaddrinfo", rebinding)

    with pytest.raises(Exception):
        metering._ffprobe_url_seconds(f"http://rebind.test:{media_server}/v.mp4")
    assert len(answers) >= 3                   # the relay asked again, under the guard
    assert [p for _c, p, _r in _Media.hits] == ["/v.mp4"]   # only the check's request


def test_the_relay_serves_only_its_own_link(media_server):
    import urllib.error
    import urllib.request
    with ssrf_guard.local_relay(f"http://127.0.0.1:{media_server}/v.mp4") as relayed:
        base = relayed.rsplit("/", 2)[0]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/other", timeout=5)
        assert e.value.code == 404
        with urllib.request.urlopen(urllib.request.Request(
                relayed, headers={"Range": "bytes=0-9"}), timeout=5) as r:
            assert r.status == 206 and len(r.read()) == 10
    with pytest.raises(Exception):
        ssrf_guard.local_relay("file:///etc/passwd").__enter__()
