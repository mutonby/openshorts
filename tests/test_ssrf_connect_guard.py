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

    def fake_ffprobe(argv, **kwargs):
        seen["argv"] = argv
        return b"12.5\n"
    monkeypatch.setattr(metering.subprocess, "check_output", fake_ffprobe)
    assert metering._ffprobe_url_seconds("https://short.example/x") == 12.5
    argv = seen["argv"]
    assert argv[-1] == "https://cdn.example/final.mp4"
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
