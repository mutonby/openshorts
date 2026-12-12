"""Webhook SSRF: the real guards, not patched out.

CLAUDE.md: "Webhook URLs go through security_utils.assert_public_url at submit
AND at delivery". The other webhook tests patch the check to identity so they
can post to a local listener; these keep it and run offline (fake DNS, a
127.0.0.1 listener as the "internal service" that must never be reached).
"""
import asyncio
import contextlib
import http.server
import socket
import threading

import pytest

import security_utils
import ssrf_guard
from security_utils import UnsafeURLError, assert_public_url

app_module = pytest.importorskip("app")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://127.1/", "http://0177.0.0.1/", "http://2130706433/",
    "http://0x7f000001/", "http://0.0.0.0/", "http://[::1]/", "http://[::]/",
    "http://[::ffff:127.0.0.1]/", "http://[64:ff9b::7f00:1]/", "http://[2002:7f00:1::1]/",
    "http://169.254.169.254/latest/meta-data", "http://100.64.0.1/", "http://10.0.0.1/",
    "http://192.168.1.1/", "http://172.16.0.1/", "http://224.0.0.1/", "http://localhost/",
    "gopher://93.184.216.34/", "file:///etc/passwd", "http:///nohost", "",
])
def test_non_public_targets_are_refused(url):
    with pytest.raises(UnsafeURLError):
        assert_public_url(url)


@pytest.mark.parametrize("url", ["http://93.184.216.34/", "https://[2606:4700::1111]/x"])
def test_public_literals_pass(url):
    assert assert_public_url(url) == url


def test_a_name_with_one_private_record_is_refused(monkeypatch):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 80))]
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    with pytest.raises(UnsafeURLError):
        assert_public_url("http://mixed.example.test/")


class _Recorder(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_POST(self):
        size = int(self.headers.get("content-length") or 0)
        _Recorder.hits.append((self.path, self.rfile.read(size)))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def _listener():
    _Recorder.hits = []
    server = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()


def _fake_dns(monkeypatch, name, answers):
    """``name`` resolves to each of ``answers`` in turn (the last one repeats),
    at the layer under the guard, so the guard itself is what is tested."""
    real = ssrf_guard._original_getaddrinfo
    calls = []

    def fake(host, port, *args, **kwargs):
        text = host.decode() if isinstance(host, (bytes, bytearray)) else host
        if text == name:
            ip = answers[min(len(calls), len(answers) - 1)]
            calls.append(ip)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 80))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(ssrf_guard, "_original_getaddrinfo", fake)
    ssrf_guard.install()
    # assert_public_url calls socket.getaddrinfo, which is the guard's wrapper
    # once installed: outside guarded() it passes straight to the fake.
    monkeypatch.setattr(security_utils.socket, "getaddrinfo", socket.getaddrinfo)
    return calls


def test_delivery_to_a_private_literal_posts_nothing(monkeypatch):
    monkeypatch.setattr(app_module, "WEBHOOK_RETRY_DELAYS", (0,))
    with _listener() as port:
        asyncio.run(app_module._deliver_webhook(f"http://127.0.0.1:{port}/hook", b"{}", None))
    assert _Recorder.hits == []


def test_delivery_is_not_fooled_by_dns_rebinding(monkeypatch, capsys):
    """Public for the check, loopback for the connect: nothing is posted."""
    monkeypatch.setattr(app_module, "WEBHOOK_RETRY_DELAYS", (0, 0))
    calls = _fake_dns(monkeypatch, "rebind.example.test", ["93.184.216.34", "127.0.0.1"])
    with _listener() as port:
        asyncio.run(app_module._deliver_webhook(
            f"http://rebind.example.test:{port}/hook", b'{"event":"job.completed"}', "s3cr3t"))
        hits = list(_Recorder.hits)
    assert len(calls) >= 2, "the connect must resolve the name again, inside the guard"
    assert hits == []
    out = capsys.readouterr().out
    assert "non-public" in out and "dropping" in out
    assert "/hook" not in out  # only the host is logged


def test_delivery_to_a_public_answer_still_posts(monkeypatch):
    """The guard must not break ordinary delivery: a name that stays public
    is posted (the listener stands in for the public host)."""
    monkeypatch.setattr(app_module, "WEBHOOK_RETRY_DELAYS", (0,))
    _fake_dns(monkeypatch, "hooks.example.test", ["93.184.216.34"])
    monkeypatch.setattr(ssrf_guard, "allowed_hosts", lambda: {"127.0.0.1"})
    sent = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            assert ssrf_guard.active(), "the POST must run inside guarded()"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, content=None, headers=None):
            sent.append((url, content, headers.get("X-OpenShorts-Signature")))
            return type("R", (), {"status_code": 204})()

    monkeypatch.setattr(app_module.httpx, "Client", FakeClient)
    asyncio.run(app_module._deliver_webhook("https://hooks.example.test/h", b"{}", "s"))
    assert len(sent) == 1 and sent[0][2]
