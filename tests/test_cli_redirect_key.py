"""The CLI's API key never follows a redirect to another origin (audit H-10).

urllib copies every header, Authorization included, into a redirected
request. Local listeners only.
"""
import http.server
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cli"))
import openshorts_cli as cli  # noqa: E402


def _serve(handler):
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _recorder(seen):
    class Recorder(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass
    return Recorder


def _redirector(location):
    class Redirector(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/landed":
                return _recorder(SAME)(self.request, self.client_address, self.server)
            self.send_response(302)
            self.send_header("Location", location(self))
            self.end_headers()

        def log_message(self, *args):
            pass
    return Redirector


SAME = []


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENSHORTS_API_KEY", "osk_test_canary")


def test_key_is_not_forwarded_to_another_host(monkeypatch):
    seen = []
    target = _serve(_recorder(seen))
    origin = _serve(_redirector(lambda h: f"http://localhost:{target.server_port}/elsewhere"))
    monkeypatch.setenv("OPENSHORTS_API_URL", f"http://127.0.0.1:{origin.server_port}")
    try:
        status, _ = cli._request("GET", "/api/jobs/x")
    finally:
        origin.shutdown()
        target.shutdown()
    assert status == 200
    assert seen == [None], f"API key forwarded cross-host on redirect: {seen}"


def test_key_still_follows_a_same_origin_redirect(monkeypatch):
    seen = []
    target = _serve(_recorder(seen))
    # Same scheme, host and port: the redirect stays on the API itself.
    monkeypatch.setenv("OPENSHORTS_API_URL", f"http://127.0.0.1:{target.server_port}")

    class Same(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/landed":
                seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(302)
            self.send_header("Location", "/landed")
            self.end_headers()

        def log_message(self, *args):
            pass
    target.shutdown()
    origin = _serve(Same)
    monkeypatch.setenv("OPENSHORTS_API_URL", f"http://127.0.0.1:{origin.server_port}")
    try:
        status, _ = cli._request("GET", "/api/jobs/x")
    finally:
        origin.shutdown()
    assert status == 200
    assert seen == ["Bearer osk_test_canary"]
