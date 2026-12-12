"""Self-host: only this computer, the private network once the owner opted
in, the same site and ALLOWED_ORIGINS may use the API from a browser
(local_origin.py)."""
import asyncio

import httpx
import pytest

import local_origin


@pytest.fixture(autouse=True)
def no_extra_origins(monkeypatch):
    for name in ("ALLOWED_ORIGINS", "ALLOWED_HOSTS", "LOCAL_ADMIN_HOSTS", "LOCAL_ALLOW_PRIVATE_NETWORK"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("origin", [
    "http://localhost:5175", "http://127.0.0.1:5176", "http://[::1]:8000", "",
])
def test_local_origins_are_allowed(origin):
    assert local_origin.origin_allowed(origin)


@pytest.mark.parametrize("origin", ["http://192.168.1.20:5175", "http://10.0.0.5", "https://172.20.3.4:443"])
def test_private_network_origins_need_the_owner_opt_in(origin, monkeypatch):
    # A router page, a captive portal or another device of a shared network
    # must not drive the API by default (audit F-02).
    assert not local_origin.origin_allowed(origin, host_header="localhost:8000")
    assert not __import__("re").match(local_origin.LOCAL_ORIGIN_RE, origin)
    monkeypatch.setenv("LOCAL_ALLOW_PRIVATE_NETWORK", "1")
    assert local_origin.origin_allowed(origin)
    assert __import__("re").match(local_origin.LOCAL_ORIGIN_RE, origin)


@pytest.mark.parametrize("origin", [
    "https://evil.example", "http://localhost.evil.example", "http://127.0.0.1.evil.example",
    "http://172.32.0.1", "http://192.169.0.1", "null",
])
def test_other_sites_are_refused(origin):
    assert not local_origin.origin_allowed(origin, host_header="localhost:8000")


def test_same_site_and_configured_origins(monkeypatch):
    # Same site counts only for a name the API answers to: under DNS rebinding
    # the page controls both the Origin and the Host (audit F-01).
    assert not local_origin.origin_allowed("https://clips.example.org", "clips.example.org")
    assert not local_origin.origin_allowed("https://clips.example.org", "backend:8000",
                                           forwarded_host="clips.example.org")
    monkeypatch.setenv("ALLOWED_HOSTS", "clips.example.org")
    assert local_origin.origin_allowed("https://clips.example.org", "clips.example.org")
    assert local_origin.origin_allowed("https://clips.example.org", "backend:8000",
                                       forwarded_host="clips.example.org")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://studio.example.org/")
    assert local_origin.origin_allowed("https://studio.example.org", "api.example.org")
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    assert local_origin.origin_allowed("https://anything.example", "api.example.org")


def _call(method, origin, path="/api/postiz/post"):
    app = pytest.importorskip("app")

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app),
                                     base_url="http://localhost:8000") as c:
            headers = {"Origin": origin} if origin else {}
            return await c.request(method, path, headers=headers, json={})
    return asyncio.run(go())


def test_a_form_from_another_site_never_reaches_a_route():
    app = pytest.importorskip("app")
    if app.BILLING_ENABLED:
        pytest.skip("self-host only")
    refused = _call("POST", "https://evil.example")
    assert refused.status_code == 403 and "ALLOWED_ORIGINS" in refused.text
    # The dashboard itself, and clients that send no Origin (curl, agents),
    # reach the route as before (here: its own validation error).
    assert _call("POST", "http://localhost:5175").status_code != 403
    assert _call("POST", "").status_code != 403


def test_cross_site_reads_get_no_cors_grant():
    app = pytest.importorskip("app")
    if app.BILLING_ENABLED:
        pytest.skip("self-host only")
    evil = _call("GET", "https://evil.example", "/api/config")
    assert "access-control-allow-origin" not in evil.headers
    ok = _call("GET", "http://localhost:5175", "/api/config")
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5175"
