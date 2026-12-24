"""Self-host answers the browser's own dashboard and programs, not the page of
another web site (local_origin.py)."""
import asyncio

import httpx
import pytest

import local_origin

SITE = "https://site.example"


def _headers(**kw):
    return {k.replace("_", "-"): v for k, v in kw.items()}


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "backend:8000",
                                  "192.168.1.20:8000"])
@pytest.mark.parametrize("origin", [SITE, "null"])
def test_another_site_is_refused(host, origin):
    assert local_origin.refuses(_headers(host=host, origin=origin, sec_fetch_site="cross-site"))


@pytest.mark.parametrize("headers", [
    # The dashboard through its own proxy, on this machine or behind a domain.
    _headers(host="backend:8000", origin="http://localhost:5175", sec_fetch_site="same-origin"),
    _headers(host="backend:8000", origin="https://shorts.example.com", sec_fetch_site="same-origin"),
    # The dashboard talking to the API directly, under either name of the machine.
    _headers(host="localhost:8000", origin="http://localhost:5175", sec_fetch_site="same-site"),
    _headers(host="localhost:8000", origin="http://127.0.0.1:5175", sec_fetch_site="cross-site"),
    _headers(host="localhost:8000", origin="http://192.168.1.5:5175", sec_fetch_site="cross-site"),
    _headers(host="localhost:8000", origin="http://studio.local:5175", sec_fetch_site="cross-site"),
    # Over plain http on a network the browser does not say where it comes from:
    # the dashboard, at the machine's address or behind a proxy that does not
    # pass the name it was asked for.
    _headers(host="192.168.1.20:8000", origin="http://192.168.1.20:5175"),
    _headers(host="192.168.1.20:8000", origin="http://shorts.example.com"),
    # A dashboard and an API with public names of their own.
    _headers(host="api.example.com", origin="https://panel.example.org", sec_fetch_site="cross-site"),
    # curl, n8n, MCP clients; a link somebody clicks.
    _headers(host="localhost:8000"),
    _headers(host="localhost:8000", sec_fetch_site="cross-site", sec_fetch_mode="navigate"),
])
def test_everybody_else_is_answered(headers):
    assert not local_origin.refuses(headers)


def test_a_dashboard_on_another_domain_behind_a_proxy(monkeypatch):
    """The API's proxy sends its own target as Host: named on the list, or with
    the Host passed on, the dashboard is answered (README)."""
    asked = dict(origin="https://panel.example.org", sec_fetch_site="cross-site")
    assert local_origin.refuses(_headers(host="localhost:8000", **asked))
    assert not local_origin.refuses(_headers(host="api.example.com", **asked))
    monkeypatch.setenv("SELF_HOST_ORIGINS", "https://panel.example.org")
    assert not local_origin.refuses(_headers(host="localhost:8000", **asked),
                                    local_origin.allowed_origins())


def test_a_site_on_the_list_is_let_in(monkeypatch):
    monkeypatch.setenv("SELF_HOST_ORIGINS", " https://Site.example/ ,https://other.example")
    assert not local_origin.refuses(
        _headers(host="localhost:8000", origin=SITE, sec_fetch_site="cross-site"),
        local_origin.allowed_origins())


def test_the_app_checks_every_route():
    app_module = pytest.importorskip("app")
    if app_module.BILLING_ENABLED:
        pytest.skip("self-host only")

    async def _go(method, path, **headers):
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as c:
            return await c.request(method, path, headers={k.replace("_", "-"): v
                                                          for k, v in headers.items()},
                                   content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}')
    web = {"Origin": SITE, "Sec_Fetch_Site": "cross-site"}
    panel = {"Origin": "http://localhost:5175", "Sec_Fetch_Site": "same-site"}
    assert asyncio.run(_go("POST", "/mcp", **web)).status_code == 403
    assert asyncio.run(_go("GET", "/api/config", **web)).status_code == 403
    preflight = asyncio.run(_go("OPTIONS", "/api/process",
                                Access_Control_Request_Method="POST", **web))
    assert preflight.status_code == 403
    assert "access-control-allow-origin" not in preflight.headers
    assert asyncio.run(_go("POST", "/mcp", **panel)).status_code == 200
    assert asyncio.run(_go("POST", "/mcp")).status_code == 200
    assert asyncio.run(_go("GET", "/api/config", **panel)).status_code == 200
