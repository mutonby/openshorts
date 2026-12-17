"""Every API answer says its type is final; an https deployment also says so
about its scheme."""
import asyncio

import security_headers


def _run(hsts, app_headers=()):
    sent = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": list(app_headers)})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message):
        sent.append(message)

    mw = security_headers.SecurityHeaders(app, hsts=hsts)
    asyncio.run(mw({"type": "http", "path": "/x"}, None, send))
    return dict(sent[0]["headers"]), sent


def test_nosniff_always_and_hsts_only_on_https():
    headers, sent = _run(hsts=False)
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert b"strict-transport-security" not in headers
    assert sent[1]["body"] == b"ok"
    headers, _ = _run(hsts=True)
    assert headers[b"strict-transport-security"].startswith(b"max-age=")


def test_a_header_the_route_set_is_left_alone():
    headers, _ = _run(hsts=True, app_headers=[(b"Strict-Transport-Security", b"max-age=5")])
    assert headers[b"Strict-Transport-Security"] == b"max-age=5"
    assert b"strict-transport-security" not in headers


def test_other_scopes_pass_through():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])
    asyncio.run(security_headers.SecurityHeaders(app)({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]
