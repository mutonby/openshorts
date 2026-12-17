"""An MCP tool call reaches the REST API in-process: it must arrive with the
caller's address, not 127.0.0.1 (the per-network rules would see one user)."""
import asyncio
import types

import pytest

fastapi = pytest.importorskip("fastapi")
mcp_server = pytest.importorskip("mcp_server")


def _seen_by_the_inner_call(request_client):
    app = fastapi.FastAPI()

    @app.get("/whoami")
    async def whoami(request: fastapi.Request):
        return {"host": request.client.host if request.client else None}

    request = types.SimpleNamespace(app=app, headers={}, client=request_client)

    async def go():
        async with mcp_server._client(request) as client:
            return (await client.get("/whoami")).json()["host"]
    return asyncio.run(go())


def test_the_inner_request_carries_the_callers_address():
    peer = types.SimpleNamespace(host="203.0.113.77", port=41234)
    assert _seen_by_the_inner_call(peer) == "203.0.113.77"


def test_without_a_peer_it_is_the_loopback_as_before():
    assert _seen_by_the_inner_call(None) == "127.0.0.1"
