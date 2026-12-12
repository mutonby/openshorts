"""Audit F-01 / F-02 / F-03 / F-04 / F-11: the self-host API answers only to
its own host names, private-network origins need the owner's opt-in, compose
peers can administer through LOCAL_ADMIN_PEERS, a damaged store never stops the
API, and a storefront origin saved by mistake cannot lock the owner out."""
import asyncio
import os
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import local_origin
import local_store
from local_store import Store

ENV = ("ALLOWED_ORIGINS", "ALLOWED_HOSTS", "LOCAL_ADMIN_HOSTS", "LOCAL_ALLOW_PRIVATE_NETWORK",
       "LOCAL_ADMIN_PEERS", "LOCAL_ALLOW_REMOTE_ADMIN", "LOCAL_ADMIN_ORIGINS", "LOCAL_STATE_DIR")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    local_store._PEER_CACHE.clear()


def guarded_app():
    app = FastAPI()

    @app.get("/api/jobs")
    def jobs():
        return {"jobs": []}

    @app.post("/api/process")
    def process():
        return {"ran": True}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/internal/worker/claim")
    def claim():
        return {"claimed": True}

    app.add_middleware(local_origin.OriginGuard)
    return app


def call(app, method, path, host, origin=None, peer="127.0.0.1"):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 123)),
                                     base_url="http://localhost") as client:
            headers = {"Host": host}
            if origin:
                headers["Origin"] = origin
            return await client.request(method, path, headers=headers)
    return asyncio.run(run())


def test_a_rebinding_host_never_reaches_a_route():
    app = guarded_app()
    read = call(app, "GET", "/api/jobs", "rebind.example:8000")
    write = call(app, "POST", "/api/process", "rebind.example:8000", origin="http://rebind.example:8000")
    assert read.status_code == 403 and write.status_code == 403
    assert "ALLOWED_HOSTS" in read.text and "ran" not in write.text


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8010", "127.0.0.5", "[::1]:8000",
                                  "backend:8000", "openshorts.internal", "localhost."])
def test_this_install_s_own_names_are_answered(host):
    assert call(guarded_app(), "GET", "/api/jobs", host).status_code == 200


def test_private_addresses_and_lan_names_need_configuration(monkeypatch):
    app = guarded_app()
    assert call(app, "GET", "/api/jobs", "192.168.1.5:8000").status_code == 403
    assert call(app, "GET", "/api/jobs", "mypc.lan:8000").status_code == 403
    monkeypatch.setenv("LOCAL_ALLOW_PRIVATE_NETWORK", "1")
    assert call(app, "GET", "/api/jobs", "192.168.1.5:8000").status_code == 200
    assert call(app, "GET", "/api/jobs", "203.0.113.9:8000").status_code == 403
    monkeypatch.setenv("ALLOWED_HOSTS", "mypc.lan")
    assert call(app, "GET", "/api/jobs", "mypc.lan:8000").status_code == 200
    monkeypatch.delenv("ALLOWED_HOSTS")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://studio.example.org")
    assert call(app, "GET", "/api/jobs", "studio.example.org").status_code == 200


@pytest.mark.parametrize("host", ["", "user@localhost", "localhost:bad", "localhost/x"])
def test_malformed_hosts_are_refused(host):
    assert not local_origin.host_allowed(host)


def test_health_and_the_worker_token_routes_are_exempt():
    app = guarded_app()
    assert call(app, "GET", "/health", "10.0.1.5:8000").status_code == 200
    assert call(app, "POST", "/internal/worker/claim", "api.example.org").status_code == 200


def test_a_websocket_to_a_foreign_host_is_closed_before_accept():
    sent = []

    async def inner(scope, receive, send):
        sent.append("reached")

    async def run():
        async def send(message):
            sent.append(message)
        await local_origin.OriginGuard(inner)({"type": "websocket", "path": "/api/local/obs-replays/voice",
                                               "headers": [(b"host", b"rebind.example")]}, None, send)
    asyncio.run(run())
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_the_real_app_refuses_a_rebinding_host_and_keeps_its_own_names():
    app = pytest.importorskip("app")
    if app.BILLING_ENABLED:
        pytest.skip("self-host only")

    async def get(host):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://localhost") as c:
            return await c.get("/api/config", headers={"Host": host})
    assert asyncio.run(get("rebind.example:8000")).status_code == 403
    for host in ("localhost:8000", "backend:8000", "openshorts.internal"):
        assert asyncio.run(get(host)).status_code == 200


# --- F-03: compose peers through LOCAL_ADMIN_PEERS ------------------------------

def req(host, peer, **headers):
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers={"host": host, **headers})


def test_a_compose_dashboard_peer_administers_only_when_named(monkeypatch):
    compose = req("backend:8000", "172.18.0.3", origin="http://localhost:5175")
    with pytest.raises(HTTPException):
        local_store.require_local_admin(compose)
    monkeypatch.setattr(local_store.socket, "getaddrinfo",
                        lambda name, port: [(2, 1, 6, "", ("172.18.0.3", 0))] if name == "frontend" else [])
    monkeypatch.setenv("LOCAL_ADMIN_PEERS", "frontend")
    monkeypatch.setenv("LOCAL_ADMIN_HOSTS", "backend")
    local_store.require_local_admin(compose)
    # Another container, a forwarded request or a foreign origin still cannot.
    for refused in (req("backend:8000", "172.18.0.9"),
                    req("backend:8000", "172.18.0.3", **{"x-forwarded-for": "127.0.0.1"}),
                    req("backend:8000", "172.18.0.3", origin="http://192.168.1.5:5175")):
        with pytest.raises(HTTPException):
            local_store.require_local_admin(refused)


def test_trusted_peers_accept_networks_and_ignore_names_that_do_not_resolve(monkeypatch):
    def fail(name, port):
        raise OSError("no such name")
    monkeypatch.setattr(local_store.socket, "getaddrinfo", fail)
    monkeypatch.setenv("LOCAL_ADMIN_PEERS", "nowhere, 172.18.0.0/16")
    assert local_store.trusted_peer("172.18.4.4")
    assert not local_store.trusted_peer("10.0.0.1")
    assert not local_store.trusted_peer("not-an-address")


# --- F-04: a damaged store -------------------------------------------------------

def _corrupt(store):
    store.put("settings", "desktop", {"keep_projects": True})
    for name in ("state.sqlite3-wal", "state.sqlite3-shm"):
        try:
            os.remove(store.directory / name)
        except FileNotFoundError:
            pass
    with open(store.path, "r+b") as f:
        f.write(b"NOT A SQLITE DATABASE" * 10)
    local_store._verified.clear()


def test_a_damaged_store_is_kept_aside_and_the_api_goes_on(tmp_path, capsys):
    import local_settings
    from local_public_boundary import OwnerSurfaceGuard
    store = Store(tmp_path)
    _corrupt(store)
    local_settings.load_environment(tmp_path)              # no exception
    reached = []

    async def inner(scope, receive, send):
        reached.append(scope["path"])
    asyncio.run(OwnerSurfaceGuard(inner, lambda: tmp_path)({"type": "http", "path": "/api/process",
                                                            "headers": []}, None, None))
    assert reached == ["/api/process"]
    kept = [p for p in store.directory.iterdir() if p.name.startswith("state.sqlite3.corrupt-")]
    assert kept and kept[0].read_bytes().startswith(b"NOT A SQLITE")
    assert Store(tmp_path).get("settings", "desktop") is None   # a fresh store
    Store(tmp_path).put("settings", "desktop", {"keep_projects": False})
    assert "kept as" in capsys.readouterr().out


def test_damage_found_after_this_process_checked_is_recovered_on_open(tmp_path):
    store = Store(tmp_path)
    store.put("a", "b", {"c": 1})
    assert str(store.path) in local_store._verified
    with open(store.path, "r+b") as f:
        f.write(b"garbage" * 20)
    for name in ("state.sqlite3-wal", "state.sqlite3-shm"):
        try:
            os.remove(store.directory / name)
        except FileNotFoundError:
            pass
    assert Store(tmp_path).get("a", "b") is None
    assert any(p.name.startswith("state.sqlite3.corrupt-") for p in store.directory.iterdir())


def test_a_locked_store_is_not_damage(tmp_path):
    store = Store(tmp_path)
    store.put("a", "b", {"c": 1})
    assert local_store._damage(store.path) is None
    assert not local_store._corrupt(sqlite3.OperationalError("database is locked"))


# --- F-11: storefront origin -----------------------------------------------------

def owner_app(out):
    import local_marketplace_public
    from local_public_boundary import OwnerSurfaceGuard
    app = FastAPI()
    app.include_router(local_marketplace_public.build_owner_router(lambda: out))

    @app.get("/gallery")
    def gallery():
        return {"gallery": "served"}
    app.add_middleware(OwnerSurfaceGuard, output_dir=lambda: out)
    return app


def owner_call(app, method, path, body=None, peer="127.0.0.1", host="localhost:8099"):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 5000)),
                                     base_url=f"http://{host}") as client:
            return await client.request(method, path, json=body)
    return asyncio.run(run())


def test_the_storefront_cannot_be_saved_on_the_owner_s_own_address(tmp_path):
    app = owner_app(tmp_path)
    saved = owner_call(app, "PUT", "/api/local/marketplace/settings",
                       {"public_enabled": True, "public_base_url": "http://localhost:8099"})
    assert saved.status_code == 400 and "own address" in saved.text
    assert owner_call(app, "GET", "/api/local/marketplace/settings").status_code == 200


def test_a_saved_lockout_can_be_undone_from_this_computer_and_covers_every_path(tmp_path):
    Store(tmp_path).put("marketplace_settings", "public",
                        {"public_enabled": True, "public_base_url": "http://localhost:8099"})
    app = owner_app(tmp_path)
    assert owner_call(app, "GET", "/gallery").status_code == 403
    assert owner_call(app, "GET", "/api/local/marketplace/settings", peer="192.168.1.66").status_code == 403
    undo = owner_call(app, "PUT", "/api/local/marketplace/settings", {"public_enabled": False})
    assert undo.status_code == 200
    assert owner_call(app, "GET", "/gallery").status_code == 200
