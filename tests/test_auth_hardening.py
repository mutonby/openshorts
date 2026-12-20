"""Credentials that must stop where their grant stops: a scoped OAuth key
remembered by the owner check, an access token replaced by a refresh, a
media token of a banned account, a session JWT with no expiry."""
import asyncio

import pytest
from fastapi import HTTPException

import app as app_module
from cloud import auth, api_keys, owner_cache

OAUTH_KEY = "osk_" + "o" * 40


class _Req:
    def __init__(self, path, method="GET", auth_header=f"Bearer {OAUTH_KEY}"):
        self.method = method
        self.headers = {"Authorization": auth_header} if auth_header else {}
        self.cookies = {}

        class _U:
            pass
        self.url = _U()
        self.url.path = path


class _NoSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
def scoped_key(monkeypatch):
    """The real cloud user loader behind app's owner check, with an OAuth key
    of scope 'openshorts' that belongs to user u1."""
    calls = {"n": 0}

    async def _principal(raw):
        calls["n"] += 1
        return ("u1", "openshorts") if raw == OAUTH_KEY else None

    async def _load(session, user_id):
        return auth.CurrentUser(id=user_id, email="u1@example.com")

    monkeypatch.setattr(api_keys, "key_principal", _principal)
    monkeypatch.setattr(auth, "_load_current_user", _load)
    monkeypatch.setattr(auth.database, "session", lambda: _NoSession())
    monkeypatch.setattr(app_module, "get_current_user_optional", auth.get_current_user_optional)
    owner_cache.clear()
    yield calls
    owner_cache.clear()


def _owner(req):
    return asyncio.run(app_module._owner_id_from_request(req))


# --- 1. The owner check remembers the credential, not what it may reach ------

def test_scoped_key_in_scope_get_is_remembered(scoped_key):
    for _ in range(3):
        assert _owner(_Req("/api/status/j1")) == "u1"
    assert scoped_key["n"] == 1


def test_scoped_key_stays_refused_out_of_scope_after_an_in_scope_get(scoped_key):
    with pytest.raises(HTTPException) as e:
        _owner(_Req("/api/clip/j1/0/transcript"))
    assert e.value.status_code == 403
    assert _owner(_Req("/api/status/j1")) == "u1"          # remembered now
    for path in ("/api/clip/j1/0/transcript", "/api/clip/j1/0/edl"):
        with pytest.raises(HTTPException) as e:
            _owner(_Req(path))
        assert e.value.status_code == 403, path
    # The in-scope route still answers from memory.
    n = scoped_key["n"]
    assert _owner(_Req("/api/status/j1")) == "u1"
    assert scoped_key["n"] == n


def test_a_full_gate_never_serves_an_out_of_scope_route_from_memory(scoped_key, monkeypatch):
    import time
    monkeypatch.setattr(owner_cache, "OWNER_LOOKUP_WAIT", 0.05)
    _owner(_Req("/api/status/j1"))
    for k, v in list(owner_cache._entries.items()):
        owner_cache._entries[k] = (time.monotonic() - 1, *v[1:])   # stale, usable when busy

    async def _with_gate_full(req):
        gate = owner_cache._gate_now()
        for _ in range(owner_cache.OWNER_LOOKUP_CONCURRENCY):
            await gate.acquire()
        return await app_module._owner_id_from_request(req)
    assert asyncio.run(_with_gate_full(_Req("/api/status/j1"))) == "u1"
    owner_cache._gate = None
    with pytest.raises(HTTPException) as e:
        asyncio.run(_with_gate_full(_Req("/api/clip/j1/0/transcript")))
    assert e.value.status_code == 503      # asked to retry, never served
    owner_cache._gate = None


def test_a_hand_made_key_or_session_keeps_the_whole_api(monkeypatch):
    calls = {"n": 0}

    class _U:
        id = "u2"
        scope = None

    async def _from_request(request):
        calls["n"] += 1
        return _U()
    monkeypatch.setattr(app_module, "_user_from_request", _from_request)
    owner_cache.clear()
    for path in ("/api/status/j1", "/api/clip/j1/0/transcript", "/api/clip/j1/0/edl"):
        assert _owner(_Req(path, auth_header="Bearer jwt")) == "u2"
    assert calls["n"] == 1
    owner_cache.clear()
