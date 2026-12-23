"""Credentials that must stop where their grant stops: a scoped OAuth key
remembered by the owner check, an access token replaced by a refresh, a
media token of a banned account, a session JWT with no expiry."""
import asyncio
from types import SimpleNamespace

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


# --- 3. A media token stops with its account --------------------------------

class _BanRows:
    """cloud.database.session() stand-in answering the ban_reason query."""

    def __init__(self, state):
        self.state = state

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, _stmt):
        from types import SimpleNamespace
        self.state["queries"] += 1
        if self.state.get("error"):
            raise RuntimeError("db down")
        row = self.state["row"]
        return SimpleNamespace(first=lambda: row)


UID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def media_users(monkeypatch):
    from cloud import database as cloud_db
    state = {"row": (None,), "queries": 0}
    monkeypatch.setattr(cloud_db, "session", lambda: _BanRows(state))
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    app_module._media_user_cache.clear()
    owner_cache.clear()
    yield state
    app_module._media_user_cache.clear()
    owner_cache.clear()


def _active(uid=UID):
    return asyncio.run(app_module._media_user_active(uid))


def test_media_token_user_is_checked_once_per_ttl(media_users):
    assert _active() and _active()
    assert media_users["queries"] == 1


def test_a_ban_stops_the_media_token_at_once(media_users):
    assert _active()
    media_users["row"] = ("spam",)            # support bans the account...
    owner_cache.forget_user(UID)              # ...which forgets the user
    assert not _active()


def test_an_erased_or_unknown_account_has_no_media(media_users):
    media_users["row"] = None
    assert not _active()
    assert not _active("not-a-uuid")


def test_a_database_error_keeps_the_last_answer_or_refuses(media_users):
    media_users["error"] = True
    assert not _active()                      # nothing known: refuse
    media_users["error"] = False
    assert _active()
    import time
    app_module._media_user_cache[UID] = (time.monotonic() - 1, True)
    media_users["error"] = True
    assert _active()                          # stale but known: keep serving


# --- 4. A session JWT always expires ----------------------------------------

SECRET_JWT = "test-jwt-secret-" + "x" * 32

def test_a_session_jwt_without_expiry_or_subject_is_refused(monkeypatch):
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone
    monkeypatch.setenv("JWT_SECRET", SECRET_JWT)
    issued = auth.issue_jwt(UID, "u@example.com")
    assert auth._decode_jwt(issued)["sub"] == UID
    forever = pyjwt.encode({"sub": UID, "email": "u@example.com"}, SECRET_JWT,
                           algorithm=auth.JWT_ALGO)
    assert auth._decode_jwt(forever) is None
    nobody = pyjwt.encode({"exp": datetime.now(timezone.utc) + timedelta(days=1)},
                          SECRET_JWT, algorithm=auth.JWT_ALGO)
    assert auth._decode_jwt(nobody) is None
    expired = pyjwt.encode({"sub": UID, "exp": datetime.now(timezone.utc) - timedelta(seconds=5)},
                           SECRET_JWT, algorithm=auth.JWT_ALGO)
    assert auth._decode_jwt(expired) is None


def test_a_session_ends_when_its_account_moves_to_another_address(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", SECRET_JWT)
    now_has = {"email": "u@example.com"}

    async def _load(session, user_id):
        return auth.CurrentUser(id=user_id, email=now_has["email"])

    monkeypatch.setattr(auth, "_load_current_user", _load)
    monkeypatch.setattr(auth.database, "session", lambda: _NoSession())
    token = auth.issue_jwt(UID, "U@example.com")

    def who(method):
        req = SimpleNamespace(method=method, url=SimpleNamespace(path="/api/me"),
                              headers={"Authorization": f"Bearer {token}"})
        return asyncio.run(auth.get_current_user_optional(req))

    for method in ("GET", "POST", "GET"):          # read, written, remembered
        assert who(method).email == "u@example.com"
    now_has["email"] = "new@example.com"
    auth.forget_current_user(UID)
    for method in ("GET", "POST", "GET"):
        assert who(method) is None
    auth.forget_current_user(UID)


# --- 7. A missing job and someone else's job get the same answer -------------

def test_missing_and_foreign_jobs_are_indistinguishable(monkeypatch, tmp_path):
    import uuid
    import httpx
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))

    async def _caller(request):
        return "someone"

    async def _nothing(*a, **kw):
        return None

    monkeypatch.setattr(app_module, "_owner_id_from_request", _caller)
    monkeypatch.setattr(app_module, "_ensure_job_files", _nothing)
    monkeypatch.setattr(app_module, "require_managed_entitlement", _nothing)
    foreign, missing = str(uuid.uuid4()), str(uuid.uuid4())
    app_module.jobs[foreign] = {"user_id": "owner-1", "status": "completed", "logs": [],
                                "output_dir": str(tmp_path / foreign)}

    def _ask(job_id):
        async def _do():
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                return [await c.get(f"/api/status/{job_id}"),
                        await c.get(f"/api/clip/{job_id}/0/transcript"),
                        await c.post("/api/subtitle", json={"job_id": job_id, "clip_index": 0})]
        return [(r.status_code, r.json()) for r in asyncio.run(_do())]
    try:
        theirs, nobodys = _ask(foreign), _ask(missing)
    finally:
        app_module.jobs.pop(foreign, None)
    assert theirs == nobodys
    assert all(answer == (404, {"detail": "Not found"}) for answer in theirs)
