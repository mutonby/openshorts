"""The managed Upload-Post account is shared by every cloud user.

- what Upload-Post says about the account itself (its key, plan, rate budget)
  or a failure on its side never reaches a caller: only the message about the
  caller's own request does; self-host keeps the vendor's words;
- a job record with no owner is refused in cloud, unless its folder or Project
  row names one;
- an erased account's profile is deleted with retries, and the admin is told
  if it still stands (its socials would stay connected to the managed account).
"""
import asyncio
import types
import uuid

import httpx
import pytest
from fastapi import HTTPException

import cloud.account as account
import cloud.alerts as alerts

app_module = pytest.importorskip("app")


def _reply(status, body):
    return httpx.Response(status, text=body)


# --- vendor errors -----------------------------------------------------------

@pytest.mark.parametrize("status", [401, 402, 403, 429, 500, 502])
def test_account_level_and_vendor_outage_replies_are_generic_in_cloud(monkeypatch, status):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    body = '{"message": "Plan Business of ops@example.com reached 5000 uploads"}'
    e = app_module._vendor_error(_reply(status, body))
    assert e.status_code == 503
    assert "example.com" not in str(e.detail) and "Plan" not in str(e.detail)


def test_a_request_level_message_reaches_the_caller_in_cloud(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    e = app_module._vendor_error(_reply(400, '{"message": "Video is too short for TikTok"}'))
    assert (e.status_code, e.detail) == (400, "Video is too short for TikTok")


def test_reconnect_needed_stays_a_409_in_cloud(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    e = app_module._vendor_error(_reply(400, '{"reauth_required": true, "message": "Reconnect TikTok"}'))
    assert (e.status_code, e.detail) == (409, "Reconnect TikTok")


def test_self_host_keeps_the_vendor_words(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    e = app_module._vendor_error(_reply(403, '{"message": "Your plan does not allow TikTok"}'))
    assert (e.status_code, e.detail) == (403, "Your plan does not allow TikTok")


def test_unexpected_post_errors_keep_their_text_in_the_log_in_cloud(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    e = app_module._post_failed(FileNotFoundError("/srv/output/x/clip.mp4"), "test")
    assert e.status_code == 500 and "/srv" not in e.detail
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    assert "/srv" in app_module._post_failed(FileNotFoundError("/srv/x"), "test").detail


def test_no_raw_vendor_text_left_in_the_social_routes():
    import inspect
    src = inspect.getsource(app_module)
    assert "Vendor API Error" not in src
    assert "Upload-Post Error: {response.text}" not in src


# --- ownerless records ---------------------------------------------------------

def _request():
    return types.SimpleNamespace(headers={}, method="POST")


def _assert(record):
    return asyncio.run(app_module._assert_job_owner(_request(), record))


def test_ownerless_record_is_refused_in_cloud(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))

    async def _caller(request):
        return "someone"

    async def _no_project(segment):
        return None, None

    monkeypatch.setattr(app_module, "_owner_id_from_request", _caller)
    monkeypatch.setattr(app_module, "_media_project", _no_project)
    for record in ({"user_id": None}, {}, None,
                   {"user_id": None, "output_dir": str(tmp_path / str(uuid.uuid4()))}):
        with pytest.raises(HTTPException) as e:
            _assert(record)
        assert e.value.status_code == 404


def test_ownerless_record_takes_its_owner_from_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    job_dir = tmp_path / str(uuid.uuid4())
    job_dir.mkdir()
    (job_dir / ".owner").write_text("owner-1")
    record = {"user_id": None, "output_dir": str(job_dir)}

    async def _owner(request):
        return "owner-1"

    async def _other(request):
        return "owner-2"

    monkeypatch.setattr(app_module, "_owner_id_from_request", _owner)
    _assert(record)                                    # the folder's owner gets in
    monkeypatch.setattr(app_module, "_owner_id_from_request", _other)
    with pytest.raises(HTTPException):
        _assert(record)


def test_a_folder_outside_the_output_dir_names_no_owner(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path / "output"))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ".owner").write_text("owner-1")
    assert asyncio.run(app_module._record_disk_owner({"output_dir": str(elsewhere)})) is None


def test_self_host_still_needs_no_owner(monkeypatch):
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    _assert({"user_id": None})


# --- erasure: the profile at Upload-Post ---------------------------------------

class _Session:
    def __init__(self, prof):
        self.prof = prof

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, model, key):
        return self.prof


def _erase_profile(monkeypatch, replies):
    calls, sent = [], []
    monkeypatch.setenv("MANAGED_UPLOAD_POST_API_KEY", "k")
    monkeypatch.setattr(account.database, "session",
                        lambda: _Session(types.SimpleNamespace(profile_username="os_abc")))
    monkeypatch.setattr(account, "PROFILE_DELETE_RETRY_DELAYS", (0.0, 0.0))
    it = iter(replies)

    def handler(request):
        calls.append(request.method)
        reply = next(it)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply)

    real = httpx.AsyncClient

    def client(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    async def _alert(subject, body, **kw):
        sent.append((subject, body))

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(alerts, "send_admin_alert", _alert)
    asyncio.run(account._delete_upload_post_profile(uuid.uuid4()))
    return calls, sent


def test_profile_delete_retries_until_it_goes(monkeypatch):
    calls, sent = _erase_profile(monkeypatch, [500, httpx.ConnectError("down"), 200])
    assert len(calls) == 3 and sent == []


def test_profile_already_gone_is_done(monkeypatch):
    calls, sent = _erase_profile(monkeypatch, [404])
    assert len(calls) == 1 and sent == []


def test_profile_left_behind_is_reported_without_personal_data(monkeypatch):
    calls, sent = _erase_profile(monkeypatch, [500, 500, 503])
    assert len(calls) == 3 and len(sent) == 1
    subject, body = sent[0]
    assert "os_abc" in body and "HTTP 503" in body
    assert "@" not in subject + body
