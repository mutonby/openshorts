"""A sign-in link opened where another account is signed in (cloud/auth.py)."""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("jwt")

from cloud import auth  # noqa: E402


@pytest.fixture()
def link(monkeypatch):
    """One unused link of ``b@example.com``, whose account exists."""
    row = SimpleNamespace(used_at=None, email="b@example.com",
                          expires_at=datetime.now(timezone.utc) + timedelta(minutes=5))
    user = SimpleNamespace(id="user-b", email="b@example.com", ban_reason=None, banned_at=None,
                           last_login_at=None)

    class _Session:
        async def execute(self, stmt):
            found = row if "magic_link" in str(stmt) else user
            return SimpleNamespace(scalar_one_or_none=lambda: found)

        def begin(self):
            return self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    async def _load(session, uid):
        return SimpleNamespace(entitled=False)

    monkeypatch.setattr(auth.database, "session", _Session)
    monkeypatch.setattr(auth, "_load_current_user", _load)
    monkeypatch.setattr(auth, "issue_jwt", lambda uid, email: "jwt-of-" + uid)
    monkeypatch.setattr(auth.evidence, "record_event", lambda **k: None)
    return row


def _verify(**body):
    return asyncio.run(auth.verify_magic_link(auth.MagicVerifyRequest(token="t", **body)))


def test_a_link_for_another_account_is_not_used_until_the_person_says_so(link):
    asked = _verify(signed_in_as="a@example.com")
    assert asked == {"token": None, "user": {"email": "b@example.com"}}
    assert link.used_at is None
    # Cancelled: opening the same link later still signs in.
    assert _verify()["token"] == "jwt-of-user-b"
    assert link.used_at is not None


@pytest.mark.parametrize("body", [{}, {"signed_in_as": None}, {"signed_in_as": "B@example.com"}])
def test_nobody_else_signed_in_goes_straight_in(link, body):
    out = _verify(**body)
    assert out["token"] == "jwt-of-user-b" and out["user"]["id"] == "user-b"
    assert link.used_at is not None


def test_a_used_link_says_so_to_everyone(link):
    link.used_at = datetime.now(timezone.utc)
    for body in ({}, {"signed_in_as": "a@example.com"}):
        with pytest.raises(auth.HTTPException) as e:
            _verify(**body)
        assert e.value.status_code == 400
