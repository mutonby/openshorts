"""Affiliate referrals: only a new customer the affiliate brought is one, and
nothing about them can break a sign-up or a sale (cloud/affiliates.py)."""
import asyncio
import os
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cloud import affiliates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOW = datetime.now(timezone.utc)
_A = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _ulid(when: datetime) -> str:
    millis, head = int(when.timestamp() * 1000), ""
    for _ in range(10):
        head, millis = _A[millis % 32] + head, millis // 32
    return head + "A" * 16


def test_click_time_reads_the_portals_clock():
    when = NOW - timedelta(days=3)
    assert abs(affiliates.click_time(_ulid(when)) - when) < timedelta(milliseconds=2)


@pytest.mark.parametrize("click,created,ok", [
    (NOW - timedelta(minutes=5), NOW, True),
    (NOW - timedelta(days=59), NOW, True),
    (NOW - timedelta(days=61), NOW, False),          # outside the window
    (NOW, NOW - timedelta(minutes=10), False),       # the account came first
    (NOW, NOW - timedelta(seconds=30), True),        # a browser clock a bit fast
    (None, NOW, False),
    (NOW, None, False),
])
def test_only_accounts_created_after_the_click(click, created, ok):
    assert affiliates.is_referral(click, created) is ok


def test_the_window_is_the_one_the_page_states():
    data = open(os.path.join(ROOT, "dashboard/seo/data.js")).read()
    script = open(os.path.join(ROOT, "dashboard/src/lib/affiliate.js")).read()
    assert int(re.search(r"cookieDays: (\d+)", data).group(1)) == affiliates.COOKIE_DAYS
    assert int(re.search(r"COOKIE_DAYS = (\d+)", script).group(1)) == affiliates.COOKIE_DAYS


def test_a_failed_read_never_stops_the_sale():
    class Broken:
        def begin_nested(self):
            raise RuntimeError("no such table")
    assert asyncio.run(affiliates.customer_metadata(Broken(), "u")) == {}


# --------------------------------------------------------------------------- #
# Against Postgres
# --------------------------------------------------------------------------- #
DB_URL = os.environ.get("TEST_DATABASE_URL")
try:
    import asyncpg  # noqa: F401
    _HAVE_ASYNCPG = True
except ImportError:
    _HAVE_ASYNCPG = False

needs_db = pytest.mark.skipif(not (DB_URL and _HAVE_ASYNCPG),
                              reason="TEST_DATABASE_URL (Postgres) and asyncpg needed")


@pytest.fixture
def db():
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool
    from cloud import database, models  # noqa: F401

    engine = create_async_engine(DB_URL, poolclass=NullPool)

    async def init():
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS citext"))
            await conn.run_sync(database.Base.metadata.drop_all)
            await conn.run_sync(database.Base.metadata.create_all)
    asyncio.run(init())
    saved = database._engine, database._sessionmaker
    database._engine = engine
    database._sessionmaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    yield database
    database._engine, database._sessionmaker = saved
    asyncio.run(engine.dispose())


async def _user(db, email="ada@example.com", age=timedelta(minutes=1)):
    from cloud.models import User
    async with db.session() as s:
        u = User(email=email, created_at=NOW - age)
        s.add(u)
        await s.commit()
        return u.id


@pytest.fixture
def signed_in(monkeypatch):
    who = {}

    async def _me(request, *a):
        return SimpleNamespace(id=who["id"], email="x")
    monkeypatch.setattr(affiliates, "get_session_user_required", _me)
    return who


async def _report(**kw):
    kw = {"code": "ada42", "click_id": _ulid(NOW - timedelta(hours=1)), **kw}
    return (await affiliates.record_referral(affiliates.ReferralPayload(**kw), None))["recorded"]


async def _row(db, uid):
    from cloud.models import AffiliateReferral
    async with db.session() as s:
        return await s.get(AffiliateReferral, uid)


@needs_db
def test_a_new_account_is_credited_once(db, signed_in):
    async def go():
        uid = signed_in["id"] = await _user(db)
        assert await _report() is True
        assert await _report(code="OTHER") is False
        row = await _row(db, uid)
        assert row.code == "ADA42" and len(row.click_id) == 26
    asyncio.run(go())


@needs_db
def test_a_click_without_an_id_is_dated_by_the_browser(db, signed_in):
    """The portal was down: the code alone still counts."""
    async def go():
        uid = signed_in["id"] = await _user(db)
        assert await _report(click_id="", clicked_at=int(NOW.timestamp()) - 600) is True
        assert (await _row(db, uid)).click_id is None
    asyncio.run(go())


@needs_db
@pytest.mark.parametrize("age,payload", [
    (timedelta(minutes=30), {"click_id": _ulid(NOW - timedelta(minutes=5))}),  # had an account
    (timedelta(days=30), {"click_id": _ulid(NOW - timedelta(days=40))}),       # not a sign-up
    (timedelta(minutes=1), {"code": "<script>"}),
    (timedelta(minutes=1), {"click_id": "", "clicked_at": None}),
    (timedelta(minutes=1), {"click_id": "", "clicked_at": 10 ** 17}),
])
def test_refused(db, signed_in, age, payload):
    async def go():
        uid = signed_in["id"] = await _user(db, age=age)
        assert await _report(**payload) is False
        assert await _row(db, uid) is None
    asyncio.run(go())


@needs_db
def test_an_address_that_erased_its_account_is_not_new(db, signed_in):
    async def go():
        from cloud.account import email_fingerprint
        from cloud.models import AccountDeletion
        signed_in["id"] = await _user(db)
        async with db.session() as s:
            s.add(AccountDeletion(former_user_id="x", email_sha256=email_fingerprint("ada@example.com")))
            await s.commit()
        assert await _report() is False
    asyncio.run(go())


@needs_db
def test_the_stripe_customer_carries_the_affiliate(db, signed_in, monkeypatch):
    billing = pytest.importorskip("cloud.billing")  # needs the stripe SDK
    made = []

    def _create(**kw):
        made.append(kw["metadata"])
        return SimpleNamespace(id=f"cus_{len(made)}")
    monkeypatch.setattr(billing.stripe, "Customer", SimpleNamespace(create=_create))

    async def go():
        brought = signed_in["id"] = await _user(db)
        await _report()
        alone = await _user(db, "bob@example.com")
        for uid in (brought, brought, alone):
            await billing.ensure_stripe_customer(uid, "x@example.com")
        # An unreadable referral (its table is gone) sells without it, in the
        # same transaction that stores the customer id.
        from sqlalchemy import text
        carol = await _user(db, "carol@example.com")
        async with db.session() as s:
            await s.execute(text("DROP TABLE affiliate_referrals"))
            await s.commit()
        assert await billing.ensure_stripe_customer(carol, "x@example.com") == "cus_3"
        assert await billing.ensure_stripe_customer(carol, "x@example.com") == "cus_3"
        return str(brought), str(alone), str(carol)
    brought, alone, carol = asyncio.run(go())
    assert [m["user_id"] for m in made] == [brought, alone, carol]
    assert made[0]["affiliate_code"] == "ADA42" and len(made[0]["affiliate_click_id"]) == 26
    assert "affiliate_code" not in made[1] and "affiliate_code" not in made[2]
