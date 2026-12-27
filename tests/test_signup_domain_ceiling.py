"""Email sign-ups stop at a few per domain per week.

Temp-mail fronts now come as a new domain every few days, with their own
mail.<domain> on a fresh server: no list knows them in advance. A real custom
domain almost never brings more than a couple of email sign-ups a week.
"""
import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("jwt")
from cloud import auth, email_policy as ep  # noqa: E402

UTC = timezone.utc


@pytest.mark.parametrize("email", [
    "a@gmail.com", "a@outlook.com", "a@gmx.de", "a@proton.me",
    "a@mit.edu", "a@cs.ox.ac.uk", "a@unam.edu.mx", "a@agency.gov",
])
def test_mailbox_providers_and_schools_are_exempt(email):
    assert not ep.signup_velocity_applies(email)


@pytest.mark.parametrize("email", ["a@datingbomb.com", "a@mycompany.io", "a@education.com"])
def test_other_domains_are_counted(email):
    assert ep.signup_velocity_applies(email)


def test_the_droplet_behind_the_current_fronts_is_listed():
    assert "134.199.179.253" in ep._DISPOSABLE_MX_IPS


class _Count:
    def __init__(self, n=0, boom=False):
        self.n, self.boom, self.statements = n, boom, []

    def session(self):
        outer = self

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            async def execute(self, stmt):
                if outer.boom:
                    raise RuntimeError("db down")
                outer.statements.append(stmt)

                class _R:
                    def scalar_one(self):
                        return outer.n
                return _R()
        return _S()


def _full(monkeypatch, email, n=0, boom=False):
    db = _Count(n, boom)
    monkeypatch.setattr(auth.database, "session", db.session)
    return asyncio.run(auth._domain_signups_full(email)), db


def test_the_ceiling(monkeypatch):
    below, _ = _full(monkeypatch, "new@datingbomb.com", ep.DOMAIN_SIGNUPS_PER_WEEK - 1)
    at, _ = _full(monkeypatch, "new@datingbomb.com", ep.DOMAIN_SIGNUPS_PER_WEEK)
    assert below is False and at is True


def test_exempt_domains_are_not_even_counted(monkeypatch):
    full, db = _full(monkeypatch, "new@gmail.com", 10_000)
    assert full is False and db.statements == []


def test_a_count_that_fails_never_refuses(monkeypatch):
    full, _ = _full(monkeypatch, "new@datingbomb.com", boom=True)
    assert full is False


DB_URL = os.environ.get("TEST_DATABASE_URL")
try:
    import asyncpg  # noqa: F401
    _HAVE_ASYNCPG = True
except ImportError:
    _HAVE_ASYNCPG = False


@pytest.mark.skipif(not (DB_URL and _HAVE_ASYNCPG),
                    reason="TEST_DATABASE_URL (Postgres) and asyncpg needed")
def test_the_real_count_matches_the_domain_exactly():
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool
    from cloud import database, models
    from cloud.models import User

    tag = uuid.uuid4().hex[:8]
    domain = f"front_{tag}.com"          # "_" must not match any character
    now = datetime.now(UTC)

    async def run():
        engine = create_async_engine(DB_URL, poolclass=NullPool)
        saved = database._engine, database._sessionmaker
        database._engine = engine
        database._sessionmaker = async_sessionmaker(engine, expire_on_commit=False,
                                                    class_=AsyncSession)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS citext"))
                await conn.run_sync(models.Base.metadata.create_all)
            async with database.session() as s:
                async with s.begin():
                    for i in range(ep.DOMAIN_SIGNUPS_PER_WEEK - 1):
                        s.add(User(email=f"u{i}@{domain}"))
                    # Not counted: Google accounts, older ones, look-alike domains.
                    s.add(User(email=f"g@{domain}", google_sub=f"g-{tag}"))
                    s.add(User(email=f"old@{domain}", created_at=now - timedelta(days=8)))
                    s.add(User(email=f"x@frontx{tag}.com"))
                    s.add(User(email=f"y@sub.{domain}"))
            before = await auth._domain_signups_full(f"next@{domain}")
            async with database.session() as s:
                async with s.begin():
                    s.add(User(email=f"last@{domain.upper()}"))
            after = await auth._domain_signups_full(f"next@{domain}")
            return before, after
        finally:
            database._engine, database._sessionmaker = saved
            await engine.dispose()

    before, after = asyncio.run(run())
    assert before is False and after is True
