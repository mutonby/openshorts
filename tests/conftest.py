import os
import sys

# Make the repo root importable so tests can import the app modules directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Tests always run the app in self-host (BYOK) mode. app.py freezes
# BILLING_ENABLED at import time and load_dotenv never overrides an existing
# variable, so this must be set here — before any test module imports app — or
# the suite's behavior would depend on the developer's personal .env.
os.environ["BILLING_ENABLED"] = "0"

# The shared YouTube-account state (yt_account) lives in files: give the suite
# its own directory and no pacing delay, so a test never waits on, or leaves a
# cooldown for, another test or the developer's own output/ directory.
import tempfile  # noqa: E402

os.environ["YT_ACCOUNT_STATE_DIR"] = tempfile.mkdtemp(prefix="yt-account-tests-")
os.environ.setdefault("YT_ACCOUNT_MIN_INTERVAL", "0")


# Probes run in a thread in the suite: tests replace metering.probe_url_minutes,
# which a pool process would not see.
os.environ.setdefault("PROBE_PROCESSES", "0")


def _own_database():
    """Give each xdist worker its own Postgres database: several modules drop,
    recreate or truncate every table, so two workers must never share one. The
    modules read TEST_DATABASE_URL at import time, hence here."""
    url, worker = os.environ.get("TEST_DATABASE_URL"), os.environ.get("PYTEST_XDIST_WORKER")
    if not (url and worker):
        return
    try:
        import asyncpg
    except ImportError:
        return  # the tests that need it skip
    import asyncio
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    name = f"{parts.path.lstrip('/')}_{worker}"

    async def create():
        conn = await asyncpg.connect(parts._replace(scheme="postgresql").geturl())
        try:
            await conn.execute(f'CREATE DATABASE "{name}"')
        except asyncpg.DuplicateDatabaseError:
            pass
        finally:
            await conn.close()

    asyncio.run(create())
    os.environ["TEST_DATABASE_URL"] = parts._replace(path=f"/{name}").geturl()


_own_database()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_owner_cache():
    """The owner check remembers callers per credential (cloud/owner_cache.py);
    a caller one test remembered must not answer for the next."""
    from cloud import owner_cache
    owner_cache.clear()
    yield
    owner_cache.clear()


@pytest.fixture(autouse=True)
def _tests_sign_up_with_example_com(monkeypatch):
    """Reserved domains can't open accounts in production; here they do."""
    from cloud import email_policy
    monkeypatch.setattr(email_policy, "REFUSE_RESERVED", False)
