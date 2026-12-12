import os
import sys

# Make the repo root importable so tests can import the app modules directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Tests always run the app in self-host (BYOK) mode. app.py freezes
# BILLING_ENABLED at import time and load_dotenv never overrides an existing
# variable, so this must be set here — before any test module imports app — or
# the suite's behavior would depend on the developer's personal .env.
os.environ["BILLING_ENABLED"] = "0"
# Tests share a synthetic client address. The traffic-policy tests opt into
# real limits with their own temporary store.
os.environ["RATE_LIMIT_ENABLED"] = "0"
# The self-host API answers only to its own host names (local_origin, against
# DNS rebinding). Starlette's and httpx's test clients send "Host: testserver":
# it is named here, as an owner names a reverse proxy's host.
os.environ.setdefault("ALLOWED_HOSTS", "testserver,test,t,api")

# The shared YouTube-account state (yt_account) lives in files: give the suite
# its own directory and no pacing delay, so a test never waits on, or leaves a
# cooldown for, another test or the developer's own output/ directory.
import tempfile  # noqa: E402

os.environ["YT_ACCOUNT_STATE_DIR"] = tempfile.mkdtemp(prefix="yt-account-tests-")
os.environ.setdefault("YT_ACCOUNT_MIN_INTERVAL", "0")

# Stores that resolve under the OUTPUT_DIR *environment variable* (learning,
# chat recordings, media library, geoip state) and the ASR / pro-mode lock
# files default to the developer's real output/: the suite gets its own. A
# learning update from an approval test used to write output/.learning (or
# fail with PermissionError where output/ belongs to the container's user).
# app.OUTPUT_DIR is a constant and tests patch it per test, unaffected.
_SUITE_OUTPUT = tempfile.mkdtemp(prefix="openshorts-tests-output-")
os.environ["OUTPUT_DIR"] = _SUITE_OUTPUT
os.environ.setdefault("ASR_LOCK_DIR", _SUITE_OUTPUT)
os.environ.setdefault("PRO_LOCK_DIR", _SUITE_OUTPUT)


# Probes run in a thread in the suite: tests replace metering.probe_url_minutes,
# which a pool process would not see.
os.environ.setdefault("PROBE_PROCESSES", "0")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _own_ai_state(monkeypatch):
    """Each test gets its own AI cache and Gemini ledger (ai_cache.py,
    ai_usage.py): an answer one test stored, or the spend it recorded against
    the limits, must not answer for or block the next. Kept out of tmp_path so
    tests that list their own directory never see it."""
    import ai_cache
    import ai_usage
    own = tempfile.mkdtemp(prefix="ai-state-tests-")
    monkeypatch.setenv("AI_CACHE_DIR", os.path.join(own, "cache"))
    monkeypatch.setenv("AI_USAGE_DB", os.path.join(own, "usage.sqlite3"))
    for name in ("AI_USAGE_JOB", "AI_CACHE", "GEMINI_BUDGET_JOB_USD", "GEMINI_BUDGET_DAY_USD",
                 "GEMINI_BUDGET_MONTH_USD", "GEMINI_MAX_CALLS_PER_JOB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ai_usage, "_job", None)
    ai_cache.stats.update(hits=0, misses=0, saved_usd=0.0)
    yield
    import shutil
    shutil.rmtree(own, ignore_errors=True)


@pytest.fixture(autouse=True)
def _fresh_owner_cache():
    """The owner check remembers callers per credential (cloud/owner_cache.py);
    a caller one test remembered must not answer for the next."""
    from cloud import owner_cache
    owner_cache.clear()
    yield
    owner_cache.clear()
