"""Gemini spending: a ledger of every call, and limits checked before each one.

Every ``generate_content`` of the google-genai client goes through
``install()``'s wrapper, whichever module makes it:

- BEFORE the call: ``reserve()`` refuses it (``BudgetExceeded``) when this
  job, today or this month has reached its limit, or the job has made
  ``GEMINI_MAX_CALLS_PER_JOB`` calls (a runaway retry loop stops there).
  Otherwise it books the call as ``pending`` at an estimated cost, in the
  same write transaction as the check, so calls running at the same time
  (an assess pool, several job processes) see each other instead of all
  passing a limit that has room for one.
- AFTER the call: its token counts and an ESTIMATED cost (list prices,
  ``gemini_worker._calculate_cost_analysis``) replace the reservation. A call
  that failed is recorded with no tokens. A cache hit (``ai_cache``) is
  recorded as a hit with the cost it saved and costs nothing. A reservation
  never settled (the process died) stops counting after ``RESERVE_TTL``.

Limits (USD, estimated; 0 turns one off):
``GEMINI_BUDGET_JOB_USD`` (default 1), ``GEMINI_BUDGET_DAY_USD`` (default 5),
``GEMINI_BUDGET_MONTH_USD`` (default 25), ``GEMINI_MAX_CALLS_PER_JOB``
(default 400). The figures are estimates from token counts: Google's bill is
the actual charge, and can differ (free tier, discounts, price changes).

The ledger is SQLite at ``<output>/.ai/usage.sqlite3`` (``AI_USAGE_DB``),
shared by the API and every job process.
"""
import datetime
import functools
import json
import os
import asyncio
import contextlib
import math
import sqlite3
import sys
import threading
import time

_db_path = None
_job = None
_installed = False
# Reservations made by ``check()`` on this thread, settled by the next
# ``record()`` for the same job (the wrappers pass theirs explicitly).
_held = threading.local()
RESERVE_TTL = 15 * 60          # seconds a pending reservation counts (longer than any call)
_RECENT_CALLS = 50             # calls the reservation estimate is taken from


class BudgetExceeded(RuntimeError):
    """A Gemini call refused before it was made, because a limit is reached."""


def configure(output_root, job=None):
    """Ledger under ``<output_root>/.ai``; ``job``: this process's job id."""
    global _db_path, _job
    _db_path = os.path.join(os.path.abspath(output_root), ".ai", "usage.sqlite3")
    if job:
        _job = str(job)


def current_job():
    return _job or os.environ.get("AI_USAGE_JOB") or None


def set_job(job):
    global _job
    _job = str(job) if job else None


def db_path():
    configured = os.environ.get("AI_USAGE_DB", "").strip()
    if configured:
        return os.path.abspath(configured)
    if _db_path:
        return _db_path
    return os.path.join(os.path.abspath(os.environ.get("OUTPUT_DIR", "output")), ".ai", "usage.sqlite3")


def _connect():
    path = db_path()
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    # Switching a new ledger to WAL answers "locked" at once (no busy wait)
    # to the other processes opening it at the same moment: retried briefly.
    for attempt in range(40):
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, ts REAL NOT NULL, job TEXT, feature TEXT, model TEXT,
                input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, cached_tokens INTEGER DEFAULT 0,
                est_usd REAL DEFAULT 0, status TEXT NOT NULL, saved_usd REAL DEFAULT 0)""")
            connection.execute("CREATE INDEX IF NOT EXISTS calls_ts ON calls(ts)")
            connection.execute("CREATE INDEX IF NOT EXISTS calls_job ON calls(job)")
            return connection
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == 39:
                connection.close()
                raise
            time.sleep(0.05)


def _number(name, default):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return float(default)
    return max(0.0, value) if math.isfinite(value) else float(default)


LIMIT_FIELDS = ("job_usd", "day_usd", "month_usd", "job_calls")
LIMIT_MAX = {"job_usd": 1000.0, "day_usd": 10000.0, "month_usd": 100000.0, "job_calls": 100000}


def _limits_path():
    return os.path.join(os.path.dirname(db_path()), "limits.json")


def limits():
    """The limits in force: the ones saved from the dashboard (limits.json
    next to the ledger), else the environment, else the defaults."""
    found = {"job_usd": _number("GEMINI_BUDGET_JOB_USD", 1), "day_usd": _number("GEMINI_BUDGET_DAY_USD", 5),
             "month_usd": _number("GEMINI_BUDGET_MONTH_USD", 25),
             "job_calls": int(_number("GEMINI_MAX_CALLS_PER_JOB", 400))}
    try:
        with open(_limits_path()) as handle:
            saved = json.load(handle)
        for name in LIMIT_FIELDS:
            value = saved.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= LIMIT_MAX[name]:
                found[name] = int(value) if name == "job_calls" else float(value)
    except (OSError, ValueError, AttributeError):
        pass
    return found


def save_limits(values):
    """Save the limits from the dashboard; 0 turns one off. Raises ValueError."""
    clean = {}
    for name in LIMIT_FIELDS:
        value = values.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= LIMIT_MAX[name]:
            raise ValueError(f"{name} must be a number from 0 to {LIMIT_MAX[name]:g}.")
        clean[name] = int(value) if name == "job_calls" else round(float(value), 4)
    path = _limits_path()
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    temp = f"{path}.tmp-{os.getpid()}"
    with open(temp, "w") as handle:
        json.dump(clean, handle)
    os.replace(temp, path)
    return limits()


def _starts(now=None):
    today = datetime.datetime.fromtimestamp(now or time.time()).replace(hour=0, minute=0, second=0, microsecond=0)
    return today.timestamp(), today.replace(day=1).timestamp()


def _spent(db, job, now=None):
    day, month = _starts(now)
    # A pending reservation counts while its call may still be running.
    live = "(status != 'pending' OR ts >= ?)"
    stale = (now or time.time()) - RESERVE_TTL
    totals = db.execute(f"SELECT COALESCE(SUM(CASE WHEN ts >= ? THEN est_usd END), 0), "
                        f"COALESCE(SUM(est_usd), 0) FROM calls WHERE ts >= ? AND {live}",
                        (day, month, stale)).fetchone()
    job_row = (0.0, 0)
    if job:
        job_row = db.execute(f"SELECT COALESCE(SUM(est_usd), 0), "
                             f"COALESCE(SUM(CASE WHEN status != 'cache_hit' THEN 1 END), 0) "
                             f"FROM calls WHERE job = ? AND {live}", (job, stale)).fetchone()
    return {"day": totals[0], "month": totals[1], "job": job_row[0], "job_calls": job_row[1]}


def spent(job=None, now=None):
    """Estimated USD and calls: {"job", "job_calls", "day", "month"}, calls
    still running (pending reservations) included."""
    with contextlib.closing(_connect()) as db:
        return _spent(db, job, now)


def _refuse(wanted, used, job):
    if job and wanted["job_calls"] and used["job_calls"] >= wanted["job_calls"]:
        raise BudgetExceeded(f"Gemini call limit for this job reached ({used['job_calls']} calls, "
                             f"GEMINI_MAX_CALLS_PER_JOB={wanted['job_calls']}).")
    for name, label, env in (("job", "this job", "GEMINI_BUDGET_JOB_USD"), ("day", "today", "GEMINI_BUDGET_DAY_USD"),
                             ("month", "this month", "GEMINI_BUDGET_MONTH_USD")):
        cap = wanted[f"{name}_usd"]
        if cap and (name != "job" or job) and used[name] >= cap:
            raise BudgetExceeded(f"Gemini spending limit for {label} reached: about ${used[name]:.2f} estimated "
                                 f"of ${cap:.2f} ({env}). Raise it or wait; nothing more was sent.")


def _estimate(db):
    """What one call is booked at until it is settled: the dearest of the
    recent calls (a video stretch costs more than a text call), else
    ``GEMINI_RESERVE_USD`` (default 0.05) when the ledger has none."""
    row = db.execute("SELECT MAX(est_usd) FROM (SELECT est_usd FROM calls WHERE status = 'ok' "
                     "AND est_usd > 0 ORDER BY id DESC LIMIT ?)", (_RECENT_CALLS,)).fetchone()
    found = row[0] if row else None
    if isinstance(found, (int, float)) and math.isfinite(found) and found > 0:
        return float(found)
    return _number("GEMINI_RESERVE_USD", 0.05)


def reserve(job=None, *, feature=None, model=None):
    """Check the limits and book the next call, as one write transaction.
    Raises BudgetExceeded; returns the reservation's id for ``record``."""
    job = job or current_job()
    wanted = limits()
    db = _connect()
    try:
        db.isolation_level = None          # explicit transactions below
        db.execute("BEGIN IMMEDIATE")      # one checker at a time, across processes
        try:
            now = time.time()
            db.execute("DELETE FROM calls WHERE status = 'pending' AND ts < ?", (now - RESERVE_TTL,))
            _refuse(wanted, _spent(db, job, now), job)
            cursor = db.execute("INSERT INTO calls (ts, job, feature, model, est_usd, status) "
                                "VALUES (?, ?, ?, ?, ?, 'pending')",
                                (now, job, feature, model, _estimate(db)))
            db.execute("COMMIT")
            return cursor.lastrowid
        except BaseException:
            db.execute("ROLLBACK")
            raise
    finally:
        db.close()


def check(job=None):
    """Raise BudgetExceeded when the next call would go past a limit; else
    book it (``reserve``) until this thread's next ``record`` for the job."""
    job = job or current_job()
    token = reserve(job)
    held = getattr(_held, "ids", None)
    if held is None:
        held = _held.ids = []
    held.append((job, token))
    return token


def _take_held(job):
    held = getattr(_held, "ids", None) or []
    for n, (owner, token) in enumerate(held):
        if owner == job:
            del held[n]
            return token
    return None


def record(*, feature, model, cost=None, status="ok", job=None, reservation=None):
    """One call in the ledger, settling its reservation when it has one.
    Never raises: accounting must not cost the call."""
    cost = cost if isinstance(cost, dict) else {}
    job = job or current_job()
    if reservation is None:
        reservation = _take_held(job)
    try:
        usd = float(cost.get("total_cost") or 0.0)
        if not math.isfinite(usd) or usd < 0:
            print(f"⚠️ [AI usage] unusable cost {usd!r} for {feature}; recorded as 0", file=sys.stderr)
            usd = 0.0
        values = (time.time(), job, feature, model, int(cost.get("input_tokens") or 0),
                  int((cost.get("output_tokens") or 0) + (cost.get("thinking_tokens") or 0)),
                  int(cost.get("cached_tokens") or 0), usd, status)
        with contextlib.closing(_connect()) as db, db:
            updated = 0
            if reservation is not None:
                updated = db.execute(
                    "UPDATE calls SET ts = ?, job = ?, feature = ?, model = ?, input_tokens = ?, "
                    "output_tokens = ?, cached_tokens = ?, est_usd = ?, status = ? "
                    "WHERE id = ? AND status = 'pending'", (*values, reservation)).rowcount
            if not updated:
                db.execute("INSERT INTO calls (ts, job, feature, model, input_tokens, output_tokens, cached_tokens, "
                           "est_usd, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", values)
    except (sqlite3.Error, OSError, TypeError, ValueError) as e:
        print(f"⚠️ [AI usage] not recorded ({type(e).__name__}: {e})", file=sys.stderr)


def record_cache_hit(kind, model, saved_usd):
    try:
        with contextlib.closing(_connect()) as db, db:
            db.execute("INSERT INTO calls (ts, job, feature, model, status, saved_usd) VALUES (?, ?, ?, ?, 'cache_hit', ?)",
                       (time.time(), current_job(), f"cache:{kind}", model, float(saved_usd or 0.0)))
    except (sqlite3.Error, OSError, TypeError, ValueError) as e:
        # A cache hit costs nothing; only the "saved" figure is missing.
        print(f"⚠️ [AI usage] cache hit not recorded ({type(e).__name__}: {e})", file=sys.stderr)


def _feature():
    """The module that asked (main, candidate_review, hook_grounding...)."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if not (name.startswith("google") or name == __name__ or name.startswith("pydantic")):
            return "main" if name == "__main__" else name
        frame = frame.f_back
    return "unknown"


def _model_of(args, kwargs):
    model = kwargs.get("model", args[0] if args else None)
    return str(model) if model is not None else None


def _wrap(original):
    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        feature, model = _feature(), _model_of(args, kwargs)
        job = current_job()
        token = reserve(job, feature=feature, model=model)
        try:
            response = original(self, *args, **kwargs)
        except BaseException:
            record(feature=feature, model=model, status="error", job=job, reservation=token)
            raise
        _record_response(response, feature, model, job, token)
        return response
    guarded._ai_usage = True
    return guarded


def _wrap_async(original):
    @functools.wraps(original)
    async def guarded(self, *args, **kwargs):
        feature, model = _feature(), _model_of(args, kwargs)
        job = current_job()
        # SQLite (BEGIN IMMEDIATE may wait for another writer) off the event loop.
        token = await asyncio.to_thread(functools.partial(reserve, job, feature=feature, model=model))
        try:
            response = await original(self, *args, **kwargs)
        except BaseException:
            await asyncio.to_thread(functools.partial(
                record, feature=feature, model=model, status="error", job=job, reservation=token))
            raise
        await asyncio.to_thread(_record_response, response, feature, model, job, token)
        return response
    guarded._ai_usage = True
    return guarded


def _record_response(response, feature, model, job=None, reservation=None):
    try:
        import gemini_worker
        cost = gemini_worker._calculate_cost_analysis(response, model or "")
    except Exception as e:
        print(f"⚠️ [AI usage] cost of a {feature} call unreadable ({type(e).__name__}: {e}); "
              "recorded without tokens", file=sys.stderr)
        cost = None
    record(feature=feature, model=model, cost=cost, job=job, reservation=reservation)


def install():
    """Put the guard and the ledger on google-genai's generate_content
    (sync and async). Idempotent; a missing library is not an error."""
    global _installed
    if _installed:
        return True
    if (os.environ.get("BILLING_ENABLED", "").strip().lower() in ("1", "true", "yes")
            and os.environ.get("AI_USAGE_GUARD", "").strip() != "1"):
        return False   # the Cloud edition meters per account (cloud/metering.py)
    try:
        from google.genai import models
    except ImportError:
        return False
    if not getattr(models.Models.generate_content, "_ai_usage", False):
        models.Models.generate_content = _wrap(models.Models.generate_content)
    if not getattr(models.AsyncModels.generate_content, "_ai_usage", False):
        models.AsyncModels.generate_content = _wrap_async(models.AsyncModels.generate_content)
    _installed = True
    return True


def summary(now=None, jobs=20):
    """What the dashboard shows: limits, totals and the recent jobs."""
    day, month = _starts(now)
    with contextlib.closing(_connect()) as db:
        def totals(since):
            row = db.execute("SELECT COUNT(CASE WHEN status != 'cache_hit' THEN 1 END), COALESCE(SUM(est_usd), 0), "
                             "COUNT(CASE WHEN status = 'cache_hit' THEN 1 END), COALESCE(SUM(saved_usd), 0), "
                             "COUNT(CASE WHEN status = 'error' THEN 1 END) FROM calls WHERE ts >= ? "
                             "AND status != 'pending'", (since,)).fetchone()
            return {"calls": row[0], "est_usd": round(row[1], 4), "cache_hits": row[2],
                    "saved_usd": round(row[3], 4), "errors": row[4]}
        recent = db.execute(
            "SELECT job, MIN(ts), MAX(ts), COUNT(CASE WHEN status != 'cache_hit' THEN 1 END), COALESCE(SUM(est_usd), 0), "
            "COUNT(CASE WHEN status = 'cache_hit' THEN 1 END), COALESCE(SUM(saved_usd), 0) "
            "FROM calls WHERE job IS NOT NULL AND status != 'pending' "
            "GROUP BY job ORDER BY MAX(ts) DESC LIMIT ?", (jobs,)).fetchall()
        features = db.execute("SELECT feature, COUNT(*), COALESCE(SUM(est_usd), 0) FROM calls WHERE ts >= ? "
                              "AND status NOT IN ('cache_hit', 'pending') GROUP BY feature ORDER BY 3 DESC",
                              (month,)).fetchall()
        today, this_month = totals(day), totals(month)
    return {"limits": limits(), "today": today, "month": this_month,
            "jobs": [{"job": r[0], "first": r[1], "last": r[2], "calls": r[3], "est_usd": round(r[4], 4),
                      "cache_hits": r[5], "saved_usd": round(r[6], 4)} for r in recent],
            "features": [{"feature": r[0], "calls": r[1], "est_usd": round(r[2], 4)} for r in features],
            "note": "Estimated from token counts and list prices. Your Google bill is the actual charge."}
