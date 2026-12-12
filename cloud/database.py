"""Async SQLAlchemy engine + session management for cloud mode."""
import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import declarative_base

from .config import settings

Base = declarative_base()

_engine = None
_sessionmaker = None

# Columns added to tables that already exist in production. ADD COLUMN IF NOT
# EXISTS is a no-op on a database that already has them and on a fresh one that
# create_all just built.
_ADDITIVE_COLUMNS = (
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS "
    "marketing_opt_out BOOLEAN NOT NULL DEFAULT false",
    # Nullable, no default: a catalog-only change, no table rewrite.
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS free_plan_denied VARCHAR(32)",
    # Account ban set by the support back-office (cloud/support_ops.py).
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS ban_reason TEXT",
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS banned_at TIMESTAMPTZ",
    # The per-network first-video check joins first_video_grants on job_id.
    "CREATE INDEX IF NOT EXISTS ix_usage_job_id ON usage_ledger (job_id)",
    # cancellation_feedback shipped without it; rows before it are all cancels.
    "ALTER TABLE cancellation_feedback ADD COLUMN IF NOT EXISTS outcome VARCHAR(16)",
    # Scope of an OAuth-issued API key (cloud/scopes.py); NULL = hand-made key.
    "ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scope TEXT",
    # Month on hold from the cancel flow (cloud/cancellation, config.ON_HOLD).
    "ALTER TABLE subscriptions ADD COLUMN IF NOT EXISTS hold_from TIMESTAMPTZ",
    "ALTER TABLE subscriptions ADD COLUMN IF NOT EXISTS hold_until TIMESTAMPTZ",
    "ALTER TABLE autopilot_settings ADD COLUMN IF NOT EXISTS min_publish_score INTEGER",
    "ALTER TABLE autopilot_settings ADD COLUMN IF NOT EXISTS source_credit_url TEXT",
    "ALTER TABLE autopilot_settings ADD COLUMN IF NOT EXISTS pinterest_board_id VARCHAR(32)",
    # Indexes for queries that read whole tables as they grew: the history
    # page (newest first per user), lookups by job id, the 15-minute
    # reservation sweep, and the lifecycle and free-plan sweeps.
    "CREATE INDEX IF NOT EXISTS ix_user_videos_user_created ON user_videos "
    "(user_id, created_at DESC NULLS LAST, id DESC)",
    "CREATE INDEX IF NOT EXISTS ix_user_videos_job ON user_videos (job_id)",
    "CREATE INDEX IF NOT EXISTS ix_user_videos_created ON user_videos (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_projects_user_created ON projects "
    "(user_id, created_at DESC NULLS LAST, id DESC)",
    "CREATE INDEX IF NOT EXISTS ix_projects_updated ON projects (updated_at)",
    "CREATE INDEX IF NOT EXISTS ix_usage_reserved ON usage_ledger (created_at) WHERE status = 'reserved'",
    "CREATE INDEX IF NOT EXISTS ix_users_created ON users (created_at)",
)


def _pool_options(url: str) -> dict:
    """Postgres pool sizing. SQLAlchemy's default (5 + 10 overflow, 30 s wait)
    ran full on 16-nov with a busy host, and each request then waited 30 s for
    a connection before answering 500. A bigger pool and a short wait: even
    three instances overlapping in quick deploys (30 each) fit in Postgres' 100.
    Env: DB_POOL_SIZE, DB_MAX_OVERFLOW, DB_POOL_TIMEOUT.

    A front process of a split API (api_role, serve.py) is one of several, so
    it keeps a small pool of its own: FRONT_DB_POOL_SIZE (3) kept open and up
    to FRONT_DB_MAX_OVERFLOW (7) more while busy, closed again when returned.
    Size Postgres' max_connections for both containers of a deploy:
    2 x (engine pool + API_FRONT_WORKERS x front pool)."""
    if not url.startswith("postgresql"):
        return {}
    import os
    import api_role

    def _env(name, default):
        try:
            return max(0, int(os.environ.get(name, default)))
        except ValueError:
            return default
    if api_role.is_front():
        return {"pool_size": _env("FRONT_DB_POOL_SIZE", 3),
                "max_overflow": _env("FRONT_DB_MAX_OVERFLOW", 7),
                "pool_timeout": _env("DB_POOL_TIMEOUT", 10)}
    return {"pool_size": _env("DB_POOL_SIZE", 15),
            "max_overflow": _env("DB_MAX_OVERFLOW", 15),
            "pool_timeout": _env("DB_POOL_TIMEOUT", 10)}


async def init_engine(create_schema: bool = True):
    """Create the async engine + sessionmaker and ensure the schema exists.

    Uses ``create_all`` for zero-friction boot (additive-only schema in v1).
    Alembic (see ``alembic/``) is available for controlled migrations later.
    ``create_schema=False`` (the front processes of a split API) only opens
    the pool: the engine of the same container builds the schema, and N
    processes racing on CREATE TABLE at boot is what that avoids.
    """
    global _engine, _sessionmaker
    if _engine is not None:
        return
    # Import models so their tables register on Base.metadata before create_all.
    from . import models  # noqa: F401

    engine = create_async_engine(settings.database_url, pool_pre_ping=True,
                                 **_pool_options(settings.database_url))
    try:
        if create_schema:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS citext"))
                await conn.run_sync(Base.metadata.create_all)
                # create_all creates missing tables. The additive steps also
                # update databases that already have those tables.
                await _additive_steps(conn)
    except BaseException:
        await engine.dispose()
        raise
    _sessionmaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    _engine = engine


# An ALTER TABLE takes the table's exclusive lock even when IF NOT EXISTS
# makes it a no-op, and every instance runs these at boot: during a deploy the
# new container's ALTER queued behind the old one's live reads, every read
# after it queued behind the ALTER, and the ones holding a lock on another
# table deadlocked with it (500s on /api/me, measured 18-nov-2026 in a local
# handover under load). So a step whose column or index is already there is
# skipped after a catalog look (no lock), and one that is really needed waits
# at most ADDITIVE_LOCK_TIMEOUT. A failed change prevents this instance from
# serving with the old schema and can be retried at the next boot.
ADDITIVE_LOCK_TIMEOUT = "5s"
_ADD_COLUMN = re.compile(r"ALTER TABLE (\w+) ADD COLUMN IF NOT EXISTS (\w+)", re.I)
_ADD_INDEX = re.compile(r"CREATE INDEX IF NOT EXISTS (\w+) ON (\w+)", re.I)


async def _already_there(conn, statement) -> bool:
    m = _ADD_COLUMN.match(statement)
    if m:
        row = (await conn.execute(text(
            "SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() "
            "AND table_name = :t AND column_name = :c"), {"t": m[1], "c": m[2]})).first()
        return row is not None
    m = _ADD_INDEX.match(statement)
    if m:
        row = (await conn.execute(text(
            "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = :i"),
            {"i": m[1]})).first()
        return row is not None
    return False


async def _additive_steps(conn):
    postgres = conn.dialect.name == "postgresql"
    for statement in _ADDITIVE_COLUMNS:
        try:
            if postgres:
                if await _already_there(conn, statement):
                    continue
                async with conn.begin_nested():
                    await conn.execute(text(f"SET LOCAL lock_timeout = '{ADDITIVE_LOCK_TIMEOUT}'"))
                    await conn.execute(text(statement))
                    await conn.execute(text("SET LOCAL lock_timeout = 0"))
            else:
                await conn.execute(text(statement))
        except Exception as error:
            raise RuntimeError(f"Could not apply required schema step: {statement}") from error


def get_sessionmaker():
    if _sessionmaker is None:
        raise RuntimeError("Cloud DB engine not initialized — call init_engine() first.")
    return _sessionmaker


def session():
    """Return a new AsyncSession context manager."""
    return get_sessionmaker()()
