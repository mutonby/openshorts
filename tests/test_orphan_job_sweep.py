"""Free libraries expire even when the rows that pointed at them are gone.

Two gaps kept free clips in the bucket past the 7 days the privacy policy
promises: an account that may not have free minutes (disposable domain) read
as "not free" in the retention sweeps, and a job folder no row named any more
was never looked at again.
"""
import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

metering = pytest.importorskip("cloud.metering")
videos = pytest.importorskip("cloud.videos")
from cloud import config  # noqa: E402
from cloud.models import Project, User, UserVideo  # noqa: E402

UTC = timezone.utc
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
OLD = NOW - timedelta(days=30)
RECENT = NOW - timedelta(days=10)      # past the free 7 days, inside the 7 more


# --------------------------------------------------------------------------- #
# Who is on the free expiry
# --------------------------------------------------------------------------- #
def _is_free(monkeypatch, row, minutes=60, active=False):
    async def _active(_s, _uid):
        return active

    async def _row(_s, _uid):
        return row

    monkeypatch.setattr(metering, "_active_subscription", _active)
    monkeypatch.setattr(metering, "_subscription_row", _row)
    monkeypatch.setattr(config, "FREE_PLAN_MINUTES", minutes)
    return asyncio.run(metering.is_free_user(None, uuid.uuid4()))


def test_no_plan_means_the_free_expiry_whatever_the_address(monkeypatch):
    # The session is never asked for the user: eligibility for free minutes
    # (a disposable domain, a denied account) does not decide retention.
    assert _is_free(monkeypatch, None) is True


def test_a_live_plan_or_a_month_on_hold_keeps_the_library(monkeypatch):
    assert _is_free(monkeypatch, None, active=True) is False
    assert _is_free(monkeypatch, SimpleNamespace(status=config.ON_HOLD)) is False


def test_a_deployment_without_a_free_plan_has_no_free_libraries(monkeypatch):
    assert _is_free(monkeypatch, None, minutes=0) is False


# --------------------------------------------------------------------------- #
# Job folders no row names
# --------------------------------------------------------------------------- #
class _World:
    def __init__(self):
        self.users = {}        # str(uid) -> "free" | "paid" | "grace"
        self.bucket = {}       # key -> last modified
        self.rows = set()      # (str(uid), job) named by a project or a clip

    def user(self, kind):
        uid = str(uuid.uuid4())
        self.users[uid] = kind
        return uid

    def job(self, uid, when, named=False):
        job = str(uuid.uuid4())
        for name in ("wm_a_clip_1.mp4", "p-" + "0" * 40 + "/a_clip_1.mp4",
                     "p-" + "0" * 40 + "/a_metadata.json"):
            self.bucket[f"users/{uid}/{job}/{name}"] = when
        if named:
            self.rows.add((uid, job))
        return job

    def has(self, uid, job):
        return any(k.startswith(f"users/{uid}/{job}/") for k in self.bucket)

    def session(self):
        world = self

        class _Rows:
            def __init__(self, rows):
                self._rows = rows

            def all(self):
                return list(self._rows)

            def scalars(self):
                return iter(self._rows)

        class _Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            async def execute(self, stmt):
                entity = stmt.column_descriptions[0]["entity"]
                if entity is User:
                    return _Rows([uuid.UUID(u) for u in world.users])
                assert entity in (Project, UserVideo)
                return _Rows([(uuid.UUID(u), j) for u, j in world.rows])
        return _Session()


def _sweep(monkeypatch, world):
    async def _free(_s, uid):
        return world.users[str(uid)] in ("free", "grace")

    async def _grace(_s, uid, _days):
        return world.users[str(uid)] == "grace"

    def _iter(prefix):
        for key, when in sorted(world.bucket.items()):
            if key.startswith(prefix):
                yield key, when, 1

    def _delete_prefix(prefix):
        gone = [k for k in world.bucket if k.startswith(prefix)]
        for k in gone:
            del world.bucket[k]
        return len(gone)

    monkeypatch.setattr(type(videos.settings), "r2_configured", property(lambda _self: True))
    monkeypatch.setattr(videos.metering, "is_free_user", _free)
    monkeypatch.setattr(videos.metering, "in_paid_grace", _grace)
    monkeypatch.setattr(videos.database, "session", world.session)
    monkeypatch.setattr(videos.storage, "iter_objects", _iter)
    monkeypatch.setattr(videos.storage, "delete_prefix", _delete_prefix)
    return asyncio.run(videos.purge_orphan_jobs(now=NOW, force=True))


def test_an_old_free_folder_no_row_names_is_deleted_whole(monkeypatch):
    w = _World()
    free = w.user("free")
    orphan = w.job(free, OLD)
    assert _sweep(monkeypatch, w) == 1
    assert not w.has(free, orphan)


def test_a_folder_of_an_erased_account_is_deleted(monkeypatch):
    w = _World()
    gone = str(uuid.uuid4())            # in the bucket, not in users
    job = w.job(gone, OLD)
    assert _sweep(monkeypatch, w) == 1
    assert not w.has(gone, job)


def test_what_is_kept(monkeypatch):
    w = _World()
    free, paid, grace = w.user("free"), w.user("paid"), w.user("grace")
    named = w.job(free, OLD, named=True)        # the free sweep's business
    fresh = w.job(free, RECENT)                 # inside retention + grace
    paid_job = w.job(paid, OLD)                 # paid libraries are durable
    grace_job = w.job(grace, OLD)               # the plan ended days ago
    assert _sweep(monkeypatch, w) == 0
    for uid, job in ((free, named), (free, fresh), (paid, paid_job), (grace, grace_job)):
        assert w.has(uid, job)


def test_one_new_file_keeps_the_folder(monkeypatch):
    # A rewrite (edit, unmark) touches the folder: its newest object decides.
    w = _World()
    free = w.user("free")
    job = w.job(free, OLD)
    w.bucket[f"users/{free}/{job}/wm_b_clip_2.mp4"] = NOW - timedelta(days=1)
    assert _sweep(monkeypatch, w) == 0
    assert w.has(free, job)


def test_it_runs_once_a_day(monkeypatch):
    w = _World()
    w.job(w.user("free"), OLD)
    monkeypatch.setattr(videos, "_last_orphan_sweep", 0.0)
    _sweep(monkeypatch, w)
    w.job(w.user("free"), OLD)
    assert asyncio.run(videos.purge_orphan_jobs(now=NOW)) == 0
