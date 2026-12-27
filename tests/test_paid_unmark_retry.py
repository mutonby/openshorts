"""A paying account whose library still serves ``wm_`` is unmarked again.

The upgrade unmarks once; a clip whose clean twin could not be had right then
(an encode that failed, storage that did not answer) kept its mark. The daily
retry runs the unmark again for live plans and points a history row that
stayed on ``wm_`` at the clean file its project already serves.
"""
import asyncio
import uuid
from types import SimpleNamespace

import pytest

videos = pytest.importorskip("cloud.videos")
from cloud.models import Project, UserVideo  # noqa: E402

PAID = uuid.UUID("00000000-0000-0000-0000-0000000000a1")
CLEAN_PAID = uuid.UUID("00000000-0000-0000-0000-0000000000a2")


def _key(uid, job, name):
    return f"users/{uid}/{job}/{name}"


class _World:
    def __init__(self):
        self.videos = {}
        self.projects = []
        self.subs = {PAID: "active", CLEAN_PAID: "active"}
        self.bucket = set()
        self.unmarked = []

    def video(self, uid, job, index, name):
        v = SimpleNamespace(id=uuid.uuid4(), user_id=uid, job_id=job, clip_index=index,
                            r2_key=_key(uid, job, name), size_bytes=1)
        self.videos[v.id] = v
        self.bucket.add(v.r2_key)
        return v

    def session(self):
        world = self

        class _Rows:
            def __init__(self, rows):
                self.rows = rows

            def all(self):
                return list(self.rows)

            def scalars(self):
                return iter(self.rows)

        class _S:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            def begin(self):
                return self

            async def get(self, _model, key):
                return world.videos.get(key)

            async def execute(self, stmt):
                cols = stmt.column_descriptions
                if len(cols) == 2:          # (user_id, r2_key) of live plans
                    return _Rows([(v.user_id, v.r2_key) for v in world.videos.values()
                                  if world.subs.get(v.user_id) in ("active", "trialing")])
                entity = cols[0]["entity"]
                uid = stmt.whereclause.clauses[0].right.value \
                    if hasattr(stmt.whereclause, "clauses") else stmt.whereclause.right.value
                if entity is UserVideo:
                    return _Rows([v for v in world.videos.values() if v.user_id == uid])
                assert entity is Project
                return _Rows([p for p in world.projects if p.user_id == uid])
        return _S()


def _run(monkeypatch, world):
    async def unmark(uid, job_id=None):
        world.unmarked.append(uid)
        return 0

    def find(uid, job, name):
        key = _key(uid, job, name)
        return (key, 7) if key in world.bucket else None

    monkeypatch.setattr(type(videos.settings), "r2_configured", property(lambda _self: True))
    monkeypatch.setattr(videos, "unmark_user_library", unmark)
    monkeypatch.setattr(videos.database, "session", world.session)
    monkeypatch.setattr(videos.storage, "find_job_file", find)
    monkeypatch.setattr(videos.media_redirect, "forget", lambda _job: None)
    return asyncio.run(videos.retry_paid_unmarks(force=True))


def test_only_paying_accounts_with_marked_clips_are_retried(monkeypatch):
    w = _World()
    w.video(PAID, "j1", 0, "wm_t_clip_1.mp4")
    w.video(CLEAN_PAID, "j2", 0, "t_clip_1.mp4")
    free = uuid.uuid4()
    w.video(free, "j3", 0, "wm_t_clip_1.mp4")           # no plan: stays marked
    _run(monkeypatch, w)
    assert w.unmarked == [PAID]


def test_a_row_left_on_wm_follows_its_clean_project(monkeypatch):
    w = _World()
    v = w.video(PAID, "j1", 0, "wm_t_clip_1.mp4")
    w.bucket.add(_key(PAID, "j1", "t_clip_1.mp4"))
    w.projects.append(SimpleNamespace(user_id=PAID, job_id="j1", state={
        "clips": [{"index": 0, "server_file": "t_clip_1.mp4"}]}))
    assert _run(monkeypatch, w) == 1
    assert v.r2_key == _key(PAID, "j1", "t_clip_1.mp4") and v.size_bytes == 7
    assert _key(PAID, "j1", "wm_t_clip_1.mp4") in w.bucket      # the marked object stays


def test_a_row_is_never_pointed_at_a_file_storage_lacks(monkeypatch):
    w = _World()
    v = w.video(PAID, "j1", 0, "wm_t_clip_1.mp4")
    w.projects.append(SimpleNamespace(user_id=PAID, job_id="j1", state={
        "clips": [{"index": 0, "server_file": "t_clip_1.mp4"}]}))
    assert _run(monkeypatch, w) == 0
    assert v.r2_key.endswith("/wm_t_clip_1.mp4")


def test_a_project_still_marked_is_left_to_the_unmark(monkeypatch):
    w = _World()
    v = w.video(PAID, "j1", 0, "wm_t_clip_1.mp4")
    w.projects.append(SimpleNamespace(user_id=PAID, job_id="j1", state={
        "clips": [{"index": 0, "server_file": "wm_t_clip_1.mp4"}]}))
    _run(monkeypatch, w)
    assert w.unmarked == [PAID] and v.r2_key.endswith("/wm_t_clip_1.mp4")
