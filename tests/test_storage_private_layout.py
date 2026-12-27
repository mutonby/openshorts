"""The bucket is served on a public domain: a key is a link for whoever can
spell it, and a free account knows its user id, its job id and every file
name of the job. So only the watermarked copy sits where that spelling leads;
the clean files and the transcript go one folder down, under a name only the
server can compute.
"""
import asyncio
import contextlib
import os

import pytest

storage = pytest.importorskip("cloud.storage")
videos = pytest.importorskip("cloud.videos")

USER = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
JOB = "33333333-3333-4333-8333-333333333333"
JOB2 = "44444444-4444-4444-8444-444444444444"
TOP = f"users/{USER}/{JOB}/"


@pytest.fixture(autouse=True)
def secret(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "layout-test-secret")
    monkeypatch.delenv("R2_PRIVATE_SECRET", raising=False)


class TestWhereAFileIsWritten:
    def test_only_the_marked_copy_sits_at_the_guessable_place(self):
        assert storage.job_key(USER, JOB, "wm_subtitled_1_t_clip_1.mp4") == TOP + "wm_subtitled_1_t_clip_1.mp4"
        for name in ("t_clip_1.mp4", "subtitled_1_t_clip_1.mp4", "t_metadata.json",
                     ".cleanrecipe_subtitled_1_t_clip_1.mp4.json", "hooked_2_t_clip_1.mp4"):
            key = storage.job_key(USER, JOB, name)
            assert key != TOP + name
            assert key.startswith(TOP) and key.endswith("/" + name)
            # Still under the job, so the purge and the restore by prefix reach it.
            assert key.count("/") == 4

    def test_the_folder_cannot_be_derived_from_what_the_user_knows(self, monkeypatch):
        seg = storage.private_segment(JOB)
        assert seg and USER not in seg and JOB not in seg
        assert seg == storage.private_segment(JOB)
        assert seg != storage.private_segment(JOB2)
        monkeypatch.setenv("JWT_SECRET", "another-deployment")
        assert storage.private_segment(JOB) != seg

    def test_its_own_secret_survives_a_jwt_rotation(self, monkeypatch):
        monkeypatch.setenv("R2_PRIVATE_SECRET", "pinned")
        seg = storage.private_segment(JOB)
        monkeypatch.setenv("JWT_SECRET", "rotated")
        assert storage.private_segment(JOB) == seg

    def test_the_job_prefix_and_the_source_folder_do_not_move(self):
        assert storage.job_key(USER, JOB, "") == TOP
        assert storage.job_key(USER, JOB, "source/") == TOP + "source/"
        assert storage.job_key(USER, JOB, "source/abc.mp4") == TOP + "source/abc.mp4"

    def test_without_a_secret_nothing_pretends_to_be_private(self, monkeypatch):
        monkeypatch.delenv("JWT_SECRET")
        assert storage.private_segment(JOB) == ""
        assert storage.job_key(USER, JOB, "t_clip_1.mp4") == TOP + "t_clip_1.mp4"


class TestFilesWrittenBeforeTheFolderExisted:
    def test_a_lookup_tries_the_new_place_then_the_old_one(self, monkeypatch):
        new, old = storage.job_key(USER, JOB, "t_clip_1.mp4"), TOP + "t_clip_1.mp4"
        bucket = {old: 5}
        monkeypatch.setattr(storage, "object_size", bucket.get)
        assert storage.find_job_file(USER, JOB, "t_clip_1.mp4") == (old, 5)
        bucket[new] = 9
        assert storage.find_job_file(USER, JOB, "t_clip_1.mp4") == (new, 9)
        assert storage.find_job_file(USER, JOB, "missing.mp4") is None

    def test_a_delete_names_both_places(self):
        keys = storage.job_file_keys(USER, JOB, "t_clip_1.mp4")
        assert keys == [storage.job_key(USER, JOB, "t_clip_1.mp4"), TOP + "t_clip_1.mp4"]
        assert storage.job_file_keys(USER, JOB, "wm_t_clip_1.mp4") == [TOP + "wm_t_clip_1.mp4"]

    def test_a_restore_writes_each_name_once_and_prefers_the_new_copy(self):
        new = storage.job_key(USER, JOB, "t_clip_1.mp4")
        keys = [TOP + "t_clip_1.mp4", new, TOP + "wm_t_clip_1.mp4", TOP + "t_metadata.json"]
        got = storage.newest_layout_first(keys)
        assert sorted(got) == sorted([new, TOP + "wm_t_clip_1.mp4", TOP + "t_metadata.json"])
        assert storage.newest_layout_first(list(reversed(keys))).count(new) == 1


class TestARowIsTrustedForTheNameOnly:
    def test_names_of_this_job_at_the_top_or_in_its_private_folder(self):
        assert storage.job_file_name(TOP + "wm_t_clip_1.mp4", USER, JOB) == "wm_t_clip_1.mp4"
        assert storage.job_file_name(storage.job_key(USER, JOB, "t_clip_1.mp4"), USER, JOB) == "t_clip_1.mp4"

    @pytest.mark.parametrize("key", [
        f"users/{OTHER}/{JOB}/t_clip_1.mp4",
        f"users/{USER}/{JOB2}/t_clip_1.mp4",
        TOP + "source/abc.mp4",
        TOP + "p-short/t_clip_1.mp4",
        TOP + "a/b/t_clip_1.mp4",
        TOP,
        None,
    ])
    def test_anything_else_is_not_a_file_of_the_job(self, key):
        assert storage.job_file_name(key, USER, JOB) is None


class _Result:
    def scalars(self):
        return iter(())

    def scalar_one_or_none(self):
        return None


class _Session:
    def __init__(self):
        self.added = []

    @contextlib.asynccontextmanager
    async def begin(self):
        yield

    async def execute(self, *a, **k):
        return _Result()

    def add(self, row):
        self.added.append(row)


def test_a_free_job_archives_its_clean_files_out_of_reach(tmp_path, monkeypatch):
    out = tmp_path
    for name in ("t_metadata.json", "t_clip_1.mp4", "subtitled_7_t_clip_1.mp4",
                 "wm_subtitled_7_t_clip_1.mp4"):
        (out / name).write_bytes(b"x")
    uploaded = []
    monkeypatch.setattr(videos.settings.__class__, "r2_configured", property(lambda self: True))
    monkeypatch.setattr(videos.storage, "upload_file",
                        lambda path, key, content_type="video/mp4": uploaded.append(key))
    session = _Session()

    @contextlib.asynccontextmanager
    async def fake_session():
        yield session
    monkeypatch.setattr(videos.database, "session", fake_session)

    clips = [{"video_url": f"/videos/{JOB}/wm_subtitled_7_t_clip_1.mp4", "title": "T"}]
    asyncio.run(videos.archive_job(USER, JOB, clips, str(out)))

    names = {os.path.basename(k): k for k in uploaded}
    assert set(names) == {"t_metadata.json", "t_clip_1.mp4", "subtitled_7_t_clip_1.mp4",
                          "wm_subtitled_7_t_clip_1.mp4"}
    # What the free account is handed: the marked copy, where its name leads.
    assert names["wm_subtitled_7_t_clip_1.mp4"] == TOP + "wm_subtitled_7_t_clip_1.mp4"
    # Dropping "wm_" from that link, or spelling the canonical or the metadata
    # next to it, must find nothing.
    for clean in ("subtitled_7_t_clip_1.mp4", "t_clip_1.mp4", "t_metadata.json"):
        assert names[clean] != TOP + clean
        assert names[clean] == storage.job_key(USER, JOB, clean)
    row = next(r for r in session.added if hasattr(r, "r2_key"))
    assert row.r2_key == TOP + "wm_subtitled_7_t_clip_1.mp4"


class TestTheBrowserCannotDropTheMark:
    """PUT /api/projects/{id}/state records which file the dashboard shows.
    A restore reads that state to decide whether the job is still marked, so a
    free account that wrote clean names there got its clean files served."""

    def test_a_marked_clip_keeps_its_marked_file(self):
        entry = {"index": 0, "original_file": "wm_t_clip_1.mp4",
                 "server_file": "wm_subtitled_3_t_clip_1.mp4"}
        assert videos._drops_the_mark(entry, "subtitled_3_t_clip_1.mp4")
        assert videos._drops_the_mark(entry, "t_clip_1.mp4")
        assert not videos._drops_the_mark(entry, "wm_hooked_4_t_clip_1.mp4")
        # Edited on the free plan: the original is still the marked copy.
        edited = {"index": 0, "original_file": "wm_t_clip_1.mp4", "server_file": None}
        assert videos._drops_the_mark(edited, "t_clip_1.mp4")

    def test_a_clean_clip_is_free_to_change(self):
        entry = {"index": 0, "original_file": "t_clip_1.mp4",
                 "server_file": "subtitled_3_t_clip_1.mp4"}
        assert not videos._drops_the_mark(entry, "recut_5_t_clip_1.mp4")
        assert not videos._drops_the_mark({"index": 1}, "t_clip_2.mp4")
