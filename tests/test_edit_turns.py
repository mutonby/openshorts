"""Edits, and what waits for an outside service (dubs, titles, scripts, actor
pictures), run on threads of their own, and one account takes only its turns of
them (app._run_edit, app._run_for)."""
import asyncio
import inspect
import re
import threading

import pytest

app_module = pytest.importorskip("app")


@pytest.fixture()
def job(monkeypatch):
    monkeypatch.setattr(app_module, "jobs", {
        "a": {"user_id": "user-a"}, "b": {"user_id": "user-b"}, "self-host": {}})
    monkeypatch.setattr(app_module, "_edit_turns", {})


class _Busy:
    """Work that stays running until ``free``, counting how much runs at once."""

    def __init__(self):
        self.lock, self.go = threading.Lock(), threading.Event()
        self.running = self.most = 0

    def __call__(self):
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        self.go.wait(20)
        with self.lock:
            self.running -= 1
        return threading.current_thread().name


async def _until(ready):
    for _ in range(400):
        if ready():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


@pytest.mark.parametrize("remote,limit,threads", [
    (False, "EDITS_PER_ACCOUNT", "EDIT_THREADS"), (True, "REMOTE_PER_ACCOUNT", "REMOTE_THREADS")])
def test_one_account_leaves_threads_for_the_others(job, remote, limit, threads):
    limit, threads = getattr(app_module, limit), getattr(app_module, threads)
    assert limit < threads

    async def main():
        busy = _Busy()
        many = [asyncio.create_task(app_module._run_edit("a", busy, remote=remote))
                for _ in range(threads * 2)]
        try:
            await _until(lambda: busy.running == limit)
            # Another account, and the threads the jobs start on, answer meanwhile.
            other = await asyncio.wait_for(
                app_module._run_for("user-b", lambda: threading.current_thread().name, remote=remote), 10)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), 10) == "ran"
        finally:
            busy.go.set()
        names = await asyncio.gather(*many)         # the ones that waited ran too
        assert busy.most == limit
        return {other.split("_")[0], *(n.split("_")[0] for n in names)}
    assert asyncio.run(main()) == {"remote" if remote else "edit"}


def test_arguments_results_and_errors_pass_through(job):
    def fail():
        raise ValueError("as it was")

    async def main():
        for job_id in ("a", "self-host", "unknown"):
            assert await app_module._run_edit(job_id, lambda x, y: (x, y), 1, 2) == (1, 2)
            with pytest.raises(ValueError, match="as it was"):
                await app_module._run_edit(job_id, fail)
        # A failure gives its turn back.
        for _ in range(app_module.EDITS_PER_ACCOUNT + 1):
            with pytest.raises(ValueError):
                await asyncio.wait_for(app_module._run_edit("a", fail), 10)
    asyncio.run(main())


def test_the_editor_routes_leave_the_default_threads_alone():
    for fn in (app_module.edit_clip, app_module._rerender_locked, app_module._reframe_locked,
               app_module._set_clip_mode_locked, app_module.get_clip_scenes,
               app_module.generate_effects_config, app_module.add_subtitles,
               app_module.remove_subtitles, app_module.add_hook, app_module.translate_clip,
               app_module._deliver, app_module.thumbnail_upload, app_module.thumbnail_analyze,
               app_module.thumbnail_titles, app_module.thumbnail_generate,
               app_module.thumbnail_frames, app_module.thumbnail_describe,
               app_module.saasshorts_analyze, app_module.saasshorts_actor_options):
        source = inspect.getsource(fn)
        assert re.search(r"_run_(edit|for)\(", source), fn.__name__
        assert not re.search(r"run_in_executor\(\s*None", source), fn.__name__


@pytest.fixture()
def actors(job, monkeypatch, tmp_path):
    """The actor pictures route for "user-a", its pictures drawn by ``made``."""
    async def owner(request):
        return "user-a"
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    monkeypatch.setattr(app_module, "_owner_id", owner)
    made = []

    def generate(description, key, out_dir, slug, count, product_description=None, *, pixeldojo_key=None):
        assert pixeldojo_key is None
        made.append((threading.current_thread().name.split("_")[0], description, count,
                     product_description))
        return [f"{out_dir}/{slug}_{i}.png" for i in range(count)]
    monkeypatch.setattr(app_module, "generate_actor_images", generate)

    async def ask(**body):
        return await app_module.saasshorts_actor_options(
            app_module.SaaSActorRequest(**{"actor_description": "a man", **body}), None, "key")
    return ask, made


def test_actor_pictures_answer_as_before(actors, monkeypatch):
    ask, made = actors
    stored = []

    def upload(path, description="", owner_tag=None):
        stored.append(description)
        return None if path.endswith("_1.png") else "https://pictures.example/" + path[-11:]
    monkeypatch.setattr(app_module, "upload_actor_to_s3", upload)
    images = asyncio.run(ask(product_description="a mug"))["images"]
    assert made == [("remote", "a man", 3, "a mug")]
    assert stored == ["a man (holding a mug)"] * 3
    assert images[0] == images[2].replace("_2.png", "_0.png") == "https://pictures.example/actor_0.png"
    # The one that could not be stored is served from here.
    assert re.fullmatch(r"/videos/saas_actors_[0-9a-f-]{36}/actor_1\.png", images[1])


@pytest.mark.parametrize("asked,count", [(1, 1), (3, 3), (10, 10), (11, 10), (100000, 10), (0, 1)])
def test_actor_pictures_per_request_are_bounded(actors, monkeypatch, asked, count):
    ask, made = actors
    monkeypatch.setattr(app_module, "upload_actor_to_s3", lambda *a, **k: "u")
    assert len(asyncio.run(ask(num_options=asked))["images"]) == count
    assert made[0][2] == count


def test_actor_pictures_leave_the_job_threads_free(actors, monkeypatch):
    ask, _ = actors
    busy = _Busy()

    def generate(*args, **kwargs):
        busy()
        return []
    monkeypatch.setattr(app_module, "generate_actor_images", generate)

    async def main():
        many = [asyncio.create_task(ask()) for _ in range(app_module.REMOTE_THREADS * 2)]
        try:
            await _until(lambda: busy.running == app_module.REMOTE_PER_ACCOUNT)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), 10) == "ran"
        finally:
            busy.go.set()
        assert await asyncio.gather(*many) == [{"images": []}] * len(many)
        assert busy.most == app_module.REMOTE_PER_ACCOUNT
    asyncio.run(main())
