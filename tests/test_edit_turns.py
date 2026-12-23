"""Edits and dubs run on threads of their own, and one account takes only its
turns of them (app._run_edit)."""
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


@pytest.mark.parametrize("dub,limit,threads", [
    (False, "EDITS_PER_ACCOUNT", "EDIT_THREADS"), (True, "DUBS_PER_ACCOUNT", "DUB_THREADS")])
def test_one_account_leaves_threads_for_the_others(job, dub, limit, threads):
    limit, threads = getattr(app_module, limit), getattr(app_module, threads)
    assert limit < threads

    async def main():
        busy = _Busy()
        many = [asyncio.create_task(app_module._run_edit("a", busy, dub=dub))
                for _ in range(threads * 2)]
        try:
            await _until(lambda: busy.running == limit)
            # Another account, and the threads the jobs start on, answer meanwhile.
            other = await asyncio.wait_for(
                app_module._run_edit("b", lambda: threading.current_thread().name, dub=dub), 10)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), 10) == "ran"
        finally:
            busy.go.set()
        names = await asyncio.gather(*many)         # the ones that waited ran too
        assert busy.most == limit
        return {other.split("_")[0], *(n.split("_")[0] for n in names)}
    assert asyncio.run(main()) == {"dub" if dub else "edit"}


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
               app_module._deliver):
        source = inspect.getsource(fn)
        assert "_run_edit(" in source, fn.__name__
        assert not re.search(r"run_in_executor\(\s*None", source), fn.__name__
