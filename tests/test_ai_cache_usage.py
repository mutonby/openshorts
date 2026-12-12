"""The AI cache (ai_cache.py) and the Gemini ledger and limits (ai_usage.py):
an answer is paid for once per footage, model, prompt and settings; any
change asks again; and no call is sent past a limit."""
import json
import os
import time
from types import SimpleNamespace

import pytest

import ai_cache
import ai_usage


@pytest.fixture(autouse=True)
def _own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("AI_USAGE_DB", str(tmp_path / "usage.sqlite3"))
    monkeypatch.delenv("AI_USAGE_JOB", raising=False)
    monkeypatch.delenv("AI_CACHE", raising=False)
    for name in ("GEMINI_BUDGET_JOB_USD", "GEMINI_BUDGET_DAY_USD", "GEMINI_BUDGET_MONTH_USD", "GEMINI_MAX_CALLS_PER_JOB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ai_usage, "_job", None)
    ai_cache.stats.update(hits=0, misses=0, saved_usd=0.0)


# --------------------------------------------------------------------------
# ai_cache
# --------------------------------------------------------------------------

def test_every_part_of_a_key_decides_it():
    base = ai_cache.key("stage", "model-a", "prompt", {"x": 1})
    assert base == ai_cache.key("stage", "model-a", "prompt", {"x": 1})
    for other in (ai_cache.key("stage", "model-b", "prompt", {"x": 1}), ai_cache.key("stage", "model-a", "prompt!", {"x": 1}),
                  ai_cache.key("stage", "model-a", "prompt", {"x": 2}), ai_cache.key("watch", "model-a", "prompt", {"x": 1})):
        assert other != base


def test_a_change_of_code_meaning_empties_the_cache(monkeypatch):
    before = ai_cache.key("stage", "m", "p")
    monkeypatch.setattr(ai_cache, "VERSION", ai_cache.VERSION + 1)
    assert ai_cache.key("stage", "m", "p") != before


def test_the_digest_is_of_the_bytes_not_the_name_or_size(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "renamed.mp4"
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"x" * 1000)
    assert ai_cache.digest(a) == ai_cache.digest(b)            # same footage, any name
    first = ai_cache.digest(a)
    time.sleep(0.01)
    a.write_bytes(b"y" * 1000)                                  # same size, other content
    assert ai_cache.digest(a) != first
    assert ai_cache.digest(tmp_path / "missing.mp4") is None


def test_the_digest_is_computed_once_per_file_version(tmp_path, monkeypatch):
    path = tmp_path / "s.mp4"
    path.write_bytes(b"z" * 5000)
    first = ai_cache.digest(path)
    opened = []
    real_open = open

    def watching(name, *args, **kwargs):
        opened.append(str(name))
        return real_open(name, *args, **kwargs)
    monkeypatch.setattr("builtins.open", watching)
    assert ai_cache.digest(path) == first and str(path) not in opened   # the memo, not the file


def test_put_get_and_what_a_hit_saved():
    ident = ai_cache.key("stage", "m", "p")
    assert ai_cache.get("stage", ident) is None
    assert ai_cache.put("stage", ident, {"clips": [1, 2]}, cost_usd=0.0123, model="m")
    assert ai_cache.get("stage", ident) == {"clips": [1, 2]}
    assert ai_cache.stats["hits"] == 1 and ai_cache.stats["saved_usd"] == pytest.approx(0.0123)
    summary = ai_usage.summary()
    assert summary["today"]["cache_hits"] == 1 and summary["today"]["saved_usd"] == pytest.approx(0.0123)
    assert summary["today"]["calls"] == 0 and summary["today"]["est_usd"] == 0     # a hit is not a call


def test_turned_off_it_neither_keeps_nor_answers(monkeypatch):
    ident = ai_cache.key("stage", "m", "p")
    ai_cache.put("stage", ident, {"a": 1})
    monkeypatch.setenv("AI_CACHE", "0")
    assert ai_cache.get("stage", ident) is None and not ai_cache.put("stage", ident, {"a": 2})


def test_a_damaged_entry_is_a_miss(tmp_path):
    ident = ai_cache.key("stage", "m", "p")
    ai_cache.put("stage", ident, {"a": 1})
    path = ai_cache._path("stage", ident)
    with open(path, "w") as handle:
        handle.write("{not json")
    assert ai_cache.get("stage", ident) is None


def test_the_size_cap_drops_the_least_recently_used():
    idents = [ai_cache.key("stage", n) for n in range(6)]
    for n, ident in enumerate(idents):
        ai_cache.put("stage", ident, {"pad": "x" * 2000})
        os.utime(ai_cache._path("stage", ident), (1000 + n, 1000 + n))
    ai_cache.get("stage", idents[0])           # used now: kept
    assert ai_cache.prune(limit=7000) > 0
    assert ai_cache.get("stage", idents[0]) is not None and ai_cache.get("stage", idents[1]) is None


# --------------------------------------------------------------------------
# ai_usage
# --------------------------------------------------------------------------

def cost(usd):
    return {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 0, "cached_tokens": 0, "total_cost": usd}


def test_spending_per_job_day_and_month():
    ai_usage.record(feature="main", model="m", cost=cost(0.4), job="j1")
    ai_usage.record(feature="main", model="m", cost=cost(0.3), job="j2")
    used = ai_usage.spent("j1")
    assert used["job"] == pytest.approx(0.4) and used["job_calls"] == 1
    assert used["day"] == pytest.approx(0.7) and used["month"] == pytest.approx(0.7)


@pytest.mark.parametrize("env,value,spend,message", [
    ("GEMINI_BUDGET_JOB_USD", "0.5", 0.6, "this job"),
    ("GEMINI_BUDGET_DAY_USD", "0.5", 0.6, "today"),
    ("GEMINI_BUDGET_MONTH_USD", "0.5", 0.6, "this month"),
])
def test_a_reached_limit_refuses_the_next_call(monkeypatch, env, value, spend, message):
    monkeypatch.setenv(env, value)
    ai_usage.check("j1")
    ai_usage.record(feature="main", model="m", cost=cost(spend), job="j1")
    with pytest.raises(ai_usage.BudgetExceeded, match=message):
        ai_usage.check("j1")


def test_zero_turns_a_limit_off(monkeypatch):
    for name in ("GEMINI_BUDGET_JOB_USD", "GEMINI_BUDGET_DAY_USD", "GEMINI_BUDGET_MONTH_USD", "GEMINI_MAX_CALLS_PER_JOB"):
        monkeypatch.setenv(name, "0")
    ai_usage.record(feature="main", model="m", cost=cost(500), job="j1")
    ai_usage.check("j1")


def test_a_runaway_loop_stops_at_the_call_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_CALLS_PER_JOB", "3")
    for _ in range(3):
        ai_usage.record(feature="main", model="m", status="error", job="j1")   # failures count too
    with pytest.raises(ai_usage.BudgetExceeded, match="call limit"):
        ai_usage.check("j1")
    ai_usage.check("j2")                         # another job is not held back


def test_limits_saved_from_the_dashboard_win_over_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_BUDGET_DAY_USD", "9")
    assert ai_usage.limits()["day_usd"] == 9
    saved = ai_usage.save_limits({"job_usd": 0.5, "day_usd": 2, "month_usd": 10, "job_calls": 50})
    assert saved == {"job_usd": 0.5, "day_usd": 2.0, "month_usd": 10.0, "job_calls": 50}
    for bad in ({"job_usd": -1, "day_usd": 2, "month_usd": 10, "job_calls": 50},
                {"job_usd": 1, "day_usd": True, "month_usd": 10, "job_calls": 50},
                {"job_usd": 1, "day_usd": 2, "month_usd": 10}):
        with pytest.raises(ValueError):
            ai_usage.save_limits(bad)


def test_the_guard_sits_on_every_generate_content(monkeypatch):
    from google.genai import models

    calls = []

    def fake(self, *args, **kwargs):
        calls.append(kwargs.get("model"))
        return SimpleNamespace(usage_metadata=SimpleNamespace(prompt_token_count=1_000_000, candidates_token_count=0,
                                                              thoughts_token_count=0, cached_content_token_count=0))
    monkeypatch.setattr(models.Models, "generate_content", fake)
    monkeypatch.setattr(ai_usage, "_installed", False)
    assert ai_usage.install() and ai_usage.install()       # idempotent
    ai_usage.set_job("j9")
    try:
        client = SimpleNamespace()
        models.Models.generate_content(client, model="gemini-3.1-flash-lite", contents="x")
        rows = ai_usage.summary()["jobs"]
        assert calls == ["gemini-3.1-flash-lite"] and rows[0]["job"] == "j9" and rows[0]["calls"] == 1
        assert rows[0]["est_usd"] > 0
        monkeypatch.setenv("GEMINI_BUDGET_JOB_USD", str(rows[0]["est_usd"] / 2))
        with pytest.raises(ai_usage.BudgetExceeded):
            models.Models.generate_content(client, model="gemini-3.1-flash-lite", contents="x")
        assert len(calls) == 1                              # refused before it was sent
    finally:
        ai_usage.set_job(None)


def test_a_failed_call_is_recorded_and_raised(monkeypatch):
    from google.genai import models

    def broken(self, *args, **kwargs):
        raise ConnectionError("down")
    monkeypatch.setattr(models.Models, "generate_content", broken)
    monkeypatch.setattr(ai_usage, "_installed", False)
    ai_usage.install()
    with pytest.raises(ConnectionError):
        models.Models.generate_content(SimpleNamespace(), model="m", contents="x")
    assert ai_usage.summary()["today"]["errors"] == 1


# --------------------------------------------------------------------------
# The call sites: a second job on the same footage pays nothing
# --------------------------------------------------------------------------

def test_the_clip_picker_answers_once_for_the_same_prompt(monkeypatch):
    main = pytest.importorskip("main")
    import gemini_worker
    from pydantic import BaseModel

    class Answer(BaseModel):
        clips: list[int]

    sent = []

    class Models:
        def generate_content(self, model, contents, config):
            sent.append(contents)
            return SimpleNamespace(parsed=Answer(clips=[1, 2]), text='{"clips":[1,2]}', candidates=[],
                                   prompt_feedback=None, usage_metadata=None)
    monkeypatch.setattr(gemini_worker, "raise_if_blocked", lambda response: None)
    client = SimpleNamespace(models=Models())
    first = main._model_stage_call(client, "gemini-3.1-flash-lite", "the transcript", Answer)
    again = main._model_stage_call(client, "gemini-3.1-flash-lite", "the transcript", Answer)
    other = main._model_stage_call(client, "gemini-3.1-flash-lite", "another transcript", Answer)
    assert first[0] == again[0] == other[0] == {"clips": [1, 2]}
    assert sent == ["the transcript", "another transcript"]
    assert again[1]["from_cache"] and again[1]["total_cost"] == 0


def test_a_refused_call_is_not_retried(monkeypatch):
    main = pytest.importorskip("main")

    tries = []

    class Models:
        def generate_content(self, **kwargs):
            tries.append(1)
            raise ai_usage.BudgetExceeded("Gemini spending limit for today reached")
    monkeypatch.setattr(main.time, "sleep", lambda s: pytest.fail("slept on a refusal"))
    with pytest.raises(ai_usage.BudgetExceeded):
        main._model_stage_call(SimpleNamespace(models=Models()), "m", "p", dict)
    assert tries == [1]


def test_the_moment_check_is_asked_once_per_footage_and_question(monkeypatch, tmp_path):
    import candidate_review as cr
    import gemini_worker
    import hook_grounding

    video = tmp_path / "v.mp4"
    video.write_bytes(b"footage")
    asked = []
    monkeypatch.setattr(hook_grounding, "frames_at", lambda path, times, width=None: [b"jpg"] * len(times))

    def ask(frames, prompt, api_key, schema=None):
        asked.append(prompt)
        hook_grounding.last.cost, hook_grounding.last.model = {"total_cost": 0.002}, "m"
        return {"decision": "keep", "evidence": "visible", "one_incident": "yes", "part_incidents": ["A"],
                "event_incident": "A", "differences": "", "hook": "clear", "visual_action": "clear",
                "reaction": "clear", "clarity": "clear", "payoff": "clear", "source_captions": False}
    monkeypatch.setattr(hook_grounding, "_ask_gemini", ask)
    clip = {"start": 100.0, "end": 120.0, "cuts": [], "moment": {"payoff": 112.0, "event": "e", "outcome": "o"}}
    first, _ = cr._moment_check(str(video), clip, None, "key")
    again, _ = cr._moment_check(str(video), dict(clip), None, "key")
    assert isinstance(again, gemini_worker.GameplayCheck) and again == first and len(asked) == 1
    cr._moment_check(str(video), {**clip, "moment": {**clip["moment"], "event": "other"}}, None, "key")
    assert len(asked) == 2                                   # another question: asked
    video.write_bytes(b"other footage")
    cr._moment_check(str(video), clip, None, "key")
    assert len(asked) == 3                                   # other bytes: asked


def test_a_transcript_is_made_once_per_file_and_settings(monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    import transcribe_backends

    media = tmp_path / "a.mp4"
    media.write_bytes(b"sound")
    made = []

    def transcribe(path):
        made.append(path)
        return {"language": "en", "segments": [{"start": 0, "end": 1, "text": "hi", "words": []}]}
    monkeypatch.setattr(transcribe_backends, "transcribe_media", transcribe)
    monkeypatch.setattr(transcribe_backends, "release_models", lambda: None)
    monkeypatch.setattr(transcribe_backends, "uses_gpu_for_transcription", lambda: False)
    assert main.transcribe_video(str(media)) == main.transcribe_video(str(media))
    assert len(made) == 1
    monkeypatch.setenv("WHISPER_MODEL", "large-v3")
    main.transcribe_video(str(media))
    assert len(made) == 2                                    # another recogniser: transcribed again


def test_the_usage_endpoint_is_local_and_reports_estimates(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module

    ai_usage.record(feature="main", model="m", cost=cost(0.25), job="job-1")
    client = TestClient(app_module.app, base_url="http://localhost", client=("127.0.0.1", 12345))
    data = client.get("/api/local/ai-usage").json()
    assert data["today"]["est_usd"] == pytest.approx(0.25) and "actual charge" in data["note"]
    saved = client.put("/api/local/ai-usage/limits", json={"job_usd": 0.5, "day_usd": 2, "month_usd": 10, "job_calls": 50})
    assert saved.status_code == 200 and saved.json()["limits"]["day_usd"] == 2
    assert client.put("/api/local/ai-usage/limits", json={"job_usd": -1, "day_usd": 2, "month_usd": 10,
                                                          "job_calls": 50}).status_code == 422
    remote = client.get("/api/local/ai-usage", headers={"X-Forwarded-For": "203.0.113.9"})
    assert remote.status_code == 403


def test_the_cloud_edition_keeps_its_own_metering(monkeypatch):
    monkeypatch.setenv("BILLING_ENABLED", "1")
    monkeypatch.setattr(ai_usage, "_installed", False)
    assert ai_usage.install() is False and not ai_cache.enabled()
    monkeypatch.setenv("AI_CACHE", "1")
    assert ai_cache.enabled()
