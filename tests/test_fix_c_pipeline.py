"""Regression tests for the area C audit findings (processing pipeline):
spending guards, clip length band, cut past the end, auto-replacement."""
import json
import math
import os
import shutil
import subprocess
import threading
import time

import httpx
import pytest

import ai_usage
import clip_selection
import gaming_moments
import llm_route
import moment_bounds


# ------------------------------------------------------------ C-01 xAI ledger
def _route_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_ROUTE_CLIPS", "xai")
    monkeypatch.setenv("XAI_API_KEY", "fake-key-not-real")
    monkeypatch.setenv("XAI_DAILY_BUDGET_USD", "0.5")
    monkeypatch.setenv("XAI_BASE_URL", "http://xai.invalid/v1")
    monkeypatch.setenv("LLM_ROUTE_STATE_DIR", str(tmp_path / "route"))


def _transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_route, "_client", lambda **kw: httpx.Client(transport=transport))


def test_billed_answers_that_fail_the_schema_count_against_the_budget(monkeypatch, tmp_path):
    from pydantic import BaseModel

    class Schema(BaseModel):
        windows: list[int]

    _route_env(monkeypatch, tmp_path)
    calls = {"xai": 0, "gemini": 0}

    def handler(request):
        calls["xai"] += 1
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"windows": "not-a-list"})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "cost_in_usd_ticks": 2_000_000_000}})

    _transport(monkeypatch, handler)

    def gemini():
        calls["gemini"] += 1
        return {"windows": [1]}, {"provider": "gemini", "total_cost": 0.0}

    costs = [llm_route.run("clips", "prompt", Schema, gemini)[1] for _ in range(5)]
    # 0.20 USD per call against 0.50 a day: the fourth call is not sent.
    assert calls["xai"] == 3 and calls["gemini"] == 5
    assert llm_route.spent_usd("day") == pytest.approx(0.6)
    # The job's own cost record sees what xAI billed for the refused answers.
    summary = llm_route.summarize(costs)["by_provider"]
    assert summary["xai"]["total_cost"] == pytest.approx(0.6) and summary["xai"]["failed_calls"] == 3


def test_a_truncated_answer_counts_against_the_budget(monkeypatch, tmp_path):
    _route_env(monkeypatch, tmp_path)
    _transport(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": "{\"a\": "}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 4000, "cost_in_usd_ticks": 3_000_000_000}}))
    llm_route.run("clips", "p", None, lambda: ({}, {"provider": "gemini"}))
    assert llm_route.spent_usd("day") == pytest.approx(0.3)


def test_an_unreadable_billed_cost_falls_back_to_the_price_list(monkeypatch, tmp_path):
    _route_env(monkeypatch, tmp_path)
    _transport(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": "{\"a\": 1}"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "cost_in_usd_ticks": "lots"}}))
    parsed, cost = llm_route.run("clips", "p", None, lambda: ({}, {"provider": "gemini"}))
    assert parsed == {"a": 1} and cost["price_estimated"] and math.isfinite(cost["total_cost"])
    assert cost["total_cost"] > 0 and llm_route.spent_usd("day") == pytest.approx(cost["total_cost"])


# ---------------------------------------------------------- C-02 condense
def test_condense_never_runs_past_the_maximum():
    out = moment_bounds.condense(0.0, 60.0, 55.0, 30.0, words=[{"s": 35.0, "e": 36.0}])
    if out is not None:
        end, (a, b) = out
        assert (a - 0.0) + (end - b) <= 30.0


def test_condense_band_over_random_moments():
    import random
    rng = random.Random(11)
    for _ in range(3000):
        start = rng.uniform(0, 100)
        end = start + rng.uniform(5, 120)
        payoff = rng.uniform(start, end)
        high = rng.choice([15.0, 30.0, 45.0, 60.0])
        words = []
        t = start
        while t < end:
            d = rng.uniform(0.1, 1.0)
            words.append({"s": t, "e": t + d})
            t += d + rng.uniform(0.0, 0.6)
        out = moment_bounds.condense(start, end, payoff, high, words=words)
        if out is None:
            continue
        new_end, (a, b) = out
        assert (a - start) + (new_end - b) <= high + 1e-6


def test_choose_and_plan_stay_inside_the_maximum():
    import viral_edit
    clip = gaming_moments.proposals([{
        "start": "00:00", "payoff": "00:55", "end": "01:00", "setup": "s", "event": "e", "outcome": "o",
        "viral_hook_text": "h", "video_title_for_youtube_short": "t", "description": "d",
        "hook": 9, "action": 9, "emotion": 9, "clarity": 9, "payoff_strength": 9, "pacing": 9}], 0.0, 120.0)
    kept = gaming_moments.choose(clip, limit=5, words=[{"s": 35.0, "e": 36.0}], duration=120.0,
                                 min_seconds=15.0, max_seconds=30.0, cuts=lambda a, b: [], dropped={})
    assert kept
    c = kept[0]
    plan = viral_edit.plan(c["start"], c["end"], words=(), cold_open=False, dead_air_cuts=False,
                           limits=(15.0, 30.0), jumps=[tuple(j) for j in c.get("skip") or ()])
    assert plan["duration"] <= 30.0


# ------------------------------------------------------ C-03 vision pass band
def _vision_short(start, end):
    return {"start": start, "end": end, "predicted_score": 80, "video_description_for_tiktok": "d",
            "video_description_for_instagram": "d", "video_title_for_youtube_short": "t", "viral_hook_text": "h"}


def test_vision_pass_holds_the_length_band(monkeypatch):
    main = pytest.importorskip("main")
    answer = {"shorts": [_vision_short(0, 2400), _vision_short(100, 102), _vision_short(300, 330),
                         _vision_short(50, 40), _vision_short("x", 10), "junk"]}
    monkeypatch.setattr(main, "_watch_file", lambda *a, **k: (json.loads(json.dumps(answer)), None))
    shorts, _ = main._visual_pass(None, "m", "x.mp4", 2400.0, "en", 3, 15, 15.0, 60.0)
    spans = [(s["start"], s["end"]) for s in shorts]
    assert spans and all(15.0 - 0.5 <= b - a <= 60.0 + 0.5 and 0 <= a < b <= 2400 for a, b in spans)
    assert (300.0, 330.0) in spans


def test_vision_pass_drops_nan_times(monkeypatch):
    main = pytest.importorskip("main")
    text = ('{"shorts": [{"start": NaN, "end": NaN, "predicted_score": 50, "video_description_for_tiktok": "d",'
            '"video_description_for_instagram": "d", "video_title_for_youtube_short": "t", "viral_hook_text": "h"}]}')
    monkeypatch.setattr(main, "_watch_file", lambda *a, **k: (json.loads(text), None))
    shorts, _ = main._visual_pass(None, "m", "x.mp4", 1800.0, "en", 3, 15, 15.0, 60.0)
    assert shorts == []


def test_a_source_shorter_than_the_minimum_gives_its_whole_length():
    main = pytest.importorskip("main")
    assert main._fit_length_band(2.0, 6.0, 10.0, 15.0, 60.0) == (0.0, 10.0)
    assert main._fit_length_band(0.0, 5.0, None, 15.0, 60.0) is None


# ------------------------------------------------- C-04 transcript path band
def _tx(duration, step=15.0):
    segs, t = [], 0.0
    while t < duration:
        segs.append({"start": t, "end": min(duration, t + step), "text": f"words at {t}",
                     "words": [{"word": "w", "start": t, "end": t + 0.4}]})
        t += step
    return {"language": "en", "segments": segs}


def _clip(s, e, score=80):
    return {"start": s, "end": e, "source_window_id": "window_001", "predicted_score": score,
            "video_description_for_tiktok": "d", "video_description_for_instagram": "d",
            "video_title_for_youtube_short": "t", "viral_hook_text": "h", "why": "w"}


def test_transcript_path_holds_the_minimum_length(monkeypatch):
    main = pytest.importorskip("main")
    monkeypatch.setenv("CLIP_MIN_SECONDS", "30")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "60")
    detail = [_clip(585, 592, 90), _clip(100, 140, 70)]

    def fake_stage(client, model, prompt, schema, checkpoint=None):
        if schema is main.gemini_worker.ScoreResponse:
            ids = [w["id"] for w in json.loads(prompt.split("WINDOWS_JSON:")[-1].split("Return only:")[0])]
            return {"windows": [{"id": i, "start": 0, "end": 1, "score": 90 - n, "reason": "r"}
                                for n, i in enumerate(ids)]}, None
        return {"shorts": [dict(c) for c in detail]}, None

    monkeypatch.setattr(main, "_run_gemini_stage", fake_stage)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-not-used")
    monkeypatch.setattr(main.genai, "Client", lambda api_key=None: object())
    out = main.get_viral_clips(_tx(600.0), 600.0)
    lengths = [c["end"] - c["start"] for c in out["shorts"]]
    assert lengths and all(29.5 <= n <= 60.5 for n in lengths)
    assert all(0 <= c["start"] < c["end"] <= 600 for c in out["shorts"])


# ------------------------------------------------- C-05 limit reported as such
def _spend_today(usd):
    ai_usage.record(feature="test", model="gemini-3.1-flash-lite",
                    cost={"input_tokens": 1, "output_tokens": 1, "total_cost": usd}, job="other-job")


def _guarded_client(main, monkeypatch, sent):
    class Models:
        def _original(self, **kw):
            sent.append(kw)
            raise AssertionError("a call went out past the limit")
        generate_content = ai_usage._wrap(_original)

    class Client:
        def __init__(self, api_key=None):
            self.models = Models()

    monkeypatch.setattr(main.genai, "Client", Client)
    monkeypatch.setattr(main.llm_backend, "active", lambda: False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-not-used")


def test_a_spending_limit_stops_clip_selection_with_its_message(monkeypatch):
    main = pytest.importorskip("main")
    monkeypatch.setenv("GEMINI_BUDGET_DAY_USD", "1")
    _spend_today(2.0)
    sent = []
    _guarded_client(main, monkeypatch, sent)
    with pytest.raises(ai_usage.BudgetExceeded, match="spending limit for today"):
        main.get_viral_clips(_tx(300.0), 300.0)
    assert not sent


def test_the_vision_pass_stops_at_a_spending_limit(monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    monkeypatch.delenv("CONTENT_TYPE", raising=False)
    monkeypatch.setenv(main.content_types.OPTION, "")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-not-used")
    monkeypatch.setattr(main.genai, "Client", lambda api_key=None: object())
    monkeypatch.setattr(main, "vision_segments", lambda *a: [(0.0, 100.0), (100.0, 200.0), (200.0, 300.0)])
    cut = []
    monkeypatch.setattr(main, "_vision_proxy", lambda src, s0, s1, out: cut.append((s0, s1)))

    def refuse(*a, **k):
        raise ai_usage.BudgetExceeded("Gemini spending limit for today reached: about $5.00 estimated.")

    monkeypatch.setattr(main, "_visual_pass", refuse)
    with pytest.raises(ai_usage.BudgetExceeded):
        main.get_visual_clips(str(tmp_path / "v.mp4"), 300.0)
    assert cut == [(0.0, 100.0)]            # no later stretch was cut or uploaded


def test_the_job_exits_with_the_limit_message():
    """main's analysis step turns the refusal into its own message."""
    # Read as text, not imported: it runs where main's heavy imports are absent (CI).
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")) as handle:
        src = handle.read()
    assert 'except ai_usage_refusal() as e:\n' in src and 'sys.exit(f"❌ {e}")' in src


# ---------------------------------------------------- C-06 cut past the end
@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_a_start_past_the_end_keeps_the_source(tmp_path):
    main = pytest.importorskip("main")
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=10:duration=3", "-pix_fmt", "yuv420p", str(src)],
                   check=True, timeout=60)
    before = src.read_bytes()
    with pytest.raises(RuntimeError, match="past the end"):
        main.cap_source_duration(str(src), 0.1, start_seconds=30.0, exact=True)
    assert src.read_bytes() == before


class Blind:
    """OpenCV that cannot read the source's length."""
    def __init__(self, *a):
        pass

    def get(self, prop):
        return 0.0

    def release(self):
        pass


def _source(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=10:duration=3", "-pix_fmt", "yuv420p", str(src)],
                   check=True, timeout=60)
    return src


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_a_start_past_the_end_is_seen_by_ffprobe_when_opencv_is_blind(tmp_path, monkeypatch):
    main = pytest.importorskip("main")
    src = _source(tmp_path)
    before = src.read_bytes()
    monkeypatch.setattr(main.cv2, "VideoCapture", Blind)
    with pytest.raises(RuntimeError, match="past the end"):
        main.cap_source_duration(str(src), 0.1, start_seconds=30.0)
    assert src.read_bytes() == before


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_an_empty_cut_never_replaces_the_source(tmp_path, monkeypatch):
    """No length known before cutting: the empty result is refused."""
    main = pytest.importorskip("main")
    src = _source(tmp_path)
    before = src.read_bytes()
    real = main._media_seconds
    monkeypatch.setattr(main, "_media_seconds", lambda p: None if p == str(src) else real(p))
    monkeypatch.setattr(main.cv2, "VideoCapture", Blind)
    with pytest.raises(RuntimeError):
        main.cap_source_duration(str(src), 0.1, start_seconds=30.0, exact=True)
    assert src.read_bytes() == before


# ------------------------------------------------------ C-07 atomic limits
def test_concurrent_calls_cannot_all_pass_one_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_BUDGET_JOB_USD", "0.10")
    ai_usage.set_job("job-a")
    try:
        barrier = threading.Barrier(6)
        passed = []

        def one():
            barrier.wait()
            try:
                token = ai_usage.reserve("job-a", feature="t", model="m")
            except ai_usage.BudgetExceeded:
                return
            passed.append(1)
            time.sleep(0.2)
            ai_usage.record(feature="t", model="m", cost={"total_cost": 0.09}, job="job-a", reservation=token)

        threads = [threading.Thread(target=one) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(passed) < 6
        assert ai_usage.spent("job-a")["job"] <= 0.10 + 0.09 + 1e-9
    finally:
        ai_usage.set_job(None)


def test_a_settled_reservation_is_one_call(monkeypatch):
    token = ai_usage.reserve("j1", feature="f", model="m")
    assert ai_usage.spent("j1")["job_calls"] == 1
    ai_usage.record(feature="f", model="m", cost={"total_cost": 0.02}, job="j1", reservation=token)
    used = ai_usage.spent("j1")
    assert used["job_calls"] == 1 and used["job"] == pytest.approx(0.02)
    assert ai_usage.summary()["today"]["calls"] == 1


def test_a_reservation_never_settled_stops_counting(monkeypatch):
    ai_usage.reserve("j1", feature="f", model="m")
    later = time.time() + ai_usage.RESERVE_TTL + 5
    assert ai_usage.spent("j1", now=later)["job_calls"] == 0


def test_the_async_guard_does_not_block_the_event_loop(monkeypatch):
    import asyncio

    class Models:
        async def _original(self, **kw):
            return None
        generate_content = ai_usage._wrap_async(_original)

    used_threads = []
    real_reserve = ai_usage.reserve

    def spy(*a, **k):
        used_threads.append(threading.current_thread() is threading.main_thread())
        return real_reserve(*a, **k)

    monkeypatch.setattr(ai_usage, "reserve", spy)
    asyncio.run(Models().generate_content(model="m"))
    assert used_threads == [False]
    assert ai_usage.spent()["day"] == 0 and ai_usage.summary()["today"]["calls"] == 1


# ------------------------------------------------ C-08 failed auto-replacement
def test_a_failed_replacement_puts_the_original_back_still_failed(monkeypatch):
    main = pytest.importorskip("main")
    import candidate_review
    original = {"start": 10.0, "end": 40.0, "video_title_for_youtube_short": "original"}
    other = {"start": 100.0, "end": 130.0, "video_title_for_youtube_short": "fine"}
    shorts = [original, other]
    pool = [{"start": 200.0, "end": 230.0, "video_title_for_youtube_short": "reserve"}]
    monkeypatch.setattr(candidate_review, "holds", lambda clip: True)
    rendered = []

    def render(i, clip):
        rendered.append(clip["video_title_for_youtube_short"])
        raise RuntimeError("render failed")

    done = main.auto_replace_failed(shorts, [0], pool, lambda entry: dict(entry), render)
    assert done == [] and rendered == ["reserve"]
    assert shorts[0] is original and shorts[0]["video_title_for_youtube_short"] == "original"
    assert shorts[0]["quality"]["valid"] is False and shorts[0]["quality"]["issues"]
    assert "replaced" not in shorts[0] and shorts[1] is other


def test_a_rendered_replacement_takes_the_place(monkeypatch):
    main = pytest.importorskip("main")
    import candidate_review
    shorts = [{"start": 10.0, "end": 40.0, "video_title_for_youtube_short": "original",
               "quality": {"valid": False, "issues": ["bad"]}}]
    pool = [{"start": 200.0, "end": 230.0, "video_title_for_youtube_short": "reserve"}]
    monkeypatch.setattr(candidate_review, "holds", lambda clip: True)
    done = main.auto_replace_failed(shorts, [0], pool, lambda entry: dict(entry), lambda i, clip: True)
    assert done == [0] and shorts[0]["video_title_for_youtube_short"] == "reserve"
    assert shorts[0]["replaced"]["reason"] == "render_failed"


# --------------------------------------------------------------- C-09 inputs
def test_a_clock_past_its_range_is_refused():
    assert gaming_moments.seconds("4:75") is None
    assert gaming_moments.seconds("1:75:00") is None
    assert gaming_moments.seconds("4:59.5") == pytest.approx(299.5)
    assert gaming_moments.seconds("120:30") == pytest.approx(7230.0)


def test_non_finite_length_settings_fall_back(monkeypatch):
    monkeypatch.setenv("CLIP_MIN_SECONDS", "nan")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "inf")
    lo, hi = clip_selection.clip_duration_bounds()
    assert (lo, hi) == (15.0, 60.0)


def test_proposals_skip_what_is_not_a_moment():
    assert gaming_moments.proposals(["junk", None, 3], 0.0, 100.0) == []
    assert gaming_moments.proposals("not a list", 0.0, 100.0) == []
