"""Per-stage xAI routing with Gemini fallback and the spending guard (llm_route.py)."""
import json
import os
import time

import httpx
import pytest
from pydantic import BaseModel

import llm_route


class Answer(BaseModel):
    windows: list


GOOD = {"windows": [{"id": "w0", "score": 80}]}


def _completion(content, usage=None, finish="stop"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": usage or {
            "prompt_tokens": 1000, "completion_tokens": 200,
            "prompt_tokens_details": {"cached_tokens": 256},
            "completion_tokens_details": {"reasoning_tokens": 0},
            "cost_in_usd_ticks": 15_000_000,
        },
    }


@pytest.fixture
def routed(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("LLM_ROUTE_", "XAI_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_ROUTE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_ROUTE_CLIPS", "xai")
    box = {"handler": lambda req: httpx.Response(200, json=_completion(json.dumps(GOOD))),
           "requests": []}

    def handler(request):
        box["requests"].append(request)
        return box["handler"](request)

    monkeypatch.setattr(llm_route, "_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(handler)))
    return box


def gemini_answer(calls):
    def call():
        calls.append(1)
        return {"windows": [{"id": "g", "score": 50}]}, {"total_cost": 0.001, "provider": "gemini",
                                                         "input_tokens": 900, "output_tokens": 150}
    return call


def _ledger(stage="clips"):
    days = llm_route.read_ledger().get("days") or {}
    return days[sorted(days)[-1]][stage] if days else {}


# --- routing ------------------------------------------------------------------

def test_default_is_gemini_and_untouched(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("LLM_ROUTE_", "XAI_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_ROUTE_STATE_DIR", str(tmp_path))
    sentinel = ({"x": 1}, {"total_cost": 0.5})
    assert llm_route.wants("clips") is False
    assert llm_route.run("clips", "p", Answer, lambda: sentinel) is sentinel
    raw = object()
    assert llm_route.respond("text", "p", lambda: raw) is raw
    assert os.listdir(tmp_path) == []  # nothing recorded, nothing read


def test_route_needs_the_key(routed, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY")
    assert llm_route.wants("clips") is False


def test_stage_routes_are_independent(routed, monkeypatch):
    assert llm_route.wants("clips") and not llm_route.wants("titles") and not llm_route.wants("text")
    monkeypatch.setenv("LLM_ROUTE_TITLES", "grok")
    assert llm_route.wants("titles")


def test_xai_answers_with_real_cost_and_ledger(routed):
    calls = []
    parsed, cost = llm_route.run("clips", "prompt", Answer, gemini_answer(calls))
    assert parsed == GOOD and calls == []
    assert cost["provider"] == "xai"
    assert cost["model"] == llm_route.DEFAULT_MODEL
    assert cost["cached_tokens"] == 256 and cost["input_tokens"] == 1000
    assert cost["total_cost"] == pytest.approx(0.0015)  # 15e6 ticks of 1e-10 USD
    assert cost["price_estimated"] is False
    body = json.loads(routed["requests"][0].content)
    assert body["model"] == llm_route.DEFAULT_MODEL
    assert body["response_format"]["type"] == "json_schema"
    assert body["messages"][-1]["content"] == "prompt"
    assert routed["requests"][0].headers["x-grok-conv-id"] == "clips-answer"
    rec = _ledger()
    assert rec["xai_calls"] == 1 and rec["xai_usd"] == pytest.approx(0.0015)
    assert rec["xai_cached_tokens"] == 256


def test_cost_estimated_from_prices_without_ticks(routed):
    routed["handler"] = lambda r: httpx.Response(200, json=_completion(json.dumps(GOOD), usage={
        "prompt_tokens": 1_000_000, "completion_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0}}))
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer([]))
    assert cost["price_estimated"] is True
    assert cost["total_cost"] == pytest.approx(1.25)


@pytest.mark.parametrize("response, reason", [
    (lambda r: httpx.Response(500, text="boom"), "http_5xx"),
    (lambda r: httpx.Response(402, text="no credits"), "credit"),
    (lambda r: httpx.Response(403, text="team has used all available credits"), "credit"),
    (lambda r: httpx.Response(429, text="slow down"), "rate_limit"),
    (lambda r: httpx.Response(401, text="bad key"), "auth"),
    (lambda r: httpx.Response(400, text='{"error":"Incorrect API key provided."}'), "auth"),
    (lambda r: httpx.Response(400, text="bad request"), "http_400"),
    (lambda r: httpx.Response(200, json=_completion("not json at all")), "invalid_json"),
    (lambda r: httpx.Response(200, json=_completion(json.dumps({"other": 1}))), "schema"),
    (lambda r: httpx.Response(200, json=_completion(json.dumps(GOOD), finish="length")), "truncated"),
    (lambda r: httpx.Response(200, text="<html>"), "invalid_body"),
])
def test_every_failure_falls_back_to_gemini_in_the_same_call(routed, response, reason):
    routed["handler"] = response
    calls = []
    parsed, cost = llm_route.run("clips", "p", Answer, gemini_answer(calls))
    assert calls == [1]
    assert parsed["windows"][0]["id"] == "g"
    assert cost["provider"] == "gemini" and cost["fallback_reason"] == reason
    assert _ledger()["fallbacks"] == {reason: 1}


def test_timeout_and_connect_errors_fall_back(routed):
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)
    routed["handler"] = slow
    calls = []
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer(calls))
    assert calls == [1] and cost["fallback_reason"] == "timeout"

    routed["requests"].clear()
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer(calls))
    assert routed["requests"] == [] and cost["gated_reason"] == "breaker_timeout"


def test_connect_error(routed):
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    routed["handler"] = down
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer([]))
    assert cost["fallback_reason"] == "connect"


def test_credit_refusal_opens_breaker_and_queues_one_alert(routed):
    routed["handler"] = lambda r: httpx.Response(402, text="no credits left")
    llm_route.run("clips", "p", Answer, gemini_answer([]))
    routed["requests"].clear()
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer([]))
    assert routed["requests"] == []
    assert cost["gated_reason"] == "breaker_credit"
    events = llm_route.take_events()
    assert len(events) == 1 and "refused the account" in events[0]
    assert llm_route.take_events() == []


def test_breaker_expires(routed):
    routed["handler"] = lambda r: httpx.Response(429, text="slow down")
    llm_route.run("clips", "p", Answer, gemini_answer([]))
    later = time.time() + 3600
    ok, why = llm_route.allowed("clips", now=later)
    assert ok, why


def test_gemini_errors_still_propagate(routed):
    routed["handler"] = lambda r: httpx.Response(500)

    def blocked():
        raise RuntimeError("policy block")
    with pytest.raises(RuntimeError, match="policy block"):
        llm_route.run("clips", "p", Answer, blocked)


def test_off_switch_file(routed, tmp_path):
    (tmp_path / "off").write_text("")
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer([]))
    assert routed["requests"] == [] and cost["gated_reason"] == "switched_off"
    (tmp_path / "off").unlink()
    _, cost = llm_route.run("clips", "p", Answer, gemini_answer([]))
    assert cost["provider"] == "xai"


def test_respond_wraps_text_call_sites(routed, monkeypatch):
    monkeypatch.setenv("LLM_ROUTE_TEXT", "xai")
    routed["handler"] = lambda r: httpx.Response(200, json=_completion('{"filter_string": "scale=1:1"}'))
    resp = llm_route.respond("text", "p", lambda: pytest.fail("gemini must not run"))
    assert json.loads(resp.text) == {"filter_string": "scale=1:1"}
    assert json.loads(routed["requests"][0].content)["response_format"] == {"type": "json_object"}

    routed["handler"] = lambda r: httpx.Response(503)
    gem = object()
    assert llm_route.respond("text", "p", lambda: gem) is gem


# --- spending guard: balance floor -------------------------------------------

@pytest.fixture
def balance(routed, monkeypatch):
    monkeypatch.setenv("XAI_MANAGEMENT_KEY", "test-mgmt")
    monkeypatch.setenv("XAI_TEAM_ID", "team-1")
    monkeypatch.setenv("XAI_BALANCE_FLOOR_USD", "100")
    monkeypatch.setenv("XAI_BALANCE_RESUME_MARGIN_USD", "20")
    # "cents": credit at the start of the month (negative, as xAI books it);
    # "used": what this month has used so far; "ledger": the settled ledger.
    box = {"cents": -50_000, "used": 0, "ledger": None, "status": 200, "hits": []}

    def handler(request):
        box["hits"].append(str(request.url))
        if box["status"] != 200:
            return httpx.Response(box["status"])
        if request.url.path.endswith("/postpaid/invoice/preview"):
            return httpx.Response(200, json={"coreInvoice": {
                "prepaidCredits": {"val": str(box["cents"])},
                "prepaidCreditsUsed": {"val": str(-box["used"])}}})
        ledger = box["cents"] if box["ledger"] is None else box["ledger"]
        return httpx.Response(200, json={"changes": [], "total": {"val": str(ledger)}})

    monkeypatch.setattr(llm_route, "_management_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(handler)))
    return box


def test_balance_parse_sign():
    assert llm_route._parse_balance({"total": {"val": "-123456"}}) == pytest.approx(1234.56)


def test_preview_subtracts_this_months_use():
    # Shape and signs as xAI sends them: credit and use both negative cents.
    doc = {"coreInvoice": {"prepaidCredits": {"val": "-70000"},
                           "prepaidCreditsUsed": {"val": "-1234"},
                           "totalWithCorr": {"val": "1234"}}}
    assert llm_route._parse_preview(doc) == pytest.approx(687.66)
    doc["coreInvoice"]["prepaidCreditsUsed"] = {"val": "1234"}
    assert llm_route._parse_preview(doc) == pytest.approx(687.66)
    doc["coreInvoice"].pop("prepaidCreditsUsed")
    assert llm_route._parse_preview(doc) == pytest.approx(700.0)


def test_balance_is_preview_net_of_unsettled_spend(balance):
    # The settled ledger still shows credit that last month and this one used.
    balance["ledger"], balance["cents"], balance["used"] = -80_000, -70_000, 1_234
    assert llm_route.refresh_balance(force=True) == pytest.approx(687.66)
    assert any(h.endswith("/v1/billing/teams/team-1/postpaid/invoice/preview")
               for h in balance["hits"])


def test_balance_takes_the_lower_of_preview_and_ledger(balance):
    balance["cents"], balance["used"], balance["ledger"] = -50_000, 0, -30_000
    assert llm_route.refresh_balance(force=True) == pytest.approx(300.0)


def test_floor_pause_hysteresis_and_resume(balance):
    t = time.time()
    ok, _ = llm_route.allowed("clips", now=t)
    assert ok and balance["hits"][0].endswith("/v1/billing/teams/team-1/postpaid/invoice/preview")

    balance["cents"] = -9_000  # $90: under the floor
    llm_route.refresh_balance(force=True, now=t + 1)
    ok, why = llm_route.allowed("clips", now=t + 2)
    assert not ok and why == "balance_floor"
    assert any("under the floor" in e for e in llm_route.take_events())

    balance["cents"] = -11_000  # $110: above the floor, inside the margin
    llm_route.refresh_balance(force=True, now=t + 3)
    ok, why = llm_route.allowed("clips", now=t + 4)
    assert not ok and why == "balance_floor"
    assert llm_route.take_events() == []

    balance["cents"] = -12_500  # $125: floor + margin passed
    llm_route.refresh_balance(force=True, now=t + 5)
    ok, _ = llm_route.allowed("clips", now=t + 6)
    assert ok
    events = llm_route.take_events()
    assert len(events) == 1 and "back on" in events[0]


def test_balance_cached_between_calls(balance):
    t = time.time()
    for i in range(5):
        llm_route.allowed("clips", now=t + i)
    assert len(balance["hits"]) == 2  # one refresh: invoice preview + ledger


def test_unreadable_balance_means_gemini(balance):
    balance["status"] = 500
    ok, why = llm_route.allowed("clips")
    assert not ok and why == "balance_unknown"
    assert llm_route.read_state()["balance_error"] == "HTTP 500"


def test_stale_balance_means_gemini(balance, monkeypatch):
    t = time.time()
    assert llm_route.allowed("clips", now=t)[0]
    balance["status"] = 500  # every refresh fails from now on
    ok, why = llm_route.allowed("clips", now=t + 1000)
    assert ok  # still inside XAI_BALANCE_MAX_AGE_SECONDS (1800)
    ok, why = llm_route.allowed("clips", now=t + 4000)
    assert not ok and why == "balance_unknown"


def test_no_refresh_on_api_threads(balance):
    ok, why = llm_route.allowed("clips", refresh=False)
    assert not ok and why == "balance_unknown" and balance["hits"] == []


def test_watch_tick_refreshes_and_reports(balance):
    balance["cents"] = -5_000
    texts = llm_route.watch_tick()
    assert len(balance["hits"]) == 2  # one refresh: invoice preview + ledger
    assert len(texts) == 1 and "under the floor" in texts[0]


def test_watch_tick_idle_without_routes(balance, monkeypatch):
    monkeypatch.delenv("LLM_ROUTE_CLIPS")
    assert llm_route.watch_tick() == [] and balance["hits"] == []


# --- spending guard: without a management key --------------------------------

def test_floor_without_balance_source_or_budget_is_gemini(routed, monkeypatch):
    monkeypatch.setenv("XAI_BALANCE_FLOOR_USD", "100")
    ok, why = llm_route.allowed("clips")
    assert not ok and why == "no_balance_source"
    monkeypatch.setenv("XAI_MONTHLY_BUDGET_USD", "50")
    assert llm_route.allowed("clips")[0]


def test_a_job_process_goes_by_the_balance_the_api_left(balance, monkeypatch):
    t = time.time()
    llm_route.watch_tick(now=t)                         # the API, with the key
    monkeypatch.delenv("XAI_MANAGEMENT_KEY")            # a job process
    monkeypatch.setenv("XAI_MONTHLY_BUDGET_USD", "50")
    seen = len(balance["hits"])
    assert llm_route.allowed("clips", now=t + 900) == (True, "")
    assert llm_route.allowed("clips", now=t + 4000) == (False, "balance_unknown")
    assert len(balance["hits"]) == seen

    monkeypatch.setenv("XAI_MANAGEMENT_KEY", "test-mgmt")
    balance["cents"] = -9_000                           # $90: under the floor
    llm_route.refresh_balance(force=True, now=t + 4001)
    monkeypatch.delenv("XAI_MANAGEMENT_KEY")
    assert llm_route.allowed("clips", now=t + 4002) == (False, "balance_floor")

    # A deployment that no longer reads the balance is bound by its budgets.
    monkeypatch.delenv("XAI_TEAM_ID")
    assert llm_route.allowed("clips", now=t + 4003)[0]


def _spend(tmp_path, day, usd):
    path = tmp_path / "ledger.json"
    led = json.loads(path.read_text()) if path.exists() else {}
    led.setdefault("days", {}).setdefault(day, {})["clips"] = {"xai_usd": usd}
    path.write_text(json.dumps(led))


def test_monthly_budget_pauses_until_next_month(routed, monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_MONTHLY_BUDGET_USD", "10")
    now = time.time()
    today = llm_route._today(now)
    _spend(tmp_path, today, 6.0)
    assert llm_route.allowed("clips", now=now)[0]
    _spend(tmp_path, today, 10.5)
    ok, why = llm_route.allowed("clips", now=now)
    assert not ok and why == "monthly_budget"
    assert any("monthly budget" in e for e in llm_route.take_events())
    next_month = now + 32 * 86400
    ok, _ = llm_route.allowed("clips", now=next_month)
    assert ok
    assert any("back on" in e for e in llm_route.take_events())


def test_daily_budget(routed, monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_DAILY_BUDGET_USD", "2")
    now = time.time()
    _spend(tmp_path, llm_route._today(now), 2.0)
    ok, why = llm_route.allowed("clips", now=now)
    assert not ok and why == "daily_budget"
    assert llm_route.allowed("clips", now=now + 86400)[0]


def test_spend_counts_toward_budget(routed, monkeypatch):
    monkeypatch.setenv("XAI_DAILY_BUDGET_USD", "0.002")
    llm_route.run("clips", "p", Answer, gemini_answer([]))  # $0.0015
    assert llm_route.allowed("clips")[0]
    llm_route.run("clips", "p", Answer, gemini_answer([]))  # $0.0030 in all
    ok, why = llm_route.allowed("clips")
    assert not ok and why == "daily_budget"


# --- job accounting ---------------------------------------------------------

def test_record_job_and_summary(routed):
    xai = {"provider": "xai", "input_tokens": 10, "cached_tokens": 5, "output_tokens": 2,
           "total_cost": 0.01, "model": "m"}
    gem = {"provider": "gemini", "input_tokens": 8, "output_tokens": 1, "total_cost": 0.001,
           "model": "g", "fallback_reason": "schema"}
    assert llm_route.record_job("clips", [xai, xai]) == "xai"
    assert llm_route.record_job("clips", [xai, gem]) == "mixed"
    assert llm_route.record_job("clips", [gem]) == "gemini"
    rec = _ledger()
    assert (rec["jobs_xai"], rec["jobs_mixed"], rec["jobs_gemini"]) == (1, 1, 1)
    s = llm_route.summarize([xai, gem])
    assert s["by_provider"]["xai"]["cached_tokens"] == 5
    assert s["by_provider"]["gemini"]["calls"] == 1
    assert s["gemini_because"] == {"schema": 1}


def test_pro_titles_go_through_the_route(routed, monkeypatch):
    pro_mode = pytest.importorskip("pro_mode")
    monkeypatch.setenv("LLM_ROUTE_TITLES", "xai")
    titles = {"titles": [{"word_index": 1, "text": "MONEY"}]}
    routed["handler"] = lambda r: httpx.Response(200, json=_completion(json.dumps(titles)))
    assert pro_mode._ask_model("prompt", api_key=None) == titles
    assert json.loads(routed["requests"][0].content)["response_format"]["json_schema"]["name"] == "titles"
