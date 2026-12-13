"""OpenRouter as a text-model provider for the clip passes (llm_route), picked
per job from the self-host dashboard (app.llm_job_env). Gemini answers any call
OpenRouter does not, as for xAI."""
import json

import httpx
import pytest
from fastapi import HTTPException
from pydantic import BaseModel

import llm_route


class Pick(BaseModel):
    title: str
    score: int


@pytest.fixture
def routed(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_ROUTE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_ROUTE_CLIPS", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    for name in ("XAI_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def _serve(monkeypatch, *replies):
    """Answer successive requests with (status, json body); record them."""
    seen = []
    queue = list(replies)

    def handler(request):
        seen.append(json.loads(request.content))
        seen[-1]["_auth"] = request.headers.get("authorization")
        seen[-1]["_url"] = str(request.url)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)
    monkeypatch.setattr(llm_route, "_client",
                        lambda **kw: httpx.Client(transport=httpx.MockTransport(handler)))
    return seen


def _answer(content, usage=None):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0}}


def _gemini():
    return {"title": "from gemini", "score": 1}, {"provider": "gemini"}


def test_routes_to_the_free_muse_ember_model_by_default(routed, monkeypatch):
    assert llm_route.wants("clips") and llm_route.configured_route("clips") == "openrouter"
    seen = _serve(monkeypatch, (200, _answer('{"title": "t", "score": 7}')))
    parsed, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert parsed == {"title": "t", "score": 7}
    assert cost["provider"] == "openrouter" and cost["model"] == "meta/muse-ember-1.1:free"
    assert cost["total_cost"] == 0 and cost["price_estimated"] is False
    assert seen[0]["model"] == "meta/muse-ember-1.1:free"
    assert seen[0]["_url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert seen[0]["_auth"] == "Bearer or-key"
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert llm_route.record_job("clips", [cost]) == "openrouter"


def test_a_model_without_structured_output_is_retried_in_plain_json(routed, monkeypatch):
    seen = _serve(monkeypatch,
                  (400, {"error": {"message": "response_format json_schema is not supported"}}),
                  (400, {"error": {"message": "response_format json_object is not supported"}}),
                  (200, _answer('Sure! {"title": "t", "score": 3}')))
    parsed, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert parsed == {"title": "t", "score": 3} and cost["provider"] == "openrouter"
    assert [s.get("response_format", {}).get("type") for s in seen] == ["json_schema", "json_object", None]


def test_free_daily_limit_falls_back_and_rests_for_an_hour(routed, monkeypatch):
    _serve(monkeypatch, (429, {"error": {"message": "Rate limit exceeded: free-models-per-day"}}))
    parsed, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert parsed["title"] == "from gemini" and cost["fallback_reason"] == "daily_limit"
    st = llm_route.read_state()
    assert st["openrouter_breaker_reason"] == "daily_limit"
    assert "breaker_until" not in st          # xAI's own breaker is untouched
    ok, why = llm_route.allowed("clips")
    assert not ok and why == "breaker_daily_limit"


def test_a_retired_free_model_goes_to_gemini(routed, monkeypatch):
    _serve(monkeypatch, (404, {"error": {"message": "No endpoints found for meta/muse-ember-1.1:free"}}))
    _, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert cost["provider"] == "gemini" and cost["fallback_reason"] == "gone"


def test_an_error_inside_a_200_reply_is_a_failure(routed, monkeypatch):
    _serve(monkeypatch, (200, {"error": {"code": 502, "message": "provider returned error"}}))
    _, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert cost["provider"] == "gemini" and cost["fallback_reason"] == "http_5xx"


def test_an_answer_off_schema_is_answered_by_gemini(routed, monkeypatch):
    _serve(monkeypatch, (200, _answer('{"title": "t"}')))
    _, cost = llm_route.run("clips", "prompt", Pick, _gemini)
    assert cost["fallback_reason"] == "schema"


def test_no_key_means_gemini_without_a_request(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_ROUTE_CLIPS", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert not llm_route.wants("clips")
    assert llm_route.run("clips", "p", Pick, _gemini)[0]["title"] == "from gemini"


# --- the per-job choice from the dashboard ----------------------------------

def test_job_env_for_openrouter(monkeypatch):
    import app as app_module
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    env = app_module.llm_job_env("openrouter", "", "typed-key")
    assert env == {"LLM_ROUTE_CLIPS": "openrouter", "OPENROUTER_API_KEY": "typed-key",
                   "OPENROUTER_MODEL": "meta/muse-ember-1.1:free"}
    monkeypatch.setenv("OPENROUTER_API_KEY", "server-key")
    assert app_module.llm_job_env("OpenRouter", "openai/gpt-oss-20b:free", None)["OPENROUTER_API_KEY"] == "server-key"
    assert app_module.llm_job_env("gemini", "x", "k") == {}
    assert app_module.llm_job_env(None, None, None) == {}


def test_job_env_refuses_what_it_cannot_run(monkeypatch):
    import app as app_module
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    for args in (("openrouter", "", None), ("openrouter", "bad model; rm -rf", "k"), ("claude", "", "k")):
        with pytest.raises(HTTPException) as e:
            app_module.llm_job_env(*args)
        assert e.value.status_code == 400


def test_cloud_edition_never_routes_a_job(monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    assert app_module.llm_job_env("openrouter", "", "typed-key") == {}
