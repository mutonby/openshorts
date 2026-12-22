"""The OpenAI-compatible moment-picker backend (llm_backend.py).

Self-hosters asked for a pipeline that never calls Google. The transcript
passes go to any /chat/completions server when LLM_BASE_URL is set; these
tests pin the contract main.py relies on: same (parsed, cost) shape as the
Gemini stage, schema validation, and the response_format fallback ladder.
"""
import json

import httpx
import pytest

import gemini_worker
import llm_backend


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:14b")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)


def _serve(handler, monkeypatch):
    """Route llm_backend's httpx client through an in-process handler."""
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_backend, "_client",
                        lambda **kw: httpx.Client(transport=transport, **kw))


def _completion(payload, usage=None):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
        "usage": usage or {"prompt_tokens": 120, "completion_tokens": 40},
    })


# --- activation -----------------------------------------------------------

def test_inactive_without_a_base_url(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm_backend.active() is False
    assert llm_backend.describe() is None


def test_base_url_alone_activates_and_describes(local):
    assert llm_backend.active() is True
    assert llm_backend.describe() == {
        "provider": "openai", "model": "qwen2.5:14b", "baseUrl": "http://llm.test/v1"}


def test_explicit_gemini_provider_wins_over_base_url(local, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert llm_backend.active() is False


# --- generate_json ---------------------------------------------------------

def test_returns_validated_payload_and_zero_cost(local, monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return _completion({"windows": [{"id": "w0", "start": 0, "end": 90, "score": 88, "reason": "hook"}]})

    _serve(handler, monkeypatch)
    parsed, cost = llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)

    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["body"]["model"] == "qwen2.5:14b"
    assert seen["body"]["response_format"]["type"] == "json_schema"
    assert seen["auth"] == "Bearer ollama"  # documented placeholder when no key is set
    assert parsed["windows"][0]["score"] == 88
    assert cost["total_cost"] == 0.0 and cost["local"] is True
    assert cost["input_tokens"] == 120 and cost["output_tokens"] == 40


def test_falls_back_to_json_object_when_schema_mode_is_rejected(local, monkeypatch):
    formats = []

    def handler(request):
        body = json.loads(request.content)
        fmt = (body.get("response_format") or {}).get("type")
        formats.append(fmt)
        if fmt == "json_schema":
            return httpx.Response(400, json={"error": {"message": "response_format json_schema not supported"}})
        return _completion({"windows": []})

    _serve(handler, monkeypatch)
    parsed, _ = llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)
    assert formats == ["json_schema", "json_object"]
    assert parsed == {"windows": []}


def test_code_fenced_json_is_accepted(local, monkeypatch):
    """Small models wrap the object in ```json fences even when told not to."""
    def handler(request):
        text = "```json\n" + json.dumps({"windows": []}) + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": {}})

    _serve(handler, monkeypatch)
    parsed, _ = llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)
    assert parsed == {"windows": []}


def test_schema_violation_raises_instead_of_leaking_into_the_pipeline(local, monkeypatch):
    _serve(lambda r: _completion({"windows": [{"id": "w0"}]}), monkeypatch)
    with pytest.raises(Exception) as exc:
        llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)
    assert "validation error" in str(exc.value)


def test_server_errors_surface_with_status_and_url(local, monkeypatch):
    _serve(lambda r: httpx.Response(503, text="loading model"), monkeypatch)
    with pytest.raises(RuntimeError) as exc:
        llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)
    assert "503" in str(exc.value) and "loading model" in str(exc.value)


# --- OpenRouter attribution headers ---------------------------------------

@pytest.fixture
def default_attribution(monkeypatch):
    monkeypatch.delenv("OPENROUTER_HTTP_REFERER", raising=False)
    monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)


def test_openrouter_request_carries_attribution_headers(monkeypatch, default_attribution):
    """A real generate_json call: the headers travel with the Authorization header."""
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-or-test")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o-mini")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    seen = {}

    def handler(request):
        seen["headers"] = dict(request.headers)
        return _completion({"windows": []})

    _serve(handler, monkeypatch)
    llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)

    assert seen["headers"]["authorization"] == "Bearer sk-or-test"
    assert seen["headers"]["http-referer"] == "https://openshorts.app"
    assert seen["headers"]["x-openrouter-title"] == "OpenShorts"


def test_local_request_omits_attribution_headers(local, monkeypatch, default_attribution):
    seen = {}

    def handler(request):
        seen["headers"] = dict(request.headers)
        return _completion({"windows": []})

    _serve(handler, monkeypatch)
    llm_backend.generate_json("prompt", gemini_worker.ScoreResponse)

    assert "http-referer" not in seen["headers"]
    assert "x-openrouter-title" not in seen["headers"]


@pytest.mark.parametrize("url", [
    "https://openrouter.ai/api/v1",
    "https://OPENROUTER.AI/api/v1/",
    "https://eu.openrouter.ai/api/v1",
    "https://openrouter.ai:443/api/v1",
    "http://user:pass@openrouter.ai/api/v1",
])
def test_headers_include_attribution_for_openrouter_hosts(monkeypatch, default_attribution, url):
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("LLM_API_KEY", "sk-or-test")
    headers = llm_backend._headers()
    assert headers["HTTP-Referer"] == "https://openshorts.app"
    assert headers["X-OpenRouter-Title"] == "OpenShorts"
    assert headers["Authorization"] == "Bearer sk-or-test"


@pytest.mark.parametrize("url", [
    "http://llm.test/v1",
    "http://localhost:11434/v1",
    "https://api.openai.com/v1",
    "https://notopenrouter.ai/v1",
    "https://openrouter.ai.example.com/v1",
    "https://example.com/openrouter.ai/v1",
    "https://openrouter.ai@notopenrouter.ai/v1",
    "openrouter.ai/api/v1",  # no scheme: not a usable base URL, so not OpenRouter
])
def test_headers_omit_attribution_for_other_hosts(monkeypatch, default_attribution, url):
    monkeypatch.setenv("LLM_BASE_URL", url)
    headers = llm_backend._headers()
    assert "HTTP-Referer" not in headers
    assert "X-OpenRouter-Title" not in headers


def test_headers_check_the_url_they_are_given(local, monkeypatch, default_attribution):
    assert "HTTP-Referer" not in llm_backend._headers("https://api.openai.com/v1")
    assert llm_backend._headers("https://openrouter.ai/api/v1")["X-OpenRouter-Title"] == "OpenShorts"


def test_attribution_overrides(monkeypatch, default_attribution):
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_HTTP_REFERER", "https://example.org")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "CustomApp")
    headers = llm_backend._headers()
    assert headers["HTTP-Referer"] == "https://example.org"
    assert headers["X-OpenRouter-Title"] == "CustomApp"


# --- main.py routing (needs the heavy deps; skipped on minimal CI) ------------

def test_stage_routes_to_local_backend_and_retries_transient(local, monkeypatch):
    main = pytest.importorskip("main")
    monkeypatch.setattr(main.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def fake_generate(prompt, schema, model=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("ConnectError: connection refused")
        return {"windows": [{"id": "w0", "start": 0, "end": 1, "score": 50, "reason": ""}]}, {"total_cost": 0.0}

    monkeypatch.setattr(llm_backend, "generate_json", fake_generate)
    parsed, cost = main._run_gemini_stage(None, "qwen2.5:14b", "prompt", gemini_worker.ScoreResponse)
    assert calls["n"] == 2
    assert parsed["windows"][0]["score"] == 50
    assert cost["total_cost"] == 0.0


def test_score_batch_shrinks_for_local_models(local, monkeypatch):
    main = pytest.importorskip("main")
    monkeypatch.delenv("LLM_SCORE_BATCH", raising=False)
    assert main.score_batch_size() == 3
    monkeypatch.setenv("LLM_SCORE_BATCH", "5")
    assert main.score_batch_size() == 5
    monkeypatch.delenv("LLM_BASE_URL")
    monkeypatch.delenv("LLM_SCORE_BATCH")
    assert main.score_batch_size() == 8
