"""OpenRouter with no Gemini key: the job runs on OpenRouter alone.

The dashboard lets a self-hoster pick OpenRouter without ever giving a Gemini
key. /api/process then accepts the job and its process runs the way an
OpenAI-compatible server does (llm_backend pointed at OpenRouter), with no
Gemini key in its environment; with a Gemini key the usual routing (Gemini
answering what OpenRouter does not) is kept.
"""
import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel

app_module = pytest.importorskip("app")
import llm_backend  # noqa: E402
import llm_route  # noqa: E402


class Pick(BaseModel):
    title: str


def _post(body, headers):
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            return await c.post("/api/process", json=body, headers=headers)
    return asyncio.run(_do())


@pytest.fixture()
def server(tmp_path, monkeypatch):
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENROUTER_MODEL",
                 "LLM_BASE_URL", "LLM_PROVIDER", "LLM_ROUTE_CLIPS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "output").mkdir()
    (tmp_path / "uploads").mkdir()
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(app_module, "jobs", {})
    monkeypatch.setattr(app_module, "job_queue", asyncio.PriorityQueue())

    async def _probe(url):
        return {"max_height": 1080, "duration": 600}

    async def _allow(url):
        return None
    monkeypatch.setattr(app_module, "_probe_youtube_quality", _probe)
    monkeypatch.setattr(app_module, "_validate_source_url", _allow)


URL = {"url": "https://www.youtube.com/watch?v=ok", "acknowledged": True}


def test_job_env_without_gemini_points_the_backend_at_openrouter(monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    env = app_module.llm_job_env("openrouter", "", "typed-key", gemini=False)
    assert env["LLM_PROVIDER"] == "openai"
    assert env["LLM_BASE_URL"] == llm_route.OPENROUTER_BASE_URL
    assert env["LLM_MODEL"] == "meta/muse-ember-1.1:free"
    assert env["LLM_API_KEY"] == "typed-key"
    assert "LLM_ROUTE_CLIPS" not in env
    # Still refused without an OpenRouter key, and never in the Cloud edition.
    with pytest.raises(app_module.HTTPException):
        app_module.llm_job_env("openrouter", "", None, gemini=False)
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    assert app_module.llm_job_env("openrouter", "", "k", gemini=False) == {}


def test_openrouter_alone_is_accepted_without_a_gemini_key(server):
    resp = _post({**URL, "llm_provider": "openrouter"}, {"X-OpenRouter-Key": "or-key"})
    assert resp.status_code == 200, resp.text
    env = app_module.jobs[resp.json()["job_id"]]["env"]
    assert "GEMINI_API_KEY" not in env
    assert env["LLM_BASE_URL"] == llm_route.OPENROUTER_BASE_URL
    assert env["LLM_API_KEY"] == "or-key"


def test_with_a_gemini_key_gemini_stays_the_fallback(server):
    resp = _post({**URL, "llm_provider": "openrouter"},
                 {"X-OpenRouter-Key": "or-key", "X-Gemini-Key": "g-key"})
    assert resp.status_code == 200, resp.text
    env = app_module.jobs[resp.json()["job_id"]]["env"]
    assert env["GEMINI_API_KEY"] == "g-key"
    assert env["LLM_ROUTE_CLIPS"] == "openrouter"
    assert "LLM_BASE_URL" not in env


def test_no_gemini_key_and_no_openrouter_is_still_refused(server):
    assert _post(URL, {}).status_code >= 400
    assert not app_module.jobs


def test_the_job_process_calls_openrouter_with_its_key(monkeypatch):
    env = app_module.llm_job_env("openrouter", "", "or-key", gemini=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert llm_backend.active()
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["model"] = json.loads(request.content)["model"]
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": '{"title": "t"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_backend, "_client", lambda **kw: httpx.Client(transport=transport, **kw))
    parsed, _ = llm_backend.generate_json("prompt", Pick)
    assert parsed == {"title": "t"}
    assert seen == {"url": "https://openrouter.ai/api/v1/chat/completions",
                    "auth": "Bearer or-key", "model": "meta/muse-ember-1.1:free"}
