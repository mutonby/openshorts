"""Malformed local requests must fail without corrupting saved workflow state."""
import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI

import local_automation
import local_marketplace
import local_settings
from local_store import Store


def request(app, method, path, *, data=None, raw=None):
    async def run():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 123), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            return await client.request(method, path, content=raw if raw is not None else json.dumps(data),
                                        headers={"Content-Type": "application/json"})
    return asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["http://[broken", "http://localhost:invalid/v1", "http://localhost:65536/v1", "http://localhost:0/v1"])
def test_invalid_provider_url_is_rejected_without_saving(tmp_path, endpoint):
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda settings: None))
    response = request(app, "PUT", "/api/local/providers/local_llm", data={"values": {"base_url": endpoint}})
    assert response.status_code == 400, response.text
    assert not Store(tmp_path).path.exists()


def test_provider_rejects_invalid_url_without_changing_existing_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "existing-local-secret")
    store = Store(tmp_path)
    saved = {"id": "local_llm", "values": {"base_url": "http://localhost:11434/v1", "api_key": "existing-local-secret"}}
    store.put("providers", "local_llm", saved)
    app = FastAPI()
    app.include_router(local_settings.build_router(lambda: tmp_path, lambda settings: None))
    response = request(app, "PUT", "/api/local/providers/local_llm", data={"values": {"base_url": "http://[invalid", "api_key": "replacement"}})
    assert response.status_code == 400
    assert "existing-local-secret" not in response.text
    assert store.get("providers", "local_llm") == saved


def automation_app(tmp_path):
    async def unused(*args, **kwargs):
        raise AssertionError("No generation or publishing operation is expected")
    runner = local_automation.Runner(lambda: tmp_path, submit=unused, job_status=unused, publish=unused,
        render_generated=unused, preview=unused, templates=lambda: [])
    app = FastAPI()
    app.include_router(local_automation.build_router(runner))
    return app, runner


@pytest.mark.parametrize("method", ["PATCH", "PUT"])
@pytest.mark.parametrize("raw", [b"{", b'\xff', b'{"name":'])
def test_malformed_workflow_json_is_client_error_without_changes(tmp_path, method, raw):
    app, runner = automation_app(tmp_path)
    value = local_automation.Workflow(name="Example", source_url="https://www.youtube.com/@example", rights_acknowledged=True).model_dump()
    value.update(id="workflow", revision=1)
    runner.store.put("workflows", "workflow", value)
    response = request(app, method, "/api/local/automation/workflows/workflow", raw=raw)
    assert response.status_code == 400, response.text
    assert runner.store.get("workflows", "workflow") == value


def campaign_app(tmp_path):
    app = FastAPI()
    app.include_router(local_marketplace.build_router(lambda: tmp_path))
    return app


def test_malformed_campaign_json_is_client_error_without_changes(tmp_path):
    app = campaign_app(tmp_path)
    value = {"id": "campaign", "status": "open", "public": False}
    Store(tmp_path).put("campaigns", "campaign", value)
    response = request(app, "PATCH", "/api/local/marketplace/campaigns/campaign", raw=b"{")
    assert response.status_code == 400
    assert Store(tmp_path).get("campaigns", "campaign") == value


def test_manual_metrics_cannot_diverge_from_native_tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(local_marketplace, "public_url", lambda value: value)
    app = campaign_app(tmp_path)
    store = Store(tmp_path)
    value = {"id": "submission", "native": True, "tracked_post_id": "native-post", "views": 20}
    store.put("submissions", "submission", value)
    response = request(app, "PUT", "/api/local/marketplace/submissions/submission/metrics", data={
        "views": 99999, "source_url": "https://www.youtube.com/watch?v=abcdefghijk", "observed_at": "2026-01-01T00:00:00+00:00"})
    assert response.status_code == 409, response.text
    assert store.get("submissions", "submission") == value
    assert not store.all("view_observations")


def test_hidden_unsupported_currency_campaign_cannot_be_made_public(tmp_path):
    app = campaign_app(tmp_path)
    store = Store(tmp_path)
    value = {"id": "campaign", "status": "open", "public": False, "currency": "jpy"}
    store.put("campaigns", "campaign", value)
    response = request(app, "PATCH", "/api/local/marketplace/campaigns/campaign", data={"public": True})
    assert response.status_code == 400
    assert store.get("campaigns", "campaign") == value
