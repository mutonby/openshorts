"""Self-host keys set on the server (a .env, Colab Secrets) work for requests
that bring none: Upload-Post, ElevenLabs and fal.ai, like Gemini. The dashboard
learns only yes/no; the Cloud edition never falls back to them."""
from fastapi.testclient import TestClient

import app as app_module

KEYS = {"UPLOAD_POST_API_KEY": "up-secret", "ELEVENLABS_API_KEY": "el-secret", "FAL_KEY": "fal-secret",
        "OPENROUTER_API_KEY": "or-secret"}


def _client():
    return TestClient(app_module.app)


def test_config_reports_server_keys_without_revealing_them(monkeypatch):
    for k, v in KEYS.items():
        monkeypatch.setenv(k, v)
    cfg = _client().get("/api/config").json()
    assert cfg["serverKeys"] == {"uploadPost": True, "elevenLabs": True, "fal": True, "openRouter": True}
    for v in KEYS.values():
        assert v not in str(cfg)


def test_config_with_no_or_blank_server_keys(monkeypatch):
    for k in KEYS:
        monkeypatch.setenv(k, "  ")
    assert _client().get("/api/config").json()["serverKeys"] == {
        "uploadPost": False, "elevenLabs": False, "fal": False, "openRouter": False}


def test_self_host_key_is_never_used_by_the_cloud_edition(monkeypatch):
    monkeypatch.setenv("FAL_KEY", " fal-secret ")
    assert app_module.self_host_key("FAL_KEY") == "fal-secret"
    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    assert app_module.self_host_key("FAL_KEY") == ""


def test_voices_fall_back_to_the_server_key_and_a_sent_key_wins(monkeypatch):
    seen = []
    monkeypatch.setattr(app_module, "get_elevenlabs_voices",
                        lambda key: seen.append(key) or [{"voice_id": "v", "name": "V"}])
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-secret")
    assert _client().get("/api/saasshorts/voices").json()["source"] == "elevenlabs"
    _client().get("/api/saasshorts/voices", headers={"X-ElevenLabs-Key": "typed-key"})
    assert seen == ["el-secret", "typed-key"]


def test_job_processes_never_get_the_keys(monkeypatch):
    # OpenRouter's key is a model key the job process uses (like Gemini's and
    # XAI_API_KEY): it is not on the list; the others are server-only.
    for k, v in KEYS.items():
        monkeypatch.setenv(k, v)
    env = app_module.child_env()
    assert not (set(KEYS) - {"OPENROUTER_API_KEY"}) & set(env)
