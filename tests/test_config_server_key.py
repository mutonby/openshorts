"""/api/config tells a self-host dashboard whether the server holds a Gemini
key (GEMINI_API_KEY from a .env or Colab Secrets), so it does not ask for one
again. Only a yes/no: the key never leaves the server."""
from fastapi.testclient import TestClient

import app as app_module


def _config():
    return TestClient(app_module.app).get("/api/config").json()


def test_server_key_is_reported_not_revealed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-value")
    cfg = _config()
    assert cfg["serverGeminiKey"] is True
    assert "AIza-secret-value" not in str(cfg)


def test_no_or_blank_server_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert _config()["serverGeminiKey"] is False
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert _config()["serverGeminiKey"] is False
