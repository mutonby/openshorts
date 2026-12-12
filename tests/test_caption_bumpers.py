"""Caption downloads use the served intro clock; editor drafts use the body clock."""
from starlette.testclient import TestClient

import app as api
import llm_backend


def test_translated_srt_includes_intro_while_word_preview_stays_body_relative(monkeypatch):
    transcript = {"language": "en", "segments": [{"words": [
        {"word": " Hello", "start": 0.1, "end": 0.8},
    ]}]}

    async def timeline(*args, **kwargs):
        return transcript, 0.0, 1.0, {"intro_id": "wait-what"}

    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0")
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.setattr(api, "_clip_caption_timeline", timeline)
    monkeypatch.setattr(llm_backend, "active", lambda: True)
    monkeypatch.setattr(llm_backend, "generate_json", lambda _prompt, _schema:
                        ({"translations": ["Hola"]}, None))
    client = TestClient(api.app)
    path = "/api/clip/example/0/translate-captions"
    downloaded = client.post(path, json={"target_lang": "es"})
    assert downloaded.status_code == 200
    assert "00:00:01,600 --> 00:00:02,300" in downloaded.text
    preview = client.post(path, json={"target_lang": "es", "format": "json"})
    assert preview.status_code == 200
    assert preview.json()["captions"] == [{"text": "Hola", "startMs": 100, "endMs": 800}]
