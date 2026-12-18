"""Opt-in OpenRouter routing for static-frame vision (layout picker),
Thumbnail Studio, attribution headers, and the /api/thumbnail/generate guard."""
import base64
import io
import json
import os

import httpx
import pytest
from PIL import Image

import llm_backend
import llm_route
import layout_picker
import thumbnail


def _png_bytes(color=(30, 60, 90), size=(640, 360)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _jpg_bytes(color=(40, 80, 120), size=(320, 180)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


@pytest.fixture
def clean_openrouter_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("OPENROUTER_", "LLM_ROUTE_", "LLM_", "GEMINI_")):
            monkeypatch.delenv(name, raising=False)


def _mock_openrouter(monkeypatch, handler):
    requests = []

    def _wrap(request):
        requests.append(request)
        return handler(request)

    monkeypatch.setattr(
        llm_route,
        "_openrouter_client",
        lambda **kw: httpx.Client(transport=httpx.MockTransport(_wrap)),
    )
    return requests


# --- activation ------------------------------------------------------------
# (The host check itself and _headers() are covered in tests/test_llm_backend.py.)


def test_openrouter_routing_is_opt_in_and_stage_scoped(clean_openrouter_env, monkeypatch):
    assert llm_route.wants_openrouter("layout") is False
    assert llm_route.wants_openrouter("thumbnail") is False

    monkeypatch.setenv("LLM_ROUTE_LAYOUT", "openrouter")
    assert llm_route.wants_openrouter("layout") is False  # key still required

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert llm_route.wants_openrouter("layout") is True
    assert llm_route.wants_openrouter("thumbnail") is False

    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-or-fallback")
    assert llm_route.wants_openrouter("layout") is True


def test_openrouter_headers_respect_overrides(clean_openrouter_env, monkeypatch):
    """llm_route builds its request headers from the same llm_backend helpers."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_HTTP_REFERER", "https://example.org")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "CustomApp")
    headers = llm_route._openrouter_headers()
    assert headers["HTTP-Referer"] == "https://example.org"
    assert headers["X-OpenRouter-Title"] == "CustomApp"

    non_or = llm_route._openrouter_headers("http://127.0.0.1:8080/v1")
    assert "HTTP-Referer" not in non_or
    assert "X-OpenRouter-Title" not in non_or


# --- layout_picker ----------------------------------------------------------


def test_layout_picker_routes_static_frames_to_openrouter_without_gemini_key(
    clean_openrouter_env, monkeypatch
):
    monkeypatch.setattr(layout_picker, "ENABLED", True)
    monkeypatch.setenv("LLM_ROUTE_LAYOUT", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-layout")

    def handler(request):
        body = json.loads(request.content)
        assert body["model"] == llm_route.OPENROUTER_DEFAULT_LAYOUT_MODEL
        user_parts = body["messages"][-1]["content"]
        image_parts = [p for p in user_parts if p["type"] == "image_url"]
        assert len(image_parts) == 2
        assert image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": json.dumps({"layout": "screencast", "confidence": 0.93, "why": "slides"})},
                "finish_reason": "stop",
            }]
        })

    reqs = _mock_openrouter(monkeypatch, handler)
    decision = layout_picker.pick("video.mp4", 60, frames=[_jpg_bytes(), _jpg_bytes()])
    assert decision == "screencast"
    assert len(reqs) == 1
    assert reqs[0].headers["http-referer"] == "https://openshorts.app"
    assert reqs[0].headers["x-openrouter-title"] == "OpenShorts"
    assert reqs[0].headers["authorization"] == "Bearer sk-or-layout"


def test_layout_picker_openrouter_json_schema_fallback(clean_openrouter_env, monkeypatch):
    monkeypatch.setattr(layout_picker, "ENABLED", True)
    monkeypatch.setenv("LLM_ROUTE_LAYOUT", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-layout")
    seen_formats = []

    def handler(request):
        body = json.loads(request.content)
        fmt = (body.get("response_format") or {}).get("type")
        seen_formats.append(fmt)
        if fmt == "json_schema":
            return httpx.Response(400, json={"error": {"message": "response_format json_schema unsupported"}})
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": json.dumps({"layout": "split", "confidence": 0.88, "why": "two hosts"})},
                "finish_reason": "stop",
            }]
        })

    _mock_openrouter(monkeypatch, handler)
    assert layout_picker.pick("video.mp4", 60, frames=[_jpg_bytes()]) == "split"
    assert seen_formats == ["json_schema", "json_object"]


def test_layout_picker_openrouter_error_degrades_to_none_without_gemini(
    clean_openrouter_env, monkeypatch
):
    monkeypatch.setattr(layout_picker, "ENABLED", True)
    monkeypatch.setenv("LLM_ROUTE_LAYOUT", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-layout")
    _mock_openrouter(monkeypatch, lambda req: httpx.Response(503, text="upstream down"))
    assert layout_picker.pick("video.mp4", 60, frames=[_jpg_bytes()]) == "none"


def test_layout_picker_openrouter_error_falls_back_to_gemini_when_key_present(
    clean_openrouter_env, monkeypatch
):
    monkeypatch.setattr(layout_picker, "ENABLED", True)
    monkeypatch.setenv("LLM_ROUTE_LAYOUT", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-layout")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    _mock_openrouter(monkeypatch, lambda req: httpx.Response(500, text="boom"))

    class FakeResp:
        text = json.dumps({"layout": "split", "confidence": 0.9, "why": "gemini fallback"})
        candidates = []
        prompt_feedback = None

    class FakeModels:
        def generate_content(self, **kwargs):
            return FakeResp()

    class FakeClient:
        def __init__(self, api_key):
            assert api_key == "gem-key"
            self.models = FakeModels()

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", FakeClient)
    assert layout_picker.pick("video.mp4", 60, frames=[_jpg_bytes()]) == "split"


# --- thumbnail.py -----------------------------------------------------------


def test_thumbnail_analyze_and_refine_via_openrouter_without_gemini_key(
    clean_openrouter_env, monkeypatch
):
    monkeypatch.setenv("LLM_ROUTE_THUMBNAIL", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-thumb")
    monkeypatch.setattr(thumbnail, "_sample_frame_bytes", lambda *a, **k: [_jpg_bytes(), _jpg_bytes()])

    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            # brainstorm with frames
            user_content = body["messages"][-1]["content"]
            assert isinstance(user_content, list)
            assert sum(1 for p in user_content if p["type"] == "image_url") == 2
            payload = {"transcript_summary": "A test video.", "candidates": ["Title A", "Title B"]}
        elif len(calls) == 2:
            # critic text-only
            payload = {
                "titles": ["Title A", "Title B"],
                "thumbnail_texts": ["HUGE WIN", "TRY THIS"],
                "recommended": [{"index": 0, "reason": "clear hook"}],
            }
        else:
            # refine_titles
            payload = {
                "titles": ["Refined Title"],
                "thumbnail_texts": ["NEW HOOK"],
                "language": "en",
            }
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}]
        })

    reqs = _mock_openrouter(monkeypatch, handler)
    res = thumbnail.analyze_video_for_titles(
        None, "video.mp4",
        transcript={"language": "en", "text": "hello world", "segments": [{"start": 0, "end": 30, "text": "hello"}]},
    )
    assert res["titles"] == ["Title A", "Title B"]
    assert res["thumbnail_texts"] == ["HUGE WIN", "TRY THIS"]
    assert res["recommended"] == [{"index": 0, "reason": "clear hook"}]

    refined = thumbnail.refine_titles(None, "A test video.", "make it punchier")
    assert refined["titles"] == ["Refined Title"]
    assert refined["thumbnail_texts"] == ["NEW HOOK"]
    assert all(r.headers["x-openrouter-title"] == "OpenShorts" for r in reqs)


def test_thumbnail_generate_and_describe_via_openrouter_without_gemini_key(
    clean_openrouter_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("LLM_ROUTE_THUMBNAIL", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-thumb")
    monkeypatch.chdir(tmp_path)

    face_file = tmp_path / "face.jpg"
    face_file.write_bytes(_jpg_bytes((180, 120, 90), (256, 256)))

    png = _png_bytes((20, 40, 80), (1024, 576))
    image_requests = []

    def handler(request):
        body = json.loads(request.content)
        if "modalities" in body:
            image_requests.append(body)
            assert body["modalities"] == ["image", "text"]
            assert body["image_config"] == {"aspect_ratio": "16:9"}
            assert body["model"] == llm_route.OPENROUTER_DEFAULT_IMAGE_MODEL
            assert isinstance(body["messages"][0]["content"], list)
            assert body["messages"][0]["content"][0]["type"] == "image_url"
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "images": [{"type": "image_url", "image_url": {"url": _data_url(png)}}],
                    },
                    "finish_reason": "stop",
                }]
            })
        if (body.get("response_format") or {}).get("type") == "json_object":
            concepts = {
                "concepts": [{
                    "text": "BIG RESULT",
                    "text_position": "left",
                    "text_color": "yellow",
                    "scene": "Presenter holding a glowing metric card, left side clean dark space.",
                    "why": "high contrast",
                }]
            }
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps(concepts)}, "finish_reason": "stop"}]
            })
        # description
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "0:00 Intro\n1:00 Main\n2:00 Outro"}, "finish_reason": "stop"}]
        })

    reqs = _mock_openrouter(monkeypatch, handler)
    thumbs = thumbnail.generate_thumbnail(
        None, "How We Scaled", "sess1",
        face_image_path=str(face_file), count=1, burn_text=True,
    )
    assert len(thumbs) == 1
    assert thumbs[0]["text"] == "BIG RESULT"
    assert thumbs[0]["fallback"] is False
    saved_file = tmp_path / "output" / "thumbnails" / "sess1" / os.path.basename(thumbs[0]["url"])
    assert saved_file.exists()
    with Image.open(saved_file) as im:
        assert im.size == (1280, 720)
    assert len(image_requests) == 1

    desc = thumbnail.generate_youtube_description(
        None, "How We Scaled", [{"start": 0, "text": "Intro"}], "en", 180,
    )
    assert "0:00 Intro" in desc["description"]
    assert all(r.headers["http-referer"] == "https://openshorts.app" for r in reqs)


def test_thumbnail_generate_retries_without_person_when_openrouter_returns_no_image(
    clean_openrouter_env, monkeypatch, tmp_path
):
    monkeypatch.setenv("LLM_ROUTE_THUMBNAIL", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-thumb")
    monkeypatch.chdir(tmp_path)

    face_file = tmp_path / "face.jpg"
    face_file.write_bytes(_jpg_bytes())
    png = _png_bytes()
    img_calls = {"n": 0}

    def handler(request):
        body = json.loads(request.content)
        if "modalities" in body:
            img_calls["n"] += 1
            if img_calls["n"] == 1:
                return httpx.Response(200, json={
                    "choices": [{"message": {"role": "assistant", "content": "refused"}, "finish_reason": "content_filter"}]
                })
            # second attempt should omit reference images
            assert isinstance(body["messages"][0]["content"], str)
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "images": [{"type": "image_url", "image_url": {"url": _data_url(png)}}],
                    },
                    "finish_reason": "stop",
                }]
            })
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": json.dumps({"concepts": [{
                    "text": "RETRY OK", "text_position": "left", "text_color": "white",
                    "scene": "A bold studio desk.", "why": "clean",
                }]})},
                "finish_reason": "stop",
            }]
        })

    _mock_openrouter(monkeypatch, handler)
    thumbs = thumbnail.generate_thumbnail(
        None, "Test", "sess2", face_image_path=str(face_file), count=1, burn_text=False,
    )
    assert len(thumbs) == 1
    assert thumbs[0]["fallback"] is True
    assert img_calls["n"] == 2


# --- app.py /api/thumbnail/generate guard -----------------------------------


def test_api_thumbnail_generate_guard_allows_openrouter_when_configured(
    clean_openrouter_env, monkeypatch
):
    from fastapi.testclient import TestClient
    import app as app_module

    monkeypatch.setattr(app_module, "BILLING_ENABLED", False)
    client = TestClient(app_module.app)

    # Without Gemini key AND without OpenRouter opt-in -> rejected by early guard
    resp = client.post(
        "/api/thumbnail/generate",
        data={"session_id": "s1", "title": "My Video", "count": "1"},
    )
    assert resp.status_code == 400

    # With OpenRouter opt-in for thumbnails -> bypasses Gemini key guard
    monkeypatch.setenv("LLM_ROUTE_THUMBNAIL", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-thumb")

    called = {}

    def fake_generate(api_key, title, session_id, *args, **kwargs):
        called["api_key"] = api_key
        called["title"] = title
        return [{"url": f"/thumbnails/{session_id}/thumb_1.jpg", "text": "HOOK", "why": "ok", "fallback": False}]

    monkeypatch.setattr(app_module, "generate_thumbnail", fake_generate)

    resp = client.post(
        "/api/thumbnail/generate",
        data={"session_id": "s1", "title": "My Video", "count": "1"},
    )
    assert resp.status_code == 200
    assert resp.json()["thumbnails"][0]["text"] == "HOOK"
    assert called["api_key"] is None
    assert called["title"] == "My Video"


def test_api_thumbnail_generate_guard_still_enforced_in_billing_mode(
    clean_openrouter_env, monkeypatch
):
    from fastapi.testclient import TestClient
    import app as app_module

    monkeypatch.setattr(app_module, "BILLING_ENABLED", True)
    monkeypatch.setenv("LLM_ROUTE_THUMBNAIL", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-thumb")

    async def no_key(request):
        return None

    monkeypatch.setattr(app_module, "resolve_gemini", no_key)
    monkeypatch.setattr(app_module, "upgrade_url", lambda **kw: "https://example.com/pricing")
    client = TestClient(app_module.app)

    resp = client.post(
        "/api/thumbnail/generate",
        data={"session_id": "s1", "title": "My Video", "count": "1"},
    )
    assert resp.status_code == 402
