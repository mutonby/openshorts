"""No credentials, network, or ffmpeg required."""

import json
from unittest.mock import Mock

import httpx
import pytest

import pixeldojo_media as media
import saasshorts


def test_resume_interrupted_broll_without_new_charge(tmp_path, monkeypatch):
    calls = []
    target = tmp_path / "shot.mp4"

    def api(req):
        assert req.headers["Authorization"] == "Bearer fixture"
        calls.append(req.method)
        if req.method == "POST":
            assert req.url.path == "/api/v1/models/p-video/run"
            assert json.loads(req.content) == {
                "prompt": "waves",
                "duration": 3,
                "aspect_ratio": "9:16",
                "resolution": "720p",
            }
            assert req.headers["Idempotency-Key"]
            return httpx.Response(200, json={"jobId": "job_example"})
        assert req.url.path == "/api/v1/jobs/job_example"
        if len(calls) == 2:
            raise httpx.ReadTimeout("lost response")
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": {"video": "https://cdn.example/v.mp4"},
            },
        )

    client = httpx.Client
    monkeypatch.setattr(
        media.httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(api), **kw),
    )
    save = Mock()
    monkeypatch.setattr(media, "_save", save)
    with pytest.raises(httpx.ReadTimeout):
        saasshorts.generate_broll(
            "waves", None, str(target), "3", pixeldojo_key="fixture"
        )
    assert not target.exists()
    saasshorts.generate_broll("waves", None, str(target), "3", pixeldojo_key="fixture")
    assert calls == ["POST", "GET", "GET"]
    save.assert_called_once_with("https://cdn.example/v.mp4", target, True)


def test_portraits_use_separate_image_requests(tmp_path, monkeypatch):
    paths = []

    def create(key, prompt, path):
        assert key == "fixture"
        assert "barista" in prompt
        paths.append(path)
        return path

    monkeypatch.setattr(media, "generate_media", create)
    result = saasshorts.generate_actor_images(
        "barista", None, str(tmp_path), "test", pixeldojo_key="fixture"
    )
    assert result == sorted(paths)
    assert len(set(paths)) == 3


def test_default_actor_stays_on_fal(tmp_path, monkeypatch):
    def fal(model, data, key, timeout):
        assert key == "legacy"
        assert model == "fal-ai/flux-2-pro"
        raise RuntimeError("legacy provider")

    monkeypatch.setattr(saasshorts, "_fal_run", fal)
    with pytest.raises(RuntimeError, match="legacy provider"):
        saasshorts.generate_actor_image(
            "barista", "legacy", str(tmp_path / "test_actor.png")
        )


@pytest.mark.parametrize(
    "value", ["http://example.org/clip.mp4", "https://127.0.0.1/a", None]
)
def test_invalid_download_is_never_cached(tmp_path, value):
    target = tmp_path / "shot.mp4"
    with pytest.raises(ValueError):
        media._save(value, target, True)
    assert not list(tmp_path.iterdir())


def test_corrupt_receipt_never_resubmits(tmp_path, monkeypatch):
    target = tmp_path / "clip.mp4"
    target.with_suffix(".pixeldojo-job").write_text("../bad")
    request = Mock()
    monkeypatch.setattr(media, "_job", request)
    with pytest.raises(ValueError):
        media.generate_media("key", "waves", target, seconds=3)
    request.assert_not_called()


@pytest.mark.parametrize(
    "route,body",
    [
        ("actor-options", {"actor_description": "barista"}),
        ("generate", {"script": {}}),
    ],
)
def test_pixeldojo_only_enabled_on_self_hosted_instances(monkeypatch, route, body):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    monkeypatch.setattr(app, "require_managed_entitlement", AsyncMock())
    response = TestClient(app.app).post(
        f"/api/saasshorts/{route}",
        json=body,
        headers={"X-PixelDojo-Key": "fixture"},
    )
    assert response.status_code == 400
    assert "self-hosted" in response.json()["detail"]


def test_portrait_request_runs_once_in_remote_pool(monkeypatch, tmp_path):
    import threading

    from fastapi.testclient import TestClient

    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    calls = []

    def generate(description, fal, folder, slug, count, *, product_description, pixeldojo_key):
        calls.append((threading.current_thread().name.split("_")[0], description,
                      fal, count, product_description, pixeldojo_key))
        return [f"{folder}/{slug}_{i}.png" for i in range(count)]

    monkeypatch.setattr(app, "generate_actor_images", generate)
    upload = Mock(return_value=None)
    monkeypatch.setattr(app, "upload_actor_to_s3", upload)
    response = TestClient(app.app).post(
        "/api/saasshorts/actor-options",
        json={"actor_description": "barista", "product_description": "mug", "num_options": 2},
        headers={"X-PixelDojo-Key": " fixture "},
    )
    assert response.status_code == 200
    assert calls == [("remote", "barista", None, 2, "mug", "fixture")]
    assert upload.call_count == 2
    assert upload.call_args.kwargs == {"description": "barista (holding mug)", "owner_tag": None}
    assert [path.split("/")[-1] for path in response.json()["images"]] == ["actor_0.png", "actor_1.png"]


@pytest.mark.parametrize("key,count", [("fixture", 0), ("fixture", 4), ("  ", 1)])
def test_invalid_portrait_request_never_queues(monkeypatch, key, count):
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    queue = AsyncMock()
    monkeypatch.setattr(app, "_run_for", queue)
    response = TestClient(app.app).post(
        "/api/saasshorts/actor-options",
        json={"actor_description": "barista", "num_options": count},
        headers={"X-PixelDojo-Key": key},
    )
    assert response.status_code == 400
    queue.assert_not_called()


def test_expired_retry_does_not_create_new_job(monkeypatch, tmp_path):
    import uuid

    from fastapi.testclient import TestClient

    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "generate_full_video", Mock())
    response = TestClient(app.app).post(
        "/api/saasshorts/generate",
        json={"script": {}, "retry_job_id": str(uuid.uuid4())},
        headers={"X-PixelDojo-Key": "fixture", "X-Fal-Key": "fal", "X-ElevenLabs-Key": "voice"},
    )
    assert response.status_code == 409
    assert not list(tmp_path.iterdir())
    app.generate_full_video.assert_not_called()


def test_missing_selected_actor_does_not_buy_a_replacement(monkeypatch, tmp_path):
    monkeypatch.setattr(saasshorts, "generate_actor_image", Mock())
    monkeypatch.setattr(saasshorts, "generate_voiceover", Mock())
    config = {"pixeldojo_key": "fixture", "fal_key": "fal", "elevenlabs_key": "voice",
              "actor_selected": True, "selected_actor_path": None}
    with pytest.raises(ValueError, match="Selected actor image"):
        saasshorts.generate_full_video({}, config, str(tmp_path))
    saasshorts.generate_actor_image.assert_not_called()
    saasshorts.generate_voiceover.assert_not_called()
