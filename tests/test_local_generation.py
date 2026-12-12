import asyncio
import json
import shutil
import subprocess
from uuid import uuid4

import httpx
import pytest

import local_generation
import local_image_service


def test_local_template_preserves_script_and_does_not_fake_ai(monkeypatch):
    import llm_backend
    monkeypatch.delenv("LOCAL_GENERATION_LLM_BASE_URL", raising=False)
    monkeypatch.setattr(llm_backend, "active", lambda: False)
    result = asyncio.run(local_generation.preview({"template_id": "facts", "count": 3,
        "prompt": "A supplied factual script. Keep the original meaning.", "language": "en"}, []))
    assert result["method"] == "template"
    assert len(result["ideas"]) == 1
    assert result["ideas"][0]["script"] == "A supplied factual script. Keep the original meaning."
    assert result["warnings"]


@pytest.mark.skipif(not local_generation.speech_available() or not shutil.which("ffmpeg"), reason="needs a local voice and FFmpeg")
def test_real_local_template_has_sound_editable_words_and_retained_clean_source(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_GENERATION_ASR", "0")
    monkeypatch.delenv("LOCAL_IMAGE_BASE_URL", raising=False)
    ident = str(uuid4())
    idea = {"title": "Offline creation", "script": "This video is rendered locally. Its source and transcript remain editable.",
            "visual_prompt": "Local creation", "duration_seconds": 10}
    settings = {"template_id": "facts", "scenes": 2, "language": "en"}
    result = local_generation.render(tmp_path, ident, idea, settings)
    directory = tmp_path / ident
    clip = directory / result["video_url"].rsplit("/", 1)[-1]
    facts = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(clip)]))
    assert {stream["codec_type"] for stream in facts["streams"]} >= {"audio", "video"}
    assert 1 < float(facts["format"]["duration"]) < 30
    data = json.loads((directory / "generated_metadata.json").read_text())
    assert data["shorts"][0]["start"] == 0 and data["shorts"][0]["end"] > 1
    assert data["transcript"]["segments"][0]["words"]
    assert (directory / data["source_video"]).is_file()
    # Retrying a recovered queue item reuses the committed output.
    previous = clip.stat().st_mtime_ns
    assert local_generation.render(tmp_path, ident, idea, settings) == result
    assert clip.stat().st_mtime_ns == previous


def test_local_image_service_rejects_uninstalled_models_and_foreign_origins(monkeypatch):
    monkeypatch.setattr(local_image_service, "generate", lambda body: {"data": [{"b64_json": "test"}]})
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=local_image_service.app), base_url="http://localhost") as client:
            foreign = await client.post("/images/generations", json={"prompt": "A harmless scene"}, headers={"Origin": "https://foreign.example"})
            assert foreign.status_code == 403
            missing = await client.post("/images/generations", json={"model": "download-anything", "prompt": "A scene"})
            assert missing.status_code == 400
            success = await client.post("/images/generations", json={"prompt": "A harmless scene"})
            assert success.status_code == 200
    asyncio.run(run())


def test_cancelled_local_render_stops_before_the_next_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(local_generation, "speech_binary", lambda: "/bin/false")
    def cancel(message):
        raise local_generation.GenerationCancelled()
    ident = str(uuid4())
    with pytest.raises(local_generation.GenerationCancelled):
        local_generation.render(tmp_path, ident, {"title": "Cancelled story", "script": "This scene should not be encoded.",
            "visual_prompt": "A scene", "duration_seconds": 5}, {"template_id": "facts", "scenes": 1, "language": "en"},
            on_progress=cancel)
    assert not list((tmp_path / ident).glob("*.mp4"))
    assert not list((tmp_path / ident).glob(".generate-*"))


def test_recovery_reuses_only_the_current_approved_content_and_retained_source(tmp_path, monkeypatch):
    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    idea = local_generation.Idea(title="Saved story", script="The approved original script.").model_dump()
    settings = {"template_id": "facts", "scenes": 1, "language": "en"}
    url = f"/videos/{ident}/generated_clip_1.mp4"
    for name in ("generated_clip_1.mp4", "generated-source.mp4"):
        (directory / name).write_bytes(b"committed media")
    metadata = {"shorts": [{"video_url": url}], "generation": {
        "request_sha256": local_generation._request_fingerprint(idea, settings),
        "media_sha256": {name: local_generation._media_digest(directory / name)
                         for name in ("generated_clip_1.mp4", "generated-source.mp4")}}}
    (directory / "generated_metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(local_generation, "speech_binary", lambda: None)
    monkeypatch.setattr(local_generation, "neural_voice", lambda: None)
    # Recovery of a committed output does not require reinstalling its voice.
    assert local_generation.render(tmp_path, ident, idea, settings) == {"video_url": url}
    for changed_idea, changed_settings in (({**idea, "script": "A newly approved script."}, settings),
            ({**idea, "title": "New title"}, settings), (idea, {**settings, "scenes": 2})):
        with pytest.raises(RuntimeError, match="speech generation"):
            local_generation.render(tmp_path, ident, changed_idea, changed_settings)
    # A later render can replace media before a crash preserves the old
    # metadata. The old fingerprint alone must not certify the new bytes.
    (directory / "generated_clip_1.mp4").write_bytes(b"different interrupted render")
    with pytest.raises(RuntimeError, match="speech generation"):
        local_generation.render(tmp_path, ident, idea, settings)
    (directory / "generated_clip_1.mp4").write_bytes(b"committed media")
    assert local_generation.render(tmp_path, ident, idea, settings) == {"video_url": url}
    (directory / "generated-source.mp4").unlink()
    with pytest.raises(RuntimeError, match="speech generation"):
        local_generation.render(tmp_path, ident, idea, settings)
    (directory / "generated_metadata.json").write_text("broken JSON")
    with pytest.raises(RuntimeError, match="speech generation"):
        local_generation.render(tmp_path, ident, idea, settings)


def test_image_provider_payload_is_bounded_before_parsing_or_decoding(tmp_path, monkeypatch):
    original = httpx.Client
    read_chunks = []
    class Oversized(httpx.SyncByteStream):
        def __iter__(self):
            for index in range(40):
                read_chunks.append(index)
                yield b"x" * (1024 * 1024)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Oversized()))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original(transport=transport, **kwargs))
    monkeypatch.setenv("LOCAL_IMAGE_BASE_URL", "http://localhost:11437")
    with pytest.raises(ValueError, match="response too large"):
        local_generation._image_from_service(tmp_path / "image.png", "A small scene")
    assert len(read_chunks) == 33
    assert not (tmp_path / "image.png").exists()
