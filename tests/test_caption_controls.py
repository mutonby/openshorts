import json
import shutil
import subprocess
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

import caption_controls
import subtitles


def test_caption_controls_reject_overlap_and_invalid_positions():
    first = {"startMs": 100, "endMs": 500, "hidden": True, "y": None}
    second = {"startMs": 420, "endMs": 700, "hidden": False, "y": 0.25}
    with pytest.raises(caption_controls.CaptionControlError, match="overlap"):
        caption_controls.normalize_overrides([second, first], 1)
    with pytest.raises(caption_controls.CaptionControlError, match="position"):
        caption_controls.normalize_overrides([{**second, "y": float("nan")}], 1)


def test_caption_controls_follow_trimmed_and_reordered_body_intervals():
    words = [{"word": " One", "start": 1.0, "end": 1.4}, {"word": " Two", "start": 3.0, "end": 3.4}]
    controls = [{"startMs": 1000, "endMs": 1400, "hidden": True},
                {"startMs": 3000, "endMs": 3400, "y": 0.3}]
    updated, moved = caption_controls.recut_caption_state(words, controls, [
        {"start": 2.8, "end": 3.5}, {"start": 1.1, "end": 1.5},
    ])
    assert updated == [{"word": " Two", "start": 0.2, "end": 0.6},
                       {"word": " One", "start": 0.7, "end": 1.0}]
    assert moved == [{"startMs": 200, "endMs": 600, "y": 0.3},
                     {"startMs": 700, "endMs": 1000, "hidden": True}]


def test_individual_caption_controls_affect_ass_without_changing_neighboring_cues(tmp_path, monkeypatch):
    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0.100")
    source = {"segments": [{"words": [
        {"word": " First", "start": 0.1, "end": 0.3},
        {"word": " Hidden", "start": 0.5, "end": 0.8},
        {"word": " Moved", "start": 1.0, "end": 1.2},
        {"word": " Last", "start": 1.7, "end": 1.9},
    ]}]}
    transcript = caption_controls.with_overrides(source, [
        {"startMs": 500, "endMs": 800, "hidden": True},
        {"startMs": 1000, "endMs": 1200, "y": 0.5},
    ])
    path = tmp_path / "positioned.ass"
    assert subtitles.generate_ass(transcript, 0, 2, path, karaoke=False)
    events = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.startswith("Dialogue:")]
    assert len(events) == 3
    assert "0:00:00.20,0:00:00.40" in events[0] and events[0].endswith("First")
    assert "0:00:01.10,0:00:01.30" in events[1] and events[1].endswith(r"{\an5}Moved")
    assert "0:00:01.80,0:00:02.00" in events[2] and events[2].endswith("Last")
    assert "caption_overrides" not in source


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
def test_local_translation_preview_burn_export_and_reapply_keep_source_audio(tmp_path, monkeypatch):
    api = pytest.importorskip("app")
    import llm_backend

    monkeypatch.setenv("FFMPEG_ENCODER", "x264")
    monkeypatch.setenv("AUDIO_NORMALIZE", "0")
    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0")
    monkeypatch.setattr(api, "BILLING_ENABLED", False)
    monkeypatch.setattr(llm_backend, "active", lambda: True)
    monkeypatch.setattr(llm_backend, "generate_json", lambda _prompt, _schema:
                        ({"translations": ["Oculto", "Visible", "Arriba"]}, None))
    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    body = directory / "source_clip_1.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=blue:s=160x284:r=15",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3", "-c:v", "libx264",
        "-c:a", "aac", str(body),
    ], check=True)
    clip = {"start": 0, "end": 3, "video_url": f"/videos/{ident}/{body.name}"}
    transcript = {"language": "en", "segments": [{"words": [
        {"word": " Hide", "start": 0.1, "end": 0.5},
        {"word": " Show", "start": 1.15, "end": 1.55},
        {"word": " Move", "start": 2.1, "end": 2.6},
    ]}]}
    metadata = directory / "source_metadata.json"
    metadata.write_text(json.dumps({"shorts": [clip], "transcript": transcript, "output_format": "vertical"}))
    monkeypatch.setattr(api, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "jobs", {ident: {"status": "completed", "result": {"clips": [clip.copy()]}}})
    client = TestClient(api.app)
    route = f"/api/clip/{ident}/0"
    original = client.get(f"{route}/transcript?preview=1")
    assert original.status_code == 200 and original.json()["previewUrl"].endswith(body.name)
    # A one-word character budget models three separate source captions.
    caption_words = original.json()["captions"]
    long_words = [{**word, "text": word["text"] + " long caption text"} for word in caption_words]
    draft = client.post(f"{route}/translate-captions", json={
        "target_lang": "es", "format": "json", "words": long_words,
    })
    assert draft.status_code == 200, draft.text
    translated = draft.json()["captions"]
    assert [word["text"] for word in translated] == ["Oculto", "Visible", "Arriba"]
    assert [(word["startMs"], word["endMs"]) for word in translated] == [(100, 500), (1150, 1550), (2100, 2600)]
    overrides = [{"startMs": 100, "endMs": 500, "hidden": True},
                 {"startMs": 2100, "endMs": 2600, "y": 0.25}]
    saved = client.post("/api/subtitle", json={"job_id": ident, "clip_index": 0,
        "style": "classic", "font_size": 25, "words": translated,
        "caption_overrides": overrides, "caption_language": "es"})
    assert saved.status_code == 200, saved.text
    rendered = directory / saved.json()["new_video_url"].rsplit("/", 1)[-1]

    def stream_hash(path, codec):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:{codec}:0", "-f", "md5", "pipe:1",
        ])

    assert rendered.is_file() and stream_hash(rendered, "a") == stream_hash(body, "a")

    def text_rows(seconds):
        rgb = subprocess.check_output([
            "ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(rendered), "-frames:v", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        return [index // (160 * 3) for index in range(0, len(rgb), 3)
                if min(rgb[index:index + 3]) >= 180]

    assert not text_rows(0.3)
    normal_rows, raised_rows = text_rows(1.3), text_rows(2.3)
    assert normal_rows and min(normal_rows) > 175
    assert raised_rows and max(raised_rows) < 120
    restored = client.get(f"{route}/transcript?preview=1").json()
    assert restored["captions"] == translated and restored["captionLanguage"] == "es"
    assert restored["captionOverrides"] == caption_controls.normalize_overrides(overrides)
    assert restored["previewUrl"].endswith(body.name)
    assert client.get(f"{route}/transcript?original=1").json()["captions"] == caption_words
    export = client.get(f"{route}/captions")
    assert export.status_code == 200 and "Visible" in export.text and "Arriba" in export.text and "Oculto" not in export.text
    cloned = directory / "clean_copy.mp4"
    shutil.copyfile(body, cloned)
    reapply = api._reapply_captions(ident, 0, str(cloned))
    assert stream_hash(reapply, "v") == stream_hash(rendered, "v")

    trimmed = client.post('/api/clip/rerender', json={"job_id": ident, "clip_index": 0,
        "segments": [{"start": 0.85, "end": 2.9}], "reapply_captions": True})
    assert trimmed.status_code == 200, trimmed.text
    saved_trim = client.get(f"{route}/transcript").json()
    assert saved_trim['captionLanguage'] == 'es'
    assert [item['text'] for item in saved_trim['captions']] == ['Visible', 'Arriba']
    assert saved_trim['captionOverrides'] == [{"startMs": 1250, "endMs": 1750, "y": 0.25, "hidden": False}]
