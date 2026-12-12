import json
from pathlib import Path
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

import caption_controls
import subtitles


WORDS = [{"word": " Watch", "start": .10, "end": .50},
         {"word": " the", "start": .46, "end": .88},
         {"word": " red", "start": .90, "end": 1.19},
         {"word": " shuttle", "start": 1.22, "end": 1.74}]
TRANSCRIPT = {"language": "en", "segments": [{"words": WORDS}]}
GROUPS = [{"startMs": 100, "endMs": 460, "group": True},
          {"startMs": 460, "endMs": 1740, "y": 0.7, "group": True}]


def test_authored_groups_override_automatic_budget_without_overlapping(monkeypatch, tmp_path):
    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0.10")
    lines = caption_controls.with_overrides(TRANSCRIPT, GROUPS)
    out = tmp_path / "lines.ass"
    assert subtitles.generate_ass(lines, 0, 2, out, max_chars=1, max_words=1, karaoke=False)
    events = [row for row in out.read_text(encoding="utf-8-sig").splitlines() if row.startswith("Dialogue:")]
    assert len(events) == 2
    assert "0:00:00.20,0:00:00.56" in events[0] and events[0].endswith(r"{\q0}Watch")
    assert "0:00:00.56,0:00:01.84" in events[1] and events[1].endswith("the red shuttle")
    assert WORDS[0]["end"] == .50
    assert subtitles.generate_ass(lines, 0, 2, out, max_chars=1, max_words=1, effect="pop")
    events = [row for row in out.read_text(encoding="utf-8-sig").splitlines() if row.startswith("Dialogue:")]
    assert len(events) == 4
    assert all(r"{\q0}" in row and "shuttle" in row for row in events[1:])


def test_grouping_survives_timeline_changes_and_strict_validation():
    _, moved = caption_controls.recut_caption_state(WORDS, GROUPS, [{"start": .9, "end": 1.8},
                                                                      {"start": 0, "end": .55}])
    normalized = caption_controls.normalize_overrides(moved, 1.45)
    assert [(item["startMs"], item["endMs"], item["group"]) for item in normalized] == [
        (0, 840, True), (1000, 1360, True), (1360, 1450, True),
    ]
    with pytest.raises(caption_controls.CaptionControlError, match="grouping"):
        caption_controls.normalize_overrides([{**GROUPS[0], "group": "true"}])


@pytest.fixture
def clip_api(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0")
    ident = str(uuid4())
    folder = tmp_path / ident
    folder.mkdir()
    original = "subtitled_1_hooked_2_sample_clip_1.mp4"
    data = {"shorts": [{"start": 0, "end": 2, "intro_id": "wait-what"}], "transcript": TRANSCRIPT}
    metadata = folder / "sample_metadata.json"
    metadata.write_text(json.dumps(data))
    for name in ("hooked_2_sample_clip_1.mp4", original):
        (folder / name).write_bytes(b"existing clip")
    shown = {**data["shorts"][0], "video_url": f"/videos/{ident}/{original}"}
    monkeypatch.setattr(app, "jobs", {ident: {"status": "completed", "result": {"clips": [shown]}}})

    def burn(_input, output, sidecar, *_):
        Path(output).touch()
        Path(sidecar).touch()
        return True

    async def deliver_with_intro(_directory, body, _clip):
        return body

    monkeypatch.setattr(app, "_burn_caption_style", burn)
    monkeypatch.setattr(app, "_apply_clip_bumpers", deliver_with_intro)
    client = TestClient(app.app)
    try:
        yield app, client, ident, metadata, shown
    finally:
        client.close()


def test_line_groups_reopen_export_with_intro_and_preview_hook_body(clip_api):
    _, client, ident, metadata, _ = clip_api
    endpoint = f"/api/clip/{ident}/0"
    preview = client.get(endpoint + "/transcript?preview=1").json()
    assert preview["previewHasHook"] is True
    assert preview["previewUrl"].endswith("/hooked_2_sample_clip_1.mp4")
    applied = client.post("/api/subtitle", json={"job_id": ident, "clip_index": 0, "max_chars": 1,
                                                  "caption_overrides": GROUPS})
    assert applied.status_code == 200, applied.text
    reopened = client.get(endpoint + "/transcript").json()
    assert reopened["captionOverrides"] == caption_controls.normalize_overrides(GROUPS)
    assert reopened["captions"] == preview["captions"]
    srt = client.get(endpoint + "/captions").text
    assert "00:00:01,600 --> 00:00:01,960\nWatch" in srt
    assert "00:00:01,960 --> 00:00:03,240\nthe red shuttle" in srt
    assert json.loads(metadata.read_text())["shorts"][0]["caption_overrides"][0]["group"]


def test_metadata_failure_keeps_previous_result_and_discards_new_outputs(clip_api, monkeypatch):
    app, client, ident, metadata, current = clip_api
    before = dict(current)
    previous = metadata.read_bytes()
    files = set(metadata.parent.iterdir())

    def fail(*_, **_kwargs):
        raise OSError("fixture disk unavailable")

    monkeypatch.setattr(app, "write_json_atomic", fail)
    changed = client.post("/api/subtitle", json={"job_id": ident, "clip_index": 0, "caption_overrides": GROUPS})
    assert changed.status_code == 500 and "previous clip is still available" in changed.json()["detail"]
    assert before == current and metadata.read_bytes() == previous
    assert set(metadata.parent.iterdir()) == files
