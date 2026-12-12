import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import speech_cleanup


def ranges(*spans):
    return [{"start": a, "end": b} for a, b in spans]


def transcript(*items, language="en"):
    return {"language": language, "segments": [{"words": [
        {"word": " " + text, "start": a, "end": b} for text, a, b in items]}]}


WORDS = transcript(("Welcome", .6, 1.12), ("um", 1.5, 1.84), ("watch", 2.1, 2.6),
                   ("this", 2.6, 3), ("here", 5.2, 5.65), ("like", 6, 6.35),
                   ("that", 8, 8.7))


def test_cuts_only_intersect_measured_quiet_intervals_and_clear_fillers():
    cuts = speech_cleanup.suggestions(ranges((0, 10)), WORDS, [(0, .6), (3.05, 5.15), (8.7, 10)])
    assert [(c["kind"], c["start_ms"], c["end_ms"]) for c in cuts] == [
        ("filler", 1475, 1865), ("pause", 3215, 4985),
    ]
    assert speech_cleanup.suggestions(ranges((0, 10)), {**WORDS, "language": "fr"}, []) == []
    for selected in (cuts[:1], cuts[1:], cuts):
        retained, preview = speech_cleanup.timelines(ranges((0, 10)), selected)
        assert retained == preview
        assert all(s["end"] - s["start"] >= 0.5 for s in retained)


def test_overlapping_words_are_not_quiet_and_repeats_keep_their_own_body_clock():
    speech = transcript(("long", 1, 3.5), ("overlap", 1.9, 2.2), ("after", 4.8, 5))
    cuts = speech_cleanup.suggestions(ranges((0, 7), (0, 7)), speech, [(2.5, 4.5), (10.8, 11.5)])
    assert len(cuts) == 1 and cuts[0]["segment"] == 0 and cuts[0]["start_ms"] == 3665
    retained, preview = speech_cleanup.timelines(ranges((0, 7), (0, 7)), cuts)
    assert retained == ranges((0, 3.665), (4.335, 7), (0, 7))
    assert preview == ranges((0, 3.665), (4.335, 14))


def test_long_pause_has_a_bounded_cut_and_short_clips_keep_a_reviewable_duration():
    words = transcript(("one", .2, .65), ("two", 9.2, 9.7))
    cut, = speech_cleanup.suggestions(ranges((0, 10)), words, [(.69, 9.1)])
    assert cut["end_ms"] - cut["start_ms"] == 3500
    assert speech_cleanup.suggestions(ranges((0, 1.7)), words, [(0, 1.7)]) == []


def test_cleanup_stages_changes_checks_the_current_version_and_undo_survives_recovery(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    job_id = str(uuid4())
    directory = tmp_path / job_id
    directory.mkdir()
    old_name = "sample_clip_1.mp4"
    old = directory / old_name
    old.write_bytes(b"original export")
    url = f"/videos/{job_id}/{old_name}"
    original = {"start": 0, "end": 10, "video_url": url, "color_filter": "warm", "crop_overrides": {"0": 0.7}}
    metadata_file = directory / "sample_metadata.json"
    metadata = {"shorts": [original], "transcript": WORDS, "output_format": "vertical"}
    metadata_file.write_text(json.dumps(metadata))
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "jobs", {job_id: {"status": "completed", "result": {"clips": [dict(original)]}}})
    monkeypatch.setattr(app.export_quality, "has_audio", lambda _: True)
    monkeypatch.setattr(speech_cleanup, "silence_windows", lambda *_: [(3.05, 5.15)])
    ran = []

    def render(**args):
        ran.append(args)
        name = "recut_1_cleanup_sample_clip_1.mp4"
        Path(args["output_dir"], name).write_bytes(b"cleaned export")
        return name, name

    async def check(*_, **_kwargs):
        return {"valid": True}

    monkeypatch.setattr(app.recut, "perform_recut", render)
    monkeypatch.setattr(app, "_check_edited_export", check)
    client = TestClient(app.app, base_url="http://localhost", client=("127.0.0.1", 12345))
    path = f"/api/clip/{job_id}/0/speech-cleanup"
    try:
        assert client.post(path, headers={"origin": "https://other.example"}).status_code == 403
        analyzed = client.post(path)
        assert analyzed.status_code == 200, analyzed.text
        plan = analyzed.json()
        assert plan == client.post(path).json() and metadata_file.read_text() == json.dumps(metadata)
        token = {"plan": plan["plan"], "selected": [2]}
        assert client.post(f"{path}/apply", json={**token, "selected": [2, 2]}).status_code == 400
        metadata_file.write_text(json.dumps({**metadata, "shorts": [{**original, "color_filter": "cool"}]}))
        assert client.post(f"{path}/apply", json=token).status_code == 409 and not ran
        metadata_file.write_text(json.dumps(metadata))
        token["plan"] = client.post(path).json()["plan"]
        apply = client.post(f"{path}/apply", json=token)
        assert apply.status_code == 200, apply.text
        assert ran[0]["input_path"] == str(old) and ran[0]["normalize_audio"] is False
        assert ran[0]["segments"] == ranges((0, 3.215), (4.985, 10))
        assert apply.json()["can_undo_speech_cleanup"] and apply.json()["duration"] == 8.23
        assert old.read_bytes() == b"original export"
        assert client.post(f"{path}/apply", json=token).status_code == 409 and len(ran) == 1
        assert client.post(f"{path}/undo", json={"current_file": old_name}).status_code == 409
        app.jobs.clear()
        app._recover_jobs_from_disk()
        saved = apply.json()["new_video_url"].rsplit("/", 1)[-1]
        undone = client.post(f"{path}/undo", json={"current_file": saved})
        assert undone.status_code == 200, undone.text
        assert undone.json()["new_video_url"] == url
        assert not undone.json()["can_undo_speech_cleanup"]
        assert json.loads(metadata_file.read_text())["shorts"] == [original]
        assert (directory / saved).read_bytes() == b"cleaned export"
    finally:
        client.close()
