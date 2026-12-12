import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import broll
import broll_context


MATCH = "a" * 32
PEAK = "b" * 32
GENERIC = "c" * 32


def words(*items):
    return {"segments": [{"words": [{"word": " " + text, "start": at, "end": at + .2}
                                   for text, at in items]}]}


def asset(name, description=""):
    return {"name": name, "description": description, "duration": 4}


def test_grounded_terms_offer_one_cutaway_away_from_hook_peak_and_existing_overlay():
    media = {MATCH: asset("Raw.mp4", "Dog bridge"), PEAK: asset("Police Chases.mp4"), GENERIC: asset("Pexels 84006.mp4")}
    transcript = words(("dogs", 101), ("bridges", 101.4), ("dogs", 105), ("cross", 105.2), ("bridges", 105.45),
                       ("police", 109), ("chase", 109.5), ("dog", 113), ("bridge", 113.4))
    clip = {"auto_hook": {"duration_seconds": 2.5}, "hype": {"peak": 109},
            "broll": [{"asset_id": "d" * 32, "start": 12.8, "duration": 1.5}]}
    choices, message = broll_context.suggest(clip, [{"start": 100, "end": 118}], transcript, media)
    choice, = choices
    assert not message
    assert choice["asset_id"] == MATCH and choice["start"] == 5.0
    assert choice["matches"] == ["dog", "bridge"] and "dogs cross bridges" in choice["quote"]
    assert choice["start"] + choice["duration"] <= 8.15
    assert choice["max_duration"] <= 3


def test_cutaway_has_one_rendered_occurrence_and_weak_overlap_has_no_result():
    segments = [{"start": 30, "end": 39}, {"start": 0, "end": 8}, {"start": 30, "end": 39}]
    media = {MATCH: asset("Red shuttle.mp4"), PEAK: asset("Subway entrance.mp4")}
    transcript = words(("red", 33), ("shuttle", 33.4), ("subway", 5))
    choices, _ = broll_context.suggest({}, segments, transcript, media)
    choice, = choices
    assert choice["start"] == 3 and choice["asset_id"] == MATCH
    empty, message = broll_context.suggest({}, segments, words(("red", 33)), media)
    assert not empty and "No described video matched" in message


def test_suggestions_save_labels_reject_stale_or_excessive_edits_and_restore_previous_render(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    job_id = str(uuid4())
    directory = tmp_path / job_id
    directory.mkdir()
    original_file = directory / "scene_clip_1.mp4"
    original_file.write_bytes(b"previous render")
    url = f"/videos/{job_id}/{original_file.name}"
    prior_cutaway = {"asset_id": GENERIC, "start": 9.0, "duration": 1.0, "offset": 0, "source_time": None}
    # The old picture already contains this placement, even if its original
    # asset is gone from the editable library.
    clip = {"video_url": url, "start": 100, "end": 114, "color_filter": "warm", "crop_overrides": {"0": 0.3},
            "broll": [prior_cutaway]}
    metadata = directory / "scene_metadata.json"
    metadata.write_text(json.dumps({"shorts": [clip], "transcript": words(("bridge", 104), ("the", 104.2), ("dog", 104.4))}))
    input_path, asset_path = broll.asset_files(directory, MATCH)
    input_path.write_bytes(b"cutaway")
    attribution = {"provider": "Test library", "source_url": "https://example.invalid/video/1"}
    asset_path.write_text(json.dumps({**asset("Unused name.mp4"), "id": MATCH, "attribution": attribution}))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "jobs", {job_id: {"status": "completed", "result": {"clips": [dict(clip)]}}})
    placed = []

    def render(_directory, source, destination, _clip, _segments, placement, *_):
        assert source == original_file
        placed.append(placement)
        destination.write_bytes(b"updated render")
        return destination.name

    async def quality(*_, **_kwargs):
        return {"valid": True}

    monkeypatch.setattr(app, "_render_contextual_broll", render)
    monkeypatch.setattr(app, "_check_edited_export", quality)
    path = f"/api/clip/{job_id}/0/broll"
    client = TestClient(app.app, base_url="http://localhost", client=("127.0.0.1", 12345))
    try:
        assert client.post(f"{path}/suggestions", headers={"origin": "https://elsewhere.example"}).status_code == 403
        described = client.put(f"{path}/assets/{MATCH}/description", json={"description": " Bridge   dog "})
        assert described.status_code == 200, described.text
        assert described.json()["description"] == "Bridge dog"
        assert described.json()["attribution"] == attribution
        suggest = client.post(f"{path}/suggestions")
        assert suggest.status_code == 200, suggest.text
        plan = suggest.json()
        proposal, = plan["suggestions"]
        assert proposal["quote"] == "bridge the dog"
        payload = {"revision": plan["revision"], "asset_id": MATCH, "start": proposal["start"], "duration": 1.5}
        assert client.post(f"{path}/suggestions/apply", json={**payload, "start": 0}).status_code == 422
        client.put(f"{path}/assets/{MATCH}/description", json={"description": "Dog bridge"})
        assert client.post(f"{path}/suggestions/apply", json=payload).status_code == 409 and not placed
        payload["revision"] = client.post(f"{path}/suggestions").json()["revision"]
        saved = client.post(f"{path}/suggestions/apply", json=payload)
        assert saved.status_code == 200, saved.text
        after = saved.json()
        assert after["can_undo_contextual_broll"] and after["color_filter"] == "warm" and after["duration"] == 14
        assert json.loads(metadata.read_text())["shorts"][0]["crop_overrides"] == {"0": 0.3}
        assert placed == [{"asset_id": MATCH, "start": 4.0, "duration": 1.5, "offset": 0.0, "source_time": None}]
        assert after["broll"] == [prior_cutaway, *placed]
        assert original_file.read_bytes() == b"previous render"
        assert client.post(f"{path}/suggestions/apply", json=payload).status_code == 409 and len(placed) == 1
        app.jobs.clear()
        app._recover_jobs_from_disk()
        restored = client.post(f"{path}/suggestions/undo", json={"current_file": after["new_video_url"].split("/")[-1]})
        assert restored.status_code == 200, restored.text
        assert restored.json()["new_video_url"] == url and not restored.json()["can_undo_contextual_broll"]
        assert json.loads(metadata.read_text())["shorts"] == [clip]
    finally:
        client.close()
