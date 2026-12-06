from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from creation_presets import caption_style
from local_creation_presets import build_router
from remote_worker import allowed_option


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_STATE_DIR", raising=False)
    service = FastAPI()
    service.include_router(build_router(lambda: tmp_path))
    return TestClient(service, base_url="http://localhost", client=("127.0.0.1", 12345))


RECIPES = "/api/local/creation-presets/recipes"
BRANDS = "/api/local/creation-presets/brand-kits"


def test_versions_stay_immutable_and_conflicting_updates_do_not_replace_them(client):
    starter = client.get(RECIPES).json()["built_in"][0]
    assert starter["settings"]["framing_method"] == "gameplay"
    saved = client.post(RECIPES, json={"name": "  Stream   highlights ", "settings": starter["settings"]})
    assert saved.status_code == 201
    original = saved.json()
    assert original["name"] == "Stream highlights"
    assert client.post(RECIPES, json={"name": "STREAM highlights", "settings": {}}).status_code == 409
    path = f"{RECIPES}/{original['id']}"

    def save(target):
        return client.put(path, json={"name": original["name"], "expected_revision": 1,
                                      "settings": {**original["settings"], "target_clips": target}})

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(save, (3, 4)))
    assert sorted(response.status_code for response in results) == [200, 409]
    current = client.get(RECIPES).json()["saved"][0]
    assert current["revision"] == 2 and current["settings"]["target_clips"] in (3, 4)
    assert client.put(path, json={"name": current["name"], "expected_revision": 2,
                                  "settings": current["settings"]}).json() == current
    restored = client.put(path, json={"name": original["name"], "expected_revision": 2,
                                     "settings": original["settings"]}).json()
    assert restored["revision"] == 3
    history = client.get(f"{path}/versions").json()["versions"]
    assert [row["revision"] for row in history] == [3, 2, 1]
    assert history[0]["settings"] == history[2]["settings"] == original["settings"]


def test_local_brand_values_round_trip_and_validate_before_saving(client):
    assert client.get(BRANDS, headers={"origin": "https://elsewhere.example"}).status_code == 403
    empty = client.get(BRANDS).json()
    assert empty == {"built_in": [], "saved": []}
    settings = {"caption_preset": "pill", "caption_accent": "#22cc88", "color_filter": "warm",
                "end_card": {"text": "More replays", "duration": 1, "sound": "silent"}}
    saved = client.post(BRANDS, json={"name": "Studio", "settings": settings})
    assert saved.status_code == 201
    brand = saved.json()["settings"]
    assert brand["schema_version"] == 1
    assert brand["caption_preset"] == "pill"
    assert brand["caption_accent"] == "#22CC88"
    assert brand["color_filter"] == "warm"
    assert brand["end_card"] == {"text": "More replays", "handle": "", "duration": 1, "sound": "silent"}
    for invalid in ({"caption_accent": "#22CC88"}, {"caption_preset": "missing"},
                    {"end_card": {"asset_id": "a" * 32}}, {"schema_version": 2}):
        assert client.post(BRANDS, json={"name": "Invalid", "settings": invalid}).status_code == 422
    assert client.get(BRANDS).json()["saved"] == [saved.json()]


def test_caption_accent_is_isolated_to_this_render_and_allowed_on_workers():
    assert caption_style() is None
    assert caption_style("pill", "#22cc88")["highlight_color"] == "#22CC88"
    assert caption_style("pill")["highlight_color"] == "#7C3AED"
    assert allowed_option("CLIP_CAPTION_PRESET", "pill")
    assert allowed_option("CLIP_CAPTION_ACCENT", "#22CC88", link=True)
    assert not allowed_option("CLIP_CAPTION_PRESET", "unknown")
    assert not allowed_option("CLIP_CAPTION_ACCENT", "invalid")


def test_link_submission_snapshots_validated_brand_choices(tmp_path, monkeypatch):
    import app

    async def check_source(_url):
        return None

    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "DISABLE_YOUTUBE_URL", False)
    monkeypatch.setattr(app, "QUALITY_GATE_MIN_HEIGHT", 0)
    monkeypatch.setattr(app, "MIN_SOURCE_SECONDS", 0)
    monkeypatch.setattr(app, "_validate_source_url", check_source)
    monkeypatch.setattr(app, "_enqueue_job", lambda *_: None)
    monkeypatch.setattr(app, "jobs", {})
    data = {"url": "https://www.twitch.tv/videos/123456789", "acknowledged": True, "exact_range": True}
    client = TestClient(app.app, base_url="http://localhost")
    try:
        assert client.post("/api/process", json={**data, "caption_accent": "#11cc88"}).status_code == 400
        response = client.post("/api/process", json={**data, "caption_preset": "cine",
                                                    "caption_accent": "#11cc88", "color_filter": "warm"})
    finally:
        client.close()
    assert response.status_code in (200, 202), response.text
    job_id = response.json()["job_id"]
    manifest = app._read_manifest(job_id)
    assert manifest["generation_options"]["CLIP_CAPTION_PRESET"] == "cine"
    assert manifest["generation_options"]["CLIP_CAPTION_ACCENT"] == "#11CC88"
    assert manifest["generation_options"]["CLIP_COLOR_LOOK"] == "warm"


def test_caption_override_keeps_the_delivered_opening_title_and_look(tmp_path, monkeypatch):
    import app

    ident = str(uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    body = "hooked_1_recut_1_sample_clip_1.mp4"
    captioned = f"subtitled_2_{body}"
    (directory / "sample_clip_1.mp4").touch()
    (directory / body).touch()
    (directory / captioned).touch()
    metadata = {"shorts": [{"start": 0, "end": 2}], "transcript": {"segments": [{"text": "Hello"}]}}
    (directory / "sample_metadata.json").write_text(json.dumps(metadata))
    job = {"status": "completed", "result": {"clips": [{"video_url": f"/videos/{ident}/{captioned}"}]}}
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "jobs", {ident: job})

    def burn(source, target, *_):
        assert Path(source).name == body
        Path(target).touch()
        return True

    monkeypatch.setattr(app, "_burn_caption_style", burn)
    client = TestClient(app.app, base_url="http://localhost")
    try:
        changed = client.post("/api/subtitle", json={"job_id": ident, "clip_index": 0, "preset": "cine"})
    finally:
        client.close()
    assert changed.status_code == 200, changed.text
    assert changed.json()["new_video_url"].endswith(body)
