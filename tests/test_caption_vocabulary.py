import json
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import caption_vocabulary as vocabulary
import local_caption_vocabulary as library
from remote_worker import allowed_option, job_options


PATH = "/api/local/caption-vocabulary"


def word(text, start, end):
    return {"word": " " + text, "start": start, "end": end}


def test_longest_literal_phrase_wins_and_preserves_punctuation_and_timing():
    rules = [vocabulary.Correction(heard="red", preferred="Crimson"),
             vocabulary.Correction(heard="red shuttle", preferred="RedShuttle"),
             vocabulary.Correction(heard="redshuttle", preferred="Something else"),
             vocabulary.Correction(heard="café", preferred="Café")]
    spoken = [word("Watch", .1, .3), word("“RED", .4, .57), word("shuttle,”", .58, .81),
              word("redder", .93, 1.2), word("RED.", 1.3, 1.5), word("shuttle", 1.52, 1.8),
              word("Cafe\u0301!", 1.91, 2.3)]
    revised, matches = vocabulary.correct_words(spoken, vocabulary.compile_rules(rules))
    assert revised == [spoken[0], word("“RedShuttle,”", .4, .81), spoken[3], word("Crimson.", 1.3, 1.5),
                       spoken[5], word("Café!", 1.91, 2.3)]
    assert matches == {rules[0]: 1, rules[1]: 1, rules[3]: 1}
    assert spoken[1]["word"] == " “RED"


def test_phrases_respect_pauses_and_authored_caption_boundaries():
    rules = [vocabulary.Correction(heard="red shuttle", preferred="RedShuttle"),
             vocabulary.Correction(heard="openshorts", preferred="Open Shorts")]
    spoken = [word("red", .1, .3), word("shuttle", .4, .6), word("OpenShorts", .7, 1.02),
              word("is", .93, 1.1), word("red", 1.3, 1.45), word("shuttle", 2.4, 2.8)]
    revised, matches = vocabulary.correct_words(spoken, vocabulary.compile_rules(rules), [.4])
    assert revised == [*spoken[:2], word("Open", .7, .815), word("Shorts", .815, .93), *spoken[3:]]
    assert matches == {rules[1]: 1}


def test_corrected_delivery_transcript_leaves_raw_cache_and_coverage_untouched():
    words = [word("We", 0.1, .3), word("saw", .35, .45), word("Biscut", .6, .9),
             {"word": ".", "start": .9, "end": .94}]
    source = {"language": "en", "coverage": [[0, 2]], "text": "We saw Biscut.",
              "segments": [{"start": .1, "end": .94, "text": "We saw Biscut.", "words": words}]}
    rules = [vocabulary.Correction(heard="biscut", preferred="Biscuit")]
    delivered, count = vocabulary.correct_transcript(source, rules)
    assert count == 1 and delivered["text"] == "We saw Biscuit."
    assert delivered["segments"][0] == {**source["segments"][0], "text": "We saw Biscuit.",
                                         "words": [*words[:2], word("Biscuit.", .6, .94)]}
    assert source["text"] == "We saw Biscut." and source["segments"][0]["words"] == words
    assert delivered["coverage"] == source["coverage"]
    repeated, count = vocabulary.correct_transcript(delivered, rules)
    assert repeated is delivered and count == 0


def test_owner_library_validation_revision_and_job_option(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_STATE_DIR", raising=False)
    service = FastAPI()
    service.include_router(library.build_router(lambda: tmp_path))
    before = {"revision": 0, "automatic": True, "rules": []}
    entries = [{"heard": "  red  shuttle ", "preferred": "RedShuttle"}]
    with TestClient(service, base_url="http://localhost", client=("127.0.0.1", 12345)) as client:
        assert client.get(PATH).json() == {**before, "limit": 100}
        assert client.get(PATH, headers={"origin": "https://other.example"}).status_code == 403
        assert client.put(PATH, json={**before, "rules": [*entries, {"heard": "RED SHUTTLE.", "preferred": "Other"}]}).status_code == 422
        assert client.put(PATH, json={**before, "rules": [{"heard": "a\nb", "preferred": "Three"}]}).status_code == 422
        saved = client.put(PATH, json={**before, "rules": entries}).json()
        assert saved["revision"] == 1
        assert saved["rules"] == [{"heard": "red shuttle", "preferred": "RedShuttle"}]
        wire = library.snapshot(tmp_path)
        assert allowed_option(vocabulary.OPTION, wire, link=True)
        assert not allowed_option(vocabulary.OPTION, json.dumps(entries * 101))
        assert not allowed_option(vocabulary.OPTION, "invalid")
        assert job_options({vocabulary.OPTION: wire}, {}) == {vocabulary.OPTION: wire}
        assert client.put(PATH, json=before).status_code == 409
        disabled = client.put(PATH, json={"revision": 1, "automatic": False, "rules": saved["rules"]}).json()
        assert disabled["revision"] == 2 and library.snapshot(tmp_path) is None
        assert client.get(PATH).json() == disabled


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    import app

    monkeypatch.delenv("LOCAL_STATE_DIR", raising=False)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "jobs", {})
    client = TestClient(app.app, base_url="http://localhost", client=("127.0.0.1", 12345))
    try:
        yield app, client
    finally:
        client.close()


def test_process_snapshots_rules_for_queued_and_approved_renders(app_client, monkeypatch):
    app, client = app_client

    async def check_source(_url):
        return None

    monkeypatch.setattr(app, "DISABLE_YOUTUBE_URL", False)
    monkeypatch.setattr(app, "QUALITY_GATE_MIN_HEIGHT", 0)
    monkeypatch.setattr(app, "MIN_SOURCE_SECONDS", 0)
    monkeypatch.setattr(app, "_validate_source_url", check_source)
    monkeypatch.setattr(app, "_enqueue_job", lambda *_: None)
    saved = {"revision": 0, "automatic": True, "rules": [{"heard": "red shuttle", "preferred": "RedShuttle"}]}
    assert client.put(PATH, json=saved).status_code == 200
    request = {"url": "https://www.twitch.tv/videos/123456789", "acknowledged": True, "exact_range": True}
    accepted = client.post("/api/process", json=request)
    assert accepted.status_code == 200, accepted.text
    ident = accepted.json()["job_id"]
    manifest = app._read_manifest(ident)
    wire = manifest["generation_options"][vocabulary.OPTION]
    assert json.loads(wire) == saved["rules"]
    assert client.put(PATH, json={**saved, "revision": 1, "automatic": False}).status_code == 200
    assert app.jobs[ident]["env"][vocabulary.OPTION] == wire
    assert app._candidate_render_env(app.jobs[ident], manifest, None)[vocabulary.OPTION] == wire
    new_job = client.post("/api/process", json=request).json()["job_id"]
    assert vocabulary.OPTION not in app.jobs[new_job]["env"]


def test_preview_uses_latest_library_and_keeps_existing_clip_metadata(app_client, tmp_path):
    app, client = app_client
    job = str(uuid4())
    directory = tmp_path / job
    directory.mkdir()
    metadata = directory / "sample_metadata.json"
    metadata.write_text(json.dumps({"shorts": [{"start": 0, "end": 2}], "transcript": {"segments": []}}))
    previous = metadata.read_bytes()
    app.jobs[job] = {"status": "completed"}
    assert client.put(PATH, json={"revision": 0, "automatic": False,
                                  "rules": [{"heard": "biscut", "preferred": "Biscuit"},
                                            {"heard": "red shuttle", "preferred": "RedShuttle"}]}).status_code == 200
    request = {"words": [{"text": "Biscut!", "startMs": 100, "endMs": 400},
                         {"text": "red", "startMs": 600, "endMs": 950},
                         {"text": "shuttle", "startMs": 950, "endMs": 1200}],
               "caption_overrides": [{"startMs": 950, "endMs": 1400, "group": True}]}
    endpoint = f"/api/clip/{job}/0/caption-vocabulary"
    preview = client.post(endpoint, json=request)
    assert preview.status_code == 200, preview.text
    assert preview.json() == {"captions": [{**request["words"][0], "text": "Biscuit!"}, *request["words"][1:]],
                              "matches": [{"heard": "biscut", "preferred": "Biscuit", "count": 1}]}
    assert client.post(endpoint, json=request, headers={"origin": "https://other.example"}).status_code == 403
    assert metadata.read_bytes() == previous
