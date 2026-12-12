"""A job's clips grouped into themed collections; the model's answer is checked."""
import json

import pytest

import clip_collections as cc

JOB = "3c1f0e6a-9b2d-4e7f-8a11-5d6c7b8e9f01"


def _clips(n):
    return [{"start": i * 60, "end": i * 60 + 30, "video_title_for_youtube_short": f"Title {i + 1}",
             "viral_hook_text": f"hook {i + 1}", "why": f"reason {i + 1}", "predicted_score": 80 - i}
            for i in range(n)]


def test_digest_numbers_clips_from_one_and_trims_text():
    clips = _clips(2)
    clips[0]["why"] = "word " * 200
    digest = cc.clip_digest(clips)
    assert [d["id"] for d in digest] == [1, 2]
    assert digest[0]["seconds"] == 30 and len(digest[0]["why"]) <= 240


def test_prompt_carries_the_clip_data_as_json():
    text = cc.prompt(cc.clip_digest(_clips(3)), "es")
    data = json.loads(text.split("CLIPS_JSON:\n", 1)[1].split("\n\nReturn only:")[0])
    assert [d["title"] for d in data] == ["Title 1", "Title 2", "Title 3"]
    assert "(es)" in text


def test_clean_keeps_only_well_formed_groups():
    raw = {"collections": [
        {"title": "Pricing", "description": "How they price.", "clip_ids": [3, 1, 3]},
        {"title": "Reused", "clip_ids": [1, 2]},            # 1 is taken: only 2 left, dropped
        {"title": "", "clip_ids": [4, 5]},                  # no title
        {"title": "Out of range", "clip_ids": [9, 0, -1]},  # no real clips
        {"title": "Strings", "clip_ids": ["4", 5.0, True]}, # not ints
        {"title": "  Founding   story ", "clip_ids": [4, 5]},
        "junk",
    ]}
    assert cc.clean(raw, 5) == [
        {"title": "Pricing", "description": "How they price.", "clip_indexes": [2, 0]},
        {"title": "Founding story", "description": "", "clip_indexes": [3, 4]},
    ]
    assert cc.clean(None, 5) == [] and cc.clean({"collections": "x"}, 5) == []


def test_at_most_six_collections():
    raw = {"collections": [{"title": f"T{i}", "clip_ids": [2 * i + 1, 2 * i + 2]} for i in range(10)]}
    assert len(cc.clean(raw, 20)) == cc.MAX_COLLECTIONS


def test_build_needs_three_clips_and_a_model():
    with pytest.raises(cc.CollectionError):
        cc.build(_clips(2), "key", ask=lambda text, key: {})
    asked = []
    result = cc.build(_clips(4), "key", ask=lambda text, key: asked.append(key) or
                      {"collections": [{"title": "A", "clip_ids": [1, 4]}]})
    assert asked == ["key"] and result[0]["clip_indexes"] == [0, 3]


def test_no_key_and_no_local_model_is_refused(monkeypatch):
    import llm_backend
    monkeypatch.setattr(llm_backend, "active", lambda: False)
    with pytest.raises(cc.CollectionError):
        cc.ask_model("prompt", None)


def test_saved_grouping_is_rechecked_against_the_clips(tmp_path):
    cc.save(str(tmp_path), [{"title": "A", "description": "", "clip_indexes": [0, 4]},
                            {"title": "B", "description": "d", "clip_indexes": [1, 2]}], 5)
    assert cc.load(str(tmp_path), 5)["collections"][0]["clip_indexes"] == [0, 4]
    # Clip 5 is gone: "A" falls under two clips and drops out.
    assert [c["title"] for c in cc.load(str(tmp_path), 3)["collections"]] == ["B"]
    assert cc.load(str(tmp_path / "missing"), 3) is None


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@pytest.fixture
def job(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from starlette.testclient import TestClient

    directory = tmp_path / JOB
    directory.mkdir()
    (directory / "talk_metadata.json").write_text(json.dumps(
        {"shorts": _clips(4), "transcript": {"language": "en", "segments": []}}))
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "jobs", {JOB: {"status": "completed"}})
    monkeypatch.setattr(app.llm_backend, "active", lambda: False)
    return app, TestClient(app.app), directory


def test_group_saves_and_reads_back(job, monkeypatch):
    app, client, directory = job
    seen = {}

    def fake_build(clips, api_key, language=None):
        seen.update(key=api_key, language=language, count=len(clips))
        return [{"title": "Story", "description": "", "clip_indexes": [0, 2]}]
    monkeypatch.setattr(app.clip_collections, "build", fake_build)

    assert client.get(f"/api/jobs/{JOB}/collections").json() == {"collections": None}
    response = client.post(f"/api/jobs/{JOB}/collections", headers={"X-Gemini-Key": "byok"})
    assert response.status_code == 200, response.text
    assert response.json()["collections"][0]["clip_indexes"] == [0, 2]
    assert seen == {"key": "byok", "language": "en", "count": 4}
    assert (directory / ".collections.json").is_file()
    assert client.get(f"/api/jobs/{JOB}/collections").json()["collections"][0]["title"] == "Story"


def test_group_waits_for_the_job_and_needs_a_key(job, monkeypatch):
    app, client, _ = job
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.post(f"/api/jobs/{JOB}/collections").status_code == 400  # self-host: BYOK missing
    app.jobs[JOB]["status"] = "processing"
    assert client.post(f"/api/jobs/{JOB}/collections", headers={"X-Gemini-Key": "k"}).status_code == 409
    assert client.get("/api/jobs/not-a-job/collections").status_code == 404


def test_a_model_failure_is_a_clean_502(job, monkeypatch):
    app, client, _ = job

    def broken(*a, **k):
        raise RuntimeError("upstream exploded with secrets")
    monkeypatch.setattr(app.clip_collections, "build", broken)
    response = client.post(f"/api/jobs/{JOB}/collections", headers={"X-Gemini-Key": "k"})
    assert response.status_code == 502 and "secrets" not in response.text
