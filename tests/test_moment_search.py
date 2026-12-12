import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

import candidate_review
import highlight_signals
import moment_search


def _plan(source="source.mp4", **kwargs):
    return {"source_video": source, "source_duration": 10800, "shorts": [],
            "transcript": {"segments": [
                {"start": 9970, "end": 9973, "text": "There goes Biscuit",
                 "words": [{"word": "Biscuit", "start": 9972}]},
                {"start": 9973, "end": 9976, "text": "dodges traffic again", "words": [
                    {"word": "dodges", "start": 9973}, {"word": "traffic", "start": 9974},
                    {"word": "again", "start": 9975}]},
            ]}, **kwargs}


def test_exact_phrase_across_transcript_segments_keeps_word_timestamp():
    result = moment_search.search(_plan(), '“BISCUIT dodges traffic”')
    assert result["scope"] == "available_transcript"
    assert result["matches"] == [{"kind": "transcript", "time": 9972, "start": 9966, "end": 9984,
                                   "candidate_id": None, "text": "There goes Biscuit dodges traffic again"}]


def test_searches_saved_candidate_evidence_without_speech():
    plan = _plan(shorts=[{"start": 165, "end": 192, "assessment": {"event": "Biscuit makes a U-turn"}}],
                 transcript={"segments": []})
    result = moment_search.search(plan, "Biscuit U-turn")
    assert result["scope"] == "candidate_evidence"
    assert result["matches"][0]["candidate_id"] == 1


def test_guidance_is_bounded_unicode_and_escapes_quotes():
    brief = moment_search.normalize_query('   Biscuit\t"saiu rápido"  ')
    assert brief == 'Biscuit "saiu rápido"'
    assert '\\"saiu rápido\\"' in moment_search.prompt_hint(brief)
    assert moment_search.prompt_hint("") == ""
    with pytest.raises(ValueError):
        moment_search.normalize_query("q" * 241)


def test_saved_marker_uses_the_source_clock_and_preserves_viewer_bounds():
    evidence = {"viewer": highlight_signals.viewer_points(
        [{"start": 34, "end": 54}, {"start": 34, "end": 59}, {"start": 120, "end": 130}], 120)}
    assert len(evidence["viewer"]) == 1
    assert highlight_signals.marker_draft(evidence, "viewer", 34, 120) == (34, 54)
    assert highlight_signals.marker_draft(evidence, "viewer", 35, 120) is None
    assert highlight_signals.marker_draft(evidence, "voice", 34, 120) is None


def test_manual_review_can_store_previews_beyond_the_automatic_shortlist(tmp_path):
    plan = _plan(source=".audio-first", deferred={"id": "v12345"}, shorts=[
        {"start": i * 30, "end": i * 30 + 20, "preview_slot": i + 1}
        for i in range(candidate_review.MAX_REVIEW_CLIPS)
    ])
    candidate_review.write(tmp_path, plan)
    saved = candidate_review.read(tmp_path)
    assert len(candidate_review.shortlist(saved["shorts"], saved["source_duration"])) == candidate_review.MAX_CANDIDATES
    assert candidate_review.public_result(saved)["candidates"][-1]["preview"] is True


@pytest.mark.parametrize(("staged", "marker_kind"), [(False, "replay"), (True, "visual"), (True, "gameplay")])
def test_search_add_and_queue_moment_from_a_saved_review(tmp_path, monkeypatch, staged, marker_kind):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    job_id = str(uuid4())
    output = tmp_path / job_id
    output.mkdir()
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "_draining", False)
    monkeypatch.setattr(app, "_stopping", False)
    monkeypatch.setattr(app, "_learn", lambda *_: None)
    monkeypatch.setattr(app, "_enqueue_job", lambda *_: None)
    url = "https://www.twitch.tv/videos/12345"
    source = output / "source.mp4"
    source.write_bytes(b"fixture")
    if staged:
        plan = _plan(source=".audio-first", deferred={"id": "v12345"})
        cmd = ["python", "main.py", "-u", url, "--review-candidates"]

        def inspect(media_url, previous):
            assert media_url == url and previous == {"id": "v12345"}
            return SimpleNamespace(section=lambda *_a, **kw: (object(), 100) if kw["preview"] else None)

        def make_preview(_span, path, start, end):
            assert (start, end) in {(9966, 9984), (10770, 10800)}
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"prepared preview")

        monkeypatch.setattr(app.livestream, "inspect_source", inspect)
        monkeypatch.setattr(app.livestream, "make_preview", make_preview)
    else:
        plan = _plan()
        cmd = ["python", "main.py", "-i", str(source)]
    monkeypatch.setattr(app, "_locate_source", lambda _: str(source))
    plan["signals"] = {marker_kind: [{"kind": marker_kind, "time": 10799, "start": 10790, "end": 10800}]}
    candidate_review.write(output, plan)
    app._write_resume_manifest(job_id, cmd, 2, None, None, False,
                               generation_options={"CLIP_MOMENT_BRIEF": "Biscuit dodges traffic", "CLIP_EXPORT_DETAIL": "1"})
    manifest = app._read_manifest(job_id)
    manifest["stage"] = "review"
    app.write_json_atomic(app._manifest_path(job_id), manifest)
    app.jobs[job_id] = {"status": "review", "env": {}, "user_id": None, "logs": app._TimedLog()}

    async def exercise():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            base = f"/api/jobs/{job_id}"
            found = await client.post(base + "/search-moments", json={"query": '"biscuit dodges traffic"'})
            assert found.status_code == 200
            match = found.json()["matches"][0]
            draft = {name: match[name] for name in ("start", "end")}
            assert (await client.post(base + "/add-moment", json={"start": 1, "end": 200})).status_code == 400
            added = await client.post(base + "/add-moment", json=draft)
            assert added.status_code == 200
            assert added.json()["candidate_id"] == 1
            assert added.json()["result"]["candidates"][0]["preview"] == staged
            if staged:
                preview = await client.get(base + "/candidate-preview/1")
                assert preview.status_code == 200 and preview.content == b"prepared preview"
            again = await client.post(base + "/add-moment", json=draft)
            assert again.json()["candidate_id"] == 1 and len(candidate_review.read(output)["shorts"]) == 1
            assert (await client.post(base + "/add-moment", json={"kind": marker_kind, "time": 10798})).status_code == 404
            marker = {"kind": marker_kind, "time": 10799}
            added_marker = await client.post(base + "/add-moment", json=marker)
            assert added_marker.status_code == 200, added_marker.text
            clip = added_marker.json()["result"]["candidates"][1]
            assert (clip["start"], clip["end"], clip["marker"]) == (10770, 10800, marker)
            assert (await client.post(base + "/add-moment", json=marker)).json()["candidate_id"] == 2
            if staged:
                assert (await client.get(base + "/candidate-preview/2")).content == b"prepared preview"
            approval = await client.post(base + "/render-candidates", json={"candidate_ids": [1, 2]})
            assert approval.status_code == 202
            assert app.jobs[job_id]["env"]["CLIP_EXPORT_DETAIL"] == "1"
            assert app.jobs[job_id]["env"]["CLIP_MOMENT_BRIEF"] == "Biscuit dodges traffic"
            assert (await client.post(base + "/add-moment", json=draft)).status_code == 409

    try:
        asyncio.run(exercise())
    finally:
        app.jobs.pop(job_id, None)
