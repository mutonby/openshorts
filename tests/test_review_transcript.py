import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

import candidate_review
import livestream
import review_transcript


def _speech(start, end, word):
    return {"start": start, "end": end, "text": word,
            "words": [{"start": start, "end": end, "word": " " + word}]}


def _review(duration=10800):
    return {"shorts": [{"start": duration - 30, "end": duration - 10, "preview_slot": 1}],
            "source_duration": duration, "source_offset": 60, "source_video": ".audio-first",
            "deferred": {"id": "v12345"}, "transcript": {
                "segments": [_speech(2.0, 2.8, "intro")], "coverage": [[0, 30]], "language": "en",
            }}


def test_selected_clip_fills_only_the_missing_audio_and_keeps_caption_time(tmp_path, monkeypatch):
    main = pytest.importorskip("main")
    from subtitles import clip_subtitle_text
    import moment_search

    plan = _review()
    audio = livestream.workspace(tmp_path) / "audio.m4a"
    audio.write_bytes(b"saved track")
    transcribed = []

    def transcribe(path, spans, *, checkpoint_dir, pad, total, max_chunk):
        assert path == audio and checkpoint_dir == tmp_path
        assert (pad, total, max_chunk) == (0, 10800, 900)
        transcribed.append(spans)
        return {"segments": [_speech(10775.2, 10776, "payoff")], "coverage": spans, "language": "en"}

    monkeypatch.setattr(main, "transcribe_ranges_job", transcribe)
    assert main._complete_review_transcript(plan, tmp_path, [(5, 20), (10770, 10790)])
    assert not main._complete_review_transcript(plan, tmp_path, [(10770, 10790)])
    assert transcribed == [[[10770, 10790]]]
    saved = candidate_review.read(tmp_path)
    assert moment_search.search(saved, '"payoff"')["matches"][0]["time"] == 10775.2
    assert "00:00:05,200 --> 00:00:06,000" in clip_subtitle_text(saved["transcript"], 10770, 10790)
    assert "03:00:35,200 --> 03:00:36,000" in review_transcript.export_source(saved["transcript"], 10800, 60, "srt")
    assert "[03:00:35] payoff" in review_transcript.export_source(saved["transcript"], 10800, 60, "txt")


def test_silence_can_complete_the_source_without_retranscribing_saved_windows():
    saved = _review()["transcript"]
    assert review_transcript.missing(saved, [(0, 10800)], 10800) == [[30, 10800]]
    complete = review_transcript.merge_transcripts(saved, {"segments": [], "coverage": [[30, 10800]]}, 10800)
    assert review_transcript.coverage(complete, 10800) == [[0, 10800]]
    assert not review_transcript.missing(complete, [(10600, 10800)], 10800)
    assert complete["text"] == "intro"


def test_approved_range_replaces_provider_captions_with_word_timings(tmp_path, monkeypatch):
    main = pytest.importorskip("main")
    app = pytest.importorskip("app")
    plan = _review(600)
    provider = {"segments": [{"start": 100, "end": 102, "text": "provider words", "provider_caption": True}],
                "coverage": [[0, 600]], "asr_coverage": [], "language": "en"}
    plan["shorts"] = [{"start": 90, "end": 120, "preview_slot": 1}]
    plan["transcript"] = review_transcript.excerpt(provider, 90, 120, 600)
    assert review_transcript.missing(plan["transcript"], [(90, 120)], 600) == [[90, 100], [102, 120]]
    requested = []

    def transcribe(path, spans, **_settings):
        assert path.read_bytes() == b"retained audio"
        requested.extend(spans)
        return {"segments": [_speech(100.5, 101, "precise")], "coverage": spans, "language": "en"}

    monkeypatch.setattr(main, "transcribe_ranges_job", transcribe)
    audio = livestream.workspace(tmp_path / "parent") / "audio.m4a"
    audio.write_bytes(b"retained audio")
    export = tmp_path / "first-export"
    app._retain_first_export_inputs(tmp_path / "parent", export, plan, {})
    assert main._complete_review_transcript(plan, export, [(90, 120)], native=True)
    assert not main._complete_review_transcript(plan, export, [(90, 120)], native=True)
    assert requested == [[90, 120]]
    assert plan["transcript"]["text"] == "precise"
    assert plan["transcript"]["segments"][0]["words"][0]["start"] == 100.5


def test_asr_merge_preserves_provider_cue_portions_outside_recovered_audio():
    from highlight_context import caption_transcript

    provider = caption_transcript([
        {"start": 19, "dur": 2, "text": "Speech before the cut"},
        {"start": 39, "dur": 2, "text": "Speech after the cut"},
    ], 60, "en")
    recovered = {"segments": [_speech(26, 27, "recovered")], "coverage": [[20, 40]]}
    merged = review_transcript.merge_transcripts(provider, recovered, 60)
    assert [(item["start"], item["end"], item["text"]) for item in merged["segments"]] == [
        (19, 20, "Speech before the cut"), (26, 27, "recovered"), (40, 41, "Speech after the cut")]
    assert review_transcript.coverage(merged, 60) == [[19, 41]]
    assert review_transcript.coverage(merged, 60, native=True) == [[20, 40]]


def test_review_bounds_and_index_reuse_the_saved_job(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    main = pytest.importorskip("main")
    from httpx import ASGITransport, AsyncClient

    job_id = str(uuid4())
    output = tmp_path / job_id
    folder = livestream.workspace(output)
    audio = folder / "audio.m4a"
    audio.write_bytes(b"saved track")
    livestream.preview_file(output, 1).write_bytes(b"original preview")
    plan = _review()
    plan["shorts"][0].update(preview_origin=10768, preview_end=10790)
    candidate_review.write(output, plan)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "_draining", False)
    monkeypatch.setattr(app, "_stopping", False)
    queued = []
    monkeypatch.setattr(app, "_enqueue_job", lambda job, priority: queued.append((job, priority)))
    url = "https://www.twitch.tv/videos/12345"
    cmd = ["python", "-u", "main.py", "-u", url, "--review-candidates", "--audio-first"]
    app._write_resume_manifest(job_id, cmd, 2, None, None, False)
    manifest = app._read_manifest(job_id)
    manifest["stage"] = "review"
    app.write_json_atomic(app._manifest_path(job_id), manifest)
    job = {"status": "review", "logs": app._TimedLog(), "cmd": cmd}
    monkeypatch.setitem(app.jobs, job_id, job)
    fetched = []

    def section(_directory, slot, start, end, *, preview):
        assert slot == 1 and preview
        if start < 10760:
            raise livestream.DiscoveryUnavailable("range unavailable")
        fetched.append((start, end))
        return object(), 1

    monkeypatch.setattr(livestream, "inspect_source", lambda *_a, **_k: SimpleNamespace(section=section))
    monkeypatch.setattr(livestream, "make_preview", lambda _span, dest, *_: dest.write_bytes(b"replacement preview"))

    async def exercise():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            base = f"/api/jobs/{job_id}"
            bounds = base + "/candidates/1/bounds"
            update = await client.patch(bounds, json={"start": 10773, "end": 10780, "revision": 0})
            assert update.status_code == 200
            assert update.json()["result"]["candidates"][0]["preview_offset"] == 5
            assert not fetched
            assert (await client.patch(bounds, json={"start": 10764, "end": 10796, "revision": 0})).status_code == 409
            assert (await client.patch(bounds, json={"start": 10759, "end": 10797, "revision": 1})).status_code == 422
            update = await client.patch(bounds, json={"start": 10764, "end": 10796, "revision": 1})
            assert update.status_code == 200
            assert update.json()["result"]["candidates"][0]["revision"] == 2
            assert fetched == [(10764, 10796)]
            assert (await client.get(base + "/candidate-preview/1")).content == b"replacement preview"
            assert livestream.preview_file(output, 1).read_bytes() == b"original preview"
            assert (await client.post(base + "/index-transcript")).status_code == 202
            assert queued == [(job_id, 2)]
            assert job["cmd"][-1] == "--index-review-transcript"
            assert (await client.patch(bounds, json={"start": 10766, "end": 10793})).status_code == 409
            app._finish_job(job_id, 1, output)
            assert job["status"] == "review" and job["result"]["transcript_index_error"]
            assert app._job_view_from_disk(job_id)["result"]["transcript_index_error"]
            assert (await client.post(base + "/index-transcript")).status_code == 202

            def transcribe(_audio, gaps, **_kwargs):
                assert gaps == [[30, 10800]]
                return {"segments": [_speech(10775.2, 10776, "payoff")], "language": "en", "coverage": gaps}

            monkeypatch.setattr(main, "transcribe_ranges_job", transcribe)
            main._complete_review_transcript(candidate_review.read(output), output, [(0, 10800)])
            app._finish_job(job_id, 0, output)
            assert job["result"]["transcript_complete"] and "transcript_index_error" not in job["result"]
            search = await client.post(base + "/search-moments", json={"query": '"payoff"'})
            assert search.json()["matches"][0]["time"] == 10775.2
            assert "[03:00:35] payoff" in (await client.get(base + "/source-transcript/txt")).text
            assert "03:00:35,200 --> 03:00:36,000" in (await client.get(base + "/source-transcript/srt")).text
            approve = base + "/render-candidates"
            selected = {"candidate_ids": [1], "candidate_revisions": {"1": 1}}
            assert (await client.post(approve, json={"candidate_ids": [1]})).status_code == 409
            assert (await client.post(approve, json=selected)).status_code == 409
            selected["candidate_revisions"]["1"] = 2
            assert (await client.post(approve, json=selected)).status_code == 202
            assert job["cmd"][-2:] == ["--render-candidates", "1"]

    asyncio.run(exercise())


def test_semantic_search_uses_a_source_index_and_reuses_it(tmp_path, monkeypatch):
    import llm_backend
    import moment_search
    import semantic_moments

    plan = _review()
    plan["transcript"] = {"segments": [_speech(2, 3, "the sun is bright"), _speech(10720, 10724, "we secured the trophy")]}
    requests = []

    def embed(texts, model):
        assert model == "fixture"
        requests.append(texts)
        return [[0, 1] if "sun" in text else [1, 0] for text in texts]

    monkeypatch.setattr(llm_backend, "embed_texts", embed)
    units = moment_search.index_transcript(plan)
    for query in ("the team won", "winning the contest"):
        matches = semantic_moments.search(tmp_path, plan, units, query, "fixture")["matches"]
        assert matches[0]["time"] == 10720 and "trophy" in matches[0]["text"]
    assert requests == [["the sun is bright", "we secured the trophy"], ["the team won"], ["winning the contest"]]
