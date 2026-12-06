import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import shutil
import subprocess
from threading import Event
from types import SimpleNamespace
import uuid

import pytest

import candidate_review
import livestream
import range_media


def test_review_only_prepares_shortlist_and_does_not_fetch_production(monkeypatch, tmp_path):
    source = object()
    source_data = {"id": "12345678901", "title": "Fixture gameplay", "height": 1080}
    class Fixture:
        url = "https://www.youtube.com/watch?v=12345678901"
        duration = 120
        summary = source_data
        info = {}
        def section(self, directory, ident, start, end, *, preview):
            assert preview and (ident, start, end) == (1, 25, 45)
            return source, 700

    monkeypatch.setattr(livestream, "inspect_source", lambda _url, **_kwargs: Fixture())
    monkeypatch.setattr(livestream, "fetch_replay", lambda *_: None)
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(livestream, "download_audio", lambda *_: audio)
    monkeypatch.setattr("transcribe_backends.media_seconds", lambda _p: 120)
    monkeypatch.setattr(livestream, "collect", lambda *a, **k: {"chat_status": "unavailable", "source": source_data})
    monkeypatch.setattr(livestream, "make_preview", lambda span, path, *_: path.write_bytes(b"preview"))
    monkeypatch.setattr(candidate_review, "assess_clip", lambda _path, clip, *_a, **_k: {
        **clip, "assessment": {"verdict": "supported", "ratings": {}, "evidence": "visible"},
    })
    plan = livestream.discover(
        Fixture.url, tmp_path, transcribe=lambda _p: {"segments": [{"text": "speech"}]},
        analyze=lambda *_a, **_k: {"shorts": [{"start": 25, "end": 45}]},
        load_transcript=lambda *_: None, save_transcript=lambda *_: None,
        require_speech=lambda *_: True, output_format="vertical", framing_method="gameplay")
    result = candidate_review.public_result(plan)
    assert result["source_duration"] == 120
    assert result["performance"]["preview_transfer_bytes"] == 700
    assert result["candidates"][0]["preview"] is True
    assert not list(tmp_path.rglob("*source-*.mkv"))


def test_audio_scan_and_first_preview_proceed_with_a_slow_replay(monkeypatch, tmp_path):
    import hype_engine

    started, cancelled = Event(), Event()
    source = SimpleNamespace(url="https://www.youtube.com/watch?v=12345678901", duration=120,
                             summary={"id": "12345678901", "height": 480}, info={},
                             section=lambda *_args, **_kwargs: (object(), 1))
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"fixture audio")

    def slow_replay(_source, _directory, stop):
        started.set()
        assert stop.wait(4)
        cancelled.set()

    def scan_audio(_path):
        assert started.wait(2) and not cancelled.is_set()
        return None

    monkeypatch.setattr(livestream, "inspect_source", lambda *_args, **_kwargs: source)
    monkeypatch.setattr(livestream, "fetch_replay", slow_replay)
    monkeypatch.setattr(livestream, "download_audio", lambda *_: audio)
    monkeypatch.setattr("transcribe_backends.media_seconds", lambda _: 120)
    monkeypatch.setattr(hype_engine, "voice_features", scan_audio)
    monkeypatch.setattr(hype_engine, "windows", lambda *_args, **_kwargs: [
        {"start": 30, "end": 60, "hype": 0.8, "peak": 45, "area": 1}])
    monkeypatch.setattr(livestream, "copy_preview", lambda *_: None)
    monkeypatch.setattr(livestream, "make_preview", lambda _span, destination, *_: destination.write_bytes(b"preview"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("HYPE_ENGINE", "1")

    plan = livestream.discover(source.url, tmp_path, transcribe=None, analyze=None,
                               load_transcript=None, save_transcript=None, require_speech=None,
                               output_format="vertical", framing_method="center",
                               transcribe_ranges=lambda *_: {"segments": [], "coverage": [[30, 60]]})

    assert cancelled.is_set()
    assert plan["shorts"][0]["start"] == 30
    assert livestream.first_preview_file(tmp_path).read_bytes() == b"preview"


@pytest.mark.parametrize("use_hype", [False, True])
def test_playable_candidate_is_available_while_another_preview_is_blocked(tmp_path, monkeypatch, use_hype):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    job_id = str(uuid.uuid4())
    output = tmp_path / job_id
    folder = livestream.workspace(output)
    url = "https://www.youtube.com/watch?v=12345678901"
    metadata = {"id": "12345678901", "title": "Long gameplay fixture", "height": 1080}
    blocked, proceed, published, release = Event(), Event(), Event(), Event()
    candidates = [
        {"start": 100, "end": 140, "peak": 120, "hype": 0.9, "area": 8, "signals": {}},
        {"start": 10000, "end": 10040, "peak": 10020, "hype": 0.8, "area": 7, "signals": {}},
    ]
    transcript = {"language": "en", "segments": [], "coverage": [[10000, 10015]]}

    def section(_directory, slot, start, _end, *, preview):
        assert preview
        if slot == 1:
            blocked.set()
            assert release.wait(5)
            raise range_media.RangeUnavailable("slow failed download")
        assert proceed.wait(5)
        return f"video at {start}".encode(), 700

    def publisher(*args):
        publish = real_publisher(*args)

        def announce(slot, clip, words):
            publish(slot, clip, words)
            published.set()

        return announce

    audio = folder / "audio.m4a"
    audio.write_bytes(b"audio")
    real_publisher = livestream._first_preview_publisher
    monkeypatch.setattr(livestream, "_first_preview_publisher", publisher)
    monkeypatch.setattr(livestream, "inspect_source", lambda *_a, **_k: SimpleNamespace(
        url=url, duration=10800, summary=metadata, info={}, section=section))
    monkeypatch.setattr(livestream, "download_audio", lambda *_: audio)
    monkeypatch.setattr(livestream, "fetch_replay", lambda *_: None)
    monkeypatch.setattr(livestream, "collect", lambda *_a, **_k: {"chat_status": "unavailable", "source": metadata})
    monkeypatch.setattr(livestream, "copy_preview", lambda *_: None)
    monkeypatch.setattr(livestream, "make_preview", lambda media, path, *_: path.write_bytes(media))
    monkeypatch.setattr("transcribe_backends.media_seconds", lambda _: 10800)
    monkeypatch.setattr("hype_engine.scan", lambda *_a, **_k: _fake_scan(candidates))
    monkeypatch.setenv("HYPE_ENGINE", "1" if use_hype else "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    cmd = ["python", "-u", "main.py", "-u", url, "-o", str(output), "--review-candidates", "--audio-first"]
    job = {"cmd": cmd, "status": "processing", "logs": app._TimedLog()}
    monkeypatch.setattr(app, "jobs", {job_id: job})
    monkeypatch.setattr(app, "job_queue", asyncio.PriorityQueue())
    monkeypatch.setattr(app, "_queue_changed", lambda: None)
    app._write_resume_manifest(job_id, cmd, 2, None, None, False,
                               generation_options={"AUTO_CAPTIONS": "1", "CLIP_EXPORT_RESOLUTION": "source"})
    original_manifest = app._read_manifest(job_id)

    async def observe():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            endpoint = f"/api/jobs/{job_id}/first-preview"
            approve = f"/api/jobs/{job_id}/render-first-preview"
            assert (await client.get(endpoint)).status_code == 404
            assert (await client.post(approve)).status_code == 409
            proceed.set()
            assert await asyncio.to_thread(blocked.wait, 3) and await asyncio.to_thread(published.wait, 3)
            status = (await client.get(f"/api/status/{job_id}")).json()
            assert status["status"] == "processing" and status["first_preview"]["start"] == 10000
            assert status["first_preview"]["can_export"] is True
            assert candidate_review.read(output) is None
            response = await client.get(endpoint, headers={"Range": "bytes=0-4"})
            assert (response.status_code, response.content) == (206, b"video")
            # Resume can rewrite a shortlist slot, but the early URL stays on its original playable range.
            replacement = folder / "replacement.mp4"
            replacement.write_bytes(b"later slot")
            replacement.replace(livestream.preview_file(output, 2))
            assert (await client.get(endpoint)).content == b"video at 10000"

            first, repeated = await asyncio.gather(
                client.post(approve, headers={"X-Gemini-Key": "test-byok"}), client.post(approve))
            assert first.status_code == repeated.status_code == 202, (first.text, repeated.text)
            export_id = first.json()["job_id"]
            assert first.json() == repeated.json() == {"job_id": export_id, "status": "queued"}
            assert app.job_queue.qsize() == 1
            assert app.jobs[export_id]["env"]["AUTO_CAPTIONS"] == "1"
            manifest = app._read_manifest(export_id)
            assert "test-byok" not in str(manifest)
            assert manifest["cmd"][-2:] == ["--render-candidates", "1"]
            assert manifest["cmd"][manifest["cmd"].index("-o") + 1] == str(tmp_path / export_id)
            assert manifest["generation_options"]["CLIP_EXPORT_RESOLUTION"] == "source"
            assert app._read_manifest(job_id) == original_manifest
            export = candidate_review.read(tmp_path / export_id)
            assert export["deferred"]["id"] == "12345678901"
            assert export["transcript"]["coverage"] == [[10000, 10015]]
            assert [(c["start"], c["end"], c["preview_slot"]) for c in export["shorts"]] == [(10000, 10040, 1)]
            assert (tmp_path / export_id / ".highlight" / "audio.m4a").samefile(audio)
            assert job["status"] == "processing" and candidate_review.read(output) is None

            job["status"] = "paused"
            paused = (await client.get(f"/api/status/{job_id}")).json()
            assert paused["first_preview"] == status["first_preview"] and paused["first_export_id"] == export_id
            return export_id

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            livestream.discover, url, output, transcribe=lambda _: transcript,
            analyze=lambda *_a, **_k: {"shorts": candidates}, load_transcript=lambda *_: None,
            save_transcript=lambda *_: None, require_speech=lambda *_: True, output_format="vertical",
            framing_method="gameplay", transcribe_ranges=lambda *_: transcript)
        try:
            export_id = asyncio.run(observe())
        finally:
            proceed.set()
            release.set()
        plan = future.result(timeout=10)

    assert [clip["preview_slot"] for clip in plan["shorts"]] == [2]
    assert plan["performance"]["first_preview_seconds"] <= plan["performance"]["wall_seconds"]
    app._finish_job(job_id, 0, str(output))
    assert job["status"] == "review"
    assert app._discovery_preview_status(job_id, "review", False)["first_export_id"] == export_id

    # A failed render can leave video and draft metadata on disk before validation.
    app.job_queue.get_nowait()
    app.job_queue.task_done()
    app.jobs.pop(export_id)
    app._clear_resume_manifest(export_id)
    export_dir = tmp_path / export_id
    (export_dir / "fixture_clip_1.mp4").write_bytes(b"unvalidated media")
    metadata = export_dir / "fixture_metadata.json"
    clip = {"start": 10000, "end": 10040, "video_url": f"/videos/{export_id}/fixture_clip_1.mp4"}
    metadata.write_text(json.dumps({"shorts": [clip]}))
    app._recover_jobs_from_disk()
    assert app._job_view_from_disk(export_id)["status"] == "failed"
    metadata.write_text(json.dumps({"shorts": [{**clip, "quality": {"valid": True}}]}))
    assert app._job_view_from_disk(export_id)["status"] == "completed"
    metadata.write_text(json.dumps({"shorts": [clip]}))

    async def retry():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            again = await client.post(f"/api/jobs/{job_id}/render-first-preview")
            assert again.status_code == 202 and again.json()["job_id"] == export_id
            assert app.job_queue.qsize() == 1 and job["status"] == "review"
            assert not metadata.exists()

    asyncio.run(retry())


def test_staged_preview_and_approval_are_keyed_by_candidate_not_file_path(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    job_id = str(uuid.uuid4())
    output = tmp_path / job_id
    folder = livestream.workspace(output)
    url = "https://www.youtube.com/watch?v=12345678901"
    cmd = ["python", "-u", "main.py", "-u", url, "-o", str(output),
           "--review-candidates", "--audio-first"]
    (folder / "preview-3.mp4").write_bytes(b"private preview")
    (folder / "totally-different.mp4").write_bytes(b"wrong preview")
    candidate_review.write(output, {"source_video": ".audio-first", "source_duration": 120,
                                    "deferred": {"id": "12345678901"}, "shorts": [
        {"start": 10, "end": 25, "preview_slot": 2},
        {"start": 41, "end": 65, "preview_slot": 3},
    ]})
    app._write_resume_manifest(job_id, cmd, 2, None, None, False)
    app.jobs[job_id] = {"cmd": cmd, "logs": app._TimedLog()}
    app._finish_job(job_id, 0, str(output))
    app.jobs.pop(job_id)
    monkeypatch.setattr(app, "_enqueue_job", lambda _job_id, _priority: None)

    async def call():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            base = f"/api/jobs/{job_id}"
            status = await client.get(f"/api/status/{job_id}")
            assert status.status_code == 200, status.text
            assert [(item["id"], item["preview"]) for item in status.json()["result"]["candidates"]] == [
                (1, False), (2, True),
            ]
            assert (await client.get(base + "/candidate-preview/1")).status_code == 404
            assert (await client.get(base + "/candidate-preview/3")).status_code == 404
            assert (await client.get(base + "/candidate-preview/2")).content == b"private preview"
            result = await client.post(base + "/render-candidates", json={"candidate_ids": [2]})
            assert result.status_code == 202, result.text

    try:
        asyncio.run(call())
        actual = app.jobs[job_id]["cmd"]
        assert actual[-2:] == ["--render-candidates", "2"]
        assert url in actual
        assert "--audio-first" not in actual
    finally:
        app.jobs.pop(job_id, None)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Needs FFmpeg")
@pytest.mark.parametrize("webm", [False, True])
def test_packet_range_preserves_original_clock_and_decoded_frame(tmp_path, webm):
    src = tmp_path / "source.mp4"
    dest = tmp_path / "range.mkv"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30",
        "-f", "lavfi", "-i", "sine=frequency=550", "-t", "24", "-g", "60",
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-c:a", "aac", str(src),
    ], check=True, timeout=20)
    tracks = [src]
    if webm:
        web_video, audio = tmp_path / "source.webm", tmp_path / "audio.m4a"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-an", "-c:v", "libvpx-vp9",
                        "-deadline", "realtime", "-cpu-used", "8", "-threads", "2", "-g", "60", str(web_video),
                        "-vn", "-c:a", "copy", str(audio)], check=True, timeout=25)
        tracks = [web_video, audio]
    blobs = {file.name: file.read_bytes() for file in tracks}

    class Response(BytesIO):
        status = 206

    def opener(url, requested):
        blob = blobs[url]
        start, end = requested[6:].split("-")
        start, end = int(start), int(end) if end else len(blob) - 1
        body = Response(blob[start:end + 1])
        body.headers = {"Content-Range": f"bytes {start}-{end}/{len(blob)}"}
        return body

    with range_media.byte_ranges(list(blobs), sum(map(len, blobs.values())) * 4, opener=opener) as (inputs, stats):
        range_media.copy_packets(inputs, dest, 17, 20, http=True, webm_video=webm)
        span = range_media.inspect(dest, 17, 20, height=180)
    assert 12 <= span.offset < 17
    assert 20 <= span.end < 22
    assert stats["bytes"] > 0

    def frame(path, when):
        return subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{when:.4f}", "-i", str(path),
            "-map", "0:v:0", "-frames:v", "1", "-f", "md5", "-",
        ], timeout=15)

    assert frame(tracks[0], 18.5) == frame(dest, span.local(18.5))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Needs FFmpeg")
@pytest.mark.parametrize("video_seconds,audio_seconds", [(2, 5), (5, 2)])
def test_packet_range_requires_audio_and_video_to_cover_its_end(tmp_path, video_seconds, audio_seconds):
    path = tmp_path / "uneven.mkv"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=24:d={video_seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={audio_seconds}",
        "-c:v", "libx264", "-threads", "1", "-c:a", "aac", str(path),
    ], check=True, timeout=20)
    assert 1.8 <= range_media.inspect(path, 0, 1.8).end < 2.2
    with pytest.raises(range_media.RangeUnavailable, match="timeline"):
        range_media.inspect(path, 0, 4)


def test_pause_and_resume_preserve_checkpoint_and_do_not_dispatch_twice(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    enqueued = []
    monkeypatch.setattr(app, "_enqueue_job", lambda *args: enqueued.append(args))
    job_id = str(uuid.uuid4())
    output = tmp_path / job_id
    output.mkdir()
    checkpoint = livestream.workspace(output) / "signals.json"
    checkpoint.write_text('{"chat_status":"unavailable"}')
    cmd = ["python", "-u", "main.py", "-u", "https://www.youtube.com/watch?v=12345678901",
           "-o", str(output), "--review-candidates", "--audio-first"]
    app._write_resume_manifest(job_id, cmd, 2, None, None, False)
    app.jobs[job_id] = {"status": "processing", "cmd": cmd, "logs": app._TimedLog(), "user_id": None}
    app._running_jobs.add(job_id)

    async def call():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://test") as client:
            base = f"/api/jobs/{job_id}"
            assert (await client.post(base + "/pause-discovery")).status_code == 202
            assert app.jobs[job_id].pop("pause_requested")
            assert app._pause_discovery(job_id, app.jobs[job_id])
            app._running_jobs.discard(job_id)
            app.jobs.pop(job_id)
            status = (await client.get(f"/api/status/{job_id}")).json()
            assert status["status"] == "paused"
            assert (await client.post(base + "/resume-discovery")).status_code == 202
            assert (await client.post(base + "/resume-discovery")).status_code == 409

    try:
        asyncio.run(call())
        assert enqueued == [(job_id, 2)]
        assert checkpoint.exists()
        assert app.jobs[job_id]["cmd"] == cmd
    finally:
        app._running_jobs.discard(job_id)
        app.jobs.pop(job_id, None)


def test_a_typo_in_the_chat_settings_does_not_crash_discovery(tmp_path, monkeypatch):
    import livestream
    monkeypatch.setenv("HIGHLIGHT_CHAT_WINDOW", "ten")
    monkeypatch.setenv("HIGHLIGHT_CHAT_DELAY", "")
    monkeypatch.setenv("HIGHLIGHT_CHAT_OFFSET", "nan")
    seen = {}
    monkeypatch.setattr(livestream.highlight_signals, "chat_evidence",
                        lambda path, duration, **kw: seen.update(kw) or {"chat_status": "unavailable", "chat": []})
    result = livestream.collect(tmp_path, None, 600.0, None, audio=False)
    assert result["chat_status"] == "unavailable"
    assert (seen["window"], seen["reaction_delay"], seen["offset"]) == (10, 7.0, 0.0)


def test_chat_settings_stay_clamped(tmp_path, monkeypatch):
    import livestream
    monkeypatch.setenv("HIGHLIGHT_CHAT_WINDOW", "500")
    monkeypatch.setenv("HIGHLIGHT_CHAT_DELAY", "-4")
    monkeypatch.setenv("HIGHLIGHT_CHAT_OFFSET", "12.5")
    seen = {}
    monkeypatch.setattr(livestream.highlight_signals, "chat_evidence",
                        lambda path, duration, **kw: seen.update(kw) or {"chat_status": "unavailable", "chat": []})
    livestream.collect(tmp_path, None, 600.0, None, start=2.5, audio=False)
    assert (seen["window"], seen["reaction_delay"], seen["offset"]) == (30, 0.0, 10.0)


def _fake_scan(candidates):
    return {"candidates": candidates, "lag": 6.0, "lag_confidence": 0.3, "chat_status": "available",
            "voice": True, "markers": {"voice": [{"kind": "voice", "time": 120, "start": 118, "end": 124}]},
            "curve": {"step": 5, "values": [0.1, 0.9]}}


def test_hype_review_runs_the_stages_in_order(tmp_path, monkeypatch):
    import hype_engine
    import hype_judge
    import livestream
    monkeypatch.setenv("CLIP_MIN_SECONDS", "30")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "60")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cands = [{"start": 100.0, "end": 140.0, "peak": 120, "hype": 0.9, "area": 9, "signals": {}},
             {"start": 400.0, "end": 430.0, "peak": 420, "hype": 0.6, "area": 5, "signals": {}}]
    monkeypatch.setattr(hype_engine, "scan", lambda *a, **k: _fake_scan(cands))
    asked = []
    transcript = {"language": "en", "segments": [], "coverage": [[92, 148], [392, 438]]}
    out = livestream.hype_review(
        tmp_path, "audio.m4a", 3600.0, None,
        transcribe_ranges=lambda media, ranges: asked.append(ranges) or transcript,
        proxy=lambda i, c: None, gameplay=True)
    assert asked == [[(100.0, 140.0), (400.0, 430.0)]]
    assert [s["start"] for s in out["shorts"]] == [100.0, 400.0]      # no key: ranked by hype
    assert out["transcript"] is transcript
    assert out["signals"]["engine"] == "hype" and out["signals"]["chat_lag"] == 6.0
    assert out["signals"]["voice"][0]["time"] == 120
    assert (tmp_path / ".highlight" / "signals.json").is_file()


def test_early_preview_uses_transcribed_window_before_full_review_and_reuses_it(tmp_path, monkeypatch):
    from threading import Event

    import candidate_review
    import hype_engine
    import livestream

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("CLIP_TARGET_MAX", "3")
    monkeypatch.setenv("LEARNING", "0")
    candidates = [{"start": a, "end": a + 30, "peak": a + 18, "hype": score, "signals": {}}
                  for a, score in ((400, .91), (100, .82), (230, .65))]
    monkeypatch.setattr(hype_engine, "scan", lambda *_a, **_k: _fake_scan(candidates))
    partial = {"language": "en", "segments": [], "coverage": [[392, 438]]}
    full = {"language": "en", "segments": [], "coverage": [[92, 138], [222, 268], [392, 438]]}
    calls, publications = [], []
    ready = Event()

    def stream(_media, windows, *, priority, on_piece):
        assert windows == priority == [(400, 430), (100, 130), (230, 260)]
        on_piece(392, 438, partial)
        assert ready.wait(2), "the preview waited for full transcription"
        return full

    def proxy(slot, candidate):
        calls.append((slot, candidate["start"]))
        return True

    def publish(slot, clip, transcript):
        publications.append((slot, clip["start"], transcript))
        ready.set()

    result = livestream.hype_review(tmp_path, "audio.m4a", 600, proxy=proxy, gameplay=False, need_proxy=True,
        transcribe_ranges=lambda *_: full, stream_transcript=stream, on_ready=publish)
    assert publications[0] == (candidate_review.MAX_REVIEW_CLIPS, 400, partial)
    assert sorted(start for _, start in calls) == [100, 230, 400]
    assert len({slot for slot, _ in calls}) == 3
    assert [item["start"] for item in result["shorts"]] == [400, 100, 230]
    assert result["transcript"] is full


def test_gameplay_evidence_reranks_a_staged_preview_after_first_playback(tmp_path, monkeypatch):
    import gameplay_signals
    import hype_engine
    import hype_judge

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("HIGHLIGHT_GAMEPLAY_EVIDENCE", "1")
    monkeypatch.setenv("CLIP_TARGET_MAX", "3")
    monkeypatch.setenv("LEARNING", "0")
    seen = []
    candidates = [{"start": 100 * i, "end": 100 * i + 30, "peak": 100 * i + 20, "signals": {},
                   "hype": score} for i, score in enumerate((0.84, 0.78, 0.72, 0.60), 1)]
    monkeypatch.setattr(hype_engine, "scan", lambda *_a, **_k: {
        **_fake_scan(candidates), "gameplay_chat": [{"time": 420, "participants": 4}],
    })

    def scan_preview(path, start, _end, origin, chat, _deadline):
        assert seen and path.is_file()
        assert start == origin
        if start != 400:
            return True, None
        return True, gameplay_signals.corroborate([(20, 0.5)], [], start, start + 30, chat)

    def proxy(slot, _window):
        livestream.preview_file(tmp_path, slot).write_bytes(b"playable fixture")
        return hype_judge.StagedPreview(None)

    monkeypatch.setattr(gameplay_signals, "scan_preview", scan_preview)
    result = livestream.hype_review(
        tmp_path, "audio.mp4", 600, metadata={"title": "Grand Theft Auto VI gameplay"},
        transcribe_ranges=lambda *_: {"segments": []}, proxy=proxy, gameplay=True, need_proxy=True,
        on_ready=lambda slot, _clip, _words: seen.append(slot))
    assert len(seen) == 4
    assert result["shorts"][0]["start"] == 400
    assert result["shorts"][0]["assessment"]["verdict"] == "review"
    assert result["signals"]["gameplay_scan"]["windows"] == 4
    assert result["signals"]["gameplay"][0]["time"] == 420


def test_hype_review_falls_back_when_nothing_stands_out(tmp_path, monkeypatch):
    import hype_engine
    import livestream
    monkeypatch.setattr(hype_engine, "scan", lambda *a, **k: _fake_scan([]))
    assert livestream.hype_review(tmp_path, "a.m4a", 600.0, None, transcribe_ranges=None,
                                  proxy=None, gameplay=False) is None


def test_staged_candidate_keeps_playable_preview_when_the_judge_copy_fails(tmp_path, monkeypatch):
    import hype_judge

    monkeypatch.setenv("GEMINI_API_KEY", "fixture")
    livestream.workspace(tmp_path)
    source = SimpleNamespace(section=lambda *_args, **_kwargs: (object(), 700))
    transfers = []
    proxy = livestream._staged_proxy(source, tmp_path, transfers)
    monkeypatch.setattr(livestream, "copy_preview", lambda *_: None)
    monkeypatch.setattr(livestream, "make_preview", lambda _span, dest, *_: dest.write_bytes(b"preview"))

    def fail_encode(*_args, **_kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(hype_judge, "judge_proxy", fail_encode)
    monkeypatch.setattr(hype_judge, "judge", lambda *_a, **_k: pytest.fail("No judge copy to submit"))
    candidate = {"start": 30, "end": 60, "hype": 0.8}
    shorts, costs = hype_judge.review([candidate], {"segments": []}, 120, proxy=proxy,
                                    cache_dir=str(tmp_path), gameplay=False, min_secs=30, max_secs=60,
                                    api_key="fixture", need_proxy=True)

    assert len(shorts) == 1 and shorts[0]["hype_slot"] == 1
    assert shorts[0]["assessment"]["verdict"] == "review" and costs == []
    assert livestream.preview_file(tmp_path, 1).read_bytes() == b"preview"
    assert transfers == [700]


def test_preview_request_refreshes_expired_source_links_once(tmp_path, monkeypatch):
    import range_media

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    source_url = "https://www.youtube.com/watch?v=12345678901"
    summary = {"id": "12345678901", "video_format": "137", "audio_format": "140"}
    refreshed = []

    def stale(*args, **kwargs):
        raise range_media.RangeUnavailable("preview source is unavailable")

    def inspect(url, *, previous):
        refreshed.append((url, previous))
        return SimpleNamespace(kind="youtube", section=lambda *_args, **_kwargs: (None, 300))

    monkeypatch.setattr(livestream, "inspect_source", inspect)
    monkeypatch.setattr(livestream, "copy_preview", lambda _, dest, start, end: start - 4)
    source = SimpleNamespace(kind="youtube", url=source_url, summary=summary, section=stale)
    transferred = []
    proxy = livestream._staged_proxy(source, tmp_path, transferred)
    assert proxy(1, {"start": 60, "end": 92}).origin == 56
    assert proxy(2, {"start": 120, "end": 155}).origin == 116
    assert transferred == [300, 300]
    assert refreshed == [(source_url, summary)]


@pytest.mark.parametrize("minimum,maximum", [(5, 10), (175, 180)])
def test_hype_review_honors_generation_count_and_duration_bounds(tmp_path, monkeypatch, minimum, maximum):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("CLIP_MIN_SECONDS", str(minimum))
    monkeypatch.setenv("CLIP_MAX_SECONDS", str(maximum))
    monkeypatch.setenv("CLIP_TARGET_MIN", "1")
    monkeypatch.setenv("CLIP_TARGET_MAX", "1")

    def scan(*_args, min_secs, max_secs, **_kwargs):
        assert (min_secs, max_secs) == (minimum, maximum)
        return _fake_scan([
            {"start": at, "end": at + min_secs + 1, "peak": at + 2,
             "hype": score, "area": 3, "signals": {}}
            for at, score in ((10, 0.7), (220, 0.9))
        ])

    monkeypatch.setattr("hype_engine.scan", scan)
    result = livestream.hype_review(
        tmp_path, "audio.m4a", 500, transcribe_ranges=lambda *_: {"segments": []},
        proxy=None, gameplay=False)
    assert [(item["start"], item["end"]) for item in result["shorts"]] == [(220, 220 + minimum + 1)]


def test_small_clip_request_transcribes_fewer_windows(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("CLIP_TARGET_MAX", "3")
    monkeypatch.setenv("HYPE_TRANSCRIBE_CANDIDATES", "20")
    monkeypatch.setattr("hype_engine.scan", lambda *_a, **_kw: _fake_scan([
        {"start": i * 90, "end": i * 90 + 40, "peak": i * 90 + 20, "hype": 0.8, "area": 3, "signals": {}}
        for i in range(30)]))
    requested = []
    result = livestream.hype_review(tmp_path, "audio.m4a", 3000, proxy=None, gameplay=False,
                                    transcribe_ranges=lambda _, ranges: requested.extend(ranges) or {"segments": []})
    assert len(requested) == 10 and len(result["shorts"]) == 3


def test_replay_reach_reads_the_last_offset(tmp_path):
    import livestream
    path = tmp_path / "replay.live_chat.json.part"
    path.write_text('{"replayChatItemAction": {"videoOffsetTimeMsec": "1500"}}\n'
                    '{"replayChatItemAction": {"videoOffsetTimeMsec": "5785346"}}\n{"truncated')
    assert livestream._replay_reach(path) == pytest.approx(5785.346)
    assert livestream._replay_reach(tmp_path / "missing") == 0.0


def test_replay_limits_default_far_above_an_upload(monkeypatch):
    import chat_hype
    import livestream
    monkeypatch.delenv("HIGHLIGHT_REPLAY_MAX_MB", raising=False)
    monkeypatch.delenv("HIGHLIGHT_REPLAY_MINUTES", raising=False)
    size, seconds = livestream.replay_limits()
    assert size > 20 * chat_hype.MAX_UPLOAD_BYTES and seconds == 3600


@pytest.mark.parametrize("hours, transcribed, judged", [(1, 20, 12), (3, 25, 14), (6, 30, 15)])
def test_a_long_stream_gets_a_wider_search(tmp_path, monkeypatch, hours, transcribed, judged):
    """Past two hours more standout moments are transcribed and judged, so a
    long stream is not cut down to what a one-hour one gets."""
    import hype_engine
    import hype_judge
    import livestream
    for name in ("HYPE_TRANSCRIBE_CANDIDATES", "HYPE_JUDGE_CANDIDATES", "CLIP_TARGET_MAX",
                 "CLIP_TARGET_MIN", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LEARNING", "0")
    cands = [{"start": 100.0 + 110 * i, "end": 140.0 + 110 * i, "peak": 120 + 110 * i,
              "hype": 1 - i / 100, "area": 5, "signals": {}} for i in range(30)]
    monkeypatch.setattr(hype_engine, "scan", lambda *a, **k: _fake_scan(cands))
    asked, seen = [], []
    real_review = hype_judge.review
    monkeypatch.setattr(hype_judge, "review",
                        lambda judged_cands, *a, **k: seen.append(len(judged_cands)) or real_review(judged_cands, *a, **k))
    livestream.hype_review(
        tmp_path, "audio.m4a", hours * 3600.0, None,
        transcribe_ranges=lambda media, ranges: asked.append(ranges) or {"language": "en", "segments": []},
        proxy=lambda i, c: None, gameplay=True)
    assert len(asked[0]) == transcribed and seen == [judged]


def test_numpy_windows_from_the_scan_still_get_speech_recognition(tmp_path, monkeypatch):
    """The scan's windows are numpy numbers; the transcript-gap check tested
    the exact type, dropped every window, and a Twitch VOD without captions
    reached the judge and the alert filter with no speech at all."""
    import numpy as np

    import hype_engine
    import livestream
    import review_transcript
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LEARNING", "0")
    window = (np.float64(100.0), np.float64(140.0))
    assert review_transcript.missing(None, [window], 600.0) == [[100.0, 140.0]]
    assert review_transcript.merge_ranges([(True, 5.0)], 600.0) == []      # a bool is not a time
    cands = [{"start": np.float64(100.0), "end": np.float64(140.0), "peak": np.int64(120),
              "hype": np.float64(0.9), "area": 5, "signals": {}}]
    monkeypatch.setattr(hype_engine, "scan", lambda *a, **k: _fake_scan(cands))
    asked = []
    livestream.hype_review(tmp_path, "audio.m4a", 600.0, None,
                           transcribe_ranges=lambda media, ranges: asked.append(ranges)
                           or {"language": "en", "segments": []},
                           proxy=lambda i, c: None, gameplay=True)
    assert asked and len(asked[0]) == 1
