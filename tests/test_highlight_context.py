import shutil
import subprocess

import pytest

import highlight_context
import hype_engine
import hype_judge
import livestream
import range_media
import review_transcript


def test_story_context_can_rank_a_quiet_payoff_and_a_late_chapter(monkeypatch):
    monkeypatch.setattr(hype_engine, "voice_features", lambda *_: None)
    source = highlight_context.caption_transcript([
        {"start": 100, "dur": 2, "text": "Watch out, that rope is coming loose."},
        {"start": 106, "dur": 2, "text": "He almost fell."},
        {"start": 128, "dur": 2, "text": "He's up again. Oh my gosh."},
        {"start": 134, "dur": 2, "text": "He made it across."},
        {"start": 170, "dur": 2, "text": "Where is it? Maybe we found it?"},
    ], 10800, "en")
    chapters = highlight_context.chapters({"chapters": [
        {"start_time": 10, "title": "Introduction"},
        {"start_time": 10600, "title": "Main engine cutoff"},
    ]}, 10800)
    payoffs = highlight_context.speech_payoffs(source, 10800)
    assert [point["time"] for point in payoffs] == [128]
    found = hype_engine.scan("retained-audio", 10800, context_points=[*chapters, *payoffs])
    assert len(found["candidates"]) == 2
    for window, point in zip(sorted(found["candidates"], key=lambda item: item["start"]), [*payoffs, *chapters]):
        assert window["start"] <= point["time"] < window["end"]
        assert 30 <= window["end"] - window["start"] <= 60
        assert window["signals"][point["kind"]] == point
    assert found["candidates"][0]["start"] > 10000
    short = hype_engine.scan("retained-audio", 10800, min_secs=5, max_secs=10, context_points=payoffs)
    assert short["candidates"][0]["start"] < 128 < short["candidates"][0]["end"]


def test_chapter_marks_rank_decisive_actions_above_preparation():
    chapters = highlight_context.chapters({"chapters": [
        {"start_time": 120, "title": "Go for launch"},
        {"start_time": 250, "title": "Launch"},
        {"start_time": 380, "title": "Main engine cutoff"},
    ]}, 600)
    assert chapters[1]["strength"] == chapters[2]["strength"] > chapters[0]["strength"]


def test_source_captions_can_do_discovery_without_local_transcription(tmp_path, monkeypatch):
    monkeypatch.setattr(hype_engine, "voice_features", lambda *_: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    source = highlight_context.caption_transcript([
        {"start": 0, "dur": 2, "text": "Watch out, he almost fell!"},
        {"start": 4, "dur": 8, "text": "Stay close to the rope."},
        {"start": 16, "dur": 2, "text": "He's up again. Oh my gosh."},
        {"start": 22, "dur": 7, "text": "Everyone is across now."},
        {"start": 35, "dur": 4, "text": "Let's get to the other side."},
    ], 40, "en")

    def unexpected(*_args, **_kwargs):
        pytest.fail("A covered discovery window was sent to local speech recognition")

    result = livestream.hype_review(tmp_path, "retained-audio", 40, gameplay=False, proxy=None,
                                    transcribe_ranges=unexpected, source_captions=lambda: source)
    assert result["transcript"] is source and source["asr_coverage"] == []
    assert result["hype_timings"]["transcription_source"] == "source_captions"
    assert result["shorts"][0]["assessment"]["verdict"] == "review"
    assert "The transcript suggests a story payoff" in result["shorts"][0]["assessment"]["reasons"]


def test_discovery_transcribes_candidate_in_an_internal_caption_gap(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rows = [{"start": at, "dur": 24, "text": "Source caption"} for at in (*range(0, 301, 30), 580)]
    source = highlight_context.caption_transcript(rows, 600, "en")
    assert review_transcript.missing(source, [(0, 600)], 600) == [[324, 580]]
    assert review_transcript.missing({**source, "coverage": [[0, 600]]}, [(0, 600)], 600) == [[324, 580]]

    def scan(*_args, context_points, **_kwargs):
        context_points()
        return {"candidates": [{"start": start, "end": start + 30, "hype": score, "peak": start + 10,
                                "signals": {}} for start, score in ((30, .9), (390, .8))],
                "chat_status": "unavailable", "lag": 0, "markers": {"voice": []}, "curve": []}

    def transcribe(_media, windows):
        assert windows == [(390, 420)]
        return {"language": "en", "coverage": [[390, 420]],
                "segments": [{"start": 393, "end": 395, "text": "Recovered speech"}]}

    monkeypatch.setattr(hype_engine, "scan", scan)
    result = livestream.hype_review(tmp_path, "retained-audio", 600, gameplay=False, proxy=None,
                                    transcribe_ranges=transcribe, source_captions=lambda: source)
    assert result["hype_timings"]["transcription_source"] == "source_captions_and_asr"
    assert result["transcript"]["asr_coverage"] == [[390, 420]]
    assert "Recovered speech" in result["transcript"]["text"]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs FFmpeg")
def test_packet_copy_keeps_native_frames_and_source_clock(tmp_path):
    source = tmp_path / "preview.mkv"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=30",
                    "-f", "lavfi", "-i", "sine=sample_rate=48000", "-t", "6", "-c:v", "libx264",
                    "-threads", "2", "-c:a", "aac", "-output_ts_offset", "120", str(source)], check=True, timeout=30)
    span = range_media.inspect(source, 122, 125)
    preview = tmp_path / "preview.mp4"
    start, end = 122, 125
    origin = livestream.copy_preview(span, preview, start, end)
    assert origin == span.offset < start

    def frame_at(path, seconds):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(seconds), "-i", str(path),
                                        "-map", "0:v:0", "-frames:v", "1", "-f", "hash", "-"], timeout=15)

    for seconds in (122.1, 124.6):
        assert frame_at(preview, seconds - origin) == frame_at(source, span.local(seconds))
    window = {"start": start, "end": end, "peak": 124, "hype": .7, "signals": {}}
    evaluate = hype_judge.window_reviewer(200, proxy=lambda *_: hype_judge.StagedPreview(None, origin),
                                          cache_dir=tmp_path, gameplay=False, min_secs=3,
                                          max_secs=5, need_proxy=True)
    candidate, _ = evaluate(1, window, {"segments": []})
    assert (candidate["preview_origin"], candidate["preview_end"]) == (origin, end)
