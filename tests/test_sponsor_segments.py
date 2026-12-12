"""SponsorBlock marks keep the clip picker off sponsor reads and plugs.

The module reads SponsorBlock through yt-dlp's networking; these tests cover
the answer parsing, the clock shift of a partial job, the window and clip
fitting, and get_viral_clips end to end with canned model answers.
"""
import hashlib
import json
import sys
import types

import pytest

import sponsor_segments as sb

VID = "dQw4w9WgXcQ"


def _answer(segments, video_id=VID):
    return [{"videoID": "someOtherId", "segments": [
                {"segment": [1, 50], "category": "sponsor", "videoDuration": 600}]},
            {"videoID": video_id, "segments": segments}]


def _seg(start, end, category="sponsor", duration=600, action="skip"):
    return {"segment": [start, end], "category": category, "videoDuration": duration,
            "actionType": action}


# --------------------------------------------------------------------------- #
# Request and answer
# --------------------------------------------------------------------------- #
def test_request_names_only_a_four_character_hash_prefix():
    url = sb.request_url(VID, ("sponsor", "intro"))
    prefix = hashlib.sha256(VID.encode()).hexdigest()[:4]
    assert url.startswith(f"{sb.DEFAULT_API}/api/skipSegments/{prefix}?")
    assert VID not in url
    assert "service=YouTube" in url


def test_only_this_video_and_wanted_categories_are_read():
    data = _answer([_seg(10, 40), _seg(100, 110, "filler"), _seg(200, 200, "poi_highlight", action="poi")])
    got = sb.parse_response(data, VID, 600)
    assert got == [{"start": 10.0, "end": 40.0, "category": "sponsor"},
                   {"start": 200.0, "end": 201.0, "category": "poi_highlight"}]


def test_segments_from_another_cut_of_the_video_are_dropped():
    data = _answer([_seg(10, 40, duration=900), _seg(60, 70, duration=600.5)])
    assert [s["start"] for s in sb.parse_response(data, VID, 600)] == [60.0]
    # Length unknown: nothing to compare against, everything stays.
    assert len(sb.parse_response(data, VID, None)) == 2


@pytest.mark.parametrize("bad", [None, {}, "x", [{"videoID": VID, "segments": [
    {"segment": [0, 0], "category": "sponsor"},
    {"segment": [30, 20], "category": "sponsor"},
    {"segment": ["a", 5], "category": "sponsor"},
    {"segment": [5], "category": "sponsor"},
    "junk"]}]])
def test_malformed_answers_read_as_nothing(bad):
    assert sb.parse_response(bad, VID, 600) == []


def test_categories_from_env_are_checked(monkeypatch):
    monkeypatch.setenv("SPONSORBLOCK_CATEGORIES", "sponsor, Filler ,nonsense,poi_highlight")
    assert sb.avoid_categories() == ("sponsor", "filler")
    monkeypatch.delenv("SPONSORBLOCK_CATEGORIES")
    assert sb.avoid_categories() == sb.DEFAULT_AVOID


# --------------------------------------------------------------------------- #
# Clock, windows, clips
# --------------------------------------------------------------------------- #
def test_a_partial_job_sees_segments_on_its_own_clock():
    segs = [{"start": 50, "end": 80, "category": "sponsor"},
            {"start": 290, "end": 320, "category": "intro"},
            {"start": 900, "end": 950, "category": "outro"}]
    assert sb.shift(segs, 300, 400) == [{"start": 0.0, "end": 20.0, "category": "intro"}]


def test_coverage_counts_overlaps_once():
    segs = [{"start": 0, "end": 20, "category": "sponsor"}, {"start": 10, "end": 30, "category": "intro"}]
    assert sb.coverage(5, 25, segs) == 20


def test_mostly_marked_windows_are_not_scored():
    windows = [{"id": "a", "start": 0, "end": 90}, {"id": "b", "start": 90, "end": 180}]
    segs = [{"start": 0, "end": 70, "category": "sponsor"},
            {"start": 100, "end": 120, "category": "interaction"},
            {"start": 0, "end": 1, "category": "poi_highlight"}]
    assert [w["id"] for w in sb.windows_to_score(windows, segs)] == ["b"]


def test_a_clip_crossing_a_marked_edge_is_trimmed():
    segs = [{"start": 100, "end": 130, "category": "sponsor"}]
    head = sb.fit_clip({"start": 110, "end": 170}, segs, 15)
    assert (head["start"], head["end"], head["sponsorblock_trimmed"]) == (130, 170, True)
    tail = sb.fit_clip({"start": 60, "end": 115}, segs, 15)
    assert (tail["start"], tail["end"]) == (60, 100)


def test_a_clip_holding_a_marked_stretch_or_left_too_short_is_dropped():
    segs = [{"start": 100, "end": 130, "category": "sponsor"}]
    assert sb.fit_clip({"start": 90, "end": 150}, segs, 15) is None      # sponsor in the middle
    assert sb.fit_clip({"start": 120, "end": 140}, segs, 15) is None     # 10 s left
    assert sb.fit_clip({"start": 100, "end": 130}, segs, 15) is None     # all sponsor


def test_grazing_a_marked_stretch_and_highlights_keep_the_clip_as_is():
    segs = [{"start": 100, "end": 130, "category": "sponsor"},
            {"start": 50, "end": 51, "category": "poi_highlight"}]
    clip = {"start": 128.5, "end": 170}
    assert sb.fit_clip(clip, segs, 15) is clip
    clip = {"start": 40, "end": 80}
    assert sb.fit_clip(clip, segs, 15) is clip


# --------------------------------------------------------------------------- #
# Network: through yt-dlp, best effort
# --------------------------------------------------------------------------- #
class _Response:
    def __init__(self, body):
        self.body = body

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_yt_dlp(monkeypatch, behaviour):
    """A stand-in yt_dlp whose YoutubeDL.urlopen does ``behaviour(url)``."""
    seen = []

    class HTTPError(Exception):
        def __init__(self, status):
            self.status = status

    class YoutubeDL:
        def __init__(self, options):
            self.options = options

        def urlopen(self, url):
            seen.append(url)
            return behaviour(url, HTTPError)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    pkg = types.ModuleType("yt_dlp")
    pkg.YoutubeDL = YoutubeDL
    networking = types.ModuleType("yt_dlp.networking")
    exceptions = types.ModuleType("yt_dlp.networking.exceptions")
    exceptions.HTTPError = HTTPError
    monkeypatch.setitem(sys.modules, "yt_dlp", pkg)
    monkeypatch.setitem(sys.modules, "yt_dlp.networking", networking)
    monkeypatch.setitem(sys.modules, "yt_dlp.networking.exceptions", exceptions)
    return seen


def test_fetch_reads_the_bucket_through_yt_dlp(monkeypatch):
    body = json.dumps(_answer([_seg(10, 40)])).encode()
    seen = _fake_yt_dlp(monkeypatch, lambda url, err: _Response(body))
    assert sb.fetch(VID, 600) == [{"start": 10.0, "end": 40.0, "category": "sponsor"}]
    assert len(seen) == 1 and "/api/skipSegments/" in seen[0]


def test_nothing_marked_and_failures_are_empty(monkeypatch):
    def not_found(url, err):
        raise err(404)
    _fake_yt_dlp(monkeypatch, not_found)
    assert sb.fetch(VID, 600) == []

    def down(url, err):
        raise err(503)
    _fake_yt_dlp(monkeypatch, down)
    assert sb.fetch(VID, 600) == []

    _fake_yt_dlp(monkeypatch, lambda url, err: _Response(b"not json"))
    assert sb.fetch(VID, 600) == []

    _fake_yt_dlp(monkeypatch, lambda url, err: _Response(b"[" + b" " * sb._MAX_BYTES + b"]"))
    assert sb.fetch(VID, 600) == []


def test_job_lookup_only_for_youtube_and_when_on(monkeypatch):
    calls = []
    monkeypatch.setattr(sb, "fetch", lambda vid, duration=None: calls.append(vid) or [])
    assert sb.segments_for_job("https://www.twitch.tv/videos/123") == []
    assert sb.segments_for_job(None) == []
    monkeypatch.setenv("SPONSORBLOCK", "0")
    assert sb.segments_for_job(f"https://www.youtube.com/watch?v={VID}") == []
    assert calls == []
    monkeypatch.delenv("SPONSORBLOCK")
    sb.segments_for_job(f"https://youtu.be/{VID}")
    assert calls == [VID]


def test_job_lookup_shifts_a_partial_job(monkeypatch):
    monkeypatch.setattr(sb, "fetch", lambda vid, duration=None: [
        {"start": 400, "end": 430, "category": "sponsor"}])
    monkeypatch.setenv("MAX_SOURCE_MINUTES", "10")
    monkeypatch.setenv("SOURCE_START_SECONDS", "300")
    assert sb.segments_for_job(f"https://www.youtube.com/watch?v={VID}") == [
        {"start": 100.0, "end": 130.0, "category": "sponsor"}]


# --------------------------------------------------------------------------- #
# get_viral_clips end to end
# --------------------------------------------------------------------------- #
def _transcript(n_segments=40):
    segments = []
    for i in range(n_segments):
        start = i * 15.0
        segments.append({
            "start": start, "end": start + 15.0,
            "text": f"sentence number {i} with enough words to score",
            "words": [{"word": f"w{i}", "start": start, "end": start + 0.4}],
        })
    return {"language": "en", "segments": segments}


def _clip(start, window_id, length=30.0, score=80):
    return {
        "start": start, "end": start + length, "source_window_id": window_id,
        "predicted_score": score, "video_description_for_tiktok": "d",
        "video_description_for_instagram": "d",
        "video_title_for_youtube_short": "t", "viral_hook_text": "h", "why": "because",
    }


def _run(monkeypatch, detail_responses, avoid):
    main = pytest.importorskip("main")
    calls = []

    def fake_stage(client, model, prompt, schema):
        if schema is main.gemini_worker.ScoreResponse:
            payload = json.loads(prompt.split("WINDOWS_JSON:")[-1].split("Return only:")[0])
            calls.append(("score", payload, prompt))
            return {"windows": [{"id": w["id"], "start": 0, "end": 90, "score": 90 - n, "reason": "r"}
                                for n, w in enumerate(payload)]}, None
        windows = json.loads(prompt.split("CANDIDATE_WINDOWS_JSON:")[-1].split("Return only:")[0])
        calls.append(("detail", windows, prompt))
        return {"shorts": detail_responses.pop(0) if detail_responses else []}, None

    monkeypatch.setattr(main, "_run_gemini_stage", fake_stage)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main.genai, "Client", lambda api_key=None: object())
    out = main.get_viral_clips(_transcript(), 600.0, avoid_segments=avoid)
    return (out or {}).get("shorts", []), calls


def test_picker_skips_marked_windows_and_drops_a_sponsor_clip(monkeypatch):
    avoid = [{"start": 0, "end": 80, "category": "intro"},
             {"start": 250, "end": 280, "category": "sponsor"}]
    first = [_clip(255, "window_003"), _clip(300, "window_004"), _clip(400, "window_005")]
    clips, calls = _run(monkeypatch, [first, []], avoid)

    scored = [w for kind, ws, _ in calls if kind == "score" for w in ws]
    assert scored and all(w["start"] > 0 for w in scored), \
        "the window that is almost all intro was still scored"
    assert any(w.get("avoid") for w in scored)
    assert "Never place a clip on them" in calls[0][2]
    # 255-285 sits on the 250-280 sponsor read: trimming leaves 5 s, so it goes.
    starts = sorted(round(c["start"]) for c in clips)
    assert 255 not in starts
    assert {300, 400} <= set(starts)
    assert all(sb.coverage(c["start"], c["end"], avoid) <= sb.CLIP_MAX_OVERLAP for c in clips)


def test_without_marks_the_prompts_are_unchanged(monkeypatch):
    clips, calls = _run(monkeypatch, [[_clip(100, "window_002")], []], [])
    assert all("avoid" not in w for kind, ws, _ in calls for w in ws)
    assert all("Never place a clip on them" not in prompt for *_, prompt in calls)
