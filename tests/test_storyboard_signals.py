from io import BytesIO

import numpy as np
from PIL import Image

import hype_engine
import hype_judge
import storyboard_signals


def _images():
    first = np.zeros((18, 32), dtype="float32")
    first[:, :16] = 140
    second = 140 - first
    return first, second


def test_late_silent_picture_change_survives_discovery_but_a_flash_does_not(monkeypatch):
    first, second = _images()
    # One false flash, then a sustained shot near the end of a three-hour VOD.
    frames = [(i, first if i < 1000 and i != 992 else second) for i in range(980, 1008)]
    points = storyboard_signals.visual_points(frames, duration=10800, interval=10)
    assert [point["time"] for point in points] == [9995]
    monkeypatch.setattr(hype_engine, "voice_features", lambda _: None)
    result = hype_engine.scan("silent.m4a", 10800, min_secs=30, max_secs=30,
                              visual_scan=lambda: {"points": points})
    clip, = result["candidates"]
    assert clip["start"] <= 9995 < clip["end"]
    item = hype_judge.to_short(clip, None, {}, 10800, gameplay=True, min_secs=30, max_secs=30)
    assert item["assessment"]["verdict"] == "review"
    assert item["assessment"]["reasons"] == ["Unusual picture change"]


def test_missing_sheets_do_not_turn_a_coverage_gap_into_a_picture_change():
    first, second = _images()
    frames = [(i, first) for i in range(9)] + [(i, second) for i in range(10, 21)]
    assert not storyboard_signals.visual_points(frames, duration=300, interval=10)


def _format(url, fps=0.1):
    return {"protocol": "mhtml", "format_note": "storyboard", "width": 32, "height": 18, "rows": 2,
            "columns": 2, "fps": fps, "fragments": [{"url": url}]}


def test_scanner_picks_dense_allowed_tiles_and_counts_a_short_final_sheet(monkeypatch):
    url = "https://i.ytimg.com/sb/last.jpg"
    formats = [_format("https://i.ytimg.com/sb/coarse.jpg", fps=1 / 57),
               _format("https://i.ytimg.com.invalid/sb/fake.jpg"), _format(url)]
    payload = BytesIO()
    Image.new("RGB", (64, 18)).save(payload, "JPEG")
    data = payload.getvalue()
    fetched = []

    def read(requested, _deadline):
        fetched.append(requested)
        return data

    monkeypatch.setattr(storyboard_signals, "_sheet_bytes", read)
    result = storyboard_signals.scan(formats, "youtube", 20)
    assert fetched == [url]
    assert result["samples"] == 2 and result["status"] == "available"
    assert result["bytes"] == len(data)


def test_one_visual_lead_can_enter_review_without_displacing_supported_matches():
    lead = {"signals": {"visual": {"strength": 0.9}}}
    audio = [{"signals": {}} for _ in range(3)]
    assert hype_judge.with_visual_option(audio + [lead], 3) == audio[:2] + [lead]
    shorts = [{"hype": item, "assessment": {"verdict": "supported"}} for item in audio]
    visual = {"hype": lead, "assessment": {"verdict": "review"}}
    assert hype_judge.with_visual_option(shorts + [visual], 3, final=True) == shorts
