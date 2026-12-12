from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gameplay_scout
import gameplay_signals
import hype_engine
import hype_judge
import livestream
from obs_gameplay import GameEvent, GtaLiveDetector


def test_acoustic_scout_retains_the_source_clock_across_short_decode_blocks():
    rate = 4000
    t = np.arange(rate * 30, dtype="float32") / rate
    sound = 0.001 * np.sin(2 * np.pi * 95 * t)
    sound += (0.7 * np.sin(2 * np.pi * 140 * t)) * ((t >= 25.2) & (t < 25.5))
    scout = gameplay_scout.AudioScout(rate)
    for block in np.array_split(sound, 7):
        scout.feed(block)
    peak, = scout.peaks()
    assert 25.1 <= peak["time"] <= 25.5


def test_range_selection_skips_covered_audio_and_looks_back_from_the_cue():
    sound = [{"time": t, "strength": strength} for t, strength in (
        (55, 80), (2900, 29), (4200, 40), (4600, 31), (7000, 38), (9000, 32), (11050, 30))]
    chat = [{"time": 9002, "participants": 6}]
    ranges = gameplay_scout.select_ranges(sound, chat, [(50, 82), (6990, 7020)], [{"time": 4170}], 11400)
    times = [item["time"] for item in ranges]
    assert times[:2] == [9002, 4200]
    assert 2900 in times and 55 not in times and 7000 not in times and 9000 not in times
    assert len(ranges) <= gameplay_scout.PROBE_COUNT
    assert (ranges[0]["start"], ranges[0]["end"]) == (8993, 9005)


def _defeat_image(text):
    font = ImageFont.truetype(Path(gameplay_signals.__file__).with_name("fonts") / "Montserrat-ExtraBold.ttf", 100)
    x, y, right, bottom = font.getbbox(text)
    mask = Image.new("L", (right - x, bottom - y))
    ImageDraw.Draw(mask).text((-x, -y), text, font=font, fill=255)
    frame = Image.new("RGB", (384, 216), (103, 18, 31))
    frame.paste((235, 235, 235), (122, 87), mask.resize((140, 33), Image.Resampling.LANCZOS))
    return np.asarray(frame)[:, :, ::-1]


def test_defeat_detection_requires_the_correct_text_to_persist():
    defeat = _defeat_image("wasted")
    menu = _defeat_image("pause")
    point = gameplay_signals.defeat([menu, defeat, defeat, defeat, defeat], 120, 132, ())
    assert point["time"] == 120.25 and point["event"] == "defeat"
    assert gameplay_signals.defeat([menu] * 8, 120, 132, ()) is None
    assert gameplay_signals.defeat([menu, defeat, menu, defeat, menu], 120, 132, ()) is None


def test_live_defeat_requires_a_new_title_and_marks_it_only_once():
    detector = GtaLiveDetector(pursuits=False)
    title = _defeat_image("wasted")
    menu = _defeat_image("pause")
    frames = [title] * 8 + [menu] * 4 + [title] * 12
    events = [event for i, frame in enumerate(frames) if (event := detector.frame(frame, i / 4)) is not None]
    assert events == [GameEvent("defeat", 3)]


def test_video_probes_require_visible_evidence_and_count_failed_transfers(tmp_path, monkeypatch):
    ranges = [{"time": 55.5, "start": 46.5, "end": 58.5}, {"time": 105.0, "start": 96, "end": 108}]
    def fetch(path, start, end, *, bytes_limit, on_transfer):
        assert bytes_limit == gameplay_scout.PROBE_BYTES
        on_transfer(50 if start > 90 else 100)
        if start > 90:
            raise livestream.range_media.RangeUnavailable("test limit")
        return SimpleNamespace(path=path, offset=start - 3)

    monkeypatch.setattr(gameplay_scout, "scan_preview", lambda *_: (True, {"time": 47, "event": "defeat",
                                                                           "strength": 0.72}))
    points, stats = gameplay_scout.inspect_ranges(tmp_path, ranges, fetch, ())
    assert [p["time"] for p in points] == [47]
    assert stats["probe_bytes"] == 150 and stats["checked_ranges"] == 1
    assert list(tmp_path.iterdir()) == []


def test_review_can_offer_a_game_event_from_outside_every_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("HIGHLIGHT_GAMEPLAY_SCOUT", "1")
    monkeypatch.setenv("HIGHLIGHT_GAMEPLAY_EVIDENCE", "1")
    monkeypatch.setenv("CLIP_TARGET_MAX", "2")
    monkeypatch.setenv("CLIP_MIN_SECONDS", "30")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LEARNING", "0")
    reviews = [{"start": t, "end": t + 30, "peak": t + 18, "signals": {}, "hype": 0.94}
               for t in (60, 180)]
    calls = []
    published = []

    def scan(*_args, **kwargs):
        assert kwargs["scout"]
        return {"candidates": reviews, "lag": 7, "chat_status": "unavailable",
                "gameplay_audio": [{"time": 450, "strength": 42}], "markers": {"voice": []}, "curve": {}}

    def fetch(path, start, end, *, bytes_limit, on_transfer):
        assert published
        calls.append((bytes_limit, start, end))
        path.write_bytes(b"media")
        on_transfer(100)
        return SimpleNamespace(path=path, offset=start)

    def make_preview(span, dest, _start, _end, **_kwargs):
        dest.write_bytes(span.path.read_bytes())

    def inspect(path, start, end, _origin, _chat, _deadline):
        if not path.is_file() or not start <= 443 < end:
            return True, None
        return True, {"kind": "gameplay", "event": "defeat", "time": 443, "start": 442, "end": 444,
                      "strength": 0.72, "chatters": 0, "impact_db": 0}

    def ordinary_proxy(slot, _cand):
        livestream.preview_file(tmp_path, slot).write_bytes(b"preview")
        return hype_judge.StagedPreview(None)

    body = {"segments": [], "coverage": [[60, 90], [180, 210]]}
    monkeypatch.setattr(hype_engine, "scan", scan)
    monkeypatch.setattr(gameplay_signals, "scan_preview", inspect)
    monkeypatch.setattr(gameplay_scout, "scan_preview", inspect)
    monkeypatch.setattr(livestream, "make_preview", make_preview)
    result = livestream.hype_review(
        tmp_path, "audio.mp4", 600, gameplay=True, need_proxy=True,
        metadata={"title": "GTA VI chase"}, scout_range=fetch, transcribe_ranges=lambda *_: body,
        proxy=ordinary_proxy, on_ready=lambda n, _clip, _transcript: published.append(n))
    assert result["transcript"] is body
    assert [clip["start"] for clip in result["shorts"]] == [60, 425]
    assert result["shorts"][1]["hype_slot"] == 3
    assert (tmp_path / ".highlight" / "preview-3.mp4").read_bytes() == b"media"
    assert result["signals"]["gameplay_scout"]["drafted"] == 1
    assert calls == [(gameplay_scout.PROBE_BYTES, 441, 453), (gameplay_scout.PREVIEW_BYTES, 425, 455)]
