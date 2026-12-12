import numpy as np

import gameplay_signals as game
import hype_engine
from chat_hype import Message
from obs_gameplay import CapturePace, GameAudioMeter, GameEvent, GtaLiveDetector


def _pursuit_frames(*, pursuit=True, color=(23, 154, 248), full_screen=False, flash_frames=3):
    frames = np.full((25, 216, 384, 3), 50, dtype=np.uint8)
    if pursuit:
        for i, frame in enumerate(frames):
            frame[182:202, 12:54] = (50, 42, 115) if (i // 4) % 2 else (145, 75, 29)
    frames[12:12 + flash_frames, 85:124, 170:210] = color
    if full_screen:
        frames[13, 28:181, 88:350] = color
    return frames


def test_profile_requires_an_explicit_gta_vi_title():
    assert game.profile_for("Streaming GTA 6 (gone wrong)") == "gta_vi"
    assert game.profile_for("Grand Theft Auto VI gameplay") == "gta_vi"
    assert game.profile_for("GTA V replay") is None
    assert game.profile_for("GTA 60-second challenge") is None


def test_pursuit_flash_needs_a_local_bright_core():
    flashes = game._flashes(_pursuit_frames())
    assert [time for time, _ in flashes] == [3]
    assert not game._flashes(_pursuit_frames(pursuit=False))
    assert not game._flashes(_pursuit_frames(color=(70, 134, 193)))
    assert not game._flashes(_pursuit_frames(full_screen=True))
    assert not game._flashes(_pursuit_frames(flash_frames=1))


def test_live_pursuit_waits_for_lookahead_and_keeps_the_impact_clock():
    detector = GtaLiveDetector(pursuits=True)
    detections = [(i, cue) for i, frame in enumerate(_pursuit_frames())
                  if (cue := detector.frame(frame, 100 + i / 4)) is not None]
    assert detections == [(20, GameEvent("pursuit_impact", 103))]

    detector.reset()
    detections = [cue for i, frame in enumerate(_pursuit_frames())
                  if (cue := detector.frame(frame, 100 + i / 4 + (0.38 if i >= 17 else 0))) is not None]
    assert detections == [GameEvent("pursuit_impact", 103)]

    detector.reset()
    assert not any(detector.frame(frame, 200 + i / 4 + (1.0 if i >= 13 else 0))
                   for i, frame in enumerate(_pursuit_frames()))


def test_live_pursuit_checks_sustained_interior_light_before_saving_a_replay():
    edge = _pursuit_frames(flash_frames=0)
    edge[12:15, 28:63, 170:210] = (23, 154, 248)
    assert game._flashes(edge)
    for frames in (edge, _pursuit_frames(flash_frames=1)):
        detector = GtaLiveDetector(pursuits=True)
        assert not any(detector.frame(frame, i / 4) for i, frame in enumerate(frames))


def test_live_sampling_slows_when_obs_drops_frames_and_recovers_gradually():
    pacing = CapturePace()
    for total, skipped in ((100, 5), (160, 11), (220, 16)):
        pacing.observe({"renderTotalFrames": total, "renderSkippedFrames": skipped})
    assert pacing.interval == 0.375
    for total in (280, 340, 400, 460, 520):
        pacing.observe({"renderTotalFrames": total, "renderSkippedFrames": 16})
    assert pacing.interval == 0.25


def test_live_audio_corroborates_only_the_selected_input_near_the_visual_event():
    meter = GameAudioMeter("Game")
    for i in range(70):
        peak = 0.4 if i == 60 else 0.04
        meter.observe([{"inputName": "Game", "inputLevelsMul": [[0.02, peak, 0.5]]},
                       {"inputName": "Microphone", "inputLevelsMul": [[1.0, 1.0, 1.0]]}], i * 0.05)
    assert meter.rise(3) == 20.0
    assert meter.rise(2) == 0
    assert meter.rise(0.1) == 0


def test_pursuit_event_requires_a_nearby_independent_signal_on_the_source_clock():
    flashes = [(3.25, 0.52)]
    start = 10_000
    with_sound = game.corroborate(flashes, [(3.5, 9)], start, start + 30, [])
    assert with_sound["time"] == 10_003.25 and with_sound["impact_db"] == 9
    assert game.corroborate(flashes, [(4.25, 9)], start, start + 30, []) is None

    chat = [{"time": start + 4, "participants": 4}]
    with_chat = game.corroborate(flashes, [], start, start + 30, chat)
    assert with_chat["chatters"] == 4 and with_chat["impact_db"] == 0
    assert game.corroborate(flashes, [], start, start + 30, [{"time": 10_009, "participants": 4}]) is None


def test_audience_reaction_counts_distinct_identified_viewers_and_corrects_lag():
    replay = [Message(132 + i / 100, f"viewer-{i}", "KEKW") for i in range(4)]
    replay += [Message(120.25, "single", "KEKW")] * 40
    replay += [Message(145.1, "", token) for token in ("lol", "wow", "omg", "pog", "gg")]
    stats = hype_engine.chat_curve(replay, 200)
    assert hype_engine.reaction_points(stats, np.full(200, 4), lag=7) == [{"time": 125, "participants": 4}]


def test_one_viewer_cannot_spam_clip_requests_across_seconds():
    replay = [Message(8 + i / 5, "viewer-a", "!clip") for i in range(60)]
    replay += [Message(10, "viewer-b", "clip that"), Message(10, "viewer-c", "clip it")]
    requests = hype_engine.chat_curve(reversed(replay), 30)["clip_requests"]
    assert sum(requests) == 4
    assert [requests[i] for i in (8, 10, 16)] == [1, 2, 1]
