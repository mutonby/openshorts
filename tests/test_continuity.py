"""One incident per clip: cuts and fades found, the check that sees every part,
the trim to the incident, and the finished-file row."""
import subprocess

import numpy as np
import pytest

import candidate_review as cr
import clip_qa
import gaming_moments as gm
import gemini_worker
import moment_bounds as mb


def answer(one_incident="yes", labels=(), event="", decision="keep", differences=""):
    return gemini_worker.GameplayCheck(
        decision=decision, evidence="visible", one_incident=one_incident, part_incidents=list(labels),
        event_incident=event, differences=differences, hook="clear", visual_action="clear", reaction="clear", clarity="clear",
        payoff="clear", source_captions=False)


def clip(start=100.0, end=125.0, payoff=103.0, cuts=(108.0,)):
    return {"start": start, "end": end, "cuts": list(cuts),
            "moment": {"payoff": payoff, "event": "rises with the bridge", "outcome": "falls"}}


def scene(seed, light=1.0):
    rng = np.random.default_rng(seed)
    return (np.kron(rng.integers(0, 255, (9, 16, 3)), np.ones((3, 3, 1))) * light).astype(np.uint8)


def test_a_fade_through_black_is_a_cut(monkeypatch):
    scene_detection = pytest.importorskip("scene_detection")
    monkeypatch.setattr(scene_detection, "_predict", lambda frames: (_ for _ in ()).throw(ImportError()))
    a, b = scene(1), scene(2)
    fade = [(a * (1 - k / 8)).astype(np.uint8) for k in range(8)] + [(b * (k / 8)).astype(np.uint8) for k in range(8)]
    frames = np.stack([a] * 30 + fade + [b] * 30)
    found = mb.cuts_in(frames)
    assert len(found) == 1 and abs(found[0] - 38) <= 2


def test_a_dark_scene_that_stays_the_same_is_not_a_fade(monkeypatch):
    scene_detection = pytest.importorskip("scene_detection")
    monkeypatch.setattr(scene_detection, "_predict", lambda frames: (_ for _ in ()).throw(ImportError()))
    a = scene(1)
    dip = [(a * 0.1).astype(np.uint8)] * 6  # lights out, then back on in the same place
    assert mb.cuts_in(np.stack([a] * 30 + dip + [a] * 30)) == []


def test_look_change():
    a = scene(1)
    assert mb.look_change(a, a) == 0
    assert mb.look_change(a, np.zeros_like(a)) > 0.9


def test_parts_between_the_cuts_inside():
    assert mb.parts(10, 20, [10.1, 14, 19.9, 25]) == [(10.0, 14.0), (14.0, 20.0)]
    assert mb.parts(10, 20, []) == [(10.0, 20.0)]


def test_choose_records_the_cuts_left_inside():
    found = [{"start": 100, "end": 125, "predicted_score": 80, "moment": {"payoff": 110}}]
    kept = gm.choose(found, limit=1, words=[], duration=1000, min_seconds=15, max_seconds=30,
                     cuts=lambda a, b: [108.0, 140.0], dropped={})
    assert kept[0]["cuts"] == [108.0]


def test_every_part_gets_a_labelled_still():
    stills = cr.moment_stills(clip(cuts=(108.0, 116.0)))
    parts = {part for _time, part in stills}
    assert parts == {1, 2, 3}
    assert all(100 <= time <= 125 for time, _ in stills)
    assert [time for time, _ in stills] == sorted(time for time, _ in stills)
    assert all((part == 1) == (time <= 108) for time, part in stills)


def test_one_incident_is_kept_as_it_is():
    record = cr.continuity(clip(), answer("yes", "AA", "A"), [])
    assert record == {"parts": 2, "verdict": "one_incident"}


def test_two_incidents_are_trimmed_to_the_one_with_the_event():
    # The bridge in part 2; the model's payoff landed in part 1 (the other streamer).
    stills = [(102.0, 1), (103.4, 1), (116.0, 2), (121.0, 2)]
    record = cr.continuity(clip(start=100, end=125, payoff=103, cuts=(105.0,)),
                           answer("no", "AB", "b", differences="night vs day"), stills, limits=(15, 30))
    assert record["verdict"] == "corrected" and record["kept_parts"] == [2]
    assert record["bounds"] == [105.08, 125.0] and record["payoff"] == 121.0
    assert record["differences"] == "night vs day"


def test_a_trim_too_short_for_the_band_drops_the_clip():
    record = cr.continuity(clip(cuts=(115.0,)), answer("no", "AB", "A"), [(110, 1)], limits=(15, 30))
    assert record["verdict"] == "mixed"


def test_mixed_with_no_cut_to_trim_at_is_dropped():
    assert cr.continuity(clip(cuts=()), answer("no", "A", "A"), [], limits=(15, 30))["verdict"] == "mixed"
    assert cr.continuity(clip(), answer("no", "AB", ""), [], limits=(15, 30))["verdict"] == "mixed"
    assert cr.continuity(clip(), answer("no", "ABC", "C"), [], limits=(15, 30))["verdict"] == "mixed"


def test_no_with_the_event_in_every_part_is_mixed():
    # Seen on the test compilation: two streamers' drawbridge fails, "no", and
    # the event marked in every part. Keeping the clip whole would pass it.
    record = cr.continuity(clip(cuts=(108.0, 116.0)), answer("no", "AAA", "A"), [], limits=(15, 30))
    assert record["verdict"] == "mixed"


def test_letters_per_still_are_read_per_part():
    # Seen live: seven letters for seven stills of five parts.
    stills = [(98.4, 1), (100.3, 2), (101.2, 2), (102.2, 2), (106.7, 3), (110.5, 4), (113.8, 5)]
    shot = clip(start=96.9, end=125.0, payoff=112.0, cuts=(99.9, 104.5, 109.0, 112.0))
    record = cr.continuity(shot, answer("no", "AAAABBB", "B"), stills, limits=(15, 30))
    assert record["verdict"] == "corrected" and record["kept_parts"] == [3, 4, 5]
    assert record["bounds"] == [104.58, 125.0]
    torn = [(98.4, 1), (100.3, 2), (101.2, 2), (106.7, 3), (110.5, 4), (113.8, 5)]  # part 2 is A and B
    record = cr.continuity(shot, answer("no", "ABABBB", "A"), torn, limits=(1, 30))
    assert record["verdict"] == "corrected" and record["kept_parts"] == [1]  # never the torn part 2


def test_unsure_and_unchecked_are_not_rejections():
    assert cr.continuity(clip(), answer("uncertain"), [])["verdict"] == "uncertain"
    assert cr.continuity(clip(), None, None)["verdict"] == "unchecked"


def test_assess_replaces_a_mixed_moment_with_the_next(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("CLIP_MIN_SECONDS", "15")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "30")
    import hook_grounding
    monkeypatch.setattr(hook_grounding, "frames_at", lambda video, times, width=None: [b"x"] * len(times))
    verdicts = {100.0: answer("no", "AB", "", differences="two players"), 300.0: answer("yes", "A", "A")}
    monkeypatch.setattr(cr, "_moment_check", lambda video, c, *a: (verdicts[c["start"]], cr.moment_stills(c)))
    first = {**clip(cuts=(112.0,)), "predicted_score": 90}
    second = {**clip(start=300.0, end=320.0, payoff=310.0, cuts=()), "predicted_score": 70}
    kept = cr.assess("v.mp4", [first, second], None, 1000, gameplay=True, manual_review=False, limit=1)
    assert [c["start"] for c in kept] == [300.0]
    assert first["assessment"]["reason"] == "mixed" and kept[0]["continuity"]["verdict"] == "one_incident"


def test_a_corrected_moment_moves_its_bounds_and_payoff(monkeypatch):
    monkeypatch.setenv("CLIP_MIN_SECONDS", "15")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "30")
    stills = [(102.0, 1), (116.0, 2), (121.0, 2)]
    seen = []

    def check(video, c, *a):
        seen.append((c["start"], c["end"]))
        return (answer("no", "AB", "B", differences="night vs day") if len(seen) == 1 else answer("yes", "A", "A")), stills

    monkeypatch.setattr(cr, "_moment_check", check)
    out = cr.assess_clip("v.mp4", clip(cuts=(105.0,)), None, "key", gameplay=True)
    assert seen == [(100.0, 125.0), (105.08, 125.0)]  # the trimmed clip is looked at again
    assert (out["start"], out["end"], out["moment"]["payoff"]) == (105.08, 125.0, 121.0)
    assert out["cuts"] == [] and out["continuity"]["verdict"] == "corrected" and out["continuity"]["rechecked"]
    assert "bounds" not in out["continuity"] and out["assessment"]["verdict"] == "supported"


@pytest.mark.parametrize("second", [answer("no", "AB", "A"), answer("uncertain", "A", "A"), None])
def test_a_trim_that_does_not_hold_up_drops_the_clip(monkeypatch, second):
    monkeypatch.setenv("CLIP_MIN_SECONDS", "15")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "30")
    stills = [(102.0, 1), (116.0, 2), (121.0, 2)]
    answers = iter([answer("no", "AB", "B"), second])
    monkeypatch.setattr(cr, "_moment_check", lambda *a: (next(answers), stills))
    original = clip(cuts=(105.0,))
    out = cr.assess_clip("v.mp4", original, None, "key", gameplay=True)
    assert out["continuity"]["verdict"] == "mixed" and out["assessment"]["reason"] == "mixed"
    assert (out["start"], out["end"]) == (original["start"], original["end"])


def test_mixed_moments_are_named_in_the_report():
    report = gm.report(3, 2, 6, {"mixed": 1}, 15, 30)
    assert "joined two different incidents" in report["message"]


ffmpeg = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
                            reason="ffmpeg is needed")


def two_scenes(path, seconds=8):
    """Night-ish blue for half the clip, then a bright orange scene: a hard cut at 4 s."""
    half = seconds / 2
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc2=s=270x480:r=30:d={half},hue=h=200:s=2,eq=brightness=-0.3",
                    "-f", "lavfi", "-i", f"mandelbrot=s=270x480:r=30,trim=duration={half}",
                    "-filter_complex", "[0][1]concat=n=2:v=1[v]", "-map", "[v]",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(path)], check=True)
    return path


@ffmpeg
def test_finished_file_with_an_unchecked_scene_change_is_not_passed(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    path = two_scenes(tmp_path / "clip.mp4")
    unchecked = {"start": 50.0, "end": 58.0, "moment": {"payoff": 52}, "cuts": []}
    row = clip_qa.continuity_row(path, unchecked, 0.0, 8.0)
    assert row["status"] == "warn" and "4.0s" in row["detail"]
    covered = {**unchecked, "cuts": [54.0], "continuity": {"parts": 2, "verdict": "one_incident"}}
    assert clip_qa.continuity_row(path, covered, 0.0, 8.0)["status"] == "pass"
    mixed = {**covered, "continuity": {"parts": 2, "verdict": "mixed", "differences": "two players"}}
    assert clip_qa.continuity_row(path, mixed, 0.0, 8.0)["status"] == "fail"


@ffmpeg
def test_a_punch_zoom_is_not_a_scene_change(tmp_path):
    path = two_scenes(tmp_path / "clip.mp4")
    zoomed = {"start": 50.0, "end": 58.0, "moment": {"payoff": 52}, "cuts": [],
              "viral_edit": {"segments": [{"start": 50.0, "end": 58.0}], "peak_out": [3.8]},
              "continuity": {"parts": 1, "verdict": "one_incident"}}
    assert clip_qa.continuity_row(path, zoomed, 0.0, 8.0)["status"] == "pass"



@ffmpeg
@pytest.mark.parametrize("said,status", [("yes", "pass"), ("no", "fail"), ("uncertain", "warn"), (None, "warn")])
def test_an_unseen_scene_change_is_checked_in_the_finished_file(tmp_path, monkeypatch, said, status):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    path = two_scenes(tmp_path / "clip.mp4")
    asked = []

    def look(video, finished, transcript, key, frame_origin=0.0):
        asked.append((finished["start"], finished["end"], finished["cuts"], finished["moment"]["payoff"], frame_origin))
        return (answer(said, "AB", "A") if said else None), []

    monkeypatch.setattr(cr, "_moment_check", look)
    shot = {"start": 50.0, "end": 58.0, "moment": {"payoff": 56.0}, "cuts": [],
            "continuity": {"parts": 1, "verdict": "one_incident"}}
    row = clip_qa.continuity_row(path, shot, 0.0, 8.0)
    assert row["status"] == status and "4.0s" in row["detail"]
    start, end, cuts, payoff, origin = asked[0]
    assert (start, end, payoff, origin) == (0.0, 8.0, 6.0, -0.0) and len(cuts) == 1 and abs(cuts[0] - 4.0) < 0.2

