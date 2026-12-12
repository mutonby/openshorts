"""Choosing gaming clips: how many, how long, which, and what is said when there are fewer."""
import numpy as np
import pytest

import clip_score
import content_types
import gaming_moments as gm
import moment_bounds


KEYS = [key for key, _label, _weight in clip_score.CRITERIA]


def moment(start, payoff, end, rating=8, **more):
    return {"start": start, "payoff": payoff, "end": end, "setup": "s", "event": "e", "outcome": "o",
            "viral_hook_text": "Watch the bridge", "video_title_for_youtube_short": "t", "description": "d",
            **dict.fromkeys(KEYS, rating), **more}


def choose(found, limit=5, cuts=lambda a, b: [], low=15, high=30, duration=1000):
    dropped = {}
    return gm.choose(found, limit=limit, words=[], duration=duration, min_seconds=low, max_seconds=high, cuts=cuts,
                     dropped=dropped), dropped


@pytest.mark.parametrize("text,value", [("01:05.5", 65.5), ("1:02:03", 3723), (12, 12.0), ("12.5", 12.5), ("75:00", 4500),
                                        ("x", None), (None, None), (-1, None), ("nan", None), (float("inf"), None), (True, None)])
def test_clock_strings(text, value):
    assert gm.seconds(text) == value


@pytest.mark.parametrize("duration", [60, 599, 601, 1596.4, 7200, 60000])
def test_stretches_cover_the_source(duration):
    parts = gm.stretches(duration)
    assert parts[0][0] == 0 and parts[-1][1] == pytest.approx(duration, abs=0.01)
    assert len(parts) <= gm.MAX_STRETCHES and all(b - a <= gm.STRETCH_SECONDS * 1.25 + 0.01 for a, b in parts)
    if len(parts) > 1 and duration < 10000:
        assert all(later[0] < earlier[1] for earlier, later in zip(parts, parts[1:]))


def test_answers_that_are_not_moments_are_left_out():
    found = gm.proposals([moment("00:10", "00:25", "00:30"), moment("00:40", "00:20", "00:30"), moment("zz", "1", "2"),
                          moment("11:00", "11:05", "11:20"), {}], 100, 600)
    assert [(clip["start"], clip["end"], clip["moment"]["payoff"]) for clip in found] == [(110.0, 130.0, 125.0)]


@pytest.mark.parametrize("wanted", [1, 3, 5, 10])
def test_the_best_ones_up_to_the_count(wanted):
    found = gm.proposals([moment(i * 60, i * 60 + 15, i * 60 + 22, rating=4 + i // 2) for i in range(12)], 0, 900)
    kept, dropped = choose(found, limit=wanted)
    assert len(kept) == wanted and dropped["lower_score"] == 12 - wanted
    assert [c["predicted_score"] for c in kept] == sorted((c["predicted_score"] for c in found), reverse=True)[:wanted]


def played(clip):
    """Seconds the clip plays: its span minus a condensed moment's jump."""
    return clip["end"] - clip["start"] - sum(b - a for a, b in clip.get("skip") or ())


@pytest.mark.parametrize("low,high", [(10, 15), (15, 30), (30, 45), (45, 60), (12, 20)])
def test_every_clip_has_the_length_asked_for(low, high):
    found = gm.proposals([moment(100, 100 + size * 0.7, 100 + size) for size in (4, 12, 20, 38, 55, 80)], 0, 900)
    for clip in found:
        kept, _ = choose([clip], low=low, high=high)
        for got in kept:
            assert low + 0.04 <= played(got) <= high - 0.04
            assert got["start"] <= got["moment"]["payoff"] <= got["end"]
            # The jump of a condensed moment never takes the payoff or its run-up.
            for a, b in got.get("skip") or ():
                assert got["start"] < a < b < got["moment"]["payoff"] - moment_bounds.MIN_LEAD


def test_a_long_moment_keeps_its_setup_and_its_payoff():
    # A 40 s car fire in a 10-15 s band: keeping only the last 15 s before the
    # explosion lost the start of the fire. The setup stays, the middle goes.
    kept, _ = choose(gm.proposals([moment(98.5, 134.5, 138)], 0, 900), low=10, high=15)
    got = kept[0]
    assert got["start"] == pytest.approx(98.5, abs=0.1)
    assert len(got["skip"]) == 1 and got["skip"][0][1] - got["skip"][0][0] >= moment_bounds.MIN_SKIP
    assert got["end"] >= 134.5 + 1.0 and 10 <= played(got) <= 15


@pytest.mark.parametrize("start,payoff,end", [(100, 112, 116), (27, 43, 48)])
def test_a_moment_that_nearly_fits_is_trimmed_not_cut(start, payoff, end):
    # 16 s, and an 18.5 s moment of a real answer (gta-3min), in a 10-15 s
    # band: a few seconds over is no reason for a jump cut.
    kept, _ = choose(gm.proposals([moment(start, payoff, end)], 0, 900), low=10, high=15)
    assert "skip" not in kept[0] and kept[0]["end"] - kept[0]["start"] <= 15
    assert kept[0]["start"] <= payoff <= kept[0]["end"]


def test_the_same_moment_seen_by_two_stretches_is_kept_once():
    found = gm.proposals([moment(400, 415, 422)], 0, 480) + gm.proposals([moment(10, 25, 33)], 391, 480)
    kept, dropped = choose(found)
    assert len(kept) == 1 and dropped == {"duplicate": 1}


def test_a_clip_stays_inside_its_incident():
    # A compilation: the proposal starts on the previous fail's last seconds.
    found = gm.proposals([moment(100, 118, 126)], 0, 900)
    kept, _ = choose(found, cuts=lambda a, b: [102.5, 127.0])
    assert 102.5 <= kept[0]["start"] < 103.5 and kept[0]["end"] <= 127.0


def test_a_clip_ends_at_the_first_cut_after_its_payoff():
    # The model's end runs past a cut into the next player's piece.
    kept, _ = choose(gm.proposals([moment(270, 285, 296)], 0, 900), cuts=lambda a, b: [293.7, 297.4])
    assert kept[0]["end"] < 293.7


def test_a_short_moment_is_not_stretched_into_its_neighbour():
    # 13 s of incident for a 15 s minimum: lengthened a little, with its own footage only.
    found = gm.proposals([moment(100, 109, 113)], 0, 900)
    everything = [98.5, 114.5]  # 16 s of its own footage
    kept, _ = choose(found, cuts=lambda a, b: [cut for cut in everything if a <= cut <= b])
    assert 98.5 <= kept[0]["start"] and kept[0]["end"] <= 114.5 and kept[0]["end"] - kept[0]["start"] >= 15
    everything = [99.0, 113.5]  # 14.5 s: not enough for a 15 s clip
    kept, dropped = choose(gm.proposals([moment(100, 109, 113)], 0, 900), cuts=lambda a, b: [cut for cut in everything if a <= cut <= b])
    assert kept == [] and dropped == {"too_short": 1}


def test_a_much_shorter_moment_is_reported_not_padded():
    # 4 s of incident for a 15 s minimum: eleven seconds of padding would be
    # footage where nothing happens. It is reported too short instead.
    found = gm.proposals([moment(100, 102, 104)], 0, 900)
    kept, dropped = choose(found, cuts=lambda a, b: [95.0, 112.0])
    assert kept == [] and dropped == {"too_short": 1}
    assert moment_bounds.pad_limit(15) == pytest.approx(3.0) and moment_bounds.pad_limit(30) == pytest.approx(6.0)


def test_weak_payoff_or_clarity_is_weak_whatever_the_total():
    great = moment(100, 115, 120, rating=9)
    no_payoff = moment(300, 315, 320, rating=9, payoff_strength=3)
    unclear = moment(500, 515, 520, rating=9, clarity=2)
    kept, dropped = choose(gm.proposals([great, no_payoff, unclear], 0, 900), limit=5)
    assert [c["start"] for c in kept] == [100] and dropped == {"weak": 2}


def test_the_score_floor_is_configurable(monkeypatch):
    middling = gm.proposals([moment(100, 115, 120, rating=5)], 0, 900)   # 50/100
    assert len(choose(middling)[0]) == 1
    monkeypatch.setenv("CLIP_MIN_SCORE", "60")
    assert choose(gm.proposals([moment(100, 115, 120, rating=5)], 0, 900))[1] == {"weak": 1}


def test_weak_moments_are_not_used_to_fill_the_number():
    found = gm.proposals([moment(100, 115, 120), moment(300, 315, 320, rating=1)], 0, 900)
    kept, dropped = choose(found, limit=5)
    assert len(kept) == 1 and dropped == {"weak": 1}
    report = gm.report(5, 1, 2, dropped, 15, 30)
    assert "asked for 5 clips and this video gave 1" in report["message"] and "1 had no clear event" in report["message"]
    assert "shorter length" in gm.report(5, 2, 9, {"too_short": 7}, 15, 30)["message"] and "shorter" not in report["message"]
    assert "message" not in gm.report(1, 1, 2, dropped, 15, 30)


def test_score_parts_add_up_and_stay_in_range():
    best, worst = clip_score.score(dict.fromkeys(KEYS, 10)), clip_score.score(dict.fromkeys(KEYS, 0))
    assert best["total"] == 100 and worst["total"] == 0
    assert sum(weight for _key, _label, weight in clip_score.CRITERIA) == 100
    assert clip_score.score({"hook": "x", "action": None, "emotion": 1e9})["total"] <= 100
    loud = clip_score.score(dict.fromkeys(KEYS, 5), payoff=20, peaks=[{"time": 21}])
    assert loud["total"] == 54 and loud["parts"][-1]["source"] == "measured"


def test_leads_are_on_the_stretch_clock():
    transcript = {"segments": [{"start": 50, "text": "before"}, {"start": 130, "text": "oh  no", "words": [{"start": 131.0, "end": 132}]}]}
    text = gm.leads(transcript, [{"time": 140.0, "change_db": 9}, {"time": 20, "change_db": 30}], 100, 200)
    assert "00:31.0 oh no" in text and "before" not in text and "00:40.0" in text and "00:20" not in text
    assert gm.leads(None, [], 0, 10) == ""


def test_hard_cuts_without_the_neural_detector(monkeypatch):
    scene_detection = pytest.importorskip("scene_detection")
    monkeypatch.setattr(scene_detection, "_predict", lambda frames: (_ for _ in ()).throw(ImportError()))
    rng = np.random.default_rng(1)
    a, b = (np.kron(rng.integers(0, 255, (9, 16, 3)), np.ones((3, 3, 1))).astype(np.uint8) for _ in range(2))
    frames = np.stack([a] * 20 + [np.full_like(a, 255)] * 2 + [a] * 20 + [b] * 20)  # a flash, then a cut
    assert moment_bounds.cuts_in(frames) == [42]


def test_gaming_types():
    assert all(content_types.is_gaming(kind) for kind in ("gaming", "gamingfunny", "streamer", "cinematic"))
    assert not content_types.is_gaming("podcast") and not content_types.is_gaming(None)


def test_a_moments_kind_is_one_of_the_known_ones():
    found = gm.proposals([moment("00:10", "00:20", "00:30", kind="Funny"), moment("01:10", "01:20", "01:30", kind="<b>"),
                          moment("02:10", "02:20", "02:30")], 0, 600)
    assert [clip["moment"]["kind"] for clip in found] == ["funny", "", ""]


def test_a_cinematic_shot_is_judged_on_its_picture_not_an_outcome(monkeypatch):
    """The cinematic preset asks for striking shots: a sweep past a landmark
    has no fail or crash to pay off, and used to be refused as weak. Any
    other type still needs a payoff, whatever the model calls the moment."""
    monkeypatch.setenv("CLIP_CONTENT_TYPE", "cinematic")
    shot = moment("00:10", "00:20", "00:30", rating=7, payoff_strength=3, action=8, kind="cinematic")
    crash = moment("01:10", "01:20", "01:30", rating=7, payoff_strength=3, action=8, kind="action")
    flat = moment("02:10", "02:20", "02:30", rating=7, payoff_strength=3, action=3, kind="cinematic")
    cinematic, action, still = gm.proposals([shot, crash, flat], 0, 600)
    assert not gm.weak(cinematic)
    assert gm.weak(action) and gm.weak(still)
    monkeypatch.setenv("CLIP_CONTENT_TYPE", "gaming")
    assert gm.weak(cinematic)


def test_the_prompt_lists_the_same_kinds():
    import gemini_worker
    for kind in gm.KINDS:
        assert f"`{kind}`" in gemini_worker.GAMEPLAY_PROMPT_TEMPLATE
    assert "kind" in gemini_worker.GameplayMoment.model_fields
    assert gemini_worker.GameplayMoment.model_fields["kind"].default == ""   # older answers still read
