"""What a clip is, kept apart: a sound file, one coherent incident, a good short,
a campaign-compliant export, and what only a person can say.

The model's answers are fixed here: these tests pin what the pipeline DOES with
each kind of answer, on the cases footage throws at it (replays, flashbacks,
similar places, different players in similar cars, gradual transitions,
overlays, wrong timestamps). How often the model answers each case correctly
needs labelled footage and paid calls, which tests do not make.
"""
import json
from pathlib import Path

import pytest

import campaigns
import candidate_review as cr
import clip_qa
import gaming_moments as gm
import gemini_worker


def answer(one_incident="yes", labels=(), event="", decision="keep", evidence="visible", differences=""):
    return gemini_worker.GameplayCheck(
        decision=decision, evidence=evidence, one_incident=one_incident, part_incidents=list(labels),
        event_incident=event, differences=differences, hook="clear", visual_action="clear", reaction="clear",
        clarity="clear", payoff="clear", source_captions=False)


def moment(start=100.0, end=125.0, payoff=118.0, cuts=(108.0,), score=80):
    return {"start": start, "end": end, "cuts": list(cuts), "predicted_score": score,
            "score_parts": [{"key": "hook", "label": "Opening hook", "value": 16, "max": 20, "source": "ai"},
                            {"key": "pacing", "label": "Pacing", "value": 4, "max": 12, "source": "ai"}],
            "moment": {"payoff": payoff, "event": "the car flips", "outcome": "it lands on its roof"}}


@pytest.fixture
def band(monkeypatch):
    monkeypatch.setenv("CLIP_MIN_SECONDS", "15")
    monkeypatch.setenv("CLIP_MAX_SECONDS", "30")


def assessed(monkeypatch, clip, *answers):
    replies = iter(answers)
    monkeypatch.setattr(cr, "_moment_check", lambda video, c, *a: (next(replies), cr.moment_stills(c)))
    return cr.assess_clip("v.mp4", clip, None, "key", gameplay=True)


# --------------------------------------------------------------------------
# The footage cases, as the check answers them
# --------------------------------------------------------------------------

SCENARIOS = {
    # A replay of the same crash after a cut: the same incident twice.
    "replay of the same incident": (answer("yes", "AA", "A"), "verified"),
    # A flashback cut in: another time, another incident.
    "flashback to an earlier moment": (answer("no", "AB", "B", differences="daytime flashback"), "verified-trimmed"),
    # Two players with the same car in similar streets: the case colour cannot decide.
    "different players, similar vehicles": (answer("no", "AB", "B", differences="other name tag"), "verified-trimmed"),
    # The same street at another time: the model is not sure.
    "different incidents, similar location": (answer("uncertain", "AB", "B"), "dropped-uncertain"),
    # A slow dissolve has no cut to find: one part, and a "no" cannot be trimmed.
    "gradual transition with no cut": (answer("no", "A", "A"), "dropped-mixed"),
    # A stream overlay or a camera angle change inside one incident.
    "camera angle change, same incident": (answer("yes", "AA", "A"), "verified"),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_each_footage_case_ends_where_it_should(monkeypatch, band, name):
    reply, expected = SCENARIOS[name]
    cuts = () if name.startswith("gradual") else (108.0,)
    clip = moment(cuts=cuts)
    out = assessed(monkeypatch, clip, reply, answer("yes", "A", "A"))
    out["qa"] = {"checks": []}
    tiers = clip_qa.tiers(out)
    if expected == "verified":
        assert out["assessment"]["verdict"] == "supported" and tiers["semantic"]["status"] == "verified"
    elif expected == "verified-trimmed":
        assert out["continuity"]["verdict"] == "corrected" and tiers["semantic"]["status"] == "verified"
        assert "trimmed" in tiers["semantic"]["detail"]
    elif expected == "dropped-uncertain":
        assert out["assessment"]["verdict"] == "review" and out["assessment"]["reason"] == "uncertain"
    else:
        assert out["assessment"]["reason"] == "mixed" and tiers["semantic"]["status"] == "failed"


def test_a_wrong_timestamp_moves_the_payoff_into_the_incident(band):
    # The model put the payoff in the other streamer's part.
    stills = [(102.0, 1), (103.4, 1), (116.0, 2), (121.0, 2)]
    record = cr.continuity(moment(payoff=103.0, cuts=(105.0,)), answer("no", "AB", "B"), stills, limits=(15, 30))
    assert record["verdict"] == "corrected" and record["payoff"] == 121.0


# --------------------------------------------------------------------------
# Unchecked and unsure are not validated
# --------------------------------------------------------------------------

def test_an_unchecked_moment_is_never_supported(band):
    out = cr.assess_clip("v.mp4", moment(), None, None, gameplay=True)   # no key: nothing looked at it
    assert out["assessment"] == {**out["assessment"], "verdict": "review", "checked": False}
    out["qa"] = {"checks": [clip_qa.continuity_row("x.mp4", out, 0.0, 25.0)]}
    assert out["qa"]["checks"][0]["status"] == "warn"
    assert clip_qa.tiers(out)["semantic"]["status"] == "unverified"


def test_one_part_without_a_check_is_not_a_pass():
    clip = {**moment(cuts=()), "continuity": {"verdict": "unchecked", "parts": 1}}
    row = clip_qa.continuity_row("x.mp4", clip, 0.0, 25.0)
    assert row["status"] == "warn" and "not checked" in row["detail"]


def test_unsure_about_one_part_is_kept_and_labelled(monkeypatch, band):
    out = assessed(monkeypatch, moment(cuts=()), answer("uncertain", "A", "A"))
    assert out["assessment"]["verdict"] == "supported"        # one continuous shot: no cut to doubt
    out["qa"] = {"checks": [clip_qa.continuity_row("x.mp4", out, 0.0, 25.0)]}
    assert clip_qa.tiers(out)["semantic"]["status"] == "uncertain"


def test_unsure_moments_of_several_parts_are_replaced_not_delivered(monkeypatch, band):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    replies = {100.0: answer("uncertain", "AB", "A"), 300.0: answer("yes", "A", "A")}
    monkeypatch.setattr(cr, "_moment_check", lambda video, c, *a: (replies[c["start"]], cr.moment_stills(c)))
    first, second = moment(score=90), moment(start=300.0, end=320.0, payoff=315.0, cuts=(), score=70)
    kept = cr.assess("v.mp4", [first, second], None, 1000, gameplay=True, manual_review=False, limit=1)
    assert [c["start"] for c in kept] == [300.0] and first["assessment"]["reason"] == "uncertain"
    assert "could not be confirmed" in gm.report(2, 1, 2, {"uncertain": 1}, 15, 30)["message"]


def test_without_any_check_the_moments_are_still_delivered_unverified(monkeypatch, band):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    kept = cr.assess("v.mp4", [moment()], None, 1000, gameplay=True, manual_review=False, limit=1)
    assert len(kept) == 1 and kept[0]["assessment"]["checked"] is False and kept[0]["assessment"]["verdict"] == "review"


def test_a_trimmed_moment_loses_the_jump_planned_for_its_old_bounds(monkeypatch, band):
    clip = {**moment(cuts=(105.0,)), "skip": [[110.0, 114.0]]}
    stills = [(102.0, 1), (116.0, 2), (121.0, 2)]
    replies = iter([answer("no", "AB", "B"), answer("yes", "A", "A")])
    monkeypatch.setattr(cr, "_moment_check", lambda *a: (next(replies), stills))
    out = cr.assess_clip("v.mp4", clip, None, "key", gameplay=True)
    assert out["continuity"]["verdict"] == "corrected" and "skip" not in out


# --------------------------------------------------------------------------
# Five answers, not one
# --------------------------------------------------------------------------

def rows(**statuses):
    return [{"id": key, "label": key, "status": value, "detail": ""} for key, value in statuses.items()]


def test_a_sound_file_is_not_a_coherent_clip():
    clip = {**moment(), "assessment": {"checked": False, "verdict": "review"},
            "qa": {"checks": rows(integrity="pass", duration="pass", audio="pass")}}
    tiers = clip_qa.tiers(clip)
    assert tiers["technical"]["status"] == "pass" and tiers["semantic"]["status"] == "unverified"


def test_a_coherent_clip_is_not_necessarily_a_good_one():
    clip = {**moment(score=48), "assessment": {"checked": True, "verdict": "supported"},
            "continuity": {"verdict": "one_incident", "parts": 2},
            "qa": {"checks": rows(integrity="pass", continuity="pass")}}
    tiers = clip_qa.tiers(clip)
    assert tiers["semantic"]["status"] == "verified" and tiers["entertainment"]["status"] == "weak"
    assert "Weakest: pacing" in tiers["entertainment"]["detail"] and "not a view forecast" in tiers["entertainment"]["detail"]


def test_a_campaign_file_is_judged_on_its_own_rows_and_never_approves():
    clip = {**moment(), "campaign": {"name": "c"}, "assessment": {"checked": True, "verdict": "supported"},
            "qa": {"checks": rows(integrity="pass", watermark="pass", ending_complete="pass", test_assets="fail")
                   + [{"id": "footage", "label": "Genuine GTA 6 footage", "status": "manual", "detail": ""}]}}
    tiers = clip_qa.tiers(clip)
    assert tiers["technical"]["status"] == "pass" and tiers["campaign"]["status"] == "fail"
    assert tiers["manual"] == {"status": "todo", "items": ["Genuine GTA 6 footage"]}
    assert clip_qa.tiers({**clip, "campaign": None})["campaign"]["status"] == "none"


# --------------------------------------------------------------------------
# Test files cannot pass for the sponsor's
# --------------------------------------------------------------------------

def _png(path):
    from PIL import Image
    Image.new("RGBA", (40, 20), (255, 0, 0, 128)).save(path)
    return path


@pytest.mark.parametrize("name,test,expected", [
    ("autofeed_watermark.png", False, False), ("sample-mark.png", False, True),
    ("mark.png", True, True), ("contest.png", False, False)])
def test_test_files_are_flagged_at_upload(tmp_path, name, test, expected):
    record = campaigns.store_asset(_png(tmp_path / "raw.png"), name, "watermark", tmp_path, test=test)
    assert record["test"] is expected and campaigns.is_test_asset(record) is expected


def test_a_real_campaign_refuses_a_test_file_and_a_test_run_accepts_it(tmp_path):
    record = campaigns.store_asset(_png(tmp_path / "raw.png"), "placeholder.png", "watermark", tmp_path)
    job = tmp_path / "job"
    job.mkdir()
    settings = campaigns.CampaignSettings(watermark=campaigns.Watermark(asset_id=record["id"])).model_dump()
    with pytest.raises(campaigns.CampaignError, match="test watermark"):
        campaigns.snapshot(tmp_path, job, settings, preset_id="p", name="Real")
    spec = campaigns.snapshot(tmp_path, job, {**settings, "test_run": True}, preset_id="p", name="Rehearsal")
    assert spec["files"]["watermark"]["test"] is True
    assert campaigns.parse(json.dumps(spec))["files"]["watermark"]["test"] is True


def test_known_sample_files_are_test_files_whatever_they_are_called():
    assert campaigns.is_test_asset({"sha256": next(iter(campaigns.KNOWN_TEST_DIGESTS)), "name": "ending.mp4"})


def test_a_test_export_is_never_ready_to_post_and_gta6_copy_is_called_out(monkeypatch):
    spec = {"id": "x", "name": "Rehearsal", "settings": campaigns.CampaignSettings(
        test_run=True, required_text=["autofeed.ai"], footage_rule="Genuine GTA 6 footage").model_dump(),
        "files": {}}
    monkeypatch.setattr(campaigns, "_probe", lambda path: (1080, 1920, 20.0, 60, True, True, 0.0))
    checks = campaigns.verify("export.mp4", "body.mp4", spec, "Huge jump #gta6 autofeed.ai #ad")
    first = checks[0]
    assert (first["id"], first["status"]) == ("test_assets", "fail") and "not for posting" in first["detail"]
    footage = next(row for row in checks if row["id"] == "footage")
    assert footage["status"] == "manual" and "misrepresents the game" in footage["detail"]
    clean = campaigns.verify("export.mp4", "body.mp4", {**spec, "settings": {**spec["settings"], "test_run": False}},
                             "Huge jump autofeed.ai #ad")
    assert all(row["id"] != "test_assets" for row in clean)
    assert "misrepresents" not in next(row for row in clean if row["id"] == "footage")["detail"]
