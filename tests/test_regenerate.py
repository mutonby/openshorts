"""Replacing a clip from the moments the job already found (regenerate.py),
and the API around it: the reserve, the bounded checks, the files of the old
clip, and what a failed or killed replacement leaves behind."""
import asyncio
import json
import os

import httpx
import pytest

import candidate_review
import regenerate


def moment(start, score, **extra):
    return {"start": float(start), "end": float(start) + 20.0, "predicted_score": score,
            "moment": {"payoff": float(start) + 14.0, "kind": "action", "event": f"event {start}"},
            "score_parts": [{"key": "payoff_strength", "label": "Payoff", "value": 15.4, "max": 22, "source": "ai"}],
            "video_title_for_youtube_short": f"Moment {start}", **extra}


def supported(clip):
    return {**clip, "assessment": {"verdict": "supported", "checked": True}}


def refused(clip):
    return {**clip, "assessment": {"verdict": "weak", "checked": True}}


# --------------------------------------------------------------------------
# The reserve
# --------------------------------------------------------------------------

def test_the_reserve_is_the_unchecked_moments_best_first():
    delivered = moment(0, 90, assessment={"verdict": "supported", "checked": True})
    refused_one = moment(30, 85, assessment={"verdict": "weak", "checked": True})
    proposed = [delivered, refused_one, moment(60, 60), moment(90, 80), {"start": 120, "end": 140}]
    reserve = regenerate.reserve(proposed, [delivered])
    assert [entry["start"] for entry in reserve] == [90.0, 60.0]   # checked ones and non-moments left out
    assert all("assessment" not in entry for entry in reserve)


def test_the_reserve_is_capped():
    proposed = [moment(i * 30, 50 + i) for i in range(regenerate.RESERVE_MAX + 5)]
    assert len(regenerate.reserve(proposed, [])) == regenerate.RESERVE_MAX


def test_the_next_candidate_is_the_first_that_holds_up_within_the_tries():
    pool = [moment(0, 80), moment(30, 70), moment(60, 60), moment(90, 50)]
    verdicts = iter([refused, supported])
    clip, count = regenerate.next_candidate(pool, lambda entry: next(verdicts)(entry), candidate_review.holds)
    assert clip["start"] == 30.0 and count == 1
    assert [entry["start"] for entry in pool] == [60.0, 90.0]   # what was looked at is gone


def test_nothing_weaker_is_used_when_none_holds_up():
    pool = [moment(i * 30, 80 - i) for i in range(6)]
    clip, count = regenerate.next_candidate(pool, refused, candidate_review.holds)
    assert clip is None and count == regenerate.CHECKS_PER_REPLACE
    assert len(pool) == 6 - regenerate.CHECKS_PER_REPLACE
    assert regenerate.next_candidate([], supported, candidate_review.holds) == (None, 0)


def test_an_unchecked_moment_holds_only_when_no_check_could_run():
    unchecked = {"assessment": {"verdict": "review", "checked": False}}
    unsure = {"assessment": {"verdict": "review", "checked": True}}
    assert candidate_review.holds(unchecked) and not candidate_review.holds(unsure)
    assert candidate_review.holds(unsure, manual_review=True)


# --------------------------------------------------------------------------
# A reserve entry read back from disk
# --------------------------------------------------------------------------

def test_a_reserve_entry_is_rebuilt_from_numbers_and_text():
    entry = moment(10, 77, skip=[[12.0, 15.0]], cuts=[11.0, "x", 500.0], viral_hook_text="ONE ROCKET LEFT")
    entry["moment"]["kind"] = "funny"
    entry["score_parts"].append({"key": "audio", "label": "Loud", "value": 4, "max": 4, "source": "measured"})
    clean = regenerate.clean(entry, duration=300)
    assert (clean["start"], clean["end"], clean["moment"]["payoff"], clean["moment"]["kind"]) == (10.0, 30.0, 24.0, "funny")
    assert clean["skip"] == [[12.0, 15.0]] and clean["cuts"] == [11.0]
    assert clean["viral_hook_text"] == "ONE ROCKET LEFT"
    assert [part["source"] for part in clean["score_parts"]] == ["ai", "measured"]


@pytest.mark.parametrize("bad", [
    {"start": "10", "end": 30}, {"start": 10, "end": 400}, {"start": float("nan"), "end": 30},
    {"start": 10, "end": 10.5}, {"start": True, "end": 30}, "not a dict", None,
])
def test_an_entry_that_is_not_a_moment_of_this_source_is_refused(bad):
    assert regenerate.clean(bad, duration=300) is None


def test_odd_fields_of_an_entry_are_dropped_or_neutralised():
    entry = moment(10, 77)
    entry["moment"].update(kind="<script>", payoff=999)
    entry["skip"] = [["a", "b"], [5, 50]]
    entry["video_title_for_youtube_short"] = "x" * 500
    entry["score_parts"] = [{"key": "k", "value": "9", "max": 10}, "nope"]
    clean = regenerate.clean(entry, duration=300)
    assert clean["moment"]["kind"] == "" and clean["moment"]["payoff"] == 24.0   # a payoff outside: 70% in
    assert "skip" not in clean and len(clean["video_title_for_youtube_short"]) == 100
    assert clean["score_parts"] == []


# --------------------------------------------------------------------------
# The old clip's files
# --------------------------------------------------------------------------

def make_job(tmp_path):
    names = ["job_clip_1.mp4", "job_clip_1.mp4.layout.json", "hooked_100_job_clip_1.mp4",
             "job_clip_10.mp4", "hooked_100_job_clip_10.mp4", "job_clip_2.mp4", "job_metadata.json", ".speech-cleanup-plan-0.json"]
    for name in names:
        (tmp_path / name).write_text(f"old {name}")
    return names


def test_a_stash_moves_only_that_clips_files(tmp_path):
    make_job(tmp_path)
    stash = regenerate.stash(str(tmp_path), 1)
    moved = sorted(name for name in os.listdir(stash) if name != regenerate.PENDING)
    assert moved == ["hooked_100_job_clip_1.mp4", "job_clip_1.mp4", "job_clip_1.mp4.layout.json"]
    left = sorted(name for name in os.listdir(tmp_path) if name != regenerate.STASH_DIR)
    assert left == [".speech-cleanup-plan-0.json", "hooked_100_job_clip_10.mp4", "job_clip_10.mp4",
                    "job_clip_2.mp4", "job_metadata.json"]


def test_a_replacement_that_does_not_commit_gives_the_old_clip_back(tmp_path):
    make_job(tmp_path)
    regenerate.stash(str(tmp_path), 1)
    (tmp_path / "job_clip_1.mp4").write_text("half rendered")
    (tmp_path / "hooked_200_job_clip_1.mp4").write_text("half rendered")
    assert regenerate.restore_pending(str(tmp_path), 1) == 1
    assert (tmp_path / "job_clip_1.mp4").read_text() == "old job_clip_1.mp4"
    assert not (tmp_path / "hooked_200_job_clip_1.mp4").exists()
    assert (tmp_path / "hooked_100_job_clip_1.mp4").read_text() == "old hooked_100_job_clip_1.mp4"
    assert (tmp_path / "job_clip_10.mp4").read_text() == "old job_clip_10.mp4"
    assert os.listdir(tmp_path / regenerate.STASH_DIR) == []


def test_two_interrupted_replacements_end_with_the_delivered_clip(tmp_path):
    make_job(tmp_path)
    regenerate.stash(str(tmp_path), 1, now=1000)
    (tmp_path / "job_clip_1.mp4").write_text("first attempt")
    regenerate.stash(str(tmp_path), 1, now=2000)
    (tmp_path / "job_clip_1.mp4").write_text("second attempt")
    assert regenerate.restore_pending(str(tmp_path), 1) == 2
    assert (tmp_path / "job_clip_1.mp4").read_text() == "old job_clip_1.mp4"


def test_a_committed_replacement_keeps_the_old_clip_aside(tmp_path):
    make_job(tmp_path)
    stash = regenerate.stash(str(tmp_path), 1)
    (tmp_path / "job_clip_1.mp4").write_text("new")
    regenerate.commit(stash)
    assert regenerate.restore_pending(str(tmp_path), 1) == 0
    assert (tmp_path / "job_clip_1.mp4").read_text() == "new"
    assert (tmp_path / regenerate.STASH_DIR / os.path.basename(stash) / "job_clip_1.mp4").read_text() == "old job_clip_1.mp4"


# --------------------------------------------------------------------------
# The API
# --------------------------------------------------------------------------

def request(api, method, path, **kwargs):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://localhost") as client:
            return await client.request(method, path, **kwargs)
    return asyncio.run(run())


@pytest.fixture
def api(tmp_path, monkeypatch):
    import app as api
    monkeypatch.delenv("LOCAL_STATE_DIR", raising=False)
    output, uploads = tmp_path / "output", tmp_path / "uploads"
    output.mkdir()
    uploads.mkdir()
    for name, value in (("OUTPUT_DIR", str(output)), ("UPLOAD_DIR", str(uploads)), ("jobs", {}),
                        ("job_queue", asyncio.PriorityQueue()), ("BILLING_ENABLED", False)):
        monkeypatch.setattr(api, name, value)
    return api


JOB = "0f1e2d3c-4b5a-4968-8776-655443322110"


def finished_job(api, tmp_path, *, reserve=True, settings=True, framing="gameplay"):
    directory = tmp_path / "output" / JOB
    directory.mkdir()
    source = tmp_path / "uploads" / f"{JOB}_game.mp4"
    source.write_bytes(b"source")
    clips = [{"start": 0.0, "end": 20.0}, {"start": 40.0, "end": 60.0}]
    for i in range(2):
        (directory / f"{JOB}_game_clip_{i + 1}.mp4").write_bytes(b"clip")
    data = {"shorts": clips, "source_video": source.name, "framing_method": framing, "output_format": "vertical",
            "reserve": [moment(100, 70)] if reserve else []}
    (directory / f"{JOB}_game_metadata.json").write_text(json.dumps(data))
    if settings:
        (directory / api._GENERATION_FILE).write_text(json.dumps({"generation_options": {
            "CLIP_CONTENT_TYPE": "gaming", "CLIP_MAX_SECONDS": "30", "NOT_AN_OPTION": "x"}}))
    api.jobs[JOB] = {"status": "completed", "logs": [], "result": {"clips": clips}, "output_dir": str(directory)}
    return directory


def test_a_clip_is_queued_for_replacement_with_the_jobs_own_settings(api, tmp_path):
    directory = finished_job(api, tmp_path)
    response = request(api, "POST", f"/api/clip/{JOB}/1/replace")
    assert response.status_code == 202, response.text
    job = api.jobs[JOB]
    assert job["status"] == "queued" and job["cmd"][-2:] == ["--replace-clip", "2"]
    assert job["cmd"][job["cmd"].index("-i") + 1].endswith(f"{JOB}_game.mp4")
    assert job["env"]["CLIP_CONTENT_TYPE"] == "gaming" and "NOT_AN_OPTION" not in job["env"]
    assert job["ready_files"] == {0: f"{JOB}_game_clip_1.mp4"}   # the other clip stays on the page
    assert (directory / api._RESUME_FILE).is_file()               # a restart resumes it
    # Never on the remote worker, never cleaned up by an automatic retry.
    assert not api._remote_eligible(JOB, api._queue_mode.FREE_PRIORITY)
    job["status"] = "failed"
    assert not api._should_auto_retry(job)


@pytest.mark.parametrize("change, status, text", [
    ({"reserve": False}, 409, "no other moment"),
    ({"settings": False}, 409, "before clips could be replaced"),
    ({"framing": "legacy"}, 409, "watching gameplay"),
])
def test_a_replacement_is_refused_when_it_cannot_be_made(api, tmp_path, change, status, text):
    finished_job(api, tmp_path, **change)
    response = request(api, "POST", f"/api/clip/{JOB}/0/replace")
    assert response.status_code == status and text in response.text, response.text
    assert api.jobs[JOB]["status"] == "completed"


def test_a_missing_clip_or_a_running_job_is_refused(api, tmp_path):
    finished_job(api, tmp_path)
    assert request(api, "POST", f"/api/clip/{JOB}/5/replace").status_code == 404
    api.jobs[JOB]["status"] = "processing"
    assert request(api, "POST", f"/api/clip/{JOB}/0/replace").status_code == 409


def test_a_failed_replacement_leaves_the_job_completed_with_its_clips(api, tmp_path):
    directory = finished_job(api, tmp_path)
    regenerate.stash(str(directory), 1)
    (directory / f"{JOB}_game_clip_1.mp4").write_bytes(b"partial")
    job = api.jobs[JOB]
    job.update(cmd=["python", "-u", "main.py", "-i", "x", "-o", str(directory), "--replace-clip", "1"])

    async def finish():  # the success path hands the backup to the running loop
        api._finish_job_status(JOB, 137, str(directory))
    asyncio.run(finish())
    assert job["status"] == "completed"
    assert (directory / f"{JOB}_game_clip_1.mp4").read_bytes() == b"clip"
    assert [clip["clip_index"] for clip in job["result"]["clips"]] == [0, 1]
    assert any("could not be replaced" in line for line in job["logs"])


def test_results_say_how_many_moments_are_left_and_what_the_last_replacement_did(api):
    notes = api._result_notes({"reserve": [{}, {}], "replacement": {
        "clip": 2, "status": "replaced", "message": "Clip 2 was replaced."}})
    assert notes == {"reserve_left": 2, "replacement": {"clip": 2, "status": "replaced", "message": "Clip 2 was replaced."}}
    assert "replacement" not in api._result_notes({"replacement": {"clip": "2", "status": "replaced"}})
    assert "replacement" not in api._result_notes({"replacement": {"clip": 2, "status": "<b>"}})


def test_a_resumed_or_replaced_job_keeps_its_campaign_and_only_a_valid_one(api):
    import campaigns
    good = json.dumps({"id": "c1", "name": "AutoFeed", "settings": {"hashtags": ["#gta"]}, "files": {}})
    assert api._local_option(campaigns.OPTION, good)
    assert not api.remote_worker.allowed_option(campaigns.OPTION, good)   # never to the worker
    assert not api._local_option(campaigns.OPTION, '{"files": {"watermark": {"id": "../x"}}}')
    assert not api._local_option(campaigns.OPTION, "not json")
    assert api._local_option("CLIP_MAX_SECONDS", "30")


def test_a_title_that_reads_like_a_clip_name_stashes_only_that_clip(tmp_path):
    base = "Best_clip_1.v2"
    for name in (f"{base}_clip_1.mp4", f"hooked_1_{base}_clip_1.mp4", f"{base}_clip_2.mp4",
                 f"hooked_1_{base}_clip_2.mp4", f"{base}_metadata.json"):
        (tmp_path / name).write_text(name)
    stash = regenerate.stash(str(tmp_path), 1, now=5)
    assert sorted(os.listdir(stash)) == sorted([regenerate.PENDING, f"{base}_clip_1.mp4", f"hooked_1_{base}_clip_1.mp4"])
    assert sorted(os.listdir(tmp_path)) == sorted([regenerate.STASH_DIR, f"{base}_clip_2.mp4",
                                                   f"hooked_1_{base}_clip_2.mp4", f"{base}_metadata.json"])


def test_the_replacement_writes_only_its_clip_into_the_metadata_on_disk():
    on_disk = {"shorts": [{"title": "one"}, {"title": "two, edited meanwhile", "auto_hook": True}], "other": 1}
    ours = {"shorts": [{"title": "new one"}, {"title": "two"}], "reserve": [], "replacement": {"clip": 1}}
    merged = regenerate.merge(on_disk, ours, 1)
    assert merged["shorts"] == [{"title": "new one"}, {"title": "two, edited meanwhile", "auto_hook": True}]
    assert merged["reserve"] == [] and merged["replacement"] == {"clip": 1} and merged["other"] == 1
    assert regenerate.merge({"shorts": [{}]}, ours, 1) is None and regenerate.merge(None, ours, 1) is None


def test_a_job_stopped_after_naming_the_new_clip_keeps_it(tmp_path):
    for name in ("job_clip_1.mp4", "job_metadata.json"):
        (tmp_path / name).write_text("old")
    stash = regenerate.stash(str(tmp_path), 1, now=7)
    (tmp_path / "job_clip_1.mp4").write_text("new")
    (tmp_path / "job_metadata.json").write_text(json.dumps(
        {"shorts": [{}], "replacement": {"clip": 1, "status": "replaced", "stash": os.path.basename(stash)}}))
    assert regenerate.restore_pending(str(tmp_path), 1) == 0       # killed before commit()
    assert (tmp_path / "job_clip_1.mp4").read_text() == "new"
    assert not os.path.exists(os.path.join(stash, regenerate.PENDING))


def test_the_clip_being_replaced_cannot_be_edited_meanwhile(api, tmp_path):
    directory = finished_job(api, tmp_path)
    job = api.jobs[JOB]
    job.update(status="processing", cmd=["python", "main.py", "--replace-clip", "1"])
    with pytest.raises(api.HTTPException) as refused:
        api._refuse_while_replacing(job, 0)
    assert refused.value.status_code == 409
    api._refuse_while_replacing(job, 1)               # the other clip can be edited
    job["status"] = "completed"
    api._refuse_while_replacing(job, 0)
    assert directory.exists()


def test_a_replacement_that_errors_outside_its_run_keeps_the_job(api, tmp_path):
    directory = finished_job(api, tmp_path)
    regenerate.stash(str(directory), 2)
    job = api.jobs[JOB]
    job.update(status="failed", cmd=["python", "main.py", "--replace-clip", "2"])
    assert api._replacement_ended(JOB) and job["status"] == "completed"
    assert (directory / f"{JOB}_game_clip_2.mp4").read_bytes() == b"clip"
    job["cmd"] = ["python", "main.py"]
    assert not api._replacement_ended(JOB)


def test_a_resumed_or_replaced_job_keeps_its_uploaded_end_card(api):
    card = json.dumps({"asset_id": "a" * 32, "duration": 3})
    assert api._local_option("CLIP_ENDCARD_JSON", card)
    assert api._local_option("CLIP_ENDCARD_JSON", "")
    assert not api._local_option("CLIP_ENDCARD_JSON", json.dumps({"asset_id": "../x"}))
