"""The clip editor's ``input_filename`` names one of that clip's own files.

The editor actions (AI edit, effects, captions, caption removal, hook, dub)
are priced by the clip, so the file they work on has to be the clip's clean
reframe or a derivation of it: never the job's source, an upload, a scratch
file or another clip's file (``app._clip_input_file``)."""

import asyncio
import json

import httpx
import pytest
from fastapi import HTTPException

app_module = pytest.importorskip("app")

JOB_ID = "clip-input-file-test-job"

ACCEPTED = [
    "t_clip_1.mp4", "subtitled_5_t_clip_1.mp4", "hooked_7_t_clip_1.mp4", "hook_t_clip_1.mp4",
    "recut_1700000000_a1b2c3_t_clip_1.mp4", "recut_1700000000_t_clip_1.mp4",
    "edited_t_clip_1.mp4", "translated_es_t_clip_1.mp4", "translated_fil_t_clip_1.mp4",
    "wm_t_clip_1.mp4", "wm_subtitled_5_hooked_7_recut_1_abcdef_t_clip_1.mp4",
    "subtitled_9_edited_subtitled_5_t_clip_1.mp4", "t_clip_1.mp4?v=3",
    "/videos/" + JOB_ID + "/subtitled_5_t_clip_1.mp4",
]

REFUSED = [
    "source.mp4", "t.mp4", "pending_abc_t_clip_1.mp4", "temp_t_clip_1.mp4",
    "temp_input_x_t_clip_1.mp4", "t_clip_2.mp4", "subtitled_5_t_clip_2.mp4", "t_clip_11.mp4",
    "x_t_clip_1.mp4", "subtitled_t_clip_1.mp4", "translated_e1_t_clip_1.mp4",
    "t_clip_1.mp4.part", "t_metadata.json", ".owner", "", "wm_", "subtitled_5_source.mp4",
]


@pytest.fixture()
def job(tmp_path, monkeypatch):
    out_root = tmp_path / "output"
    job_dir = out_root / JOB_ID
    job_dir.mkdir(parents=True)
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(out_root))
    clips = [{"start": 10.0 * i, "end": 10.0 * i + 30,
              "video_url": f"/videos/{JOB_ID}/t_clip_{i + 1}.mp4"} for i in range(2)]
    for name in ("t_clip_1.mp4", "t_clip_2.mp4", "source.mp4", "temp_t_clip_1.mp4"):
        (job_dir / name).write_bytes(b"video")
    (job_dir / "t_metadata.json").write_text(json.dumps(
        {"shorts": [dict(c) for c in clips],
         "transcript": {"language": "en", "segments": [
             {"start": 0, "end": 1, "text": "hi", "words": [{"word": "hi", "start": 0, "end": 1}]}]}}))
    app_module.jobs[JOB_ID] = {"status": "completed", "logs": [], "user_id": None,
                               "result": {"clips": clips, "cost_analysis": {}}}
    try:
        yield job_dir
    finally:
        app_module.jobs.pop(JOB_ID, None)


@pytest.mark.parametrize("name", ACCEPTED)
def test_the_clips_own_files_are_accepted(job, name):
    got = app_module._clip_input_file(JOB_ID, 0, name)
    assert got.endswith("t_clip_1.mp4") and "/" not in got and "?" not in got


@pytest.mark.parametrize("name", REFUSED)
def test_anything_else_is_a_400(job, name):
    with pytest.raises(HTTPException) as e:
        app_module._clip_input_file(JOB_ID, 0, name)
    assert e.value.status_code == 400


def test_a_negative_index_names_no_clip(job):
    with pytest.raises(HTTPException):
        app_module._clip_input_file(JOB_ID, -1, "t_clip_0.mp4")


def test_a_job_without_metadata_is_a_404(job):
    (job / "t_metadata.json").unlink()
    with pytest.raises(HTTPException) as e:
        app_module._clip_input_file(JOB_ID, 0, "t_clip_1.mp4")
    assert e.value.status_code == 404


def _post(path, body, headers=None):
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            return await c.post(path, json=body, headers=headers or {})
    return asyncio.run(_do())


ENDPOINTS = [
    ("/api/edit", {}, {"X-Gemini-Key": "k"}),
    ("/api/effects/generate", {}, {"X-Gemini-Key": "k"}),
    ("/api/subtitle", {}, {}),
    ("/api/subtitle/remove", {}, {}),
    ("/api/hook", {"text": "Hello"}, {}),
    ("/api/translate", {"target_language": "es"}, {"X-ElevenLabs-Key": "k"}),
]


@pytest.mark.parametrize("path,extra,headers", ENDPOINTS)
@pytest.mark.parametrize("name", ["source.mp4", "t_clip_2.mp4", "temp_t_clip_1.mp4"])
def test_every_editor_action_refuses_a_file_of_something_else(job, monkeypatch, path, extra,
                                                             headers, name):
    def _never(*a, **k):
        pytest.fail("the action ran on a file that is not the clip's")
    for attr in ("VideoEditor", "add_hook_to_video", "burn_subtitles", "translate_video"):
        monkeypatch.setattr(app_module, attr, _never)
    r = _post(path, {"job_id": JOB_ID, "clip_index": 0, "input_filename": name, **extra}, headers)
    assert r.status_code == 400, (path, r.status_code, r.text)
    assert r.json()["detail"] == "input_filename is not a file of this clip."


def test_subtitle_remove_takes_a_derived_name(job):
    (job / "subtitled_5_t_clip_1.mp4").write_bytes(b"captioned")
    r = _post("/api/subtitle/remove", {"job_id": JOB_ID, "clip_index": 0,
                                       "input_filename": "subtitled_5_t_clip_1.mp4"})
    assert r.status_code == 200, r.text
    assert r.json()["new_video_url"] == f"/videos/{JOB_ID}/t_clip_1.mp4"


def test_clip_mode_ignores_a_name_outside_the_chain(job):
    clip = {"video_url": f"/videos/{JOB_ID}/t_clip_1.mp4"}
    served = app_module._served_clip_file(
        app_module.jobs[JOB_ID], str(job), "t", clip, 0, "temp_t_clip_1.mp4")
    assert served == "t_clip_1.mp4"
