"""Campaigns over the API: saved rules, uploaded files, and what a job receives."""
import asyncio
import io
import json
import shutil
import subprocess

import httpx
from PIL import Image
import pytest

import campaigns

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")
ROOT = "/api/local/clip-campaigns"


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

    async def valid_url(_url):
        return None

    async def probe(_url, **_kwargs):
        return {"duration": 1200, "max_height": 1080}
    monkeypatch.setattr(api, "_validate_source_url", valid_url)
    monkeypatch.setattr(api, "_probe_youtube_quality", probe)
    return api


@pytest.fixture
def media(tmp_path):
    ending = tmp_path / "ending.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x284:r=15:d=2", "-f", "lavfi", "-i", "sine=440:d=2",
                    "-c:v", "libx264", "-c:a", "aac", str(ending)], check=True)
    logo = io.BytesIO()
    Image.new("RGBA", (80, 30), (255, 0, 0, 200)).save(logo, format="PNG")
    return {"watermark": ("logo.png", logo.getvalue(), "image/png"), "ending": ("ending.mp4", ending.read_bytes(), "video/mp4")}


def saved(api, media):
    template = request(api, "GET", ROOT).json()["templates"][0]
    assert template["id"] == "autofeed-gta6" and template["missing"] == ["watermark", "ending"]
    settings = template["settings"]
    for kind, upload in media.items():
        response = request(api, "POST", f"{ROOT}/files/{kind}", files={"file": upload})
        assert response.status_code == 201, response.text
        settings[kind]["asset_id"] = response.json()["id"]
    response = request(api, "POST", ROOT, json={"name": "My AutoFeed", "settings": settings})
    assert response.status_code == 201, response.text
    assert response.json()["missing"] == []
    return response.json()


def submit(api, **options):
    return request(api, "POST", "/api/process", headers={"X-Gemini-Key": "test-key"},
                   json={"url": "https://www.youtube.com/watch?v=abcdefghijk", "acknowledged": True, **options})


def test_a_job_gets_its_own_copy_of_the_campaign(api, media, tmp_path):
    campaign = saved(api, media)
    response = submit(api, campaign_id=campaign["id"], target_clips=3, source_rights="campaign")
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    env = api.jobs[job_id]["env"]
    assert [float(env[name]) for name in ("CLIP_MIN_SECONDS", "CLIP_MAX_SECONDS", "CLIP_TARGET_MAX")] == [15, 30, 3]
    assert env["CLIP_CONTENT_TYPE"] == "gaming" and env["CLIP_SOURCE_RIGHTS"] == "campaign" and env["CLIP_QA"] == "1"
    spec = campaigns.parse(env[campaigns.OPTION])
    files = [tmp_path / "output" / job_id / record["file"] for record in spec["files"].values()]
    # A restart resumes with the same campaign, and another host never gets it.
    resume = json.loads((tmp_path / "output" / job_id / api._RESUME_FILE).read_text())
    assert campaigns.parse(resume["generation_options"][campaigns.OPTION]) == spec
    assert not api._remote_eligible(job_id, api._queue_mode.FREE_PRIORITY)
    # The library can change without touching the job.
    asset = campaign["settings"]["ending"]["asset_id"]
    assert request(api, "DELETE", f"{ROOT}/files/{asset}").status_code == 409
    assert request(api, "DELETE", f"{ROOT}/{campaign['id']}").status_code == 200
    assert request(api, "DELETE", f"{ROOT}/files/{asset}").status_code == 200
    assert all(path.is_file() for path in files)


def test_a_request_can_tighten_the_length_but_unfinished_campaigns_do_not_run(api, media):
    campaign = saved(api, media)
    job_id = submit(api, campaign_id=campaign["id"], clip_min_seconds=20, clip_max_seconds=28).json()["job_id"]
    assert float(api.jobs[job_id]["env"]["CLIP_MAX_SECONDS"]) == 28
    before = set(api.jobs)
    for options, text in (({"campaign_id": "autofeed-gta6"}, "watermark and ending"), ({"campaign_id": "nope"}, "no longer exists"),
                          ({"campaign_id": campaign["id"], "endcard_settings": {"text": "x"}}, "sets the ending itself"),
                          ({"source_rights": "mine"}, "source_rights")):
        response = submit(api, **options)
        assert response.status_code == 400 and text in response.text, response.text
    assert set(api.jobs) == before


def test_bad_files_names_and_origins_are_refused(api, media):
    for kind in media:
        response = request(api, "POST", f"{ROOT}/files/{kind}", files={"file": ("x", b"not media", "video/mp4")})
        assert response.status_code == 400
    assert request(api, "POST", f"{ROOT}/files/script", files={"file": media["ending"]}).status_code == 422
    assert request(api, "GET", f"{ROOT}/files/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert request(api, "GET", ROOT, headers={"Origin": "https://elsewhere.example"}).status_code == 403
    for settings in ({"surprise": 1}, {"min_seconds": 28, "max_seconds": 30}, {"watermark": {"asset_id": "../x"}}, {"ending": {"asset_id": "a" * 32}}):
        assert request(api, "POST", ROOT, json={"name": "x", "settings": settings}).status_code == 422


def test_cloud_has_no_campaigns(api, monkeypatch):
    monkeypatch.setattr(api, "BILLING_ENABLED", True)

    async def key(_request):
        return "test-key"
    monkeypatch.setattr(api, "resolve_gemini", key)
    assert submit(api, campaign_id="autofeed-gta6").status_code == 400


def test_the_selection_report_reaches_the_results(api):
    report = {"requested": 5, "delivered": 2, "message": "x"}
    assert api._result_notes({"selection": report}) == {"selection": report}
    assert api._result_notes({"selection": "x"}) == {} == api._result_notes({})


def test_an_edit_keeps_the_campaign_and_the_check_notices(api, media, tmp_path):
    """A clip's check runs again on its current file, with the caption given."""
    import endcard
    campaign = saved(api, media)
    import local_campaigns
    job_id = "11111111-1111-4111-8111-111111111111"
    directory = tmp_path / "output" / job_id
    directory.mkdir()
    body = directory / "gta_clip_1.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "mandelbrot=s=270x480:r=30", "-f", "lavfi", "-i", "sine=300",
                    "-t", "16", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(body)], check=True)
    spec = local_campaigns.snapshot(api.OUTPUT_DIR, directory, campaign["id"])
    layer = campaigns.layer(campaigns.parse(spec))
    served = endcard.append(body, layer)
    clip = {"start": 0, "end": 16, "video_url": f"/videos/{job_id}/{served.name}", "campaign": layer["campaign"], "endcard": layer,
            "video_description_for_tiktok": "hello"}
    (directory / "gta_metadata.json").write_text(json.dumps({"shorts": [clip], "output_format": "vertical", "transcript": {},
                                                             "generation": {"limits": [15, 30], "rights": "campaign"}}))
    api.jobs[job_id] = {"status": "completed", "output_dir": str(directory), "result": {"clips": [dict(clip)]}, "logs": [], "user_id": None}
    response = request(api, "POST", f"/api/clip/{job_id}/0/qa", json={})
    assert response.status_code == 200, response.text
    rows = {row["id"]: row["status"] for row in response.json()["qa"]["checks"]}
    assert rows["watermark"] == rows["ending_complete"] == rows["duration"] == "pass" and rows["caption:#ad"] == "fail"
    fixed = request(api, "POST", f"/api/clip/{job_id}/0/qa", json={"caption": "hello autofeed.ai #ad #gta6"}).json()["qa"]
    assert not [row for row in fixed["checks"] if row["status"] == "fail"], fixed
    stored = json.loads((directory / "gta_metadata.json").read_text())["shorts"][0]
    assert stored["video_description_for_tiktok"].endswith("#gta6") and stored["qa"] == fixed
    # An edit renders in a staging directory, where the campaign's files are not.
    staging = directory / ".edit-x"
    staging.mkdir()
    shutil.copyfile(body, staging / body.name)
    assert asyncio.run(api._apply_clip_bumpers(str(staging), body.name, clip)).startswith("endcard_")


def test_posting_a_campaign_clip_keeps_its_rules(monkeypatch, tmp_path):
    import uuid
    import httpx
    from fastapi.testclient import TestClient
    import app as api

    ident = str(uuid.uuid4())
    directory = tmp_path / ident
    directory.mkdir()
    (directory / "video_metadata.json").write_text(json.dumps({"shorts": [{"start": 0, "end": 2}]}))
    (directory / "endcard_ab12cd34_video_clip_1.mp4").write_bytes(b"fixture")
    spec = {"id": "x", "name": "Test", "files": {},
            "settings": campaigns.CampaignSettings(required_text=["autofeed.ai"], hashtags=["gta6"],
                                                   platforms=["tiktok", "youtube"]).model_dump()}
    clip = {"clip_index": 0, "video_url": f"/videos/{ident}/endcard_ab12cd34_video_clip_1.mp4", "campaign": spec}
    monkeypatch.setattr(api, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api, "jobs", {ident: {"status": "completed", "result": {"clips": [clip]}}})
    sent = []
    monkeypatch.setattr(api, "_post_video_blocking",
                        lambda _url, _headers, data, *rest: sent.append((data, rest)) or httpx.Response(202, json={"request_id": "r"}))
    client = TestClient(api.app)
    body = {"job_id": ident, "clip_index": 0, "api_key": "fixture", "user_id": "fixture", "description": "Crash!"}
    response = client.post("/api/social/post", json={**body, "platforms": ["tiktok"]})
    assert response.status_code == 200, response.text
    data, rest = sent[-1]
    assert data["tiktok_title"] == "Crash!\n\nautofeed.ai #ad #gta6"
    assert "endcard_ab12cd34_video_clip_1.mp4" in str(rest)    # the export with the sponsor's ending
    refused = client.post("/api/social/post", json={**body, "platforms": ["instagram"]})
    assert refused.status_code == 409 and "not for instagram" in refused.json()["detail"] and len(sent) == 1
    spec["settings"]["test_run"] = True
    refused = client.post("/api/social/post", json={**body, "platforms": ["tiktok"]})
    assert refused.status_code == 409 and "not for posting" in refused.json()["detail"] and len(sent) == 1
