"""Publishing through the user's own Postiz, against a fake Postiz public API."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

import postiz_publish as pz

JOB = "5b2e7c1d-4a3f-4e8b-9c0d-1e2f3a4b5c6d"
CHANNELS = [
    {"id": "yt1", "name": "My channel", "identifier": "youtube", "disabled": False, "profile": "me"},
    {"id": "tt1", "name": "TikTok me", "identifier": "tiktok", "disabled": False},
    {"id": "pin1", "name": "Pins", "identifier": "pinterest", "disabled": False},
    {"id": "off1", "name": "Old page", "identifier": "facebook", "disabled": True},
]


class FakePostiz:
    def __init__(self, post_status=200, post_answer=None):
        self.requests = []
        self.post_status = post_status
        self.post_answer = post_answer if post_answer is not None else [{"postId": "p1", "integration": "yt1"}]

    def __call__(self, request: httpx.Request):
        self.requests.append(request)
        if request.headers.get("authorization") != "secret-key":
            return httpx.Response(401, json={"msg": "Invalid API key"})
        path = request.url.path
        if path.endswith("/public/v1/integrations"):
            return httpx.Response(200, json=CHANNELS)
        if path.endswith("/public/v1/upload"):
            assert b'name="file"' in request.content
            return httpx.Response(201, json={"id": "m1", "path": "https://cdn.example/m1.mp4", "name": "clip.mp4"})
        if path.endswith("/public/v1/posts"):
            return httpx.Response(self.post_status, json=self.post_answer)
        return httpx.Response(404, json={"msg": "nope"})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))

    def posted(self):
        return json.loads(next(r for r in self.requests if r.url.path.endswith("/posts")).content)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("POSTIZ_API_KEY", "secret-key")
    monkeypatch.setenv("POSTIZ_URL", "https://postiz.example/api/")


@pytest.fixture
def clip_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00" * 64)
    return str(path)


def test_base_url_defaults_to_postiz_cloud(monkeypatch):
    assert pz.base_url() == "https://postiz.example/api"
    monkeypatch.setenv("POSTIZ_URL", "https://postiz.example/api/public/v1")
    assert pz.base_url() == "https://postiz.example/api"
    monkeypatch.delenv("POSTIZ_URL")
    assert pz.base_url() == pz.DEFAULT_BASE


def test_channels_say_which_can_be_posted_directly():
    fake = FakePostiz()
    found = pz.channels(fake.client())
    assert [(c["id"], c["direct"], c["disabled"]) for c in found] == [
        ("yt1", True, False), ("tt1", True, False), ("pin1", False, False), ("off1", True, True)]
    assert str(fake.requests[0].url) == "https://postiz.example/api/public/v1/integrations"


def test_a_wrong_key_is_a_clear_400(monkeypatch):
    monkeypatch.setenv("POSTIZ_API_KEY", "wrong")
    with pytest.raises(pz.PostizError) as err:
        pz.channels(FakePostiz().client())
    assert err.value.status == 400 and "API key" in str(err.value)


def test_publish_uploads_then_posts_with_each_platforms_settings(clip_file):
    fake = FakePostiz()
    result = pz.publish(clip_file, "clip.mp4", ["yt1", "tt1"], "Line one\nA <b> & c", "A title",
                        "now", client=fake.client())
    assert result == {"mode": "now", "channels": ["My channel", "TikTok me"], "post_ids": ["p1"]}
    body = fake.posted()
    assert body["type"] == "now" and body["shortLink"] is False and body["tags"] == []
    youtube, tiktok = body["posts"]
    assert youtube["integration"] == {"id": "yt1"}
    assert youtube["value"][0]["content"] == "<p>Line one</p><p>A &lt;b&gt; &amp; c</p>"
    assert youtube["value"][0]["image"] == [{"id": "m1", "path": "https://cdn.example/m1.mp4"}]
    assert youtube["settings"] == {"__type": "youtube", "title": "A title", "type": "public",
                                   "selfDeclaredMadeForKids": "no"}
    assert tiktok["settings"]["__type"] == "tiktok"
    assert tiktok["settings"]["privacy_level"] == "PUBLIC_TO_EVERYONE"
    assert tiktok["settings"]["content_posting_method"] == "DIRECT_POST"


def test_private_and_scheduled(clip_file):
    fake = FakePostiz()
    when = datetime.now(timezone.utc) + timedelta(days=1)
    pz.publish(clip_file, "clip.mp4", ["yt1"], "text", "t", "schedule", when, public=False, client=fake.client())
    body = fake.posted()
    assert body["type"] == "schedule"
    assert body["date"] == when.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    assert body["posts"][0]["settings"]["type"] == "private"


def test_a_channel_needing_postiz_settings_goes_only_as_a_draft(clip_file):
    fake = FakePostiz()
    with pytest.raises(pz.PostizError) as err:
        pz.publish(clip_file, "clip.mp4", ["pin1"], "text", "t", "now", client=fake.client())
    assert "draft" in str(err.value)
    assert not any(r.url.path.endswith("/upload") for r in fake.requests)  # refused before uploading
    pz.publish(clip_file, "clip.mp4", ["pin1"], "text", "t", "draft", client=fake.client())
    assert fake.posted()["posts"][0]["settings"] == {"__type": "pinterest"}


def test_unknown_disabled_and_past_dates_are_refused(clip_file):
    for ids, mode, when, words in (
        (["nope"], "now", None, "no longer connected"),
        (["off1"], "now", None, "disabled"),
        (["yt1"], "schedule", datetime.now(timezone.utc) - timedelta(minutes=1), "future"),
        (["yt1"], "schedule", None, "future"),
        ([], "now", None, "at least one"),
    ):
        with pytest.raises(pz.PostizError) as err:
            pz.publish(clip_file, "clip.mp4", ids, "t", "t", mode, when, client=FakePostiz().client())
        assert words in str(err.value) and err.value.status == 400


def test_postiz_validation_errors_reach_the_user(clip_file):
    fake = FakePostiz(post_status=400, post_answer={"provider": "x", "name": "My X", "error": "post is too long"})
    with pytest.raises(pz.PostizError) as err:
        pz.publish(clip_file, "clip.mp4", ["yt1"], "t", "t", "now", client=fake.client())
    assert "post is too long" in str(err.value) and err.value.status == 400


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@pytest.fixture
def api(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from starlette.testclient import TestClient

    directory = tmp_path / JOB
    directory.mkdir()
    (directory / "talk_clip_1.mp4").write_bytes(b"\x00" * 32)
    clip = {"video_url": f"/videos/{JOB}/talk_clip_1.mp4", "video_title_for_youtube_short": "Saved title",
            "video_description_for_instagram": "Saved caption"}
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(app, "BILLING_ENABLED", False)
    monkeypatch.setattr(app, "jobs", {JOB: {"status": "completed", "result": {"clips": [clip]}}})
    return app, TestClient(app.app)


def test_post_endpoint_sends_the_clip_file(api, monkeypatch):
    app, client = api
    seen = {}

    def fake_publish(file_path, filename, channel_ids, text, title, mode, when, public):
        seen.update(file=filename, ids=channel_ids, text=text, title=title, mode=mode, public=public)
        return {"mode": mode, "channels": ["My channel"], "post_ids": ["p1"]}
    monkeypatch.setattr(app.postiz_publish, "publish", fake_publish)
    response = client.post("/api/postiz/post", json={"job_id": JOB, "clip_index": 0, "channel_ids": ["yt1"]})
    assert response.status_code == 200, response.text
    assert seen == {"file": "talk_clip_1.mp4", "ids": ["yt1"], "text": "Saved caption",
                    "title": "Saved title", "mode": "now", "public": True}


def test_post_endpoint_errors(api, monkeypatch):
    app, client = api

    def refuse(*a, **k):
        raise pz.PostizError("Postiz refused the API key while listing channels: Invalid API key", 400)
    monkeypatch.setattr(app.postiz_publish, "publish", refuse)
    body = {"job_id": JOB, "clip_index": 0, "channel_ids": ["yt1"]}
    response = client.post("/api/postiz/post", json=body)
    assert response.status_code == 400 and "Invalid API key" in response.json()["detail"]
    assert client.post("/api/postiz/post", json={**body, "clip_index": 3}).status_code == 404
    assert client.post("/api/postiz/post", json={**body, "mode": "later"}).status_code == 422
    assert client.post("/api/postiz/post", json={**body, "channel_ids": []}).status_code == 422


def test_channels_endpoint_reports_setup(api, monkeypatch):
    app, client = api
    monkeypatch.delenv("POSTIZ_API_KEY")
    assert client.get("/api/postiz/channels").json() == {"configured": False, "channels": []}


def test_the_cloud_has_no_postiz_routes(api, monkeypatch):
    app, client = api
    monkeypatch.setattr(app, "BILLING_ENABLED", True)
    assert client.get("/api/postiz/channels").status_code == 404
    assert client.post("/api/postiz/post", json={"job_id": JOB, "clip_index": 0,
                                                 "channel_ids": ["yt1"]}).status_code == 404


def test_postiz_is_a_server_provider():
    local_settings = pytest.importorskip("local_settings")
    label, fields = local_settings.PROVIDERS["postiz"]
    assert fields["api_key"][0] == "POSTIZ_API_KEY" and fields["api_key"][2] is True
    assert fields["base_url"][0] == "POSTIZ_URL"


def test_job_processes_never_get_the_postiz_key():
    app = pytest.importorskip("app")
    assert "POSTIZ_API_KEY" in app.CHILD_ENV_DENYLIST


def test_a_campaign_clip_goes_only_to_the_campaigns_platforms(clip_file):
    fake = FakePostiz()
    with pytest.raises(pz.PostizError) as refused:
        pz.publish(clip_file, "clip.mp4", ["tt1", "pin1"], "text", "t", "now", client=fake.client(), platforms=["tiktok"])
    assert refused.value.status == 409 and "Pins" in str(refused.value)
    assert not any(r.url.path.endswith("/upload") for r in fake.requests)   # refused before the upload
    pz.publish(clip_file, "clip.mp4", ["tt1"], "text", "t", "now", client=fake.client(), platforms=["tiktok"])
