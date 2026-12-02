import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import HTTPException

from local_campaign_provider import Adapter, campaign_file, profile_id, public_post
from local_campaign_rewards import digest
from local_store import Store

CREATOR = "a" * 32
PROFILE = "creator_" + CREATOR
POST = "dQw4w9WgXcQ"
URL = "https://www.youtube.com/watch?v=" + POST


def setup(tmp_path, handler):
    store = Store(tmp_path)
    store.put("providers", "upload_post", {"values": {"api_key": "private-test-key"}})
    store.put("campaign_social_profiles", digest("profile", PROFILE), {"creator_id": CREATOR, "profile_id": PROFILE})
    store.put("campaign_provider_bindings", "request1", {"profile_id": PROFILE, "account_id": "channel1", "platform": "youtube", "request_id": "upload1"})
    return Adapter(lambda: tmp_path, transport=httpx.MockTransport(handler))


def profile_response():
    return httpx.Response(200, json={"profile": {"username": PROFILE, "social_accounts": {"youtube": {"username": "channel1"}}}})


def post_entry():
    return {"id": "request1", "request_id": "b6796678-9e56-4c33-b833-08e829dcbe27",
            "creator_id": CREATOR, "platform": "youtube", "provider_request_id": "upload1"}


def analytics(*, profile=PROFILE, source="api_uploaded", views=1500, **row):
    return {"success": True, "post": {"profile_username": profile, "source": source, "upload_timestamp": "2026-01-02 12:00:00"},
        "platforms": {"youtube": {"success": True, "platform_post_id": POST, "post_url": URL,
            "post_metrics_source": "platform_api", "post_metrics": {"views": views}, **row}}}


def test_profile_and_public_url_bindings():
    assert profile_id(CREATOR) == PROFILE
    with pytest.raises(HTTPException):
        profile_id("../someone")
    assert public_post("youtube", POST, URL) == URL
    for url in ("http://youtube.com/watch?v=" + POST, "https://attacker.example/watch?v=" + POST,
                "https://user@youtube.com/watch?v=" + POST, "https://youtube.com/watch?v=aaaaaaaaaaa"):
        with pytest.raises((ValueError, HTTPException)):
            public_post("youtube", POST, url)


def test_campaign_file_refuses_path_escape_and_symlink(tmp_path):
    job = "12345678-1234-1234-1234-123456789abc"
    directory = tmp_path / job
    directory.mkdir()
    video = directory / "clip_1.mp4"
    video.write_bytes(b"sample")
    clip = {"job_id": job, "filename": "clip_1.mp4"}
    assert campaign_file(tmp_path, clip) == video
    with pytest.raises(HTTPException):
        campaign_file(tmp_path, {**clip, "filename": "../other.mp4"})
    video.unlink()
    other = tmp_path / "other.mp4"
    other.write_bytes(b"sample")
    video.symlink_to(other)
    with pytest.raises(HTTPException):
        campaign_file(tmp_path, clip)


def test_provider_never_follows_redirect_or_exposes_response_secret(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(302, headers={"Location": "https://attacker.example/key"}, text="private-test-key")
    adapter = setup(tmp_path, handler)
    with pytest.raises(HTTPException) as error:
        asyncio.run(adapter.get_profile(PROFILE))
    assert error.value.status_code == 502
    assert "private-test-key" not in str(error.value.detail)
    assert len(calls) == 1 and calls[0].url.host == "api.upload-post.com"


@pytest.mark.parametrize("fallback,skipped,expected", [(True, False, "pending"), (False, True, "failed"), (False, False, "completed")])
def test_status_drafts_skips_and_verified_publication(tmp_path, fallback, skipped, expected):
    def handler(request):
        if "/users/" in request.url.path:
            return profile_response()
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "completed", "external_id": "campaign_request1",
                "results": [{"platform": "youtube", "success": True, "fallback_to_inbox": fallback, "skipped": skipped}]})
        return httpx.Response(200, json=analytics(**({"platform_post_id": None, "post_url": None} if fallback else {})))
    result = asyncio.run(setup(tmp_path, handler).post_status(post_entry()))
    assert result["status"] == expected
    if expected == "completed":
        assert result["post_id"] == POST and result["baseline_views"] == 1500
        assert result["published_at"].endswith("+00:00")


def test_completed_inbox_draft_can_resolve_after_creator_publishes(tmp_path):
    published = False
    def handler(request):
        if "/users/" in request.url.path:
            return profile_response()
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "completed", "results": [
                {"platform": "youtube", "success": True, "fallback_to_inbox": True}]})
        return httpx.Response(200, json=analytics(**({} if published else {"platform_post_id": None, "post_url": None})))
    adapter = setup(tmp_path, handler)
    assert asyncio.run(adapter.post_status(post_entry()))["status"] == "pending"
    published = True
    result = asyncio.run(adapter.post_status(post_entry()))
    assert result["status"] == "completed"
    assert result["publication_time_method"] == "first_public_confirmation"
    assert datetime.fromisoformat(result["published_at"]) > datetime.now(timezone.utc) - timedelta(seconds=10)


def test_analytics_cross_profile_and_account_replacement_are_refused(tmp_path):
    def handler(request):
        if "/users/" in request.url.path:
            return profile_response()
        return httpx.Response(200, json=analytics(profile="another_creator"))
    adapter = setup(tmp_path, handler)
    entry = {**post_entry(), "request_id": "request1", "provider_post_id": POST, "post_url": URL}
    with pytest.raises(ValueError, match="another creator"):
        asyncio.run(adapter.metrics(entry))
    def replacement(request):
        return httpx.Response(200, json={"profile": {"username": PROFILE, "social_accounts": {"youtube": {"username": "different_channel"}}}})
    with pytest.raises(ValueError, match="destination account changed"):
        asyncio.run(setup(tmp_path, replacement).metrics(entry))


def test_total_views_never_become_organic_earnings_evidence(tmp_path):
    def handler(request):
        if "/users/" in request.url.path:
            return profile_response()
        assert request.url.params["user"] == PROFILE
        assert request.url.params["platform_post_id"] == POST
        return httpx.Response(200, json=analytics(source="organic"))
    entry = {**post_entry(), "request_id": "request1", "provider_post_id": POST, "post_url": URL}
    observation = asyncio.run(setup(tmp_path, handler).metrics(entry))
    assert observation["total_views"] == 1500
    assert observation["method"] == "provider_observed"
    assert "eligible_organic_views" not in observation


def test_publish_uses_creator_binding_and_stable_reference(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        if "/users/" in request.url.path:
            return profile_response()
        body = request.read().decode()
        assert PROFILE in body and "untrusted_profile" not in body
        assert "campaign_request1" in body and "DIRECT_POST" not in body
        assert 'name="scheduled_date"' in body
        return httpx.Response(200, json={"success": True, "job_id": "scheduled1"})
    adapter = setup(tmp_path, handler)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"sample")
    entry = {**post_entry(), "profile_id": "untrusted_profile", "campaign_id": "campaign1", "title": "Title",
             "caption": "Caption", "scheduled_requested": True,
             "scheduled_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()}
    clip = {"creator_id": CREATOR, "campaign_id": "campaign1"}
    assert asyncio.run(adapter.publish(clip, entry, video)) == {"request_id": "scheduled:scheduled1"}
    assert len(calls) == 2
    binding = Store(tmp_path).get("campaign_provider_bindings", "request1")
    assert binding["account_id"] == "channel1"


def test_immediate_publish_omits_past_schedule_and_stale_schedule_is_held(tmp_path):
    uploads = []
    def handler(request):
        if "/users/" in request.url.path:
            return profile_response()
        body = request.read().decode()
        assert 'name="scheduled_date"' not in body
        assert 'name="timezone"' not in body
        uploads.append(request)
        return httpx.Response(200, json={"request_id": "upload1"})
    adapter = setup(tmp_path, handler)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"sample")
    entry = {**post_entry(), "campaign_id": "campaign1", "title": "Title", "caption": "Caption",
             "scheduled_requested": False, "scheduled_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()}
    clip = {"creator_id": CREATOR, "campaign_id": "campaign1"}
    assert asyncio.run(adapter.publish(clip, entry, video)) == {"request_id": "upload1"}
    with pytest.raises(HTTPException, match="scheduled publishing time"):
        asyncio.run(adapter.publish(clip, {**entry, "scheduled_requested": True}, video))
    assert len(uploads) == 1


def test_profile_connection_verifies_profile_then_scopes_hosted_link(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.path.endswith("generate-jwt"):
            body = json.loads(request.content)
            assert body["platforms"] == ["youtube", "instagram", "tiktok"]
            assert body["show_calendar"] is False and body["username"] == PROFILE
            return httpx.Response(200, json={"access_url": "https://app.upload-post.com/connect?token=private"})
        if request.method == "POST":
            return httpx.Response(409)
        return profile_response()
    adapter = setup(tmp_path, handler)
    Store(tmp_path).put("marketplace_settings", "public", {"public_base_url": "https://rewards.example"})
    result = asyncio.run(adapter.connect_profile(CREATOR))
    assert result["profile_id"] == PROFILE and len(calls) == 3
