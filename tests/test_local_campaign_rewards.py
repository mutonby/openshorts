"""Native campaign provenance, isolated creator routes, and conservative rewards."""
import asyncio
from datetime import timedelta
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

import local_campaign_rewards as native
import local_marketplace_public as public
from local_marketplace_payments import fingerprint
from local_store import Store


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_test_example")
    monkeypatch.setattr("local_marketplace.public_url", lambda value: value)
    now = native.utc()
    store = Store(tmp_path)
    creator = {"id": "a"*32, "username": "creator_one", "display_name": "Example creator", "created_at": native.iso(now)}
    campaign = {"id": "c"*32, "title": "Campaign", "brief": "Example", "platforms": ["youtube", "tiktok"],
                "currency": "usd", "reward_cents": 150, "budget_cents": 10000, "funded_cents": 10000,
                "committed_cents": 0, "public": True, "status": "open", "created_at": native.iso(now),
                "payment_key_fingerprint": fingerprint("sk_test_example"),
                "reward_policy": native.RewardPolicy(source_url="https://youtu.be/abcdefghijk", rights_granted=True,
                    rights_grant="Creators may clip this source", disclaimer="#ad").model_dump(mode="json")}
    store.put("creators", creator["id"], creator)
    store.put("campaigns", campaign["id"], campaign)
    store.put("marketplace_settings", "public", {"public_enabled": True, "native_enabled": True,
        "public_base_url": "https://creators.example"})
    store.put("campaign_native_capabilities", "worker", {"clipping_configured": True,
        "publishing_configured": True, "metrics_configured": True, "checked_at": native.iso()})
    return native.Rewards(lambda: tmp_path), store, creator, campaign, now


def clip_body(**kwargs):
    return native.ClipRequest(request_id=uuid4(), rights_acknowledged=True, **kwargs)


def make_clip(setup):
    rewards, store, creator, campaign, now = setup
    request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    job_id = str(uuid4())
    request.update(status="processing", job_id=job_id)
    store.put("campaign_clip_requests", request["id"], request)
    return rewards.register_clip(request["id"], job_id,
        {"clip_index": 0, "video_url": f"/videos/{job_id}/subtitled_0_clip_1.mp4", "title": "Clip"}, now=now)


def make_post(setup, baseline=0, time_method="provider_reported"):
    rewards, store, creator, _, now = setup
    clip = make_clip(setup)
    request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
        platform="youtube", organic_rules_acknowledged=True), now=now)
    request.update(status="publishing", provider_request_id="provider_request")
    store.put("campaign_post_requests", request["id"], request)
    return rewards.register_post(request["id"], {"post_id": "lmnopqrstuv", "post_url": "https://youtube.com/shorts/lmnopqrstuv",
        "published_at": native.iso(now), "baseline_views": baseline, "publication_time_method": time_method}, now=now)


def test_provider_adapter_publication_completes_native_worker_request(setup, tmp_path):
    """Exercise the actual adapter/worker contract, rather than matching stubs."""
    from local_campaign_provider import Adapter
    rewards, store, creator, _, now = setup
    clip = make_clip(setup)
    request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(),
        clip_id=clip["id"], platform="youtube", organic_rules_acknowledged=True), now=now)
    profile = "creator_" + creator["id"]
    store.put("providers", "upload_post", {"values": {"api_key": "test-publishing-key"}})
    store.put("campaign_social_profiles", native.digest("profile", profile),
              {"creator_id": creator["id"], "profile_id": profile})
    uploads = []
    def provider_call(call):
        if "/users/" in call.url.path:
            return httpx.Response(200, json={"profile": {"username": profile,
                "social_accounts": {"youtube": {"username": "test-channel"}}}})
        if call.url.path.endswith("/upload"):
            uploads.append(call)
            return httpx.Response(200, json={"request_id": "provider_request"})
        if call.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "completed",
                "external_id": "campaign_" + request["id"],
                "results": [{"platform": "youtube", "success": True}]})
        return httpx.Response(200, json={"success": True, "post": {"profile_username": profile},
            "platforms": {"youtube": {"success": True, "platform_post_id": "lmnopqrstuv",
                "post_url": "https://youtube.com/shorts/lmnopqrstuv", "published_at": native.iso(now),
                "post_metrics_source": "platform_api", "post_metrics": {"views": 42}}}})
    adapter = Adapter(lambda: tmp_path, transport=httpx.MockTransport(provider_call))
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"synthetic provider upload fixture")
    async def publish(record, queued):
        return await adapter.publish(record, queued, path)
    runner = native.Runner(rewards, publish=publish, post_status=adapter.post_status,
        enabled=lambda: True, capabilities=lambda: {"clipping_configured": False,
            "publishing_configured": True, "metrics_configured": False})
    async def run():
        await runner.tick()
        await runner.tick()
    asyncio.run(run())
    completed = store.get("campaign_post_requests", request["id"])
    assert completed["status"] == "completed"
    post = store.get("campaign_native_posts", completed["tracked_post_id"])
    assert post["publication_time_method"] == "provider_reported"
    assert post["baseline_views"] == 42
    assert len(uploads) == 1


def observation(setup, views, *, method="owner_reviewed", event_id=None, **kwargs):
    now = setup[-1]
    return native.Observation(event_id=event_id or uuid4().hex, observed_at=now+timedelta(minutes=1), total_views=views,
        eligible_organic_views=views if method != "provider_observed" else None, method=method, **kwargs)


def test_source_policy_and_windows_are_explicit():
    assert native.canonical_source("https://youtu.be/abcdefghijk") == "https://www.youtube.com/watch?v=abcdefghijk"
    for source in ("http://example.com/video", "https://user:secret@example.com/video", "https://youtube.com/watch?v=bad"):
        with pytest.raises(ValueError):
            native.canonical_source(source)
    with pytest.raises(ValidationError):
        native.RewardPolicy(source_url="https://example.com/video", rights_grant="Example rights")
    for window in ({"source_end": 30}, {"source_end": 700}, {"source_start": 500, "source_end": 100}):
        with pytest.raises(ValidationError):
            clip_body(**window)


def test_request_clip_is_idempotent_bound_and_limited(setup):
    rewards, _, creator, campaign, now = setup
    body = clip_body()
    first = rewards.request_clip(creator["id"], campaign["id"], body, now=now)
    assert rewards.request_clip(creator["id"], campaign["id"], body, now=now) == first
    with pytest.raises(HTTPException) as error:
        rewards.request_clip(creator["id"], campaign["id"], body.model_copy(update={"source_end": 500}), now=now)
    assert error.value.status_code == 409
    with pytest.raises(HTTPException):
        rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    assert first["source_url"] == campaign["reward_policy"]["source_url"]


@pytest.mark.parametrize("state", ["closed", "ended", "inactive", "budget_exhausted"])
def test_closed_campaign_states_reject_requests(setup, state):
    rewards, store, creator, campaign, now = setup
    if state == "closed": campaign["status"] = "closed"
    if state == "ended": campaign["reward_policy"]["ends_at"] = native.iso(now-timedelta(seconds=1))
    if state == "inactive": campaign["created_at"] = native.iso(now-timedelta(days=31))
    if state == "budget_exhausted": campaign["committed_cents"] = 10000
    store.put("campaigns", campaign["id"], campaign)
    assert native.campaign_state(campaign, now) == state
    with pytest.raises(HTTPException):
        rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)


def test_proof_requires_request_bound_job_and_project_mp4(setup):
    rewards, store, _, _, _ = setup
    clip = make_clip(setup)
    request = store.get("campaign_clip_requests", clip["request_id"])
    for bad in ("../outside.mp4", ".hidden.mp4", "nested/file.mp4", "movie.webm"):
        with pytest.raises(ValueError):
            rewards.register_clip(request["id"], request["job_id"], {"video_url": f"/videos/{request['job_id']}/{bad}"})
    with pytest.raises((HTTPException, ValueError)):
        rewards.register_clip(request["id"], str(uuid4()), {"video_url": f"/videos/{request['job_id']}/clip.mp4"})
    assert clip["video_url"].startswith("/api/marketplace/native/")


def test_used_campaign_policy_cannot_change(setup):
    rewards, _, creator, campaign, now = setup
    rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    assert rewards.save_policy(campaign["id"], campaign["reward_policy"])
    with pytest.raises(HTTPException):
        rewards.save_policy(campaign["id"], {**campaign["reward_policy"], "rate_cents_per_1000": 999})


def test_post_provenance_disclaimer_replay_and_schedule(setup):
    rewards, store, creator, _, now = setup
    clip = make_clip(setup)
    body = native.PostRequest(request_id=uuid4(), clip_id=clip["id"], platform="youtube", title="Title",
        caption="Caption", organic_rules_acknowledged=True, scheduled_at=now+timedelta(hours=1))
    first = rewards.request_post(creator["id"], body, now=now)
    assert first["caption"] == "Caption\n\n#ad"
    assert rewards.request_post(creator["id"], body, now=now+timedelta(days=2)) == first
    with pytest.raises(HTTPException):
        rewards.request_post(creator["id"], body.model_copy(update={"title": "Changed"}), now=now)
    for patch in ({"platform": "instagram"}, {"scheduled_at": now+timedelta(days=8)}, {"organic_rules_acknowledged": False}):
        with pytest.raises(HTTPException):
            rewards.request_post(creator["id"], body.model_copy(update={"request_id": uuid4(), **patch}), now=now)
    creator["disabled"] = True
    store.put("creators", creator["id"], creator)
    with pytest.raises(HTTPException):
        rewards.request_post(creator["id"], body.model_copy(update={"request_id": uuid4(), "platform": "tiktok"}), now=now)


def test_registration_rejects_old_or_future_posts(setup):
    rewards, store, _, _, now = setup
    post = make_post(setup)
    for stamp in (now-timedelta(days=1), now+timedelta(days=1)):
        with pytest.raises((HTTPException, ValueError)):
            rewards.register_post(post["request_id"], {"post_id": "zzzzzzzzzzz", "post_url": "https://youtube.com/shorts/zzzzzzzzzzz", "published_at": native.iso(stamp)}, now=now)
    request = store.get("campaign_post_requests", post["request_id"])
    request["status"] = "requested"
    store.put("campaign_post_requests", request["id"], request)
    with pytest.raises(HTTPException):
        rewards.register_post(request["id"], {"post_id": "zzzzzzzzzzz", "post_url": "https://youtube.com/shorts/zzzzzzzzzzz", "published_at": native.iso(now)}, now=now)


def test_provider_totals_never_attest_organic_or_accrue(setup):
    rewards, _, _, _, now = setup
    post = make_post(setup)
    result = rewards.observe(post["id"], observation(setup, 10000, method="provider_observed"), now=now+timedelta(minutes=2))
    assert result["earning"] is None and result["post"]["eligibility"] == "pending"
    with pytest.raises(ValidationError):
        native.Observation(event_id="event", observed_at=now, total_views=10000, eligible_organic_views=10000)
    with pytest.raises(HTTPException) as error:
        rewards.observe(post["id"], observation(setup, 10000, method="trusted_provider_organic"), now=now+timedelta(minutes=2))
    assert error.value.status_code == 403


def test_threshold_cpm_deltas_replay_and_hold(setup):
    rewards, store, creator, campaign, now = setup
    post = make_post(setup)
    low = rewards.observe(post["id"], observation(setup, 999), now=now+timedelta(minutes=2))
    assert not low["counted"]
    event = observation(setup, 1200)
    first = rewards.observe(post["id"], event, now=now+timedelta(minutes=2))
    assert first["earning"]["amount_cents"] == 120
    assert rewards.observe(post["id"], event, now=now+timedelta(minutes=2)) == first
    second = rewards.observe(post["id"], observation(setup, 1700), now=now+timedelta(minutes=2))
    assert second["earning"]["amount_cents"] == 50
    assert store.get("campaigns", campaign["id"])["committed_cents"] == 170
    with pytest.raises(HTTPException):
        native.eligible_batch(rewards.output_dir(), creator["id"], "usd", now=now+timedelta(days=1))
    assert len(store.all("earnings")) == 2


def test_unknown_baseline_prevents_retroactive_rewards(setup):
    rewards, _, _, _, now = setup
    post = make_post(setup, baseline=None)
    first = rewards.observe(post["id"], observation(setup, 20000), now=now+timedelta(minutes=2))
    assert first["post"]["baseline_views"] == 20000 and first["earning"] is None
    later = rewards.observe(post["id"], observation(setup, 22000), now=now+timedelta(minutes=2))
    assert later["earning"]["amount_cents"] == 200


def test_budget_caps_are_atomic_and_fixed_rewards_only_pay_once(setup):
    rewards, store, _, campaign, now = setup
    campaign["reward_policy"]["mode"] = "fixed"
    campaign["budget_cents"] = campaign["funded_cents"] = 120
    store.put("campaigns", campaign["id"], campaign)
    post = make_post(setup)
    first = rewards.observe(post["id"], observation(setup, 1200), now=now+timedelta(minutes=2))
    assert first["earning"]["amount_cents"] == 120
    later = rewards.observe(post["id"], observation(setup, 10000), now=now+timedelta(minutes=2))
    assert later["earning"] is None


@pytest.mark.parametrize("flag", ["private", "paid", "correction"])
def test_ineligible_or_corrected_counts_hold_unpaid_earnings(setup, flag):
    rewards, store, _, _, now = setup
    post = make_post(setup)
    rewards.observe(post["id"], observation(setup, 2000), now=now+timedelta(minutes=2))
    kwargs = {"public": False} if flag == "private" else {"paid_views_detected": True} if flag == "paid" else {}
    result = rewards.observe(post["id"], observation(setup, 1500 if flag == "correction" else 2000, **kwargs), now=now+timedelta(minutes=2))
    assert result["post"]["eligibility"] in ("held", "rejected")
    assert all(earning["payment_hold"] for earning in store.all("earnings"))
    with pytest.raises(HTTPException):
        rewards.review(post["id"], "approved")


def test_older_paid_observation_still_blocks_rewards(setup):
    rewards, store, _, _, now = setup
    post = make_post(setup)
    newer = observation(setup, 2000).model_copy(update={"observed_at": now+timedelta(minutes=2)})
    rewards.observe(post["id"], newer, now=now+timedelta(minutes=3))
    rewards.observe(post["id"], observation(setup, 1500, paid_views_detected=True), now=now+timedelta(minutes=3))
    assert store.get("submissions", post["id"])["status"] == "rejected"
    assert store.all("earnings")[0]["payment_hold"]


def test_outside_tracking_window_cannot_accrue(setup):
    rewards, _, _, _, now = setup
    post = make_post(setup)
    event = observation(setup, 100000).model_copy(update={"observed_at": now+timedelta(days=31)})
    assert rewards.observe(post["id"], event, now=now+timedelta(days=32))["earning"] is None


def test_batch_threshold_exact_quote_and_stale_review(setup):
    rewards, _, creator, _, now = setup
    post = make_post(setup)
    rewards.observe(post["id"], observation(setup, 20000), now=now+timedelta(minutes=2))
    fresh = observation(setup, 20000, method="provider_observed").model_copy(update={"observed_at": now+timedelta(days=6)})
    rewards.observe(post["id"], fresh, now=now+timedelta(days=6))
    quote = native.eligible_batch(rewards.output_dir(), creator["id"], "usd", now=now+timedelta(days=6))
    assert quote["amount_cents"] == 2000 and len(quote["earning_ids"]) == 1
    assert native.validate_batch(rewards.output_dir(), quote, now=now+timedelta(days=6)) == quote
    with pytest.raises(HTTPException):
        native.validate_batch(rewards.output_dir(), {**quote, "amount_cents": 2500}, now=now+timedelta(days=6))
    rewards.review(post["id"], "held")
    with pytest.raises(HTTPException):
        native.validate_batch(rewards.output_dir(), quote, now=now+timedelta(days=6))


def test_batch_rejects_stale_visibility_observation(setup):
    rewards, _, creator, _, now = setup
    post = make_post(setup)
    rewards.observe(post["id"], observation(setup, 20000), now=now+timedelta(minutes=2))
    with pytest.raises(HTTPException):
        native.eligible_batch(rewards.output_dir(), creator["id"], "usd", now=now+timedelta(days=6))


def test_runner_disabled_and_recovery_never_repeat_uncertain_creation(setup):
    rewards, store, creator, campaign, now = setup
    request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    calls = []
    async def submit(body):
        calls.append(body)
        raise OSError("Ambiguous connection")
    async def status(job):
        return {"status": "processing"}
    async def run():
        runner = native.Runner(rewards, submit=submit, job_status=status)
        await runner.tick()
        assert not calls
        runner.enabled = lambda: True
        await runner.tick()
        assert store.get("campaign_clip_requests", request["id"])["status"] == "unconfirmed"
        await runner.tick()
        assert len(calls) == 1
        row = store.get("campaign_clip_requests", request["id"])
        row["status"] = "submitting"
        store.put("campaign_clip_requests", row["id"], row)
        restarted = native.Runner(rewards, submit=submit, job_status=status, enabled=lambda: True)
        await restarted.tick()
        assert len(calls) == 1
        assert store.get("campaign_clip_requests", row["id"])["status"] == "unconfirmed"
    asyncio.run(run())


def test_runner_clips_are_source_bound_and_owner_processed(setup):
    rewards, store, creator, campaign, now = setup
    request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    job = str(uuid4())
    calls = []
    async def submit(body):
        calls.append(body)
        return {"job_id": job}
    async def status(job_id):
        return {"status": "completed", "result": {"clips": [{"clip_index": 0, "video_url": f"/videos/{job_id}/clip_1.mp4"}]}}
    async def run():
        runner = native.Runner(rewards, submit=submit, job_status=status, enabled=lambda: True)
        await runner.tick()
        await runner.tick()
    asyncio.run(run())
    assert len(calls) == 1 and calls[0]["url"] == campaign["reward_policy"]["source_url"]
    assert calls[0]["target_clips"] == 1
    assert store.get("campaign_clip_requests", request["id"])["status"] == "completed"
    assert len(store.all("campaign_clips")) == 1


def test_runner_connections_enforce_creator_profile_binding(setup):
    rewards, store, creator, _, _ = setup
    ident = uuid4().hex
    store.put("campaign_social_requests", ident, {"id": ident, "creator_id": creator["id"], "status": "requested", "created_at": native.iso()})
    async def connect(creator_id):
        return {"profile_id": "creator_"+"b"*32, "url": "https://connect.example/account"}
    async def pending(*args):
        return {"status": "pending"}
    runner = native.Runner(rewards, connect_profile=connect, publish=pending, post_status=pending, enabled=lambda: True)
    asyncio.run(runner.tick())
    assert store.get("campaign_social_requests", ident)["status"] == "unconfirmed"
    assert not store.all("campaign_social_profiles")


def test_runner_successful_post_registers_once_and_observes_totals(setup):
    rewards, store, creator, _, _ = setup
    clip = make_clip(setup)
    request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"], platform="youtube", organic_rules_acknowledged=True))
    profile = "creator_"+creator["id"]
    store.put("campaign_social_profiles", native.digest("profile", profile), {"creator_id": creator["id"], "profile_id": profile})
    calls = []
    async def publish(clip_record, post_request):
        calls.append(post_request["id"])
        assert post_request["profile_id"] == profile
        return {"request_id": "provider_ref"}
    async def status(post_request):
        return {"status": "completed", "post_id": "lmnopqrstuv", "post_url": "https://youtube.com/shorts/lmnopqrstuv", "published_at": native.iso(), "baseline_views": 0}
    async def metrics(post):
        return {"event_id": "metric", "observed_at": native.iso(), "total_views": 2000, "method": "provider_observed"}
    async def connect(creator_id):
        raise AssertionError("No connection requested")
    async def run():
        runner = native.Runner(rewards, publish=publish, post_status=status, connect_profile=connect, metrics=metrics, enabled=lambda: True)
        await runner.tick()
        await runner.tick()
    asyncio.run(run())
    assert calls == [request["id"]]
    assert len(store.all("campaign_native_posts")) == 1
    assert not store.all("earnings")


def test_runner_refreshes_unpaid_visibility_after_tracking_window(setup):
    rewards, store, _, _, now = setup
    post = make_post(setup)
    rewards.observe(post["id"], observation(setup, 20000), now=now+timedelta(minutes=2))
    post = store.get("campaign_native_posts", post["id"])
    post["tracking_ends_at"] = native.iso(now-timedelta(days=1))
    post["observed_at"] = native.iso(now-timedelta(minutes=1))
    store.put("campaign_native_posts", post["id"], post)
    calls = []
    async def metrics(value):
        calls.append(value["id"])
        return {"event_id": "private", "observed_at": native.iso(), "total_views": 20000, "public": False, "method": "provider_observed"}
    asyncio.run(native.Runner(rewards, metrics=metrics, enabled=lambda: True).tick())
    assert calls == [post["id"]]
    assert store.all("earnings")[0]["payment_hold"]


def portal_app(setup):
    rewards, _, _, _, _ = setup
    app = FastAPI()
    app.include_router(public.build_public_router(rewards.output_dir))
    app.include_router(native.build_public_router(rewards.output_dir))
    app.include_router(native.build_owner_router(rewards.output_dir))
    return app


async def authenticate(client, setup):
    _, store, creator, _, _ = setup
    with store.transaction() as connection:
        token, csrf = public.new_session(connection, creator["id"])
    client.cookies.set(public.COOKIE, token)
    return {"X-Marketplace-CSRF": csrf}


def test_public_native_routes_require_session_origin_csrf_and_ready_worker(setup):
    app = portal_app(setup)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://creators.example") as client:
            assert (await client.get("/api/marketplace/native")).status_code == 401
            headers = await authenticate(client, setup)
            assert (await client.get("/api/marketplace/native", headers={"Origin": "https://evil.example"})).status_code == 403
            body = {"request_id": str(uuid4()), "rights_acknowledged": True}
            url = "/api/marketplace/native/campaigns/"+setup[3]["id"]+"/clips"
            assert (await client.post(url, json=body)).status_code == 403
            response = await client.post(url, json=body, headers=headers)
            assert response.status_code == 200, response.text
            assert "job_id" not in response.json() and "source_url" not in response.json()
            setup[1].put("campaign_native_capabilities", "worker", {"clipping_configured": True, "checked_at": native.iso(native.utc()-timedelta(minutes=5))})
            assert (await client.post(url, json=body, headers=headers)).status_code == 503
            config = setup[1].get("marketplace_settings", "public")
            config["native_enabled"] = False
            setup[1].put("marketplace_settings", "public", config)
            assert not (await client.get("/api/marketplace/native")).json()["capabilities"]["enabled"]
            assert (await client.post(url, json=body, headers=headers)).status_code == 404
    asyncio.run(run())


def test_creator_native_data_video_and_connection_are_isolated(setup, tmp_path):
    clip = make_clip(setup)
    path = tmp_path / clip["job_id"]
    path.mkdir()
    (path / clip["filename"]).write_bytes(b"example-mp4")
    app = portal_app(setup)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://creators.example") as client:
            headers = await authenticate(client, setup)
            state = (await client.get("/api/marketplace/native")).json()
            assert state["clips"][0]["id"] == clip["id"]
            assert "filename" not in state["clips"][0] and "job_id" not in state["clips"][0]
            assert (await client.get(clip["video_url"])).content == b"example-mp4"
            response = await client.post("/api/marketplace/native/social/connect", json={"request_id": str(uuid4())}, headers=headers)
            assert response.status_code == 200
            assert "creator_id" not in response.json()
            assert (await client.post("/api/marketplace/native/social/connect", json={"request_id": str(uuid4())}, headers=headers)).status_code == 409
            other = {**setup[2], "id": "b"*32}
            setup[1].put("creators", other["id"], other)
            with setup[1].transaction() as connection:
                token, _ = public.new_session(connection, other["id"])
            client.cookies.set(public.COOKIE, token)
            assert not (await client.get("/api/marketplace/native")).json()["clips"]
            assert (await client.get(clip["video_url"])).status_code == 404
    asyncio.run(run())


def test_public_native_video_rejects_symlink_escape(setup, tmp_path):
    clip = make_clip(setup)
    directory = tmp_path / clip["job_id"]
    directory.mkdir()
    target = tmp_path / "private.mp4"
    target.write_bytes(b"private")
    (directory / clip["filename"]).symlink_to(target)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=portal_app(setup)), base_url="https://creators.example") as client:
            await authenticate(client, setup)
            assert (await client.get(clip["video_url"])).status_code == 404
    asyncio.run(run())


def test_owner_native_routes_reject_foreign_origins_and_nonreview_method(setup):
    post = make_post(setup)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=portal_app(setup)), base_url="http://localhost") as client:
            assert (await client.get("/api/local/marketplace/native", headers={"Origin": "https://evil.example"})).status_code == 403
            response = await client.get("/api/local/marketplace/native")
            assert response.status_code == 200 and response.json()["posts"][0]["creator_id"] == setup[2]["id"]
            body = observation(setup, 2000, method="provider_observed").model_dump(mode="json")
            assert (await client.post(f"/api/local/marketplace/native/posts/{post['id']}/observations", json=body)).status_code == 400
            body = observation(setup, 2000).model_dump(mode="json")
            assert (await client.post(f"/api/local/marketplace/native/posts/{post['id']}/observations", json=body)).status_code == 200
            assert (await client.post(f"/api/local/marketplace/native/posts/{post['id']}/refresh")).json() == {"requested": True}
    asyncio.run(run())


def test_owner_abandonment_requires_review_never_replays_or_refunds_claim(setup):
    rewards, store, creator, campaign, now = setup
    request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=portal_app(setup)), base_url="http://localhost") as client:
            url = f"/api/local/marketplace/native/requests/clip/{request['id']}/abandon"
            body = {"reason": "Checked existing jobs and provider history", "reviewed_existing_work": True}
            assert (await client.post(url, json=body)).status_code == 409
            request["status"] = "unconfirmed"
            store.put("campaign_clip_requests", request["id"], request)
            assert (await client.post(url, json={**body, "reviewed_existing_work": False})).status_code == 400
            response = await client.post(url, json=body)
            assert response.status_code == 200 and response.json()["status"] == "abandoned"
            assert (await client.post(url, json=body)).json() == response.json()
            assert store.get("campaign_clip_claims", native.digest("free", creator["id"], campaign["id"]))
            with pytest.raises(HTTPException):
                rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
    asyncio.run(run())


def test_concurrent_rewards_never_overcommit_campaign_budget(setup):
    from concurrent.futures import ThreadPoolExecutor
    rewards, store, _, campaign, now = setup
    campaign["budget_cents"] = campaign["funded_cents"] = 150
    store.put("campaigns", campaign["id"], campaign)
    first = make_post(setup)
    second = {**first, "id": "b"*32, "provider_post_id": "zzzzzzzzzzz"}
    store.put("campaign_native_posts", second["id"], second)
    submission = {**store.get("submissions", first["id"]), "id": second["id"], "tracked_post_id": second["id"]}
    store.put("submissions", second["id"], submission)
    def accrue(post):
        return rewards.observe(post["id"], observation(setup, 1000), now=now+timedelta(minutes=2))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(accrue, (first, second)))
    assert sum(value["earning"]["amount_cents"] for value in results) == 150
    assert store.get("campaigns", campaign["id"])["committed_cents"] == 150


def test_immediate_and_scheduled_posts_preserve_intent(setup):
    rewards, _, creator, _, now = setup
    clip = make_clip(setup)
    immediate = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
        platform="youtube", organic_rules_acknowledged=True), now=now)
    scheduled = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
        platform="tiktok", organic_rules_acknowledged=True, scheduled_at=now+timedelta(hours=1)), now=now)
    assert immediate["scheduled_requested"] is False
    assert scheduled["scheduled_requested"] is True


def test_runner_never_publishes_expired_explicit_schedule(setup):
    rewards, store, creator, _, now = setup
    clip = make_clip(setup)
    request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
        platform="youtube", organic_rules_acknowledged=True, scheduled_at=now+timedelta(hours=1)), now=now)
    request["scheduled_at"] = native.iso(now-timedelta(seconds=1))
    store.put("campaign_post_requests", request["id"], request)
    profile = "creator_"+creator["id"]
    store.put("campaign_social_profiles", native.digest("profile", profile), {"creator_id": creator["id"], "profile_id": profile})
    async def fail(*args):
        raise AssertionError("An expired schedule must not create external work")
    asyncio.run(native.Runner(rewards, publish=fail, post_status=fail, connect_profile=fail, enabled=lambda: True).tick())
    assert store.get("campaign_post_requests", request["id"])["status"] == "failed"


def test_key_rotation_blocks_new_native_requests_and_accrual(setup, monkeypatch):
    rewards, store, creator, campaign, now = setup
    post = make_post(setup)
    monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_test_rotated")
    assert native.campaign_state(campaign, now, output_dir=rewards.output_dir()) == "funding_unavailable"
    assert native.campaign_state({**campaign, "public": False}, now, output_dir=rewards.output_dir()) == "open"
    with pytest.raises(HTTPException):
        rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=post["clip_id"],
            platform="tiktok", organic_rules_acknowledged=True), now=now)
    assert rewards.observe(post["id"], observation(setup, 20000), now=now+timedelta(minutes=2))["earning"] is None
    assert not store.all("earnings")


@pytest.mark.parametrize("kind", ["clip", "post"])
def test_key_rotation_cancels_queued_native_creations(setup, monkeypatch, kind):
    rewards, store, creator, campaign, now = setup
    if kind == "clip":
        request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
        collection = "campaign_clip_requests"
    else:
        clip = make_clip(setup)
        request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
            platform="youtube", organic_rules_acknowledged=True), now=now)
        collection = "campaign_post_requests"
        profile = "creator_"+creator["id"]
        store.put("campaign_social_profiles", native.digest("profile", profile), {"creator_id": creator["id"], "profile_id": profile})
    monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_test_rotated")
    async def fail(*args):
        raise AssertionError("Funding from a different provider account cannot create native work")
    runner = native.Runner(rewards, submit=fail, job_status=fail, publish=fail, post_status=fail,
        connect_profile=fail, enabled=lambda: True)
    asyncio.run(runner.tick())
    assert store.get(collection, request["id"])["status"] == "cancelled"


def test_hidden_campaign_stops_creator_post_requests(setup):
    rewards, store, creator, campaign, now = setup
    clip = make_clip(setup)
    campaign["public"] = False
    store.put("campaigns", campaign["id"], campaign)
    with pytest.raises(HTTPException):
        rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
            platform="youtube", organic_rules_acknowledged=True), now=now)


@pytest.mark.parametrize("kind", ["clip", "post"])
def test_hidden_campaign_cancels_queued_native_creations(setup, kind):
    rewards, store, creator, campaign, now = setup
    if kind == "clip":
        request = rewards.request_clip(creator["id"], campaign["id"], clip_body(), now=now)
        collection = "campaign_clip_requests"
    else:
        clip = make_clip(setup)
        request = rewards.request_post(creator["id"], native.PostRequest(request_id=uuid4(), clip_id=clip["id"],
            platform="youtube", organic_rules_acknowledged=True), now=now)
        collection = "campaign_post_requests"
        profile = "creator_"+creator["id"]
        store.put("campaign_social_profiles", native.digest("profile", profile), {"creator_id": creator["id"], "profile_id": profile})
    campaign["public"] = False
    store.put("campaigns", campaign["id"], campaign)
    async def fail(*args):
        raise AssertionError("Hidden public campaigns cannot create native work")
    asyncio.run(native.Runner(rewards, submit=fail, job_status=fail, publish=fail, post_status=fail,
        connect_profile=fail, enabled=lambda: True).tick())
    assert store.get(collection, request["id"])["status"] == "cancelled"


def test_publication_timestamp_method_is_bounded_and_transparent(setup):
    rewards, store, _, _, now = setup
    post = make_post(setup, time_method="first_public_confirmation")
    assert native._public_record(post, "posts")["publication_time_method"] == "first_public_confirmation"
    request = store.get("campaign_post_requests", post["request_id"])
    result = {"post_id": "zzzzzzzzzzz", "post_url": "https://youtube.com/shorts/zzzzzzzzzzz", "published_at": native.iso(now)}
    with pytest.raises(ValueError):
        rewards.register_post(request["id"], {**result, "publication_time_method": "arbitrary"}, now=now)
    with pytest.raises(HTTPException):
        rewards.register_post(request["id"], result, now=now)
