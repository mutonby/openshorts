"""Audit F-09, F-10, F-13, F-19: releasing a refused payout, the owner's hold,
per-account login limits, and the paged owner overview (fake gateway, no
network)."""
import asyncio
import hashlib
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import local_campaign_rewards as rewards_mod
import local_marketplace_payments as pay
from local_store import Store

KEY = "sk_test_fixf"


class FakeGateway:
    calls = []
    reject = False
    listed = []

    def __init__(self, api_key):
        self.fingerprint = pay.fingerprint(api_key)
        self.test_mode = True

    async def account_status(self, account_id):
        return {"id": account_id, "metadata": {"creator_id": "c" * 32}, "details_submitted": True,
                "payouts_enabled": True, "capabilities": {"transfers": "active"}}

    async def transfer(self, record):
        FakeGateway.calls.append("os-reward-" + record["id"])
        if FakeGateway.reject:
            raise pay.ProviderError("rejected: balance_insufficient")
        return self._made(record)

    @staticmethod
    def _made(record):
        return {"id": "tr_" + record["id"], "amount": record["amount_cents"], "currency": record["currency"],
                "destination": record["destination"], "metadata": {"payout_id": record["id"]},
                "livemode": False, "amount_reversed": 0, "reversed": False}

    async def find_transfer(self, record):
        return next((item for item in FakeGateway.listed if item["metadata"]["payout_id"] == record["id"]), None)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_STATE_DIR", raising=False)
    monkeypatch.delenv("MARKETPLACE_STRIPE_KEY", raising=False)
    FakeGateway.calls, FakeGateway.reject, FakeGateway.listed = [], False, []
    store = Store(tmp_path)
    store.put("providers", "marketplace_stripe", {"id": "marketplace_stripe", "values": {"api_key": KEY}})
    store.put("marketplace_settings", "public", {"public_enabled": True, "public_base_url": "https://fix-f.example",
                                                 "native_enabled": True})
    store.put("creators", "c" * 32, {"id": "c" * 32, "username": "fixf", "display_name": "fix-f",
                                      "stripe_account_id": "acct_fixf", "key_fingerprint": pay.fingerprint(KEY)})
    return tmp_path, store


def campaign(store, **extra):
    value = {"id": uuid.uuid4().hex, "title": "fix-f", "brief": "x", "platforms": ["youtube"], "reward_cents": 500,
             "budget_cents": 10_000, "currency": "usd", "public": True, "status": "open",
             "committed_cents": 0, "settled_cents": 0, "funded_cents": 10_000, "transfer_reserved_cents": 0,
             "payment_key_fingerprint": pay.fingerprint(KEY), "created_at": datetime.now(timezone.utc).isoformat(), **extra}
    store.put("campaigns", value["id"], value)
    return value


def owed(store, camp, amount=500):
    ident = uuid.uuid4().hex
    store.put("earnings", ident, {"id": ident, "submission_id": ident, "campaign_id": camp["id"], "amount_cents": amount,
                                  "currency": "usd", "creator_id": "c" * 32, "status": "owed", "created_at": "x"})
    return ident


def review(reason="Provider refused: insufficient balance, checked."):
    return pay.ReleaseRequest(reviewed_provider_dashboard=True, reason=reason)


def test_a_refused_transfer_is_released_and_can_be_paid_again(env):
    out, store = env
    camp = campaign(store)
    earning = owed(store, camp)
    payments = pay.Payments(lambda: out, gateway_factory=FakeGateway)
    FakeGateway.reject = True
    with pytest.raises(HTTPException):
        asyncio.run(payments.transfer(earning))
    payout_id = hashlib.sha256(("transfer:" + earning).encode()).hexdigest()[:32]
    assert store.get("campaigns", camp["id"])["transfer_reserved_cents"] == 500
    with pytest.raises(HTTPException) as unreviewed:
        asyncio.run(payments.release_payout(payout_id, pay.ReleaseRequest(reviewed_provider_dashboard=False,
                                                                          reason="not reviewed at all")))
    assert unreviewed.value.status_code == 400
    released = asyncio.run(payments.release_payout(payout_id, review()))
    assert released["payout"]["status"] == "released"
    assert store.get("campaigns", camp["id"])["transfer_reserved_cents"] == 0
    assert store.get("earnings", earning)["status"] == "owed"
    # A new attempt uses a new payout id, so a new provider idempotency key.
    FakeGateway.reject = False
    paid = asyncio.run(payments.transfer(earning))
    assert paid["payout"]["status"] == "transferred"
    assert len(set(FakeGateway.calls)) == 2
    after = store.get("campaigns", camp["id"])
    assert after["settled_cents"] == 500 and after["transfer_reserved_cents"] == 0


def test_a_transfer_the_provider_did_make_is_recorded_not_released(env):
    out, store = env
    camp = campaign(store)
    earning = owed(store, camp)
    payments = pay.Payments(lambda: out, gateway_factory=FakeGateway)
    FakeGateway.reject = True
    with pytest.raises(HTTPException):
        asyncio.run(payments.transfer(earning))
    payout_id = hashlib.sha256(("transfer:" + earning).encode()).hexdigest()[:32]
    FakeGateway.listed = [FakeGateway._made(store.get("payouts", payout_id))]
    result = asyncio.run(payments.release_payout(payout_id, review()))
    assert result["payout"]["status"] == "transferred"
    assert store.get("campaigns", camp["id"])["settled_cents"] == 500


def test_a_funding_request_without_checkout_can_be_abandoned_after_its_window(env):
    out, store = env
    camp = campaign(store)
    ident = uuid.uuid4().hex
    record = {"id": ident, "campaign_id": camp["id"], "amount_cents": 1000, "currency": "usd", "status": "unconfirmed",
              "credited_cents": 0, "started_at": __import__("time").time(), "key_fingerprint": pay.fingerprint(KEY)}
    store.put("funding", ident, record)
    payments = pay.Payments(lambda: out, gateway_factory=FakeGateway)
    with pytest.raises(HTTPException) as early:
        payments.abandon_funding(ident, review())
    assert early.value.status_code == 409
    record["started_at"] -= pay.IDEMPOTENCY_WINDOW + 1
    store.put("funding", ident, record)
    assert payments.abandon_funding(ident, review())["funding"]["status"] == "abandoned"


def native_setup(store):
    rules = {"mode": "cpm", "source_url": "https://www.youtube.com/watch?v=aaaaaaaaaaa", "rights_granted": True,
             "rights_grant": "fix-f grant text", "rate_cents_per_1000": 100, "min_views": 1000, "hold_days": 0,
             "payout_min_cents": 1}
    camp = campaign(store, public=False, reward_policy=rewards_mod.RewardPolicy.model_validate(rules).model_dump(mode="json"))
    now = datetime.now(timezone.utc)
    post_id = uuid.uuid4().hex
    store.put("campaign_native_posts", post_id, {
        "id": post_id, "campaign_id": camp["id"], "creator_id": "c" * 32, "published_at": (now - timedelta(hours=1)).isoformat(),
        "registered_at": (now - timedelta(hours=1)).isoformat(), "tracking_ends_at": (now + timedelta(days=30)).isoformat(),
        "baseline_views": 0, "latest_views": 0, "eligible_views": 0, "accrued_cents": 0,
        "eligibility": "pending", "status": "active", "public": True})
    store.put("submissions", post_id, {"id": post_id, "campaign_id": camp["id"], "status": "pending", "native": True,
                                       "tracked_post_id": post_id})
    return camp, post_id


def obs(event, views, minutes_ago=1):
    return rewards_mod.Observation(event_id=event, observed_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
                                   total_views=views, eligible_organic_views=views, method="trusted_provider_organic")


def test_the_owner_s_hold_survives_the_next_observation(env):
    out, store = env
    _camp, post = native_setup(store)
    rewards = rewards_mod.Rewards(lambda: out)
    assert rewards.observe(post, obs("e1", 5000, minutes_ago=10), trusted=True)["post"]["eligibility"] == "approved"
    rewards.review(post, "held", "fix-f: suspicious traffic, hold payment")
    second = rewards.observe(post, obs("e2", 9000), trusted=True)
    earnings = [e for e in store.all("earnings", None) if e.get("tracked_post_id") == post]
    assert second["post"]["eligibility"] == "held"
    assert earnings and all(e["payment_hold"] for e in earnings)
    # The owner lifts it; observations then approve and pay as before.
    rewards.review(post, "approved", "fix-f: reviewed, fine")
    third = rewards.observe(post, obs("e3", 9500), trusted=True)
    assert third["post"]["eligibility"] == "approved"


def test_logins_are_limited_per_account_as_well_as_per_address(env, monkeypatch):
    import local_marketplace_public
    out, store = env
    seen = []

    class Req:
        def __init__(self, host):
            self.client = type("C", (), {"host": host})()
    for n in range(10):
        local_marketplace_public.rate_limit(store, Req(f"198.51.100.{n}"), "login_account", 10, 600, subject="fixf")
    with pytest.raises(HTTPException) as limited:
        local_marketplace_public.rate_limit(store, Req("198.51.100.99"), "login_account", 10, 600, subject="fixf")
    assert limited.value.status_code == 429
    local_marketplace_public.rate_limit(store, Req("198.51.100.99"), "login_account", 10, 600, subject="other")
    assert not seen


def test_the_owner_overview_pages_filters_and_says_what_it_left_out(env, monkeypatch):
    import local_marketplace
    out, store = env
    first, second = campaign(store), campaign(store)
    for _ in range(3):
        owed(store, first)
    owed(store, second)
    app = FastAPI()
    app.include_router(local_marketplace.build_router(lambda: out))

    async def get(params):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1)),
                                     base_url="http://localhost") as c:
            return await c.get("/api/local/marketplace", params=params)
    whole = asyncio.run(get({})).json()
    assert whole["totals"]["earnings"] == 4 and not whole["truncated"]["earnings"] and len(whole["earnings"]) == 4
    page = asyncio.run(get({"limit": 2})).json()
    assert len(page["earnings"]) == 2 and page["truncated"]["earnings"]
    rest = asyncio.run(get({"limit": 2, "offset": 2})).json()
    assert {e["id"] for e in rest["earnings"]}.isdisjoint({e["id"] for e in page["earnings"]})
    scoped = asyncio.run(get({"campaign_id": first["id"]})).json()
    assert scoped["totals"]["earnings"] == 3 and [c["id"] for c in scoped["campaigns"]] == [first["id"]]
    assert asyncio.run(get({"campaign_id": "../x"})).status_code == 422
    assert asyncio.run(get({"limit": 0})).status_code == 422
