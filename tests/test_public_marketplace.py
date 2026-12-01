"""Creator isolation and provider-verified campaign accounting, without real payments."""
import asyncio
import copy
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import local_marketplace
import local_marketplace_payments as pay
import local_marketplace_public as portal
from local_store import Store


class FakeGateway(pay.Gateway):
    def __init__(self, secret):
        super().__init__(secret)
        self.fundings = {}
        self.transfers = {}
        self.accounts = {}
        self.requests = []
        self.gate = None
        self.entered = None
        self.raise_transfer = False

    async def checkout(self, record, base):
        ident = "cs_" + record["id"]
        self.fundings.setdefault(ident, ({"id": ident, "mode": "payment", "payment_status": "unpaid", "status": "open",
            "amount_total": record["amount_cents"], "currency": record["currency"], "livemode": not self.test_mode,
            "payment_intent": "pi_" + record["id"], "metadata": {"funding_id": record["id"], "campaign_id": record["campaign_id"]}},
            {"id": "ch_" + record["id"], "paid": True, "captured": True, "disputed": False,
             "amount": record["amount_cents"], "amount_captured": record["amount_cents"], "amount_refunded": 0,
             "currency": record["currency"], "livemode": not self.test_mode, "payment_intent": "pi_" + record["id"]}))
        return {"id": ident, "url": "https://checkout.stripe.com/c/pay/" + ident}

    async def funding(self, ident):
        return copy.deepcopy(self.fundings[ident])

    async def account(self, creator, country):
        ident = "acct_" + creator["id"]
        self.accounts.setdefault(ident, {"id": ident, "metadata": {"creator_id": creator["id"],
            "onboarding_id": creator["onboarding_id"], "openshorts_mode": "test" if self.test_mode else "live"},
            "details_submitted": True, "payouts_enabled": True, "capabilities": {"transfers": "active"}})
        return copy.deepcopy(self.accounts[ident])

    async def account_status(self, ident):
        return copy.deepcopy(self.accounts[ident])

    async def account_link(self, ident, base):
        return {"url": "https://connect.stripe.com/setup/" + ident}

    async def transfer(self, record):
        self.requests.append(record["id"])
        self.transfers.setdefault("tr_" + record["id"], {"id": "tr_" + record["id"], "amount": record["amount_cents"],
            "currency": record["currency"], "destination": record["destination"], "reversed": False, "amount_reversed": 0,
            "livemode": not self.test_mode, "metadata": {"payout_id": record["id"]}})
        if self.entered:
            self.entered.set()
        if self.gate:
            await self.gate.wait()
        if self.raise_transfer:
            raise OSError("Ambiguous test transport")
        return copy.deepcopy(self.transfers["tr_" + record["id"]])

    async def transfer_status(self, ident):
        return copy.deepcopy(self.transfers[ident])


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(local_marketplace, "public_url", lambda value: value)
    monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_test_example")
    gateway = FakeGateway("sk_test_example")
    owner = FastAPI()
    owner.include_router(local_marketplace.build_router(lambda: tmp_path))
    owner.include_router(portal.build_owner_router(lambda: tmp_path, gateway_factory=lambda secret: gateway))
    public = FastAPI()
    public.include_router(portal.build_public_router(lambda: tmp_path, gateway_factory=lambda secret: gateway))
    Store(tmp_path).put("marketplace_settings", "public", {"public_enabled": True,
        "public_base_url": "https://creators.example", "default_country": "XA"})
    return tmp_path, gateway, owner, public


async def clients(setup):
    _, _, owner, public = setup
    return (httpx.AsyncClient(transport=httpx.ASGITransport(app=owner), base_url="http://localhost"),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=public), base_url="https://creators.example"))


@asynccontextmanager
async def closing_clients(*values):
    try:
        yield
    finally:
        for client in values:
            await client.aclose()


async def create_campaign(client, *, budget=100, reward=100):
    result = await client.post("/api/local/marketplace/campaigns", json={"title": "Example campaign", "brief": "An example brief",
        "platforms": ["youtube"], "budget_cents": budget, "reward_cents": reward, "public": True})
    assert result.status_code == 200, result.text
    return result.json()


async def register(client, username="creator_one"):
    result = await client.post("/api/marketplace/auth/register", json={"username": username,
        "display_name": "Example creator", "password": "Example password for tests!"})
    assert result.status_code == 200, result.text
    return result.json()


async def fund(client, gateway, campaign):
    body = {"amount_cents": campaign["budget_cents"], "request_id": str(uuid4())}
    result = await client.post(f"/api/local/marketplace/campaigns/{campaign['id']}/fund", json=body)
    assert result.status_code == 200, result.text
    record = result.json()["funding"]
    session, charge = gateway.fundings[record["session_id"]]
    session.update(payment_status="paid", status="complete")
    result = await client.post(f"/api/local/marketplace/funding/{record['id']}/sync", json={})
    assert result.status_code == 200, result.text
    return result.json()["funding"]


def test_public_disabled_host_origin_and_creator_cookie_guards(setup):
    path, _, _, public = setup
    async def run():
        owner, client = await clients(setup)
        async with owner, client:
            result = await client.get("/api/marketplace", headers={"Origin": "https://foreign.example"})
            assert result.status_code == 403
            result = await client.get("/api/marketplace", headers={"Host": "rebound.example"})
            assert result.status_code == 403
            account = await register(client)
            cookie = client.cookies.get(portal.COOKIE)
            assert cookie and cookie not in str(Store(path).all("creator_sessions"))
            response = await client.get("/api/marketplace/me")
            assert response.json()["creator"]["id"] == account["creator"]["id"]
            assert "password_hash" not in response.text and "sk_test_example" not in response.text
            assert (await client.patch("/api/marketplace/profile", json={"display_name": "Changed"})).status_code == 403
            response = await client.patch("/api/marketplace/profile", json={"display_name": "Changed"},
                headers={"X-Marketplace-CSRF": account["csrf_token"]})
            assert response.status_code == 200 and response.json()["creator"]["display_name"] == "Changed"
            setting = Store(path).get("marketplace_settings", "public")
            setting["public_enabled"] = False
            Store(path).put("marketplace_settings", "public", setting)
            assert (await client.get("/api/marketplace/me")).status_code == 404
    asyncio.run(run())


def test_password_rotation_revokes_other_sessions_and_csrf(setup):
    async def run():
        owner, first = await clients(setup)
        _, second = await clients(setup)
        async with owner, first, second:
            account = await register(first)
            response = await second.post("/api/marketplace/auth/login", json={"username": "CREATOR_ONE",
                "password": "Example password for tests!"})
            assert response.status_code == 200
            response = await first.post("/api/marketplace/auth/password", json={"current_password": "Example password for tests!",
                "new_password": "A changed example password!"}, headers={"X-Marketplace-CSRF": account["csrf_token"]})
            assert response.status_code == 200
            assert response.json()["csrf_token"] != account["csrf_token"]
            assert (await second.get("/api/marketplace/me")).status_code == 401
            assert (await first.get("/api/marketplace/me")).status_code == 200
            assert (await first.post("/api/marketplace/auth/logout", json={},
                headers={"X-Marketplace-CSRF": account["csrf_token"]})).status_code == 403
    asyncio.run(run())


def test_non_ascii_csrf_header_is_rejected_without_server_error(setup):
    async def run():
        owner, client = await clients(setup)
        async with owner, client:
            await register(client)
            response = await client.patch("/api/marketplace/profile", json={"display_name": "Changed"},
                headers=[(b"X-Marketplace-CSRF", b"\xff")])
            assert response.status_code == 403
    asyncio.run(run())


def test_verified_funding_only_and_creator_submission_isolation(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, first = await clients(setup)
        _, second = await clients(setup)
        async with owner, first, second:
            campaign = await create_campaign(owner)
            assert not (await first.get("/api/marketplace")).json()["campaigns"]
            account = await register(first)
            funding = await fund(owner, gateway, campaign)
            response = await owner.post(f"/api/local/marketplace/funding/{funding['id']}/sync", json={})
            assert response.json()["campaign"]["funded_cents"] == 100
            assert len((await first.get("/api/marketplace")).json()["campaigns"]) == 1
            response = await first.post(f"/api/marketplace/campaigns/{campaign['id']}/submissions", json={
                "post_url": "https://youtu.be/abcdefghijk?tracking=ignored", "platform": "youtube"},
                headers={"X-Marketplace-CSRF": account["csrf_token"]})
            assert response.status_code == 200, response.text
            submission = response.json()
            await register(second, "creator_two")
            assert not (await second.get("/api/marketplace/me")).json()["submissions"]
            reviewed = await owner.patch("/api/local/marketplace/submissions/" + submission["id"], json={"status": "approved"})
            assert reviewed.status_code == 200
            current = (await first.get("/api/marketplace/me")).json()
            assert current["earnings"][0]["creator_id"] == account["creator"]["id"]
            overview = await owner.get("/api/local/marketplace")
            assert overview.json()["capabilities"]["test_mode"] is True
            assert "password_hash" not in overview.text and "key_fingerprint" not in overview.text
            assert "sk_test_example" not in overview.text
    asyncio.run(run())


def test_funding_rejects_wrong_amount_mode_replays_and_refund_restoration(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public = await clients(setup)
        async with closing_clients(owner, public):
            campaign = await create_campaign(owner)
            response = await owner.post(f"/api/local/marketplace/campaigns/{campaign['id']}/fund",
                json={"amount_cents": 100, "request_id": str(uuid4())})
            funding = response.json()["funding"]
            session, charge = gateway.fundings[funding["session_id"]]
            session.update(payment_status="paid", amount_total=99)
            path = f"/api/local/marketplace/funding/{funding['id']}/sync"
            assert (await owner.post(path, json={})).status_code == 409
            session.update(amount_total=100, livemode=True)
            assert (await owner.post(path, json={})).status_code == 409
            session["livemode"] = False
            assert (await owner.post(path, json={})).json()["campaign"]["funded_cents"] == 100
            charge["amount_refunded"] = 50
            assert (await owner.post(path, json={})).json()["campaign"]["funded_cents"] == 50
            charge["amount_refunded"] = 0
            result = (await owner.post(path, json={})).json()
            assert result["campaign"]["funded_cents"] == 50
            assert result["funding"]["status"] == "verification_hold"
            charge["disputed"] = True
            assert (await owner.post(path, json={})).json()["campaign"]["funded_cents"] == 0
            assert not (await public.get("/api/marketplace")).json()["campaigns"]
    asyncio.run(run())


async def funded_rewards(setup, *, count=1):
    path, gateway, _, _ = setup
    owner, public = await clients(setup)
    account = await register(public)
    campaign = await create_campaign(owner, budget=100 * count)
    funding = await fund(owner, gateway, campaign)
    earning_ids = []
    for number in range(count):
        response = await public.post(f"/api/marketplace/campaigns/{campaign['id']}/submissions", json={
            "post_url": f"https://www.youtube.com/watch?v=abcdefghij{number}", "platform": "youtube"},
            headers={"X-Marketplace-CSRF": account["csrf_token"]})
        assert response.status_code == 200, response.text
        ident = response.json()["id"]
        response = await owner.patch("/api/local/marketplace/submissions/" + ident, json={"status": "approved"})
        assert response.status_code == 200
        earning_ids.append(ident)
    response = await public.post("/api/marketplace/payout-account/onboard", json={},
        headers={"X-Marketplace-CSRF": account["csrf_token"]})
    assert response.status_code == 200, response.text
    return owner, public, campaign, funding, earning_ids


def test_parallel_transfers_share_claim_and_block_manual_settlement(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, campaign, funding, ids = await funded_rewards(setup)
        async with closing_clients(owner, public):
            gateway.entered, gateway.gate = asyncio.Event(), asyncio.Event()
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            first = asyncio.create_task(payments.transfer(ids[0]))
            await gateway.entered.wait()
            response = await owner.post("/api/local/marketplace/payouts", json={"submission_id": ids[0], "reference": "example-bank-receipt"})
            assert response.status_code == 409
            second = asyncio.create_task(payments.transfer(ids[0]))
            await asyncio.sleep(0)
            gateway.gate.set()
            await asyncio.gather(first, second)
            assert len(gateway.transfers) == 1
            current = Store(path).get("campaigns", campaign["id"])
            assert current["settled_cents"] == 100 and current["transfer_reserved_cents"] == 0
            payout = Store(path).all("payouts")[0]
            transfer = gateway.transfers[payout["provider_reference"]]
            transfer.update(amount_reversed=100, reversed=True)
            result = await payments.sync_transfer(payout["id"])
            assert result["payout"]["status"] == "transfer_reversed"
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 0
            transfer.update(amount_reversed=0, reversed=False)
            await payments.sync_transfer(payout["id"])
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 0
    asyncio.run(run())


def test_refund_before_transfer_and_inflight_reservations_prevent_overspend(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, campaign, funding, ids = await funded_rewards(setup, count=2)
        async with closing_clients(owner, public):
            gateway.fundings[funding["session_id"]][1]["amount_refunded"] = 100
            gateway.entered, gateway.gate = asyncio.Event(), asyncio.Event()
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            first = asyncio.create_task(payments.transfer(ids[0]))
            await gateway.entered.wait()
            with pytest.raises(HTTPException) as error:
                await payments.transfer(ids[1])
            assert error.value.status_code == 409
            assert Store(path).get("campaigns", campaign["id"])["transfer_reserved_cents"] == 100
            gateway.gate.set()
            await first
            assert Store(path).get("campaigns", campaign["id"])["funded_cents"] == 100
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 100
    asyncio.run(run())


def test_ambiguous_transfer_is_held_and_not_replayed_after_idempotency_window(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, campaign, funding, ids = await funded_rewards(setup)
        async with closing_clients(owner, public):
            gateway.raise_transfer = True
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            with pytest.raises(HTTPException):
                await payments.transfer(ids[0])
            payout = Store(path).all("payouts")[0]
            assert payout["status"] == "unconfirmed"
            assert Store(path).get("campaigns", campaign["id"])["transfer_reserved_cents"] == 100
            payout["started_at"] = time.time() - pay.IDEMPOTENCY_WINDOW - 1
            Store(path).put("payouts", payout["id"], payout)
            with pytest.raises(HTTPException) as error:
                await payments.sync_transfer(payout["id"])
            assert error.value.status_code == 409
            assert len(gateway.requests) == 1
    asyncio.run(run())


async def native_rewards(setup):
    path, gateway, _, _ = setup
    owner, public = await clients(setup)
    account = await register(public)
    campaign = await create_campaign(owner, budget=2000)
    await fund(owner, gateway, campaign)
    await public.post("/api/marketplace/payout-account/onboard", json={},
        headers={"X-Marketplace-CSRF": account["csrf_token"]})
    store = Store(path)
    config = store.get("marketplace_settings", "public")
    config["native_enabled"] = True
    store.put("marketplace_settings", "public", config)
    from datetime import datetime, timezone
    payable = datetime.fromtimestamp(time.time()-3600, timezone.utc).isoformat()
    ids = []
    for index in range(2):
        ident, post = uuid4().hex, uuid4().hex
        earning = {"id": ident, "submission_id": post, "tracked_post_id": post,
            "creator_id": account["creator"]["id"], "campaign_id": campaign["id"], "currency": "usd",
            "amount_cents": 500, "status": "owed", "payable_after": payable, "payout_min_cents": 1000,
            "payment_hold": False}
        store.put("earnings", ident, earning)
        store.put("campaign_native_posts", post, {"id": post, "public": True, "eligibility": "approved",
            "paid_views_detected": False, "view_correction_pending": False,
            "observed_at": datetime.now(timezone.utc).isoformat()})
        ids.append(ident)
    current = store.get("campaigns", campaign["id"])
    current["committed_cents"] = 1000
    store.put("campaigns", campaign["id"], current)
    return owner, public, account, campaign, ids


def test_native_batch_confirms_only_the_frozen_amount_and_reconciles_reversal(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            response = await owner.post("/api/local/marketplace/payout-quotes", json={
                "creator_id": account["creator"]["id"], "currency": "usd"})
            assert response.status_code == 200, response.text
            quote = response.json()["quote"]
            assert quote["amount_cents"] == 1000 and set(quote["earning_ids"]) == set(ids)
            extra = copy.deepcopy(Store(path).get("earnings", ids[0]))
            extra.update(id=uuid4().hex, amount_cents=200)
            Store(path).put("earnings", extra["id"], extra)
            result = await owner.post(f"/api/local/marketplace/payout-quotes/{quote['id']}/confirm", json={})
            assert result.status_code == 200, result.text
            payout = result.json()["payout"]
            assert payout["amount_cents"] == 1000 and payout["batch"] and payout["quote_id"] == quote["id"]
            assert Store(path).get("earnings", extra["id"])["status"] == "owed"
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 1000
            result = await owner.post(f"/api/local/marketplace/payout-quotes/{quote['id']}/confirm", json={})
            assert result.status_code == 200 and len(gateway.requests) == 1
            gateway.transfers[payout["provider_reference"]].update(amount_reversed=500, reversed=False)
            response = await owner.post(f"/api/local/marketplace/payouts/{payout['id']}/sync", json={})
            assert response.status_code == 200 and response.json()["payout"]["status"] == "transfer_partially_reversed"
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 500
    asyncio.run(run())


def test_native_hold_recheck_and_manual_paths_cannot_bypass_eligibility(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            quote = (await owner.post("/api/local/marketplace/payout-quotes", json={
                "creator_id": account["creator"]["id"], "currency": "usd"})).json()["quote"]
            assert (await owner.post(f"/api/local/marketplace/earnings/{ids[0]}/transfer", json={})).status_code == 409
            assert (await owner.post("/api/local/marketplace/payouts", json={"submission_id": ids[0], "reference": "manual-bypass"})).status_code == 409
            earning = Store(path).get("earnings", ids[0])
            post = Store(path).get("campaign_native_posts", earning["tracked_post_id"])
            post["public"] = False
            Store(path).put("campaign_native_posts", post["id"], post)
            response = await owner.post(f"/api/local/marketplace/payout-quotes/{quote['id']}/confirm", json={})
            assert response.status_code == 409 and not gateway.requests
            assert Store(path).get("campaigns", campaign["id"])["transfer_reserved_cents"] == 0
    asyncio.run(run())


def test_automatic_native_transfers_require_explicit_saved_consent(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            await payments.auto_tick()
            assert not gateway.requests
            config = Store(path).get("marketplace_settings", "public")
            config["auto_transfers_enabled"] = True
            Store(path).put("marketplace_settings", "public", config)
            await payments.auto_tick()
            await payments.auto_tick()
            assert len(gateway.requests) == 1
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 1000
    asyncio.run(run())


def test_public_payment_currencies_do_not_silently_use_wrong_exponents(setup):
    async def run():
        owner, public = await clients(setup)
        async with owner, public:
            payload = {"title": "Example", "brief": "Example brief", "platforms": ["youtube"],
                "budget_cents": 1000, "reward_cents": 100, "currency": "jpy", "public": True}
            assert (await owner.post("/api/local/marketplace/campaigns", json=payload)).status_code == 400
            payload["public"] = False
            campaign = (await owner.post("/api/local/marketplace/campaigns", json=payload)).json()
            response = await owner.post(f"/api/local/marketplace/campaigns/{campaign['id']}/fund",
                json={"amount_cents": 1000, "request_id": str(uuid4())})
            assert response.status_code == 409
    asyncio.run(run())


def test_new_native_transfer_rechecks_disabled_settings_after_quote(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            quote = (await payments.quote_batch(account["creator"]["id"], "usd"))["quote"]
            config = Store(path).get("marketplace_settings", "public")
            config["native_enabled"] = False
            Store(path).put("marketplace_settings", "public", config)
            with pytest.raises(HTTPException) as error:
                await payments.confirm_quote(quote["id"])
            assert error.value.status_code == 409 and not gateway.requests
            assert all(Store(path).get("earnings", ident)["status"] == "owed" for ident in ids)
    asyncio.run(run())


def test_automatic_consent_is_rechecked_after_provider_wait(setup, monkeypatch):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            config = Store(path).get("marketplace_settings", "public")
            config["auto_transfers_enabled"] = True
            Store(path).put("marketplace_settings", "public", config)
            original = gateway.account_status
            async def disable_during_status(ident):
                result = await original(ident)
                config["auto_transfers_enabled"] = False
                Store(path).put("marketplace_settings", "public", config)
                return result
            monkeypatch.setattr(gateway, "account_status", disable_during_status)
            await pay.Payments(lambda: path, gateway_factory=lambda secret: gateway).auto_tick()
            assert not gateway.requests
            assert all(Store(path).get("earnings", ident)["status"] == "owed" for ident in ids)
    asyncio.run(run())


def test_batch_reversal_never_overcredits_or_increases_a_campaign(tmp_path):
    store = Store(tmp_path)
    gateway = FakeGateway("sk_test_example")
    allocations = {"a": 1, "b": 1, "c": 1}
    record = {"id": uuid4().hex, "quote_id": uuid4().hex, "batch": True,
        "earning_ids": ["ea", "eb", "ec"], "campaign_allocations": allocations,
        "creator_id": uuid4().hex, "amount_cents": 3, "currency": "usd",
        "destination": "acct_example", "method": "stripe_connect", "status": "pending",
        "test_mode": True, "reserved": True}
    for ident in allocations:
        store.put("campaigns", ident, {"id": ident, "settled_cents": 0, "transfer_reserved_cents": 1})
        store.put("earnings", "e" + ident, {"id": "e" + ident, "status": "transferring", "payout_id": record["id"]})
    store.put("payouts", record["id"], record)
    payments = pay.Payments(lambda: tmp_path)
    async def run():
        result = await gateway.transfer(record)
        payments.finish_batch_transfer(record, result)
        previous = allocations
        for amount_reversed in (1, 2, 3):
            result.update(amount_reversed=amount_reversed, reversed=amount_reversed == 3)
            payments.finish_batch_transfer(record, result)
            current = {ident: store.get("campaigns", ident)["settled_cents"] for ident in allocations}
            assert sum(current.values()) == 3 - amount_reversed
            assert all(0 <= current[ident] <= previous[ident] <= allocations[ident] for ident in allocations)
            previous = current
        result.update(amount_reversed=0, reversed=False)
        payments.finish_batch_transfer(record, result)
        assert all(store.get("campaigns", ident)["settled_cents"] == 0 for ident in allocations)
    asyncio.run(run())


def test_inconsistent_transfer_reversal_fields_are_not_recorded(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, campaign, funding, ids = await funded_rewards(setup)
        async with closing_clients(owner, public):
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            payout = (await payments.transfer(ids[0]))["payout"]
            gateway.transfers[payout["provider_reference"]].update(reversed=True, amount_reversed=0)
            with pytest.raises(HTTPException) as error:
                await payments.sync_transfer(payout["id"])
            assert error.value.status_code == 409
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 100
    asyncio.run(run())


def test_funding_cannot_replace_its_verified_charge(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public = await clients(setup)
        async with owner, public:
            campaign = await create_campaign(owner)
            funding = await fund(owner, gateway, campaign)
            gateway.fundings[funding["session_id"]][1]["id"] = "ch_different"
            response = await owner.post(f"/api/local/marketplace/funding/{funding['id']}/sync", json={})
            assert response.status_code == 409
            assert Store(path).get("funding", funding["id"])["charge_id"] == funding["charge_id"]
    asyncio.run(run())


def test_gateway_does_not_follow_redirects_with_payment_credentials(monkeypatch):
    seen = []
    real_client = httpx.AsyncClient
    def transport(request):
        seen.append(request)
        return httpx.Response(302, headers={"Location": "https://foreign.example/collect"})
    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return real_client(transport=httpx.MockTransport(transport), **kwargs)
    monkeypatch.setattr(pay.httpx, "AsyncClient", client)
    async def run():
        with pytest.raises(pay.ProviderError):
            await pay.Gateway("sk_test_example").request("GET", "accounts/acct_example")
        assert len(seen) == 1 and seen[0].url.host == "api.stripe.com"
        assert seen[0].headers["Stripe-Version"] == pay.STRIPE_VERSION
    asyncio.run(run())


@pytest.mark.parametrize("headers", [
    {"Origin": "https://creators.example/foreign-path"},
    {"Origin": "https://foreign@creators.example"},
    {"Origin": "https://creators.example:invalid"},
    {"Origin": "https://creators.example:0"},
    {"Origin": "http://[invalid"},
    {"Host": "creators.example/foreign-path"},
    {"Host": "foreign@creators.example"},
    {"Host": "creators.example:0"},
])
def test_public_origin_guards_reject_malformed_authorities(setup, headers):
    async def run():
        owner, client = await clients(setup)
        async with owner, client:
            response = await client.get("/api/marketplace", headers=headers)
            assert response.status_code == 403
    asyncio.run(run())


def test_interrupted_checkout_recovers_only_its_verified_session_after_retry_window(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public = await clients(setup)
        async with owner, public:
            campaign = await create_campaign(owner)
            funding = await fund(owner, gateway, campaign)
            session_id = funding["session_id"]
            current = Store(path).get("funding", funding["id"])
            current.pop("session_id")
            current.pop("charge_id")
            current.update(status="unconfirmed", credited_cents=0, started_at=time.time()-pay.IDEMPOTENCY_WINDOW-1)
            Store(path).put("funding", funding["id"], current)
            current_campaign = Store(path).get("campaigns", campaign["id"])
            current_campaign["funded_cents"] = 0
            Store(path).put("campaigns", campaign["id"], current_campaign)
            session = gateway.fundings[session_id][0]
            session["metadata"]["campaign_id"] = "foreign"
            result = await owner.post(f"/api/local/marketplace/funding/{funding['id']}/reconcile", json={"session_id": session_id})
            assert result.status_code == 409
            assert "session_id" not in Store(path).get("funding", funding["id"])
            session["metadata"]["campaign_id"] = campaign["id"]
            result = await owner.post(f"/api/local/marketplace/funding/{funding['id']}/reconcile", json={"session_id": session_id})
            assert result.status_code == 200 and result.json()["campaign"]["funded_cents"] == 100
            assert len(gateway.fundings) == 1
    asyncio.run(run())


def test_uncertain_transfer_recovers_by_reading_verified_reference_without_retry(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, campaign, funding, ids = await funded_rewards(setup)
        async with closing_clients(owner, public):
            gateway.raise_transfer = True
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            with pytest.raises(HTTPException):
                await payments.transfer(ids[0])
            payout = Store(path).all("payouts")[0]
            payout["started_at"] = time.time()-pay.IDEMPOTENCY_WINDOW-1
            Store(path).put("payouts", payout["id"], payout)
            reference = next(iter(gateway.transfers))
            gateway.transfers[reference]["metadata"]["payout_id"] = "foreign"
            route = f"/api/local/marketplace/payouts/{payout['id']}/reconcile"
            assert (await owner.post(route, json={"transfer_id": reference})).status_code == 409
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 0
            gateway.transfers[reference]["metadata"]["payout_id"] = payout["id"]
            result = await owner.post(route, json={"transfer_id": reference})
            assert result.status_code == 200 and result.json()["payout"]["status"] == "transferred"
            assert len(gateway.requests) == 1
            assert Store(path).get("campaigns", campaign["id"])["settled_cents"] == 100
    asyncio.run(run())


def test_onboarding_recovery_requires_the_original_nonce_creator_mode_and_key(setup, monkeypatch):
    path, gateway, _, _ = setup
    async def run():
        owner, public = await clients(setup)
        async with owner, public:
            account = await register(public)
            creator_id = account["creator"]["id"]
            original = gateway.account
            async def lose_created_account(creator, country):
                await original(creator, country)
                raise OSError("Lost test response")
            monkeypatch.setattr(gateway, "account", lose_created_account)
            result = await public.post("/api/marketplace/payout-account/onboard", json={},
                headers={"X-Marketplace-CSRF": account["csrf_token"]})
            assert result.status_code == 502
            creator = Store(path).get("creators", creator_id)
            creator["onboarding_started"] = time.time()-pay.IDEMPOTENCY_WINDOW-1
            Store(path).put("creators", creator_id, creator)
            ident = "acct_" + creator_id
            metadata = gateway.accounts[ident]["metadata"]
            route = f"/api/local/marketplace/creators/{creator_id}/payout-account/reconcile"
            for field, bad in (("creator_id", "foreign"), ("onboarding_id", "foreign"), ("openshorts_mode", "live")):
                previous = metadata[field]
                metadata[field] = bad
                assert (await owner.post(route, json={"account_id": ident})).status_code == 409
                assert not Store(path).get("creators", creator_id).get("stripe_account_id")
                metadata[field] = previous
            monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_live_other")
            other_gateway = FakeGateway("sk_live_other")
            other_gateway.accounts = gateway.accounts
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: other_gateway)
            with pytest.raises(HTTPException) as error:
                await payments.reconcile_account(creator_id, ident)
            assert error.value.status_code == 409
            monkeypatch.setenv("MARKETPLACE_STRIPE_KEY", "sk_test_example")
            result = await owner.post(route, json={"account_id": ident})
            assert result.status_code == 200 and result.json()["configured"] is True
            assert Store(path).get("creators", creator_id)["stripe_account_id"] == ident
    asyncio.run(run())


def test_native_quote_rechecks_observation_freshness_before_paying(setup):
    path, gateway, _, _ = setup
    async def run():
        owner, public, account, campaign, ids = await native_rewards(setup)
        async with closing_clients(owner, public):
            payments = pay.Payments(lambda: path, gateway_factory=lambda secret: gateway)
            quote = (await payments.quote_batch(account["creator"]["id"], "usd"))["quote"]
            earning = Store(path).get("earnings", ids[0])
            post = Store(path).get("campaign_native_posts", earning["tracked_post_id"])
            from datetime import datetime, timezone
            post["observed_at"] = datetime.fromtimestamp(time.time()-86401, timezone.utc).isoformat()
            Store(path).put("campaign_native_posts", post["id"], post)
            with pytest.raises(HTTPException) as error:
                await payments.confirm_quote(quote["id"])
            assert error.value.status_code == 409 and not gateway.requests
    asyncio.run(run())


def test_public_cpm_availability_uses_remaining_budget_and_campaign_window():
    from datetime import datetime, timedelta, timezone
    campaign = {"id": "campaign", "public": True, "status": "open", "budget_cents": 1000,
        "funded_cents": 1000, "committed_cents": 950, "reward_cents": 100,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reward_policy": {"mode": "cpm", "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                          "rights_granted": True, "rights_grant": "Permission to clip this source."}}
    assert portal.campaign_available(campaign)
    campaign["reward_policy"]["mode"] = "fixed"
    assert not portal.campaign_available(campaign)
    campaign["reward_policy"]["mode"] = "cpm"
    campaign["reward_policy"]["ends_at"] = (datetime.now(timezone.utc)-timedelta(days=1)).isoformat()
    assert not portal.campaign_available(campaign)
