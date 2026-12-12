"""Optional Stripe funding and Connect transfers for the self-hosted marketplace.

Payment calls require owner actions or the separately enabled automatic payout
setting. Verified charges are funding, not escrow; a Connect transfer is not
confirmation of a bank settlement.
"""
import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_store import Store

STRIPE_VERSION = "2026-11-18.endive"
IDEMPOTENCY_WINDOW = 23 * 3600
FUNDING_CURRENCIES = ("usd", "eur", "gbp", "cad", "aud", "nzd", "chf", "sgd", "zar", "sek", "nok", "dkk")


def now():
    return datetime.now(timezone.utc).isoformat()


def key(output_dir):
    saved = Store(output_dir).get("providers", "marketplace_stripe")
    values = (saved or {}).get("values", {})
    return values.get("api_key") if "api_key" in values else os.environ.get("MARKETPLACE_STRIPE_KEY")


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    public_enabled: bool = False
    public_base_url: str = Field(default="", max_length=2083)
    default_country: str = Field(default="", pattern=r"^(|[A-Z]{2})$")
    auto_transfers_enabled: bool = False
    native_enabled: bool = False

    @field_validator("public_base_url")
    @classmethod
    def validate_base(cls, value):
        value = value.strip().rstrip("/")
        if not value:
            return ""
        import ipaddress
        try:
            parsed = urlsplit(value)
            local = parsed.hostname == "localhost"
            try:
                local = local or ipaddress.ip_address(parsed.hostname or "").is_loopback
            except ValueError:
                pass
            if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                    or parsed.path not in ("", "/") or parsed.scheme not in ("https", "http")
                    or (parsed.scheme == "http" and not local) or parsed.port == 0):
                raise ValueError
        except ValueError:
            raise ValueError("Use an HTTPS site origin, or a loopback HTTP development origin.") from None
        return value


def settings(output_dir):
    return Settings.model_validate(Store(output_dir).get("marketplace_settings", "public") or {}).model_dump()


def configured(output_dir):
    return bool(re.fullmatch(r"(?:sk|rk)_(?:test|live)_[A-Za-z0-9_]+", key(output_dir) or "") and settings(output_dir)["public_base_url"])


def test_mode(output_dir):
    secret = key(output_dir) or ""
    return secret.startswith(("sk_test_", "rk_test_")) if secret else None


class ProviderError(Exception):
    """A safe provider failure; no raw response body or secret is exposed."""


class Gateway:
    def __init__(self, api_key):
        self.api_key = api_key
        self.fingerprint = fingerprint(api_key)
        self.test_mode = api_key.startswith(("sk_test_", "rk_test_"))

    async def request(self, method, path, *, data=None, params=None, idempotency=None):
        headers = {"Stripe-Version": STRIPE_VERSION}
        if idempotency:
            headers["Idempotency-Key"] = idempotency
        async with httpx.AsyncClient(timeout=45, trust_env=False, follow_redirects=False) as client:
            response = await client.request(method, "https://api.stripe.com/v1/" + path,
                auth=httpx.BasicAuth(self.api_key, ""), headers=headers, data=data, params=params)
        if not 200 <= response.status_code < 300:
            raise ProviderError("The payment provider rejected the request. Review the provider dashboard before retrying.")
        result = response.json()
        if not isinstance(result, dict):
            raise ProviderError("The payment provider returned an invalid response.")
        return result

    async def checkout(self, record, base):
        return await self.request("POST", "checkout/sessions", idempotency="os-funding-" + record["id"], data={
            "mode": "payment", "client_reference_id": record["id"], "metadata[funding_id]": record["id"],
            "metadata[campaign_id]": record["campaign_id"], "success_url": base + "/#marketplace-funded",
            "cancel_url": base + "/#marketplace-funded", "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": record["currency"],
            "line_items[0][price_data][unit_amount]": str(record["amount_cents"]),
            "line_items[0][price_data][product_data][name]": "Creator campaign funding",
            "payment_intent_data[metadata][funding_id]": record["id"],
            "payment_intent_data[metadata][campaign_id]": record["campaign_id"]})

    async def funding(self, session_id):
        session = await self.request("GET", "checkout/sessions/" + session_id)
        intent = session.get("payment_intent")
        if not isinstance(intent, str) or not re.fullmatch(r"pi_[A-Za-z0-9_]+", intent):
            return session, None
        payment = await self.request("GET", "payment_intents/" + intent)
        charge_id = payment.get("latest_charge")
        charge = await self.request("GET", "charges/" + charge_id) if isinstance(charge_id, str) and re.fullmatch(r"ch_[A-Za-z0-9_]+", charge_id) else None
        return session, charge

    async def account(self, creator, country):
        return await self.request("POST", "accounts", idempotency="os-creator-" + creator["id"], data={
            "country": country, "controller[fees][payer]": "application", "controller[losses][payments]": "application",
            "controller[stripe_dashboard][type]": "express", "capabilities[transfers][requested]": "true",
            "metadata[creator_id]": creator["id"], "metadata[onboarding_id]": creator["onboarding_id"],
            "metadata[openshorts_mode]": "test" if self.test_mode else "live"})

    async def account_status(self, account_id):
        return await self.request("GET", "accounts/" + account_id)

    async def account_link(self, account_id, base):
        return await self.request("POST", "account_links", data={"account": account_id,
            "refresh_url": base + "/#marketplace", "return_url": base + "/#marketplace", "type": "account_onboarding"})

    async def transfer(self, record):
        return await self.request("POST", "transfers", idempotency="os-reward-" + record["id"], data={
            "amount": str(record["amount_cents"]), "currency": record["currency"], "destination": record["destination"],
            "transfer_group": record.get("transfer_group") or "os_campaign_" + record["campaign_id"], "metadata[payout_id]": record["id"],
            "metadata[earning_id]": record.get("earning_id") or record.get("submission_id") or "batch_" + record["quote_id"],
            "metadata[creator_id]": record["creator_id"]})

    async def transfer_status(self, ident):
        return await self.request("GET", "transfers/" + ident)

    async def find_transfer(self, record, max_pages=20):
        """The provider transfer made for this payout record, or None when the
        provider lists none. Raises ProviderError when that cannot be told."""
        params = {"destination": record["destination"], "limit": "100",
                  "transfer_group": record.get("transfer_group") or "os_campaign_" + record["campaign_id"]}
        for _ in range(max_pages):
            page = await self.request("GET", "transfers", params=params)
            items = page.get("data")
            if not isinstance(items, list):
                raise ProviderError("The payment provider returned an invalid transfer list.")
            for item in items:
                if isinstance(item, dict) and (item.get("metadata") or {}).get("payout_id") == record["id"]:
                    return item
            if not page.get("has_more") or not items or not isinstance(items[-1], dict) or not items[-1].get("id"):
                return None
            params["starting_after"] = str(items[-1]["id"])
        raise ProviderError("Too many provider transfers to verify this payout; review it in the provider dashboard.")


class FundingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount_cents: int = Field(ge=1, le=100_000_000, strict=True)
    request_id: uuid.UUID


class QuoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    creator_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    currency: str = Field(pattern=r"^[a-z]{3}$")


class FundingReconcile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(pattern=r"^cs_[A-Za-z0-9_]{1,240}$")


class TransferReconcile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transfer_id: str = Field(pattern=r"^tr_[A-Za-z0-9_]{1,240}$")


class ReleaseRequest(BaseModel):
    """The owner reviewed a refused payout or funding request in the provider
    dashboard before releasing it."""
    model_config = ConfigDict(extra="forbid")
    reviewed_provider_dashboard: bool = Field(strict=True)
    reason: str = Field(min_length=10, max_length=2000)


def transfer_payout_id(submission_id, attempt=0):
    """A reward's payout id (and so its provider idempotency key): a new one
    for each attempt after the owner released a refused one."""
    suffix = f":{int(attempt)}" if attempt else ""
    return hashlib.sha256(("transfer:" + submission_id + suffix).encode()).hexdigest()[:32]


class AccountReconcile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=r"^acct_[A-Za-z0-9_]{1,240}$")


def available(campaign):
    return max(0, min(campaign["budget_cents"], campaign.get("funded_cents", 0)) - campaign["committed_cents"])


class Payments:
    def __init__(self, output_dir, gateway_factory=Gateway):
        self.output_dir = output_dir
        self.gateway_factory = gateway_factory

    @property
    def store(self):
        return Store(self.output_dir())

    def gateway(self):
        secret = key(self.output_dir())
        if not configured(self.output_dir()):
            raise HTTPException(409, "Configure the marketplace payment provider and site origin first.")
        return self.gateway_factory(secret)

    def match_provider(self, record, gateway):
        if record["key_fingerprint"] != gateway.fingerprint:
            raise HTTPException(409, "Restore the original payment-provider configuration before reconciling this record.")

    async def create_funding(self, campaign_id, body):
        gateway = self.gateway()
        ident = hashlib.sha256(f"{campaign_id}:{body.request_id}".encode()).hexdigest()[:32]
        with self.store.transaction() as connection:
            campaign = Store.read(connection, "campaigns", campaign_id)
            if campaign is None:
                raise HTTPException(404, "Campaign not found")
            if campaign["currency"] not in FUNDING_CURRENCIES:
                raise HTTPException(409, "Provider funding supports only the listed two-decimal currencies.")
            bound = campaign.get("payment_key_fingerprint")
            if bound and bound != gateway.fingerprint:
                raise HTTPException(409, "This campaign is bound to its original payment-provider configuration.")
            previous = Store.read(connection, "funding", ident)
            if previous:
                if previous["amount_cents"] != body.amount_cents:
                    raise HTTPException(409, "A funding request ID cannot be reused with a different amount.")
                self.match_provider(previous, gateway)
                if previous.get("checkout_url"):
                    return {"funding": public_record(previous)}
                if time.time() - previous["started_at"] > IDEMPOTENCY_WINDOW:
                    raise HTTPException(409, "This interrupted funding request needs provider-dashboard reconciliation before a new checkout is created.")
                record = previous
            else:
                outstanding = sum(__import__("json").loads(row[0])["amount_cents"] for row in connection.execute(
                    "SELECT data FROM records WHERE collection='funding'")
                    if __import__("json").loads(row[0])["campaign_id"] == campaign_id
                    and __import__("json").loads(row[0])["status"] in ("creating", "open", "unconfirmed"))
                if body.amount_cents + campaign.get("funded_cents", 0) + outstanding > campaign["budget_cents"]:
                    raise HTTPException(409, "Funding would exceed the campaign budget, including pending checkouts.")
                record = {"id": ident, "request_id": str(body.request_id), "campaign_id": campaign_id, "amount_cents": body.amount_cents,
                    "currency": campaign["currency"], "status": "creating", "credited_cents": 0, "created_at": now(),
                    "started_at": time.time(), "key_fingerprint": gateway.fingerprint, "test_mode": gateway.test_mode}
                campaign.update(payment_key_fingerprint=gateway.fingerprint, payment_test_mode=gateway.test_mode)
                Store.write(connection, "campaigns", campaign_id, campaign)
                Store.write(connection, "funding", ident, record)
        try:
            result = await gateway.checkout(record, settings(self.output_dir())["public_base_url"])
            if (not re.fullmatch(r"cs_[A-Za-z0-9_]+", str(result.get("id", "")))
                    or not str(result.get("url", "")).startswith("https://checkout.stripe.com/")):
                raise ProviderError("Invalid checkout response")
            record.update(status="open", session_id=result["id"], checkout_url=result["url"])
        except Exception as error:
            with self.store.transaction() as connection:
                current = Store.read(connection, "funding", ident)
                if current.get("charge_id"):
                    return {"funding": public_record(current)}
                current.update(status="unconfirmed")
                Store.write(connection, "funding", ident, current)
            raise HTTPException(502, "Checkout creation needs reconciliation. Retry this same request ID; do not pay another checkout.") from error
        # Another caller may already have reconciled this same idempotent session.
        with self.store.transaction() as connection:
            current = Store.read(connection, "funding", ident)
            if current.get("status") not in ("credited", "refunded", "partially_refunded"):
                current.update(status=record["status"], session_id=record["session_id"], checkout_url=record["checkout_url"])
                Store.write(connection, "funding", ident, current)
        return {"funding": public_record(current)}

    async def sync_funding(self, ident):
        gateway = self.gateway()
        record = self.store.get("funding", ident)
        if not record or not record.get("session_id"):
            raise HTTPException(409, "Reconcile checkout creation before verifying its payment.")
        self.match_provider(record, gateway)
        try:
            session, charge = await gateway.funding(record["session_id"])
        except Exception as error:
            raise HTTPException(502, "The funding status could not be verified with the provider.") from error
        if session.get("status") == "expired" and session.get("payment_status") != "paid":
            with self.store.transaction() as connection:
                current = Store.read(connection, "funding", ident)
                if not current.get("charge_id"):
                    current.update(status="expired")
                    Store.write(connection, "funding", ident, current)
            return {"funding": public_record(current), "campaign": self.store.get("campaigns", record["campaign_id"])}
        if session.get("payment_status") != "paid":
            if record.get("charge_id"):
                with self.store.transaction() as connection:
                    current = Store.read(connection, "funding", ident)
                    campaign = Store.read(connection, "campaigns", record["campaign_id"])
                    campaign["funded_cents"] = max(0, campaign.get("funded_cents", 0) - current.get("credited_cents", 0))
                    current.update(status="verification_hold", credited_cents=0)
                    Store.write(connection, "funding", ident, current)
                    Store.write(connection, "campaigns", campaign["id"], campaign)
                return {"funding": public_record(current), "campaign": campaign}
            return {"funding": public_record(record), "campaign": self.store.get("campaigns", record["campaign_id"])}
        meta = session.get("metadata") or {}
        valid = (session.get("id") == record["session_id"] and session.get("mode") == "payment"
            and session.get("amount_total") == record["amount_cents"] and session.get("currency") == record["currency"]
            and session.get("livemode") is (not gateway.test_mode)
            and meta.get("funding_id") == ident and meta.get("campaign_id") == record["campaign_id"]
            and isinstance(charge, dict) and re.fullmatch(r"ch_[A-Za-z0-9_]+", str(charge.get("id", "")))
            and charge.get("paid") is True and charge.get("captured") is True
            and charge.get("livemode") is (not gateway.test_mode)
            and charge.get("currency") == record["currency"] and charge.get("amount") == record["amount_cents"]
            and charge.get("amount_captured") == record["amount_cents"] and type(charge.get("amount_refunded")) is int
            and 0 <= charge["amount_refunded"] <= record["amount_cents"]
            and charge.get("payment_intent") == session.get("payment_intent"))
        if not valid:
            raise HTTPException(409, "The provider's charge does not match this campaign funding request.")
        credited = 0 if charge.get("disputed") else charge["amount_captured"] - charge["amount_refunded"]
        with self.store.transaction() as connection:
            current = Store.read(connection, "funding", ident)
            restoration_blocked = bool(current.get("charge_id") and credited > current.get("credited_cents", 0))
            if current.get("charge_id"):
                # Provider refund/dispute deductions are monotonic. A slow
                # earlier paid response cannot restore money after a reversal.
                credited = min(credited, current.get("credited_cents", 0))
            existing = Store.read(connection, "funding_charges", charge["id"])
            if existing and existing["funding_id"] != ident:
                raise HTTPException(409, "This provider charge has already funded another request.")
            if current.get("charge_id") and current["charge_id"] != charge["id"]:
                raise HTTPException(409, "This funding request's charge changed; owner reconciliation is required.")
            campaign = Store.read(connection, "campaigns", record["campaign_id"])
            delta = credited - current.get("credited_cents", 0)
            campaign["funded_cents"] = max(0, campaign.get("funded_cents", 0) + delta)
            current.update(credited_cents=credited, charge_id=charge["id"], verified_at=now(),
                status="verification_hold" if restoration_blocked else "disputed" if charge.get("disputed") else "credited" if credited == record["amount_cents"] else "refunded" if credited == 0 else "partially_refunded")
            Store.write(connection, "funding_charges", charge["id"], {"funding_id": ident})
            Store.write(connection, "funding", ident, current)
            Store.write(connection, "campaigns", campaign["id"], campaign)
        return {"funding": public_record(current), "campaign": campaign}

    async def reconcile_funding(self, ident, session_id):
        """Recover an existing checkout by reading it, never creating another."""
        gateway = self.gateway()
        record = self.store.get("funding", ident)
        if not record:
            raise HTTPException(404, "Funding request not found")
        self.match_provider(record, gateway)
        if record.get("session_id") and record["session_id"] != session_id:
            raise HTTPException(409, "This funding request is already bound to a different checkout")
        try:
            session, _ = await gateway.funding(session_id)
        except Exception as error:
            raise HTTPException(502, "The checkout could not be verified with the provider.") from error
        metadata = session.get("metadata") or {}
        if not (session.get("id") == session_id and session.get("mode") == "payment"
                and session.get("amount_total") == record["amount_cents"] and session.get("currency") == record["currency"]
                and session.get("livemode") is (not gateway.test_mode)
                and metadata.get("funding_id") == ident and metadata.get("campaign_id") == record["campaign_id"]):
            raise HTTPException(409, "The checkout does not match this funding request")
        with self.store.transaction() as connection:
            current = Store.read(connection, "funding", ident)
            self.match_provider(current, gateway)
            if current.get("session_id") and current["session_id"] != session_id:
                raise HTTPException(409, "This funding request already has a different checkout")
            current["session_id"] = session_id
            if not current.get("charge_id"):
                current["status"] = "open"
                if str(session.get("url", "")).startswith("https://checkout.stripe.com/"):
                    current["checkout_url"] = session["url"]
            Store.write(connection, "funding", ident, current)
        return await self.sync_funding(ident)

    @staticmethod
    def account_matches(creator, account):
        metadata = account.get("metadata") or {}
        return (metadata.get("creator_id") == creator["id"] and
                (not creator.get("onboarding_id") or
                 (metadata.get("onboarding_id") == creator["onboarding_id"] and
                  metadata.get("openshorts_mode") == ("test" if creator["onboarding_test_mode"] else "live"))))

    async def payout_account(self, creator_id, *, onboard=False):
        gateway = self.gateway()
        creator = self.store.get("creators", creator_id)
        config = settings(self.output_dir())
        if not creator:
            raise HTTPException(404, "Creator not found")
        if creator.get("stripe_account_id"):
            self.match_provider(creator, gateway)
        elif onboard:
            if not config["default_country"]:
                raise HTTPException(409, "The owner must configure the Connect account country first.")
            with self.store.transaction() as connection:
                creator = Store.read(connection, "creators", creator_id)
                started = creator.get("onboarding_started")
                if started:
                    self.match_provider(creator, gateway)
                if started and time.time() - started > IDEMPOTENCY_WINDOW:
                    raise HTTPException(409, "Interrupted payout onboarding needs owner reconciliation before creating another account.")
                creator.setdefault("onboarding_started", time.time())
                creator.setdefault("onboarding_id", uuid.uuid4().hex)
                creator.setdefault("onboarding_test_mode", gateway.test_mode)
                creator.setdefault("onboarding_country", config["default_country"])
                creator["key_fingerprint"] = gateway.fingerprint
                Store.write(connection, "creators", creator_id, creator)
            try:
                account = await gateway.account(creator, creator["onboarding_country"])
                if (not re.fullmatch(r"acct_[A-Za-z0-9_]+", str(account.get("id", "")))
                        or not self.account_matches(creator, account)):
                    raise ProviderError("Invalid creator account response")
            except Exception as error:
                raise HTTPException(502, "Payout onboarding needs reconciliation. Retry this creator's existing request.") from error
            with self.store.transaction() as connection:
                creator = Store.read(connection, "creators", creator_id)
                creator["stripe_account_id"] = account["id"]
                Store.write(connection, "creators", creator_id, creator)
        else:
            return {"configured": False, "details_submitted": False, "payouts_enabled": False}
        if onboard:
            try:
                result = await gateway.account_link(creator["stripe_account_id"], config["public_base_url"])
            except Exception as error:
                raise HTTPException(502, "The payout provider could not create an onboarding link. Retry this account's onboarding.") from error
            if not str(result.get("url", "")).startswith("https://connect.stripe.com/"):
                raise HTTPException(502, "The provider returned an invalid onboarding URL.")
            return {"url": result["url"]}
        try:
            result = await gateway.account_status(creator["stripe_account_id"])
        except Exception as error:
            raise HTTPException(502, "The payout account status could not be verified with the provider.") from error
        if result.get("id") != creator["stripe_account_id"] or not self.account_matches(creator, result):
            raise HTTPException(409, "The payout account does not match this creator.")
        return {"configured": True, "details_submitted": bool(result.get("details_submitted")),
                "payouts_enabled": bool(result.get("payouts_enabled")),
                "transfers_enabled": (result.get("capabilities") or {}).get("transfers") == "active"}

    async def reconcile_account(self, creator_id, account_id):
        gateway = self.gateway()
        creator = self.store.get("creators", creator_id)
        if not creator:
            raise HTTPException(404, "Creator not found")
        if not creator.get("onboarding_id") or not creator.get("onboarding_started"):
            raise HTTPException(409, "There is no interrupted onboarding request to reconcile")
        self.match_provider(creator, gateway)
        if creator.get("stripe_account_id") and creator["stripe_account_id"] != account_id:
            raise HTTPException(409, "This creator is already bound to a different payout account")
        try:
            account = await gateway.account_status(account_id)
        except Exception as error:
            raise HTTPException(502, "The payout account could not be verified with the provider.") from error
        if account.get("id") != account_id or not self.account_matches(creator, account):
            raise HTTPException(409, "The payout account does not match this onboarding request and payment mode")
        with self.store.transaction() as connection:
            current = Store.read(connection, "creators", creator_id)
            self.match_provider(current, gateway)
            if current.get("onboarding_id") != creator["onboarding_id"] or (current.get("stripe_account_id") and current["stripe_account_id"] != account_id):
                raise HTTPException(409, "The creator's payout account changed")
            current["stripe_account_id"] = account_id
            Store.write(connection, "creators", creator_id, current)
        return await self.payout_account(creator_id)

    async def transfer(self, submission_id):
        gateway = self.gateway()
        current_earning = self.store.get("earnings", submission_id) or {}
        attempt = current_earning.get("payout_attempt") if isinstance(current_earning, dict) else 0
        attempt = attempt if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 0 else 0
        payout_id = transfer_payout_id(submission_id, attempt)
        previous = self.store.get("payouts", payout_id)
        if previous:
            self.match_provider(previous, gateway)
            if previous.get("provider_reference"):
                return await self.sync_transfer(payout_id)
            if time.time() - previous["started_at"] > IDEMPOTENCY_WINDOW:
                raise HTTPException(409, "This uncertain transfer needs provider-dashboard reconciliation. Its idempotency window has elapsed.")
            record = previous
            await self.refresh_campaign_funding(record["campaign_id"])
            campaign = self.store.get("campaigns", record["campaign_id"])
            if campaign.get("funded_cents", 0) < campaign.get("settled_cents", 0) + campaign.get("transfer_reserved_cents", 0):
                raise HTTPException(409, "Campaign funding changed; this uncertain transfer needs provider review.")
        else:
            earning = self.store.get("earnings", submission_id)
            if not earning or not earning.get("creator_id"):
                raise HTTPException(409, "A creator-owned approved reward is required.")
            if earning["currency"] not in FUNDING_CURRENCIES:
                raise HTTPException(409, "Provider transfers do not support this campaign currency.")
            if earning.get("tracked_post_id"):
                raise HTTPException(409, "Tracked rewards require an exact eligible payout batch quote.")
            await self.refresh_campaign_funding(earning["campaign_id"])
            status = await self.payout_account(earning["creator_id"])
            if not status["configured"] or not status["payouts_enabled"] or not status.get("transfers_enabled"):
                raise HTTPException(409, "The creator must complete payout onboarding first.")
            with self.store.transaction() as connection:
                previous = Store.read(connection, "payouts", payout_id)
                if previous:
                    record = previous
                else:
                    earning = Store.read(connection, "earnings", submission_id)
                    if earning["status"] != "owed":
                        raise HTTPException(409, "This reward is already settled or has a transfer in progress.")
                    campaign = Store.read(connection, "campaigns", earning["campaign_id"])
                    creator = Store.read(connection, "creators", earning["creator_id"])
                    if campaign.get("funded_cents", 0) < campaign.get("settled_cents", 0) + campaign.get("transfer_reserved_cents", 0) + earning["amount_cents"]:
                        raise HTTPException(409, "Verified campaign funding cannot cover this transfer.")
                    record = {"id": payout_id, "earning_id": submission_id, "submission_id": earning.get("submission_id", submission_id), "creator_id": creator["id"],
                        "campaign_id": campaign["id"], "amount_cents": earning["amount_cents"], "currency": earning["currency"],
                        "destination": creator["stripe_account_id"], "method": "stripe_connect", "status": "pending",
                        "key_fingerprint": gateway.fingerprint, "started_at": time.time(), "created_at": now(), "reserved": True,
                        "test_mode": gateway.test_mode}
                    earning.update(status="transferring", payout_id=payout_id)
                    campaign["transfer_reserved_cents"] = campaign.get("transfer_reserved_cents", 0) + earning["amount_cents"]
                    Store.write(connection, "earnings", submission_id, earning)
                    Store.write(connection, "campaigns", campaign["id"], campaign)
                    Store.write(connection, "payouts", payout_id, record)
        self.match_provider(record, gateway)
        try:
            result = await gateway.transfer(record)
            return self.finish_transfer(record, result)
        except Exception as error:
            with self.store.transaction() as connection:
                current = Store.read(connection, "payouts", payout_id)
                if current["status"] != "transferred":
                    current.update(status="unconfirmed", message="Provider response uncertain; reconcile this transfer before another settlement.")
                    Store.write(connection, "payouts", payout_id, current)
            if isinstance(error, HTTPException):
                raise
            raise HTTPException(502, "Transfer response uncertain. Reconcile this same payout instead of recording another payment.") from error

    def finish_transfer(self, record, result):
        if record.get("batch"):
            return self.finish_batch_transfer(record, result)
        valid = (re.fullmatch(r"tr_[A-Za-z0-9_]+", str(result.get("id", "")))
            and result.get("amount") == record["amount_cents"] and result.get("currency") == record["currency"]
            and result.get("destination") == record["destination"]
            and (result.get("metadata") or {}).get("payout_id") == record["id"]
            and result.get("livemode") is (not record["test_mode"])
            and type(result.get("amount_reversed")) is int and 0 <= result["amount_reversed"] <= record["amount_cents"]
            and type(result.get("reversed")) is bool
            and result["reversed"] is (result["amount_reversed"] == record["amount_cents"]))
        if not valid:
            raise HTTPException(409, "The provider transfer does not match this reward or needs reversal review.")
        with self.store.transaction() as connection:
            current = Store.read(connection, "payouts", record["id"])
            if current.get("provider_reference") and current["provider_reference"] != result["id"]:
                raise HTTPException(409, "This payout is already bound to a different provider transfer")
            existing = Store.read(connection, "provider_transfers", result["id"])
            if existing and existing["payout_id"] != record["id"]:
                raise HTTPException(409, "This provider transfer is already recorded for another reward.")
            campaign = Store.read(connection, "campaigns", record["campaign_id"])
            earning_key = record.get("earning_id", record["submission_id"])
            earning = Store.read(connection, "earnings", earning_key)
            net = record["amount_cents"] - result["amount_reversed"]
            if current.get("provider_reference"):
                net = min(net, current.get("accounted_cents", 0))
            if current.get("reserved"):
                campaign["transfer_reserved_cents"] = max(0, campaign.get("transfer_reserved_cents", 0) - record["amount_cents"])
            campaign["settled_cents"] += net - current.get("accounted_cents", 0)
            status = "transferred" if net == record["amount_cents"] else "transfer_reversed" if net == 0 else "transfer_partially_reversed"
            earning.update(status=status, payout_id=record["id"])
            current.update(status=status, provider_reference=result["id"], verified_at=now(), accounted_cents=net, reserved=False,
                message="Transferred to the connected Stripe balance; bank settlement is separate." if status == "transferred" else "Transfer reversal recorded; owner review is required before another settlement.")
            Store.write(connection, "earnings", earning_key, earning)
            Store.write(connection, "campaigns", record["campaign_id"], campaign)
            Store.write(connection, "payouts", record["id"], current)
            Store.write(connection, "provider_transfers", result["id"], {"payout_id": record["id"]})
        return {"payout": public_record(current)}

    async def refresh_campaign_funding(self, campaign_id):
        for value in self.store.all("funding", None):
            if value["campaign_id"] == campaign_id and value.get("session_id") and value.get("charge_id"):
                await self.sync_funding(value["id"])

    async def sync_transfer(self, ident):
        record = self.store.get("payouts", ident)
        if not record or record.get("method") != "stripe_connect":
            raise HTTPException(404, "Provider transfer not found")
        gateway = self.gateway()
        self.match_provider(record, gateway)
        if record.get("provider_reference"):
            try:
                result = await gateway.transfer_status(record["provider_reference"])
            except Exception as error:
                raise HTTPException(502, "The transfer status could not be verified.") from error
            return self.finish_transfer(record, result)
        if record.get("batch"):
            return await self.confirm_quote(record["quote_id"])
        return await self.transfer(record.get("earning_id", record["submission_id"]))

    async def reconcile_transfer(self, ident, transfer_id):
        record = self.store.get("payouts", ident)
        if not record or record.get("method") != "stripe_connect":
            raise HTTPException(404, "Provider transfer not found")
        gateway = self.gateway()
        self.match_provider(record, gateway)
        if record.get("provider_reference") and record["provider_reference"] != transfer_id:
            raise HTTPException(409, "This payout is already bound to a different provider transfer")
        try:
            result = await gateway.transfer_status(transfer_id)
        except Exception as error:
            raise HTTPException(502, "The transfer could not be verified with the provider.") from error
        if result.get("id") != transfer_id:
            raise HTTPException(409, "The provider returned a different transfer")
        return self.finish_transfer(record, result)

    async def quote_batch(self, creator_id, currency):
        from local_campaign_rewards import eligible_batch
        gateway = self.gateway()
        if currency not in FUNDING_CURRENCIES:
            raise HTTPException(409, "Provider transfers do not support this currency.")
        if not settings(self.output_dir())["native_enabled"]:
            raise HTTPException(409, "Native campaign rewards are disabled.")
        creator = self.store.get("creators", creator_id)
        if not creator:
            raise HTTPException(404, "Creator not found")
        selected = eligible_batch(self.output_dir(), creator_id, currency)
        for campaign_id in selected["campaign_allocations"]:
            await self.refresh_campaign_funding(campaign_id)
        identity = hashlib.sha256((gateway.fingerprint + ":" + selected["quote_id"]).encode()).hexdigest()[:32]
        # A quote whose transfer the owner released keeps its record; the
        # same rewards quoted again get a new identity (and idempotency key).
        for attempt in range(1, 51):
            held = self.store.get("payout_quotes", identity)
            if not held or held.get("status") != "released":
                break
            identity = hashlib.sha256((gateway.fingerprint + ":" + selected["quote_id"] + f":{attempt}").encode()).hexdigest()[:32]
        else:
            raise HTTPException(409, "These rewards were released too many times; review them in the provider dashboard.")
        value = {**selected, "id": identity, "creator_display_name": creator["display_name"],
                 "creator_username": creator["username"], "key_fingerprint": gateway.fingerprint, "test_mode": gateway.test_mode,
                 "status": "quoted", "created_at": now(), "expires_at": datetime.fromtimestamp(time.time()+900, timezone.utc).isoformat()}
        value["earnings"] = [{name: earning[name] for name in ("id", "campaign_id", "submission_id", "amount_cents", "currency")}
            for ident in selected["earning_ids"] if (earning := self.store.get("earnings", ident))]
        with self.store.transaction() as connection:
            previous = Store.read(connection, "payout_quotes", identity)
            if previous and (previous.get("status") != "quoted" or previous["expires_at"] > now()):
                value = previous
            else:
                Store.write(connection, "payout_quotes", identity, value)
        return {"quote": public_record(value)}

    async def confirm_quote(self, ident, *, automated=False):
        from local_campaign_rewards import validate_batch
        gateway = self.gateway()
        quote = self.store.get("payout_quotes", ident)
        if not quote:
            raise HTTPException(404, "Payout quote not found")
        self.match_provider(quote, gateway)
        payout_id = hashlib.sha256(("batch:" + ident).encode()).hexdigest()[:32]
        previous = self.store.get("payouts", payout_id)
        if previous and previous.get("provider_reference"):
            return await self.sync_transfer(payout_id)
        if previous and time.time() - previous["started_at"] > IDEMPOTENCY_WINDOW:
            raise HTTPException(409, "This uncertain batch needs provider-dashboard reconciliation; its idempotency window has elapsed.")
        if not previous and quote["expires_at"] <= now():
            raise HTTPException(409, "This payout quote expired. Review a fresh quote before confirming.")
        for campaign_id in quote["campaign_allocations"]:
            await self.refresh_campaign_funding(campaign_id)
        account = await self.payout_account(quote["creator_id"])
        if not account["configured"] or not account["payouts_enabled"] or not account.get("transfers_enabled"):
            raise HTTPException(409, "The creator must complete payout onboarding first.")
        with self.store.transaction() as connection:
            previous = Store.read(connection, "payouts", payout_id)
            config = Settings.model_validate(Store.read(connection, "marketplace_settings", "public") or {})
            if not previous and (not config.native_enabled or (automated and not
                    (config.public_enabled and config.auto_transfers_enabled))):
                raise HTTPException(409, "New native transfers are disabled. Existing payouts can still be reconciled.")
            validate_batch(self.output_dir(), quote, connection=connection,
                           allow_reserved_payout_id=payout_id if previous else None)
            creator = Store.read(connection, "creators", quote["creator_id"])
            self.match_provider(creator, gateway)
            if previous:
                self.match_provider(previous, gateway)
                record = previous
                for campaign_id in record["campaign_allocations"]:
                    campaign = Store.read(connection, "campaigns", campaign_id)
                    if campaign.get("funded_cents", 0) < campaign.get("settled_cents", 0) + campaign.get("transfer_reserved_cents", 0):
                        raise HTTPException(409, "Campaign funding changed; reconcile the existing batch with the provider.")
            else:
                amounts = {}
                for earning_id in quote["earning_ids"]:
                    earning = Store.read(connection, "earnings", earning_id)
                    if not earning or earning["status"] != "owed" or earning.get("payment_hold"):
                        raise HTTPException(409, "The quoted rewards changed. Review a fresh quote.")
                    amounts[earning_id] = earning["amount_cents"]
                if sum(amounts.values()) != quote["amount_cents"]:
                    raise HTTPException(409, "The quoted payout amount changed")
                for campaign_id, allocation in quote["campaign_allocations"].items():
                    campaign = Store.read(connection, "campaigns", campaign_id)
                    if campaign.get("payment_key_fingerprint") != gateway.fingerprint:
                        raise HTTPException(409, "A campaign's payment configuration changed")
                    if campaign.get("funded_cents", 0) < campaign.get("settled_cents", 0) + campaign.get("transfer_reserved_cents", 0) + allocation:
                        raise HTTPException(409, "Verified campaign funding cannot cover this quoted payout")
                    campaign["transfer_reserved_cents"] = campaign.get("transfer_reserved_cents", 0) + allocation
                    Store.write(connection, "campaigns", campaign_id, campaign)
                record = {"id": payout_id, "quote_id": ident, "batch": True, "earning_ids": quote["earning_ids"],
                    "earning_amounts": amounts, "campaign_allocations": quote["campaign_allocations"],
                    "creator_id": quote["creator_id"], "amount_cents": quote["amount_cents"], "currency": quote["currency"],
                    "destination": creator["stripe_account_id"], "method": "stripe_connect", "status": "pending",
                    "key_fingerprint": gateway.fingerprint, "test_mode": gateway.test_mode, "reserved": True,
                    "transfer_group": "os_batch_" + ident, "created_at": now(), "started_at": time.time()}
                for earning_id in quote["earning_ids"]:
                    earning = Store.read(connection, "earnings", earning_id)
                    earning.update(status="transferring", payout_id=payout_id)
                    Store.write(connection, "earnings", earning_id, earning)
                quote.update(status="confirmed", payout_id=payout_id)
                Store.write(connection, "payout_quotes", ident, quote)
                Store.write(connection, "payouts", payout_id, record)
        try:
            return self.finish_batch_transfer(record, await gateway.transfer(record))
        except Exception as error:
            with self.store.transaction() as connection:
                current = Store.read(connection, "payouts", payout_id)
                if not current.get("provider_reference"):
                    current.update(status="unconfirmed", message="Provider response uncertain; reconcile the existing batch before any other settlement.")
                    Store.write(connection, "payouts", payout_id, current)
            if isinstance(error, HTTPException):
                raise
            raise HTTPException(502, "The quoted transfer needs provider reconciliation.") from error

    def finish_batch_transfer(self, record, result):
        valid = (re.fullmatch(r"tr_[A-Za-z0-9_]+", str(result.get("id", "")))
            and result.get("amount") == record["amount_cents"] and result.get("currency") == record["currency"]
            and result.get("destination") == record["destination"]
            and (result.get("metadata") or {}).get("payout_id") == record["id"]
            and result.get("livemode") is (not record["test_mode"])
            and type(result.get("amount_reversed")) is int and 0 <= result["amount_reversed"] <= record["amount_cents"]
            and type(result.get("reversed")) is bool
            and result["reversed"] is (result["amount_reversed"] == record["amount_cents"]))
        if not valid:
            raise HTTPException(409, "The provider transfer does not match the confirmed payout quote")
        with self.store.transaction() as connection:
            current = Store.read(connection, "payouts", record["id"])
            if current.get("provider_reference") and current["provider_reference"] != result["id"]:
                raise HTTPException(409, "This payout is already bound to a different provider transfer")
            existing = Store.read(connection, "provider_transfers", result["id"])
            if existing and existing["payout_id"] != record["id"]:
                raise HTTPException(409, "The transfer is already recorded for a different payout")
            net = record["amount_cents"] - result["amount_reversed"]
            if current.get("provider_reference"):
                net = min(net, current.get("accounted_cents", 0))
            previous_allocations = current.get("accounted_allocations", {})
            allocations, remaining = {}, net
            # Reverse allocations from the final campaign backwards. Unlike
            # per-campaign rounding, this cannot over-credit a small campaign
            # or increase one campaign's settled balance during a reversal.
            for campaign_id, allocation in sorted(record["campaign_allocations"].items()):
                share = min(remaining, allocation)
                remaining -= share
                allocations[campaign_id] = share
                campaign = Store.read(connection, "campaigns", campaign_id)
                campaign["settled_cents"] += share - previous_allocations.get(campaign_id, 0)
                if current.get("reserved"):
                    campaign["transfer_reserved_cents"] = max(0, campaign.get("transfer_reserved_cents", 0) - allocation)
                Store.write(connection, "campaigns", campaign_id, campaign)
            status = "transferred" if net == record["amount_cents"] else "transfer_reversed" if net == 0 else "transfer_partially_reversed"
            for earning_id in record["earning_ids"]:
                earning = Store.read(connection, "earnings", earning_id)
                earning.update(status=status, payout_id=record["id"])
                Store.write(connection, "earnings", earning_id, earning)
            current.update(status=status, reserved=False, accounted_cents=net, accounted_allocations=allocations,
                provider_reference=result["id"], verified_at=now(),
                message="Transferred to the connected Stripe balance; bank settlement is separate." if status == "transferred" else
                    "Transfer reversal recorded; owner review is required before another settlement.")
            Store.write(connection, "payouts", record["id"], current)
            Store.write(connection, "provider_transfers", result["id"], {"payout_id": record["id"]})
        return {"payout": public_record(current)}

    async def release_payout(self, ident, body):
        """Release a payout the provider refused (audit F-09): after checking
        with the provider that no transfer exists for it, its rewards return
        to "owed" and the campaign reservation is freed. A transfer that does
        exist is recorded instead."""
        if not body.reviewed_provider_dashboard:
            raise HTTPException(400, "Review the payout in the provider dashboard before releasing it.")
        record = self.store.get("payouts", ident)
        if not record or record.get("method") != "stripe_connect":
            raise HTTPException(404, "Provider transfer not found")
        if record.get("status") == "released":
            return {"payout": public_record(record)}
        if record.get("provider_reference"):
            raise HTTPException(409, "This payout has a provider transfer; reconcile it instead.")
        started = record.get("started_at")
        in_flight = record.get("status") == "pending" and not (
            isinstance(started, (int, float)) and time.time() - started > IDEMPOTENCY_WINDOW)
        if record.get("status") not in ("unconfirmed", "pending") or in_flight:
            raise HTTPException(409, "Only a refused or interrupted payout can be released.")
        gateway = self.gateway()
        self.match_provider(record, gateway)
        try:
            found = await gateway.find_transfer(record)
        except Exception as error:
            print(f"⚠️ Marketplace payout {ident}: the provider transfer list could not be read "
                  f"({type(error).__name__}); the payout was not released.")
            raise HTTPException(502, "The provider could not confirm that no transfer exists. Try again, "
                                     "or reconcile the payout from the provider dashboard.") from error
        if found is not None:
            if record.get("batch"):
                return self.finish_batch_transfer(record, found)
            return self.finish_transfer(record, found)
        note = body.reason.strip()
        with self.store.transaction() as connection:
            current = Store.read(connection, "payouts", ident)
            if current.get("provider_reference") or current.get("status") not in ("unconfirmed", "pending"):
                raise HTTPException(409, "This payout changed; review it again.")
            if current.get("batch"):
                allocations = current.get("campaign_allocations") or {}
                earning_ids = list(current.get("earning_ids") or [])
            else:
                allocations = {current["campaign_id"]: current["amount_cents"]}
                earning_ids = [current.get("earning_id", current["submission_id"])]
            if current.get("reserved"):
                for campaign_id, allocation in allocations.items():
                    campaign = Store.read(connection, "campaigns", campaign_id)
                    if campaign:
                        campaign["transfer_reserved_cents"] = max(0, campaign.get("transfer_reserved_cents", 0) - allocation)
                        Store.write(connection, "campaigns", campaign_id, campaign)
            for earning_id in earning_ids:
                earning = Store.read(connection, "earnings", earning_id)
                if earning and earning.get("payout_id") == ident and earning.get("status") == "transferring":
                    earning["status"] = "owed"
                    earning.pop("payout_id", None)
                    if not current.get("batch"):
                        earning["payout_attempt"] = int(earning.get("payout_attempt") or 0) + 1
                    Store.write(connection, "earnings", earning_id, earning)
            if current.get("batch") and current.get("quote_id"):
                quote = Store.read(connection, "payout_quotes", current["quote_id"])
                if quote:
                    quote["status"] = "released"
                    Store.write(connection, "payout_quotes", current["quote_id"], quote)
            current.update(status="released", reserved=False, released_at=now(), resolution_note=note,
                           message="The owner released this refused payout after the provider listed no transfer for it.")
            Store.write(connection, "payouts", ident, current)
        print(f"Marketplace payout {ident} released by the owner; its rewards are owed again.")
        return {"payout": public_record(current)}

    def abandon_funding(self, ident, body):
        """Abandon a funding request whose checkout creation failed with no
        session (audit F-09): once its idempotency window has passed no
        checkout can come back for it, and it stops counting against the
        campaign budget."""
        if not body.reviewed_provider_dashboard:
            raise HTTPException(400, "Review the funding request in the provider dashboard before abandoning it.")
        with self.store.transaction() as connection:
            current = Store.read(connection, "funding", ident)
            if not current:
                raise HTTPException(404, "Funding request not found")
            if current.get("status") == "abandoned":
                return {"funding": public_record(current)}
            if current.get("status") not in ("unconfirmed", "creating") or current.get("session_id") or current.get("charge_id"):
                raise HTTPException(409, "Only a funding request without a checkout can be abandoned; verify a checkout with sync instead.")
            started = current.get("started_at")
            if not isinstance(started, (int, float)) or time.time() - started <= IDEMPOTENCY_WINDOW:
                raise HTTPException(409, "Retry this same funding request ID first; it can be abandoned once its idempotency window has passed.")
            current.update(status="abandoned", abandoned_at=now(), resolution_note=body.reason.strip(),
                           message="The owner abandoned this funding request; no checkout was created for it.")
            Store.write(connection, "funding", ident, current)
        return {"funding": public_record(current)}

    async def auto_tick(self):
        config = settings(self.output_dir())
        if not (config["public_enabled"] and config["native_enabled"] and config["auto_transfers_enabled"] and configured(self.output_dir())):
            return
        pairs = {(value["creator_id"], value["currency"]) for value in self.store.all("earnings", None)
            if value.get("tracked_post_id") and value.get("creator_id") and value["status"] == "owed"}
        for creator_id, currency in pairs:
            try:
                config = settings(self.output_dir())
                if not (config["public_enabled"] and config["native_enabled"] and config["auto_transfers_enabled"]):
                    break
                quote = (await self.quote_batch(creator_id, currency))["quote"]
                result = await self.confirm_quote(quote["id"], automated=True)
                outcome = {"status": result["payout"]["status"], "payout_id": result["payout"]["id"]}
            except HTTPException as error:
                outcome = {"status": "held", "reason": error.detail}
            except Exception:
                outcome = {"status": "held", "reason": "Automatic payout requires provider review"}
            self.store.put("marketplace_automation", creator_id + ":" + currency,
                {"creator_id": creator_id, "currency": currency, "checked_at": now(), **outcome})


def public_record(value):
    return {name: item for name, item in value.items() if name not in ("key_fingerprint", "payment_key_fingerprint", "destination", "started_at")}
