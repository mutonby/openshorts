"""Single-owner campaign review and an auditable local rewards ledger.

Budgets are spending limits, not deposits. Settlement entries record receipts
supplied by the operator; this module never moves money.
"""
import re
import uuid
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from local_store import Store, require_local_admin
import social_platforms


def now():
    return datetime.now(timezone.utc).isoformat()


class Campaign(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=180)
    brief: str = Field(min_length=1, max_length=10000)
    platforms: list[str] = Field(min_length=1, max_length=9)
    reward_cents: int = Field(ge=1, le=100_000_000, strict=True)
    budget_cents: int = Field(ge=1, le=100_000_000, strict=True)
    currency: str = Field(default="usd", pattern=r"^[a-z]{3}$")
    public: bool = False
    reward_policy: dict | None = None

    @field_validator("reward_policy")
    @classmethod
    def validate_policy(cls, value):
        if value is not None:
            from local_campaign_rewards import RewardPolicy
            return RewardPolicy.model_validate(value).model_dump(mode="json")
        return None


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    post_url: str = Field(max_length=2083)
    platform: str = Field(max_length=40)
    note: str = Field(default="", max_length=4000)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = Field(pattern=r"^(approved|rejected|changes_requested)$")
    review_note: str = Field(default="", max_length=4000)


class Metrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    views: int = Field(ge=0, le=10**12, strict=True)
    source_url: str = Field(max_length=2083)
    observed_at: AwareDatetime


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    submission_id: str
    reference: str = Field(min_length=1, max_length=180)
    note: str = Field(default="", max_length=4000)

    @field_validator("reference", mode="before")
    @classmethod
    def strip_reference(cls, value):
        return value.strip() if isinstance(value, str) else value


def canonical_post(value, platform):
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    path = parsed.path.rstrip("/")
    query = parse_qs(parsed.query)
    ident = None
    if platform == "youtube" and host in ("youtube.com", "youtu.be", "music.youtube.com"):
        ident = path.lstrip("/") if host == "youtu.be" else (query.get("v") or [None])[0]
        if not ident and (match := re.fullmatch(r"/(?:shorts|live|embed)/([A-Za-z0-9_-]{11})", path)):
            ident = match[1]
        if ident and re.fullmatch(r"[A-Za-z0-9_-]{11}", ident):
            return "https://www.youtube.com/watch?v=" + ident
    patterns = {
        "tiktok": (("tiktok.com",), r"/@[^/]+/video/(\d+)", "https://www.tiktok.com/@_/video/{}"),
        "instagram": (("instagram.com",), r"/(?:p|reel|reels|tv)/([A-Za-z0-9_-]+)", "https://www.instagram.com/p/{}/"),
        "x": (("x.com", "twitter.com"), r"/(?:[^/]+/status|i/web/status)/(\d+)", "https://x.com/i/status/{}"),
        "pinterest": (("pinterest.com",), r"/pin/(\d+)", "https://www.pinterest.com/pin/{}/"),
        "threads": (("threads.net", "threads.com"), r"/@[^/]+/post/([A-Za-z0-9_-]+)", "https://www.threads.net/@_/post/{}"),
    }
    if platform in patterns:
        hosts, pattern, template = patterns[platform]
        match = re.fullmatch(pattern, path)
        if host in hosts and match:
            # Keep the actual author in display URLs when the provider requires
            # it, but use the provider's post ID as the durable duplicate key.
            return parsed._replace(query="", fragment="", netloc=host).geturl().rstrip("/") if platform in ("tiktok", "threads") else template.format(match[1])
    if platform == "facebook" and host in ("facebook.com", "fb.watch"):
        match = re.search(r"/(?:reel|videos)/(\d+)$", path)
        ident = match[1] if match else (query.get("v") or [None])[0]
        if ident and re.fullmatch(r"\d+", ident):
            return "https://www.facebook.com/watch/?v=" + ident
    if platform == "linkedin" and host == "linkedin.com":
        match = re.search(r"(?:activity[:-])(\d+)", path)
        if match:
            return f"https://www.linkedin.com/feed/update/urn:li:activity:{match[1]}/"
    if platform == "bluesky" and host == "bsky.app" and re.fullmatch(r"/profile/[^/]+/post/[A-Za-z0-9]+", path):
        return "https://bsky.app" + path
    raise HTTPException(400, "Use the full public post link for the selected platform, including its post ID.")


def post_key(value, platform):
    if platform in ("tiktok", "threads"):
        return platform + ":" + value.rstrip("/").rsplit("/", 1)[-1]
    return platform + ":" + value


def public_url(value):
    from security_utils import assert_public_url, UnsafeURLError
    try:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or parsed.username or parsed.password:
            raise ValueError
        assert_public_url(value)
    except (ValueError, UnsafeURLError):
        raise HTTPException(400, "Enter a public HTTPS post or evidence URL.") from None
    return value


OVERVIEW_PAGE = 500


def build_router(output_dir):
    router = APIRouter(prefix="/api/local/marketplace")

    def store():
        return Store(output_dir())

    @router.get("")
    async def overview(request: Request, limit: int = Query(OVERVIEW_PAGE, ge=1, le=OVERVIEW_PAGE),
                       offset: int = Query(0, ge=0, le=10_000_000),
                       campaign_id: str | None = Query(None, pattern=r"^[a-f0-9]{32}$")):
        """Each collection newest first, ``limit`` records from ``offset``.
        ``campaign_id`` narrows campaigns, submissions, earnings, funding and
        payouts to one campaign. ``totals`` and ``truncated`` tell the page
        when a collection holds more than it received (audit F-19)."""
        require_local_admin(request)
        from local_marketplace_payments import configured, public_record, settings, test_mode, FUNDING_CURRENCIES
        from local_marketplace_public import creator_view
        records = store()
        config = settings(output_dir())
        payment_ready = configured(output_dir())
        filters = {name: (None, ()) for name in ("campaigns", "submissions", "earnings", "payouts", "funding", "creators")}
        if campaign_id:
            by_campaign = ("json_extract(data, '$.campaign_id')=?", (campaign_id,))
            filters.update(campaigns=("id=?", (campaign_id,)), submissions=by_campaign, earnings=by_campaign,
                           funding=by_campaign,
                           payouts=("json_extract(data, '$.campaign_id')=? OR "
                                    "json_extract(data, '$.campaign_allocations.\"' || ? || '\"') IS NOT NULL",
                                    (campaign_id, campaign_id)))
        listed, totals = {}, {}
        for name, (where, params) in filters.items():
            listed[name] = records.all(name, limit, where=where, params=params, offset=offset)
            totals[name] = records.count(name, where=where, params=params)
        return {"campaigns": [public_record(value) for value in listed["campaigns"]], "submissions": listed["submissions"],
                "earnings": listed["earnings"], "payouts": [public_record(value) for value in listed["payouts"]],
                "funding": [public_record(value) for value in listed["funding"]], "settings": config,
                "creators": [creator_view(value) for value in listed["creators"]],
                "page": {"limit": limit, "offset": offset, "campaign_id": campaign_id},
                "totals": totals,
                "truncated": {name: totals[name] > offset + len(listed[name]) for name in totals},
                "capabilities": {"local": True, "manual_settlement": True, "manual_metrics": True,
                                 "public_enabled": config["public_enabled"], "funding": payment_ready,
                                 "test_mode": test_mode(output_dir()),
                                 "funding_currencies": list(FUNDING_CURRENCIES),
                                 "transfers": payment_ready, "auto_transfers_supported": True,
                                 "native_enabled": config["native_enabled"],
                                 "automatic_payouts": bool(payment_ready and config["native_enabled"] and config["auto_transfers_enabled"]),
                                 "notice": "Budgets are limits, not escrow. Provider funding is verified before public rewards; transfers reach connected balances, while bank settlement is separate. Manual receipts record transfers made outside Klipperz."}}

    @router.post("/campaigns")
    async def campaign(body: Campaign, request: Request):
        require_local_admin(request)
        if social_platforms.unknown(body.platforms):
            raise HTTPException(400, "Unsupported publishing platform")
        if body.reward_cents > body.budget_cents:
            raise HTTPException(400, "The budget must cover at least one reward")
        if body.public:
            from local_marketplace_payments import FUNDING_CURRENCIES
            if body.currency not in FUNDING_CURRENCIES:
                raise HTTPException(400, "Public payment campaigns need a supported two-decimal currency.")
        value = {**body.model_dump(), "id": uuid.uuid4().hex, "status": "open", "created_at": now(),
                 "committed_cents": 0, "settled_cents": 0, "funded_cents": 0, "transfer_reserved_cents": 0}
        store().put("campaigns", value["id"], value)
        return value

    @router.patch("/campaigns/{ident}")
    async def campaign_status(ident: str, request: Request):
        require_local_admin(request)
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "Campaign settings must be valid JSON.") from None
        if (not isinstance(body, dict) or not body or set(body) - {"status", "public"}
                or ("status" in body and body["status"] not in ("open", "closed"))
                or ("public" in body and type(body["public"]) is not bool)):
            raise HTTPException(400, "Choose an open/closed status or public visibility")
        with store().transaction() as connection:
            value = Store.read(connection, "campaigns", ident)
            if value is None:
                raise HTTPException(404, "Campaign not found")
            if body.get("public") is True:
                from local_marketplace_payments import FUNDING_CURRENCIES
                if value["currency"] not in FUNDING_CURRENCIES:
                    raise HTTPException(400, "Public payment campaigns need a supported two-decimal currency.")
            value.update(body)
            Store.write(connection, "campaigns", ident, value)
        return value

    @router.post("/campaigns/{ident}/submissions")
    async def submit(ident: str, body: Submission, request: Request):
        require_local_admin(request)
        await __import__("asyncio").to_thread(public_url, body.post_url)
        # Normalize the fragment away; the same post cannot earn twice.
        url = canonical_post(body.post_url, body.platform)
        import hashlib
        key = hashlib.sha256(post_key(url, body.platform).encode()).hexdigest()
        with store().transaction() as connection:
            campaign = Store.read(connection, "campaigns", ident)
            if campaign is None:
                raise HTTPException(404, "Campaign not found")
            if campaign["status"] != "open":
                raise HTTPException(409, "Campaign is closed")
            if campaign.get("reward_policy") and campaign["reward_policy"].get("native_only", True):
                raise HTTPException(409, "This campaign accepts only its native clip workflow.")
            if body.platform not in campaign["platforms"]:
                raise HTTPException(400, "This platform is outside the campaign")
            previous = Store.read(connection, "submission_urls", key)
            if previous:
                raise HTTPException(409, "This post has already been submitted")
            value = {**body.model_dump(), "post_url": url, "id": uuid.uuid4().hex, "campaign_id": ident,
                     "status": "pending", "created_at": now(), "views": None, "reward_cents": campaign["reward_cents"],
                     "currency": campaign["currency"]}
            Store.write(connection, "submissions", value["id"], value)
            Store.write(connection, "submission_urls", key, {"submission_id": value["id"]})
        return value

    @router.patch("/submissions/{ident}")
    async def review(ident: str, body: Review, request: Request):
        require_local_admin(request)
        existing = store().get("submissions", ident)
        if existing and (existing.get("native") or existing.get("tracked_post_id")):
            from local_campaign_rewards import Rewards
            await __import__("asyncio").to_thread(Rewards(output_dir).review, ident, body.status, body.review_note)
            return store().get("submissions", ident)
        from local_marketplace_payments import key, fingerprint
        provider_fingerprint = fingerprint(key(output_dir()) or "")
        with store().transaction() as connection:
            value = Store.read(connection, "submissions", ident)
            if value is None:
                raise HTTPException(404, "Submission not found")
            if value["status"] == "approved":
                if body.status == "approved":
                    return value
                raise HTTPException(409, "An earned reward cannot be silently reversed")
            campaign = Store.read(connection, "campaigns", value["campaign_id"])
            if body.status == "approved":
                if campaign.get("public"):
                    if campaign.get("payment_key_fingerprint") != provider_fingerprint:
                        raise HTTPException(409, "Restore this campaign's original payment configuration before approving rewards.")
                limit = min(campaign["budget_cents"], campaign.get("funded_cents", 0)) if campaign.get("public") else campaign["budget_cents"]
                if campaign["committed_cents"] + value["reward_cents"] > limit:
                    raise HTTPException(409, "The remaining campaign budget cannot cover this reward")
                campaign["committed_cents"] += value["reward_cents"]
                Store.write(connection, "campaigns", campaign["id"], campaign)
                Store.write(connection, "earnings", ident, {"id": ident, "submission_id": ident,
                    "campaign_id": campaign["id"], "amount_cents": value["reward_cents"], "currency": value["currency"],
                    **({name: value[name] for name in ("creator_id", "creator_username", "creator_display_name") if name in value}),
                    "status": "owed", "created_at": now()})
            value.update(status=body.status, review_note=body.review_note, reviewed_at=now())
            Store.write(connection, "submissions", ident, value)
        return value

    @router.put("/submissions/{ident}/metrics")
    async def metrics(ident: str, body: Metrics, request: Request):
        require_local_admin(request)
        await __import__("asyncio").to_thread(public_url, body.source_url)
        if body.observed_at > datetime.now(timezone.utc):
            raise HTTPException(400, "The observation cannot be in the future")
        with store().transaction() as connection:
            value = Store.read(connection, "submissions", ident)
            if value is None:
                raise HTTPException(404, "Submission not found")
            if value.get("native") or value.get("tracked_post_id"):
                raise HTTPException(409, "Native post metrics must be recorded through their tracked observation workflow.")
            entry = {"id": uuid.uuid4().hex, "submission_id": ident, **body.model_dump(mode="json"),
                     "method": "operator_recorded", "recorded_at": now()}
            Store.write(connection, "view_observations", entry["id"], entry)
            previous = value.get("view_observation")
            if previous is None or body.observed_at >= datetime.fromisoformat(previous["observed_at"]):
                value.update(views=body.views, view_observation=entry)
                Store.write(connection, "submissions", ident, value)
        return value

    @router.post("/payouts")
    async def receipt(body: Receipt, request: Request):
        require_local_admin(request)
        with store().transaction() as connection:
            earning = Store.read(connection, "earnings", body.submission_id)
            if earning is None:
                raise HTTPException(409, "Approve the submission before recording its settlement")
            if earning.get("tracked_post_id"):
                raise HTTPException(409, "Tracked rewards require their eligible payout batch and cannot bypass the hold with a manual receipt.")
            if earning["status"] != "owed":
                raise HTTPException(409, "A settlement receipt is already recorded")
            import hashlib
            reference_key = hashlib.sha256(body.reference.strip().casefold().encode()).hexdigest()
            if Store.read(connection, "receipt_references", reference_key):
                raise HTTPException(409, "This receipt reference is already recorded")
            value = {**body.model_dump(), "id": uuid.uuid4().hex, "amount_cents": earning["amount_cents"],
                     "campaign_id": earning["campaign_id"],
                     **({"creator_id": earning["creator_id"]} if earning.get("creator_id") else {}),
                     "currency": earning["currency"], "status": "recorded", "method": "manual_receipt", "created_at": now()}
            earning.update(status="receipt_recorded", receipt_id=value["id"])
            campaign = Store.read(connection, "campaigns", earning["campaign_id"])
            campaign["settled_cents"] += earning["amount_cents"]
            Store.write(connection, "campaigns", campaign["id"], campaign)
            Store.write(connection, "earnings", body.submission_id, earning)
            Store.write(connection, "payouts", value["id"], value)
            Store.write(connection, "receipt_references", reference_key, {"receipt_id": value["id"]})
        return value

    return router
