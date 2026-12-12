"""Opt-in creator portal. Mount its public router in the isolated portal app only."""
import asyncio
import hashlib
import hmac
import json
import secrets
import time
import uuid
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_store import Store, require_local_admin
from local_marketplace_payments import Payments, Settings, FundingRequest, QuoteRequest, FundingReconcile, TransferReconcile, AccountReconcile, ReleaseRequest, available, configured, fingerprint, key, public_record, settings, test_mode

COOKIE = "openshorts_creator"
SESSION_SECONDS = 14 * 86400


def origin(value):
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.port == 0):
        raise ValueError("Expected a site origin")
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, host.lower(), port


def public_request(output_dir, request):
    config = settings(output_dir)
    if not config["public_enabled"] or not config["public_base_url"]:
        raise HTTPException(404, "Creator marketplace is unavailable")
    try:
        target = urlsplit(config["public_base_url"])
        authority = urlsplit("//" + request.headers.get("host", ""))
        port = authority.port or (443 if target.scheme == "https" else 80)
        expected = origin(config["public_base_url"])
        if (authority.username or authority.password or authority.path or authority.query or authority.fragment or authority.port == 0
                or (authority.hostname or "").lower() != expected[1] or port != expected[2]):
            raise ValueError
        incoming = request.headers.get("origin")
        if incoming and origin(incoming) != expected:
            raise ValueError
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise ValueError
    except ValueError:
        raise HTTPException(403, "This origin cannot access the creator marketplace") from None
    return config


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=32).hex()


def creator_view(value):
    return {name: value.get(name) for name in ("id", "username", "display_name", "created_at")}


def timestamp():
    from local_marketplace import now
    return now()


def rate_limit(store, request, kind, maximum, period, *, subject=None):
    """Count one attempt of ``kind`` from the client's address, or against
    ``subject`` (an account) when given. Behind a reverse proxy the address is
    the client's only when uvicorn trusts that proxy (``--forwarded-allow-ips``
    / ``FORWARDED_ALLOW_IPS``, see marketplace_public_service.py): otherwise
    every creator shares the proxy's bucket, which the per-account limits
    below keep from becoming the only brake on password guessing."""
    address = request.client.host if request.client else "unknown"
    who = ("account:" + str(subject)) if subject is not None else address
    ident = hashlib.sha256((kind + ":" + who).encode()).hexdigest()
    with store.transaction() as connection:
        value = Store.read(connection, "creator_rate_limits", ident)
        if not value or value["expires_at"] <= time.time():
            value = {"count": 0, "expires_at": time.time() + period}
        if value["count"] >= maximum:
            raise HTTPException(429, "Too many attempts. Try again later.")
        value["count"] += 1
        Store.write(connection, "creator_rate_limits", ident, value)


def session(store, request, *, write=False):
    raw = request.cookies.get(COOKIE, "")
    if len(raw) > 256 or len(raw) < 32:
        raise HTTPException(401, "Sign in to the creator marketplace")
    ident = hashlib.sha256(raw.encode()).hexdigest()
    value = store.get("creator_sessions", ident)
    if not value or value["expires_at"] <= time.time():
        raise HTTPException(401, "Sign in to the creator marketplace")
    creator = store.get("creators", value["creator_id"])
    if not creator or creator.get("disabled"):
        raise HTTPException(401, "Sign in to the creator marketplace")
    if write and not hmac.compare_digest(request.headers.get("x-marketplace-csrf", "").encode("utf-8"), value["csrf_token"].encode("utf-8")):
        raise HTTPException(403, "Refresh the creator page before submitting this request")
    return creator, value, ident


def new_session(connection, creator_id):
    raw, csrf = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
    ident = hashlib.sha256(raw.encode()).hexdigest()
    Store.write(connection, "creator_sessions", ident, {"id": ident, "creator_id": creator_id,
        "csrf_token": csrf, "expires_at": time.time() + SESSION_SECONDS})
    return raw, csrf


def cookie(response, token, config):
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
        secure=urlsplit(config["public_base_url"]).scheme == "https", samesite="strict", path="/api/marketplace")
    response.headers["Cache-Control"] = "no-store"


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=80, pattern=r"^[a-z0-9_]+$")
    password: str = Field(min_length=12, max_length=256)

    @field_validator("username", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class Registration(Credentials):
    display_name: str = Field(min_length=1, max_length=120)

    @field_validator("display_name", mode="before")
    @classmethod
    def normalize_display(cls, value):
        return value.strip() if isinstance(value, str) else value


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    display_name: str = Field(min_length=1, max_length=120)

    @field_validator("display_name", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip() if isinstance(value, str) else value


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=12, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)


def campaign_view(value):
    return {**{name: value[name] for name in ("id", "title", "brief", "platforms", "reward_cents", "currency", "status")},
        "reward_policy": value.get("reward_policy"),
        "available_budget_cents": available(value)}


def campaign_available(value):
    if not value.get("public") or value.get("status") != "open":
        return False
    if value.get("reward_policy"):
        from local_campaign_rewards import campaign_state, policy
        try:
            rules = policy(value)
            if campaign_state(value) != "open":
                return False
            if rules.mode == "cpm":
                return available(value) > 0
        except (HTTPException, ValueError):
            return False
    return available(value) >= value["reward_cents"]


def build_public_router(output_dir, *, gateway_factory=None):
    from local_marketplace import Submission, canonical_post, post_key, public_url
    router = APIRouter(prefix="/api/marketplace")
    payments = Payments(output_dir, **({"gateway_factory": gateway_factory} if gateway_factory else {}))

    def state():
        return Store(output_dir())

    @router.get("")
    async def overview(request: Request, response: Response):
        public_request(output_dir(), request)
        response.headers["Cache-Control"] = "no-store"
        campaigns = [campaign_view(value) for value in state().all("campaigns", None)
            if campaign_available(value)
            and value.get("payment_key_fingerprint") == fingerprint(key(output_dir()) or "")]
        return {"campaigns": campaigns, "capabilities": {"enabled": True, "payouts_configured": configured(output_dir()),
            "native_enabled": settings(output_dir())["native_enabled"],
            "test_mode": test_mode(output_dir()),
            "notice": "Sandbox test mode: funding and transfers use test funds." if test_mode(output_dir()) else
                "Campaign funding is verified with the payment provider. Rewards require owner review; Connect transfers and bank settlement are separate."}}

    @router.post("/auth/register")
    async def register(body: Registration, request: Request, response: Response):
        config = public_request(output_dir(), request)
        store = state()
        rate_limit(store, request, "register", 5, 3600)
        salt = secrets.token_hex(16)
        digest = await asyncio.to_thread(password_hash, body.password, salt)
        with store.transaction() as connection:
            if Store.read(connection, "creator_names", body.username):
                raise HTTPException(409, "This username is unavailable")
            creator = {"id": uuid.uuid4().hex, "username": body.username, "display_name": body.display_name,
                "created_at": timestamp(), "password_salt": salt, "password_hash": digest}
            Store.write(connection, "creators", creator["id"], creator)
            Store.write(connection, "creator_names", body.username, {"creator_id": creator["id"]})
            token, csrf = new_session(connection, creator["id"])
        cookie(response, token, config)
        return {"creator": creator_view(creator), "csrf_token": csrf}

    @router.post("/auth/login")
    async def login(body: Credentials, request: Request, response: Response):
        config = public_request(output_dir(), request)
        store = state()
        rate_limit(store, request, "login", 10, 600)
        rate_limit(store, request, "login_account", 10, 600, subject=body.username)
        lookup = store.get("creator_names", body.username)
        creator = store.get("creators", lookup["creator_id"]) if lookup else None
        salt = creator["password_salt"] if creator else "0" * 32
        digest = await asyncio.to_thread(password_hash, body.password, salt)
        if not creator or creator.get("disabled") or not hmac.compare_digest(digest, creator["password_hash"]):
            raise HTTPException(401, "Invalid username or password")
        with store.transaction() as connection:
            current = Store.read(connection, "creators", creator["id"])
            if current.get("disabled") or current["password_hash"] != creator["password_hash"]:
                raise HTTPException(401, "Sign in again")
            token, csrf = new_session(connection, creator["id"])
        cookie(response, token, config)
        return {"creator": creator_view(creator), "csrf_token": csrf}

    @router.post("/auth/logout")
    async def logout(request: Request, response: Response):
        public_request(output_dir(), request)
        store = state()
        _, _, ident = session(store, request, write=True)
        store.delete("creator_sessions", ident)
        response.delete_cookie(COOKIE, path="/api/marketplace", samesite="strict")
        response.headers["Cache-Control"] = "no-store"
        return {"success": True}

    @router.get("/me")
    async def me(request: Request, response: Response):
        public_request(output_dir(), request)
        store = state()
        creator, current, _ = session(store, request)
        response.headers["Cache-Control"] = "no-store"
        return {"creator": creator_view(creator), "csrf_token": current["csrf_token"],
            "submissions": [value for value in store.all("submissions", None) if value.get("creator_id") == creator["id"]],
            "earnings": [value for value in store.all("earnings", None) if value.get("creator_id") == creator["id"]],
            "payouts": [public_record(value) for value in store.all("payouts", None) if value.get("creator_id") == creator["id"]]}

    @router.patch("/profile")
    async def profile(body: Profile, request: Request):
        public_request(output_dir(), request)
        store = state()
        creator, _, _ = session(store, request, write=True)
        with store.transaction() as connection:
            creator = Store.read(connection, "creators", creator["id"])
            creator["display_name"] = body.display_name
            Store.write(connection, "creators", creator["id"], creator)
        return {"creator": creator_view(creator)}

    @router.post("/auth/password")
    async def change_password(body: PasswordChange, request: Request, response: Response):
        config = public_request(output_dir(), request)
        store = state()
        creator, _, _ = session(store, request, write=True)
        rate_limit(store, request, "password", 5, 600)
        rate_limit(store, request, "password_account", 5, 600, subject=creator["id"])
        old = await asyncio.to_thread(password_hash, body.current_password, creator["password_salt"])
        if not hmac.compare_digest(old, creator["password_hash"]):
            raise HTTPException(401, "The current password did not match")
        salt = secrets.token_hex(16)
        digest = await asyncio.to_thread(password_hash, body.new_password, salt)
        with store.transaction() as connection:
            current = Store.read(connection, "creators", creator["id"])
            if current["password_hash"] != creator["password_hash"]:
                raise HTTPException(409, "Password changed; sign in again")
            current.update(password_salt=salt, password_hash=digest)
            Store.write(connection, "creators", creator["id"], current)
            rows = connection.execute("SELECT id,data FROM records WHERE collection='creator_sessions'").fetchall()
            for row in rows:
                if json.loads(row["data"])["creator_id"] == creator["id"]:
                    connection.execute("DELETE FROM records WHERE collection='creator_sessions' AND id=?", (row["id"],))
            token, csrf = new_session(connection, creator["id"])
        cookie(response, token, config)
        return {"success": True, "csrf_token": csrf}

    @router.post("/campaigns/{ident}/submissions")
    async def submit(ident: str, body: Submission, request: Request):
        public_request(output_dir(), request)
        store = state()
        creator, _, _ = session(store, request, write=True)
        rate_limit(store, request, "submission", 30, 3600)
        await asyncio.to_thread(public_url, body.post_url)
        url = canonical_post(body.post_url, body.platform)
        post_hash = hashlib.sha256(post_key(url, body.platform).encode()).hexdigest()
        provider_fingerprint = fingerprint(key(output_dir()) or "")
        with store.transaction() as connection:
            campaign = Store.read(connection, "campaigns", ident)
            if not campaign or not campaign.get("public") or campaign["status"] != "open" or available(campaign) < campaign["reward_cents"]:
                raise HTTPException(404, "This campaign is unavailable")
            if campaign.get("payment_key_fingerprint") != provider_fingerprint:
                raise HTTPException(404, "This campaign is unavailable")
            if campaign.get("reward_policy") and campaign["reward_policy"].get("native_only", True):
                raise HTTPException(409, "This campaign accepts only clips created and posted through its native workflow.")
            if body.platform not in campaign["platforms"]:
                raise HTTPException(400, "This platform is outside the campaign")
            if Store.read(connection, "submission_urls", post_hash):
                raise HTTPException(409, "This post has already been submitted")
            value = {**body.model_dump(), "post_url": url, "id": uuid.uuid4().hex, "campaign_id": ident,
                "creator_id": creator["id"], "creator_username": creator["username"], "creator_display_name": creator["display_name"],
                "status": "pending", "created_at": timestamp(), "views": None,
                "reward_cents": campaign["reward_cents"], "currency": campaign["currency"]}
            Store.write(connection, "submissions", value["id"], value)
            Store.write(connection, "submission_urls", post_hash, {"submission_id": value["id"]})
        return value

    @router.post("/payout-account/onboard")
    async def onboard(request: Request):
        public_request(output_dir(), request)
        store = state()
        creator, _, _ = session(store, request, write=True)
        rate_limit(store, request, "payout_onboarding", 10, 600)
        return await payments.payout_account(creator["id"], onboard=True)

    @router.get("/payout-account")
    async def account(request: Request, response: Response):
        public_request(output_dir(), request)
        creator, _, _ = session(state(), request)
        response.headers["Cache-Control"] = "no-store"
        if not configured(output_dir()):
            return {"configured": False, "details_submitted": False, "payouts_enabled": False}
        return await payments.payout_account(creator["id"])

    return router


def build_owner_router(output_dir, *, gateway_factory=None):
    router = APIRouter(prefix="/api/local/marketplace")
    payments = Payments(output_dir, **({"gateway_factory": gateway_factory} if gateway_factory else {}))

    @router.get("/settings")
    async def get_settings(request: Request):
        require_local_admin(request)
        return settings(output_dir())

    @router.put("/settings")
    async def set_settings(body: Settings, request: Request):
        require_local_admin(request)
        if body.public_enabled and not body.public_base_url:
            raise HTTPException(400, "Configure the isolated creator site's origin before enabling it")
        if body.public_base_url:
            from local_public_boundary import public_authority_matches
            public = urlsplit(body.public_base_url)
            try:
                own_origin = urlsplit(request.headers.get("origin", "")).netloc
            except ValueError:
                own_origin = ""
            # The storefront on the owner's own address would lock the owner
            # out of this API (OwnerSurfaceGuard refuses its host and origin).
            if public_authority_matches(request.headers.get("host", ""), public) or (
                    own_origin and public_authority_matches(own_origin, public)):
                raise HTTPException(400, "The creator storefront needs its own address: this one is the "
                                         "owner dashboard's. Use the separate storefront service's origin.")
        value = body.model_dump()
        Store(output_dir()).put("marketplace_settings", "public", value)
        return value

    @router.post("/campaigns/{ident}/fund")
    async def fund(ident: str, body: FundingRequest, request: Request):
        require_local_admin(request)
        return await payments.create_funding(ident, body)

    @router.post("/funding/{ident}/sync")
    async def sync(ident: str, request: Request):
        require_local_admin(request)
        return await payments.sync_funding(ident)

    @router.post("/funding/{ident}/reconcile")
    async def reconcile_funding(ident: str, body: FundingReconcile, request: Request):
        require_local_admin(request)
        return await payments.reconcile_funding(ident, body.session_id)

    @router.post("/earnings/{ident}/transfer")
    async def transfer(ident: str, request: Request):
        require_local_admin(request)
        return await payments.transfer(ident)

    @router.post("/payouts/{ident}/sync")
    async def sync_transfer(ident: str, request: Request):
        require_local_admin(request)
        return await payments.sync_transfer(ident)

    @router.post("/payouts/{ident}/reconcile")
    async def reconcile_transfer(ident: str, body: TransferReconcile, request: Request):
        require_local_admin(request)
        return await payments.reconcile_transfer(ident, body.transfer_id)

    @router.post("/payouts/{ident}/release")
    async def release_transfer(ident: str, body: ReleaseRequest, request: Request):
        require_local_admin(request)
        return await payments.release_payout(ident, body)

    @router.post("/funding/{ident}/abandon")
    async def abandon_funding(ident: str, body: ReleaseRequest, request: Request):
        require_local_admin(request)
        return payments.abandon_funding(ident, body)

    @router.post("/creators/{ident}/payout-account/reconcile")
    async def reconcile_account(ident: str, body: AccountReconcile, request: Request):
        require_local_admin(request)
        return await payments.reconcile_account(ident, body.account_id)

    @router.post("/payout-quotes")
    async def quote(body: QuoteRequest, request: Request):
        require_local_admin(request)
        return await payments.quote_batch(body.creator_id, body.currency)

    @router.post("/payout-quotes/{ident}/confirm")
    async def confirm(ident: str, request: Request):
        require_local_admin(request)
        return await payments.confirm_quote(ident)

    return router
