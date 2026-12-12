"""Durable source-bound campaign posts and view-based reward accounting.

Provider totals are observations, not proof of organic eligibility. Only a
trusted provider's explicit organic count or an owner-reviewed count accrues
rewards. The owner process supplies all publishing and metrics adapters.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from local_store import METRICS_ORDER, RECORD_STATUS, Store, require_local_admin

PLATFORMS = ("youtube", "instagram", "tiktok")
_JOB_ID = re.compile(r"^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$", re.I)
logger = logging.getLogger(__name__)


def utc(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            raise ValueError("Use a timezone-aware timestamp") from None
    if result.tzinfo is None:
        raise ValueError("Use a timezone-aware timestamp")
    return result.astimezone(timezone.utc)


def iso(value=None):
    return utc(value).isoformat()


def digest(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:32]


def canonical_source(value):
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if parsed.scheme != "https" or not host or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Use a public HTTPS source without credentials or a fragment")
    if host in ("youtube.com", "youtu.be"):
        ident = parsed.path.lstrip("/") if host == "youtu.be" else (parse_qs(parsed.query).get("v") or [None])[0]
        if not ident:
            match = re.fullmatch(r"/(?:shorts|live|embed)/([A-Za-z0-9_-]{11})/?", parsed.path)
            ident = match[1] if match else None
        if not ident or not re.fullmatch(r"[A-Za-z0-9_-]{11}", ident):
            raise ValueError("Use the campaign's source video URL")
        return "https://www.youtube.com/watch?v=" + ident
    return parsed._replace(netloc=parsed.netloc.lower()).geturl()


class RewardPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str = Field(default="cpm", pattern=r"^(fixed|cpm)$")
    source_url: str = Field(min_length=1, max_length=2083)
    rights_granted: bool = Field(default=False, strict=True)
    rights_grant: str = Field(min_length=10, max_length=10000)
    disclaimer: str = Field(default="", max_length=2000)
    ends_at: AwareDatetime | None = None
    rate_cents_per_1000: int = Field(default=100, ge=1, le=100_000_000, strict=True)
    min_views: int = Field(default=1000, ge=1, le=10**9, strict=True)
    tracking_days: int = Field(default=30, ge=1, le=90, strict=True)
    hold_days: int = Field(default=5, ge=0, le=90, strict=True)
    payout_min_cents: int = Field(default=1000, ge=1, le=100_000_000, strict=True)
    max_reward_cents: int | None = Field(default=None, ge=1, le=100_000_000, strict=True)
    inactivity_days: int = Field(default=30, ge=1, le=365, strict=True)
    native_only: bool = Field(default=True, strict=True)

    @field_validator("source_url")
    @classmethod
    def source(cls, value):
        return canonical_source(value.strip())

    @field_validator("rights_grant", "disclaimer", mode="before")
    @classmethod
    def strip(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def rights(self):
        if not self.rights_granted:
            raise ValueError("Grant permission for creators to clip the campaign source")
        return self


def policy(campaign):
    try:
        return RewardPolicy.model_validate(campaign.get("reward_policy") or {})
    except ValueError as error:
        raise HTTPException(409, "This campaign needs a valid source and reward policy") from error


def campaign_state(campaign, now=None, *, output_dir=None, connection=None):
    current = utc(now)
    rules = policy(campaign)
    if campaign.get("status") != "open":
        return "closed"
    if campaign.get("public") and output_dir is not None:
        from local_marketplace_payments import fingerprint, key
        if connection is None:
            current_key = key(output_dir)
        else:
            saved = Store.read(connection, "providers", "marketplace_stripe") or {}
            values = saved.get("values", {})
            current_key = values.get("api_key") if "api_key" in values else os.environ.get("MARKETPLACE_STRIPE_KEY")
        if not current_key or campaign.get("payment_key_fingerprint") != fingerprint(current_key):
            return "funding_unavailable"
    if rules.ends_at and current >= utc(rules.ends_at):
        return "ended"
    activity = campaign.get("last_native_post_at") or campaign.get("created_at")
    if not rules.ends_at and activity and current >= utc(activity) + timedelta(days=rules.inactivity_days):
        return "inactive"
    limit = min(campaign["budget_cents"], campaign.get("funded_cents", 0)) if campaign.get("public") else campaign["budget_cents"]
    if campaign.get("committed_cents", 0) >= limit:
        return "budget_exhausted"
    return "open"


class ClipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: uuid.UUID
    source_start: float = Field(default=0, ge=0, le=86400, allow_inf_nan=False)
    source_end: float = Field(default=600, gt=0, le=86400, allow_inf_nan=False)
    rights_acknowledged: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def window(self):
        if not self.rights_acknowledged or not 60 <= self.source_end-self.source_start <= 600:
            raise ValueError("Acknowledge the campaign grant and select a source window of 1–10 minutes")
        return self


class PostRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: uuid.UUID
    clip_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    platform: str = Field(pattern=r"^(youtube|instagram|tiktok)$")
    title: str = Field(default="", max_length=180)
    caption: str = Field(default="", max_length=5000)
    scheduled_at: AwareDatetime | None = None
    organic_rules_acknowledged: bool = Field(default=False, strict=True)


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: str = Field(min_length=1, max_length=180)
    observed_at: AwareDatetime
    total_views: int = Field(ge=0, le=10**12, strict=True)
    eligible_organic_views: int | None = Field(default=None, ge=0, le=10**12, strict=True)
    public: bool = Field(default=True, strict=True)
    deleted: bool = Field(default=False, strict=True)
    paid_views_detected: bool = Field(default=False, strict=True)
    method: str = Field(default="provider_observed", pattern=r"^(provider_observed|trusted_provider_organic|owner_reviewed)$")
    evidence_url: str | None = Field(default=None, max_length=2083)

    @model_validator(mode="after")
    def count(self):
        if self.eligible_organic_views is not None and self.eligible_organic_views > self.total_views:
            raise ValueError("Eligible views cannot exceed observed total views")
        if self.method == "provider_observed" and self.eligible_organic_views is not None:
            raise ValueError("A total-view observation does not verify organic eligibility")
        return self


class NativeReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = Field(pattern=r"^(approved|held|rejected|changes_requested)$")
    review_note: str = Field(default="", max_length=4000)


class Rewards:
    def __init__(self, output_dir):
        self.output_dir = output_dir

    @property
    def store(self):
        return Store(self.output_dir())

    def save_policy(self, campaign_id, rules):
        parsed = RewardPolicy.model_validate(rules).model_dump(mode="json")
        with self.store.transaction() as connection:
            campaign = Store.read(connection, "campaigns", campaign_id)
            if campaign is None:
                raise HTTPException(404, "Campaign not found")
            used = connection.execute("SELECT data FROM records WHERE collection IN ('campaign_clip_requests','campaign_native_posts')").fetchall()
            if any(json.loads(row[0]).get("campaign_id") == campaign_id for row in used):
                if campaign.get("reward_policy") != parsed:
                    raise HTTPException(409, "A campaign's source and reward terms cannot change after creators start using it")
            campaign["reward_policy"] = parsed
            Store.write(connection, "campaigns", campaign_id, campaign)
        return campaign

    def request_clip(self, creator_id, campaign_id, body, *, now=None):
        current = utc(now)
        ident = digest("clip", creator_id, body.request_id)
        with self.store.transaction() as connection:
            previous = Store.read(connection, "campaign_clip_requests", ident)
            if previous:
                if previous["campaign_id"] != campaign_id or previous["source_start"] != body.source_start or previous["source_end"] != body.source_end:
                    raise HTTPException(409, "A clip request ID cannot be reused for different source settings")
                return previous
            campaign = Store.read(connection, "campaigns", campaign_id)
            creator = Store.read(connection, "creators", creator_id)
            if not creator or creator.get("disabled") or not campaign or not campaign.get("public"):
                raise HTTPException(404, "Campaign not found")
            if not campaign.get("public") or campaign_state(campaign, current, output_dir=self.output_dir(), connection=connection) != "open":
                raise HTTPException(409, "The campaign is not accepting new clips")
            rules = policy(campaign)
            requests = [json.loads(row[0]) for row in connection.execute("SELECT data FROM records WHERE collection='campaign_clip_requests'")]
            active = ("requested", "submitting", "processing")
            if sum(value["status"] in active for value in requests) >= 20:
                raise HTTPException(429, "The campaign clip queue is full. Try again after current work finishes")
            if any(value["creator_id"] == creator_id and value["status"] in active for value in requests):
                raise HTTPException(429, "Wait for your current campaign clip request to finish")
            today = current - timedelta(days=1)
            recent = [value for value in requests if utc(value["created_at"]) >= today]
            if len(recent) >= 100 or sum(value["creator_id"] == creator_id for value in recent) >= 3:
                raise HTTPException(429, "The daily campaign clip limit has been reached")
            claim = digest("free", creator_id, campaign_id)
            if Store.read(connection, "campaign_clip_claims", claim):
                raise HTTPException(409, "This creator has already requested the campaign's included clip")
            value = {**body.model_dump(mode="json"), "id": ident, "creator_id": creator_id, "campaign_id": campaign_id,
                "currency": campaign["currency"],
                "source_url": rules.source_url, "policy_hash": digest(json.dumps(rules.model_dump(mode="json"), sort_keys=True)),
                "status": "requested", "created_at": iso(current), "message": "Waiting to create the campaign clip"}
            Store.write(connection, "campaign_clip_claims", claim, {"request_id": ident})
            Store.write(connection, "campaign_clip_requests", ident, value)
        return value

    def register_clip(self, request_id, job_id, item, *, now=None):
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError("The pipeline returned an invalid project ID")
        index = item.get("clip_index", 0)
        url = str(item.get("video_url") or "")
        prefix = f"/videos/{job_id}/"
        name = urlsplit(url).path.removeprefix(prefix)
        if (type(index) is not int or index < 0 or not urlsplit(url).path.startswith(prefix)
                or name.startswith(".") or "/" in name or "\\" in name or not name.endswith(".mp4")):
            raise ValueError("The pipeline clip is not a project-owned MP4")
        with self.store.transaction() as connection:
            request = Store.read(connection, "campaign_clip_requests", request_id)
            if not request or request.get("job_id") != job_id:
                raise HTTPException(409, "The generated clip is not bound to this source request")
            campaign = Store.read(connection, "campaigns", request["campaign_id"])
            rules = policy(campaign)
            if rules.source_url != request["source_url"]:
                raise HTTPException(409, "The campaign source no longer matches this clip")
            ident = digest("proof", request_id, index)
            value = {"id": ident, "request_id": request_id, "creator_id": request["creator_id"],
                "campaign_id": request["campaign_id"], "job_id": job_id, "clip_index": index, "filename": name,
                "title": str(item.get("title") or item.get("video_title_for_youtube_short") or "Campaign clip")[:180],
                "currency": campaign["currency"],
                "source_url": request["source_url"], "policy_hash": request["policy_hash"], "created_at": iso(now),
                "video_url": f"/api/marketplace/native/clips/{ident}/video"}
            Store.write(connection, "campaign_clips", ident, value)
        return value

    def request_post(self, creator_id, body, *, now=None):
        current = utc(now)
        scheduled_at = utc(body.scheduled_at) if body.scheduled_at else current
        ident = digest("post", creator_id, body.request_id)
        payload_hash = digest(json.dumps(body.model_dump(mode="json"), sort_keys=True))
        with self.store.transaction() as connection:
            previous = Store.read(connection, "campaign_post_requests", ident)
            if previous:
                if previous.get("payload_hash") != payload_hash:
                    raise HTTPException(409, "A post request ID cannot be reused with different publishing settings")
                return previous
            if not body.organic_rules_acknowledged or not current <= scheduled_at <= current + timedelta(days=7):
                raise HTTPException(400, "Acknowledge the organic-view rules and schedule within seven days")
            clip = Store.read(connection, "campaign_clips", body.clip_id)
            creator = Store.read(connection, "creators", creator_id)
            if not creator or creator.get("disabled") or not clip or clip["creator_id"] != creator_id:
                raise HTTPException(404, "Campaign clip not found")
            campaign = Store.read(connection, "campaigns", clip["campaign_id"])
            if not campaign.get("public") or campaign_state(campaign, current, output_dir=self.output_dir(), connection=connection) != "open":
                raise HTTPException(409, "The campaign is not accepting posts")
            rules = policy(campaign)
            if body.platform not in campaign["platforms"] or (rules.ends_at and scheduled_at >= utc(rules.ends_at)):
                raise HTTPException(400, "Choose an eligible platform and a time before the campaign ends")
            claim_id = digest("native-post", clip["id"], body.platform)
            if Store.read(connection, "campaign_post_claims", claim_id):
                raise HTTPException(409, "This campaign clip already has a post request on that platform")
            pending = [json.loads(row[0]) for row in connection.execute("SELECT data FROM records WHERE collection='campaign_post_requests'")]
            if sum(value["status"] in ("requested", "submitting", "publishing") for value in pending) >= 100:
                raise HTTPException(429, "The publishing queue is full")
            caption = body.caption.strip()
            if rules.disclaimer and rules.disclaimer not in caption:
                caption = (caption + "\n\n" + rules.disclaimer).strip()
            if len(caption) > 5000:
                raise HTTPException(400, "Shorten the caption so its campaign disclaimer fits")
            value = {**body.model_dump(mode="json"), "caption": caption, "scheduled_at": iso(scheduled_at),
                "scheduled_requested": body.scheduled_at is not None,
                "id": ident, "creator_id": creator_id, "campaign_id": clip["campaign_id"], "payload_hash": payload_hash,
                "currency": campaign["currency"],
                "status": "requested", "created_at": iso(current), "message": "Waiting to publish the campaign clip"}
            Store.write(connection, "campaign_post_requests", ident, value)
            Store.write(connection, "campaign_post_claims", claim_id, {"request_id": ident})
        return value

    def register_post(self, request_id, result, *, now=None):
        from local_marketplace import canonical_post, post_key
        current = utc(now)
        published = utc(result["published_at"])
        time_method = result.get("publication_time_method", "provider_reported")
        if time_method not in ("provider_reported", "first_public_confirmation"):
            raise ValueError("Invalid publication timestamp method")
        if published > current + timedelta(minutes=2):
            raise ValueError("The provider returned a future publication timestamp")
        with self.store.transaction() as connection:
            request = Store.read(connection, "campaign_post_requests", request_id)
            if request is None or request.get("status") not in ("publishing", "completed"):
                raise HTTPException(409, "This post was not accepted through the application")
            campaign = Store.read(connection, "campaigns", request["campaign_id"])
            rules = policy(campaign)
            clip = Store.read(connection, "campaign_clips", request["clip_id"])
            if not clip or clip["creator_id"] != request["creator_id"] or clip["campaign_id"] != campaign["id"]:
                raise HTTPException(409, "The posted clip does not belong to this campaign")
            url = canonical_post(result["post_url"], request["platform"])
            native_id = digest("native", request["platform"], result["post_id"])
            if request.get("tracked_post_id") and request["tracked_post_id"] != native_id:
                raise HTTPException(409, "This request already registered a different provider post")
            existing = Store.read(connection, "campaign_native_posts", native_id)
            if existing:
                if existing["request_id"] != request_id:
                    raise HTTPException(409, "This provider post is already linked to another request")
                return existing
            if published < utc(request["created_at"]) - timedelta(minutes=2):
                raise HTTPException(409, "A pre-existing post cannot become a native campaign post")
            baseline = result.get("baseline_views")
            if baseline is not None and (type(baseline) is not int or baseline < 0):
                raise ValueError("Invalid initial provider view count")
            ended = (rules.ends_at and published >= utc(rules.ends_at)) or campaign_state(campaign, published) != "open"
            value = {"id": native_id, "request_id": request_id, "creator_id": request["creator_id"], "campaign_id": campaign["id"],
                "clip_id": clip["id"], "job_id": clip["job_id"], "clip_index": clip["clip_index"],
                "provider_request_id": request.get("provider_request_id"), "provider_post_id": str(result["post_id"]),
                "platform": request["platform"], "post_url": url, "published_at": iso(published), "registered_at": iso(current),
                "publication_time_method": time_method,
                "currency": campaign["currency"],
                "tracking_ends_at": iso(min(published + timedelta(days=rules.tracking_days), utc(rules.ends_at)) if rules.ends_at else published + timedelta(days=rules.tracking_days)),
                "baseline_views": baseline, "latest_views": baseline, "eligible_views": 0, "accrued_cents": 0,
                "eligibility": "rejected" if ended else "pending", "status": "rejected" if ended else "active", "public": True,
                "review_note": "The campaign had ended before publication" if ended else "Organic eligibility needs review"}
            creator = Store.read(connection, "creators", request["creator_id"]) or {}
            submission = {"id": native_id, "campaign_id": campaign["id"], "creator_id": request["creator_id"],
                "creator_username": creator.get("username"), "creator_display_name": creator.get("display_name"),
                "post_url": url, "platform": request["platform"], "status": "rejected" if ended else "pending",
                "native": True, "tracked_post_id": native_id, "views": baseline, "currency": campaign["currency"],
                "created_at": iso(current), "note": "Created and posted through the campaign workflow"}
            key = hashlib.sha256(post_key(url, request["platform"]).encode()).hexdigest()
            if Store.read(connection, "submission_urls", key):
                raise HTTPException(409, "This post has already been submitted")
            campaign["last_native_post_at"] = iso(published)
            Store.write(connection, "campaigns", campaign["id"], campaign)
            Store.write(connection, "campaign_native_posts", native_id, value)
            Store.write(connection, "submissions", native_id, submission)
            Store.write(connection, "submission_urls", key, {"submission_id": native_id})
            request.update(status="completed", tracked_post_id=native_id, message="Published; views are being tracked")
            Store.write(connection, "campaign_post_requests", request_id, request)
        return value

    def review(self, post_id, status, note="", *, now=None):
        decision = "held" if status == "changes_requested" else status
        if decision not in ("approved", "held", "rejected"):
            raise HTTPException(400, "Choose approved, held, or rejected")
        with self.store.transaction() as connection:
            post = Store.read(connection, "campaign_native_posts", post_id)
            if post is None:
                raise HTTPException(404, "Native post not found")
            if decision == "approved" and (post.get("paid_views_detected") or not post.get("public", True) or post.get("view_correction_pending")):
                raise HTTPException(409, "A paid, private, or deleted post cannot be approved for rewards")
            # The owner's decision is kept apart from what observations derive:
            # an explicit hold stays until the owner lifts it (audit F-10).
            post.update(eligibility=decision, review_note=note, reviewed_at=iso(now), owner_decision=decision)
            submission = Store.read(connection, "submissions", post_id)
            submission.update(status="changes_requested" if decision == "held" else decision, review_note=note, reviewed_at=iso(now))
            for row in connection.execute("SELECT id,data FROM records WHERE collection='earnings'").fetchall():
                earning = json.loads(row["data"])
                if earning.get("tracked_post_id") == post_id and earning["status"] not in ("transferred", "receipt_recorded"):
                    earning["payment_hold"] = decision != "approved"
                    if decision == "rejected" and earning["status"] == "owed":
                        earning["status"] = "voided"
                        earning["voided_at"] = iso(now)
                        campaign = Store.read(connection, "campaigns", post["campaign_id"])
                        campaign["committed_cents"] = max(0, campaign.get("committed_cents", 0)-earning["amount_cents"])
                        post["accrued_cents"] = max(0, post.get("accrued_cents", 0)-earning["amount_cents"])
                        Store.write(connection, "campaigns", campaign["id"], campaign)
                    Store.write(connection, "earnings", row["id"], earning)
            Store.write(connection, "campaign_native_posts", post_id, post)
            Store.write(connection, "submissions", post_id, submission)
        return post

    def observe(self, post_id, body, *, trusted=False, now=None):
        current = utc(now)
        if body.method == "trusted_provider_organic" and not trusted:
            raise HTTPException(403, "An ordinary metrics observation cannot attest organic eligibility")
        if utc(body.observed_at) > current + timedelta(minutes=2):
            raise HTTPException(400, "The view observation cannot be in the future")
        event_key = digest(body.method, body.event_id)
        with self.store.transaction() as connection:
            previous = Store.read(connection, "campaign_observations", event_key)
            if previous:
                if previous["post_id"] != post_id or previous["observation"] != body.model_dump(mode="json"):
                    raise HTTPException(409, "A metrics event ID cannot be reused with different data")
                return previous["result"]
            post = Store.read(connection, "campaign_native_posts", post_id)
            if post is None:
                raise HTTPException(404, "Native post not found")
            campaign = Store.read(connection, "campaigns", post["campaign_id"])
            rules = policy(campaign)
            observed = utc(body.observed_at)
            accepted_time = utc(post["registered_at"]) <= observed <= utc(post["tracking_ends_at"])
            latest_time = utc(post.get("observed_at") or post["registered_at"])
            new_earning = None
            if body.paid_views_detected and accepted_time:
                post.update(paid_views_detected=True, eligibility="rejected", status="rejected", review_note="Paid views are ineligible")
            if observed >= latest_time:
                post.update(latest_views=body.total_views, observed_at=iso(observed), public=body.public and not body.deleted,
                            observation_method=body.method)
                if body.paid_views_detected:
                    post.update(paid_views_detected=True, eligibility="rejected", status="rejected", review_note="Paid views are ineligible")
                elif not post["public"]:
                    post.update(eligibility="held", review_note="The post must remain public until payment")
                if post["baseline_views"] is None and accepted_time:
                    # The first observation is the baseline when the provider
                    # could not supply one at registration. No retroactive views.
                    post["baseline_views"] = body.total_views
                verified = body.method in ("trusted_provider_organic", "owner_reviewed") and body.eligible_organic_views is not None
                if (verified and not post.get("paid_views_detected") and post["public"] and post["eligibility"] != "rejected"
                        and post.get("owner_decision") != "held"):
                    post["eligibility"] = "approved"
                counted = max(0, (body.eligible_organic_views or 0) - (post["baseline_views"] or 0))
                if verified and counted < post.get("eligible_views", 0):
                    post.update(eligibility="held", view_correction_pending=True, review_note="A corrected view count needs review before further payments")
                elif verified:
                    post["view_correction_pending"] = False
                can_accrue = (accepted_time and verified and post["public"] and post["eligibility"] == "approved"
                              and not post.get("paid_views_detected") and campaign_state(campaign, observed, output_dir=self.output_dir(), connection=connection) == "open")
                if can_accrue:
                    post["eligible_views"] = counted
                    target = 0 if counted < rules.min_views else (campaign["reward_cents"] if rules.mode == "fixed" else counted * rules.rate_cents_per_1000 // 1000)
                    if rules.max_reward_cents is not None:
                        target = min(target, rules.max_reward_cents)
                    limit = min(campaign["budget_cents"], campaign.get("funded_cents", 0)) if campaign.get("public") else campaign["budget_cents"]
                    delta = min(max(0, target - post.get("accrued_cents", 0)), max(0, limit - campaign.get("committed_cents", 0)))
                    if delta:
                        earning_id = digest("reward", post_id, event_key)
                        payable = utc(post["published_at"]) + timedelta(days=rules.hold_days)
                        new_earning = {"id": earning_id, "submission_id": post_id, "tracked_post_id": post_id,
                            "campaign_id": campaign["id"], "creator_id": post["creator_id"], "amount_cents": delta,
                            "currency": campaign["currency"], "status": "owed", "created_at": iso(current),
                            "payable_after": iso(payable), "payout_min_cents": rules.payout_min_cents,
                            "view_event_id": event_key, "eligible_views": counted, "payment_hold": False,
                            "method": body.method}
                        Store.write(connection, "earnings", earning_id, new_earning)
                        campaign["committed_cents"] = campaign.get("committed_cents", 0) + delta
                        post["accrued_cents"] = post.get("accrued_cents", 0) + delta
                        Store.write(connection, "campaigns", campaign["id"], campaign)
                for row in connection.execute("SELECT id,data FROM records WHERE collection='earnings'").fetchall():
                    earning = json.loads(row["data"])
                    if earning.get("tracked_post_id") == post_id and earning["status"] not in ("transferred", "receipt_recorded"):
                        earning["payment_hold"] = post["eligibility"] != "approved" or not post["public"]
                        Store.write(connection, "earnings", row["id"], earning)
                submission = Store.read(connection, "submissions", post_id)
                submission.update(views=body.total_views, eligible_views=post.get("eligible_views", 0),
                    status="changes_requested" if post["eligibility"] == "held" else post["eligibility"],
                    review_note=post.get("review_note", ""), metrics_method=body.method)
                Store.write(connection, "submissions", post_id, submission)
                Store.write(connection, "campaign_native_posts", post_id, post)
            elif body.paid_views_detected and accepted_time:
                for row in connection.execute("SELECT id,data FROM records WHERE collection='earnings'").fetchall():
                    earning = json.loads(row["data"])
                    if earning.get("tracked_post_id") == post_id and earning["status"] not in ("transferred", "receipt_recorded"):
                        earning["payment_hold"] = True
                        Store.write(connection, "earnings", row["id"], earning)
                Store.write(connection, "campaign_native_posts", post_id, post)
                submission = Store.read(connection, "submissions", post_id)
                if submission:
                    submission.update(status="rejected", review_note=post["review_note"])
                    Store.write(connection, "submissions", post_id, submission)
            outcome = {"post": post, "earning": new_earning, "counted": bool(new_earning)}
            Store.write(connection, "campaign_observations", event_key,
                        {"post_id": post_id, "observation": body.model_dump(mode="json"), "result": outcome})
        return outcome


def _eligible(connection, creator_id, currency, now, allow_reserved_payout_id=None):
    result = []
    for row in connection.execute("SELECT data FROM records WHERE collection='earnings'"):
        earning = json.loads(row[0])
        payable_state = earning.get("status") == "owed" or (allow_reserved_payout_id is not None
            and earning.get("status") == "transferring" and earning.get("payout_id") == allow_reserved_payout_id)
        if (earning.get("creator_id") != creator_id or earning.get("currency") != currency or not payable_state
                or not earning.get("tracked_post_id") or earning.get("payment_hold") or utc(earning["payable_after"]) > now):
            continue
        post = Store.read(connection, "campaign_native_posts", earning["tracked_post_id"])
        observed_at = utc(post["observed_at"]) if post and post.get("observed_at") else None
        fresh = observed_at is not None and now-timedelta(hours=24) <= observed_at <= now+timedelta(minutes=2)
        if post and fresh and post.get("public") and post.get("eligibility") == "approved" and not post.get("paid_views_detected") and not post.get("view_correction_pending"):
            result.append(earning)
    return sorted(result, key=lambda value: value["id"])


def _quote(creator_id, currency, earnings):
    minimum = max((entry.get("payout_min_cents", 1000) for entry in earnings), default=1000)
    amount = sum(entry["amount_cents"] for entry in earnings)
    if not earnings or amount < minimum:
        raise HTTPException(409, "The payable creator balance has not reached its payout minimum")
    allocations = {}
    for entry in earnings:
        allocations[entry["campaign_id"]] = allocations.get(entry["campaign_id"], 0) + entry["amount_cents"]
    ids = [entry["id"] for entry in earnings]
    return {"creator_id": creator_id, "currency": currency, "earning_ids": ids, "amount_cents": amount,
            "min_payout_cents": minimum, "campaign_allocations": allocations,
            "quote_id": digest("batch", creator_id, currency, json.dumps([(entry["id"], entry["amount_cents"]) for entry in earnings]))}


def eligible_batch(output_dir, creator_id, currency, now=None):
    with Store(output_dir).transaction() as connection:
        return _quote(creator_id, currency, _eligible(connection, creator_id, currency, utc(now)))


def validate_batch(output_dir, quote, now=None, *, connection=None, allow_reserved_payout_id=None):
    def validate(active):
        available = {entry["id"]: entry for entry in _eligible(active, quote["creator_id"], quote["currency"], utc(now), allow_reserved_payout_id)}
        if len(set(quote["earning_ids"])) != len(quote["earning_ids"]) or set(quote["earning_ids"]) - set(available):
            raise HTTPException(409, "The payout quote changed; review a fresh quote")
        checked = _quote(quote["creator_id"], quote["currency"], [available[ident] for ident in sorted(quote["earning_ids"])])
        if any(checked[name] != quote[name] for name in ("quote_id", "amount_cents", "campaign_allocations")):
            raise HTTPException(409, "The payout quote does not match the payable balance")
        return checked
    if connection is not None:
        return validate(connection)
    with Store(output_dir).transaction() as active:
        return validate(active)


class Runner:
    """Owner-process worker; the public portal only writes bounded requests."""
    def __init__(self, rewards, *, submit=None, job_status=None, publish=None, post_status=None,
                 connect_profile=None, metrics=None, enabled=lambda: False,
                 is_active=lambda: True, capabilities=None):
        self.rewards = rewards
        self.submit = submit
        self.job_status = job_status
        self.publish = publish
        self.post_status = post_status
        self.connect_profile = connect_profile
        self.metrics = metrics
        self.enabled = enabled
        self.is_active = is_active
        self.capabilities = capabilities
        self.lock = asyncio.Lock()
        self._recovered = False

    @property
    def store(self):
        return self.rewards.store

    def configuration(self):
        supplied = self.capabilities() if self.capabilities else {}
        return {"clipping_configured": bool(supplied.get("clipping_configured", self.submit and self.job_status)),
                "publishing_configured": bool(supplied.get("publishing_configured", self.publish and self.post_status and self.connect_profile)),
                "metrics_configured": bool(supplied.get("metrics_configured", self.metrics)),
                "checked_at": iso()}

    def _recover(self):
        if self._recovered:
            return
        for collection in ("campaign_clip_requests", "campaign_post_requests", "campaign_social_requests"):
            with self.store.transaction() as connection:
                rows = connection.execute(
                    f"SELECT id,data FROM records WHERE collection=? AND {RECORD_STATUS} IN ('submitting', 'connecting')",
                    (collection,),
                ).fetchall()
                for row in rows:
                    value = json.loads(row["data"])
                    value.update(status="unconfirmed", message="The owner worker restarted during submission. Reconcile the existing request before retrying.")
                    Store.write(connection, collection, row["id"], value)
        self._recovered = True

    async def tick(self):
        if not self.is_active():
            return
        async with self.lock:
            await asyncio.to_thread(self._recover)
            configured = self.configuration()
            await asyncio.to_thread(self.store.put, "campaign_native_capabilities", "worker", configured)
            if not self.enabled():
                return
            if configured["clipping_configured"]:
                await self._clips()
            if configured["publishing_configured"]:
                await self._connections()
                await self._posts()
            if configured["metrics_configured"]:
                await self._observations()
    async def _clips(self):
        claims = 0
        entries = await asyncio.to_thread(
            self.store.all, "campaign_clip_requests", None,
            where=f"{RECORD_STATUS} IN ('requested', 'processing')", order="created, id",
        )
        for snapshot in entries:
            if not self.is_active() or not self.enabled():
                return
            entry = self.store.get("campaign_clip_requests", snapshot["id"])
            if entry["status"] == "requested" and claims < 2:
                with self.store.transaction() as connection:
                    entry = Store.read(connection, "campaign_clip_requests", snapshot["id"])
                    if entry["status"] != "requested":
                        continue
                    campaign = Store.read(connection, "campaigns", entry["campaign_id"])
                    creator = Store.read(connection, "creators", entry["creator_id"])
                    if not creator or creator.get("disabled") or not campaign.get("public") or campaign_state(campaign, output_dir=self.rewards.output_dir(), connection=connection) != "open":
                        entry.update(status="cancelled", message="The campaign or creator is no longer eligible")
                        Store.write(connection, "campaign_clip_requests", entry["id"], entry)
                        continue
                    if policy(campaign).source_url != entry["source_url"]:
                        entry.update(status="failed", message="The campaign source changed; owner review is required")
                        Store.write(connection, "campaign_clip_requests", entry["id"], entry)
                        continue
                    entry.update(status="submitting", message="Submitting the authorized campaign source")
                    Store.write(connection, "campaign_clip_requests", entry["id"], entry)
                claims += 1
                try:
                    result = await self.submit({"url": entry["source_url"], "acknowledged": True,
                        "source_start": entry["source_start"], "source_end": entry["source_end"],
                        "target_clips": 1, "clip_min_seconds": 15, "clip_max_seconds": 60,
                        "output_format": "vertical", "framing_method": "auto", "captions": True,
                        "auto_hook": True, "review_candidates": False})
                    if not _JOB_ID.fullmatch(str(result.get("job_id") or "")):
                        raise ValueError("Invalid job response")
                    entry.update(status="processing", job_id=result["job_id"], message="Creating your campaign clip")
                except HTTPException as error:
                    entry.update(status="failed" if 400 <= error.status_code < 500 else "unconfirmed",
                                 message="The source submission needs owner review before retrying")
                except Exception as error:
                    print(f"⚠️ Campaign clip request {entry['id']}: submission answer uncertain "
                          f"({type(error).__name__}: {str(error)[:200]}); owner reconciliation required.")
                    entry.update(status="unconfirmed", message="The submission response was uncertain; owner reconciliation is required")
                self.store.put("campaign_clip_requests", entry["id"], entry)
            if entry["status"] == "processing":
                try:
                    result = await self.job_status(entry["job_id"])
                except Exception as error:
                    print(f"⚠️ Campaign clip request {entry['id']}: job status unavailable "
                          f"({type(error).__name__}: {str(error)[:200]}); checked again next pass.")
                    continue
                if not result or result.get("status") not in ("completed", "failed", "cancelled"):
                    continue
                if result["status"] == "completed":
                    try:
                        clips = (result.get("result") or {}).get("clips") or []
                        proof = [self.rewards.register_clip(entry["id"], entry["job_id"], clip) for clip in clips]
                        if not proof:
                            raise ValueError("No eligible clip output")
                        entry.update(status="completed", clip_ids=[clip["id"] for clip in proof], message="Campaign clip ready")
                    except Exception:
                        entry.update(status="failed", message="The generated files need owner review")
                else:
                    entry.update(status=result["status"], message="Campaign source processing did not complete")
                self.store.put("campaign_clip_requests", entry["id"], entry)

    async def _connections(self):
        entries = await asyncio.to_thread(
            self.store.all, "campaign_social_requests", None, where=f"{RECORD_STATUS}='requested'",
        )
        for snapshot in entries:
            if snapshot["status"] != "requested" or not self.is_active() or not self.enabled():
                continue
            with self.store.transaction() as connection:
                entry = Store.read(connection, "campaign_social_requests", snapshot["id"])
                if entry["status"] != "requested":
                    continue
                entry.update(status="connecting", message="Preparing your social account connection")
                Store.write(connection, "campaign_social_requests", entry["id"], entry)
            try:
                result = await self.connect_profile(entry["creator_id"])
                expected = "creator_" + entry["creator_id"]
                url = urlsplit(result["url"])
                if result.get("profile_id") != expected or url.scheme != "https" or not url.hostname or url.username or url.password:
                    raise ValueError("Invalid creator profile connection")
                with self.store.transaction() as connection:
                    profile_key = digest("profile", expected)
                    owner = Store.read(connection, "campaign_social_profiles", profile_key)
                    if owner and owner["creator_id"] != entry["creator_id"]:
                        raise ValueError("This profile belongs to another creator")
                    Store.write(connection, "campaign_social_profiles", profile_key,
                        {"creator_id": entry["creator_id"], "profile_id": expected, "created_at": iso()})
                    entry.update(status="completed", profile_id=expected, url=result["url"], message="Continue with the provider to connect your accounts")
                    Store.write(connection, "campaign_social_requests", entry["id"], entry)
            except Exception:
                entry.update(status="unconfirmed", message="The account connection needs owner reconciliation before retrying")
                self.store.put("campaign_social_requests", entry["id"], entry)
            break

    async def _posts(self):
        checks = 0
        submissions = 0
        entries = await asyncio.to_thread(
            self.store.all, "campaign_post_requests", None,
            where=f"{RECORD_STATUS} IN ('requested', 'publishing')",
            order="COALESCE(json_extract(data, '$.checked_at'), json_extract(data, '$.created_at')), id",
        )
        for snapshot in entries:
            if not self.is_active() or not self.enabled():
                return
            entry = self.store.get("campaign_post_requests", snapshot["id"])
            if entry["status"] == "requested" and submissions < 2:
                with self.store.transaction() as connection:
                    entry = Store.read(connection, "campaign_post_requests", snapshot["id"])
                    if entry["status"] != "requested":
                        continue
                    campaign = Store.read(connection, "campaigns", entry["campaign_id"])
                    creator = Store.read(connection, "creators", entry["creator_id"])
                    clip = Store.read(connection, "campaign_clips", entry["clip_id"])
                    social = Store.read(connection, "campaign_social_profiles", digest("profile", "creator_" + entry["creator_id"]))
                    if not creator or creator.get("disabled") or not campaign.get("public") or campaign_state(campaign, output_dir=self.rewards.output_dir(), connection=connection) != "open":
                        entry.update(status="cancelled", message="The campaign or creator is no longer eligible")
                        Store.write(connection, "campaign_post_requests", entry["id"], entry)
                        continue
                    if not social or social["creator_id"] != entry["creator_id"]:
                        entry.update(status="failed", message="Connect your social account before requesting a post")
                        Store.write(connection, "campaign_post_requests", entry["id"], entry)
                        continue
                    if not clip or clip["creator_id"] != entry["creator_id"] or clip["campaign_id"] != entry["campaign_id"]:
                        entry.update(status="failed", message="The campaign clip is unavailable")
                        Store.write(connection, "campaign_post_requests", entry["id"], entry)
                        continue
                    if entry.get("scheduled_requested") and utc(entry["scheduled_at"]) <= utc():
                        entry.update(status="failed", message="The requested publication time passed before submission. Review it before scheduling new work.")
                        Store.write(connection, "campaign_post_requests", entry["id"], entry)
                        continue
                    entry.update(status="submitting", profile_id=social["profile_id"], message="Submitting your campaign post")
                    Store.write(connection, "campaign_post_requests", entry["id"], entry)
                submissions += 1
                try:
                    result = await self.publish(clip, entry)
                    request_id = result.get("request_id")
                    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 180:
                        raise ValueError("Invalid provider request reference")
                    entry.update(status="publishing", provider_request_id=request_id, message="The provider is processing your post")
                except HTTPException as error:
                    entry.update(status="failed" if 400 <= error.status_code < 500 else "unconfirmed", message="Publishing needs review before retrying")
                except Exception:
                    entry.update(status="unconfirmed", message="Publishing response uncertain; check the provider before retrying")
                self.store.put("campaign_post_requests", entry["id"], entry)
            if entry["status"] == "publishing" and checks < 2:
                checks += 1
                try:
                    result = await self.post_status(entry)
                    if result.get("status") == "completed":
                        self.rewards.register_post(entry["id"], result)
                    elif result.get("status") == "failed":
                        entry.update(status="failed", message="The provider did not publish this clip")
                        self.store.put("campaign_post_requests", entry["id"], entry)
                    else:
                        entry["checked_at"] = iso()
                        self.store.put("campaign_post_requests", entry["id"], entry)
                except Exception:
                    # Status reads are safe to retry; creation is not.
                    entry["checked_at"] = iso()
                    self.store.put("campaign_post_requests", entry["id"], entry)

    async def _observations(self):
        now = utc()
        store = self.store
        posts = await asyncio.to_thread(
            store.all, "campaign_native_posts", 2,
            where="""
                COALESCE(json_extract(data, '$.paid_views_detected'), 0) = 0
                AND (json_extract(data, '$.tracking_ends_at') >= ? OR EXISTS (
                    SELECT 1 FROM records AS earning WHERE earning.collection='earnings'
                    AND json_extract(earning.data, '$.tracked_post_id')=records.id
                    AND json_extract(earning.data, '$.status') IN ('owed', 'transferring', 'unconfirmed')
                ))
                AND COALESCE(json_extract(data, '$.metrics_attempted_at'), '') <= ?
                AND (COALESCE(json_extract(data, '$.metrics_checked_at'), '') <= ? OR EXISTS (
                    SELECT 1 FROM records AS refresh
                    WHERE refresh.collection='campaign_metrics_refresh' AND refresh.id=records.id
                ))
            """,
            params=(iso(now), iso(now-timedelta(minutes=1)), iso(now-timedelta(minutes=20))),
            order=f"{METRICS_ORDER}, id",
        )
        for post in posts:
            if not self.is_active():
                break
            refresh = await asyncio.to_thread(store.get, "campaign_metrics_refresh", post["id"])
            observed = False
            try:
                result = await self.metrics(post)
                if result:
                    await asyncio.to_thread(self.rewards.observe, post["id"],
                                            Observation.model_validate(result), trusted=True)
                    observed = True
            except Exception as error:
                logger.warning("Campaign metrics will retry after %s", type(error).__name__)
            await asyncio.to_thread(self._record_metrics_attempt, store, post["id"], refresh, observed)

    @staticmethod
    def _record_metrics_attempt(store, post_id, refresh, observed):
        with store.transaction() as connection:
            latest = Store.read(connection, "campaign_native_posts", post_id)
            if latest is None:
                return
            latest["metrics_attempted_at"] = iso()
            if observed:
                latest["metrics_checked_at"] = latest["metrics_attempted_at"]
                latest.pop("metrics_error", None)
                if refresh is not None and Store.read(connection, "campaign_metrics_refresh", post_id) == refresh:
                    connection.execute("DELETE FROM records WHERE collection='campaign_metrics_refresh' AND id=?", (post_id,))
            else:
                latest["metrics_error"] = "Provider metrics are temporarily unavailable. The worker will retry."
            Store.write(connection, "campaign_native_posts", post_id, latest)

    async def run(self):
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning("Campaign worker will retry after %s", type(error).__name__)
            await asyncio.sleep(15)


class ConnectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: uuid.UUID


class AbandonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reviewed_existing_work: bool = Field(default=False, strict=True)
    reason: str = Field(min_length=10, max_length=2000)


def _public_record(value, kind):
    fields = {
        "clip_requests": ("id", "campaign_id", "source_start", "source_end", "status", "created_at", "message", "clip_ids", "currency"),
        "clips": ("id", "campaign_id", "title", "currency", "created_at", "video_url"),
        "post_requests": ("id", "campaign_id", "clip_id", "platform", "title", "caption", "scheduled_at", "scheduled_requested", "status", "created_at", "message", "tracked_post_id", "currency"),
        "posts": ("id", "campaign_id", "clip_id", "platform", "post_url", "published_at", "publication_time_method", "tracking_ends_at", "baseline_views", "latest_views", "eligible_views", "accrued_cents", "eligibility", "status", "public", "review_note", "currency", "observation_method", "paid_views_detected"),
        "social_connection": ("id", "status", "message", "url", "created_at"),
    }[kind]
    return {name: value[name] for name in fields if name in value}


def native_capabilities(output_dir):
    from local_marketplace_payments import settings
    config = settings(output_dir)
    supplied = Store(output_dir).get("campaign_native_capabilities", "worker") or {}
    try:
        fresh = utc(supplied.get("checked_at")) >= utc() - timedelta(minutes=2) if supplied.get("checked_at") else False
    except ValueError:
        fresh = False
    enabled = bool(config.get("public_enabled") and config.get("native_enabled"))
    return {"enabled": enabled, **{name: bool(enabled and fresh and supplied.get(name))
        for name in ("clipping_configured", "publishing_configured", "metrics_configured")},
        "checked_at": supplied.get("checked_at")}


def build_public_router(output_dir):
    """Mount only in the isolated creator portal, never in the owner server."""
    from local_marketplace_public import public_request, session, rate_limit
    from local_marketplace_payments import fingerprint, key
    router = APIRouter(prefix="/api/marketplace/native")
    rewards = Rewards(output_dir)

    def authorize(request, response, *, write=False, capability=None):
        public_request(output_dir(), request)
        response.headers["Cache-Control"] = "no-store"
        creator, _, _ = session(rewards.store, request, write=write)
        caps = native_capabilities(output_dir())
        if write:
            if not caps["enabled"]:
                raise HTTPException(404, "Native campaign workflows are unavailable")
            if capability and not caps[capability]:
                raise HTTPException(503, "The owner worker is not ready for this campaign action")
        return creator, caps

    @router.get("")
    def overview(request: Request, response: Response):
        creator, caps = authorize(request, response)
        result = {"capabilities": caps}
        for kind, collection in (("clip_requests", "campaign_clip_requests"), ("clips", "campaign_clips"),
                                 ("post_requests", "campaign_post_requests"), ("posts", "campaign_native_posts")):
            result[kind] = [_public_record(value, kind) for value in rewards.store.all(collection, None)
                            if value.get("creator_id") == creator["id"]]
        connections = [value for value in rewards.store.all("campaign_social_requests", None)
                       if value.get("creator_id") == creator["id"]]
        latest = max(connections, key=lambda value: value["created_at"], default=None)
        result["social_connection"] = _public_record(latest, "social_connection") if latest else None
        if result["social_connection"] and utc(latest["created_at"]) < utc()-timedelta(minutes=20):
            result["social_connection"].pop("url", None)
        return result

    @router.post("/campaigns/{campaign_id}/clips")
    async def request_clip(campaign_id: str, body: ClipRequest, request: Request, response: Response):
        creator, _ = authorize(request, response, write=True, capability="clipping_configured")
        campaign = rewards.store.get("campaigns", campaign_id)
        if not campaign or campaign.get("payment_key_fingerprint") != fingerprint(key(output_dir()) or ""):
            raise HTTPException(404, "Campaign not found")
        return _public_record(rewards.request_clip(creator["id"], campaign_id, body), "clip_requests")

    @router.post("/posts")
    async def request_post(body: PostRequest, request: Request, response: Response):
        creator, _ = authorize(request, response, write=True, capability="publishing_configured")
        return _public_record(rewards.request_post(creator["id"], body), "post_requests")

    @router.post("/social/connect")
    async def connect(body: ConnectionRequest, request: Request, response: Response):
        creator, _ = authorize(request, response, write=True, capability="publishing_configured")
        ident = digest("connect", creator["id"], body.request_id)
        with rewards.store.transaction() as connection:
            previous = Store.read(connection, "campaign_social_requests", ident)
            if previous:
                return _public_record(previous, "social_connection")
        rate_limit(rewards.store, request, "native-connect", 20, 3600)
        with rewards.store.transaction() as connection:
            previous = Store.read(connection, "campaign_social_requests", ident)
            if previous:
                return _public_record(previous, "social_connection")
            rows = [json.loads(row[0]) for row in connection.execute("SELECT data FROM records WHERE collection='campaign_social_requests'")]
            own = [value for value in rows if value.get("creator_id") == creator["id"]]
            if any(value["status"] in ("requested", "connecting", "unconfirmed") for value in own):
                raise HTTPException(409, "Your existing connection request needs to finish or be reconciled")
            if any(utc(value["created_at"]) > utc()-timedelta(minutes=1) for value in own):
                raise HTTPException(429, "Wait a minute before requesting another connection link")
            if sum(value["status"] in ("requested", "connecting") for value in rows) >= 30:
                raise HTTPException(429, "The account connection queue is full")
            value = {"id": ident, "creator_id": creator["id"], "status": "requested", "created_at": iso(),
                     "message": "Waiting for the owner worker to prepare your account connection"}
            Store.write(connection, "campaign_social_requests", ident, value)
        return _public_record(value, "social_connection")

    @router.get("/clips/{clip_id}/video")
    async def video(clip_id: str, request: Request, response: Response):
        creator, _ = authorize(request, response)
        clip = rewards.store.get("campaign_clips", clip_id)
        if not clip or clip.get("creator_id") != creator["id"]:
            raise HTTPException(404, "Campaign clip not found")
        job_id, name = clip.get("job_id", ""), clip.get("filename", "")
        root = Path(output_dir()).resolve()
        directory = root / job_id
        path = directory / name
        if (not _JOB_ID.fullmatch(job_id) or not name or name.startswith(".") or "/" in name or "\\" in name
                or not name.endswith(".mp4") or directory.is_symlink() or path.is_symlink()
                or not path.is_file() or path.resolve().parent != directory.resolve() or directory.resolve().parent != root):
            raise HTTPException(404, "Campaign clip not found")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})

    return router


def build_owner_router(output_dir):
    router = APIRouter(prefix="/api/local/marketplace/native")
    rewards = Rewards(output_dir)

    @router.get("")
    async def overview(request: Request, response: Response):
        require_local_admin(request)
        response.headers["Cache-Control"] = "no-store"
        return {"capabilities": native_capabilities(output_dir()),
                **{kind: rewards.store.all(collection, None) for kind, collection in (
                    ("clip_requests", "campaign_clip_requests"), ("clips", "campaign_clips"),
                    ("post_requests", "campaign_post_requests"), ("posts", "campaign_native_posts"),
                    ("social_connections", "campaign_social_requests"))}}

    @router.put("/campaigns/{campaign_id}/policy")
    def save_policy(campaign_id: str, body: RewardPolicy, request: Request):
        require_local_admin(request)
        return rewards.save_policy(campaign_id, body.model_dump(mode="json"))

    @router.post("/posts/{post_id}/review")
    def review(post_id: str, body: NativeReview, request: Request):
        require_local_admin(request)
        return rewards.review(post_id, body.status, body.review_note)

    @router.post("/posts/{post_id}/observations")
    def observe(post_id: str, body: Observation, request: Request):
        require_local_admin(request)
        if body.method != "owner_reviewed":
            raise HTTPException(400, "Owner observations must explicitly use the owner_reviewed method")
        return rewards.observe(post_id, body)

    @router.post("/posts/{post_id}/refresh")
    def refresh(post_id: str, request: Request):
        require_local_admin(request)
        if not rewards.store.get("campaign_native_posts", post_id):
            raise HTTPException(404, "Native post not found")
        rewards.store.put("campaign_metrics_refresh", post_id, {"requested_at": iso(), "id": uuid.uuid4().hex})
        return {"requested": True}

    @router.post("/requests/{kind}/{request_id}/abandon")
    def abandon(kind: str, request_id: str, body: AbandonRequest, request: Request):
        require_local_admin(request)
        collections = {"clip": "campaign_clip_requests", "post": "campaign_post_requests", "social": "campaign_social_requests"}
        if kind not in collections:
            raise HTTPException(404, "Campaign request not found")
        if not body.reviewed_existing_work or len(body.reason.strip()) < 10:
            raise HTTPException(400, "Review the existing local job or provider request before abandoning it")
        with rewards.store.transaction() as connection:
            value = Store.read(connection, collections[kind], request_id)
            if not value:
                raise HTTPException(404, "Campaign request not found")
            if value["status"] not in ("unconfirmed", "failed", "abandoned"):
                raise HTTPException(409, "An active or completed request cannot be abandoned through this action")
            if value["status"] != "abandoned":
                value.update(status="abandoned", resolved_at=iso(), resolution_note=body.reason.strip(),
                             message="The owner reviewed and abandoned this request. No external work was retried or cancelled.")
                Store.write(connection, collections[kind], request_id, value)
        return value

    return router
