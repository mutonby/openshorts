"""Owner-only Upload-Post adapter for source-bound creator campaigns.

Profiles come from server-owned creator bindings, never from a browser field.
Creation calls are sent once; uncertain responses remain for reconciliation.
Post totals are deliberately not certified as organic reward-eligible views.
"""
import hashlib
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
from fastapi import HTTPException

from local_campaign_rewards import PLATFORMS, digest, iso
from local_marketplace import canonical_post
from local_store import Store
from social_platforms import upload_fields

_ROOT = "https://api.upload-post.com/api/"
_ID = re.compile(r"^[A-Za-z0-9_-]{1,160}$")


def campaign_file(output_dir, clip):
    job_id, filename = clip.get("job_id", ""), clip.get("filename", "")
    if (not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", job_id, re.I)
            or not filename or filename.startswith(".") or "/" in filename or "\\" in filename
            or "\x00" in filename or not filename.endswith(".mp4")):
        raise HTTPException(409, "Invalid campaign clip file")
    root = Path(output_dir).resolve()
    directory = root / job_id
    path = directory / filename
    if (directory.is_symlink() or path.is_symlink() or not path.is_file()
            or path.resolve().parent != directory.resolve() or directory.resolve().parent != root):
        raise HTTPException(404, "The campaign clip file is unavailable")
    return path


def api_key(output_dir):
    saved = Store(output_dir).get("providers", "upload_post")
    values = (saved or {}).get("values", {})
    return values.get("api_key") if "api_key" in values else os.environ.get("UPLOAD_POST_API_KEY")


def profile_id(creator_id):
    if not re.fullmatch(r"[a-f0-9]{32}", creator_id or ""):
        raise HTTPException(409, "Invalid creator profile binding")
    return "creator_" + creator_id


def public_post(platform, ident, value):
    parsed = urlsplit(value or "")
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("The provider has not confirmed a public post")
    canonical = canonical_post(value, platform)
    if not _ID.fullmatch(str(ident or "")):
        raise ValueError("Invalid provider post ID")
    if platform == "youtube" and parse_qs(urlsplit(canonical).query).get("v") != [str(ident)]:
        raise ValueError("Provider post ID does not match its URL")
    if platform == "tiktok" and canonical.rstrip("/").rsplit("/", 1)[-1] != str(ident):
        raise ValueError("Provider post ID does not match its URL")
    return canonical


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("No publication timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    # The documented upload_timestamp SQL form is UTC without an offset.
    return iso(parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed)


def _views(row):
    if row.get("post_metrics_source") != "platform_api" or row.get("post_metrics_error"):
        return None
    value = (row.get("post_metrics") or {}).get("views")
    return value if type(value) is int and 0 <= value <= 10**12 else None


class Adapter:
    def __init__(self, output_dir, *, transport=None):
        self.output_dir = output_dir
        self.transport = transport

    @property
    def store(self):
        return Store(self.output_dir())

    def configured(self):
        return bool(api_key(self.output_dir()))

    def bound_profile(self, creator_id):
        expected = profile_id(creator_id)
        binding = self.store.get("campaign_social_profiles", digest("profile", expected))
        if not binding or binding.get("creator_id") != creator_id or binding.get("profile_id") != expected:
            raise HTTPException(409, "Connect this creator's social account first")
        return expected

    async def request(self, method, path, *, allow=(), **kwargs):
        if not re.fullmatch(r"[A-Za-z0-9_/-]+", path) or path.startswith("/") or ".." in path:
            raise ValueError("Invalid provider endpoint")
        secret = api_key(self.output_dir())
        if not secret:
            raise HTTPException(409, "Configure the publishing provider in owner settings")
        async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=5), trust_env=False,
                                     follow_redirects=False, transport=self.transport) as client:
            response = await client.request(method, _ROOT + path,
                headers={"Authorization": "Apikey " + secret}, **kwargs)
        if response.status_code in allow:
            return response.status_code, {}
        if not 200 <= response.status_code < 300:
            # Never return provider response bodies, tokens or account details.
            if response.status_code in (400, 401, 403, 404, 409, 422, 429):
                raise HTTPException(response.status_code, "The publishing provider requires owner review")
            raise HTTPException(502, "The publishing provider response could not be confirmed")
        data = response.json()
        if not isinstance(data, dict) or data.get("success") is False:
            raise HTTPException(502, "The publishing provider did not confirm the request")
        return response.status_code, data

    async def get_profile(self, profile):
        _, data = await self.request("GET", "uploadposts/users/" + profile)
        result = data.get("profile") or data.get("user") or data
        if not isinstance(result, dict) or result.get("username") != profile:
            raise HTTPException(409, "The publishing profile binding could not be verified")
        return result

    async def connect_profile(self, creator_id):
        from local_marketplace_payments import settings
        profile = profile_id(creator_id)
        # A conflict is safe only after reading back the exact same profile.
        _, result = await self.request("POST", "uploadposts/users", allow=(409,), json={"username": profile})
        if result and (result.get("profile") or {}).get("username") != profile:
            raise HTTPException(409, "The provider returned another profile")
        await self.get_profile(profile)
        base = settings(self.output_dir())["public_base_url"]
        if not base:
            raise HTTPException(409, "Configure the public creator origin first")
        _, data = await self.request("POST", "uploadposts/users/generate-jwt", json={
            "username": profile, "platforms": list(PLATFORMS), "show_calendar": False,
            "redirect_url": base + "/#marketplace", "connect_title": "Connect your creator accounts"})
        value = data.get("access_url") or ""
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443)
                or not (host == "upload-post.com" or host.endswith(".upload-post.com"))):
            raise HTTPException(502, "The provider returned an invalid connection link")
        return {"profile_id": profile, "url": value}

    async def publish(self, clip, entry, path):
        creator = entry["creator_id"]
        profile = self.bound_profile(creator)
        if clip.get("creator_id") != creator or clip.get("campaign_id") != entry["campaign_id"]:
            raise HTTPException(409, "This clip is not bound to this creator and campaign")
        platform = entry["platform"]
        if platform not in PLATFORMS:
            raise HTTPException(400, "Unsupported campaign platform")
        account = ((await self.get_profile(profile)).get("social_accounts") or {}).get(platform)
        if not isinstance(account, dict) or not account.get("username") or account.get("reauth_required"):
            raise HTTPException(409, "Connect or reconnect the selected creator account")
        ident = entry["id"]
        if not _ID.fullmatch(ident):
            raise ValueError("Invalid post request ID")
        title = (" ".join(str(entry.get("title") or "").split())
                 or " ".join(str(clip.get("title") or "").split()) or "Campaign clip")[:180]
        data = {"user": profile, "title": title, "platform[]": platform,
            "async_upload": "true", "request_id": ident, "external_id": "campaign_" + ident,
            **upload_fields([platform], title=title, description=entry["caption"], tiktok_post_mode="DIRECT_POST")}
        if type(entry.get("scheduled_requested")) is not bool:
            raise HTTPException(409, "The publishing schedule needs owner reconciliation")
        if entry["scheduled_requested"]:
            when = datetime.fromisoformat(entry["scheduled_at"].replace("Z", "+00:00"))
            current = datetime.now(timezone.utc)
            if when.tzinfo is None or not current < when <= current + timedelta(days=7):
                raise HTTPException(409, "The scheduled publishing time has passed or is outside its allowed window")
            data.update(scheduled_date=iso(when), timezone="UTC")
        with open(path, "rb") as source:
            _, result = await self.request("POST", "upload", data=data,
                files={"video": ("campaign.mp4", source, "video/mp4")})
        if result.get("job_id"):
            reference = "scheduled:" + str(result["job_id"])
        else:
            reference = str(result.get("request_id") or "")
        raw = reference.removeprefix("scheduled:")
        if not _ID.fullmatch(raw):
            raise ValueError("The provider did not confirm a tracking reference")
        # Preserve the destination identity so a later account replacement
        # cannot silently attribute another account's observations to this post.
        self.store.put("campaign_provider_bindings", ident, {"profile_id": profile,
            "account_id": account["username"], "platform": platform, "request_id": reference})
        return {"request_id": reference}

    def _binding(self, entry):
        profile = self.bound_profile(entry["creator_id"])
        # Submission records also contain a client-supplied request UUID.
        # Tracked posts instead carry the internal submission ID as request_id.
        request_id = entry["request_id"] if "provider_post_id" in entry else entry["id"]
        binding = self.store.get("campaign_provider_bindings", request_id)
        if (not binding or binding.get("profile_id") != profile or binding.get("platform") != entry["platform"]
                or binding.get("request_id") != entry.get("provider_request_id")):
            raise ValueError("Missing provider destination binding")
        return profile, binding

    async def _analytics(self, entry, *, by_post=False):
        profile, binding = self._binding(entry)
        platform = entry["platform"]
        account = ((await self.get_profile(profile)).get("social_accounts") or {}).get(platform)
        if not isinstance(account, dict) or account.get("username") != binding["account_id"]:
            raise ValueError("The connected destination account changed")
        if by_post:
            _, data = await self.request("GET", "uploadposts/post-analytics", params={
                "platform_post_id": entry["provider_post_id"], "platform": platform, "user": profile})
        else:
            reference = entry["provider_request_id"]
            if reference.startswith("scheduled:"):
                # The original request ID was supplied with the scheduled upload.
                reference = entry["id"]
            if not _ID.fullmatch(reference):
                raise ValueError("Invalid analytics reference")
            _, data = await self.request("GET", "uploadposts/post-analytics/" + reference, params={"platform": platform})
        post = data.get("post") or {}
        if post.get("profile_username") != profile:
            raise ValueError("Analytics belong to another creator profile")
        row = (data.get("platforms") or {}).get(platform) or {}
        if by_post and str(row.get("platform_post_id")) != entry["provider_post_id"]:
            raise ValueError("Analytics belong to another post")
        return post, row

    async def post_status(self, entry):
        self._binding(entry)
        reference = entry["provider_request_id"]
        scheduled = reference.startswith("scheduled:")
        raw = reference.removeprefix("scheduled:")
        if not _ID.fullmatch(raw):
            raise ValueError("Invalid status reference")
        _, status = await self.request("GET", "uploadposts/status", params={"job_id" if scheduled else "request_id": raw})
        if status.get("external_id") not in (None, "campaign_" + entry["id"]):
            raise ValueError("The status belongs to another request")
        if status.get("status") == "failed":
            return {"status": "failed"}
        if status.get("status") != "completed":
            return {"status": "pending"}
        results = status.get("results") or []
        row = next((item for item in results if isinstance(item, dict) and item.get("platform") == entry["platform"]), {})
        if row.get("skipped") or row.get("status") in ("skipped", "failed"):
            return {"status": "failed"}
        # Analytics can later resolve a draft that its creator published.
        # The original upload's fallback flag can remain set after that.
        post, metrics = await self._analytics(entry)
        if metrics.get("success") is not True:
            return {"status": "pending"}
        try:
            ident = str(metrics.get("platform_post_id") or row.get("platform_post_id") or "")
            url = public_post(entry["platform"], ident, metrics.get("post_url") or row.get("post_url"))
            actual_publication = metrics.get("published_at") or row.get("published_at")
            fallback = bool(row.get("fallback_to_inbox"))
            timestamp = actual_publication or (None if fallback else row.get("upload_timestamp") or post.get("upload_timestamp"))
            published = _timestamp(timestamp) if timestamp else iso()
        except (ValueError, HTTPException):
            return {"status": "pending"}
        return {"status": "completed", "post_id": ident, "post_url": url,
                "published_at": published, "baseline_views": _views(metrics),
                "publication_time_method": "provider_timestamp" if timestamp else "first_public_confirmation"}

    async def metrics(self, entry):
        try:
            _, row = await self._analytics(entry, by_post=True)
        except HTTPException:
            return None
        value = _views(row)
        if value is None:
            # A missing metric is not proof that a post is deleted or private.
            # Hold future payment eligibility until the owner resolves it.
            if row.get("post_metrics_error"):
                return self._observation(entry, entry.get("latest_views") or 0, public=False)
            return None
        if row.get("post_url"):
            if public_post(entry["platform"], entry["provider_post_id"], row["post_url"]) != canonical_post(entry["post_url"], entry["platform"]):
                raise ValueError("The analytics URL changed")
        return self._observation(entry, value)

    @staticmethod
    def _observation(entry, value, *, public=True):
        observed = iso()
        return {"event_id": hashlib.sha256(f'{entry["id"]}:{observed}:{value}:{public}'.encode()).hexdigest(),
            "observed_at": observed, "total_views": value, "public": public,
            "method": "provider_observed", "evidence_url": entry["post_url"]}
