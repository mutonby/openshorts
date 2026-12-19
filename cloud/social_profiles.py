"""Upload-Post white-label profiles for managed users.

Each OpenShorts user maps to one Upload-Post profile (a container for their
connected socials). We create it lazily and generate branded connection links so
the user connects their socials on a page that looks like OpenShorts.

Docs: https://docs.upload-post.com/guides/user-profile-integration
"""
import httpx
import social_platforms
from fastapi import APIRouter, Request, HTTPException
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .config import settings
from . import database
from .models import UploadPostProfile

router = APIRouter()

API_BASE = "https://api.upload-post.com/api"
CONNECT_PLATFORMS = list(social_platforms.PLATFORMS)


def connect_platforms():
    """Twitch joins the connect page only once Upload-Post supports it
    (``AUTOPILOT_TWITCH=1``): it is read-only there, an Autopilot source."""
    from .autopilot import twitch_enabled
    return CONNECT_PLATFORMS + (["twitch"] if twitch_enabled() else [])


def connect_description(platforms) -> str:
    """The connect page's subtitle. Twitch is read-only there, so it is named
    as a source to clip from, never as somewhere shorts get posted."""
    text = ("Link TikTok, Instagram, YouTube, Facebook, LinkedIn, Threads and Bluesky "
            "to post your shorts directly from OpenShorts.")
    if "twitch" in platforms:
        text += " Link Twitch so Autopilot can clip your past broadcasts (read-only)."
    return text


def _auth_headers():
    return {"Authorization": f"Apikey {settings.managed_upload_post_key}"}


def profile_username_for(user_id) -> str:
    return f"os_{user_id.hex[:12]}"


def _username_candidates(user_id):
    """The names a user's profile may take, in order. The short one is what
    every existing profile has; the full id is the way out if another
    account already holds the short one (12 hex digits can collide)."""
    return (profile_username_for(user_id), f"os_{user_id.hex}")


PROFILE_UNAVAILABLE = ("Connecting socials is temporarily unavailable for this account. "
                       "Please contact support.")


async def _unclaimed_username(session, user_id) -> str:
    """The first candidate name no other account has on record."""
    for name in _username_candidates(user_id):
        holder = await session.scalar(
            select(UploadPostProfile.user_id).where(UploadPostProfile.profile_username == name))
        if holder is None or str(holder) == str(user_id):
            return name
    raise HTTPException(status_code=503, detail=PROFILE_UNAVAILABLE)


async def _create_remote_profile(username: str):
    """Create the profile in Upload-Post. Treat 'already exists' as success."""
    async with social_platforms.upload_post_client(20) as client:
        resp = await client.post(
            f"{API_BASE}/uploadposts/users",
            headers=_auth_headers(),
            json={"username": username},
        )
        if resp.status_code in (200, 201):
            return
        text = resp.text.lower()
        # Idempotency: if it already exists, that's fine.
        # Upload-Post answers 409 "Username already in use"; older replies were a
        # 400 with "exists"/"already". Both mean the profile is there.
        if resp.status_code == 409 or (
            resp.status_code == 400 and ("exist" in text or "already" in text)
        ):
            return
        # Upload-Post plan cap reached — surface a clean, actionable error, not a 500.
        if "profile_limit_reached" in text or "limit of" in text:
            raise HTTPException(
                status_code=503,
                detail="Social posting is temporarily unavailable (provider profile limit). "
                       "Please try again later.",
            )
        resp.raise_for_status()


async def ensure_profile(user) -> str:
    """Return the user's Upload-Post profile username, creating it if needed.

    Every profile lives under one managed Upload-Post account, and the name is
    all that tells them apart: a name another account holds is never handed
    out, because Upload-Post's "already exists" would quietly give this user
    the other one's connected socials. The name is picked from those no
    account has on record (``_unclaimed_username``), and a row that ends up
    not being this user's is a refusal, never a fallback.
    """
    async with database.session() as s:
        prof = await s.get(UploadPostProfile, user.id)
        if prof:
            return prof.profile_username
        username = await _unclaimed_username(s, user.id)

    # "Already exists" from Upload-Post still counts as created: a name no
    # account has on record can only be this user's own earlier attempt whose
    # row was never written.
    await _create_remote_profile(username)

    # Two near-simultaneous connects both get here: the re-check under the
    # transaction can't see the other's uncommitted row, so a plain INSERT made
    # the loser hit the primary key and answer 500. ON CONFLICT DO NOTHING makes
    # the loser a no-op; it then returns whatever row won. It also swallows
    # the unique name: then the row that won is another account's.
    async with database.session() as s:
        async with s.begin():
            result = await s.execute(
                pg_insert(UploadPostProfile)
                .values(user_id=user.id, profile_username=username)
                .on_conflict_do_nothing()
            )
            if result.rowcount:
                return username
            prof = await s.get(UploadPostProfile, user.id)
    if prof is None:
        print("🔒 Upload-Post profile name already held by another account: refused")
        raise HTTPException(status_code=503, detail=PROFILE_UNAVAILABLE)
    return prof.profile_username


# Where the connect page sends the user back to. A closed list: the value
# comes from the client and ends up in a redirect.
RETURN_TARGETS = {
    "account": "/#/account?connected=1",
    "autopilot": "/#app?tab=autopilot&connected=1",
}


async def get_connect_url(username: str, return_to: str = "account") -> str:
    """Generate a branded, single-use connection URL (~1h) for the user's socials."""
    back = RETURN_TARGETS.get(return_to, RETURN_TARGETS["account"])
    platforms = connect_platforms()
    payload = {
        "username": username,
        "logoImage": settings.openshorts_logo_url,
        "connectTitle": "Connect your social accounts",
        "connectDescription": connect_description(platforms),
        "redirectUrl": f"{settings.frontend_url}{back}",
        "redirectButtonText": "Back to OpenShorts",
        "platforms": platforms,
        "showCalendar": True,  # keep the scheduling calendar available in the page
        # The link's token sits in the user's browser and works against
        # Upload-Post directly for 48 h: a new link kills the ones before it,
        # so at most one is alive per profile.
        "revoke_previous_links": True,
    }
    async with social_platforms.upload_post_client(20) as client:
        resp = await client.post(
            f"{API_BASE}/uploadposts/users/generate-jwt",
            headers=_auth_headers(),
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
    return data.get("access_url") or data.get("url")


async def profile_token(username: str):
    """A short-lived token scoped to one profile, or None.

    Upload-Post's history endpoint filters by profile only when called with a
    profile JWT; with the managed key it returns every OpenShorts user's posts.
    The token rides in generate-jwt's access_url.
    """
    from urllib.parse import parse_qs, urlparse
    async with social_platforms.upload_post_client(20) as client:
        resp = await client.post(
            f"{API_BASE}/uploadposts/users/generate-jwt",
            headers=_auth_headers(),
            # generate-jwt stores the profile's connect-page platforms; a call
            # without them resets the list and Twitch (opt-in there) would
            # vanish from a connect page the user has open.
            json={"username": username, "platforms": connect_platforms()},
        )
        resp.raise_for_status()
        url = resp.json().get("access_url") or ""
    return (parse_qs(urlparse(url).query).get("token") or [None])[0]


CONNECT_WALL = "connect_requires_plan"


def require_paid_plan_to_connect(user) -> None:
    """Connecting social accounts is part of the paid plans. Free accounts
    were connecting thousands of YouTube channels through the managed
    Upload-Post account, filling its platform quota for accounts that cannot
    post anyway (posting is paid too, app._claim_free_post). A 402 that the
    dashboard turns into the plans modal. A subscription or bought minutes
    (plan None but entitled: a top-up) count as paid."""
    plan = getattr(user, "plan", None)
    if plan not in (None, "free") or (plan is None and getattr(user, "entitled", False)):
        return
    # An account that is also eligible for the free plan carries plan="free"
    # even with bought minutes left: those count as paid here, as they do for
    # the watermark.
    if getattr(user, "watermark_free", False):
        return
    raise HTTPException(status_code=402, detail={
        "error": CONNECT_WALL,
        "message": ("Connecting your social accounts is part of the paid plans. Pick a plan "
                    "to connect TikTok, Instagram, YouTube and the rest, and post every clip."),
        "upgrade_url": f"{settings.frontend_url}/#/pricing?plan=starter&src=connect_wall",
    })


@router.post("/api/social/connect")
async def social_connect(request: Request):
    """Return a branded Upload-Post connection URL for the signed-in managed
    user. Paid plans only (``require_paid_plan_to_connect``)."""
    from .auth import get_current_user_required
    user = await get_current_user_required(request)
    require_paid_plan_to_connect(user)
    username = await ensure_profile(user)
    access_url = await get_connect_url(username, request.query_params.get("return_to") or "account")
    return {"access_url": access_url}
