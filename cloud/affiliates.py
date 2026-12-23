"""Affiliate referrals: which affiliate brought an account, told to Stripe.

The programme itself (codes, commissions, payouts) lives in a separate portal,
which reads the Stripe webhooks of the subscriptions account and pays the code
it finds in the *customer* metadata. This module only gets it there: the
dashboard reports the click it kept (``dashboard/src/lib/affiliate.js``) right
after sign-up, and the customer is created with it
(``billing.ensure_stripe_customer``).

The rules are applied here, never by the browser (they are the programme terms):

* Only an account created after the click is a referral. Somebody who already
  had an account and follows an affiliate link on the way to the checkout was
  not brought by it.
* The click must be inside the cookie window.
* An address that had an account before and erased it is not a new customer.
* One referral per account, the one it signed up with.

A refused or failed referral never affects the sign-up or the sale.
"""
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from . import database
from .auth import get_session_user_required
from .models import AccountDeletion, AffiliateReferral, User

router = APIRouter()

COOKIE_DAYS = 60            # AFFILIATES.cookieDays in dashboard/seo/data.js
ACCOUNT_MAX_AGE_MIN = 60    # like auth.ATTRIBUTION_MAX_AGE_MIN: the report follows the sign-up
# The browser's clock dates a click that has no id. A few seconds fast must not
# turn "followed the link, then signed up" into the opposite.
CLOCK_SKEW_S = 60

_CODE_RE = re.compile(r"^[A-Z0-9_-]{2,64}$")
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CLICK_RE = re.compile(rf"^[0-7][{_CROCKFORD}]{{25}}$")


def click_time(click_id: str) -> datetime:
    """The portal's own clock, encoded in the id it gave the click (a ULID)."""
    millis = 0
    for char in click_id[:10]:
        millis = millis * 32 + _CROCKFORD.index(char)
    return datetime.fromtimestamp(millis / 1000, tz=timezone.utc)


def _referred_at(click_id: str, clicked_at: Optional[int]) -> Optional[datetime]:
    try:
        if click_id:
            return click_time(click_id)
        return datetime.fromtimestamp(clicked_at, tz=timezone.utc) if clicked_at else None
    except (OverflowError, OSError, ValueError):
        return None


def is_referral(referred_at: Optional[datetime], account_created: Optional[datetime]) -> bool:
    """True when the click came before the account, and not too long before."""
    if referred_at is None or account_created is None:
        return False
    if referred_at > account_created + timedelta(seconds=CLOCK_SKEW_S):
        return False
    return referred_at >= account_created - timedelta(days=COOKIE_DAYS)


class ReferralPayload(BaseModel):
    code: str = Field(max_length=64)
    click_id: str = Field(default="", max_length=64)
    clicked_at: Optional[int] = None    # unix seconds, the browser's clock


@router.post("/api/auth/affiliate")
async def record_referral(payload: ReferralPayload, request: Request):
    """Record who brought a brand-new account. Always 200: a refusal is final
    and the browser forgets the click either way."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from .account import email_fingerprints

    user = await get_session_user_required(request, "Sign in to the dashboard.")
    code = payload.code.strip().upper()
    click_id = payload.click_id.strip().upper()
    if not _CLICK_RE.match(click_id):
        click_id = ""
    referred_at = _referred_at(click_id, payload.clicked_at)
    if not _CODE_RE.match(code) or referred_at is None:
        return {"ok": True, "recorded": False}
    async with database.session() as session:
        async with session.begin():
            row = await session.get(User, user.id)
            if row is None or not is_referral(referred_at, row.created_at):
                return {"ok": True, "recorded": False}
            now = datetime.now(timezone.utc)
            if now - row.created_at > timedelta(minutes=ACCOUNT_MAX_AGE_MIN):
                return {"ok": True, "recorded": False}
            erased = (await session.execute(
                select(AccountDeletion.id).where(
                    AccountDeletion.email_sha256.in_(email_fingerprints(row.email))).limit(1)
            )).scalar_one_or_none()
            if erased is not None:
                return {"ok": True, "recorded": False}
            result = await session.execute(
                pg_insert(AffiliateReferral).values(
                    user_id=user.id, code=code, click_id=click_id or None,
                    clicked_at=referred_at,
                ).on_conflict_do_nothing(index_elements=["user_id"])
            )
    return {"ok": True, "recorded": result.rowcount > 0}


async def customer_metadata(session, user_id) -> dict:
    """What the portal reads on the Stripe customer; {} when nobody brought them.

    Never raises, and reads inside a savepoint: whatever goes wrong here, the
    caller's transaction and the sale go on.
    """
    try:
        async with session.begin_nested():
            row = await session.get(AffiliateReferral, user_id)
    except Exception as exc:
        print(f"[affiliates] referral not read, selling without it: {type(exc).__name__}", flush=True)
        return {}
    if row is None:
        return {}
    metadata = {"affiliate_code": row.code}
    if row.click_id:
        metadata["affiliate_click_id"] = row.click_id
    return metadata
