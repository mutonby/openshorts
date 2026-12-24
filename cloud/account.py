"""Account erasure: the GDPR Art. 17 "right to be forgotten", self-service.

The privacy policy already promises that "deleting your account from the
dashboard removes your content on the schedule above" — this is the code that
makes that sentence true. It is one endpoint, ``DELETE /api/account``, and it
is immediate and irreversible: erasure has to happen "without undue delay", and
once the account is gone there is no way left to authenticate whoever asks for
it back, so a recovery window would be a window nobody could safely use.

Two rules shape the order of operations below, and both come from asking what
happens when a step fails halfway:

1. **Stripe first, and abort if it refuses.** Deleting the user row while a
   live subscription keeps charging a card we can no longer map to anyone turns
   a privacy fix into a billing incident nobody can unwind. Cancelling first
   means the worst case is a cancelled subscription on an account that still
   exists — annoying, retryable, harmless.
2. **R2 before the database.** Those DB rows are the only index of which
   objects belong to this user. Drop them first and a failed R2 delete leaves
   objects that nothing in the system can ever find again; the bucket already
   carries orphans from an earlier version of this reasoning.

What deliberately survives: the Stripe customer and its invoices (six-year
retention under Spanish commercial law, privacy policy §5) and one
[AccountDeletion] row proving the erasure happened — a sha256 of the email
rather than the address, and no free text anywhere in it. The confirmation
email tells the user both, because a record they were never told about is not
accountability, it is retention.
"""
import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select, delete, func

from .config import settings, DELETION_LOG_RETENTION_DAYS
from . import database, email_policy, storage
from .models import (
    User, Subscription, CreditTopup, UsageLedger, MagicLinkToken,
    SignupAttribution, ApiKey, UploadPostProfile, UserVideo, ClipExpiryWarning,
    Project, AccountDeletion, OAuthCode, OAuthRefreshToken, AutopilotRun, AutopilotSettings,
    LifecycleEmail, CancellationFeedback, OnboardingSurvey, LoginCode, EvidenceEvent,
    AffiliateReferral,
)

# Every table that holds rows belonging to a user, child-first (clip_expiry_
# warnings points at user_videos as well as at users).
#
# These are all declared ON DELETE CASCADE, so in theory deleting the user row
# is enough. We delete them by hand anyway: the schema is bootstrapped with
# ``create_all``, which never ALTERs an existing table, so a constraint added
# after a table first appeared in production exists in the models and not in
# the database. Trusting the cascade would mean the difference shows up as a
# foreign-key violation the first time a real user tries to leave.
USER_OWNED_TABLES = (
    ClipExpiryWarning, UserVideo, Project, UsageLedger, CreditTopup,
    Subscription, OAuthRefreshToken, ApiKey, SignupAttribution, UploadPostProfile, OAuthCode,
    AutopilotRun, AutopilotSettings, LifecycleEmail, CancellationFeedback,
    OnboardingSurvey, LoginCode, EvidenceEvent, AffiliateReferral,
)

# The optional "why are you leaving" answer, as a closed list. It was a free
# text box first, and that was wrong: whatever the user types lands in a record
# that deliberately outlives their account, so a single "my name is X, please
# confirm" turns the one row meant to hold no readable identity into retained
# personal data. A fixed vocabulary cannot do that, and twenty deletions a month
# are far more legible counted than read.
DELETION_REASONS = (
    "too_expensive", "not_using_it", "clip_quality", "missing_feature",
    "found_alternative", "privacy", "other",
)

router = APIRouter()

# Job dirs on the API's own disk belong to app.py, which cannot be imported from
# here (the dependency runs the other way). It registers a purge callback at
# startup instead; when it hasn't, local files simply age out on their usual
# one-hour cleanup.
_local_purge = None


def register_local_purge(fn):
    """Let app.py hand us a ``(user_id) -> int`` local-file purge."""
    global _local_purge
    _local_purge = fn


def _now():
    return datetime.now(timezone.utc)


def email_fingerprint(email: str) -> str:
    """The only trace of an address that outlives the account: its mailbox's."""
    return hashlib.sha256(email_policy.mailbox_email(email).encode()).hexdigest()


def email_fingerprints(email: str) -> list:
    """Every fingerprint an erased account of this mailbox may have left: the
    one above or, erased before accounts were named after their mailbox, the
    one of the spelling it had."""
    mailbox = email_policy.mailbox_email(email)
    names = {mailbox, email_policy.normalize_email(email)}
    if mailbox.endswith("@gmail.com"):
        names.add(mailbox[:-len("gmail.com")] + "googlemail.com")
    return [hashlib.sha256(name.encode()).hexdigest() for name in sorted(names)]


async def free_plan_denial_for_signup(session, email: str) -> Optional[str]:
    """``User.free_plan_denied`` value for a brand-new account, or None.

    An address whose account was erased in the last FREE_REDO_BLOCK_DAYS
    comes back without the free allowance: the ledger is keyed by user id, so
    a new row would otherwise start the month with a fresh 20 minutes. Paid
    plans and top-ups work as for anyone. Matched on the fingerprints an
    erasure stores, so it needs no new personal data.
    """
    from .config import FREE_REDO_BLOCK_DAYS
    if not email or FREE_REDO_BLOCK_DAYS <= 0:
        return None
    since = _now() - timedelta(days=FREE_REDO_BLOCK_DAYS)
    hit = (await session.execute(
        select(AccountDeletion.id).where(
            AccountDeletion.email_sha256.in_(email_fingerprints(email)),
            AccountDeletion.deleted_at >= since,
        ).limit(1)
    )).scalar_one_or_none()
    return "recreated_after_deletion" if hit is not None else None


async def _session_user(request: Request):
    """The signed-in user, refusing API-key auth.

    Same reasoning as key management in cloud/api_keys.py: a leaked ``osk_``
    token must not be able to destroy the account it was issued from.
    """
    from . import api_keys
    from .auth import get_current_user_required

    auth = request.headers.get("Authorization", "")
    if api_keys.looks_like_key(auth[7:].strip()) or api_keys.looks_like_key(
            request.headers.get("X-API-Key", "")):
        raise HTTPException(status_code=403, detail=(
            "API keys cannot delete an account. Sign in to the dashboard."))
    return await get_current_user_required(request)


# --------------------------------------------------------------------------- #
# The steps
# --------------------------------------------------------------------------- #
async def _cancel_subscriptions(user_id) -> Optional[str]:
    """Cancel every Stripe subscription on the account, immediately.

    Returns the plan that was live (for the deletion record), or None. Raises
    on a Stripe error so the caller can abort before anything is erased — see
    rule 1 in the module docstring.
    """
    import stripe

    async with database.session() as session:
        rows = list((await session.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )).scalars())

    live = [r for r in rows if r.status not in ("canceled", "incomplete_expired")]
    plan = _plan_of(rows)
    for row in live:
        try:
            # cancel(), not cancel_at_period_end: the user is leaving now, and
            # billing them again for a service whose data we just erased would
            # be indefensible. Unused time is refunded as it always is.
            await asyncio.to_thread(lambda sid=row.stripe_subscription_id:
                                    stripe.Subscription.cancel(sid))
        except stripe.InvalidRequestError as e:
            # Stripe says this subscription is gone or already cancelled. Our
            # row can be stale — a cancellation made in the portal whose webhook
            # never landed leaves it reading "active" forever. Treating that as
            # a hard error would trap the user: the one account that cannot be
            # deleted is the one Stripe already stopped billing.
            print(f"ℹ️  Subscription {row.stripe_subscription_id} already gone at Stripe: {e}")

    # Our table keeps one row per user, but a customer can hold two live
    # subscriptions at Stripe (a second checkout before the first webhook
    # landed). The one without a row would keep charging a deleted account,
    # so Stripe's own list is the authority here.
    async with database.session() as session:
        user = await session.get(User, user_id)
        customer_id = user.stripe_customer_id if user else None
    if customer_id:
        done = {r.stripe_subscription_id for r in live}
        listed = await asyncio.to_thread(lambda: stripe.Subscription.list(
            customer=customer_id, status="all", limit=100))
        for sub in listed.auto_paging_iter():
            if sub["id"] in done or sub["status"] in ("canceled", "incomplete_expired"):
                continue
            try:
                await asyncio.to_thread(lambda sid=sub["id"]: stripe.Subscription.cancel(sid))
            except stripe.InvalidRequestError as e:
                print(f"ℹ️  Subscription {sub['id']} already gone at Stripe: {e}")
    return plan


# Waits between attempts at deleting the Upload-Post profile (seconds).
PROFILE_DELETE_RETRY_DELAYS = (1.0, 3.0)


async def _delete_upload_post_profile(user_id):
    """Remove the user's white-label profile (and its connected socials) at
    Upload-Post. Deleting it also kills every connect link minted for it.

    It does not stop the erasure: failing it over a third-party 500 would be
    worse. But a profile left there keeps the person's socials connected to
    the managed account after they are gone, so it is tried a few times and,
    if it still stands, the admin is told its name (opaque, no personal data)
    to delete it by hand: once the rows are erased nothing else knows it.
    """
    import httpx
    from . import alerts
    from .social_profiles import API_BASE, _auth_headers

    if not settings.managed_upload_post_key:
        return
    async with database.session() as session:
        prof = await session.get(UploadPostProfile, user_id)
        if prof is None:
            return
        username = prof.profile_username

    outcome = "not tried"
    for attempt, delay in enumerate((0.0,) + tuple(PROFILE_DELETE_RETRY_DELAYS)):
        if delay:
            await asyncio.sleep(delay)
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.request(
                    "DELETE", f"{API_BASE}/uploadposts/users",
                    headers={**_auth_headers(), "Content-Type": "application/json"},
                    json={"username": username},
                )
            if resp.status_code in (200, 204, 404):
                return
            outcome = f"HTTP {resp.status_code}"
        except Exception as e:
            outcome = type(e).__name__
        print(f"⚠️  Upload-Post profile delete attempt {attempt + 1} failed for {username}: {outcome}")

    try:
        await alerts.send_admin_alert(
            "⚠️ Erased account left its Upload-Post profile behind",
            f"{alerts.user_ref(user_id)} was erased, but deleting Upload-Post profile "
            f"{username} failed ({outcome}). Its socials are still connected to the "
            "managed account: delete the profile by hand (DELETE /api/uploadposts/users).")
    except Exception as e:
        print(f"⚠️  Could not alert about the leftover profile {username}: {type(e).__name__}")


async def _erase_rows(user_id, email, stripe_customer_id, plan, r2_deleted, reason) -> bool:
    """Swap the account for its erasure record, in one transaction.

    All-or-nothing on purpose: a half-erased account is worse than an un-erased
    one, because the user is told they are gone while some of their rows are
    not. Magic-link tokens are keyed by email rather than user id, so they need
    their own statement on top of [USER_OWNED_TABLES]; so do evidence events,
    which carry the email next to the user id.

    Returns whether this call is the one that removed the account. Two requests
    can race here — a double-click, or two tabs — and everything before this
    point is idempotent, but the erasure record is not: writing it from the
    loser would leave two rows for one deletion, possibly disagreeing about the
    reason. Postgres serialises the two DELETEs, so the loser sees rowcount 0
    and writes nothing.
    """
    async with database.session() as session:
        async with session.begin():
            for model in USER_OWNED_TABLES:
                await session.execute(
                    delete(model).where(model.user_id == user_id))
            await session.execute(
                delete(MagicLinkToken).where(MagicLinkToken.email == email))
            # Evidence rows also carry the address; catch any without a user_id.
            await session.execute(
                delete(EvidenceEvent).where(EvidenceEvent.email == email))
            result = await session.execute(delete(User).where(User.id == user_id))
            if result.rowcount == 0:
                return False
            session.add(AccountDeletion(
                former_user_id=str(user_id),
                email_sha256=email_fingerprint(email),
                stripe_customer_id=stripe_customer_id,
                plan_at_deletion=plan,
                r2_objects_deleted=r2_deleted,
                reason=reason,
            ))
    return True


# --------------------------------------------------------------------------- #
# Endpoint
# --------------------------------------------------------------------------- #
class DeleteAccountRequest(BaseModel):
    # Typing the address is the confirmation step. Sessions last 30 days and
    # there is no password to re-enter, so this is the strongest thing we can
    # ask for without mailing a second token to a user who is leaving anyway.
    confirm_email: str
    reason: Optional[str] = None   # one of DELETION_REASONS, or ignored


@router.delete("/api/account")
async def delete_account(payload: DeleteAccountRequest, request: Request):
    user = await _session_user(request)

    if email_policy.mailbox_email(payload.confirm_email) != \
            email_policy.mailbox_email(user.email):
        raise HTTPException(status_code=400, detail=(
            "That doesn't match the email on this account."))

    # Anything not in the closed list is dropped rather than rejected: a
    # mismatched client must not be able to fail a deletion over a label.
    reason = payload.reason if payload.reason in DELETION_REASONS else None
    return await erase_account(user.id, reason=reason)


def _plan_of(rows) -> Optional[str]:
    """The plan for the deletion record: the live subscription's, else the last one's."""
    live = [r for r in rows if r.status not in ("canceled", "incomplete_expired")]
    return live[0].plan if live else (rows[0].plan if rows else None)


async def erase_account(user_id, reason=None, *, cancel_stripe=True, notify_user=True):
    """Erase one account: the steps of ``DELETE /api/account`` past its gate.

    ``cancel_stripe=False`` and ``notify_user=False`` are for the support
    back-office (cloud/support_ops.py), which handles Stripe itself and never
    mails the customer from there; it refuses an account with a live
    subscription row before calling this.
    """
    async with database.session() as session:
        row = await session.get(User, user_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Account not found.")
        email, stripe_customer_id = row.email, row.stripe_customer_id
        # A reserved ledger row means metered work is in flight. Erasing now
        # would pull the output from under a job still writing it, and the
        # reservation would never settle. Minutes are refunded on failure, so
        # waiting costs the user nothing.
        #
        # This covers everything that costs minutes, which is everything long
        # enough to matter. A free action (burning captions on an untranslated
        # clip) writes no ledger row and so is not covered: worst case it fails
        # on a missing file, in a tab whose session is about to end anyway.
        in_flight = (await session.execute(
            select(func.count(UsageLedger.id)).where(
                UsageLedger.user_id == user_id, UsageLedger.status == "reserved")
        )).scalar_one()
        sub_rows = list((await session.execute(
            select(Subscription).where(Subscription.user_id == user_id)
        )).scalars())
    if in_flight:
        raise HTTPException(status_code=409, detail=(
            "A video is still processing. Wait for it to finish, then delete "
            "your account."))

    if cancel_stripe:
        try:
            plan = await _cancel_subscriptions(user_id)
        except Exception as e:
            print(f"⚠️  Account deletion aborted, Stripe cancel failed for {user_id}: {e}")
            raise HTTPException(status_code=502, detail=(
                "We couldn't cancel your subscription, so nothing was deleted. "
                "Please try again, or email info@openshorts.app."))
    else:
        plan = _plan_of(sub_rows)

    # Storage before the third party: if the bucket refuses, the only thing that
    # has changed so far is the cancelled subscription, and the error below can
    # say so truthfully.
    r2_deleted = None
    if settings.r2_configured:
        try:
            r2_deleted = await asyncio.to_thread(
                storage.delete_prefix, storage.user_prefix(user_id))
        except Exception as e:
            print(f"⚠️  Account deletion aborted, R2 purge failed for {user_id}: {e}")
            raise HTTPException(status_code=502, detail=(
                "We couldn't reach the storage that holds your clips, so your "
                "account was not deleted. Your subscription has already been "
                "cancelled. Please try again, or email info@openshorts.app."))

    if _local_purge is not None:
        try:
            # rmtree over gigabytes of video: off the event loop, or every other
            # request on the process waits for this user's disk to clear.
            await asyncio.to_thread(_local_purge, user_id)
        except Exception as e:
            print(f"⚠️  Local job purge failed for {user_id}: {e}")

    await _delete_upload_post_profile(user_id)

    try:
        erased = await _erase_rows(
            user_id, email, stripe_customer_id, plan, r2_deleted, reason)
    except Exception as e:
        # The content is already gone; only the account row survived. Say that
        # rather than a bare 500 — the user needs to know a retry is safe and
        # that the account they can still sign into is now empty.
        print(f"⚠️  Account row delete failed for {user_id} after purge: {e}")
        raise HTTPException(status_code=500, detail=(
            "Your clips were deleted but we couldn't close the account itself. "
            "Please try again, or email info@openshorts.app."))
    # ``email`` was read before the delete on purpose: from here on the address
    # exists nowhere in our systems, and the goodbye email still has to go out.

    if not erased:
        # A concurrent request got there first and has already sent the email.
        return {"deleted": True, "r2_objects_deleted": r2_deleted}

    print(f"🗑️  Account erased: {user_id} (plan={plan}, r2_objects={r2_deleted})")

    # Everything below is after-the-fact and must never fail the deletion.
    from . import owner_cache
    owner_cache.forget_user(user_id)
    try:
        # OpenPanel only ever received the account uuid, never the address (see
        # cloud/analytics.py), and it expires those identifiers on its own
        # 13-month schedule — so this event adds no identity, it just makes the
        # one churn signal we cannot otherwise see countable.
        from . import analytics
        analytics.track("AccountDeleted", user_id=user_id, plan=plan)
    except Exception:
        pass
    if notify_user:
        try:
            from .emails import send_account_deleted_email
            await send_account_deleted_email(email)
        except Exception as e:
            print(f"⚠️  Goodbye email failed: {e}")
    try:
        from .alerts import notify
        await notify(f"🗑️ Account deleted (plan: {plan or 'free'})")
    except Exception:
        pass

    return {"deleted": True, "r2_objects_deleted": r2_deleted}


# --------------------------------------------------------------------------- #
# Retention
# --------------------------------------------------------------------------- #
async def purge_stale_deletion_records():
    """Drop erasure records past their own retention window.

    The log exists to answer a complaint; once claims are time-barred it is
    just a hashed address we have no reason to hold. Called from the video
    retention sweeper.
    """
    cutoff = _now() - timedelta(days=DELETION_LOG_RETENTION_DAYS)
    async with database.session() as session:
        async with session.begin():
            await session.execute(
                delete(AccountDeletion).where(AccountDeletion.deleted_at < cutoff))


# --------------------------------------------------------------------------- #
# Brand Kit (per-user vocabulary, censored words, default caption style)
# --------------------------------------------------------------------------- #
BRAND_KIT_MAX_VOCAB = 30
BRAND_KIT_MAX_VOCAB_LEN = 60
BRAND_KIT_MAX_CENSORED = 50
BRAND_KIT_MAX_CENSORED_LEN = 40
BRAND_KIT_MAX_STYLE_LEN = 40


def parse_brand_kit(raw: Optional[str]) -> dict:
    """Parse ``User.brand_kit_json`` safely; returns ``{}`` when unset or invalid."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out = {}
    if isinstance(parsed.get("vocabulary"), list):
        out["vocabulary"] = [str(w).strip() for w in parsed["vocabulary"] if isinstance(w, str) and w.strip()]
    if isinstance(parsed.get("censored_words"), list):
        out["censored_words"] = [str(w).strip() for w in parsed["censored_words"] if isinstance(w, str) and w.strip()]
    if isinstance(parsed.get("default_caption_style"), str) and parsed["default_caption_style"].strip():
        out["default_caption_style"] = parsed["default_caption_style"].strip()
    return out


def _validate_word_list(value, field_name: str, max_items: int, max_len: int) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise HTTPException(status_code=422, detail=f"{field_name} must be a list of strings.")
    cleaned = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            raise HTTPException(status_code=422, detail=f"Every entry in {field_name} must be a string.")
        w = item.strip()
        if not w:
            continue
        if len(w) > max_len:
            raise HTTPException(
                status_code=422,
                detail=f"Each entry in {field_name} must be at most {max_len} characters.",
            )
        key = w.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(w)
    if len(cleaned) > max_items:
        raise HTTPException(
            status_code=422,
            detail=f"{field_name} may contain at most {max_items} entries.",
        )
    return cleaned


def validate_brand_kit(payload: dict) -> dict:
    """Validate and normalize a Brand Kit payload (raises 422 on invalid input)."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Brand kit payload must be a JSON object.")
    # Accept either flat fields or wrapped under {"brand_kit": {...}}.
    src = payload["brand_kit"] if isinstance(payload.get("brand_kit"), dict) else payload
    vocab = _validate_word_list(
        src.get("vocabulary"), "vocabulary", BRAND_KIT_MAX_VOCAB, BRAND_KIT_MAX_VOCAB_LEN
    )
    censored = _validate_word_list(
        src.get("censored_words"), "censored_words", BRAND_KIT_MAX_CENSORED, BRAND_KIT_MAX_CENSORED_LEN
    )
    raw_style = src.get("default_caption_style")
    if raw_style is None:
        style = None
    elif isinstance(raw_style, str):
        style = raw_style.strip() or None
        if style and len(style) > BRAND_KIT_MAX_STYLE_LEN:
            raise HTTPException(
                status_code=422,
                detail=f"default_caption_style must be at most {BRAND_KIT_MAX_STYLE_LEN} characters.",
            )
    else:
        raise HTTPException(status_code=422, detail="default_caption_style must be a string.")
    out = {
        "vocabulary": vocab,
        "censored_words": censored,
    }
    if style is not None:
        out["default_caption_style"] = style
    return out


def _censor_replacement(match: re.Match) -> str:
    word = match.group(0)
    if len(word) <= 1:
        return "*"
    return word[0] + "*" * (len(word) - 1)


def mask_censored_text(text: str, censored_words: list[str]) -> str:
    """Mask ``censored_words`` in ``text`` (case-insensitive whole-word matches)."""
    if not text or not censored_words:
        return text
    result = text
    for raw in censored_words:
        w = (raw or "").strip()
        if not w:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(w)}(?!\w)", re.IGNORECASE)
        result = pattern.sub(_censor_replacement, result)
    return result


def normalize_vocabulary_text(text: str, vocabulary: list[str]) -> str:
    """Apply preferred casing from ``vocabulary`` to case-insensitive matches."""
    if not text or not vocabulary:
        return text
    result = text
    for raw in vocabulary:
        term = (raw or "").strip()
        if not term:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        result = pattern.sub(lambda _m, t=term: t, result)
    return result


def apply_brand_kit_to_transcript(transcript: Optional[dict], brand_kit: Optional[dict]) -> Optional[dict]:
    """Return a copy of ``transcript`` with ``brand_kit`` vocabulary and censoring applied."""
    if not transcript or not isinstance(transcript, dict) or not brand_kit:
        return transcript
    vocab = [w for w in (brand_kit.get("vocabulary") or []) if isinstance(w, str) and w.strip()]
    censored = [w for w in (brand_kit.get("censored_words") or []) if isinstance(w, str) and w.strip()]
    if not vocab and not censored:
        return transcript

    def _transform(s: str) -> str:
        out = normalize_vocabulary_text(s, vocab) if vocab else s
        out = mask_censored_text(out, censored) if censored else out
        return out

    new_segments = []
    for seg in transcript.get("segments", []):
        seg_copy = dict(seg)
        if isinstance(seg_copy.get("text"), str):
            seg_copy["text"] = _transform(seg_copy["text"])
        if isinstance(seg_copy.get("words"), list):
            new_words = []
            for w in seg_copy["words"]:
                w_copy = dict(w)
                if isinstance(w_copy.get("word"), str):
                    w_copy["word"] = _transform(w_copy["word"])
                new_words.append(w_copy)
            seg_copy["words"] = new_words
        new_segments.append(seg_copy)

    out = dict(transcript)
    out["segments"] = new_segments
    if isinstance(out.get("text"), str):
        out["text"] = _transform(out["text"])
    return out


def _brand_kit_response(kit: dict) -> dict:
    return {
        "brand_kit": kit,
        "vocabulary": kit.get("vocabulary", []),
        "censored_words": kit.get("censored_words", []),
        "default_caption_style": kit.get("default_caption_style"),
    }


@router.get("/api/account/brand-kit")
async def get_brand_kit(request: Request):
    from .auth import get_current_user_required
    user = await get_current_user_required(request)
    async with database.session() as session:
        row = await session.get(User, user.id)
    kit = parse_brand_kit(getattr(row, "brand_kit_json", None) if row else None)
    return _brand_kit_response(kit)


@router.put("/api/account/brand-kit")
async def update_brand_kit(request: Request):
    from .auth import get_current_user_required, forget_current_user
    user = await get_current_user_required(request)
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid JSON body.")
    kit = validate_brand_kit(payload)
    serialized = json.dumps(kit, ensure_ascii=False)
    async with database.session() as session:
        async with session.begin():
            row = await session.get(User, user.id)
            if row is None:
                raise HTTPException(status_code=404, detail="Account not found.")
            row.brand_kit_json = serialized
    forget_current_user(user.id)
    return {"ok": True, **_brand_kit_response(kit)}
