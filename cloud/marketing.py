"""Opting out of the emails we send that are commercial communications.

Most messages OpenShorts sends are service notices: a sign-in link, "your
clips are ready", "your free clips are deleted tomorrow", "your account has been
deleted". ``send_out_of_minutes_email`` and the lifecycle emails
(cloud/lifecycle.py) are not — they sell a plan, which makes them a
comunicación comercial under LSSI art. 21. Art. 21.2 permits them to an
existing customer for a similar product, but only if *every single message*
offers a simple, free way to refuse: ``emails.send_commercial_email`` adds the
footer link and the ``List-Unsubscribe`` header, and skips opted-out accounts.

The link has to work with no session (the reader is in their mail client, not
the app) and must never expire, so it carries an HMAC of the user id keyed on
the app's JWT secret. That token proves nothing except "the holder was sent an
email addressed to this account", and the only thing it can do is set the flag
— it cannot read anything, and it cannot re-subscribe anyone.
"""
import hashlib
import hmac
import html as _html
import uuid
from urllib.parse import urlencode

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from sqlalchemy import update

from . import database
from .config import settings
from .models import User

router = APIRouter(prefix="/api/marketing", tags=["marketing"])


def unsubscribe_token(user_id) -> str:
    return hmac.new(settings.jwt_secret.encode(), f"unsub:{user_id}".encode(),
                    hashlib.sha256).hexdigest()[:32]


def unsubscribe_url(user_id) -> str:
    """The absolute link that goes in the email body and the header.

    Empty when PUBLIC_API_URL is unset, and ``emails.py`` then falls back to a
    plain "reply to this email" line rather than printing a broken link.
    """
    base = settings.public_api_url
    if not base or not settings.jwt_secret:
        return ""
    return (f"{base}/api/marketing/unsubscribe"
            f"?u={user_id}&t={unsubscribe_token(user_id)}")


async def is_opted_out(user_id) -> bool:
    """True when this account has refused commercial email."""
    from sqlalchemy import select
    async with database.session() as s:
        value = (await s.execute(
            select(User.marketing_opt_out).where(User.id == user_id)
        )).scalar_one_or_none()
    return bool(value)


_PAGE = """<!doctype html><meta charset="utf-8">
<title>%(title)s</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:34rem;margin:12vh auto;
padding:0 1.5rem;color:#111}h1{font-size:1.35rem}a{color:#111}</style>
<h1>%(title)s</h1><p>%(body)s</p>"""


def _page(title, body, status=200):
    return HTMLResponse(_PAGE % {"title": title, "body": body}, status_code=status)


_BAD_LINK = ("That link didn't work",
             "We couldn't verify this unsubscribe link. Email "
             "<a href='mailto:info@openshorts.app'>info@openshorts.app</a> "
             "and we'll do it by hand.")


def _check_link(u: str, t: str):
    """None when ``u``/``t`` are a valid unsubscribe pair, else the error page."""
    if not u or not t or not settings.jwt_secret:
        return _page("That link didn't work",
                     "The unsubscribe link is incomplete. Email "
                     "<a href='mailto:info@openshorts.app'>info@openshorts.app</a> "
                     "and we'll do it by hand.", status=400)
    # compare_digest raises TypeError on non-ASCII text: compare bytes.
    if not hmac.compare_digest(t.encode("utf-8", "replace"),
                               unsubscribe_token(u).encode()):
        return _page(*_BAD_LINK, status=400)
    try:
        uuid.UUID(u)
    except ValueError:
        # Signed by us, so this cannot happen for a link we sent; still a 400,
        # never a database error.
        return _page(*_BAD_LINK, status=400)
    return None


async def _opt_out(u: str, t: str):
    bad = _check_link(u, t)
    if bad is not None:
        return bad
    try:
        async with database.session() as s:
            async with s.begin():
                # No row (the account is already gone) is fine: there is
                # nothing left to mail.
                await s.execute(update(User).where(User.id == u)
                                .values(marketing_opt_out=True))
    except Exception as e:
        # The refusal was NOT recorded: say so, and keep the link usable.
        print(f"⚠️  Unsubscribe not recorded for user {str(u).replace('-', '')[:8]}: "
              f"{type(e).__name__}: {e}")
        return _page("Please try again",
                     "We couldn't record that just now. Please open the link again "
                     "in a few minutes, or email "
                     "<a href='mailto:info@openshorts.app'>info@openshorts.app</a> "
                     "and we'll do it by hand.", status=503)
    return _page("You're unsubscribed",
                 "We won't send you upgrade emails again. You will still get "
                 "the messages the service itself needs to send you — your "
                 "sign-in link, and a warning before clips are deleted. You can "
                 "delete your account entirely from Account → Delete account.")


@router.get("/unsubscribe", response_class=HTMLResponse)
async def unsubscribe_get(u: str = "", t: str = ""):
    """The link in the email body. A GET changes nothing (E-17): mail
    scanners and link previews fetch it on their own, so it shows a button
    that POSTs the same signed link."""
    bad = _check_link(u, t)
    if bad is not None:
        return bad
    action = "?" + urlencode({"u": u, "t": t})
    return HTMLResponse(_PAGE % {
        "title": "Unsubscribe from upgrade emails",
        "body": ("You will stop getting upgrade and tips emails. Messages the "
                 "service itself needs to send you (your sign-in link, a "
                 "warning before clips are deleted) still arrive.</p>"
                 f'<form method="post" action="{_html.escape(action, quote=True)}">'
                 '<button type="submit" style="font:inherit;padding:10px 18px;'
                 'border-radius:8px;border:0;background:#111;color:#fff;cursor:pointer">'
                 "Unsubscribe</button></form><p>"),
    })


@router.post("/unsubscribe", response_class=HTMLResponse)
async def unsubscribe_post(u: str = "", t: str = ""):
    """RFC 8058 one-click. Gmail and Outlook POST this URL from their own
    "Unsubscribe" button, without ever showing the user our page; the button
    of the GET page posts here too."""
    return await _opt_out(u, t)
