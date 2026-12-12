"""Publishing a clip through the user's own Postiz (self-hosted only).

Postiz (github.com/gitroomhq/postiz-app, AGPL) is an open-source social media
scheduler: a self-hoster may already run one, with their channels connected
there, and would rather post through it than through an Upload-Post account.
OpenShorts talks to it only over its public HTTP API (no Postiz code is used):

* ``GET  {base}/public/v1/integrations``: the connected channels;
* ``POST {base}/public/v1/upload``: the clip, multipart ``file``, answered with
  a media record whose ``id`` and ``path`` a post carries;
* ``POST {base}/public/v1/posts``: one post for the chosen channels, ``type``
  ``now``, ``schedule`` (at ``date``) or ``draft`` (left in Postiz to finish).

The API key goes in ``Authorization`` as is. ``base`` is ``POSTIZ_URL`` (a
self-hosted instance's backend, usually ``https://<host>/api``), or Postiz
Cloud's ``https://api.postiz.com`` when empty. Both are operator settings
(environment or the desktop app's server providers), never request input.

Postiz checks each platform's settings unless the post is a draft. The ones a
short video needs are filled here (``SETTINGS``); a channel whose settings need
a choice OpenShorts does not make (a Pinterest board, a subreddit, a Discord
channel...) can only be sent as a draft and finished in Postiz.
"""
import html
import os
from datetime import datetime, timezone
from typing import Iterable, List, Optional

import httpx

DEFAULT_BASE = "https://api.postiz.com"
MODES = ("now", "schedule", "draft")
MAX_CHANNELS = 20
_TEXT_CHARS = 5000
_ERROR_CHARS = 300


class PostizError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def configured() -> bool:
    return bool(os.environ.get("POSTIZ_API_KEY", "").strip())


def base_url() -> str:
    base = (os.environ.get("POSTIZ_URL") or "").strip().rstrip("/") or DEFAULT_BASE
    if base.endswith("/public/v1"):
        base = base[: -len("/public/v1")]
    return base


def _headers() -> dict:
    key = os.environ.get("POSTIZ_API_KEY", "").strip()
    if not key:
        raise PostizError("Postiz is not set up: add its API key under server providers.", 400)
    return {"Authorization": key}


def _youtube(title, public):
    return {"title": title[:100], "type": "public" if public else "private",
            "selfDeclaredMadeForKids": "no"}


def _tiktok(title, public):
    return {"title": title[:2200], "privacy_level": "PUBLIC_TO_EVERYONE" if public else "SELF_ONLY",
            "duet": False, "stitch": False, "comment": True, "autoAddMusic": "no",
            "brand_content_toggle": False, "brand_organic_toggle": False,
            "content_posting_method": "DIRECT_POST"}


def _instagram(title, public):
    return {"post_type": "post"}


def _x(title, public):
    return {"who_can_reply_post": "everyone"}


def _none(title, public):
    return {}


# Channel kind (Postiz's provider identifier) -> its settings for a short video.
SETTINGS = {
    "youtube": _youtube,
    "tiktok": _tiktok, "tiktok-business": _tiktok,
    "instagram": _instagram, "instagram-standalone": _instagram,
    "x": _x,
    "facebook": _none, "linkedin": _none, "linkedin-page": _none, "threads": _none,
    "mastodon": _none, "bluesky": _none, "telegram": _none, "nostr": _none,
}


def _message(response) -> str:
    """The readable part of a Postiz error answer, short."""
    try:
        body = response.json()
    except ValueError:
        body = None
    text = ""
    if isinstance(body, dict):
        for key in ("msg", "message", "error"):
            value = body.get(key)
            if isinstance(value, list):
                value = "; ".join(str(v) for v in value[:5])
            if isinstance(value, dict):
                value = value.get("error") or value.get("msg") or ""
            if value:
                text = str(value)
                break
        if body.get("provider") and text:
            text = f"{body.get('name') or body['provider']}: {text}"
    if not text:
        text = (response.text or "").strip() or f"HTTP {response.status_code}"
    return " ".join(text.split())[:_ERROR_CHARS]


def _check(response, doing):
    if response.status_code in (200, 201):
        return response.json()
    status = 400 if response.status_code in (400, 401, 403, 404, 422) else 502
    if response.status_code in (401, 403):
        raise PostizError(f"Postiz refused the API key while {doing}: {_message(response)}", status)
    raise PostizError(f"Postiz could not finish {doing}: {_message(response)}", status)


# Postiz channel kind -> the platform a campaign names it by.
PLATFORM_OF = {"tiktok": "tiktok", "tiktok-business": "tiktok", "instagram": "instagram",
               "instagram-standalone": "instagram", "youtube": "youtube", "facebook": "facebook"}


def channels(client: Optional[httpx.Client] = None) -> List[dict]:
    """The channels connected in Postiz, with whether OpenShorts can post to
    them directly (``direct``) or only as a draft."""
    own = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        try:
            response = client.get(f"{base_url()}/public/v1/integrations", headers=_headers())
        except httpx.HTTPError as exc:
            raise PostizError(f"Could not reach Postiz at {base_url()} ({type(exc).__name__}).") from exc
        data = _check(response, "listing channels")
    finally:
        if own:
            client.close()
    out = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        kind = str(item.get("identifier") or "")
        out.append({"id": item["id"], "name": str(item.get("name") or kind)[:80], "kind": kind,
                    "profile": str(item.get("profile") or "")[:80],
                    "disabled": bool(item.get("disabled")), "direct": kind in SETTINGS})
    return out


def html_text(text: str) -> str:
    """Plain text as the HTML Postiz keeps a post in: one paragraph a line."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n")[:_TEXT_CHARS].split("\n")
    return "".join(f"<p>{html.escape(line, quote=False)}</p>" for line in lines)


def post_body(chosen: Iterable[dict], media: dict, text: str, title: str, mode: str,
              when: Optional[datetime], public: bool = True) -> dict:
    """The ``POST /public/v1/posts`` body for one clip on ``chosen`` channels."""
    if mode not in MODES:
        raise PostizError("Choose publish now, schedule or draft.", 400)
    if mode == "schedule" and when is None:
        raise PostizError("Choose a date and time to schedule the post.", 400)
    moment = (when or datetime.now(timezone.utc)).astimezone(timezone.utc)
    content = html_text(text)
    plain_title = " ".join((title or "").split()) or " ".join((text or "").split())[:100] or "Short"
    posts = []
    for channel in chosen:
        build = SETTINGS.get(channel["kind"])
        if build is None and mode != "draft":
            raise PostizError(f"{channel['name']} needs settings only Postiz can set: send it as a draft "
                              "and finish it in Postiz.", 400)
        settings = {"__type": channel["kind"], **(build(plain_title, public) if build else {})}
        posts.append({"integration": {"id": channel["id"]},
                      "value": [{"content": content, "image": [{"id": media["id"], "path": media["path"]}]}],
                      "settings": settings})
    if not posts:
        raise PostizError("Choose at least one Postiz channel.", 400)
    return {"type": mode, "shortLink": False, "date": moment.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "tags": [], "posts": posts}


def upload(client: httpx.Client, file_path: str, filename: str) -> dict:
    try:
        with open(file_path, "rb") as f:
            response = client.post(f"{base_url()}/public/v1/upload", headers=_headers(),
                                   files={"file": (filename, f, "video/mp4")})
    except httpx.HTTPError as exc:
        raise PostizError(f"Could not upload the clip to Postiz ({type(exc).__name__}).") from exc
    media = _check(response, "uploading the clip")
    if not isinstance(media, dict) or not media.get("id") or not media.get("path"):
        raise PostizError("Postiz answered the upload without a media id.")
    return {"id": str(media["id"]), "path": str(media["path"])}


def publish(file_path: str, filename: str, channel_ids: List[str], text: str, title: str,
            mode: str, when: Optional[datetime] = None, public: bool = True,
            client: Optional[httpx.Client] = None, platforms: Optional[Iterable[str]] = None) -> dict:
    """Upload the clip and post it. Blocking (the upload is the whole file):
    call it from a worker thread. ``channel_ids`` are checked against the
    channels Postiz lists, never trusted as given. ``platforms``: the only
    platforms the clip may go to (a campaign's list), checked before upload."""
    if not channel_ids:
        raise PostizError("Choose at least one Postiz channel.", 400)
    if len(channel_ids) > MAX_CHANNELS:
        raise PostizError(f"Choose at most {MAX_CHANNELS} channels.", 400)
    if mode == "schedule" and (when is None or when <= datetime.now(timezone.utc)):
        raise PostizError("Pick a time in the future to schedule the post.", 400)
    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(600.0, connect=20.0))
    try:
        known = {c["id"]: c for c in channels(client)}
        chosen = []
        for ident in dict.fromkeys(channel_ids):
            channel = known.get(ident)
            if channel is None:
                raise PostizError("A chosen channel is no longer connected in Postiz: reload the list.", 400)
            if channel["disabled"]:
                raise PostizError(f"{channel['name']} is disabled in Postiz.", 400)
            if platforms is not None and PLATFORM_OF.get(channel["kind"]) not in set(platforms):
                raise PostizError(f"This campaign is not for {channel['name']} ({channel['kind'] or 'unknown'}). "
                                  f"It allows {', '.join(platforms)}.", 409)
            chosen.append(channel)
        # Settings are checked before the upload, so a refusal costs no upload.
        post_body(chosen, {"id": "-", "path": "-"}, text, title, mode, when, public)
        media = upload(client, file_path, filename)
        body = post_body(chosen, media, text, title, mode, when, public)
        try:
            response = client.post(f"{base_url()}/public/v1/posts", headers=_headers(), json=body)
        except httpx.HTTPError as exc:
            raise PostizError(f"Could not reach Postiz to create the post ({type(exc).__name__}).") from exc
        created = _check(response, "creating the post")
    finally:
        if own:
            client.close()
    ids = [str(item.get("postId")) for item in created if isinstance(item, dict) and item.get("postId")] \
        if isinstance(created, list) else []
    return {"mode": mode, "channels": [c["name"] for c in chosen], "post_ids": ids}
