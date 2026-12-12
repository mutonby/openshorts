"""Read the authorized broadcaster's live chat through Twitch EventSub."""

import asyncio
from collections import OrderedDict
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
import json
import re
import time
from urllib.parse import urlsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from twitch_signals import HELIX


_VALIDATE = "https://id.twitch.tv/oauth2/validate"
_EVENTSUB_HOST = "eventsub.wss.twitch.tv"
_EVENTSUB = f"wss://{_EVENTSUB_HOST}/ws"
_CHAT_TYPE = "channel.chat.message"
_KNOWN_BOTS = {"nightbot", "moobot", "streamelements", "streamlabs", "fossabot", "sery_bot"}


class TwitchChatError(Exception):
    """An actionable condition that requires the creator to re-arm chat capture."""


@dataclass(frozen=True)
class ChatMessage:
    id: str
    author: str
    sent_at: float
    text: str


@dataclass(frozen=True)
class Connection:
    state: str
    channel: str = ""


def _object(value):
    return value if isinstance(value, dict) else {}


def _chat_message(metadata, event, user_id):
    author = event.get("chatter_user_id")
    login = event.get("chatter_user_login")
    message_id = event.get("message_id")
    text = _object(event.get("message")).get("text")
    if (event.get("broadcaster_user_id") != user_id or event.get("source_broadcaster_user_id") not in (None, user_id)
            or event.get("message_type") != "text" or not isinstance(author, str) or not author.isdecimal()
            or len(author) > 32 or author == user_id or (isinstance(login, str) and login.lower() in _KNOWN_BOTS)
            or not isinstance(message_id, str) or not 1 <= len(message_id) <= 100
            or not isinstance(text, str) or not text.strip()):
        return None
    badges = event.get("badges")
    if isinstance(badges, list) and any(_object(badge).get("set_id") == "bot" for badge in badges):
        return None
    timestamp = metadata.get("message_timestamp")
    try:
        sent = datetime.fromisoformat(timestamp.replace("Z", "+00:00")) if isinstance(timestamp, str) else None
        if sent and sent.tzinfo is not None:
            return ChatMessage(message_id, author, sent.timestamp(), text[:500])
    except (ValueError, OverflowError):
        return None
    return None


@dataclass(frozen=True)
class _Identity:
    client_id: str
    user_id: str
    login: str
    expires_in: int


async def _validate(http, token):
    response = await http.get(_VALIDATE, headers={"Authorization": f"OAuth {token}"})
    if response.status_code == 401:
        raise TwitchChatError("Twitch rejected this access token. Sign in again and use a fresh user token.")
    response.raise_for_status()
    info = _object(response.json())
    scopes = info.get("scopes")
    fields = [info.get(name) for name in ("client_id", "user_id", "login")]
    expires = info.get("expires_in")
    if (not isinstance(scopes, list) or "user:read:chat" not in scopes or not all(isinstance(item, str) for item in fields)
            or not re.fullmatch(r"[a-zA-Z0-9]{1,128}", fields[0]) or not re.fullmatch(r"[0-9]{1,32}", fields[1])
            or not re.fullmatch(r"[a-zA-Z0-9_]{1,30}", fields[2]) or type(expires) is not int or expires <= 0):
        raise TwitchChatError("Use an active Twitch user access token for the broadcaster with the user:read:chat scope.")
    return _Identity(*fields, expires)


def _headers(token, user):
    return {"Authorization": f"Bearer {token}", "Client-Id": user.client_id}


def _authorized(response):
    if response.status_code in (401, 403):
        raise TwitchChatError("Twitch removed chat access. Authorize a fresh broadcaster token and arm chat again.")
    response.raise_for_status()


async def _check_live(http, token, user):
    response = await http.get(f"{HELIX}/streams", headers=_headers(token, user), params={"user_id": user.user_id})
    _authorized(response)
    streams = _object(response.json()).get("data")
    if not isinstance(streams, list):
        raise ValueError("Invalid Twitch stream response")
    if not any(_object(entry).get("type") == "live" and entry.get("user_id") == user.user_id for entry in streams):
        raise TwitchChatError("Twitch reports that this account is offline. Start your broadcast before arming chat markers.")


async def _subscribe(http, token, user, session):
    response = await http.post(f"{HELIX}/eventsub/subscriptions", headers=_headers(token, user), json={
        "type": _CHAT_TYPE, "version": "1",
        "condition": {"broadcaster_user_id": user.user_id, "user_id": user.user_id},
        "transport": {"method": "websocket", "session_id": session},
    })
    _authorized(response)


async def _receive(socket, timeout):
    data = _object(json.loads(await asyncio.wait_for(socket.recv(), timeout=timeout)))
    return _object(data.get("metadata")), _object(data.get("payload"))


def _reconnect_url(value):
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("Twitch omitted its EventSub reconnect address")
    url = urlsplit(value)
    if (url.scheme != "wss" or url.netloc not in (_EVENTSUB_HOST, f"{_EVENTSUB_HOST}:443")
            or url.fragment):
        raise ValueError("Unexpected Twitch EventSub reconnect address")
    return value


async def _open_session(url):
    # Twitch requires clients to answer server pings and send no pings of their own.
    socket = await connect(url, ping_interval=None, open_timeout=6, close_timeout=1, max_size=64 * 1024)
    try:
        meta, payload = await _receive(socket, 6)
        session = _object(payload.get("session"))
        ident, silence = session.get("id"), session.get("keepalive_timeout_seconds")
        if (meta.get("message_type") != "session_welcome" or not isinstance(ident, str) or not ident
                or type(silence) is not int or not 1 <= silence <= 120):
            raise ValueError("Invalid Twitch EventSub welcome")
        return socket, ident, silence
    except BaseException:
        await socket.close()
        raise


def _next_validation(identity):
    return time.monotonic() + min(3500, identity.expires_in)


async def _session(http, token):
    user = await _validate(http, token)
    next_validate = _next_validation(user)
    await _check_live(http, token, user)
    next_live = time.monotonic() + 30
    socket, ident, silence = await _open_session(_EVENTSUB)
    try:
        await _subscribe(http, token, user, ident)
        yield Connection("connected", user.login)
        receive_by = time.monotonic() + silence + 2
        while True:
            now = time.monotonic()
            if now >= next_validate:
                verified = await _validate(http, token)
                if (verified.client_id, verified.user_id) != (user.client_id, user.user_id):
                    raise TwitchChatError("The authorized Twitch account changed. Arm chat markers again.")
                next_validate = _next_validation(verified)
            if now >= next_live:
                await _check_live(http, token, user)
                next_live = time.monotonic() + 30
            timeout = min(receive_by, next_live, next_validate) - time.monotonic()
            try:
                meta, payload = await _receive(socket, max(0.01, timeout))
            except TimeoutError:
                if time.monotonic() >= receive_by:
                    raise
                continue

            receive_by = time.monotonic() + silence + 2
            kind = meta.get("message_type")
            if kind == "session_reconnect":
                url = _reconnect_url(_object(payload.get("session")).get("reconnect_url"))
                previous = socket
                socket, _, silence = await _open_session(url)
                await previous.close()
                receive_by = time.monotonic() + silence + 2
            elif kind == "revocation":
                raise TwitchChatError("Twitch revoked the chat subscription. Authorize chat access and arm it again.")
            elif kind == "notification" and meta.get("subscription_type") == _CHAT_TYPE:
                if message := _chat_message(meta, _object(payload.get("event")), user.user_id):
                    yield message
    finally:
        await socket.close()


async def events(token):
    """Yield connection changes and deduplicated chat across EventSub sessions."""
    seen = OrderedDict()
    retries = 0
    async with httpx.AsyncClient(timeout=6) as http:
        while True:
            connected = None
            try:
                async with aclosing(_session(http, token)) as subscription:
                    async for item in subscription:
                        if isinstance(item, Connection):
                            connected = time.monotonic()
                        else:
                            if item.id in seen:
                                continue
                            seen[item.id] = None
                            if len(seen) > 8192:
                                seen.popitem(last=False)
                        yield item
            except (OSError, TimeoutError, ValueError, httpx.HTTPError, WebSocketException):
                if connected is not None and time.monotonic() - connected >= 30:
                    retries = 0
                if retries >= 5:
                    raise TwitchChatError("Twitch chat could not reconnect. Check the connection and arm chat markers again.") from None
                yield Connection("reconnecting")
                await asyncio.sleep(2 ** retries)
                retries += 1
