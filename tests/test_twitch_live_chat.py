import asyncio
from contextlib import aclosing
import json

import httpx
import pytest

import twitch_live_chat as chat


_TOKEN = "test_broadcaster_token"
_USER = "771"


def _welcome(ident):
    return {"metadata": {"message_type": "session_welcome"}, "payload": {"session": {
        "id": ident, "keepalive_timeout_seconds": 10,
    }}}


def _message(ident, *, author="112", other_channel=None):
    return {"metadata": {"message_type": "notification", "subscription_type": "channel.chat.message",
                         "message_timestamp": "2026-12-03T10:00:43.079853768Z"},
            "payload": {"event": {"broadcaster_user_id": _USER, "chatter_user_id": author,
                                  "message_id": ident, "message_type": "text", "message": {"text": "Pog"},
                                  "source_broadcaster_user_id": other_channel}}}


class _Socket:
    def __init__(self, *messages):
        self.messages = iter(messages)
        self.closed = False

    async def recv(self):
        message = next(self.messages, None)
        if message is None:
            raise OSError("Simulated connection loss")
        return json.dumps(message)

    async def close(self):
        self.closed = True


def _helix(monkeypatch, *, scopes=None, live=True):
    subscriptions = []

    def respond(request):
        if request.url.host == "id.twitch.tv":
            assert request.headers["Authorization"] == "OAuth " + _TOKEN
            return httpx.Response(200, json={"client_id": "registeredapp", "user_id": _USER, "login": "cliptester",
                                             "expires_in": 900, "scopes": ["user:read:chat"] if scopes is None else scopes})
        assert request.headers["Authorization"] == "Bearer " + _TOKEN
        assert request.headers["Client-Id"] == "registeredapp"
        if request.method == "GET":
            assert request.url.params["user_id"] == _USER
            return httpx.Response(200, json={"data": [{"user_id": _USER, "type": "live"}] if live else []})
        subscriptions.append(json.loads(request.content))
        return httpx.Response(202, json={"data": []})

    client = httpx.AsyncClient
    monkeypatch.setattr(chat.httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    return subscriptions


def test_eventsub_reconnects_and_deduplicates_in_the_broadcasters_channel(monkeypatch):
    subscriptions = _helix(monkeypatch)
    reconnect_url = "wss://eventsub.wss.twitch.tv/ws?reconnect=fixture"
    first = _Socket(_welcome("original"), _message("first"), {"metadata": {"message_type": "session_reconnect"},
                    "payload": {"session": {"reconnect_url": reconnect_url}}})
    handoff = _Socket(_welcome("migrated"), _message("first"), _message("other-room", other_channel="77"),
                      _message("broadcaster", author=_USER), _message("second"))
    resumed = _Socket(_welcome("resumed"), _message("second"), _message("third"))
    endpoints = iter([(chat._EVENTSUB, first), (reconnect_url, handoff), (chat._EVENTSUB, resumed)])

    async def connect(url, **options):
        expected, socket = next(endpoints)
        assert url == expected and options["ping_interval"] is None
        if socket is handoff:
            assert not first.closed
        return socket

    monkeypatch.setattr(chat, "connect", connect)

    async def check():
        async with aclosing(chat.events(_TOKEN)) as events:
            assert await anext(events) == chat.Connection("connected", "cliptester")
            assert (await anext(events)).id == "first"
            assert (await anext(events)).id == "second"
            assert await anext(events) == chat.Connection("reconnecting")
            assert await anext(events) == chat.Connection("connected", "cliptester")
            assert (await anext(events)).id == "third"

    asyncio.run(check())
    assert all(socket.closed for socket in (first, handoff, resumed))
    assert subscriptions == [{"type": "channel.chat.message", "version": "1",
                              "condition": {"broadcaster_user_id": _USER, "user_id": _USER},
                              "transport": {"method": "websocket", "session_id": ident}}
                             for ident in ("original", "resumed")]


@pytest.mark.parametrize(("scopes", "live", "detail"), [([], True, "user:read:chat"), (None, False, "offline")])
def test_session_requires_read_permission_and_a_live_broadcaster(monkeypatch, scopes, live, detail):
    subscriptions = _helix(monkeypatch, scopes=scopes, live=live)

    async def check():
        async with aclosing(chat.events(_TOKEN)) as events:
            with pytest.raises(chat.TwitchChatError, match=detail):
                await anext(events)

    asyncio.run(check())
    assert not subscriptions


def test_eventsub_only_uses_twitch_reconnect_addresses():
    with pytest.raises(ValueError):
        chat._reconnect_url("wss://example.invalid/ws")
