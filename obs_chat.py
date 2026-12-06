"""Turn independent Twitch chat reactions into local OBS review drafts."""

import asyncio
from contextlib import aclosing, suppress
from dataclasses import dataclass
import json
import math
import os
import re
from statistics import median
import time

from fastapi import WebSocketDisconnect

from chat_hype import NON_REACTION, REACTIONS
from obs_replay_control import BridgeBusy, ObsUnavailable, ReplayBridge
import twitch_live_chat


DEFAULT_DELAY = 8
MAX_DELAY = 20
WARMUP = 30
_WINDOW = 6
_HISTORY = 60
_COOLDOWN = 45
_CLIP_REQUEST = re.compile(r"^(?:(?:please|pls|someone|somebody|mods?) +)?clip (?:it|that|this)"
                           r"(?: +(?:please|pls|chat))?[ .!?,]*$", re.I)
_TWITCH_REACTION = re.compile(r"\b(?:lulw?|omegalul|pog(?:champ|gers|u)?|monkaw?|no shot|what a play)\b", re.I)


def configured_token():
    return os.environ.get("TWITCH_CHAT_USER_TOKEN", "").strip()


@dataclass(frozen=True)
class Spike:
    sent_at: float
    chatters: int
    clip_requests: int
    baseline: float

    def evidence(self):
        return {"chatters": self.chatters, "clip_requests": self.clip_requests, "baseline": self.baseline}


def _surge(activity, history, minimum):
    typical = median(history)
    spread = median(abs(count - typical) for count in history)
    return activity >= minimum and activity >= 2 * max(1, typical) and activity - typical >= max(minimum - 1, 3 * spread)


class ChatSpikes:
    def __init__(self, started):
        self.started = started
        self.seconds = {}

    def add(self, message, now, wall):
        if not -2 <= wall - message.sent_at <= 8:
            return
        text = " ".join(message.text.casefold().split())
        if NON_REACTION.search(text):
            return
        requested = bool(_CLIP_REQUEST.fullmatch(text))
        if not (requested or _TWITCH_REACTION.search(text) or any(pattern.search(text) for pattern in REACTIONS.values())):
            return
        bucket = self.seconds.setdefault(int(now), {})
        previous = bucket.get(message.author)
        request_at = message.sent_at if requested else math.inf
        if previous is None and len(bucket) < 600:
            bucket[message.author] = (message.sent_at, request_at)
        elif previous is not None:
            bucket[message.author] = (min(previous[0], message.sent_at), min(previous[1], request_at))

    def _window(self, start, seconds=_WINDOW):
        viewers = {}
        for second in range(start, start + seconds):
            for author, (stamp, request_at) in self.seconds.get(second, {}).items():
                previous = viewers.get(author)
                viewers[author] = ((min(previous[0], stamp), min(previous[1], request_at))
                                   if previous else (stamp, request_at))
        return viewers

    def find(self, now):
        start = int(now) - _WINDOW + 1
        for second in tuple(self.seconds):
            if second < start - _HISTORY:
                del self.seconds[second]
        if now < self.started + WARMUP:
            return None
        current = self._window(start)
        if len(current) < 3:
            return None
        history = []
        request_history = []
        for prior in range(start - _WINDOW, max(math.ceil(self.started), start - _HISTORY) - 1, -_WINDOW):
            viewers = self._window(prior)
            history.append(len(viewers))
            request_history.append(sum(requested != math.inf for _, requested in viewers.values()))
        requests = [requested for _, requested in current.values() if requested != math.inf]
        if _surge(len(requests), request_history, 3):
            return Spike(min(requests), len(current), len(requests), median(history))
        if _surge(len(current), history, 5):
            # Anchor to a compact group of reactions. A change in chat cadence
            # often crosses the volume threshold without a shared moment.
            compact = max((self._window(second, 3) for second in range(start, start + _WINDOW - 2)), key=len)
            if len(compact) >= max(5, math.ceil(0.6 * len(current))):
                return Spike(min(stamp for stamp, _ in compact.values()), len(current), len(requests), median(history))
        return None


async def _capture(socket, bridge, events, delay, stopping):
    receive = asyncio.create_task(socket.receive())
    incoming = asyncio.create_task(anext(events))
    detector = None
    channel = ""
    ready = False
    last_mark = -math.inf
    next_check = 0
    try:
        while not stopping():
            now = time.monotonic()
            if now >= next_check:
                next_check = now + 0.25
                if state := bridge.poll():
                    await socket.send_json({"type": "marker", "state": state})
                if detector is not None and now >= detector.started + WARMUP:
                    if not ready:
                        await socket.send_json({"type": "connection", "state": "listening", "channel": channel})
                        ready = True
                    if bridge.request is None and now - last_mark >= _COOLDOWN and (spike := detector.find(now)):
                        age = max(0, time.time() - spike.sent_at + delay)
                        if age <= 32:
                            last_mark = now
                            bridge.mark(age, spike.evidence())
                            await socket.send_json({"type": "marker", "state": "sent"})
            done, _ = await asyncio.wait((receive, incoming), timeout=max(0, next_check - time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if receive in done:
                if receive.result()["type"] == "websocket.disconnect":
                    return
                raise twitch_live_chat.TwitchChatError("The chat marker connection received an unexpected message.")
            if incoming in done:
                item = incoming.result()
                if isinstance(item, twitch_live_chat.Connection):
                    ready = False
                    if item.state == "connected":
                        channel = item.channel
                        detector = ChatSpikes(time.monotonic())
                        await socket.send_json({"type": "connection", "state": "calibrating", "channel": channel,
                                                "seconds": WARMUP})
                    else:
                        detector = None
                        await socket.send_json({"type": "connection", "state": "reconnecting", "channel": channel})
                elif detector is not None:
                    detector.add(item, time.monotonic(), time.time())
                incoming = asyncio.create_task(anext(events))
        raise twitch_live_chat.TwitchChatError("OpenShorts is restarting. Arm chat markers again when it is ready.")
    finally:
        for task in (receive, incoming):
            task.cancel()
        await asyncio.gather(receive, incoming, return_exceptions=True)


async def _settings(socket):
    packet = await asyncio.wait_for(socket.receive(), timeout=10)
    if packet["type"] == "websocket.disconnect":
        raise WebSocketDisconnect
    raw = packet.get("text")
    data = json.loads(raw) if isinstance(raw, str) and len(raw) <= 2048 else None
    if not isinstance(data, dict):
        raise ValueError("Invalid chat marker settings")
    delay = data.get("delay", DEFAULT_DELAY)
    token = data.get("token", "")
    if type(delay) not in (float, int) or not 0 <= delay <= MAX_DELAY or not isinstance(token, str):
        raise ValueError("Invalid chat marker settings")
    token = token.strip() or configured_token()
    if not re.fullmatch(r"[A-Za-z0-9._~-]{12,512}", token):
        raise twitch_live_chat.TwitchChatError("Enter a Twitch broadcaster user access token with the user:read:chat scope.")
    return token, delay


async def listen(socket, directory, stopping):
    bridge = ReplayBridge(directory, "chat")
    detail = ""
    try:
        token, delay = await _settings(socket)
        with bridge.lease():
            if not await bridge.connect():
                raise twitch_live_chat.TwitchChatError("Load the updated OpenShorts script in OBS and start Replay Buffer in this folder.")
            async with aclosing(twitch_live_chat.events(token)) as events:
                await _capture(socket, bridge, events, delay, stopping)
    except twitch_live_chat.TwitchChatError as error:
        detail = str(error)
    except BridgeBusy:
        detail = "Twitch chat markers are already listening in another tab."
    except ObsUnavailable:
        detail = "OBS Replay Buffer stopped responding. Start it and arm chat markers again."
    except (TimeoutError, ValueError):
        detail = "Enter a valid Twitch access token and a delay from 0 to 20 seconds."
    except StopAsyncIteration:
        detail = "Twitch chat disconnected. Arm chat markers again."
    except OSError:
        detail = "Could not access the OBS replay folder. Check its permissions and arm chat markers again."
    except WebSocketDisconnect:
        pass
    finally:
        with suppress(RuntimeError, WebSocketDisconnect):
            if detail:
                await socket.send_json({"type": "error", "detail": detail})
            await socket.close()
