"""Find GTA VI events in an armed, local OBS Replay Buffer session."""

import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
import json
import math
from statistics import median
import time

from fastapi import WebSocketDisconnect
from websockets.exceptions import WebSocketException

import gameplay_signals as vision
from obs_gameplay_feed import DEFAULT_PORT, ObsFeedError, ObsRequestError, decode_frame, open_feed
from obs_replay_control import BridgeBusy, ObsUnavailable, ReplayBridge


_COOLDOWN = 25
_INTERVAL = 1 / vision._FPS


class CapturePace:
    """Read OBS's frame counters and leave render time for the common output."""

    def __init__(self):
        self.interval = _INTERVAL
        self.previous = None

    def observe(self, stats):
        total, skipped = stats.get("renderTotalFrames"), stats.get("renderSkippedFrames")
        if type(total) is not int or type(skipped) is not int:
            return
        previous = self.previous
        self.previous = total, skipped
        if previous is None or total - previous[0] < 20 or skipped < previous[1]:
            return
        fraction = (skipped - previous[1]) / (total - previous[0])
        if fraction >= 0.06:
            self.interval = min(0.375, self.interval + 0.0625)
        elif fraction < 0.02:
            self.interval = max(_INTERVAL, self.interval - 0.03125)


@dataclass(frozen=True)
class GameEvent:
    name: str
    time: float


class GtaLiveDetector:
    def __init__(self, pursuits):
        self.pursuits = pursuits
        self.frames = deque(maxlen=vision._FPS * 5 + 1)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.last_frame = None
        self.clear_frames = 0
        self.defeat_frames = 0
        self.defeat_started = 0
        # A defeat screen already visible when a source appears is historical.
        self.defeat_latched = True

    def frame(self, frame, stamp):
        if self.last_frame is not None and stamp - self.last_frame > 0.8:
            self.reset()
        self.last_frame = stamp

        if vision._defeat_frame(frame):
            self.clear_frames = 0
            if self.defeat_frames == 0:
                self.defeat_started = stamp
            self.defeat_frames += 1
            if self.defeat_frames >= 3 and stamp - self.defeat_started >= 0.69 and not self.defeat_latched:
                self.defeat_latched = True
                self.frames.clear()
                return GameEvent("defeat", self.defeat_started)
        else:
            self.defeat_frames = 0
            self.clear_frames += 1
            if self.clear_frames >= vision._FPS:
                self.defeat_latched = False

        if self.pursuits:
            self.frames.append((stamp, vision.pursuit_frame(frame)))
            index = len(self.frames) - 2 * vision._FPS - 1
            if index >= vision._FPS:
                samples = [sample for _, sample in self.frames]
                if vision.pursuit_flash(samples, index, live=True) is not None:
                    return GameEvent("pursuit_impact", self.frames[index][0])
        return None


class GameAudioMeter:
    def __init__(self, source):
        self.source = source
        self.samples = deque(maxlen=180)

    def observe(self, inputs, stamp):
        if not isinstance(inputs, list):
            return
        data = next((item for item in inputs if isinstance(item, dict) and item.get("inputName") == self.source), {})
        channels = data.get("inputLevelsMul")
        if not isinstance(channels, list):
            return
        peaks = [row[1] for row in channels if isinstance(row, list) and len(row) >= 2
                 and type(row[1]) in (int, float) and 0 <= row[1] <= 16]
        if peaks:
            self.samples.append((stamp, 20 * math.log10(max(1e-6, max(peaks)))))

    def connected(self, now):
        return bool(self.samples and now - self.samples[-1][0] < 1.5)

    def rise(self, event_time):
        prior = [db for stamp, db in self.samples if event_time - 3.0 <= stamp < event_time - 0.70]
        peak = max((db for stamp, db in self.samples if abs(stamp - event_time) <= 0.65), default=-120)
        if len(prior) < 8 or peak < -39:
            return 0.0
        rise = peak - median(prior)
        return round(rise, 1) if rise >= 6 else 0.0


@dataclass(frozen=True)
class Settings:
    port: int
    password: str
    source: str
    audio_source: str


async def _settings(socket):
    packet = await asyncio.wait_for(socket.receive(), timeout=10)
    if packet["type"] == "websocket.disconnect":
        raise WebSocketDisconnect
    raw = packet.get("text")
    data = json.loads(raw) if isinstance(raw, str) and len(raw) <= 2048 else None
    if not isinstance(data, dict):
        raise ValueError("Invalid OBS settings")
    port = data.get("port", DEFAULT_PORT)
    password, source, audio = (data.get(key, "") for key in ("password", "source", "audio_source"))
    if (type(port) is not int or not 1 <= port <= 65535 or not all(isinstance(v, str) for v in (password, source, audio))
            or len(password) > 256 or len(source) > 200 or len(audio) > 200):
        raise ValueError("Invalid OBS settings")
    return Settings(port, password, source.strip(), audio.strip())


async def _watch(socket, directory, settings, stopping):
    bridge = ReplayBridge(directory, "gameplay")
    with bridge.lease():
        if not await bridge.connect():
            raise ObsFeedError("Load the updated OpenShorts script and start OBS Replay Buffer in the replay folder shown here.")

        audio = GameAudioMeter(settings.audio_source) if settings.audio_source else None
        detector = GtaLiveDetector(pursuits=audio is not None)
        async with open_feed(settings.port, settings.password, audio.observe if audio is not None else None) as feed:
            if audio is not None:
                try:
                    await feed.request("GetInputMute", {"inputName": settings.audio_source})
                except ObsRequestError as error:
                    if error.code in (600, 602, 604):
                        raise ObsFeedError("Enter the exact gameplay audio input name shown in the OBS Audio Mixer.") from None
                    raise
            await _sample(socket, settings.source, feed, bridge, detector, audio, stopping)
    raise ObsFeedError("OpenShorts is restarting. Arm gameplay markers again when it is ready.")


async def _sample(socket, configured_source, feed, bridge, detector, audio, stopping):
    previous_source = ""
    previous_status = None
    last_mark = -math.inf
    pace = CapturePace()
    next_stats = 0
    while not stopping():
        began = time.monotonic()
        if state := bridge.poll():
            await socket.send_json({"type": "marker", "state": state})
        if began >= next_stats:
            pace.observe(await feed.request("GetStats"))
            next_stats = began + 2
        source = configured_source or await feed.program_source()
        try:
            active = not configured_source or await feed.is_active(source)
            capture_started = time.monotonic()
            screenshot = await feed.screenshot(source) if active else None
        except ObsRequestError as error:
            if error.code in (600, 602, 604):
                raise ObsFeedError("Enter the exact gameplay source name shown in OBS or use the Program scene.") from None
            raise
        stamp = time.monotonic()
        fresh = active and stamp - capture_started <= 0.65
        if not fresh or source != previous_source:
            detector.reset()
            if audio is not None:
                audio.samples.clear()
        phase = "watching" if fresh else "delayed" if active else "inactive"
        audio_state = "off" if audio is None else "connected" if audio.connected(stamp) else "waiting"
        limited = pace.interval > _INTERVAL
        status = (phase, source, audio_state, limited)
        if status != previous_status:
            previous_status = status
            await socket.send_json({"type": "connection", "state": phase, "source": source,
                                    "audio": audio_state, "limited": limited})
        previous_source = source

        if fresh:
            event = await asyncio.to_thread(lambda: detector.frame(decode_frame(screenshot), stamp))
            if event is not None and bridge.request is None and stamp - last_mark >= _COOLDOWN:
                rise = audio.rise(event.time) if event.name == "pursuit_impact" and audio is not None else 0.0
                age = time.monotonic() - event.time
                if 0 <= age <= 6 and (event.name == "defeat" or rise):
                    last_mark = stamp
                    bridge.mark(age, {"event": event.name, "audio_rise_db": rise})
                    await socket.send_json({"type": "marker", "state": "sent", "event": event.name})
        await asyncio.sleep(max(0, began + pace.interval - time.monotonic()))


async def listen(socket, directory, stopping):
    detail = ""
    try:
        settings = await _settings(socket)
        monitor = asyncio.create_task(_watch(socket, directory, settings, stopping))
        disconnect = asyncio.create_task(socket.receive())
        try:
            done, _ = await asyncio.wait((monitor, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                if disconnect.result()["type"] != "websocket.disconnect":
                    detail = "Stop gameplay markers before changing the OBS connection settings."
            else:
                monitor.result()
        finally:
            for task in (disconnect, monitor):
                task.cancel()
            await asyncio.gather(disconnect, monitor, return_exceptions=True)
    except ObsFeedError as error:
        detail = str(error)
    except BridgeBusy:
        detail = "Gameplay markers are already armed in another tab."
    except ObsUnavailable:
        detail = "OBS Replay Buffer stopped responding. Start it and arm gameplay markers again."
    except (OSError, TimeoutError, WebSocketException):
        detail = "Could not read from OBS. Check the local WebSocket port and that OBS is running."
    except (TypeError, ValueError):
        detail = "Enter a valid OBS WebSocket port and source names."
    except WebSocketDisconnect:
        pass
    finally:
        with suppress(RuntimeError, WebSocketDisconnect):
            if detail:
                await socket.send_json({"type": "error", "detail": detail})
            await socket.close()
