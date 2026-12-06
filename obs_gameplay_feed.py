"""Read-only access to small OBS source frames and the selected audio meter."""

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import json
import socket
import struct
import time

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from gameplay_signals import FRAME_SIZE


WIDTH, HEIGHT = FRAME_SIZE
DEFAULT_PORT = 4455
_METER_EVENTS = 1 << 16


class ObsFeedError(Exception):
    pass


class ObsRequestError(ObsFeedError):
    def __init__(self, request_type, code):
        super().__init__(f"OBS could not complete {request_type} (code {code}). Check the selected sources.")
        self.code = code


def _object(value):
    return value if isinstance(value, dict) else {}


def _message(raw):
    value = _object(json.loads(raw))
    return value.get("op"), _object(value.get("d"))


def _digest(value):
    return base64.b64encode(hashlib.sha256(value.encode()).digest()).decode("ascii")


class ObsFeed:
    def __init__(self, connection, meter):
        self.connection = connection
        self.meter = meter
        self.disconnected = ""
        self.request_id = 0
        self.response = None

    async def identify(self, password):
        operation, hello = _message(await asyncio.wait_for(self.connection.recv(), 3))
        if operation != 0 or type(hello.get("rpcVersion")) is not int or hello["rpcVersion"] < 1:
            raise ObsFeedError("Connect to the OBS Studio WebSocket 5 server.")
        details = {"rpcVersion": 1, "eventSubscriptions": _METER_EVENTS if self.meter is not None else 0}
        authentication = _object(hello.get("authentication"))
        if authentication:
            if not password:
                raise ObsFeedError("Enter the password shown in OBS WebSocket Server Settings.")
            salt, challenge = authentication.get("salt"), authentication.get("challenge")
            if not isinstance(salt, str) or not isinstance(challenge, str):
                raise ObsFeedError("OBS WebSocket authentication could not start.")
            details["authentication"] = _digest(_digest(password + salt) + challenge)
        await self.connection.send(json.dumps({"op": 1, "d": details}))
        try:
            operation, _ = _message(await asyncio.wait_for(self.connection.recv(), 3))
        except ConnectionClosed as error:
            if error.rcvd and error.rcvd.code == 4009:
                raise ObsFeedError("OBS rejected the WebSocket password.") from None
            raise
        if operation != 2:
            raise ObsFeedError("OBS did not accept the WebSocket connection.")

    async def read(self):
        detail = "OBS WebSocket disconnected. Start gameplay markers again after reconnecting OBS."
        try:
            async for raw in self.connection:
                received = time.monotonic()
                operation, data = _message(raw)
                if (operation == 7 and data.get("requestId") == str(self.request_id)
                        and self.response is not None and not self.response.done()):
                    self.response.set_result(data)
                elif operation == 5 and data.get("eventType") == "InputVolumeMeters" and self.meter is not None:
                    self.meter(_object(data.get("eventData")).get("inputs"), received)
        except ConnectionClosed:
            pass
        except (TypeError, ValueError):
            detail = "OBS sent an unreadable WebSocket message. Reconnect to the OBS Studio server."
        finally:
            self.disconnected = detail
            if self.response is not None and not self.response.done():
                self.response.set_result(None)

    async def request(self, request_type, fields=None):
        if self.disconnected:
            raise ObsFeedError(self.disconnected)
        self.request_id += 1
        self.response = asyncio.get_running_loop().create_future()
        payload = {"requestType": request_type, "requestId": str(self.request_id), "requestData": fields or {}}
        try:
            await self.connection.send(json.dumps({"op": 6, "d": payload}))
            result = await asyncio.wait_for(self.response, 1.7)
        finally:
            self.response = None
        if result is None:
            raise ObsFeedError(self.disconnected)
        status = _object(result.get("requestStatus"))
        if status.get("result") is not True:
            code = status.get("code")
            raise ObsRequestError(request_type, code if type(code) is int else "unknown")
        return _object(result.get("responseData"))

    async def program_source(self):
        scene = await self.request("GetCurrentProgramScene")
        name = scene.get("sceneName") or scene.get("currentProgramSceneName")
        if not isinstance(name, str) or not name:
            raise ObsFeedError("Switch OBS to a Program scene or enter the name of your gameplay source.")
        return name

    async def is_active(self, source):
        data = await self.request("GetSourceActive", {"sourceName": source})
        return data.get("videoActive") is True

    async def screenshot(self, source):
        # Keeping the frame small and lossless preserves the HUD colors used
        # by the detector and limits the data sent over the local socket.
        data = await self.request("GetSourceScreenshot", {"sourceName": source, "imageFormat": "png",
                                                          "imageWidth": WIDTH, "imageHeight": HEIGHT})
        return data.get("imageData")


@asynccontextmanager
async def open_feed(port, password, meter):
    # Passing an already connected loopback socket also prevents the WebSocket
    # client from following an HTTP redirect away from the local OBS server.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as transport:
        transport.setblocking(False)
        await asyncio.wait_for(asyncio.get_running_loop().sock_connect(transport, ("127.0.0.1", port)), 3)
        async with connect(f"ws://127.0.0.1:{port}", sock=transport, proxy=None, open_timeout=3,
                           close_timeout=0.5, max_size=512 * 1024, max_queue=16) as connection:
            feed = ObsFeed(connection, meter)
            await feed.identify(password)
            reader = asyncio.create_task(feed.read())
            try:
                yield feed
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)


def decode_frame(value):
    """Decode only a bounded 16:9 PNG at the detector's working size."""
    import cv2
    import numpy as np

    prefix = "data:image/png;base64,"
    if not isinstance(value, str) or not value.startswith(prefix) or not 50 < len(value) <= 480000:
        raise ObsFeedError("OBS did not return a small PNG frame for the gameplay source.")
    try:
        raw = base64.b64decode(value[len(prefix):], validate=True)
    except ValueError:
        raise ObsFeedError("OBS sent an unreadable gameplay frame.") from None
    if len(raw) < 24 or raw[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ObsFeedError("OBS sent an unreadable gameplay frame.")
    width, height = struct.unpack(">II", raw[16:24])
    if not (160 <= width <= WIDTH and 90 <= height <= HEIGHT and abs(width * 9 - height * 16) <= 16):
        raise ObsFeedError("Choose an uncropped 16:9 gameplay source in OBS.")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ObsFeedError("OBS sent an unreadable gameplay frame.")
    return frame if (width, height) == (WIDTH, HEIGHT) else cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
