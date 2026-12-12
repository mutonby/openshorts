"""Offline OBS voice markers. Audio is used for recognition in memory."""

import asyncio
from contextlib import suppress
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import time

from fastapi import WebSocketDisconnect

from obs_replay_control import BridgeBusy, ObsUnavailable, ReplayBridge


PHRASE = "open shorts save replay"
_GRAMMAR = [PHRASE, "open shorts play replay", "open shorts show replay", "open shorts skip replay",
            "open shorts save the clip", "close shorts save replay", "[unk]"]
SAMPLE_RATE = 16000
PACKET_BYTES = 3200
_COOLDOWN = 8


def model_path(output_dir):
    return Path(os.environ.get("OPENSHORTS_OBS_VOICE_MODEL") or Path(output_dir, ".obs-voice-model")).resolve()


def available(output_dir):
    return importlib.util.find_spec("vosk") is not None and (model_path(output_dir) / "am" / "final.mdl").is_file()


@lru_cache(maxsize=1)
def _model(path):
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    try:
        return Model(str(path))
    except Exception as exc:
        raise RuntimeError("Could not load the local Vosk model") from exc


class CommandDetector:
    def __init__(self, path):
        from vosk import KaldiRecognizer

        model = _model(path)
        try:
            self.recognizer = KaldiRecognizer(model, SAMPLE_RATE, json.dumps(_GRAMMAR))
        except Exception as exc:
            raise RuntimeError("Could not start the local Vosk recognizer") from exc
        self.recognizer.SetWords(True)
        self.samples = 0

    def feed(self, pcm):
        """Return the age of a finished command on the microphone sample clock."""
        self.samples += len(pcm) // 2
        try:
            finished = self.recognizer.AcceptWaveform(pcm)
        except Exception as exc:
            raise RuntimeError("Could not read microphone audio") from exc
        if not finished:
            return None
        result = json.loads(self.recognizer.Result())
        words = result.get("result", [])
        if (result.get("text") != PHRASE or len(words) != len(PHRASE.split())
                or any(word.get("conf", 0) < 0.78 for word in words)):
            return None
        age = self.samples / SAMPLE_RATE - words[-1]["end"]
        return max(0, age) if -0.2 <= age <= 3 else None


async def _send_error(socket, detail):
    await socket.send_json({"type": "error", "detail": detail})


async def listen(socket, output_dir, directory, stopping):
    """Handle one local microphone, resending the short OBS lease while audio arrives."""
    bridge = ReplayBridge(directory, "voice")
    try:
        if not available(output_dir):
            await _send_error(socket, "The local voice model is unavailable.")
            return
        with bridge.lease():
            detector = await asyncio.to_thread(CommandDetector, model_path(output_dir))
            if not await bridge.connect():
                await _send_error(socket, "Open the updated OpenShorts script in OBS and start Replay Buffer in this replay folder.")
                return
            await socket.send_json({"type": "ready"})
            next_check = time.monotonic()
            last_mark = -_COOLDOWN
            while not stopping():
                message = await asyncio.wait_for(socket.receive(), timeout=12)
                if message["type"] == "websocket.disconnect":
                    return
                audio = message.get("bytes")
                if audio is None or len(audio) != PACKET_BYTES:
                    await _send_error(socket, "The microphone sent audio in an unsupported format.")
                    return
                now = time.monotonic()
                if now >= next_check:
                    next_check = now + 0.25
                    if state := bridge.poll():
                        await socket.send_json({"type": "marker", "state": state})

                age = await asyncio.to_thread(detector.feed, audio)
                if age is not None and bridge.request is None and now - last_mark >= _COOLDOWN:
                    last_mark = now
                    bridge.mark(age + time.monotonic() - now)
                    await socket.send_json({"type": "marker", "state": "sent"})
        await _send_error(socket, "OpenShorts is restarting. Reconnect the microphone when it is ready.")
    except BridgeBusy:
        await _send_error(socket, "Voice markers are already listening in another tab.")
    except ObsUnavailable:
        await _send_error(socket, "OBS Replay Buffer stopped responding. Start it and reconnect the microphone.")
    except TimeoutError:
        await _send_error(socket, "Microphone audio stopped. Reconnect it to keep marking replays.")
    except WebSocketDisconnect:
        pass
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"OBS voice marker stopped ({type(exc).__name__}).", flush=True)
        await _send_error(socket, "Could not run the local voice recognizer. Check the installed model and reconnect.")
    finally:
        with suppress(RuntimeError, WebSocketDisconnect):
            await socket.close()
