import json
import threading
import time
from types import SimpleNamespace

import pytest

from jsonfile import write_json_atomic
import obs_replay
import obs_voice


@pytest.mark.parametrize(("text", "confidence", "expected"), [
    ("open shorts save replay", 0.95, 0.7),
    ("open shorts play replay", 0.95, None),
    ("open shorts save replay", 0.6, None),
    ("open shorts save replay please", 0.95, None),
])
def test_voice_requires_a_completed_and_confident_command(text, confidence, expected):
    detector = object.__new__(obs_voice.CommandDetector)
    detector.samples = obs_voice.SAMPLE_RATE
    words = [{"word": word, "conf": confidence, "end": 0.4} for word in text.split()]
    detector.recognizer = SimpleNamespace(AcceptWaveform=lambda _: True,
                                         Result=lambda: json.dumps({"text": text, "result": words}))
    age = detector.feed(bytes(obs_voice.PACKET_BYTES))
    if expected is None:
        assert age is None
    else:
        assert age == pytest.approx(expected)


def test_voice_socket_deduplicates_and_reports_the_obs_acknowledgement(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("OPENSHORTS_OBS_REPLAY_DIR", raising=False)
    monkeypatch.setattr(obs_voice, "available", lambda _: True)
    monkeypatch.setattr(obs_voice, "CommandDetector", lambda _: SimpleNamespace(
        feed=lambda frame: 0.5 if frame == bytes(obs_voice.PACKET_BYTES) else None))
    directory = obs_replay.inbox(tmp_path)
    directory.mkdir()
    control = directory / ".openshorts-voice-control.json"
    status = directory / ".openshorts-voice-status.json"
    captured = []
    closing = threading.Event()

    def simulate_obs():
        while not closing.wait(0.02):
            try:
                data = json.loads(control.read_text())
            except FileNotFoundError:
                continue
            request = data.get("request")
            if request and request["id"] not in captured:
                captured.append(request["id"])
            write_json_atomic(status, {"version": 1, "session": data["session"], "active": True,
                                       "request_id": request["id"] if request else "", "state": "saved" if request else "ready"})

    thread = threading.Thread(target=simulate_obs, daemon=True)
    thread.start()
    endpoint = "ws://localhost/api/local/obs-replays/voice"
    client = TestClient(app.app, base_url="http://localhost", client=("127.0.0.1", 12345))
    try:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(endpoint, headers={"Origin": "https://unrelated.invalid"}):
                pass
        with client.websocket_connect(endpoint, headers={"Origin": "http://localhost"}) as socket:
            assert socket.receive_json() == {"type": "ready"}
            with client.websocket_connect(endpoint, headers={"Origin": "http://localhost"}) as other:
                assert other.receive_json() == {"type": "error", "detail": "Voice markers are already listening in another tab."}
            audio = bytes(obs_voice.PACKET_BYTES)
            socket.send_bytes(audio)
            assert socket.receive_json() == {"type": "marker", "state": "sent"}
            time.sleep(0.3)
            socket.send_bytes(audio)
            assert socket.receive_json() == {"type": "marker", "state": "saved"}
            assert len(captured) == 1
            socket.send_text("audio must be binary")
            assert socket.receive_json()["type"] == "error"
            assert socket.receive()["type"] == "websocket.close"
        assert not control.exists()
        assert list(directory.iterdir()) == [status]
    finally:
        closing.set()
        thread.join(timeout=1)
