import asyncio
import json

import pytest

from obs_chat import ChatSpikes
from obs_replay import MARKER_SUFFIX
from twitch_live_chat import ChatMessage


def _add(detector, stamp, viewer, text, *, sent=None):
    detector.add(ChatMessage(f"{viewer}-{stamp}", str(viewer), stamp if sent is None else sent, text), stamp, stamp)


def test_chat_spikes_need_independent_viewers_and_compare_with_local_baseline():
    detector = ChatSpikes(0)
    for second in range(55):
        _add(detector, second + 0.5, second % 6, "PogChamp")
    for viewer in range(55, 61):
        _add(detector, 55.4, viewer, "LOL")
    assert detector.find(29) is None
    assert detector.find(55.9) is None  # A regularly busy chat needs a larger change.
    for viewer in range(62, 68):
        _add(detector, 56.1, viewer, "PogChamp")
    spike = detector.find(56.2)
    assert spike.chatters == 16 and spike.baseline == 6


def test_three_clip_requests_use_the_first_request_and_ignore_stale_and_non_reactions():
    detector = ChatSpikes(0)
    for viewer in range(10):
        _add(detector, 34, viewer, "Pog", sent=17)
        _add(detector, 34, viewer, "!clip it")
        _add(detector, 34, viewer, "type GG to enter the giveaway")
        _add(detector, 34, 99, "poggERS")
    _add(detector, 34.5, 10, "wow LUL")
    _add(detector, 35, 10, "clip it!")
    _add(detector, 35.5, 11, "someone clip that")
    assert detector.find(35.5) is None
    _add(detector, 36, 12, "clip this please")
    spike = detector.find(36)
    assert spike.sent_at == 35
    assert spike.evidence() == {"chatters": 4, "clip_requests": 3, "baseline": 0}


def test_steady_increase_in_chat_activity_does_not_look_like_a_shared_moment():
    detector = ChatSpikes(0)
    for second in range(60):
        if second % 4 == 0:
            _add(detector, second, second, "lol")
    for second in range(60, 80):
        _add(detector, second, second, "lol")
        if second % 15 == 0:
            for _ in range(30):
                _add(detector, second, 999, "Pog")
        assert detector.find(second + 0.25) is None


def test_dismissed_chat_replay_can_be_restored_without_removing_the_recording(tmp_path, monkeypatch):
    app = pytest.importorskip("app")
    from httpx import ASGITransport, AsyncClient

    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("OPENSHORTS_OBS_REPLAY_DIR", raising=False)
    replay_dir = tmp_path / ".obs-replays"
    replay_dir.mkdir()
    replay = replay_dir / "chat.mkv"
    replay.write_bytes(b"fixture")
    marker = replay.with_name(replay.name + MARKER_SUFFIX)
    marker.write_text(json.dumps({"version": 1, "marked_at": 1796288000, "pre_roll": 7, "post_roll": 3,
                                  "save_delay": 8.0, "trigger": "chat", "chatters": 7, "clip_requests": 3, "baseline": 1}))

    async def check():
        async with AsyncClient(transport=ASGITransport(app=app.app), base_url="http://localhost") as client:
            inbox = "/api/local/obs-replays"
            original, = (await client.get(inbox)).json()["replays"]
            assert original["chat"] == {"chatters": 7, "clip_requests": 3, "baseline": 1}
            endpoint = f"{inbox}/{original['job_id']}"
            assert (await client.put(f"{endpoint}/dismissal", json={"dismissed": True})).json() == {"dismissed": True}
            assert (await client.get(inbox)).json()["replays"] == []
            assert (await client.post(f"{endpoint}/review")).status_code == 404
            assert replay.read_bytes() == b"fixture" and marker.is_file()
            assert (await client.put(f"{endpoint}/dismissal", json={"dismissed": False})).json() == {"dismissed": False}
            assert (await client.get(inbox)).json()["replays"] == [original]

    asyncio.run(check())
