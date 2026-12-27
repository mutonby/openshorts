"""Every download leaves in PROXY_ROUTE what it cost and what it holds:
the bytes of every attempt, whether an attempt went out through a static exit
(its bytes count against the statics' fair-usage threshold), and the size,
length and height of the file it produced."""
import json
import sys
import types

import pytest

import yt_account

URL = "https://www.twitch.tv/videos/1"
STATICS = ["http://s1", "http://s2"]


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    import security_utils
    import ssrf_guard
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    # The fake download writes no real video; the check that a link of another
    # site brought in a plain media file has its own tests
    # (test_generic_source_fetch.py).
    monkeypatch.setattr(ssrf_guard, "assert_plain_media_file", lambda path, timeout=60: None)
    monkeypatch.setenv("YT_ACCOUNT_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(yt_account, "MIN_INTERVAL", 0.0)
    monkeypatch.setenv("STATIC_PROXY_URLS", ",".join(STATICS))
    monkeypatch.delenv("PROXY_URL", raising=False)
    monkeypatch.delenv("DIRECT_FIRST", raising=False)
    monkeypatch.delenv("SOURCE_CACHE_DIR", raising=False)
    for name in ["YOUTUBE_COOKIES"] + [f"YOUTUBE_COOKIES_{n}" for n in range(2, 10)]:
        monkeypatch.delenv(name, raising=False)


def test_media_facts_of_a_real_file_and_of_nothing(tmp_path):
    main = pytest.importorskip("main")
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(20):
        w.write(np.zeros((48, 64, 3), dtype=np.uint8))
    w.release()
    facts = main._media_facts(path)
    assert facts["file_bytes"] > 0 and facts["height"] == 48
    assert facts["source_s"] == pytest.approx(2.0, abs=0.2)
    assert main._media_facts(str(tmp_path / "missing.mp4")) == {}


def test_route_marks_static_attempts_and_totals_bytes(monkeypatch, tmp_path, capsys):
    main = pytest.importorskip("main")
    refused = ("ERROR: Unable to download JSON metadata: ('Unable to connect to proxy', "
               "OSError('Tunnel connection failed: 403 Forbidden'))")
    answers = {None: ["HTTP Error 500"], STATICS[0]: [refused], STATICS[1]: [refused]}
    winner = {"proxy": None}

    class _YDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False, process=True):
            proxy = self.opts.get("proxy")
            answer = answers[proxy].pop(0) if answers[proxy] else None
            if isinstance(answer, str):
                raise RuntimeError(answer)
            winner["proxy"] = proxy
            return {"title": "VOD", "_type": "video", "formats": [{"format_id": "1"}],
                    "duration": 600, "extractor_key": "TwitchVod"}

        def process_ie_result(self, info, download=True):
            with open(self.opts["outtmpl"].replace("%(ext)s", "mp4"), "wb") as f:
                f.write(b"v" * 10)
            return info

    monkeypatch.setattr(main, "yt_dlp", types.SimpleNamespace(
        YoutubeDL=_YDL, version=types.SimpleNamespace(__version__="test"),
        utils=sys.modules.get("yt_dlp.utils")))
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    # One static refuses the tunnel, the other gets the file.
    answers[STATICS[0]] = [refused]
    answers[STATICS[1]] = []
    route = {}
    try:
        main._download_youtube_video(URL, str(tmp_path), route_out=route)
    except Exception:
        pass
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.startswith("PROXY_ROUTE=")][-1]
    data = json.loads(line.split("=", 1)[1])
    attempts = data["attempts"]
    assert attempts and all("static" in a for a in attempts)
    assert [a["static"] for a in attempts if a["label"] == "direct"] == [False]
    assert all(a["static"] for a in attempts if a["label"].startswith("static"))
    assert data["bytes_total"] == sum(int(a.get("bytes") or 0) for a in attempts)
    assert data["file_bytes"] == 10
