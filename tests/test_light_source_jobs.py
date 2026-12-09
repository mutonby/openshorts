"""How a light-source job uses the download cache, fetches its windows and
counts their bytes. The windows come from a real fragmented MP4 served from
memory in place of the CDN."""
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

import light_source as ls
import source_cache

URL = "https://www.youtube.com/watch?v=q6fgVVmdpgY"
TRANSCRIPT = {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}]}
HAVE_FFMPEG = shutil.which("ffmpeg") is not None


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("SOURCE_CACHE_DIR", str(d))
    monkeypatch.setenv("SOURCE_CACHE_HOURS", "48")
    monkeypatch.setenv("SOURCE_CACHE_MAX_GB", "1")
    monkeypatch.setenv("SOURCE_CACHE_WAIT_SECONDS", "5")
    monkeypatch.delenv("TRANSCRIBE_BACKEND", raising=False)
    return d


def _file(tmp_path, job, data):
    d = tmp_path / job
    d.mkdir(exist_ok=True)
    f = d / "Some Title.mp4"
    f.write_bytes(data)
    return d, str(f)


# --- the download cache's light entries -------------------------------------------

def test_a_light_copy_is_never_a_whole_source(cache, tmp_path):
    job, path = _file(tmp_path, "job1", b"l" * 100)
    assert source_cache.store_light(URL, path, "Some Title")
    assert not source_cache.has(URL)                        # no whole copy
    assert source_cache.fetch(URL, str(tmp_path)) is None
    other = tmp_path / "job2"
    other.mkdir()
    hit = source_cache.fetch_light(URL, str(other))
    assert hit and open(hit[0], "rb").read() == b"l" * 100
    assert os.path.isdir(cache / source_cache.LIGHT)


def test_light_and_whole_transcripts_stay_apart(cache, tmp_path):
    _job, light = _file(tmp_path, "job1", b"l" * 100)
    source_cache.store_light(URL, light, "T")
    assert source_cache.store_light_transcript(URL, 60.0, TRANSCRIPT, light)
    assert source_cache.fetch_light_transcript(URL, 60.0) == TRANSCRIPT
    assert source_cache.fetch_transcript(URL, 60.0) is None


def test_the_light_lock_does_not_turn_the_cache_light(cache, tmp_path):
    with source_cache.claim_light(URL):
        assert source_cache.cache_dir() == str(cache)        # code under the lock sees the root
    assert os.path.exists(cache / source_cache.LIGHT / "q6fgVVmdpgY.lock")


def test_light_routes_are_not_stored_as_whole():
    route = {"winner": "HD-static1", "attempts": [{"ok": True, "paid": False}], "light": True}
    assert not source_cache.is_whole_free_download(route)
    route.pop("light")
    assert source_cache.is_whole_free_download(route)


def test_the_light_share_of_the_size_cap(cache):
    whole = source_cache.max_bytes()
    with source_cache._light():
        assert source_cache.max_bytes() == int(whole * source_cache.LIGHT_SHARE)


# --- fetching the windows (main.fetch_light_windows) --------------------------------

def _make_dash(path, seconds=90):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=30", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-keyint_min", "60",
                    "-sc_threshold", "0", "-an", "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof+global_sidx",
                    "-f", "mp4", str(path)], check=True)


def _make_light(path, seconds=90):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=192x108:rate=30", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                    str(path)], check=True)


@pytest.fixture()
def cdn(tmp_path, monkeypatch):
    """main with yt-dlp replaced: the format picked is a link to a real DASH
    file, and every range read of it is served from memory and recorded."""
    main = pytest.importorskip("main")
    import security_utils
    monkeypatch.setattr(security_utils, "assert_public_url", lambda u: u)
    src = tmp_path / "stream.mp4"
    _make_dash(src)
    blob = src.read_bytes()
    seen = {"ranges": [], "proxy": [], "format": [], "fail": False}

    class _Resp:
        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _YDL:
        def __init__(self, opts):
            self.opts = opts
            seen["proxy"].append(opts.get("proxy"))
            seen["format"].append(opts.get("format"))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def process_ie_result(self, info, download=False):
            return {"requested_formats": [{"url": "https://cdn.example/v", "http_headers": {"X": "1"}}]}

        def urlopen(self, req):
            if seen["fail"]:
                raise OSError("Tunnel connection failed: 429 Too Many Requests")
            a, b = req.headers["Range"].split("=")[1].split("-")
            seen["ranges"].append((int(a), int(b)))
            return _Resp(blob[int(a):int(b) + 1])

    fake = types.SimpleNamespace(YoutubeDL=_YDL, version=types.SimpleNamespace(__version__="t"),
                                 utils=sys.modules.get("yt_dlp.utils"))
    monkeypatch.setattr(main, "yt_dlp", fake)
    return main, seen, blob


CLIPS = [{"start": 5.0, "end": 12.0}, {"start": 60.0, "end": 66.0}]


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_windows_are_fetched_counted_and_located(cdn, tmp_path, monkeypatch, capsys):
    main, seen, blob = cdn
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1,http://s2")
    job = tmp_path / "job"
    job.mkdir()
    light = job / "Title.mp4"
    _make_light(light)
    route = {"winner": "HD-static2", "attempts": [{"label": "HD-static2", "ok": True, "bytes": 10,
                                                    "paid": False, "static": True}],
             "paid_bytes": 0, "bytes_total": 10}
    handle = {"info": {"formats": [1]}, "proxy": "http://s2", "paid": False}
    win = main.fetch_light_windows(URL, handle, str(light), CLIPS, 90.0, str(job), route=route)
    assert win is not None
    assert seen["proxy"] == ["http://s2"] and "height<=1080" in seen["format"][0]
    located = win.locate(5.0, 12.0)
    assert located and located[1] == 0.0                   # padded back to the start
    second = win.locate(60.0, 66.0)
    assert second and 50.0 <= second[1] <= 52.0            # 60 - pad, down to a segment edge
    assert win.locate(30.0, 36.0) is None
    # Only the windows' segments came over the wire, not the stream.
    fetched = sum(b - a + 1 for a, b in seen["ranges"])
    assert fetched < len(blob) * 0.6
    att = route["attempts"][-1]
    assert att["label"] == "light-windows" and att["ok"] and att["static"] and not att["paid"]
    assert route["bytes_total"] == 10 + att["bytes"] and route["light"]["windows"] == 2
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("PROXY_ROUTE=")][-1]
    assert json.loads(line.split("=", 1)[1])["light"]["ok"] is True
    plan = ls.read_plan(str(job))
    assert plan and plan["source"] == "Title.mp4"
    assert not [n for n in os.listdir(job) if n.startswith(".light-part-")]


def _first_loud_second(path):
    """Where the first loud sample of ``path``'s audio is, in seconds."""
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
                          "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    samples = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32))
    loud = np.nonzero(samples > 3000)[0]
    assert loud.size, "no burst in the audio"
    return loud[0] / 8000.0


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_picked_stretch_gets_its_windows_at_the_right_source_time(cdn, tmp_path, monkeypatch):
    """A partial job's light copy is cut exactly from the stretch's start; its
    windows are read at its times plus that start, picture and sound in step."""
    import numpy as np
    from test_light_source import _frame_at
    main, seen, _blob = cdn
    monkeypatch.setenv("MAX_SOURCE_MINUTES", "0.5")
    monkeypatch.setenv("SOURCE_START_SECONDS", "31.0")
    job = tmp_path / "job"
    job.mkdir()
    light = job / "Title.mp4"
    # The light copy of the whole video, with a beep at source second 40.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=192x108:rate=30", "-f", "lavfi", "-i",
                    "aevalsrc='if(between(t,40,40.3),0.8*sin(2*PI*1000*t),0)':s=48000",
                    "-t", "90", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    str(light)], check=True)
    cut = main.cut_to_reserved(str(light), exact=True)
    assert abs(main._media_seconds(cut) - 30.0) < 0.2
    assert abs(_first_loud_second(cut) - 9.0) < 0.05           # 40 - 31: the cut is exact
    assert main.reserved_offset() == 31.0
    handle = {"info": {"formats": [1]}, "proxy": None, "paid": False}
    win = main.fetch_light_windows(URL, handle, cut, [{"start": 2.0, "end": 12.0}], 30.0,
                                   str(job), offset=main.reserved_offset())
    assert win is not None
    path, w0 = win.locate(2.0, 12.0)
    assert w0 == -1.0                       # the source's segment starts at 30, before the stretch
    # Picture: the window's second 10 is source second 40, pixel for pixel.
    src = tmp_path / "stream.mp4"
    assert np.array_equal(_frame_at(src, 40.0), _frame_at(path, 40.0 - 31.0 - w0))
    # Sound: the beep at source second 40 is at the same window second.
    assert abs(_first_loud_second(path) - (40.0 - 31.0 - w0)) < 0.05


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_failed_window_leaves_nothing_and_says_why(cdn, tmp_path, capsys):
    main, seen, _blob = cdn
    seen["fail"] = True
    job = tmp_path / "job"
    job.mkdir()
    light = job / "Title.mp4"
    _make_light(light)
    route = {"attempts": [], "paid_bytes": 0}
    handle = {"info": {"formats": [1]}, "proxy": None, "paid": True}
    assert main.fetch_light_windows(URL, handle, str(light), CLIPS, 90.0, str(job), route=route) is None
    att = route["attempts"][-1]
    assert not att["ok"] and "429" in att["error"] and att["paid"]
    assert "height<=720" in seen["format"][0]                # the per-GB proxy stays at 720p
    assert not ls.window_files(str(job)) and ls.read_plan(str(job)) is None


def test_no_extraction_means_the_whole_download(tmp_path, monkeypatch, cache):
    main = pytest.importorskip("main")
    assert main.fetch_light_windows(URL, None, str(tmp_path / "x.mp4"), CLIPS, 40.0,
                                    str(tmp_path), route={}) is None


def test_the_probe_extraction_serves_when_the_copy_was_cached(monkeypatch, cache):
    main = pytest.importorskip("main")
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://s1,http://s2")
    kept = {"info": {"formats": []}, "route": source_cache.route_key("http://s2")}
    monkeypatch.setattr(source_cache, "info_get", lambda url, need_seconds=0: kept)
    assert main._window_route(URL, None) == (kept["info"], "http://s2", False)
    kept["route"] = source_cache.route_key("http://paid")     # never the per-GB proxy
    assert main._window_route(URL, None) is None


@pytest.mark.parametrize("extraction", [False, True])
def test_a_cached_light_copy_is_taken_only_with_an_extraction(tmp_path, monkeypatch, cache,
                                                             extraction):
    """With no extraction left to fetch its windows with, a cached light copy
    would end in the whole download: a fresh light copy is fetched instead."""
    main = pytest.importorskip("main")
    _job, path = _file(tmp_path, "job1", b"l" * 100)
    source_cache.store_light(URL, path, "Some Title")
    monkeypatch.setattr(main, "_window_route",
                        lambda url, handle: ({"formats": [1]}, None, False) if extraction else None)
    fetched = []

    def fresh(url, output_dir, **kw):
        fetched.append(url)
        kw["light_out"].update(mode="light", handle={"info": {"formats": [1]}})
        return os.path.join(output_dir, "Fresh.mp4"), "Fresh"
    monkeypatch.setattr(main, "_download_youtube_video", fresh)
    out_dir = tmp_path / "job2"
    out_dir.mkdir()
    light_out, route = {}, {}
    path2, _title = main._download_light(URL, str(out_dir), allow_paid=False, route_out=route,
                                         use_cache=True, light_out=light_out)
    if extraction:
        assert not fetched and route["winner"] == "cache-light"
        assert open(path2, "rb").read() == b"l" * 100 and light_out["handle"] is None
    else:
        assert fetched == [URL] and path2.endswith("Fresh.mp4")
        assert light_out["handle"]["info"]


def _make_hls(dirpath, seconds=90):
    """A source with B-frames (like YouTube's) and its HLS copy: 2 s MPEG-TS
    segments cut from the same encode, so their frames are the source's."""
    src = dirpath / "src.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360:rate=30", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "veryfast", "-bf", "2", "-g", "60",
                    "-keyint_min", "60", "-sc_threshold", "0", "-an", str(src)], check=True)
    hls = dirpath / "hls"
    hls.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c", "copy", "-f", "hls",
                    "-hls_time", "2", "-hls_playlist_type", "vod",
                    "-hls_segment_filename", str(hls / "seg%03d.ts"), str(hls / "index.m3u8")],
                   check=True)
    return src, hls


@pytest.fixture()
def hls_cdn(tmp_path, monkeypatch):
    """main with yt-dlp answering with an HLS stream only (no DASH): the
    playlist and its segments are served from disk and every read recorded."""
    main = pytest.importorskip("main")
    src, hls = _make_hls(tmp_path)
    seen = {"urls": [], "format": []}
    base = "https://cdn.example/hls/"

    class _Resp:
        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _YDL:
        def __init__(self, opts):
            seen["format"].append(opts.get("format"))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def process_ie_result(self, info, download=False):
            return {"url": base + "index.m3u8", "protocol": "m3u8_native", "http_headers": {}}

        def urlopen(self, req):
            assert "Range" not in req.headers
            seen["urls"].append(req.url)
            return _Resp((hls / req.url[len(base):]).read_bytes())

    fake = types.SimpleNamespace(YoutubeDL=_YDL, version=types.SimpleNamespace(__version__="t"),
                                 utils=sys.modules.get("yt_dlp.utils"))
    monkeypatch.setattr(main, "yt_dlp", fake)
    return main, seen, src, hls


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_video_with_no_dash_stream_gets_its_windows_from_hls(hls_cdn, tmp_path):
    import numpy as np
    from test_light_source import _frame_at
    main, seen, src, hls = hls_cdn
    job = tmp_path / "job"
    job.mkdir()
    light = job / "Title.mp4"
    _make_light(light)
    route = {"winner": "HD-static1", "attempts": [], "paid_bytes": 0, "bytes_total": 0}
    handle = {"info": {"formats": [1]}, "proxy": None, "paid": False}
    win = main.fetch_light_windows(URL, handle, str(light), CLIPS, 90.0, str(job), route=route)
    assert win is not None and "protocol^=m3u8" in seen["format"][0]
    # The playlist, then only the segments that cover the two windows.
    segs = [u for u in seen["urls"] if u.endswith(".ts")]
    assert seen["urls"][0].endswith("index.m3u8") and 0 < len(segs) < 45 / 2
    assert route["light"]["hls"] is True and route["light"]["windows"] == 2
    assert route["bytes_total"] == route["attempts"][-1]["bytes"] > 0
    path, w0 = win.locate(60.0, 66.0)
    assert 50.0 <= w0 <= 52.0
    # Source second 63.5 is the same picture in the window, pixel for pixel.
    assert np.array_equal(_frame_at(src, 63.5), _frame_at(path, 63.5 - w0))
    assert not [n for n in os.listdir(job) if n.startswith(".light-part-")]


# --- layout frames from the windows ----------------------------------------------------

@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_frames_are_spread_over_the_windows(tmp_path):
    layout_picker = pytest.importorskip("layout_picker")
    paths = []
    for k, secs in enumerate((4, 8)):
        p = tmp_path / f"w{k}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=1280x720:rate=10", "-t", str(secs),
                        "-c:v", "libx264", "-preset", "ultrafast", str(p)], check=True)
        paths.append(str(p))
    frames = layout_picker.sample_frames_across(paths, n=12)
    assert len(frames) == 12 and all(f[:2] == b"\xff\xd8" for f in frames)
    assert layout_picker.sample_frames_across([str(tmp_path / "missing.mp4")], n=3) == []


# --- the editor on a light job ----------------------------------------------------------

def test_only_a_free_youtube_link_runs_light(monkeypatch):
    """An upload runs main.py with -i, which with LIGHT_SOURCE is a remote
    worker's light job: it would wait for windows nobody fetches, then fail."""
    app_module = pytest.importorskip("app")
    monkeypatch.setenv("FREE_LIGHT_SOURCE", "1")

    def light(free=True, partial=None, url=URL):
        env = {"LIGHT_SOURCE": "1"}
        app_module._apply_light_source(env, free, partial, url)
        return env.get("LIGHT_SOURCE") == "1"
    assert light()
    assert light(url="https://youtu.be/q6fgVVmdpgY")
    assert not light(url=None)                            # an upload
    assert not light(url="")
    assert not light(url="https://www.twitch.tv/videos/1")
    assert not light(url="https://notyoutube.com/watch?v=x")
    assert not light(free=False)
    # Paid YouTube jobs also run light when PAID_LIGHT_SOURCE=1, respecting the
    # same URL and partial-ratio guards.
    monkeypatch.setenv("PAID_LIGHT_SOURCE", "1")
    assert light(free=False)
    assert not light(free=False, url=None)
    assert not light(free=False, url="https://www.twitch.tv/videos/1")
    monkeypatch.delenv("PAID_LIGHT_SOURCE")
    assert not light(free=False)
    # A partial job, while the light copy of the whole video is the cheaper
    # fetch: up to 5 times the minutes read up to the stretch's end.
    monkeypatch.setattr(app_module, "LIGHT_PARTIAL_MAX_RATIO", 5.0)
    assert light(partial={"processed_minutes": 20, "total_minutes": 63})
    assert light(partial={"processed_minutes": 20, "total_minutes": 100})
    assert not light(partial={"processed_minutes": 20, "total_minutes": 240})
    assert not light(partial={"processed_minutes": 4, "total_minutes": 585})
    assert light(partial={"processed_minutes": 4, "total_minutes": 585, "chosen": True,
                          "start_seconds": 34800.0, "end_seconds": 35040.0})
    assert not light(partial={"processed_minutes": 5})            # length unknown
    monkeypatch.delenv("FREE_LIGHT_SOURCE")
    assert not light()
    # A resumed job finds its link in the command it saved; an upload has none.
    import remote_worker
    assert remote_worker.source_url(["python", "-u", "main.py", "-u", URL]) == URL
    assert remote_worker.source_url(["python", "-u", "main.py", "-i", "uploads/a.mp4"]) is None


def test_the_editor_cuts_from_the_window_or_says_why_not(tmp_path, monkeypatch):
    app_module = pytest.importorskip("app")
    from fastapi import HTTPException
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    job = tmp_path / "job1"
    job.mkdir()
    win = job / (ls.WINDOW_PREFIX + "0.mp4")
    win.write_bytes(b"v")
    ls.write_plan(str(job), str(job / "Light.mp4"),
                  [{"file": str(win), "start": 100.0, "end": 180.0}])
    assert app_module._light_edit_source("job1", {}, [{"start": 1, "end": 2}]) is None
    data = {"light_source": True}
    path, segs = app_module._light_edit_source(
        "job1", data, [{"start": 110.0, "end": 120.0}, {"start": 150.0, "end": 160.5}])
    assert path == str(win)
    assert segs == [{"start": 10.0, "end": 20.0}, {"start": 50.0, "end": 60.5}]
    with pytest.raises(HTTPException) as e:
        app_module._light_edit_source("job1", data, [{"start": 90.0, "end": 120.0}])
    assert e.value.status_code == 409 and "close to the clip" in e.value.detail


# --- the worker side and the API host's saved handle ---------------------------------------

def test_a_worker_run_asks_and_waits_for_its_windows(tmp_path, capsys):
    main = pytest.importorskip("main")
    import threading
    win = tmp_path / (ls.WINDOW_PREFIX + "0.mp4")

    def arrive():
        win.write_bytes(b"v")
        ls.write_plan(str(tmp_path), "Light.mp4", [{"file": str(win), "start": 0.0, "end": 30.0}])
    threading.Timer(0.5, arrive).start()
    got = main.wait_for_remote_windows(str(tmp_path), [(2.0, 28.0)], timeout=10)
    assert got is not None and got.locate(5, 20)
    asked = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("LIGHT_WINDOWS_WANTED ")]
    assert json.loads(asked[0].split(" ", 1)[1]) == [[2.0, 28.0]]


def test_a_worker_run_stops_waiting_when_told(tmp_path):
    main = pytest.importorskip("main")
    import threading
    (tmp_path / ls.PLAN_FILE).unlink(missing_ok=True)
    threading.Timer(0.3, lambda: (tmp_path / ls.FAILED_FILE).write_text("")).start()
    assert main.wait_for_remote_windows(str(tmp_path), [(0.0, 5.0)], timeout=10) is None


def test_the_saved_handle_keeps_no_proxy_url(tmp_path, monkeypatch):
    main = pytest.importorskip("main")
    proxy = "http://user:secret@static2.example:10002"
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://user:secret@static1.example:10001," + proxy)
    light = tmp_path / "Light.mp4"
    light.write_bytes(b"l")
    handle = {"info": {"formats": [{"url": "https://cdn/x"}]}, "proxy": proxy, "paid": False}
    assert main.save_light_handle(str(tmp_path), handle, str(light), {"winner": "HD-static2"})
    raw = (tmp_path / ls.HANDLE_FILE).read_text()
    assert "secret" not in raw and "static2.example" not in raw
    loaded = main.load_light_handle(str(tmp_path))
    assert loaded[0]["proxy"] == proxy and loaded[1] == str(light)
    assert loaded[2] == {"winner": "HD-static2"} and loaded[0]["offset"] == 0.0
    # A partial job's stretch start travels with it, for the worker's windows.
    monkeypatch.setenv("MAX_SOURCE_MINUTES", "5")
    monkeypatch.setenv("SOURCE_START_SECONDS", "125.5")
    assert main.save_light_handle(str(tmp_path), handle, str(light), {})
    assert main.load_light_handle(str(tmp_path))[0]["offset"] == 125.5
    data = json.loads((tmp_path / ls.HANDLE_FILE).read_text())
    for bad in ("x", -3, 1e9):
        (tmp_path / ls.HANDLE_FILE).write_text(json.dumps({**data, "offset": bad}))
        assert main.load_light_handle(str(tmp_path)) is None
    (tmp_path / ls.HANDLE_FILE).write_text(json.dumps(data))
    monkeypatch.setenv("STATIC_PROXY_URLS", "http://other:1")          # that exit is gone
    assert main.load_light_handle(str(tmp_path)) is None
    assert not main.save_light_handle(str(tmp_path), None, str(light), {})
