"""Light-source jobs: a light copy for the whole timeline, full quality only
in windows around the clips, and a window that matches the source frame for
frame at the same source time."""
import io
import json
import os
import shutil
import subprocess
import sys
import types

import pytest

import light_source as ls

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


# --- planning ------------------------------------------------------------------

def test_windows_are_padded_clamped_and_merged():
    clips = [{"start": 100, "end": 140}, {"start": 150, "end": 180},   # gap 10 s: one window
             {"start": 5, "end": 30}, {"start": 590, "end": 600},
             {"start": "x", "end": 3}, {"start": 50, "end": 40}]       # junk is skipped
    assert ls.plan_windows(clips, 595, pad=8, merge_gap=20) == [
        (0.0, 38.0), (92.0, 188.0), (582.0, 595.0)]
    assert ls.plan_windows([], 100) == []


def test_window_format_asks_for_http_avc1_up_to_the_height():
    spec = ls.window_format(1080)
    assert "height<=1080" in spec and "protocol^=http" in spec and "avc1" in spec
    # HLS only when there is no DASH stream at all: it is the last choice.
    assert spec.split("/")[-1] == "best[vcodec^=avc1][height<=1080][protocol^=m3u8]"
    assert "protocol^=m3u8" not in "/".join(spec.split("/")[:-1])
    assert "height<=360" in ls.light_format(360) and "bestaudio[ext=m4a]" in ls.light_format(360)


# --- the segment index -----------------------------------------------------------

def _box(typ, payload):
    return (8 + len(payload)).to_bytes(4, "big") + typ + payload


def _sidx(segments, timescale=1000, first_offset=0):
    body = bytes([0, 0, 0, 0]) + (1).to_bytes(4, "big") + timescale.to_bytes(4, "big")
    body += (0).to_bytes(4, "big") + first_offset.to_bytes(4, "big")
    body += (0).to_bytes(2, "big") + len(segments).to_bytes(2, "big")
    for size, dur in segments:
        body += size.to_bytes(4, "big") + dur.to_bytes(4, "big") + (0x90000000).to_bytes(4, "big")
    return _box(b"sidx", body)


def test_parse_sidx_maps_times_to_byte_ranges():
    head = _box(b"ftyp", b"isom" * 2) + _box(b"moov", b"\0" * 40)
    sidx = _sidx([(100, 2000), (200, 2000), (50, 1000)])
    init_len, segs = ls.parse_sidx(head + sidx + _box(b"moof", b""))
    assert init_len == len(head)
    base = len(head) + len(sidx)
    assert segs == [(0.0, 2.0, base, base + 99), (2.0, 4.0, base + 100, base + 299),
                    (4.0, 5.0, base + 300, base + 349)]
    assert ls.segments_for(segs, 2.5, 4.2) == segs[1:]


def test_no_index_is_none():
    assert ls.parse_sidx(_box(b"ftyp", b"x" * 8) + _box(b"moov", b"") + _box(b"mdat", b"z")) is None
    assert ls.parse_sidx(b"") is None


def test_a_stream_without_index_is_an_error_not_a_hang(tmp_path):
    blob = _box(b"ftyp", b"x" * 8) + _box(b"moov", b"\0" * 10) + _box(b"mdat", b"z" * 100)

    def get(a, b):
        return blob[a:b + 1]
    with pytest.raises(ls.WindowFetchError):
        ls.fetch_window_video(get, 0, 10, str(tmp_path / "w.mp4"))


def test_fetch_reads_only_the_window_in_chunks(tmp_path, monkeypatch):
    head = _box(b"ftyp", b"isom" * 2) + _box(b"moov", b"\0" * 40)
    segs = [(1000, 2000)] * 10
    sidx = _sidx(segs)
    media = b"".join(bytes([i]) * 1000 for i in range(10))
    blob = head + sidx + media
    asked = []

    def get(a, b):
        asked.append((a, b))
        return blob[a:b + 1]
    monkeypatch.setattr(ls, "CHUNK_BYTES", 1500)
    out = tmp_path / "w.mp4"
    s0, s1, n = ls.fetch_window_video(get, 5.0, 9.0, str(out))
    assert (s0, s1) == (4.0, 10.0)                       # segments 2..4
    data = out.read_bytes()
    assert data == head + media[2000:5000]
    assert all(b - a + 1 <= 1500 for a, b in asked[1:])  # chunked
    assert n == len(blob[:ls.HEAD_BYTES]) + 3000


# --- the plan on disk ------------------------------------------------------------

def test_plan_round_trip_and_locate(tmp_path):
    for k in range(2):
        (tmp_path / f"{ls.WINDOW_PREFIX}{k}.mp4").write_bytes(b"v")
    ls.write_plan(str(tmp_path), str(tmp_path / "Light.mp4"), [
        {"file": str(tmp_path / f"{ls.WINDOW_PREFIX}0.mp4"), "start": 10.0, "end": 80.0, "bytes": 5},
        {"file": str(tmp_path / f"{ls.WINDOW_PREFIX}1.mp4"), "start": 200.0, "end": 260.0}])
    plan = ls.read_plan(str(tmp_path))
    assert plan["source"] == "Light.mp4"
    win = plan["windows"]
    assert win.locate(20, 70) == (str(tmp_path / f"{ls.WINDOW_PREFIX}0.mp4"), 10.0)
    assert win.locate(210, 260.03)[1] == 200.0
    assert win.locate(70, 90) is None and not win.covers(100, 120)


@pytest.mark.parametrize("bad", [
    {"windows": [{"file": "../x.mp4", "start": 0, "end": 1}]},
    {"windows": [{"file": "/etc/passwd", "start": 0, "end": 1}]},
    {"windows": [{"file": "clip.mp4", "start": 0, "end": 1}]},          # not a window name
    {"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": 5, "end": 1}]},
    {"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": True, "end": 1}]},
    {"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": "a", "end": 1}]},
    {"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": -61, "end": 1}]},
    {"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": 0, "end": float("inf")}]},
    {"windows": []}, {"windows": "x"}, [],
])
def test_a_plan_from_disk_is_only_numbers_and_plain_names(tmp_path, bad):
    (tmp_path / ls.PLAN_FILE).write_text(json.dumps(bad))
    assert ls.read_plan(str(tmp_path)) is None


def test_a_linked_plan_is_refused(tmp_path):
    real = tmp_path / "elsewhere.json"
    real.write_text(json.dumps({"windows": [{"file": ls.WINDOW_PREFIX + "0.mp4", "start": 0, "end": 1}]}))
    os.symlink(real, tmp_path / ls.PLAN_FILE)
    assert ls.read_plan(str(tmp_path)) is None


# --- a real stream, end to end -----------------------------------------------------

def _make_dash(path, seconds=40, size="640x360"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate=30", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "60", "-keyint_min", "60",
                    "-sc_threshold", "0", "-an", "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof+global_sidx",
                    "-f", "mp4", str(path)], check=True)


def _make_light(path, seconds=40):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=192x108:rate=30", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000", "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                    str(path)], check=True)


def _frame_at(path, seconds):
    import cv2
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
    ok, frame = cap.read()
    cap.release()
    assert ok
    return frame


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_window_is_the_source_at_the_same_time(tmp_path):
    import numpy as np
    src, light = tmp_path / "src.mp4", tmp_path / "light.mp4"
    _make_dash(src)
    _make_light(light)
    blob = src.read_bytes()

    def get(a, b):
        return blob[a:b + 1]
    part, out = tmp_path / "part.mp4", tmp_path / (ls.WINDOW_PREFIX + "0.mp4")
    s0, s1, _n = ls.fetch_window_video(get, 13.0, 21.0, str(part))
    assert s0 <= 13.0 and s1 >= 21.0 and (s0, s1) == (12.0, 22.0)
    # Reusing a pre-fetched sidx index produces byte-identical window output
    # with zero extra header reads.
    calls = []
    def counted_get(a, b):
        calls.append((a, b))
        return blob[a:b + 1]
    init_bytes, segs, head_n = ls.fetch_sidx_index(counted_get)
    assert head_n > 0 and len(calls) >= 1
    header_calls = len(calls)
    part2 = tmp_path / "part2.mp4"
    s0_b, s1_b, n_b = ls.fetch_window_video(counted_get, 13.0, 21.0, str(part2),
                                            index=(init_bytes, segs))
    assert (s0_b, s1_b) == (s0, s1)
    assert part2.read_bytes() == part.read_bytes()
    assert len(calls) == header_calls + 1 and calls[-1][0] > 0
    assert n_b == calls[-1][1] - calls[-1][0] + 1
    ls.mux_window(str(part), str(light), s0, s1, str(out))
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,width",
         "-of", "json", str(out)], capture_output=True, text=True).stdout)
    kinds = {s["codec_type"]: s for s in probe["streams"]}
    assert set(kinds) == {"video", "audio"} and kinds["video"]["width"] == 640
    assert float(kinds["video"]["start_time"]) == 0.0 and float(kinds["audio"]["start_time"]) == 0.0
    # 15.5 s of source is 3.5 s into the window, pixel for pixel.
    a, b = _frame_at(src, 15.5), _frame_at(out, 15.5 - s0)
    assert np.array_equal(a, b)


# --- HLS (a video with no DASH stream) ----------------------------------------------

PLAYLIST = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-PLAYLIST-TYPE:VOD
#EXT-X-TARGETDURATION:7
#EXTINF:3.066666,
https://cdn.example/v/sq/0/file.ts
#EXTINF:4.466666,
sq/1/file.ts
#EXTINF:7.0,
/abs/sq/2/file.ts
#EXT-X-ENDLIST
"""


def test_parse_m3u8_puts_segments_on_the_timeline():
    segs = ls.parse_m3u8(PLAYLIST, "https://cdn.example/v/index.m3u8")
    assert [s[2] for s in segs] == ["https://cdn.example/v/sq/0/file.ts",
                                    "https://cdn.example/v/sq/1/file.ts",
                                    "https://cdn.example/abs/sq/2/file.ts"]
    assert segs[1][:2] == pytest.approx((3.066666, 7.533332))
    assert segs[2][1] == pytest.approx(14.533332)
    assert ls.segments_for(segs, 5.0, 8.0) == segs[1:]


@pytest.mark.parametrize("bad", [
    "",                                                              # not a playlist
    PLAYLIST.replace("#EXT-X-ENDLIST\n", ""),                        # still growing
    PLAYLIST.replace("#EXT-X-VERSION:3", '#EXT-X-KEY:METHOD=AES-128,URI="k"'),
    PLAYLIST.replace("#EXT-X-VERSION:3", '#EXT-X-MAP:URI="init.mp4"'),
    PLAYLIST.replace("#EXT-X-VERSION:3", "#EXT-X-BYTERANGE:100@0"),
    PLAYLIST.replace("#EXTINF:7.0,", "#EXT-X-DISCONTINUITY\n#EXTINF:7.0,"),
    PLAYLIST.replace("#EXTINF:7.0,", "#EXTINF:nan,"),
    PLAYLIST.replace("#EXTINF:7.0,", "#EXTINF:600,"),
    PLAYLIST.replace("#EXTINF:7.0,\n", ""),                          # a segment with no duration
    PLAYLIST.replace("sq/1/file.ts", "http://cdn.example/plain.ts"),  # not https
    "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nv.m3u8\n#EXT-X-ENDLIST\n",  # a master playlist
    "#EXTM3U\n#EXT-X-ENDLIST\n",                                    # empty
])
def test_parse_m3u8_refuses_what_it_does_not_read(bad):
    with pytest.raises(ls.WindowFetchError):
        ls.parse_m3u8(bad, "https://cdn.example/v/index.m3u8")


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_short_hls_segment_is_not_a_window(tmp_path):
    hls = tmp_path / "hls"
    hls.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=30", "-t", "12", "-c:v", "libx264",
                    "-preset", "ultrafast", "-g", "60", "-keyint_min", "60", "-sc_threshold", "0",
                    "-f", "hls", "-hls_time", "2", "-hls_playlist_type", "vod",
                    "-hls_segment_filename", str(hls / "s%02d.ts"), str(hls / "i.m3u8")],
                   check=True)
    segs = ls.parse_m3u8((hls / "i.m3u8").read_text(), "https://cdn.example/h/i.m3u8")

    def whole(url):
        return (hls / url.rsplit("/", 1)[1]).read_bytes()
    s0, s1, n = ls.fetch_window_hls(whole, segs, 3.0, 7.0, str(tmp_path / "w.ts"))
    assert (s0, round(s1, 2)) == (2.0, 8.0) and n > 0

    def short(url):
        data = whole(url)
        return data[:len(data) // 3] if url.endswith("s02.ts") else data
    with pytest.raises(ls.WindowFetchError):
        ls.fetch_window_hls(short, segs, 3.0, 7.0, str(tmp_path / "w2.ts"))
    assert not (tmp_path / "w2.ts.in").exists()
