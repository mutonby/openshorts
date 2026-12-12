"""Stage 3: audio-first discovery and full-quality ranges for Twitch VODs.

Twitch serves VODs as muxed HLS whose clock starts near 62 s, not 0. These
tests pin the URL and host checks, the variant choice, the HLS range command
(its timeline arithmetic and protocol whitelist) and the viewer-clip boost.
No network: yt-dlp and FFmpeg are stubbed."""
from contextlib import contextmanager
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import hype_engine
import livestream
import range_media

CDN = "https://d1example.cloudfront.net/abc/{}/index-dvr.m3u8"


def _fmt(fid, height, fps=30.0, tbr=1000.0, vcodec="avc1.4D401F", acodec="mp4a.40.2", host=CDN):
    return {"format_id": fid, "protocol": "m3u8_native", "ext": "mp4", "height": height, "fps": fps,
            "tbr": tbr, "vcodec": vcodec, "acodec": acodec, "url": host.format(fid)}


VOD_INFO = {
    "id": "v1234567890", "duration": 27395, "title": "BEATING IT", "uploader": "streamer",
    "formats": [_fmt("1080p60", 1080, 60, 7897), _fmt("720p60", 720, 60, 3056), _fmt("480p", 480, 30, 1409),
                _fmt("360p", 360, 30, 698), _fmt("160p", 160, 30, 289),
                _fmt("Audio Only", None, None, 216, vcodec="none"),
                {"format_id": "sb0", "protocol": "mhtml", "url": "https://x.cloudfront.net/sb"}],
}


@pytest.mark.parametrize("url,expected", [
    ("https://www.twitch.tv/videos/1234567890", "https://www.twitch.tv/videos/1234567890"),
    ("https://twitch.tv/videos/1234567890?t=1h2m3s", "https://www.twitch.tv/videos/1234567890"),
    ("https://www.twitch.tv/somestreamer", None),
    ("https://clips.twitch.tv/SomeClip", None),
])
def test_twitch_url_is_canonical(url, expected):
    assert livestream.twitch_url(url) == expected


def test_staged_url_accepts_youtube_and_twitch_only():
    assert livestream.staged_url("https://youtu.be/dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert livestream.staged_url("https://www.twitch.tv/videos/123") == "https://www.twitch.tv/videos/123"
    assert livestream.staged_url("https://vimeo.com/123") is None


@pytest.mark.parametrize("url", [
    "http://d1.cloudfront.net/a/index.m3u8",            # not HTTPS
    "https://evil.example/a/index.m3u8",                 # not a Twitch CDN
    "https://user:pw@d1.cloudfront.net/a/index.m3u8",    # credentials
    "https://d1.cloudfront.net:8443/a/index.m3u8",       # odd port
    "https://d1.cloudfront.net/a/segment.ts",            # not a playlist
])
def test_twitch_tracks_must_be_https_cdn_playlists(url):
    with pytest.raises(livestream.DiscoveryUnavailable):
        livestream._twitch_track_url({"url": url})


def _stub_ydl(monkeypatch, info, expected_url="https://www.twitch.tv/videos/1234567890"):
    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False, process=True):
            assert url == expected_url
            return json.loads(json.dumps(info))

    # CI installs no yt-dlp: the stand-in module is all these tests need.
    import sys
    import types
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))


def test_inspect_twitch_picks_best_preview_and_audio(monkeypatch):
    _stub_ydl(monkeypatch, VOD_INFO)
    source = livestream.inspect_source("https://www.twitch.tv/videos/1234567890")
    assert source.kind == "twitch" and source.duration == 27395
    assert source.best["format_id"] == "1080p60"
    assert source.preview["format_id"] == "480p"
    assert source.audio["format_id"] == "Audio Only"
    assert source.summary["video_format"] == "1080p60" and source.summary["height"] == 1080


def test_twitch_metadata_retries_a_temporary_name_lookup(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []

    class Downloader:
        def __init__(self, _options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def extract_info(self, url, **_options):
            calls.append(url)
            if len(calls) == 1:
                raise OSError("Temporary failure in name resolution")
            return VOD_INFO

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(
        YoutubeDL=Downloader, utils=SimpleNamespace(DownloadError=RuntimeError)))
    url = "https://www.twitch.tv/videos/1234567890"
    assert livestream.inspect_source(url).duration == 27395
    assert calls == [url, url]


def test_twitch_high_resolution_keeps_preview_small(monkeypatch):
    high = {**VOD_INFO, "formats": [*VOD_INFO["formats"], _fmt("1440p60", 1440, 60, 17000)]}
    _stub_ydl(monkeypatch, high)
    url = "https://www.twitch.tv/videos/1234567890"
    normal = livestream.inspect_source(url)
    requested = livestream.inspect_source(url, source_short_edge=2160)
    assert normal.best["format_id"] == "1080p60"
    assert requested.best["format_id"] == "1440p60"
    assert requested.preview["format_id"] == normal.preview["format_id"] == "480p"
    assert livestream.inspect_source(url, requested.summary).best == requested.best


def test_youtube_high_resolution_prefers_native_short_edge_and_pins_webm(monkeypatch):
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    def video(ident, width, height, ext="mp4", fps=60):
        return {"format_id": ident, "width": width, "height": height, "ext": ext,
                "url": f"https://cdn.googlevideo.com/{ident}", "protocol": "https",
                "vcodec": "vp9" if ext == "webm" else "avc1", "acodec": "none", "fps": fps}

    formats = [video("preview", 480, 854), video("hd", 1080, 1920), video("qhd", 1440, 2560, "webm"),
               video("uhd", 2160, 3840, "webm"), video("above", 2700, 4800, "webm"),
               {"format_id": "audio", "ext": "m4a", "protocol": "https", "vcodec": "none",
                "acodec": "aac", "url": "https://cdn.googlevideo.com/audio"}]
    info = {"id": "dQw4w9WgXcQ", "duration": 120, "formats": formats}
    _stub_ydl(monkeypatch, info, url)
    qhd = livestream.inspect_source(url, source_short_edge=1440)
    uhd = livestream.inspect_source(url, source_short_edge=2160)
    assert qhd.best["format_id"] == "qhd"
    assert uhd.best["format_id"] == "uhd"
    assert uhd.preview["format_id"] == "preview"
    assert livestream.inspect_source(url, qhd.summary).best == qhd.best
    _stub_ydl(monkeypatch, {**info, "formats": [f for f in formats if f["format_id"] != "qhd"]}, url)
    with pytest.raises(livestream.DiscoveryUnavailable, match="approved source formats"):
        livestream.inspect_source(url, qhd.summary)


def test_inspect_twitch_refuses_a_live_or_changed_vod(monkeypatch):
    _stub_ydl(monkeypatch, {**VOD_INFO, "is_live": True})
    with pytest.raises(livestream.DiscoveryUnavailable):
        livestream.inspect_source("https://www.twitch.tv/videos/1234567890")
    _stub_ydl(monkeypatch, VOD_INFO)
    with pytest.raises(livestream.DiscoveryUnavailable):
        livestream.inspect_source("https://www.twitch.tv/videos/1234567890",
                                  {"id": "v1234567890", "duration": 27395, "video_format": "1080p60",
                                   "height": 720, "audio_format": "Audio Only"})


def test_twitch_approval_uses_the_pinned_variant_when_a_higher_one_appears(monkeypatch):
    url = "https://www.twitch.tv/videos/1234567890"
    initial = {**VOD_INFO, "formats": [f for f in VOD_INFO["formats"] if f.get("height") != 1080]}
    _stub_ydl(monkeypatch, initial)
    saved = livestream.inspect_source(url).summary
    assert saved["video_format"] == "720p60"

    _stub_ydl(monkeypatch, VOD_INFO)
    assert livestream.inspect_source(url).best["format_id"] == "1080p60"
    approved = livestream.inspect_source(url, saved)
    assert approved.best["format_id"] == "720p60"
    assert approved.best["height"] == 720

    missing = {**VOD_INFO, "formats": [f for f in VOD_INFO["formats"] if f.get("format_id") != "720p60"]}
    _stub_ydl(monkeypatch, missing)
    with pytest.raises(livestream.DiscoveryUnavailable, match="approved source formats"):
        livestream.inspect_source(url, saved)


def test_inspect_twitch_without_audio_only_uses_the_smallest_variant(monkeypatch):
    info = {**VOD_INFO, "formats": [f for f in VOD_INFO["formats"] if f["format_id"] != "Audio Only"]}
    _stub_ydl(monkeypatch, info)
    assert livestream.inspect_source("https://www.twitch.tv/videos/1234567890").audio["format_id"] == "160p"


def test_twitch_section_fetches_an_hls_range_on_the_source_clock(tmp_path, monkeypatch):
    _stub_ydl(monkeypatch, VOD_INFO)
    source = livestream.inspect_source("https://www.twitch.tv/videos/1234567890")
    monkeypatch.setattr(range_media, "playlist_base", lambda url, timeout=60: 62.033)
    monkeypatch.setattr(livestream, "check_space", lambda d, b: None)
    seen = {}

    def fake_fetch_hls(url, path, start, end, *, base, height, timeout=180):
        seen.update(url=url, path=Path(path), start=start, end=end, base=base, height=height)
        return range_media.Span(Path(path), start - 8, end + 1, 1920, height), 37_000_000

    monkeypatch.setattr(range_media, "fetch_hls", fake_fetch_hls)
    span, size = source.section(tmp_path, 3, 3000.0, 3030.0, preview=False)
    assert seen["url"].endswith("/1080p60/index-dvr.m3u8") and seen["base"] == 62.033
    assert seen["path"].name == "source-3.mkv" and seen["height"] == 1080
    assert span.local(3000.0) == 8.0 and size == 37_000_000
    source.section(tmp_path, 3, 3000.0, 3030.0, preview=True)
    assert seen["url"].endswith("/480p/index-dvr.m3u8") and seen["path"].name == "proxy-3.mkv"


def test_fetch_hls_cuts_on_the_packet_clock_with_a_tight_whitelist(tmp_path, monkeypatch):
    calls = []

    @contextmanager
    def relay(url, maximum):
        assert url == "https://d1.cloudfront.net/v/index-dvr.m3u8"
        assert maximum > 10
        yield "http://127.0.0.1:7654/private/recording.m3u8", {"bytes": 10}

    def fake_run(cmd, **kw):
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"x" * 10)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(range_media.subprocess, "run", fake_run)
    monkeypatch.setattr(range_media, "hls_media", relay)
    monkeypatch.setattr(range_media, "inspect",
                        lambda path, start, end, height=None, base=0.0: range_media.Span(Path(path), 2992.0, 3031.05, 1920, 1080))
    span, size = range_media.fetch_hls("https://d1.cloudfront.net/v/index-dvr.m3u8", tmp_path / "s.mkv",
                                       3000.0, 3030.0, base=62.033, height=1080)
    cmd = calls[0]
    whitelist = cmd[cmd.index("-protocol_whitelist") + 1].split(",")
    assert "http" in whitelist and "file" not in whitelist and "https" not in whitelist
    assert cmd[cmd.index("-i") + 1] == "http://127.0.0.1:7654/private/recording.m3u8"
    assert cmd[cmd.index("-ss") + 1] == "2997.0000"
    assert cmd[cmd.index("-to") + 1] == f"{62.033 + 3031:.4f}"      # absolute: -copyts
    assert span.offset == 2992.0 and size == 10 and (tmp_path / "s.mkv").is_file()


def test_optional_hls_range_caps_attempts_and_reports_spent_bytes(tmp_path, monkeypatch):
    calls, spent = [], []

    @contextmanager
    def relay(_url, maximum, *, socket_timeout):
        assert maximum == 8000 and socket_timeout == 4
        yield "http://127.0.0.1:7654/private/recording.m3u8", {"bytes": 7000, "limited": True}

    def fake_run(cmd, **kw):
        calls.append(kw["timeout"])
        Path(cmd[-1]).write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(range_media, "hls_media", relay)
    monkeypatch.setattr(range_media.subprocess, "run", fake_run)
    dest = tmp_path / "sample.mkv"
    with pytest.raises(range_media.RangeUnavailable, match="transfer budget"):
        range_media.fetch_hls("https://d1.cloudfront.net/v/index-dvr.m3u8", dest, 21, 33,
                              base=62.033, height=480, timeout=10, bytes_limit=8000,
                              attempts=1, socket_timeout=4, on_transfer=spent.append)
    assert calls == [10] and spent == [7000]
    assert list(tmp_path.iterdir()) == []


def test_hls_relay_only_rewrites_same_origin_media_references():
    origin = "https://d1.example.net/v/index-dvr.m3u8"
    template = "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\n{}\n#EXT-X-ENDLIST\n"
    manifest, refs = range_media._media_playlist(template.format("12.ts"), origin, "/relay")
    assert refs == {"/relay/0.ts": "https://d1.example.net/v/12.ts"}
    assert b"0.ts" in manifest and b"example.net" not in manifest
    with pytest.raises(range_media.RangeUnavailable, match="outside its media origin"):
        range_media._media_playlist(template.format("https://other.example.net/v/12.ts"), origin, "/relay")


def test_inspect_with_a_base_reports_source_seconds(tmp_path, monkeypatch):
    probe = {"format": {"start_time": "3054.033", "duration": "3093.083"},
             "streams": [{"codec_type": "video", "start_time": "3054.033", "width": 1920, "height": 1080,
                          "tags": {"DURATION": "00:51:33.083000000"}},
                         {"codec_type": "audio", "start_time": "3054.059",
                          "tags": {"DURATION": "00:51:33.100000000"}}]}
    monkeypatch.setattr(range_media.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=json.dumps(probe).encode()))
    span = range_media.inspect(tmp_path / "r.mkv", 3000.0, 3030.0, height=1080, base=62.033)
    assert span.offset == pytest.approx(2992.0) and span.end == pytest.approx(3031.05)
    with pytest.raises(range_media.RangeUnavailable):
        range_media.inspect(tmp_path / "r.mkv", 3000.0, 3030.0, height=1080, base=0.0)


def test_viewer_clips_raise_the_hype_where_people_clipped():
    curve = hype_engine.viewer_curve([{"start": 100, "end": 130, "views": 5000},
                                      {"start": 110, "end": 125, "views": 20},
                                      {"start": "bad"}], 300)
    assert curve[115] > curve[105] > 0 and curve[200] == 0
    assert np.isfinite(curve).all()


@pytest.mark.parametrize(("original", "renamed"), [("Audio Only", "Audio_Only"), ("140", "140-19")])
def test_audio_track_survives_yt_dlp_format_renaming(original, renamed):
    wanted = {"format_id": original, "url": "https://example.com/selected", "acodec": "aac"}
    other = {"format_id": original, "url": "https://example.com/different", "acodec": "aac"}
    selected = {**wanted, "format_id": renamed}
    assert livestream._select_audio_track([other, selected], wanted) == selected
    assert livestream._select_audio_track([other], wanted) is None
