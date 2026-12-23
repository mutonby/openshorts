"""Uploaded media is checked and rewritten before anything reads it
(upload_media.py), and a file's length comes from its packets.

- a header claiming less than the file holds is not what gets billed or what
  decides the cut (metering.probe_file_minutes, main.cap_source_duration);
- a playlist or concat list (text that makes ffmpeg open other files) is
  refused, whatever its name;
- a picture past UPLOAD_MAX_PIXELS is refused before anything decodes it, and
  so are timestamps squeezed under their frames;
- the stored copy is an mp4/mkv under a name this code chose;
- uploads carry the reserved-minutes safety cut like URL jobs, and the checks
  are bounded per owner and per host.
"""
import asyncio
import os
import shutil
import struct
import subprocess
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

import upload_media

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")


def _make(path, seconds, size="64x36", rate=5, extra=(), audio=False):
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000"]
    cmd += ["-t", str(seconds), "-c:v", "mpeg4", *(["-c:a", "pcm_s16le"] if audio else []),
            *extra, str(path)]
    subprocess.run(cmd, check=True)
    return str(path)


def _claim_mkv_duration(path, fake_seconds):
    """Rewrite a Matroska file's declared Segment duration (EBML 0x4489)."""
    b = bytearray(open(path, "rb").read())
    idx = b.find(b"\x44\x89")
    size = b[idx + 2]
    assert size in (0x88, 0x84)
    if size == 0x88:
        b[idx + 3:idx + 11] = struct.pack(">d", fake_seconds * 1000.0)
    else:
        b[idx + 3:idx + 7] = struct.pack(">f", fake_seconds * 1000.0)
    open(path, "wb").write(b)


@pytest.fixture()
def lying_mkv(tmp_path):
    path = _make(tmp_path / "long.mkv", 150)
    _claim_mkv_duration(path, 10)
    return path


class TestCodecs:
    """Only codecs cameras, phones, recorders and editors write are read."""

    @staticmethod
    def _v(name, cover=0):
        return {"codec_type": "video", "codec_name": name, "disposition": {"attached_pic": cover}}

    @staticmethod
    def _a(name=None):
        return {"codec_type": "audio", **({"codec_name": name} if name else {})}

    @pytest.mark.parametrize("video", ["h264", "hevc", "av1", "vp8", "vp9", "mpeg4", "mpeg2video",
                                       "prores", "mjpeg", "dnxhd", "wmv3", "vc1", "flv1", "dvvideo",
                                       "png", "jpeg2000", "v210", "cinepak", "qtrle"])
    def test_usual_exports_pass(self, video):
        for audio in ("aac", "mp3", "opus", "pcm_s16le", "pcm_f32le", "ac3", "alac", "wmav2"):
            upload_media.check_codecs([self._v(video), self._a(audio)])

    def test_cover_art_and_extra_tracks_do_not_matter(self):
        upload_media.check_codecs([self._a("mp3"), self._v("png", cover=1)])
        # A second audio track nothing here can name (spatial audio of a phone),
        # timecode and subtitle tracks.
        upload_media.check_codecs([self._v("hevc"), self._a("aac"), self._a(),
                                   {"codec_type": "data"}, {"codec_type": "subtitle",
                                                            "codec_name": "mov_text"}])

    @pytest.mark.parametrize("streams", [
        [{"codec_type": "video", "codec_name": "ffv1"}],
        [{"codec_type": "video"}],
        [{"codec_type": "video", "codec_name": "h264"}, {"codec_type": "video", "codec_name": "ffv1"}],
        [{"codec_type": "video", "codec_name": "h264"}, {"codec_type": "audio", "codec_name": "cook"}],
    ])
    def test_anything_else_is_refused(self, streams):
        with pytest.raises(upload_media.Refused) as e:
            upload_media.check_codecs(streams)
        assert e.value.status == 415 and "export it" in str(e.value)

    @needs_ffmpeg
    @pytest.mark.parametrize("codec,ext", [("png", ".mov"), ("qtrle", ".mov"), ("v210", ".mov"),
                                           ("cinepak", ".mov"), ("jpeg2000", ".mxf")])
    def test_editing_exports_are_stored(self, tmp_path, codec, ext):
        src = _make(tmp_path / ("in" + ext), 2, size="64x48", rate=25, extra=("-c:v", codec))
        out = upload_media.normalize(src, str(tmp_path / "out"))
        assert out["video"] == [(64, 48)] and abs(out["seconds"] - 2) < 0.1

    @needs_ffmpeg
    def test_an_upload_and_a_link_are_checked_alike(self, tmp_path):
        import ssrf_guard
        good = _make(tmp_path / "good.mkv", 1, audio=True)
        upload_media.inspect(good)
        ssrf_guard.assert_plain_media_file(good)
        rare = _make(tmp_path / "rare.mkv", 1, extra=("-c:v", "ffv1"))
        with pytest.raises(upload_media.Refused):
            upload_media.normalize(rare, str(tmp_path / "out"))
        assert os.path.exists(rare) and not os.path.exists(tmp_path / "out.mkv")
        with pytest.raises(ValueError):
            ssrf_guard.assert_plain_media_file(rare)


class TestStoredName:
    def test_known_extensions_are_kept_lowercase(self):
        assert upload_media.stored_name("Talk.MOV") == "Talk.mov"
        assert upload_media.stored_name("a.webm") == "a.webm"

    def test_anything_else_becomes_mp4(self):
        assert upload_media.stored_name("talk.m3u8") == "talk.mp4"
        assert upload_media.stored_name("list.ffconcat") == "list.mp4"
        assert upload_media.stored_name("noext") == "noext.mp4"
        assert upload_media.stored_name("") == "upload.mp4"


@needs_ffmpeg
class TestLength:
    def test_header_lie_is_measured_from_the_packets(self, lying_mkv):
        assert upload_media.header_seconds(lying_mkv) == pytest.approx(10, abs=1)
        assert upload_media.media_seconds(lying_mkv) == pytest.approx(150, abs=2)

    def test_metering_bills_the_packets(self, lying_mkv):
        metering = pytest.importorskip("cloud.metering")
        assert metering.probe_file_minutes(lying_mkv) == pytest.approx(2.5, abs=0.05)

    def test_rewritten_copy_has_an_honest_header(self, lying_mkv, tmp_path):
        out = upload_media.normalize(lying_mkv, str(tmp_path / "checked"))
        assert out["path"].endswith(".mp4") and os.path.exists(out["path"])
        assert not os.path.exists(lying_mkv)
        assert out["seconds"] == pytest.approx(150, abs=2)
        assert upload_media.header_seconds(out["path"]) == pytest.approx(150, abs=2)

    def test_limit_cuts_the_copy(self, tmp_path):
        src = _make(tmp_path / "a.mov", 20, audio=True)
        out = upload_media.normalize(src, str(tmp_path / "b"), limit_seconds=5)
        assert out["seconds"] == pytest.approx(5, abs=0.6)

    def test_cap_source_duration_cuts_a_lying_header(self, lying_mkv):
        main = pytest.importorskip("main")
        main.cap_source_duration(lying_mkv, 1, safety=True)
        assert upload_media.media_seconds(lying_mkv) == pytest.approx(60, abs=2)

    def test_cap_source_duration_leaves_an_honest_short_file(self, tmp_path):
        main = pytest.importorskip("main")
        path = _make(tmp_path / "short.mkv", 40)
        before = os.path.getsize(path)
        main.cap_source_duration(path, 1, safety=True)
        assert os.path.getsize(path) == before


@needs_ffmpeg
class TestRefused:
    @pytest.mark.parametrize("name", ["talk.m3u8", "talk.mp4"])
    def test_hls_playlist(self, tmp_path, name):
        other = _make(tmp_path / "someone_else.mkv", 4)
        playlist = tmp_path / name
        playlist.write_text("#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:4.0,\n"
                            f"{other}\n#EXT-X-ENDLIST\n")
        with pytest.raises(upload_media.Refused):
            upload_media.normalize(str(playlist), str(tmp_path / "out"))
        assert not [p for p in os.listdir(tmp_path) if p.startswith("out")]
        assert os.path.exists(playlist)  # left to the caller

    def test_concat_list(self, tmp_path):
        other = _make(tmp_path / "someone_else.mkv", 4)
        listing = tmp_path / "talk.mp4"
        listing.write_text(f"ffconcat version 1.0\nfile '{other}'\n")
        with pytest.raises(upload_media.Refused):
            upload_media.inspect(str(listing))

    def test_not_media(self, tmp_path):
        junk = tmp_path / "x.mp4"
        junk.write_bytes(b"\x00" * 4096)
        with pytest.raises(upload_media.Refused):
            upload_media.normalize(str(junk), str(tmp_path / "out"))

    def test_picture_past_the_pixel_cap(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_media, "MAX_PIXELS", 64 * 64)
        src = _make(tmp_path / "big.mkv", 2, size="320x240")
        with pytest.raises(upload_media.Refused) as e:
            upload_media.normalize(src, str(tmp_path / "out"))
        assert e.value.status == 413

    def test_png_frames_past_the_cap_are_not_decoded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_media, "MAX_PIXELS", 64 * 64)
        src = _make(tmp_path / "big.mkv", 1, size="320x240", rate=1, extra=("-c:v", "png"))
        with pytest.raises(upload_media.Refused) as e:
            upload_media.inspect(src)
        assert e.value.status == 413

    def test_timestamps_squeezed_under_the_frames(self, tmp_path):
        src = _make(tmp_path / "fast.mkv", 120, rate=25, extra=("-bsf:v", "setts=ts=PTS/100"))
        with pytest.raises(upload_media.Refused):
            upload_media.normalize(src, str(tmp_path / "out"))


# --------------------------------------------------------------------------- #
# The API surface
# --------------------------------------------------------------------------- #
app_module = pytest.importorskip("app")


def _call(method, path, **kw):
    async def _do():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            return await getattr(c, method)(path, **kw)
    return asyncio.run(_do())


@pytest.fixture()
def dirs(tmp_path, monkeypatch):
    out_root, up_root = tmp_path / "output", tmp_path / "uploads"
    out_root.mkdir()
    up_root.mkdir()
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(out_root))
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(up_root))
    monkeypatch.setattr(app_module, "jobs", {})
    monkeypatch.setattr(app_module, "pending_uploads", {})
    monkeypatch.setattr(app_module, "job_queue", asyncio.PriorityQueue())
    return SimpleNamespace(out=out_root, up=up_root)


def test_create_upload_stores_an_allowed_extension(dirs):
    resp = _call("post", "/api/uploads", json={"filename": "talk.m3u8"})
    slot = app_module.pending_uploads[resp.json()["upload_id"]]
    assert slot["filename"] == "talk.mp4"


@needs_ffmpeg
def test_put_refuses_a_playlist_and_keeps_nothing(dirs, tmp_path):
    other = _make(tmp_path / "victim.mkv", 4)
    upload_id = _call("post", "/api/uploads", json={"filename": "talk.mp4"}).json()["upload_id"]
    body = f"#EXTM3U\n#EXTINF:4.0,\n{other}\n#EXT-X-ENDLIST\n".encode()
    resp = _call("put", f"/api/uploads/{upload_id}", content=body)
    assert resp.status_code == 400
    assert app_module.pending_uploads[upload_id]["complete"] is False
    assert os.listdir(dirs.up) == []


@needs_ffmpeg
def test_put_reports_the_measured_length(dirs, tmp_path):
    src = _make(tmp_path / "long.mkv", 150)
    _claim_mkv_duration(src, 10)
    upload_id = _call("post", "/api/uploads", json={"filename": "talk.mkv"}).json()["upload_id"]
    resp = _call("put", f"/api/uploads/{upload_id}", content=open(src, "rb").read())
    assert resp.status_code == 200, resp.text
    assert resp.json()["duration_seconds"] == pytest.approx(150, abs=2)
    slot = app_module.pending_uploads[upload_id]
    assert slot["path"].endswith(".mp4") and os.listdir(dirs.up) == [os.path.basename(slot["path"])]


def test_uploaded_file_gets_the_reserved_minutes_cut(dirs, monkeypatch):
    def fake_normalize(src, dest_stem, limit_seconds=None):
        os.replace(src, dest_stem + ".mp4")
        return {"path": dest_stem + ".mp4", "seconds": 150.0, "video": [(64, 36)]}

    async def fake_reserve(request, url, input_path, job_id, **kw):
        request.state.reserved_minutes = 3
        return "u1", 2, None, "creator", None

    monkeypatch.setattr(app_module.upload_media, "normalize", fake_normalize)
    monkeypatch.setattr(app_module, "reserve_process_minutes", fake_reserve)
    resp = _call("post", "/api/process", headers={"X-Gemini-Key": "k"},
                 files={"file": ("talk.mp4", b"x" * 4096, "video/mp4")},
                 data={"acknowledged": "true"})
    assert resp.status_code == 200, resp.text
    job = app_module.jobs[resp.json()["job_id"]]
    assert job["env"]["SOURCE_CAP_MINUTES"] == "3"


class TestCheckBounds:
    def test_one_owner_cannot_fan_out(self, monkeypatch):
        monkeypatch.setattr(app_module, "_upload_checks_by_owner",
                            {"user:u1": app_module.UPLOAD_CHECKS_PER_OWNER})
        with pytest.raises(HTTPException) as e:
            asyncio.run(app_module._checked_upload("a", "b", "user:u1"))
        assert e.value.status_code == 429

    def test_busy_host_answers_503_and_frees_the_owner(self, monkeypatch):
        monkeypatch.setattr(app_module, "_upload_checks_by_owner", {})
        monkeypatch.setattr(app_module, "UPLOAD_CHECK_WAIT_SECONDS", 0.05)

        async def run():
            monkeypatch.setattr(app_module, "_upload_check_slots", asyncio.Semaphore(0))
            await app_module._checked_upload("a", "b", "user:u1")
        with pytest.raises(HTTPException) as e:
            asyncio.run(run())
        assert e.value.status_code == 503
        assert app_module._upload_checks_by_owner == {}

    def test_refusal_keeps_its_status(self, monkeypatch):
        monkeypatch.setattr(app_module, "_upload_checks_by_owner", {})

        def refuse(*a, **k):
            raise upload_media.Refused("too big", status=413)
        monkeypatch.setattr(app_module.upload_media, "normalize", refuse)

        async def run():
            monkeypatch.setattr(app_module, "_upload_check_slots", asyncio.Semaphore(1))
            await app_module._checked_upload("a", "b", "user:u1")
        with pytest.raises(HTTPException) as e:
            asyncio.run(run())
        assert e.value.status_code == 413
