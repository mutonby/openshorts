"""Checks every uploaded video before anything else reads it, and measures how
long a media file really is.

An upload is a file a stranger wrote, and every stage after this one (the
metering probe, ffmpeg, OpenCV, the clip editor) trusts it. Before this module
three things went through unchecked:

* **What the container says about its own length.** ffprobe's
  ``format=duration`` and OpenCV's frame count read the header, which a client
  can set to anything: an hour of video that says "60 s" was billed a minute.
  ``stream_seconds`` reads every packet instead (a stream copy into nothing,
  disk-bound), and the canonical file this module writes has a header made by
  our own muxer from those packets.
* **Which demuxer opens it.** A playlist (HLS, concat, ...) is a text file
  that tells ffmpeg to open other files, local ones included. Only single-file
  containers are read here (``-format_whitelist``), only from the local file
  itself (``-protocol_whitelist file``), and the stored copy is remuxed into
  mp4 (or Matroska when mp4 cannot hold its codecs) under a name this code
  chose, so no later reader can probe it as anything else.
* **How big its pictures are.** A few MB of 16000x16000 frames cost gigabytes
  in every decoder that touches them. Decoding stops at ``MAX_PIXELS``
  (ffmpeg's ``-max_pixels``) and such a stream is refused.

Only the first video stream (cover art aside) and the first audio stream are
kept: nothing downstream reads the others.
"""
import json
import os
import subprocess


def _env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


# Single-file demuxers only: none of them opens another file or URL by itself.
# (A playlist, a concat list or an image sequence would.)
SINGLE_FILE_FORMATS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,avi,flv,"
                       "asf,mxf,mp3,wav,aac,ogg,flac")

# Extensions an upload may be stored under while it is checked. Anything
# else is stored as .mp4 (the content decides the demuxer, not the name).
ALLOWED_EXTENSIONS = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".ts", ".mts",
                      ".m2ts", ".mpg", ".mpeg", ".flv", ".wmv", ".asf", ".3gp", ".3g2",
                      ".mxf", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".flac")

# 4096x2304 (above UHD and DCI 4K). The clips come out at 1080p at most.
MAX_PIXELS = _env_int("UPLOAD_MAX_PIXELS", 4096 * 2304)
MAX_SIDE = _env_int("UPLOAD_MAX_SIDE", 8192)
MAX_VIDEO_STREAMS = _env_int("UPLOAD_MAX_VIDEO_STREAMS", 4)
MAX_STREAMS = _env_int("UPLOAD_MAX_STREAMS", 32)
# Video packets per second of runtime. Slow-motion phone footage is 240.
MAX_FPS = _env_int("UPLOAD_MAX_FPS", 300)
PROBE_TIMEOUT = _env_int("UPLOAD_PROBE_TIMEOUT_SECONDS", 60)
REMUX_TIMEOUT = _env_int("UPLOAD_REMUX_TIMEOUT_SECONDS", 900)
MEASURE_TIMEOUT = _env_int("MEDIA_MEASURE_TIMEOUT_SECONDS", 600)


class Refused(ValueError):
    """The upload is not something this service reads. ``str(e)`` is safe to
    show the client."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _input_args(path, formats=True):
    args = ["-protocol_whitelist", "file"]
    if formats:
        args += ["-format_whitelist", SINGLE_FILE_FORMATS]
    # Bounds the frames ffprobe/ffmpeg decode while reading the stream info.
    args += ["-max_pixels", str(MAX_PIXELS), "-threads", "1"]
    # "file:" so a name can never be read as another protocol or an option.
    return args + ["-i", "file:" + os.path.abspath(path)]


def stored_name(name, default_ext=".mp4"):
    """``name`` with an extension from ALLOWED_EXTENSIONS (``default_ext`` when
    it has another one, or none)."""
    stem, ext = os.path.splitext(name or "")
    if ext.lower() in ALLOWED_EXTENSIONS:
        return (stem or "upload") + ext.lower()
    return (stem if ext else name or "upload") + default_ext


def inspect(path):
    """The streams of ``path`` as ffprobe reads them with the upload limits.

    Raises Refused for a file that is not a single-file container, has no
    audio or video, carries too many streams, or a picture past MAX_PIXELS /
    MAX_SIDE. Returns ``{"format", "video": [(w, h)], "audio": n}``.
    """
    cmd = ["ffprobe", "-v", "error", *_input_args(path)[:-2],
           "-show_entries",
           "format=format_name:stream=index,codec_type,width,height:stream_disposition=attached_pic",
           "-of", "json", "file:" + os.path.abspath(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise Refused("The upload could not be read in time.")
    if proc.returncode != 0:
        raise Refused("The upload is not a readable video file.")
    try:
        info = json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    except ValueError:
        raise Refused("The upload is not a readable video file.")
    streams = info.get("streams") or []
    if len(streams) > MAX_STREAMS:
        raise Refused("The upload has too many streams.")
    video, audio = [], 0
    for s in streams:
        kind = s.get("codec_type")
        if kind == "audio":
            audio += 1
        elif kind == "video" and not (s.get("disposition") or {}).get("attached_pic"):
            try:
                w, h = int(s.get("width") or 0), int(s.get("height") or 0)
            except (TypeError, ValueError):
                w = h = 0
            video.append((w, h))
    if not video and not audio:
        raise Refused("The upload is not a readable video file.")
    if len(video) > MAX_VIDEO_STREAMS:
        raise Refused("The upload has too many video streams.")
    for w, h in video:
        if w <= 0 or h <= 0 or w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
            # 0x0 is what ffprobe reports when -max_pixels stopped the decoder.
            raise Refused("The video's resolution is too large: export it at 4K or "
                          "lower and upload it again.", status=413)
    return {"format": (info.get("format") or {}).get("format_name", ""),
            "video": video, "audio": audio}


def _progress(text):
    """Last ``frame`` and ``out_time_us`` of ffmpeg's ``-progress`` output."""
    frames, out_us = 0, 0
    for line in (text or "").splitlines():
        key, _, val = line.partition("=")
        try:
            if key == "frame":
                frames = int(val)
            elif key == "out_time_us":
                out_us = int(val)
        except ValueError:
            continue
    return frames, max(0, out_us) / 1_000_000.0


def stream_seconds(path, timeout=None, formats=True):
    """``(seconds, video_frames)`` of ``path`` measured from its packets, not
    its header: every packet of the first video and audio stream is read
    (stream copy into the null muxer, no decoding). Raises on failure."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", *_input_args(path, formats),
           "-map", "0:V:0?", "-map", "0:a:0?", "-dn", "-sn", "-c", "copy",
           "-progress", "pipe:1", "-nostats", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout or MEASURE_TIMEOUT)
    if proc.returncode != 0:
        raise RuntimeError("could not read the media's packets")
    frames, seconds = _progress(proc.stdout.decode("utf-8", "replace"))
    return seconds, frames


def header_seconds(path, formats=True):
    """The duration the container declares (0.0 when it declares none)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", *_input_args(path, formats)[:-2],
         "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
         "file:" + os.path.abspath(path)],
        capture_output=True, timeout=PROBE_TIMEOUT)
    if out.returncode != 0:
        raise RuntimeError("could not read the media's duration")
    try:
        return max(0.0, float(out.stdout.decode().strip() or 0))
    except ValueError:
        return 0.0


def media_seconds(path, formats=True):
    """How long ``path`` runs, for billing and cuts: the longer of what its
    header says and what its packets say, so a header claiming less than the
    file holds does not count. Raises when neither can be read."""
    header = None
    try:
        header = header_seconds(path, formats)
    except Exception:
        pass
    try:
        measured, _ = stream_seconds(path, formats=formats)
    except Exception:
        if header is None:
            raise
        measured = 0.0
    return max(header or 0.0, measured)


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def normalize(src, dest_stem, limit_seconds=None):
    """Check the upload at ``src`` and rewrite it as ``dest_stem`` + ``.mp4``
    (``.mkv`` when mp4 cannot hold its codecs), at most ``limit_seconds`` long.

    Returns ``{"path", "seconds", "video"}``; ``seconds`` is measured from the
    packets of the rewritten file. ``src`` is deleted once the copy exists
    (unless it is that path); on Refused it is left for the caller."""
    info = inspect(src)
    limit = []
    if limit_seconds:
        limit = ["-t", f"{float(limit_seconds):.3f}"]
    last_err = ""
    for fmt, ext, extra in (("mp4", ".mp4", ["-movflags", "+faststart"]),
                            ("matroska", ".mkv", [])):
        dest = dest_stem + ext
        tmp = dest_stem + ".check" + ext
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", *_input_args(src),
               "-map", "0:V:0?", "-map", "0:a:0?", "-dn", "-sn",
               "-c", "copy", *limit, "-progress", "pipe:1", "-nostats", *extra,
               "-f", fmt, "file:" + os.path.abspath(tmp)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=REMUX_TIMEOUT)
        except subprocess.TimeoutExpired:
            _remove(tmp)
            raise Refused("The upload took too long to read.")
        if proc.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            last_err = proc.stderr.decode("utf-8", "replace")[-300:]
            _remove(tmp)
            continue
        frames, seconds = _progress(proc.stdout.decode("utf-8", "replace"))
        try:
            seconds = max(seconds, header_seconds(tmp))
        except Exception:
            pass
        if seconds <= 0:
            _remove(tmp)
            raise Refused("The upload is not a readable video file.")
        if info["video"] and frames / seconds > MAX_FPS:
            _remove(tmp)
            raise Refused("The upload's timestamps do not match its frames.")
        os.replace(tmp, dest)
        if os.path.abspath(src) != os.path.abspath(dest):
            _remove(src)
        return {"path": dest, "seconds": seconds, "video": info["video"]}
    print(f"⚠️ Upload remux failed: {last_err.strip()[:300]}")
    raise Refused("The upload is not a readable video file.")
