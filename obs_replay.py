"""Import explicitly marked OBS replays from the local filesystem."""

from contextlib import contextmanager
from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import time
import uuid

import candidate_review


SCRIPT = Path(__file__).resolve().parent / "integrations" / "obs" / "openshorts-replay.lua"
MARKER_SUFFIX = ".openshorts-replay.json"
PREVIEW_FILE = ".obs-preview.mp4"
_FORMATS = {".mkv": "matroska", ".mp4": "mov", ".mov": "mov", ".flv": "flv", ".ts": "mpegts"}
_BLOCK = 1024 * 1024


class ReplayError(ValueError):
    pass


@dataclass(frozen=True)
class Capture:
    job_id: str
    filename: str
    marked_at: int
    pre_roll: int
    post_roll: int
    save_delay: float
    trigger: str = "manual"
    chat: dict[str, int | float] | None = None
    gameplay: dict[str, str | float] | None = None

    @property
    def title(self):
        return candidate_review.text(Path(self.filename).stem, 100) or "OBS replay"


def inbox(output_dir):
    configured = os.environ.get("OPENSHORTS_OBS_REPLAY_DIR")
    return Path(configured).absolute() if configured else Path(output_dir).resolve() / ".obs-replays"


def is_project(directory):
    preview = Path(directory, PREVIEW_FILE)
    return not preview.is_symlink() and preview.is_file()


def dismissed(output_dir, job_id):
    marker = Path(output_dir, ".obs-dismissed", job_id)
    return not marker.is_symlink() and marker.is_file()


def set_dismissed(output_dir, job_id, value):
    with _open_inbox(Path(output_dir, ".obs-dismissed")) as fd:
        if value:
            marker = os.open(job_id, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, mode=0o600, dir_fd=fd)
            os.close(marker)
        else:
            try:
                os.unlink(job_id, dir_fd=fd)
            except FileNotFoundError:
                pass


@contextmanager
def _open_inbox(directory):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _open_file(directory_fd, name):
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ReplayError("The replay or its marker is not a regular saved file.")
        yield handle, info


def _read_capture(directory_fd, marker):
    filename = marker.removesuffix(MARKER_SUFFIX)
    if Path(filename).suffix.lower() not in _FORMATS:
        return None
    try:
        filename.encode("utf-8")
        with _open_file(directory_fd, marker) as (handle, info):
            if info.st_size > 2048:
                return None
            data = json.loads(handle.read(2048))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        return None
    marked_at, pre, post, delay = (data.get(key) for key in ("marked_at", "pre_roll", "post_roll", "save_delay"))
    if (type(marked_at) is not int or not 0 < marked_at <= 4_102_444_800 or type(pre) is not int or not 5 <= pre <= 120
            or type(post) is not int or not 0 <= post <= 30 or type(delay) not in (int, float) or not 0 <= delay <= 90):
        return None
    job_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"openshorts/obs-replay/{filename}/{marked_at}"))
    trigger = data.get("trigger") if data.get("trigger") in ("voice", "chat", "gameplay") else "manual"
    chat = None
    gameplay = None
    if trigger == "chat":
        viewers, requests, baseline = (data.get(key) for key in ("chatters", "clip_requests", "baseline"))
        if (type(viewers) is not int or not 3 <= viewers <= 4096 or type(requests) is not int or not 0 <= requests <= viewers
                or type(baseline) not in (int, float) or not 0 <= baseline <= 4096):
            return None
        chat = {"chatters": viewers, "clip_requests": requests, "baseline": baseline}
    if trigger == "gameplay":
        event, rise = data.get("event"), data.get("audio_rise_db")
        if (event not in ("defeat", "pursuit_impact") or type(rise) not in (int, float)
                or not (rise == 0 if event == "defeat" else 6 <= rise <= 150)):
            return None
        gameplay = {"profile": "gta_vi", "event": event, "audio_rise_db": rise}
    return Capture(job_id, filename, marked_at, pre, post, delay, trigger, chat, gameplay)


def _markers(directory_fd):
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            if entry.name.endswith(MARKER_SUFFIX) and entry.is_file(follow_symlinks=False):
                yield entry.name


def recent(directory, limit=40, *, include=None):
    with _open_inbox(directory) as fd:
        captures = (capture for marker in _markers(fd) if (capture := _read_capture(fd, marker)))
        if include is not None:
            captures = filter(include, captures)
        return heapq.nlargest(limit, captures, key=lambda item: (item.marked_at, item.filename))


def find(directory, job_id):
    with _open_inbox(directory) as fd:
        for marker in _markers(fd):
            capture = _read_capture(fd, marker)
            if capture and capture.job_id == job_id:
                return capture
    return None


def _copy_source(directory, name, target, max_bytes):
    with _open_inbox(directory) as fd, _open_file(fd, name) as (source, info):
        if info.st_size > max_bytes:
            raise ReplayError("This replay is larger than the upload limit. Shorten the OBS buffer or lower its bitrate.")
        with target.open("wb") as output:
            remaining = info.st_size
            while remaining > 0:
                block = source.read(min(_BLOCK, remaining))
                if not block:
                    raise ReplayError("The OBS replay changed while it was being read. Try again after OBS finishes saving.")
                output.write(block)
                remaining -= len(block)
        if os.fstat(source.fileno()).st_mtime_ns != info.st_mtime_ns:
            raise ReplayError("The OBS replay changed while it was being read. Try again after OBS finishes saving.")


def _media_info(source, demuxer):
    response = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", demuxer,
        "-show_entries", "format=duration:stream=codec_type,codec_name,pix_fmt", "-of", "json", str(source),
    ], check=True, capture_output=True, timeout=15)
    data = json.loads(response.stdout)
    duration = float(data.get("format", {}).get("duration", "nan"))
    streams = data.get("streams", [])
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if video is None or not math.isfinite(duration) or duration <= 0:
        raise ReplayError("OBS did not save a playable video. Check the recording format and replay buffer.")
    return duration, video, audio


def _make_preview(source, demuxer, preview, video, audio):
    video_args = ["-c:v", "copy"]
    if video.get("codec_name") != "h264" or video.get("pix_fmt") not in {"yuv420p", "yuvj420p"}:
        video_args = ["-vf", "scale='min(iw,854)':'min(ih,480)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                      "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-threads", "2"]
    audio_args = ["-c:a", "copy" if not audio or audio.get("codec_name") == "aac" else "aac"]
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-f", demuxer, "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?", *video_args, *audio_args, "-map_metadata", "-1", "-map_chapters", "-1",
        "-movflags", "+faststart", str(preview),
    ], check=True, capture_output=True, timeout=120)


def prepare(directory, staging, capture, max_bytes):
    """Stage an independent source and a browser preview before publishing the review."""
    suffix = Path(capture.filename).suffix.lower()
    source = Path(staging, ".obs-recording" + suffix)
    try:
        _copy_source(directory, capture.filename, source, max_bytes)
    except OSError as exc:
        raise ReplayError("The OBS recording is unavailable. Keep the saved file beside its marker and try again.") from exc
    try:
        duration, video, audio = _media_info(source, _FORMATS[suffix])
    except (ValueError, subprocess.SubprocessError) as exc:
        raise ReplayError("The saved OBS recording could not be read. Check that OBS finished saving it.") from exc

    anchor = max(0.0, duration - capture.save_delay)
    start = round(max(0.0, anchor - capture.pre_roll), 3)
    end = min(duration, round(min(duration, anchor + capture.post_roll), 3))
    if duration < capture.save_delay - 0.2 or end - start < min(5, duration) - 0.001:
        raise ReplayError("The replay buffer did not have enough video around the marker. Let the OBS buffer fill and try again.")
    try:
        _make_preview(source, _FORMATS[suffix], Path(staging, PREVIEW_FILE), video, audio)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ReplayError("The OBS recording could not be prepared for browser playback.") from exc

    point = {"kind": "obs", "time": min(duration, round(anchor, 3)), "start": start, "end": end,
             "trigger": capture.trigger}
    if capture.chat:
        point["chat"] = capture.chat
    if capture.gameplay:
        point["gameplay"] = capture.gameplay
    plan = {
        "source_video": source.name, "source_duration": duration, "source_offset": 0,
        "framing_method": "gameplay", "output_format": "vertical", "title": capture.title,
        "transcript": {"segments": [], "coverage": []},
        "obs_replay": {"marked_at": capture.marked_at, "pre_roll": round(max(0, anchor - start), 2),
                       "post_roll": round(max(0, end - anchor), 2), "has_audio": bool(audio),
                       "ready_at": round(time.time(), 3)},
        "signals": {"source": {"title": capture.title}, "obs": [point]},
        "shorts": [{"start": start, "end": end, "video_title_for_youtube_short": capture.title,
                    "manual_marker": point, "assessment": {"verdict": "review", "ratings": {}}}],
    }
    candidate_review.write(staging, plan)
    return plan
