"""Audio-first discovery for completed YouTube and Twitch recordings."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, suppress
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from threading import Event, Lock
import time
from urllib.parse import urlsplit

import chat_hype
from download_progress import DownloadProgress, twitch_hls_options
import highlight_context
import highlight_signals
from jsonfile import write_json_atomic
import range_media
import source_cache
import twitch_signals
import youtube_io


class DiscoveryUnavailable(RuntimeError):
    pass


class DiscoveryDownloadInterrupted(DiscoveryUnavailable):
    pass


def enabled():
    return os.environ.get("HIGHLIGHT_DISCOVERY_ENABLED", "").strip() == "1"


def youtube_url(url):
    vid = source_cache.video_id(url)
    if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
        return f"https://www.youtube.com/watch?v={vid}"
    return None


def twitch_url(url):
    """The canonical https://www.twitch.tv/videos/<id> of a Twitch VOD link."""
    vod = twitch_signals.parse_vod_id(url)
    return f"https://www.twitch.tv/videos/{vod}" if vod and vod.isdigit() else None


def staged_url(url):
    """The canonical URL of a recording audio-first discovery supports (a
    YouTube video or a Twitch VOD), else None."""
    return youtube_url(url) or twitch_url(url)


# Twitch serves VOD playlists and segments from these CDNs (CloudFront today).
TWITCH_MEDIA_HOSTS = (".cloudfront.net", ".ttvnw.net", ".jtvnw.net", ".akamaized.net")


def _twitch_track_url(track):
    url = track.get("url", "")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or not host.endswith(TWITCH_MEDIA_HOSTS)
            or parsed.username or parsed.password or parsed.port not in (None, 443)
            or not parsed.path.endswith(".m3u8")):
        raise DiscoveryUnavailable("The stream's media does not use a supported HTTPS host.")
    return url


def workspace(directory):
    path = Path(directory, ".highlight")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def preview_file(directory, candidate_id, revision=0):
    suffix = f"-{revision}" if revision else ""
    return Path(directory, ".highlight", f"preview-{candidate_id}{suffix}.mp4")


def retained_audio(directory, metadata):
    """Find the audio-only discovery input, including recordings made by older builds."""
    folder = Path(directory, ".highlight")
    name = metadata.get("audio_file") if isinstance(metadata, dict) else None
    if isinstance(name, str) and re.fullmatch(r"audio(?:-[a-zA-Z0-9-]+)?\.[a-zA-Z0-9]+", name):
        audio = folder / name
        if audio.is_file():
            return audio
    language = (metadata or {}).get("audio_language")
    stem = f"audio-{language}" if isinstance(language, str) and re.fullmatch(r"[a-zA-Z0-9-]+", language) else "audio"
    legacy = [item for item in folder.glob(f"{stem}.*") if item.is_file()
              and item.suffix.lower() in {".m4a", ".mp4", ".webm", ".mkv", ".opus", ".ogg", ".aac", ".ts", ".mp3"}]
    return legacy[0] if len(legacy) == 1 else None


def first_preview_file(directory):
    return Path(directory, ".highlight", "first-preview.mp4")


def first_preview(directory):
    video = first_preview_file(directory)
    try:
        with video.with_suffix(".json").open() as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or not video.is_file():
            return None
        start, end, offset, seconds = (data.get(name) for name in ("start", "end", "offset", "seconds"))
        if all(type(value) in (int, float) and 0 <= value < math.inf for value in (start, end, offset, seconds)) and start < end:
            return data
    except (OSError, ValueError):
        return None


def first_export_plan(directory):
    import candidate_review

    preview = first_preview(directory)
    if not preview or preview.get("can_export") is not True:
        return None
    plan = candidate_review.read(first_preview_file(directory).parent)
    if plan and isinstance(plan.get("deferred"), dict) and len(plan["shorts"]) == 1:
        clip = plan["shorts"][0]
        if (clip["start"], clip["end"], clip["preview_slot"]) == (preview["start"], preview["end"], 1):
            return plan
    return None


def _first_preview_publisher(directory, job_started, metadata, duration, output_format, framing_method):
    """Publish one immutable source range, independent of final rank and slot reuse."""
    import candidate_review
    import review_transcript

    ready = first_preview(directory)
    lock = Lock()

    def save(slot, clip, transcript):
        nonlocal ready
        if ready:
            return
        source = preview_file(directory, slot)
        dest = first_preview_file(directory)
        temp = dest.with_suffix(".partial.mp4")
        preview = {
            "start": clip["start"], "end": clip["end"],
            "offset": round(clip["start"] - clip.get("preview_origin", clip["start"]), 3),
            "title": candidate_review.text(clip.get("video_title_for_youtube_short"), 100),
            "supported": clip["assessment"]["verdict"] == "supported",
            "seconds": round(time.monotonic() - job_started, 2),
        }
        try:
            temp.unlink(missing_ok=True)
            try:
                temp.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, temp)
            temp.replace(dest)
            start, end = preview["start"], preview["end"]
            try:
                candidate_review.write(dest.parent, {
                    "source_video": ".audio-first", "source_duration": duration, "source_offset": 0,
                    "shorts": [{**clip, "preview_slot": 1}], "deferred": metadata,
                    "transcript": review_transcript.excerpt(transcript, start, end, duration),
                    "output_format": output_format, "framing_method": framing_method,
                })
                preview["can_export"] = True
            except OSError as exc:
                print(f"Could not save an export plan for the early preview ({type(exc).__name__}).", flush=True)
            write_json_atomic(dest.with_suffix(".json"), preview)
        except OSError as exc:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
            print(f"Could not retain the first candidate preview ({type(exc).__name__}).", flush=True)
            return
        ready = preview
        print(f"First candidate preview ready after {ready['seconds']:.1f}s.", flush=True)

    def publish(slot, clip, transcript):
        with lock:
            save(slot, clip, transcript)

    return publish


def original_file(directory, candidate_id):
    return Path(directory, ".highlight", f"source-{candidate_id}.mkv")


def _track_url(track):
    url = track.get("url", "")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or not host.endswith(".googlevideo.com")
            or parsed.username or parsed.password or parsed.port not in (None, 443)):
        raise DiscoveryUnavailable("The extracted media does not use a supported HTTPS video host.")
    return url


def _video_formats(info):
    return [f for f in info.get("formats", [])
            if isinstance(f.get("height"), int) and f["height"] > 0
            and f.get("vcodec") not in (None, "none")]


def _seekable(track, *, video_webm=False):
    extensions = ("mp4", "m4a", "webm") if video_webm else ("mp4", "m4a")
    if track.get("protocol") not in (None, "https") or track.get("ext") not in extensions:
        return False
    try:
        _track_url(track)
    except (DiscoveryUnavailable, ValueError):
        return False
    return True


def _pinned_video(formats, previous):
    format_id, height = previous.get("video_format"), previous.get("height")
    if format_id is None:
        return None
    fps = _track_fps(previous)
    return next((track for track in formats if track["height"] == height
                 and str(track.get("format_id")) == str(format_id)
                 and (fps is None or abs((_track_fps(track) or 0) - fps) < 1)), None)


def _short_edge(track):
    width = track.get("width")
    return min(width, track["height"]) if type(width) is int and width > 0 else track["height"]


def _high_video(formats, source_short_edge):
    def order(track):
        edge = _short_edge(track)
        within = edge <= source_short_edge
        return (within, edge if within else -edge, (track.get("dynamic_range") or "SDR") == "SDR",
                _track_fps(track) or 0, float(track.get("tbr") or 0))

    return max(formats, key=order, default=None)


def _track_fps(track):
    fps = track.get("fps")
    return float(fps) if type(fps) in (int, float) and 0 < fps <= 240 else None


@dataclass
class Source:
    url: str
    info: dict
    best: dict
    audio: dict
    preview: dict
    duration: float
    kind: str = "youtube"
    bases: dict = field(default_factory=dict)
    requested_audio_language: str | None = None
    source_short_edge: int | None = None
    _base_lock: object = field(default_factory=Lock, init=False, repr=False, compare=False)

    def base(self, track, *, optional=False):
        """An HLS track's first timestamp (cached): Twitch packet times minus
        this are source seconds."""
        key = str(track.get("format_id"))
        with self._base_lock:
            if key not in self.bases:
                options = {"timeout": 6, "socket_timeout": 4} if optional else {}
                self.bases[key] = range_media.playlist_base(_twitch_track_url(track), **options)
            return self.bases[key]

    @property
    def summary(self):
        data = {"id": self.info["id"], "title": str(self.info.get("title") or "")[:200],
                "channel": str(self.info.get("channel") or self.info.get("uploader") or "")[:120],
                "duration": self.duration, "height": self.best["height"],
                "video_format": str(self.best["format_id"]), "audio_format": str(self.audio["format_id"]),
                "caption_tracks": sorted((self.info.get("subtitles") or {}).keys() - {"live_chat"})[:20],
                "automatic_captions": bool(self.info.get("automatic_captions"))}
        width = self.best.get("width")
        if type(width) is int and width > 0:
            data["width"] = width
        if self.requested_audio_language:
            data["audio_language"] = self.requested_audio_language
        if self.source_short_edge:
            data["source_short_edge"] = self.source_short_edge
        if audio_track_language := youtube_io.track_language(self.audio):
            data["audio_track_language"] = audio_track_language
        if fps := _track_fps(self.best):
            data["fps"] = fps
        return data

    def section(self, directory, ident, start, end, *, preview):
        video = self.preview if preview else self.best
        # A generous upper bound includes MP4 seek tables and the GOP before
        # the interval. If the transport tries to read linearly, stop it.
        rate = max(2500, float(video.get("tbr") or 0) + float(self.audio.get("abr") or 160))
        budget = int(min(256 * 1024 ** 2, max(16 * 1024 ** 2, (end - start + 6) * rate * 375)))
        check_space(directory, budget)
        folder = workspace(directory)
        path = folder / f"proxy-{ident}.mkv" if preview else original_file(directory, ident)
        if self.kind == "twitch":
            # A muxed playlist: the variant carries its own audio.
            return range_media.fetch_hls(_twitch_track_url(video), path, start, end,
                                         base=self.base(video), height=video["height"])
        inputs = [_track_url(video), _track_url(self.audio)]
        span, transferred = range_media.fetch(inputs, path, start, end, bytes_limit=budget, height=video["height"],
                                               webm_video=video.get("ext") == "webm")
        return span, transferred

    def gameplay_range(self, path, start, end, *, bytes_limit, on_transfer):
        """One optional low-resolution Twitch range with a small transfer budget."""
        check_space(path.parent, bytes_limit)
        video = self.preview
        span, _ = range_media.fetch_hls(
            _twitch_track_url(video), path, start, end, base=self.base(video, optional=True),
            height=video["height"], timeout=10, attempts=1, socket_timeout=4,
            bytes_limit=bytes_limit, on_transfer=on_transfer)
        return span


def _ydl_opts():
    from yt_clients import fallback_extractor_args
    from youtube_io import runtime_options
    return {**runtime_options(), "quiet": True, "noprogress": True, "noplaylist": True,
            "cachedir": False, "socket_timeout": 15, "retries": 2, "fragment_retries": 2,
            "extractor_args": fallback_extractor_args("", "")}


def _twitch_formats(info):
    """(videos, audio-only tracks) of a Twitch VOD: muxed HLS variants."""
    hls = [f for f in info.get("formats", [])
           if str(f.get("protocol") or "").startswith("m3u8") and f.get("url")]
    videos = [f for f in hls if isinstance(f.get("height"), int) and f["height"] > 0
              and f.get("vcodec") not in (None, "none") and f.get("acodec") not in (None, "none")]
    audios = [f for f in hls if f.get("vcodec") == "none" and f.get("acodec") not in (None, "none")]
    return videos, audios


def _inspect_twitch(canonical, previous=None, *, source_short_edge=None):
    import ssrf_guard
    import yt_dlp

    try:
        for attempt in range(2):
            try:
                with ssrf_guard.guarded(), yt_dlp.YoutubeDL(_ydl_opts()) as ydl:
                    info = ydl.extract_info(canonical, download=False, process=False)
                break
            except (OSError, yt_dlp.utils.DownloadError) as exc:
                if attempt or "temporary failure in name resolution" not in str(exc).lower():
                    raise
                print("Twitch media lookup failed temporarily. Retrying once.", flush=True)
        duration = float(info.get("duration") or 0)
    except Exception as exc:
        raise DiscoveryUnavailable("Could not retrieve the VOD metadata through yt-dlp.") from exc
    if not math.isfinite(duration) or duration <= 0 or info.get("is_live") or info.get(
            "live_status") in ("is_live", "is_upcoming"):
        raise DiscoveryUnavailable("Wait for the stream to finish and its VOD to become available.")
    if str(info.get("id") or "").lstrip("v") != twitch_signals.parse_vod_id(canonical):
        raise DiscoveryUnavailable("The downloader returned a different recording.")
    videos, audios = _twitch_formats(info)
    usable = [f for f in videos if _safe_track(f)]
    if not usable:
        raise DiscoveryUnavailable("The VOD has no supported video variants. Use full-source review.")
    order = lambda f: (float(f.get("fps") or 0), float(f.get("tbr") or 0))
    lowest = min(usable, key=lambda f: (f["height"], float(f.get("tbr") or 0)))
    audio = max((f for f in audios if _safe_track(f)), key=lambda f: float(f.get("tbr") or 0), default=lowest)
    if previous:
        if str(previous.get("id")) != str(info["id"]) or abs(duration - float(previous["duration"])) > 1:
            raise DiscoveryUnavailable("The source changed after review. Start a new review.")
        best = _pinned_video(usable, previous)
        if best is None:
            raise DiscoveryUnavailable("The approved source formats are unavailable. No lower-quality file was substituted.")
    elif source_short_edge:
        best = _high_video(usable, source_short_edge)
    else:
        hd = [f for f in usable if f["height"] <= 1080] or usable
        best = max(hd, key=lambda f: (f["height"], *order(f)))
    proxies = [f for f in usable if 360 <= f["height"] <= 540]
    preview = max(proxies, key=lambda f: (f["height"], order(f))) if proxies else (lowest if source_short_edge else best)
    return Source(canonical, info, best, audio, preview, duration, kind="twitch", source_short_edge=source_short_edge)


def _safe_track(track):
    try:
        _twitch_track_url(track)
    except DiscoveryUnavailable:
        return False
    return True


def inspect_source(url, previous=None, *, audio_language=None, source_short_edge=None):
    import ssrf_guard
    import yt_dlp

    source_short_edge = (previous or {}).get("source_short_edge") or source_short_edge
    vod = twitch_url(url)
    if vod:
        return _inspect_twitch(vod, previous, source_short_edge=source_short_edge)
    canonical = youtube_url(url)
    if not canonical:
        raise DiscoveryUnavailable("Audio-first retrieval supports completed public YouTube videos.")
    try:
        with ssrf_guard.guarded(), yt_dlp.YoutubeDL(_ydl_opts()) as ydl:
            info = ydl.extract_info(canonical, download=False, process=False)
        duration = float(info.get("duration") or 0)
    except Exception as exc:
        raise DiscoveryUnavailable("Could not retrieve the video metadata through yt-dlp.") from exc
    if (not math.isfinite(duration) or duration <= 0 or info.get("is_live")
            or info.get("live_status") in ("is_live", "is_upcoming", "post_live")):
        raise DiscoveryUnavailable("Wait for the stream to finish and its recording to become available.")
    if str(info.get("id")) != source_cache.video_id(canonical):
        raise DiscoveryUnavailable("The downloader returned a different recording.")

    videos = _video_formats(info)
    if not videos:
        raise DiscoveryUnavailable("No video formats were available.")
    order = lambda f: (str(f.get("vcodec", "")).startswith("avc1"),
                       float(f.get("fps") or 0), float(f.get("tbr") or 0))
    audios = [f for f in info.get("formats", []) if f.get("vcodec") == "none"
              and f.get("acodec") not in (None, "none") and _seekable(f)]
    if previous:
        if str(previous.get("id")) != str(info["id"]) or abs(duration - float(previous["duration"])) > 1:
            raise DiscoveryUnavailable("The source changed after review. Start a new review.")
        audio_language = previous.get("audio_language", audio_language)
    if audio_language:
        audios = [f for f in audios if youtube_io.track_language(f) == audio_language]
        if not audios:
            raise DiscoveryUnavailable(f"The {audio_language} audio track is unavailable for audio-first review. "
                                       "Try full-source review with that track.")
    audio_order = lambda f: (float(f.get("language_preference") or 0),
                             not str(f.get("format_id")).endswith("-drc"),
                             float(f.get("abr") or f.get("tbr") or 0))
    seekable_videos = [f for f in videos if _seekable(f, video_webm=bool(source_short_edge))]
    if previous:
        best = _pinned_video(seekable_videos, previous)
        pinned_language = previous.get("audio_track_language")
        audio = max((f for f in audios if str(f.get("format_id")) == previous.get("audio_format")
                     and (pinned_language is None or youtube_io.track_language(f) == pinned_language)),
                    key=audio_order, default=None)
        if best is None or audio is None:
            raise DiscoveryUnavailable("The approved source formats are unavailable. No lower-quality file was substituted.")
    elif source_short_edge:
        best = _high_video(seekable_videos, source_short_edge)
        if not audios or best is None:
            raise DiscoveryUnavailable("The source has no seekable video or audio. Use full-source review.")
        audio = max(audios, key=audio_order)
    else:
        # Keep the fresh-review quality preference even if only a lower
        # resolution or frame rate is seekable through this workflow.
        hd = [f for f in videos if f["height"] <= 1080] or videos
        height = max(f["height"] for f in hd)
        best_at_height = [f for f in hd if f["height"] == height]
        comparable = max(order(f)[:2] for f in best_at_height)
        best = max((f for f in best_at_height if _seekable(f) and order(f)[:2] == comparable),
                   key=order, default=None)
        if not audios or best is None:
            raise DiscoveryUnavailable("The best source is not seekable with this workflow. Use full-source review.")
        audio = max(audios, key=audio_order)
    proxies = [f for f in seekable_videos if 360 <= _short_edge(f) <= 540] if source_short_edge else [
        f for f in seekable_videos if 360 <= f["height"] <= 540]
    proxy_order = _short_edge if source_short_edge else lambda f: f["height"]
    preview = max(proxies, key=lambda f: (proxy_order(f), order(f))) if proxies else (
        min(seekable_videos, key=_short_edge) if source_short_edge else best)
    return Source(canonical, info, best, audio, preview, duration, requested_audio_language=audio_language,
                  source_short_edge=source_short_edge)


def resources(directory):
    free = shutil.disk_usage(directory).free
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        fields = Path("/proc/meminfo").read_text().splitlines()
        memory = next(int(line.split()[1]) * 1024 for line in fields if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        memory = None
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    return {"disk_free_bytes": free, "memory_available_bytes": memory, "cpus": cpus, "load_1m": load}


def render_workers(limit, directory):
    readings = resources(directory)
    memory = readings["memory_available_bytes"]
    return min(limit, 1 if ((memory is not None and memory < 6 * 1024 ** 3)
                          or readings["cpus"] < 4 or readings["load_1m"] > readings["cpus"]) else 2)


def check_space(directory, planned_bytes):
    if shutil.disk_usage(directory).free < planned_bytes + 128 * 1024 ** 2:
        raise DiscoveryUnavailable("There is insufficient free disk space for the next discovery stage.")


def _select_audio_track(formats, selected):
    """Match the same extraction even when yt-dlp rewrites duplicate format IDs."""
    selected_url = selected.get("url")
    return next((fmt for fmt in formats if selected_url and fmt.get("url") == selected_url
                 and fmt.get("acodec") == selected.get("acodec")), None)


def download_audio(source, directory):
    import ssrf_guard
    import yt_dlp
    from transcribe_backends import media_seconds

    suffix = source.audio["ext"]
    language = getattr(source, "requested_audio_language", None)
    stem = f"audio-{language}" if language else "audio"
    dest = workspace(directory) / f"{stem}.{suffix}"
    if not dest.exists() and source_cache.reuse_staged_audio(source, directory, dest):
        cached_duration = media_seconds(dest)
        if cached_duration is not None and abs(cached_duration - source.duration) <= 2:
            print("Audio reused from the staged discovery cache.", flush=True)
        else:
            dest.unlink(missing_ok=True)
            source_cache.forget_staged_audio(source, directory)
    if not dest.exists():
        check_space(directory, int(source.audio.get("filesize") or source.duration * 25_000))
        print("Downloading audio for discovery.", flush=True)
        def select(ctx):
            track = _select_audio_track(ctx["formats"], source.audio)
            return [track] if track else []

        opts = {**_ydl_opts(), "format": select,
                "outtmpl": str(dest), "continuedl": True, "overwrites": False,
                "progress_hooks": [DownloadProgress("audio")]}
        if source.kind == "twitch":
            opts.update(twitch_hls_options())
        try:
            with ssrf_guard.guarded(), ssrf_guard.guarded_downloader(yt_dlp.YoutubeDL, opts) as ydl:
                ydl.process_ie_result(deepcopy(source.info), download=True)
        except yt_dlp.utils.ExtractorError as exc:
            raise DiscoveryUnavailable("The selected audio track was unavailable when the download started.") from exc
        except (yt_dlp.utils.DownloadError, OSError) as exc:
            raise DiscoveryDownloadInterrupted("The audio download was interrupted. Resume discovery to keep downloading from the saved file.") from exc
    if not dest.is_file():
        raise DiscoveryUnavailable("The audio track is unavailable.")
    print("Audio downloaded for discovery.", flush=True)
    return dest


def imported_chat(directory):
    return next((file for extension in ("csv", "json") if
                 (file := Path(directory, ".highlight", f"imported-chat.{extension}")).is_file()), None)


def _env_seconds(name, default, lo=None, hi=None):
    """A numeric setting; a typo or an empty value is the default, never a
    crash after the audio and the transcript are already paid for."""
    try:
        value = float(os.environ.get(name, "").strip() or default)
    except ValueError:
        value = default
    if not math.isfinite(value):
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def attach_recorded_chat(info, directory, duration, *, start=0.0):
    """Chat this machine recorded live (chat_recorder.py) for a Twitch VOD,
    written as the job's imported replay. Returns the message count; an
    uploaded replay always wins."""
    import chat_recorder

    if imported_chat(directory):
        return 0
    login = chat_recorder.channel_name((info or {}).get("uploader_id"))
    vod_start = (info or {}).get("timestamp")
    if not login or type(vod_start) not in (int, float) or not duration:
        return 0
    chat_start = max(0.0, start - _env_seconds("HIGHLIGHT_CHAT_OFFSET", 0.0))
    count = chat_recorder.attach(login, float(vod_start), float(duration),
                                 workspace(directory) / "imported-chat.csv", source_start=chat_start)
    if count:
        print(f"Recorded live chat attached: {count} messages.")
    return count


def recorded_chat_for_url(url, directory, duration, *, start=0.0):
    """attach_recorded_chat for a full-source Twitch job: one metadata call,
    made only when something was recorded at all."""
    import chat_recorder
    import ssrf_guard
    import yt_dlp

    canonical = twitch_url(url)
    folder = chat_recorder.recordings_dir()
    if not canonical or imported_chat(directory) or not folder.is_dir() or not any(folder.iterdir()):
        return 0
    try:
        with ssrf_guard.guarded(), yt_dlp.YoutubeDL(_ydl_opts()) as ydl:
            info = ydl.extract_info(canonical, download=False, process=False)
    except Exception:
        return 0
    return attach_recorded_chat(info, directory, duration, start=start)


def collect(directory, media, duration, url=None, *, start=0.0, chat=None, metadata=None, audio=True,
            replay=None, viewer_clips=None):
    path = workspace(directory) / "signals.json"
    chat = imported_chat(directory) or chat
    chat_config = {"offset": _env_seconds("HIGHLIGHT_CHAT_OFFSET", 0.0) - start,
                   "window": int(_env_seconds("HIGHLIGHT_CHAT_WINDOW", 10, 5, 30)),
                   "reaction_delay": _env_seconds("HIGHLIGHT_CHAT_DELAY", 7.0, 0, 30),
                   "emotes": tuple(e.casefold() for e in os.environ.get("HIGHLIGHT_CHAT_EMOTES", "").split(",") if e)}
    result = highlight_signals.chat_evidence(
        chat, duration, source_id=source_cache.video_id(url) or twitch_signals.parse_vod_id(url),
        **chat_config)
    if audio:
        try:
            result["audio"] = highlight_signals.audio_peaks(media, duration)
        except OSError:
            result["audio"] = []
    if replay:
        result["replay"] = highlight_signals.replay_points(replay, duration, offset=start)
    if viewer_clips:
        result["viewer"] = highlight_signals.viewer_points(viewer_clips, duration)
    result["source"] = metadata or {}
    write_json_atomic(path, result)
    state = result["chat_status"]
    print(f"Chat replay available ({len(result['chat'])} spikes)." if state == "available"
          else "Chat replay unavailable." if state == "unavailable" else "Chat replay could not be aligned or read.")
    return result


def hype_enabled():
    """Stages 1-2 of the hype engine for highlight discovery (HYPE_ENGINE=0:
    the transcript-first discovery alone)."""
    return os.environ.get("HYPE_ENGINE", "1").strip() != "0"


def clip_band():
    """The clip length band, from the job's generation controls; 30-60 s."""
    low = _env_seconds("CLIP_MIN_SECONDS", 30.0, 5, 175)
    return low, _env_seconds("CLIP_MAX_SECONDS", 60.0, low + 5, 180)


def _count_setting(name, default, lo, hi):
    return int(_env_seconds(name, default, lo, hi))


def _sum_costs(costs):
    costs = [c for c in costs if isinstance(c, dict) and isinstance(c.get("total_cost"), (int, float))]
    if not costs:
        return None
    return {"total_cost": sum(c["total_cost"] for c in costs), "calls": len(costs),
            "input_tokens": sum(c.get("input_tokens") or 0 for c in costs),
            "output_tokens": sum(c.get("output_tokens") or 0 for c in costs),
            "model": costs[0].get("model"),
            "price_estimated": any(c.get("price_estimated") for c in costs)}


def _gameplay_scout_review(directory, fetch_range, found, judged, points, transcript, duration, min_secs, max_secs):
    import gameplay_scout
    import gameplay_signals
    import hype_judge

    started = time.monotonic()
    covered = [(window["start"], window["end"]) for window in judged]
    chat = found.get("gameplay_chat", ())
    ranges = gameplay_scout.select_ranges(found.get("gameplay_audio", ()), chat, covered, points, duration)
    if ranges:
        print(f"Checking {len(ranges)} extra gameplay ranges for on-screen events.", flush=True)
    extra, stats = gameplay_scout.inspect_ranges(workspace(directory), ranges, fetch_range, chat)
    stats.update(drafted=0, preview_bytes=0)
    short = None
    length = min(duration, max_secs, max(30.0, min_secs))
    for point in extra:
        peak = point["time"]
        start = round(min(max(0, peak - length * 0.6), duration - length), 3)
        end = min(duration, round(start + length, 3))
        if length > 60 or any(min(end, b) - max(start, a) > 0.35 * min(length, b - a) for a, b in covered):
            continue
        slot = len(judged) + 1
        spends = []
        try:
            with tempfile.TemporaryDirectory(prefix=".gameplay-preview-", dir=workspace(directory)) as scratch:
                span = fetch_range(Path(scratch, "preview.mkv"), start, end,
                                   bytes_limit=gameplay_scout.PREVIEW_BYTES, on_transfer=spends.append)
                make_preview(span, preview_file(directory, slot), start, end,
                             timeout=gameplay_scout.PREVIEW_ENCODE_TIMEOUT)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"Could not prepare the extra gameplay preview ({type(exc).__name__}). "
                  "Its marker remains available.", flush=True)
        else:
            seed = {"start": start, "end": end, "peak": peak, "hype": round(0.6 * point["strength"], 3), "signals": {}}
            short = hype_judge.to_short(seed, None, transcript, duration, gameplay=True,
                                       min_secs=min_secs, max_secs=max_secs)
            gameplay_signals.attach(short, point)
            short.update(hype_slot=slot, preview_origin=start, video_title_for_youtube_short=gameplay_signals.event_label(point))
            stats["drafted"] = 1
        stats["preview_bytes"] = sum(spends)
        break
    stats["seconds"] = round(time.monotonic() - started, 2)
    if ranges:
        print(f"Extra gameplay search kept {stats['drafted']} candidate(s) from {stats['checked_ranges']} ranges.", flush=True)
    # A check close to an existing marker can provide duplicate evidence.
    for point in extra:
        if all(abs(point["time"] - existing["time"]) > 4 for existing in points):
            points.append(point)
    return short, stats


def hype_review(directory, media, duration, url=None, *, transcribe_ranges, proxy, gameplay,
                start=0.0, chat=None, metadata=None, need_proxy=False, viewer_clips=None, replay=None,
                on_ready=None, visual_scan=None, scout_range=None, stream_transcript=None,
                source_chapters=(), source_captions=None):
    """Stages 1 and 2 over one recording: the hype scan of the whole of it,
    focused transcription of the best windows, then the judge.

    ``media``: a file with the recording's audio (the audio track of an
    audio-first job, or the full source). ``proxy(index, cand)`` makes the
    small video of a window (``need_proxy``: even without a judge key, for
    the review previews). ``on_ready`` receives the preview slot, the cut and
    the focused transcript. Returns None when the scan finds nothing that
    stands out, so the caller falls back to transcript-first discovery."""
    import candidate_review
    import hype_engine
    import hype_judge
    import review_transcript

    started = time.monotonic()
    min_secs, max_secs = clip_band()
    game_profile = None
    game_points, game_scan = [], None
    if gameplay and need_proxy and os.environ.get("HIGHLIGHT_GAMEPLAY_EVIDENCE", "1") != "0":
        import gameplay_signals

        game_profile = gameplay_signals.profile_for((metadata or {}).get("title"))
    scout = bool(game_profile and scout_range is not None and os.environ.get("HIGHLIGHT_GAMEPLAY_SCOUT", "1") != "0")
    chat_file = imported_chat(directory) or (None if callable(chat) else chat)
    source_transcript = None

    def read_chat():
        nonlocal chat_file
        chat_file = chat()
        return chat_file

    def read_context():
        nonlocal source_transcript
        source_transcript = source_captions() if source_captions is not None else None
        return [*source_chapters, *highlight_context.speech_payoffs(source_transcript, duration)]

    print("Scanning stream audio and available highlight cues.", flush=True)
    found = hype_engine.scan(
        media, duration, chat_path=read_chat if chat_file is None and callable(chat) else chat_file,
        source_id=source_cache.video_id(url) or twitch_signals.parse_vod_id(url),
        chat_offset=_env_seconds("HIGHLIGHT_CHAT_OFFSET", 0.0) - start,
        min_secs=min_secs, max_secs=max_secs, limit=30, viewer_clips=viewer_clips,
        replay_points=highlight_signals.replay_points(replay, duration, offset=start), visual_scan=visual_scan,
        scout=scout, context_points=read_context if source_chapters or source_captions is not None else ())
    scan_seconds = time.monotonic() - started
    has_scout_leads = scout and found and (found.get("gameplay_audio") or found.get("gameplay_chat"))
    if not found or (not found["candidates"] and not has_scout_leads):
        print("The hype scan found no standout moments; using transcript discovery.")
        return None
    print(f"Hype scan: {len(found['candidates'])} candidate moment(s) in {scan_seconds:.0f}s "
          f"(chat {found['chat_status']}, chat delay {found['lag']:.0f}s).")

    max_candidates = candidate_review.MAX_CANDIDATES
    target = _count_setting("CLIP_TARGET_MAX", max_candidates, 1, max_candidates)
    preferred_count = _count_setting("CLIP_TARGET_MIN", 0, 0, target)
    # A long stream has more standout moments than a short one: past two
    # hours the search looks at more of them (20 → 30 transcribed, 12 → 15
    # judged by four hours), so a ten-hour stream is not cut down to the
    # handful that a one-hour one gets.
    hours = max(0.0, float(duration or 0) / 3600)
    long_stream = max(0.0, min(1.0, (hours - 2) / 2))
    transcribe_budget = _count_setting("HYPE_TRANSCRIBE_CANDIDATES", round(20 + 10 * long_stream), 3, 30)
    judge_limit = _count_setting("HYPE_JUDGE_CANDIDATES", max(round(12 + 3 * long_stream), preferred_count),
                                 1, max_candidates)
    # Small requests still get alternatives for weak or duplicate incidents.
    # The usual full shortlist keeps its wider search budget.
    if target < 6:
        transcribe_budget = max(target, min(transcribe_budget, 2 * target + 4))
        judge_limit = max(target, min(judge_limit, 2 * target + 2))
    shortlist = hype_judge.with_visual_option(found["candidates"], transcribe_budget)
    windows = [(c["start"], c["end"]) for c in shortlist]
    priority = windows[:3]
    gaps = review_transcript.missing(source_transcript, windows, duration)
    speech_windows = [(start, end) for start, end in windows
                      if any(start < hi and end > lo for lo, hi in gaps)]
    speech_priority = [window for window in priority if window in speech_windows]
    key = os.environ.get("GEMINI_API_KEY")
    context = " — ".join(str(v) for v in ((metadata or {}).get("title"), (metadata or {}).get("channel")) if v)
    settings = dict(proxy=proxy, cache_dir=str(workspace(directory) / "judge"), gameplay=gameplay,
                    min_secs=min_secs, max_secs=max_secs, api_key=key, need_proxy=need_proxy, context=context)
    evaluate_window = hype_judge.window_reviewer(duration, **settings)

    def publish(slot, clip):
        if on_ready is not None:
            on_ready(slot, clip, transcript)

    def confirm_gameplay(shorts):
        nonlocal game_points, game_scan
        game_points, game_scan = gameplay_signals.review(
            shorts, lambda slot: preview_file(directory, slot), game_profile, found.get("gameplay_chat", ()))
        print(f"Gameplay evidence: {len(game_points)} impact(s) in {game_scan['windows']} preview(s).", flush=True)

    # Keep the early file away from the compact final slots and the optional
    # gameplay scout slot (at most MAX_CANDIDATES + 1).
    early_slot = candidate_review.MAX_REVIEW_CLIPS
    early_window, early = None, None
    tried = set()

    def review_early(slot, candidate, piece):
        try:
            short, cost = evaluate_window(slot, candidate, piece)
            if short and short["assessment"]["verdict"] != "weak":
                on_ready(slot, short, piece)
            return short, cost
        except Exception as exc:
            print(f"Could not prepare the early preview ({type(exc).__name__}). Continuing with full review.", flush=True)
            return None, None

    def evaluate(slot, candidate, words):
        if early is not None and slot == early_slot:
            short, cost = early.result()
            if short is not None:
                return short, cost
        return evaluate_window(slot, candidate, words)

    with ThreadPoolExecutor(max_workers=1) as preview_worker:
        def piece_ready(lo, hi, piece):
            nonlocal early_window, early
            if early is not None:
                return
            for candidate, window in zip(shortlist, priority):
                if window in tried or not (lo <= window[0] and window[1] <= hi):
                    continue
                tried.add(window)
                eligible = hype_judge.prefilter([candidate], piece, 1)
                if eligible:
                    early_window = window
                    print("Preparing an early candidate preview while transcription continues.", flush=True)
                    early = preview_worker.submit(review_early, early_slot, eligible[0], piece)
                    return

        started = time.monotonic()
        if source_transcript and not speech_windows:
            print("Using the source captions to review candidate speech.", flush=True)
            transcript = source_transcript
            transcription_source = "source_captions"
        else:
            print(f"Transcribing selected moments ({len(speech_windows)} windows).", flush=True)
            can_preview_early = need_proxy and on_ready is not None
            if speech_windows and source_transcript and can_preview_early:
                for lo, hi in priority:
                    if (lo, hi) not in speech_windows:
                        piece_ready(lo, hi, source_transcript)
            if stream_transcript is not None and can_preview_early and speech_priority:
                local = stream_transcript(media, speech_windows, priority=speech_priority, on_piece=piece_ready)
            else:
                local = transcribe_ranges(media, speech_windows) if speech_windows else {"segments": [], "coverage": []}
            if source_transcript:
                transcript = review_transcript.merge_transcripts(source_transcript, local, duration)
                transcription_source = "source_captions_and_asr"
            else:
                transcript = local
                transcription_source = "focused_asr"
        asr_seconds = time.monotonic() - started

        judged = hype_judge.prefilter(shortlist, transcript, judge_limit)
        ranked_windows = [(c["start"], c["end"]) for c in judged]
        slots = {window: early_slot if window == early_window else index
                 for index, window in enumerate(ranked_windows, 1)} if early else None
        dropped = len(shortlist) - len(judged)
        started = time.monotonic()
        print(f"Preparing candidate previews ({len(judged)} windows).", flush=True)
        if not key:
            print("   No Gemini key for the clip judge: candidates are ranked by hype for manual review.")
        try:
            shorts, costs = hype_judge.review(judged, transcript, duration, **settings,
                on_ready=publish if on_ready is not None else None, evidence_review=confirm_gameplay if game_profile else None,
                evaluate=evaluate, slots=slots)
        except hype_judge.PreviewUnavailable as exc:
            raise DiscoveryUnavailable("Could not prepare candidate previews. Retry or use full-source review.") from exc
        if early is not None and early_window not in ranked_windows:
            _, cost = early.result()
            if cost:
                costs.append(cost)
        judge_seconds = time.monotonic() - started
    print(f"Clip judge kept {len(shorts)} of {len(judged)} moment(s)"
          + (f"; {dropped} alert or overflow window(s) skipped." if dropped else "."))

    signals = collect(directory, media, duration, url, start=start, chat=chat_file, metadata=metadata,
                      audio=False, replay=replay, viewer_clips=viewer_clips)
    signals.update({"engine": "hype", "voice": found["markers"]["voice"],
                    "hype_curve": found["curve"], "chat_lag": found["lag"]})
    storyboard = found.get("storyboard") or {}
    if storyboard:
        signals["visual"] = storyboard["points"]
        signals["storyboard"] = {k: v for k, v in storyboard.items() if k != "points"}
    extra = None
    if scout:
        extra, signals["gameplay_scout"] = _gameplay_scout_review(
            directory, scout_range, found, judged, game_points, transcript, duration, min_secs, max_secs)
        if extra is not None:
            publish(extra["hype_slot"], extra)
            shorts = hype_judge.rank([*shorts, extra])
        if not found["candidates"] and not shorts:
            return None
    if game_scan is not None or game_points:
        signals["gameplay"] = sorted(game_points, key=lambda point: point["time"])
        if game_scan is not None:
            signals["gameplay_scan"] = game_scan
    write_json_atomic(workspace(directory) / "signals.json", signals)
    chosen = hype_judge.with_visual_option(shorts, target, final=True)
    if extra is not None and extra not in chosen and target > 1 and chosen[-1]["assessment"]["verdict"] == "review":
        chosen[-1] = extra
    return {"shorts": chosen, "transcript": transcript,
            "signals": signals, "cost_analysis": _sum_costs(costs),
            "hype_timings": {"scan_seconds": round(scan_seconds, 2),
                             "transcription_source": transcription_source,
                             "transcription_seconds": round(asr_seconds, 2),
                             "judge_seconds": round(judge_seconds, 2)}}


def make_preview(span, dest, start, end, *, timeout=180):
    temp = Path(dest).with_suffix(".partial.mp4")
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{span.local(start):.4f}",
            "-i", str(span.path), "-t", f"{end - start:.4f}",
            "-map", "0:v:0", "-map", "0:a:0", "-vf", "scale=-2:min(480\\,ih),setsar=1",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2",
            "-c:a", "aac", "-movflags", "+faststart", str(temp),
        ], check=True, stderr=subprocess.DEVNULL, timeout=timeout)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def copy_preview(span, dest, start, end):
    """Remux a browser-compatible preview with its keyframe preroll intact."""
    if span.height > 480 or span.offset > start or span.end < end - .12:
        return None
    import export_quality

    dest = Path(dest)
    temp = dest.with_suffix(".copy.mp4")

    def tracks(data):
        video = export_quality.video_track(data)
        audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), {})
        return video, audio

    try:
        original = export_quality.inspect(span.path)
        video, audio = tracks(original)
        if (video.get("codec_name") != "h264" or video.get("pix_fmt") not in ("yuv420p", "yuvj420p")
                or video.get("sample_aspect_ratio") not in (None, "1:1", "N/A", "0:1")
                or audio.get("codec_name") != "aac" or audio.get("profile") != "LC"
                or audio.get("channels") not in (1, 2)):
            return None
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-copyts", "-start_at_zero",
                        "-i", str(span.path), "-map", f"0:{video['index']}", "-map", f"0:{audio['index']}",
                        "-c", "copy", "-movflags", "+faststart", str(temp)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        copied = export_quality.inspect(temp)
        before = float(original["format"]["start_time"])
        after = float(copied["format"]["start_time"])
        if not math.isfinite(before) or not math.isfinite(after) or abs(after) > .025:
            return None
        for source, result in zip((video, audio), tracks(copied)):
            source_start = float(source["start_time"]) - before
            copied_start = float(result["start_time"]) - after
            copied_end = copied_start + float(result["duration"])
            if not (abs(copied_start - source_start) <= .04 and copied_end >= end - span.offset - .12):
                return None
        temp.replace(dest)
        return span.offset
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        return None
    finally:
        temp.unlink(missing_ok=True)


def replay_track(source):
    tracks = (source.info.get("subtitles") or {}).get("live_chat") or []
    return any(track.get("protocol") == "youtube_live_chat_replay" for track in tracks)


def _capture_replay(url, dest):
    """Run in a cancellable child process with the same guarded yt-dlp runtime."""
    import ssrf_guard
    import yt_dlp

    source = inspect_source(url)
    if not replay_track(source):
        return
    options = {**_ydl_opts(), "skip_download": True, "writesubtitles": True,
               "subtitleslangs": ["live_chat"], "subtitlesformat": "json",
               "outtmpl": str(dest / "replay.%(ext)s")}
    with ssrf_guard.guarded(), yt_dlp.YoutubeDL(options) as ydl:
        ydl.process_ie_result(source.info, download=True)


def replay_limits():
    """(bytes, seconds) a provider chat replay may take. A 10-hour stream of a
    big channel is ~100-150 MB and ~20-25 minutes of sequential fetching
    (measured), far past the 32 MiB an upload may be; it runs alongside the
    audio download and transcription."""
    megabytes = _env_seconds("HIGHLIGHT_REPLAY_MAX_MB", 1024, 1, 8192)
    minutes = _env_seconds("HIGHLIGHT_REPLAY_MINUTES", 60, 1, 600)
    return int(megabytes * 1024 * 1024), minutes * 60


_OFFSET = re.compile(rb'"videoOffsetTimeMsec"\s*:\s*"?(\d+)')


def _replay_reach(path):
    """Seconds into the stream the replay at ``path`` reaches (its last
    message offset), or 0."""
    try:
        with open(path, "rb") as handle:
            handle.seek(max(0, os.path.getsize(path) - 65536))
            found = _OFFSET.findall(handle.read())
    except OSError:
        return 0.0
    return int(found[-1]) / 1000.0 if found else 0.0


def _clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def fetch_replay(source, directory, stop=None):
    """The provider's chat replay (YouTube), fetched next to the audio.

    Long and busy streams take a while: progress goes to the job log every
    minute. If discovery proceeds first or a replay limit is reached, the
    part that arrived is kept as ``replay.partial.live_chat.json``: chat
    evidence for the stretch it covers (the hype engine uses chat only up to
    the last message it has, hype_engine.scan), never a reason to drop it."""
    import sys

    if not replay_track(source) or os.environ.get("HIGHLIGHT_FETCH_CHAT", "1") == "0":
        return None
    folder = workspace(directory) / "replay"
    folder.mkdir(exist_ok=True)
    saved = folder / "replay.live_chat.json"
    partial = folder / "replay.partial.live_chat.json"
    max_bytes, max_seconds = replay_limits()
    for done in (saved, partial):
        if done.is_file() and 0 < done.stat().st_size <= max_bytes:
            return done
    if stop is not None and stop.is_set():
        return None
    print("Fetching the chat replay alongside the audio.", flush=True)
    try:
        with subprocess.Popen([sys.executable, "-m", "livestream", source.url, str(folder)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
            started = time.monotonic()
            next_report = started + 60
            while child.poll() is None:
                files = [e for e in folder.glob("replay.live_chat.json*") if e.is_file()]
                count = sum(e.stat().st_size for e in files)
                now = time.monotonic()
                if now >= next_report and files:
                    print(f"Chat replay: {count / 1e6:.0f} MB so far, up to "
                          f"{_clock(_replay_reach(max(files, key=lambda e: e.stat().st_size)))} "
                          f"of {_clock(source.duration)}.", flush=True)
                    next_report = now + 60
                if count > max_bytes or now - started >= max_seconds or (stop is not None and stop.is_set()):
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    part = next(folder.glob("replay.live_chat.json*.part"), None)
                    if part and part.is_file() and 0 < part.stat().st_size <= max_bytes:
                        part.replace(partial)
                        print(f"Saved partial chat replay up to {_clock(_replay_reach(partial))} "
                              f"of {_clock(source.duration)}.", flush=True)
                        return partial
                    return None
                if stop is None:
                    time.sleep(0.5)
                else:
                    stop.wait(0.5)
            if child.returncode == 0 and saved.is_file() and 0 < saved.stat().st_size <= max_bytes:
                print(f"Chat replay ready ({saved.stat().st_size / 1e6:.0f} MB, "
                      f"{_clock(time.monotonic() - started)} to fetch).", flush=True)
                return saved
    except OSError:
        pass
    return None


def _staged_proxy(source, directory, transfers):
    """proxy(index, cand) for an audio-first job: the low-resolution preview
    range of the window (kept for the review page) and the judge's copy."""
    import hype_judge

    use_judge = bool(os.environ.get("GEMINI_API_KEY"))
    refresh_lock = Lock()
    active = source
    refreshed = False

    def section(index, start, end):
        nonlocal active, refreshed
        selected = active
        try:
            return selected.section(directory, index, start, end, preview=True)
        except range_media.RangeUnavailable:
            if getattr(selected, "kind", None) != "youtube":
                raise
            with refresh_lock:
                if not refreshed:
                    refreshed = True
                    print("Retrying preview retrieval with fresh source links.", flush=True)
                    try:
                        active = inspect_source(source.url, previous=source.summary)
                    except DiscoveryUnavailable:
                        print("The provider could not refresh its preview links.", flush=True)
            if active is selected:
                raise
            return active.section(directory, index, start, end, preview=True)

    def proxy(index, cand):
        start, end = cand["start"], cand["end"]
        span, size = section(index, start, end)
        transfers.append(size)
        dest = preview_file(directory, index)
        origin = copy_preview(span, dest, start, end) if os.environ.get("HIGHLIGHT_COPY_PREVIEWS", "1") != "0" else None
        if origin is None:
            make_preview(span, dest, start, end)
            origin = start
        judge_path = None
        if use_judge:
            try:
                judge_path = hype_judge.judge_proxy(dest, workspace(directory) / f"judge-{index}.mp4",
                                                    start, end, origin=origin)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"   ⚠️ Could not prepare the judge's copy for candidate {index} ({type(exc).__name__}).")
        return hype_judge.StagedPreview(judge_path, origin)
    return proxy


def discover(url, directory, *, transcribe, analyze, load_transcript, save_transcript,
             require_speech, output_format, framing_method, transcribe_ranges=None,
             viewer_clips=None, audio_language=None, moment_brief="", source_short_edge=None,
             stream_transcript=None):
    """Resolve an archive once, keep audio and scores, and build only shortlist previews.

    With the hype engine (``transcribe_ranges`` given, HYPE_ENGINE on) the
    whole recording is scanned for chat and streamer hype first and only the
    best windows are transcribed and judged; transcript-first discovery is
    the fallback when the scan finds nothing."""
    import candidate_review
    from transcribe_backends import media_seconds

    job_started = time.monotonic()
    source = inspect_source(url, audio_language=audio_language, source_short_edge=source_short_edge)
    metadata = source.summary
    metadata_seconds = time.monotonic() - job_started
    write_json_atomic(workspace(directory) / "source.json", metadata)
    print(f"Source inspected: {source.duration:.0f}s, {metadata['height']}p available for export.")
    if getattr(source, "kind", "youtube") == "twitch":
        attach_recorded_chat(source.info, directory, source.duration)
    use_hype = transcribe_ranges is not None and not moment_brief and hype_enabled()
    with ThreadPoolExecutor(max_workers=3) as pool, ExitStack() as cleanup:
        stop_replay = Event()
        cleanup.callback(stop_replay.set)
        replay = pool.submit(fetch_replay, source, directory, stop_replay) if not imported_chat(directory) else None

        def available_replay():
            if replay is not None:
                if replay.done():
                    try:
                        return replay.result()
                    except OSError as exc:
                        print(f"Chat replay unavailable ({type(exc).__name__}).", flush=True)
                else:
                    stop_replay.set()
            return None

        visual = None
        captions = None
        contextual = use_hype and os.environ.get("HIGHLIGHT_SOURCE_CONTEXT", "1") != "0"
        if (contextual and getattr(source, "kind", "youtube") == "youtube"
                and (source.info.get("subtitles") or source.info.get("automatic_captions"))):
            captions = pool.submit(highlight_context.source_captions, source.info, source.duration,
                                   metadata.get("audio_track_language") or metadata.get("audio_language"))
        if use_hype and os.environ.get("HIGHLIGHT_VISUAL_STORYBOARDS", "1") != "0":
            import storyboard_signals

            visual = pool.submit(storyboard_signals.scan, source.info.get("formats", []),
                                 getattr(source, "kind", "youtube"), source.duration)
        started = time.monotonic()
        audio = download_audio(source, directory)
        metadata["audio_file"] = audio.name
        audio_seconds = time.monotonic() - started
        audio_duration = media_seconds(audio)
        if audio_duration is None or abs(audio_duration - source.duration) > 2:
            raise DiscoveryUnavailable("The audio timeline does not match the source video.")
        source_cache.keep_staged_audio(source, directory, audio)
        publish_first = _first_preview_publisher(directory, job_started, metadata, source.duration,
                                                output_format, framing_method)
        early_transcript = (stream_transcript if os.environ.get("HIGHLIGHT_EARLY_PREVIEW", "1") != "0"
                            and first_preview(directory) is None else None)
        if use_hype:
            transfers = []
            scout_range = None
            if getattr(source, "kind", "") == "twitch" and 0 < getattr(source, "preview", {}).get("height", 0) <= 540:
                scout_range = source.gameplay_range
            hyped = hype_review(
                directory, audio, source.duration, source.url, transcribe_ranges=transcribe_ranges,
                proxy=_staged_proxy(source, directory, transfers),
                gameplay=framing_method in ("gameplay", "streamer"),
                chat=available_replay, metadata=metadata, need_proxy=True,
                viewer_clips=viewer_clips, replay=source.info.get("heatmap"), on_ready=publish_first,
                visual_scan=visual.result if visual else None, scout_range=scout_range,
                stream_transcript=early_transcript,
                source_chapters=highlight_context.chapters(source.info, source.duration) if contextual else (),
                source_captions=captions.result if captions else None)
            if hyped is not None:
                for clip in hyped["shorts"]:
                    clip["preview_slot"] = clip["hype_slot"]
                extra_preview_bytes = (hyped["signals"].get("gameplay_scout") or {}).get("preview_bytes", 0)
                data = {
                    "shorts": hyped["shorts"], "hype": True, "deferred": metadata,
                    "source_video": ".audio-first", "source_duration": source.duration,
                    "source_offset": 0, "transcript": hyped["transcript"],
                    "output_format": output_format, "framing_method": framing_method,
                    "signals": hyped["signals"], "cost_analysis": hyped["cost_analysis"],
                    "performance": {
                        "resources": resources(directory),
                        "wall_seconds": round(time.monotonic() - job_started, 2),
                        "metadata_seconds": round(metadata_seconds, 2),
                        "audio_seconds": round(audio_seconds, 2), **hyped["hype_timings"],
                        "audio_file_bytes": audio.stat().st_size,
                        "preview_transfer_bytes": sum(transfers) + extra_preview_bytes,
                        "first_preview_seconds": (first_preview(directory) or {}).get("seconds"),
                    },
                }
                candidate_review.write(directory, data)
                return data
        started = time.monotonic()
        words = load_transcript(directory, audio, source.duration)
        if words is None:
            words = transcribe(audio)
            save_transcript(directory, words, audio, source.duration)
        asr_seconds = time.monotonic() - started
        if not require_speech(words, source.duration):
            raise DiscoveryUnavailable("There is too little speech for audio-first discovery. Use full-source review for visual analysis.")
        signals = collect(directory, audio, source.duration, source.url,
                          chat=available_replay(), metadata=metadata,
                          replay=source.info.get("heatmap"), viewer_clips=viewer_clips)
    started = time.monotonic()
    data = analyze(words, source.duration, editorial=True, checkpoint_dir=directory, signals=signals)
    if data is None:
        raise DiscoveryUnavailable("AI analysis could not finish. Completed scoring batches are retained.")
    analysis_seconds = time.monotonic() - started
    key = os.environ.get("GEMINI_API_KEY")
    started = time.monotonic()
    shortlist = candidate_review.shortlist(data["shorts"], source.duration)
    if shortlist:
        print(f"Preparing candidate previews ({len(shortlist)} windows).", flush=True)

    def prepare(i, clip):
        start, end = clip["start"], clip["end"]
        try:
            span, size = source.section(directory, i, start, end, preview=True)
            dest = preview_file(directory, i)
            make_preview(span, dest, start, end)
        except (DiscoveryUnavailable, range_media.RangeUnavailable, OSError, subprocess.SubprocessError) as exc:
            print(f"Could not prepare candidate {i} ({type(exc).__name__}).", flush=True)
            return None
        assessed = candidate_review.assess_clip(str(dest), clip, words, key,
                                                gameplay=framing_method in ("gameplay", "streamer"),
                                                frame_origin=start)
        assessed["preview_slot"] = i
        assessed["supporting_signals"] = highlight_signals.related(start, end, signals)
        return assessed, size

    prepared = {}
    if shortlist:
        with ThreadPoolExecutor(max_workers=min(2, len(shortlist))) as pool:
            pending = {pool.submit(prepare, i, clip): i for i, clip in enumerate(shortlist, 1)}
            for future in as_completed(pending):
                if (item := future.result()) is not None:
                    i = pending[future]
                    prepared[i] = item
                    if item[0]["assessment"]["verdict"] != "weak":
                        publish_first(i, item[0], words)
        if not prepared:
            raise DiscoveryUnavailable("Could not prepare candidate previews. Retry or use full-source review.")
    shorts = [clip for clip, _ in (prepared[i] for i in sorted(prepared))
              if clip["assessment"]["verdict"] != "weak"]
    data["shorts"] = candidate_review.rank(shorts)
    data.update({
        "deferred": metadata, "source_video": ".audio-first", "source_duration": source.duration,
        "source_offset": 0, "transcript": words, "output_format": output_format,
        "framing_method": framing_method, "signals": signals,
        "performance": {
            "resources": resources(directory),
            "wall_seconds": round(time.monotonic() - job_started, 2),
            "metadata_seconds": round(metadata_seconds, 2), "audio_seconds": round(audio_seconds, 2),
            "transcription_seconds": round(asr_seconds, 2), "analysis_seconds": round(analysis_seconds, 2),
            "preview_seconds": round(time.monotonic() - started, 2),
            "audio_file_bytes": audio.stat().st_size,
            "preview_transfer_bytes": sum(size for _, size in prepared.values()),
            "first_preview_seconds": (first_preview(directory) or {}).get("seconds"),
        },
    })
    if moment_brief:
        data["moment_brief"] = moment_brief
    candidate_review.write(directory, data)
    return data


if __name__ == "__main__":
    import sys
    _capture_replay(sys.argv[1], Path(sys.argv[2]))
