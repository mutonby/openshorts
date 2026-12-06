"""Copy timed source packets through a bounded, verified HTTP byte-range reader."""
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import secrets
import subprocess
from threading import Lock, Thread
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class RangeUnavailable(RuntimeError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_media(url, byte_range, *, timeout=15):
    """Use the system trust store. Never follow a redirect or print a signed URL."""
    import ssrf_guard
    headers = {"Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = byte_range
    with ssrf_guard.guarded():
        return build_opener(ProxyHandler({}), _NoRedirect()).open(
            Request(url, headers=headers), timeout=timeout)


@contextmanager
def byte_ranges(urls, maximum, *, opener=open_media):
    """FFmpeg reads private loopback URLs. Only measured 206 bytes cross the network."""
    token = secrets.token_urlsafe(18)
    routes = {f"/{token}/{i}": url for i, url in enumerate(urls)}
    stats = {"bytes": 0}
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            url = routes.get(self.path)
            byte_range = self.headers.get("Range", "bytes=0-")
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", byte_range)
            if not url or not match:
                self.send_error(404)
                return
            try:
                upstream = opener(url, byte_range)
            except OSError:
                self.send_error(502)
                return
            with upstream:
                content_range = upstream.headers.get("Content-Range", "")
                received = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if (upstream.status != 206 or not received
                        or int(received[1]) != int(match[1])
                        or int(received[2]) < int(received[1])
                        or int(received[2]) >= int(received[3])):
                    self.send_error(502)
                    return
                left = int(received[2]) - int(received[1]) + 1
                self.send_response(206)
                self.send_header("Content-Range", content_range)
                self.send_header("Content-Length", str(left))
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    while left:
                        with lock:
                            count = min(64 * 1024, left, maximum - stats["bytes"])
                            if count <= 0:
                                return
                            stats["bytes"] += count
                        block = upstream.read(count)
                        with lock:
                            stats["bytes"] -= count - len(block)
                        if not block:
                            return
                        self.wfile.write(block)
                        left -= len(block)
                except OSError:
                    return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
        thread.start()
        try:
            local = [f"http://127.0.0.1:{server.server_port}{route}" for route in routes]
            yield local, stats
        finally:
            server.shutdown()
            thread.join()


@dataclass(frozen=True)
class Span:
    path: Path
    offset: float
    end: float
    width: int
    height: int

    def local(self, seconds):
        return max(0.0, seconds - self.offset)


def _stream_stop(stream):
    duration = stream.get("duration")
    if duration not in (None, "N/A"):
        return float(stream["start_time"]) + float(duration)
    # The Matroska muxer writes each stream's last packet end as an absolute
    # timestamp. The container duration is only the latest of those ends.
    hours, minutes, seconds = stream["tags"]["DURATION"].split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def inspect(path, start, end, *, height=None, base=0.0):
    """Matroska duration includes the copied source PTS offset. ``base``: the
    source's own first timestamp (an HLS playlist rarely starts at 0), so the
    returned Span is on the source timeline either way."""
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            check=True, capture_output=True, timeout=15)
        data = json.loads(probe.stdout)
        origin = float(data["format"]["start_time"]) - base
        container_stop = float(data["format"]["duration"]) - base
        video = next(s for s in data["streams"] if s["codec_type"] == "video")
        audio = next(s for s in data["streams"] if s["codec_type"] == "audio")
        starts = (float(video["start_time"]) - base, float(audio["start_time"]) - base)
        stops = (container_stop, _stream_stop(video) - base, _stream_stop(audio) - base)
        stop = min(stops)
        width, pixels = int(video["width"]), int(video["height"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, StopIteration) as exc:
        raise RangeUnavailable("The downloaded source range could not be read.") from exc
    if (not all(math.isfinite(v) for v in (origin, *starts, *stops)) or origin > start + 0.08
            or origin < start - 25 or max(starts) > start + 0.12
            or stop < end - 0.12 or width < 2 or pixels < 2 or (height and pixels != height)):
        raise RangeUnavailable("The downloaded range did not match the expected source timeline or quality.")
    return Span(Path(path), origin, stop, width, pixels)


def copy_packets(inputs, output, start, end, *, http=False, webm_video=False):
    """Keep native audio, video and original PTS. No intermediate encoder."""
    seek = max(0.0, start - 3.0)
    stop = end + 1.0
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-copyts"]
    for index, path in enumerate(inputs):
        if http:
            demuxer = "matroska" if index == 0 and webm_video else "mov"
            command += ["-protocol_whitelist", "http,tcp", "-rw_timeout", "18000000", "-f", demuxer]
        command += ["-ss", f"{seek:.4f}", "-i", str(path)]
    command += ["-to", f"{stop:.4f}", "-map", "0:v:0", "-map", f"{len(inputs) - 1}:a:0",
                "-c", "copy", "-avoid_negative_ts", "disabled", str(output)]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RangeUnavailable("This source did not serve a usable byte range.") from exc


HLS_PROTOCOLS = "http,tcp,crypto,hls"
HLS_PLAYLIST_BYTES = 2 * 1024 * 1024
_MEDIA_TAGS = {"#EXTM3U", "#EXTINF", "#EXT-X-VERSION", "#EXT-X-TARGETDURATION", "#EXT-X-MEDIA-SEQUENCE",
               "#EXT-X-DISCONTINUITY-SEQUENCE", "#EXT-X-DISCONTINUITY", "#EXT-X-PLAYLIST-TYPE",
               "#EXT-X-INDEPENDENT-SEGMENTS", "#EXT-X-BYTERANGE", "#EXT-X-ENDLIST"}
_MEDIA_SUFFIXES = {".ts", ".m4s", ".mp4", ".m4a", ".aac", ".mp3"}
_URI = re.compile(r'(?<=URI=")[^"\r\n]+(?=")')


def _https_origin(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 443)):
        raise RangeUnavailable("The stream uses an unsupported media origin.")
    return parsed.hostname


def _media_playlist(text, url, route):
    origin = _https_origin(url)
    refs = {}

    def local(uri, *, key=False):
        if any(c.isspace() or c in '\\"' for c in uri):
            raise RangeUnavailable("The stream playlist has an invalid media reference.")
        upstream = urljoin(url, uri)
        if _https_origin(upstream) != origin:
            raise RangeUnavailable("The stream playlist refers outside its media origin.")
        suffix = ".key" if key else Path(urlsplit(upstream).path).suffix.lower()
        if not key and suffix not in _MEDIA_SUFFIXES:
            raise RangeUnavailable("The stream playlist contains an unsupported media reference.")
        name = f"{len(refs)}{suffix}"
        refs[f"{route}/{name}"] = upstream
        return name

    rows = text.splitlines()
    if not rows or rows[0].strip() != "#EXTM3U":
        raise RangeUnavailable("The stream did not return an HLS media playlist.")
    safe = []
    for raw in rows:
        line = raw.strip()
        tag = line.partition(":")[0]
        if not line:
            continue
        if not line.startswith("#"):
            safe.append(local(line))
        elif tag in _MEDIA_TAGS:
            safe.append(line)
        elif tag in ("#EXT-X-KEY", "#EXT-X-MAP"):
            if line == "#EXT-X-KEY:METHOD=NONE":
                safe.append(line)
                continue
            hits = list(_URI.finditer(line))
            if len(hits) != 1 or line.count("URI=") != 1:
                raise RangeUnavailable("The stream playlist has invalid media attributes.")
            hit = hits[0]
            safe.append(line[:hit.start()] + local(hit.group(), key=tag == "#EXT-X-KEY") + line[hit.end():])
    if not refs or "#EXT-X-ENDLIST" not in safe:
        raise RangeUnavailable("The stream playlist is incomplete.")
    return ("\n".join(safe) + "\n").encode(), refs


@contextmanager
def hls_media(url, maximum, *, socket_timeout=None):
    """Give FFmpeg a private playlist. All upstream I/O goes through open_media."""
    route = "/" + secrets.token_urlsafe(18)

    def request(url, byte_range):
        if socket_timeout is not None:
            return open_media(url, byte_range, timeout=socket_timeout)
        return open_media(url, byte_range)

    try:
        _https_origin(url)
        with request(url, None) as upstream:
            raw = upstream.read(HLS_PLAYLIST_BYTES + 1)
        if len(raw) > HLS_PLAYLIST_BYTES:
            raise RangeUnavailable("The stream playlist exceeds the supported size.")
        body, routes = _media_playlist(raw.decode("utf-8-sig"), url, route)
    except (OSError, ValueError) as exc:
        raise RangeUnavailable("The stream playlist could not be read.") from exc
    playlist = f"{route}/recording.m3u8"
    stats = {"bytes": 0, "reserved": 0, "limited": False}
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == playlist:
                self.send_response(200)
                self.send_header("Content-Type", "application/vnd.apple.mpegurl")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            url = routes.get(self.path)
            byte_range = self.headers.get("Range")
            if not url or (byte_range and not re.fullmatch(r"bytes=\d+-\d*", byte_range)):
                self.send_error(404)
                return
            reserved = 0
            try:
                with request(url, byte_range) as upstream:
                    size = int(upstream.headers["Content-Length"])
                    content_range = upstream.headers.get("Content-Range", "")
                    returned = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    partial = upstream.status == 206
                    if (size <= 0 or upstream.status not in (200, 206) or (partial and (
                            not returned or int(returned[2]) - int(returned[1]) + 1 != size
                            or int(returned[2]) >= int(returned[3])
                            or (byte_range and int(returned[1]) != int(byte_range[6:].split("-", 1)[0]))))):
                        raise ValueError("Invalid segment response")
                    with lock:
                        if size <= maximum - stats["bytes"] - stats["reserved"]:
                            reserved = size
                            stats["reserved"] += size
                        else:
                            stats["limited"] = True
                    if not reserved:
                        self.send_error(502)
                        return
                    self.send_response(upstream.status)
                    self.send_header("Content-Length", str(size))
                    if upstream.status == 206:
                        self.send_header("Content-Range", content_range)
                    self.end_headers()
                    while reserved and (block := upstream.read(min(reserved, 64 * 1024))):
                        with lock:
                            reserved -= len(block)
                            stats["reserved"] -= len(block)
                            stats["bytes"] += len(block)
                        self.wfile.write(block)
            except (OSError, KeyError, TypeError, ValueError):
                self.close_connection = True
            finally:
                with lock:
                    stats["reserved"] -= reserved

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=lambda: server.serve_forever(poll_interval=0.05), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{playlist}", stats
        finally:
            server.shutdown()
            thread.join()


def playlist_base(url, *, timeout=60, socket_timeout=None):
    """The first timestamp of an HLS playlist (Twitch VODs start near 62 s,
    not 0): what turns its packet times into source seconds."""
    try:
        options = {"socket_timeout": socket_timeout} if socket_timeout is not None else {}
        with hls_media(url, 32 * 1024 ** 2, **options) as (local, _):
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-protocol_whitelist", HLS_PROTOCOLS,
                 "-show_entries", "format=start_time", "-of", "json", local],
                check=True, capture_output=True, timeout=timeout)
        base = float(json.loads(probe.stdout)["format"]["start_time"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        raise RangeUnavailable("The stream playlist could not be read.") from exc
    if not math.isfinite(base) or not 0 <= base < 3600:
        raise RangeUnavailable("The stream playlist has an unexpected timeline.")
    return base


def fetch_hls(url, path, start, end, *, base, height, timeout=180, bytes_limit=256 * 1024 ** 2,
              attempts=2, socket_timeout=None, on_transfer=None):
    """[start, end] of a muxed HLS playlist (a Twitch VOD) to ``path``: the
    segments that cover it, packets copied with their timestamps, verified
    like a byte range (inspect). FFmpeg reads only the segments it needs, so a
    30 s range of a 10-hour VOD is a few segments, not the VOD."""
    path = Path(path)
    if path.is_file():
        try:
            return inspect(path, start, end, height=height, base=base), 0
        except RangeUnavailable:
            pass
    scratch = path.with_suffix(".partial.mkv")
    transferred = None
    try:
        options = {"socket_timeout": socket_timeout} if socket_timeout is not None else {}
        with hls_media(url, bytes_limit, **options) as (local, transferred):
            read_timeout = int(1_000_000 * (socket_timeout or 18))
            command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-copyts",
                       "-protocol_whitelist", HLS_PROTOCOLS, "-rw_timeout", str(read_timeout),
                       "-ss", f"{max(0.0, start - 3.0):.4f}", "-i", local,
                       # With -copyts the cut is on the packets' own clock.
                       "-to", f"{base + end + 1.0:.4f}", "-map", "0:v:0", "-map", "0:a:0",
                       "-c", "copy", "-avoid_negative_ts", "disabled", str(scratch)]
            for attempt in range(attempts):
                try:
                    subprocess.run(command, check=True, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=timeout)
                    if transferred.get("limited"):
                        raise RangeUnavailable("The stream range exceeded its transfer budget.")
                    span = inspect(scratch, start, end, height=height, base=base)
                    break
                except (OSError, subprocess.SubprocessError, RangeUnavailable) as exc:
                    scratch.unlink(missing_ok=True)
                    if attempt + 1 == attempts:
                        if isinstance(exc, RangeUnavailable):
                            raise
                        raise RangeUnavailable("This stream did not serve a usable range.") from exc
        scratch.replace(path)
        return Span(path, span.offset, span.end, span.width, span.height), transferred["bytes"]
    finally:
        scratch.unlink(missing_ok=True)
        if on_transfer is not None and transferred is not None:
            on_transfer(transferred["bytes"])


def fetch(tracks, path, start, end, *, bytes_limit, height, webm_video=False):
    path = Path(path)
    if path.is_file():
        try:
            return inspect(path, start, end, height=height), 0
        except RangeUnavailable:
            pass
    scratch = path.with_suffix(".partial.mkv")
    try:
        with byte_ranges(tracks, bytes_limit) as (inputs, downloaded):
            for attempt in range(2):
                try:
                    copy_packets(inputs, scratch, start, end, http=True, webm_video=webm_video)
                    span = inspect(scratch, start, end, height=height)
                    break
                except RangeUnavailable:
                    if attempt or downloaded["bytes"] >= bytes_limit:
                        raise
                    scratch.unlink(missing_ok=True)
        scratch.replace(path)
        return Span(path, span.offset, span.end, span.width, span.height), downloaded["bytes"]
    finally:
        scratch.unlink(missing_ok=True)
