"""Fetching a link of another site (a direct file, a page yt-dlp's generic
extractor reads): yt-dlp's own downloaders only, and a byte budget instead of
a ranged fetch.

A fetch yt-dlp hands to ffmpeg (a ranged download, an HLS stream it will not
read itself) resolves names and follows redirects and playlists in another
program, where ``ssrf_guard.guarded()`` cannot see: a public link could send
it to an address inside the network. YouTube's own ranged path stays as it
is; a link of another site is never ranged (``ssrf_guard.native_fetch_only``).

A job that may use only so many minutes (``SOURCE_CAP_MINUTES``,
``MAX_SOURCE_MINUTES``, an in-process ``cap_minutes``) used to get them by a
ranged fetch. Here the fetch stops at a byte budget sized from those minutes
(``GENERIC_SOURCE_MBPS``), or, for a stream in fragments of known length, once
it holds those minutes; the part that came in is kept when it plays on its own
(a stream, a Matroska or an mp4 whose index comes first), cut locally to the
minutes it may use. One that does not is refused: upload the file.
"""
from __future__ import annotations

import os
import subprocess


def _float_env(name, default):
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return float(default)


# Megabits per second of the source a capped fetch may bring in.
GENERIC_SOURCE_MBPS = _float_env("GENERIC_SOURCE_MBPS", 40.0)


class GenericSourceRefused(RuntimeError):
    """A link of another site led to something that is not used: no other
    route gets a different answer."""


class SourceByteCapReached(Exception):
    """The fetch of a capped link reached its byte budget. Raised from a
    progress hook; not an ``OSError``, so yt-dlp lets it out unwrapped."""

    def __init__(self, files):
        super().__init__("byte budget reached")
        self.files = dict(files)


def generic_byte_budget(range_cap_seconds, duration=None):
    """Bytes a capped fetch may bring in: the seconds it may use at
    ``GENERIC_SOURCE_MBPS``. A source the site says is not much longer than
    that (where YouTube's would be fetched whole) gets its whole length; a
    longer or an unknown one, the paid range."""
    span = max(float(range_cap_seconds or 0), 60.0)
    try:
        dur = float(duration or 0)
    except (TypeError, ValueError):
        dur = 0.0
    if 0 < dur <= max(3 * span, span + 2700):
        span = max(span, dur)
    rate = GENERIC_SOURCE_MBPS if GENERIC_SOURCE_MBPS > 0 else 40.0
    return int(span * rate * 1_000_000 / 8)


def byte_budget_hook(limit, seconds=None):
    """A yt-dlp progress hook that raises ``SourceByteCapReached`` once the
    files it sees add up to more than ``limit`` bytes.

    ``seconds``: also once a stream in fragments (HLS, DASH) of known length
    has its first ``seconds`` in whole fragments, when it carries both picture
    and sound (one of two separate streams cut short would leave the other
    missing). A long VOD then stops at the minutes it may use, as its ranged
    fetch did, rather than at the bytes."""
    seen = {}

    def hook(d):
        if d.get("status") != "downloading":
            return
        key = d.get("tmpfilename") or d.get("filename") or ""
        seen[key] = int(d.get("downloaded_bytes") or 0)
        if sum(seen.values()) > limit:
            raise SourceByteCapReached(seen)
        if not seconds:
            return
        info = d.get("info_dict") or {}
        try:
            index, count = int(d.get("fragment_index") or 0), int(d.get("fragment_count") or 0)
            duration = float(info.get("duration") or 0)
        except (TypeError, ValueError):
            return
        muxed = info.get("vcodec") != "none" and info.get("acodec") != "none"
        # Fragments before the one in flight are whole and in the file.
        if muxed and count and duration and (index - 1) / count * duration > seconds:
            raise SourceByteCapReached(seen)
    return hook


def _seconds(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", "file:" + os.path.abspath(path)],
            check=True, capture_output=True, timeout=60).stdout
        return float(out.decode().strip() or 0)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        return 0.0


def keep_capped_part(files, final, max_seconds):
    """The part a capped fetch brought in (``files``: what the budget hook
    saw), as ``final``: remuxed here with no network access, only from a
    plain media container, and cut to ``max_seconds``. A part that does not
    play (an mp4 whose index comes at the end, one of two streams) raises
    ``GenericSourceRefused``."""
    import ssrf_guard
    files = [p for p in files if p]
    parts = [p for p in files if os.path.exists(p)]
    if len(files) != 1 or len(parts) != 1:
        raise GenericSourceRefused(
            "This file is longer than the minutes this job can use and cannot be "
            "cut short while downloading. Upload the file instead.")
    part = parts[0]
    tmp = final + ".capped.mp4"
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-protocol_whitelist", "file",
             "-format_whitelist", ssrf_guard.PLAIN_MEDIA_FORMATS,
             "-i", "file:" + os.path.abspath(part), "-t", f"{float(max_seconds):.3f}",
             "-map", "0:v:0?", "-map", "0:a:0?", "-c", "copy",
             "-movflags", "+faststart", "file:" + os.path.abspath(tmp)],
            check=True, capture_output=True, timeout=600)
        if not _seconds(tmp):
            raise ValueError("nothing playable")
        os.replace(tmp, final)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as e:
        raise GenericSourceRefused(
            "This file is longer than the minutes this job can use and the part "
            "that fits does not play on its own. Upload the file instead.") from e
    finally:
        for p in (tmp, part):
            try:
                os.remove(p)
            except OSError:
                pass
