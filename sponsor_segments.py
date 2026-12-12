"""Stretches of a YouTube video the clip picker should not land on (SponsorBlock).

A sponsor read, a "like and subscribe" reminder or an intro animation is the
classic bad short: it is loud, well-spoken and on-topic for the channel, so a
transcript ranks it high. SponsorBlock's community marks those stretches on
YouTube videos; yt-dlp ships its client (``--sponsorblock-mark``,
``yt_dlp.postprocessor.SponsorBlockPP``). Here the same API, read through
yt-dlp's own networking (``YoutubeDL.urlopen``, SSRF-guarded like every other
fetch), tells ``main.get_viral_clips`` where not to cut:

* a scoring window that is mostly marked is never shown to the model;
* the windows it is shown carry their marked stretches (``avoid``);
* a returned clip that still overlaps one is trimmed at the edge it crosses,
  or dropped when trimming leaves it under the shortest clip allowed, before
  the ``min_clips`` floor tops the count back up.

A community "Highlight" (``poi_highlight``: the moment most viewers skip to)
is a lead the other way: its window is guaranteed a shortlist slot.

Best effort, like ``twitch_signals``: no YouTube id, the API down or slow, an
answer that does not parse: no segments, and the job runs as before.
``SPONSORBLOCK=0`` turns it off. Privacy: the request names only the first 4
hex characters of the SHA-256 of the video id (the API's k-anonymity form);
the answer holds every video in that bucket and the match is made here.

The pure helpers (``parse_response``, ``shift``, ``coverage``,
``windows_to_score``, ``fit_clip``) are standard-library only and unit-tested.
"""
import hashlib
import json
import os
import urllib.parse
from typing import Iterable, List, Optional

DEFAULT_API = "https://sponsor.ajay.app"
# What a short must not be made of. Left out on purpose: "filler" (a tangent
# can be the funniest minute of a podcast), "hook" (greetings, and the cold
# open a channel cuts as its own teaser) and "music_offtopic" (music videos).
DEFAULT_AVOID = ("sponsor", "selfpromo", "interaction", "intro", "outro", "preview")
# Every skippable category the API knows (https://wiki.sponsor.ajay.app/w/Types);
# SPONSORBLOCK_CATEGORIES may name any of them.
KNOWN = frozenset(("sponsor", "selfpromo", "interaction", "intro", "outro", "preview",
                   "filler", "hook", "music_offtopic"))
HIGHLIGHT = "poi_highlight"

WINDOW_MAX_MARKED = 0.6   # a window this much marked has no short left in it
CLIP_MAX_OVERLAP = 2.0    # seconds of a marked stretch a kept clip may still hold
_MAX_BYTES = 2_000_000    # one hash bucket is a few KB; anything this big is wrong
_TIMEOUT = 6


def enabled() -> bool:
    return os.environ.get("SPONSORBLOCK", "1").strip().lower() not in ("0", "false", "no", "off")


def avoid_categories() -> tuple:
    raw = os.environ.get("SPONSORBLOCK_CATEGORIES")
    if raw is None or not raw.strip():
        return DEFAULT_AVOID
    wanted = [c.strip().lower() for c in raw.split(",")]
    return tuple(dict.fromkeys(c for c in wanted if c in KNOWN))


def api_url() -> str:
    raw = (os.environ.get("SPONSORBLOCK_API") or "").strip().rstrip("/")
    if not raw:
        return DEFAULT_API
    return raw if raw.startswith(("http://", "https://")) else "https://" + raw


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def request_url(video_id: str, categories: Iterable[str], api: str = DEFAULT_API) -> str:
    """The hash-prefix query yt-dlp's SponsorBlockPP makes, for these categories."""
    prefix = hashlib.sha256(video_id.encode("ascii")).hexdigest()[:4]
    query = urllib.parse.urlencode({
        "service": "YouTube",
        "categories": json.dumps(list(categories)),
        "actionTypes": json.dumps(["skip", "poi"]),
    })
    return f"{api}/api/skipSegments/{prefix}?{query}"


def parse_response(data, video_id: str, video_duration: Optional[float] = None,
                   categories: Iterable[str] = DEFAULT_AVOID) -> List[dict]:
    """This video's segments from a hash-bucket answer, as
    ``{"start", "end", "category"}`` on the video's clock, sorted.

    Segments measured on another cut of the video (its ``videoDuration`` off by
    more than SponsorBlockPP tolerates) are dropped when the real length is
    known; whole-video labels (0, 0) and anything malformed are dropped always.
    A highlight is a point: it comes back one second long."""
    wanted = set(categories) | {HIGHLIGHT}
    if not isinstance(data, list):
        return []
    entry = next((d for d in data if isinstance(d, dict) and d.get("videoID") == video_id), None)
    out = []
    for seg in (entry or {}).get("segments") or []:
        if not isinstance(seg, dict) or seg.get("category") not in wanted:
            continue
        span = seg.get("segment")
        if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(map(_number, span))):
            continue
        start, end = float(span[0]), float(span[1])
        if seg["category"] == HIGHLIGHT:
            end = start + 1.0
        if start < 0 or end <= start or (start == 0 and end == 0):
            continue
        measured = seg.get("videoDuration")
        if video_duration and _number(measured) and measured > 0:
            diff = abs(float(video_duration) - float(measured))
            if not (diff < 1 or (diff < 5 and diff / (end - start) < 0.05)):
                continue
        out.append({"start": round(start, 2), "end": round(end, 2), "category": seg["category"]})
    out.sort(key=lambda s: (s["start"], s["end"]))
    return out


def shift(segments: List[dict], offset: float, duration: Optional[float] = None) -> List[dict]:
    """Move video-clock segments onto a file that starts ``offset`` seconds in
    (a partial job) and lasts ``duration``; what falls outside is dropped."""
    limit = float(duration) if duration else float("inf")
    out = []
    for s in segments:
        start, end = s["start"] - offset, s["end"] - offset
        if end <= 0 or start >= limit:
            continue
        out.append({**s, "start": round(max(0.0, start), 2), "end": round(min(limit, end), 2)})
    return out


def coverage(start: float, end: float, segments: List[dict]) -> float:
    """Seconds of [start, end) inside any segment (overlaps counted once)."""
    spans = sorted((max(start, s["start"]), min(end, s["end"])) for s in segments)
    total, reach = 0.0, start
    for lo, hi in spans:
        lo = max(lo, reach)
        if hi > lo:
            total += hi - lo
            reach = hi
    return total


def avoid_only(segments: List[dict]) -> List[dict]:
    return [s for s in segments if s["category"] != HIGHLIGHT]


def highlights(segments: List[dict]) -> List[float]:
    return [s["start"] for s in segments if s["category"] == HIGHLIGHT]


def windows_to_score(windows: List[dict], segments: List[dict]) -> List[dict]:
    """The windows worth showing the model: not mostly a marked stretch."""
    avoid = avoid_only(segments)
    if not avoid:
        return windows
    kept = []
    for w in windows:
        length = max(1e-6, float(w["end"]) - float(w["start"]))
        if coverage(float(w["start"]), float(w["end"]), avoid) / length < WINDOW_MAX_MARKED:
            kept.append(w)
    return kept


def window_notes(start: float, end: float, segments: List[dict]) -> List[list]:
    """The marked stretches inside a window, for its prompt payload."""
    return [[max(start, s["start"]), min(end, s["end"]), s["category"]]
            for s in avoid_only(segments) if s["start"] < end and s["end"] > start][:6]


def fit_clip(clip: dict, segments: List[dict], min_seconds: float) -> Optional[dict]:
    """The clip kept clear of marked stretches, or None when it cannot be.

    One crossing its head or tail is trimmed off when what is left still meets
    ``min_seconds``; a clip that holds one in its middle, or is left too short,
    is dropped. Up to ``CLIP_MAX_OVERLAP`` seconds of overlap are let through
    (a boundary that is a word off is not a sponsor read)."""
    avoid = avoid_only(segments)
    try:
        start, end = float(clip.get("start") or 0), float(clip.get("end") or 0)
    except (TypeError, ValueError):
        return clip
    if not avoid or end <= start or coverage(start, end, avoid) <= CLIP_MAX_OVERLAP:
        return clip
    for s in avoid:
        if min(end, s["end"]) - max(start, s["start"]) <= CLIP_MAX_OVERLAP:
            continue                   # outside, or only grazing it
        if s["start"] <= start:        # crosses the head
            start = s["end"]
        elif s["end"] >= end:          # crosses the tail
            end = s["start"]
        else:                          # sits inside: no clean cut
            return None
        if end - start < min_seconds:
            return None
    return {**clip, "start": round(start, 3), "end": round(end, 3), "sponsorblock_trimmed": True}


def fit_clips(clips: List[dict], segments: List[dict], min_seconds: float) -> List[dict]:
    out = []
    for clip in clips:
        fitted = fit_clip(clip, segments, min_seconds)
        if fitted is not None:
            out.append(fitted)
    return out


def summary(segments: List[dict]) -> str:
    totals = {}
    for s in segments:
        totals[s["category"]] = totals.get(s["category"], 0.0) + (s["end"] - s["start"])
    return ", ".join(f"{cat} {int(round(sec))}s" for cat, sec in sorted(totals.items()))


# --------------------------------------------------------------------------- #
# Network (yt-dlp's client)
# --------------------------------------------------------------------------- #
def fetch(video_id: str, video_duration: Optional[float] = None) -> List[dict]:
    """This video's segments from the SponsorBlock API, on the video's clock.

    Through yt-dlp's networking inside ``ssrf_guard``; one request, no
    retries, a short timeout. Any failure is [] (the API answers 404 for a
    bucket with nothing marked)."""
    categories = avoid_categories()
    if not video_id or not categories:
        return []
    try:
        import ssrf_guard
        from yt_dlp import YoutubeDL
        from yt_dlp.networking.exceptions import HTTPError

        options = {"quiet": True, "no_warnings": True, "noprogress": True,
                   "socket_timeout": _TIMEOUT, "retries": 0}
        url = request_url(video_id, categories, api_url())
        with ssrf_guard.guarded(), ssrf_guard.guarded_downloader(YoutubeDL, options) as ydl:
            try:
                with ydl.urlopen(url) as response:
                    raw = response.read(_MAX_BYTES + 1)
            except HTTPError as e:
                if getattr(e, "status", None) == 404:
                    return []
                raise
        if len(raw) > _MAX_BYTES:
            return []
        return parse_response(json.loads(raw), video_id, video_duration, categories)
    except Exception as e:  # best effort: never fail a job over a hint
        print(f"   ℹ️ SponsorBlock skipped ({type(e).__name__}).")
        return []


def _video_duration(url) -> Optional[float]:
    """The whole video's length from the probe's stored extraction, if any."""
    try:
        import source_cache
        kept = source_cache.info_get(url) or {}
        value = (kept.get("info") or {}).get("duration")
        return float(value) if _number(value) and value > 0 else None
    except Exception as e:  # noqa: BLE001 - the length is optional here
        print(f"⚠️ sponsor_segments: no stored duration ({type(e).__name__}: {e})")
        return None


def segments_for_job(url) -> List[dict]:
    """The marked stretches of this job's YouTube video, on the clock of the
    file the job clips (a partial job starts at ``SOURCE_START_SECONDS``).
    URL-only, so it runs before the download and the early pick gets it too."""
    if not enabled() or not url:
        return []
    try:
        import source_cache
        vid = source_cache.video_id(url)
    except Exception:
        vid = None
    if not vid:
        return []
    segments = fetch(vid, _video_duration(url))
    offset = 0.0
    if os.environ.get("MAX_SOURCE_MINUTES", "").strip():
        try:
            offset = max(0.0, float(os.environ.get("SOURCE_START_SECONDS", "0") or 0))
        except ValueError:
            offset = 0.0
    segments = shift(segments, offset)
    avoid = avoid_only(segments)
    if avoid:
        print(f"   🧹 SponsorBlock: avoiding {len(avoid)} marked stretch(es) ({summary(avoid)}).")
    if highlights(segments):
        print(f"   ⭐ SponsorBlock: {len(highlights(segments))} community highlight(s).")
    return segments
