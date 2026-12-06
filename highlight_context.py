"""Source chapter and timed-speech evidence for the staged highlight picker."""

import bisect
import json
import math
import re
from urllib.parse import urlsplit

from review_transcript import caption_ranges


_CAPTION_BYTES = 12 * 1024 * 1024
_GENERIC_CHAPTER = re.compile(r"^(?:intro(?:duction)?|outro|sponsor(?: break)?|break|intermission|chapter\s+\d+|credits)$", re.I)
_MILESTONE = re.compile(r"\b(?:reveal|decision|result|record|launch|liftoff|takeoff|landing|separation|cutoff|"
                       r"walkout|finale|winner|victory|defeat|match point|announcement)\b", re.I)
_DECISIVE_CHAPTER = re.compile(r"^(?:the )?(?:launch|final result)s?$|\b(?:liftoff|takeoff|landing|separation|"
                               r"cutoff|new record|victory|defeat|winner announced)\b", re.I)
_PREPARATION = re.compile(r"\b(?:go for|ready for|prepar(?:e|ing|ation)|preview|practice|overview|countdown)\b", re.I)
_OUTCOME = re.compile(r"\b(?:still alive|(?:he|she|it|they)(?:'s|'re| is| are) alive|it's working|it worked|"
                      r"(?:we|i|he|she|they) (?:did|made|got) it|finally (?:got|made|found|finished)|"
                      r"(?:we|i) found (?:it|him|her|them|the\b)|(?:he|she|it) got (?:up|out|away)|"
                      r"(?:he|she|it)(?:'s| is) up again|turned out|turns out|"
                      r"(?:we|i) (?:won|lost)\b)", re.I)
_SETUP = re.compile(r"\b(?:watch out|be careful|what happens|where(?:'s| is| did)|how (?:are|can|do)|"
                    r"can we|can't (?:lose|find|reach|follow)|going to (?:get|lose|try)|what if|hold on)\b", re.I)
_RISK = re.compile(r"\b(?:get(?:s|ting)? (?:hit|caught|run over|ran over)|(?:hit|ran) by|"
                   r"danger|trapped|stuck|fell|almost|running out of|coming for|can't keep up)\b", re.I)
_REACTION = re.compile(r"\[\s*(?:screaming|laughter|applause|cheering|gasp)\s*\]|\b(?:oh my (?:gosh|god)|no way|i can't believe)\b", re.I)
_NEGATIVE = re.compile(r"\b(?:if|maybe|pretend|hope|imagine|suppose|thought|wish)\b", re.I)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _short_text(text, limit=140):
    return " ".join(text.split())[:limit] if isinstance(text, str) else ""


def chapters(info, duration):
    output = []
    for chapter in info.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        at = chapter.get("start_time")
        title = _short_text(chapter.get("title"), 85)
        if _number(at) and 8 <= at < duration - 1 and title and not _GENERIC_CHAPTER.fullmatch(title):
            strength = .40
            if not _PREPARATION.search(title):
                if _DECISIVE_CHAPTER.search(title):
                    strength = .88
                elif _MILESTONE.search(title):
                    strength = .68
            output.append({"kind": "chapter", "time": at, "title": title, "strength": strength})
    return sorted(output, key=lambda point: point["time"])[:200]


def _caption_url(url):
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and parsed.hostname in {"www.youtube.com", "youtube.com"}
                and parsed.path == "/api/timedtext" and parsed.port in (None, 443)
                and parsed.username is None and parsed.password is None)
    except (TypeError, ValueError, AttributeError):
        return False


def caption_transcript(rows, duration, language):
    segments = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        start, seconds = row.get("start"), row.get("dur")
        text = _short_text(row.get("text"), 750)
        if (not _number(start) or not _number(seconds) or not 0 <= start < duration
                or not .09 <= seconds <= 60 or not text):
            continue
        end = min(duration, start + seconds)
        segments.append({"start": start, "end": end, "text": text, "provider_caption": True})
    if not segments:
        return None
    segments.sort(key=lambda row: row["start"])
    return {"segments": segments, "language": language, "coverage": caption_ranges(segments, duration),
            "asr_coverage": []}


def source_captions(info, duration, audio_language=None):
    """Fetch the original track already identified by the source resolver."""
    import caption_tracks
    import ssrf_guard
    from yt_dlp import YoutubeDL
    from yt_dlp.networking.exceptions import RequestError
    from yt_dlp.utils import YoutubeDLError

    def base(label):
        return label.split("-", 1)[0].lower() if isinstance(label, str) else ""

    original_language = info.get("language")
    if original_language and audio_language and base(original_language) != base(audio_language):
        return None
    requested = audio_language or original_language
    try:
        kind, key, _ = caption_tracks.choose_track(info, requested)
        if not key or (requested and base(key) != base(requested)) or (not requested and kind != "auto"):
            return None
        pool = info.get("subtitles" if kind == "manual" else "automatic_captions") or {}
        track = next((item for item in pool.get(key, []) if item.get("ext") == "json3"
                      and _caption_url(item.get("url"))), None)
        if not track:
            return None
        options = {"quiet": True, "socket_timeout": 7, "retries": 0, "noprogress": True}
        with ssrf_guard.guarded(), ssrf_guard.guarded_downloader(YoutubeDL, options) as ydl:
            with ydl.urlopen(track["url"]) as response:
                raw = response.read(_CAPTION_BYTES + 1)
        if len(raw) > _CAPTION_BYTES:
            return None
        data = json.loads(raw)
        if not isinstance(data, dict) or len(data.get("events") or []) > 60_000:
            return None
        return caption_transcript(caption_tracks.parse_json3(data), duration, base(key))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RequestError, YoutubeDLError):
        return None


def speech_payoffs(transcript, duration):
    """An outcome with nearby setup, risk or reaction on the source clock."""
    if not transcript or transcript.get("language") != "en":
        return []
    segments = transcript["segments"]
    times = [row["start"] for row in segments]
    result = []
    for index, row in enumerate(segments):
        at, text = row["start"], row["text"]
        if at < 12 or at >= duration - 1 or not _OUTCOME.search(text):
            continue
        clauses = re.split(r"(?<=[.!?])\s+", text)
        if not any(_OUTCOME.search(clause) and not clause.endswith("?")
                   and not _NEGATIVE.search(clause.split(".", 1)[0]) for clause in clauses):
            continue
        prior = segments[bisect.bisect_left(times, at - 33, hi=index):index]
        following = segments[index:bisect.bisect_right(times, at + 6, lo=index)]
        setup = [item for item in prior if _SETUP.search(item["text"])]
        risk = any(_RISK.search(item["text"]) for item in prior)
        reaction = any(_REACTION.search(item["text"]) for item in [*prior[-5:], *following])
        if not ((setup and (risk or reaction)) or (risk and reaction)):
            continue
        continuation = segments[index:bisect.bisect_right(times, at + 13, lo=index)]
        outcomes = [item for item in continuation if _OUTCOME.search(item["text"])]
        supporting = [_short_text(item["text"], 100) for item in outcomes]
        finish = max(at + 5.0, outcomes[-1]["end"] + 4.0)
        strength = .55 + .14 * bool(risk) + .13 * bool(reaction) + .08 * (len(setup) >= 2)
        result.append({"kind": "payoff", "time": at, "start": setup[0]["start"] if setup else max(0, at - 22),
                       "end": min(duration, finish), "strength": round(strength, 3),
                       "quote": _short_text(" ".join(dict.fromkeys(supporting)), 135)})
    picked = []
    for point in sorted(result, key=lambda item: (-item["strength"], item["time"])):
        if all(abs(point["time"] - item["time"]) >= 32 for item in picked):
            picked.append(point)
            if len(picked) == 36:
                break
    return sorted(picked, key=lambda item: item["time"])
