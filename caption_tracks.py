"""Picking and parsing a YouTube caption track (pure helpers).

Shared by the free transcript tool (free_tools.py) and the job pipeline
(highlight_context.py). Kept apart from free_tools so the pipeline does not
import that web router (and, through it, the cloud package) to read captions.
"""
import json
import re
from typing import Optional


def _base_lang(code: str) -> str:
    return (code or "").split("-")[0].lower()


def choose_track(info: dict, lang: Optional[str] = None):
    """Pick the caption track to return: ``(kind, key, languages)``.

    kind is "manual" or "auto" (YouTube's speech recognition), key the entry
    in ``subtitles`` / ``automatic_captions``, languages what the user can
    switch to. Machine translations of the auto track (every other key in
    ``automatic_captions``) are never offered: they are not a transcript.
    Returns ``(None, None, languages)`` when the video has no captions.
    """
    manual = {k: v for k, v in (info.get("subtitles") or {}).items()
              if k != "live_chat" and v}
    auto = info.get("automatic_captions") or {}
    video_lang = info.get("language") or ""
    orig = [k for k in auto if k.endswith("-orig")]
    # Some videos list the ASR track under the plain language code only.
    if not orig and video_lang and video_lang in auto:
        orig = [video_lang]

    # ``request`` is what the page sends back as ``lang`` to switch track:
    # the plain code for a human track, ``<code>-orig`` for YouTube's ASR one.
    languages = [{"code": k, "kind": "manual", "request": k,
                  "name": _track_name(manual[k], k)} for k in manual]
    for k in orig:
        code = k[:-5] if k.endswith("-orig") else k
        languages.append({"code": code, "kind": "auto", "request": f"{code}-orig",
                          "name": _track_name(auto[k], code) + " (auto-generated)"})

    video_base = _base_lang(video_lang)
    languages.sort(key=lambda l: (_base_lang(l["code"]) != video_base,
                                  _base_lang(l["code"]) != "en", l["kind"] != "manual",
                                  l["name"].lower()))

    def auto_key(code):
        for k in orig:
            if k == f"{code}-orig" or k == code:
                return k
        return None

    if lang and lang.endswith("-orig"):
        k = auto_key(lang[:-5])
        if k:
            return "auto", k, languages
        lang = lang[:-5]
    if lang:
        if lang in manual:
            return "manual", lang, languages
        k = auto_key(lang)
        if k:
            return "auto", k, languages
    # Default: a human track in the spoken language, then the auto track in
    # the spoken language, then any human track (English first), then any auto.
    if video_lang:
        for k in manual:
            if k == video_lang or _base_lang(k) == _base_lang(video_lang):
                return "manual", k, languages
    if orig:
        return "auto", orig[0], languages
    if manual:
        for k in manual:
            if _base_lang(k) == "en":
                return "manual", k, languages
        return "manual", next(iter(manual)), languages
    return None, None, languages


def _track_name(formats, code):
    for f in formats or []:
        if f.get("name"):
            return re.sub(r"\s*\(.*?\)\s*$", "", f["name"]).strip() or code
    return code


def parse_json3(data) -> list:
    """YouTube json3 captions -> [{start, dur, text}] in seconds.

    Events without segments are window/style markers; ``\\n``-only events are
    the line breaks of the rolling auto captions. Both are dropped.
    """
    if isinstance(data, (bytes, str)):
        data = json.loads(data)
    out = []
    for ev in data.get("events") or []:
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs)
        text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
        if not text:
            continue
        start = (ev.get("tStartMs") or 0) / 1000.0
        dur = (ev.get("dDurationMs") or 0) / 1000.0
        out.append({"start": round(start, 3), "dur": round(dur, 3), "text": text})
    # Auto captions overlap (each line stays on screen until the next one
    # ends); clamp so exported SRT cues never collide.
    for a, b in zip(out, out[1:]):
        if a["start"] + a["dur"] > b["start"]:
            a["dur"] = round(max(0.0, b["start"] - a["start"]), 3)
    return out
