"""A job's clips grouped into themed collections (a series, a playlist, a montage).

A long talk or podcast yields ten or fifteen clips that are not independent:
three of them are about pricing, four tell the founding story, two argue with
a critic. Posted as a series (or cut together as a montage) they do better
than one by one, and choosing which belong together is what an editor does
next. One model call reads the clips' titles, hooks and the why of each pick
and returns the groups: a title, a one-line description, the clips in viewing
order. Everything it says is checked here (``clean``): only clips that exist,
each in at most one collection, at least two per collection, at most
``MAX_COLLECTIONS``; anything else is dropped rather than trusted.

Gemini (BYOK or managed key) or, self-hosted, the OpenAI-compatible model of
``LLM_BASE_URL`` (``llm_backend``). The result is saved next to the job as
``.collections.json`` and read back by ``GET /api/jobs/{id}/collections``.
"""
import json
import os
from typing import List, Optional

from pydantic import BaseModel, Field

MAX_COLLECTIONS = 6
MIN_CLIPS = 3
MAX_CLIPS = 60
SIDECAR = ".collections.json"
_TITLE_CHARS = 80
_DESCRIPTION_CHARS = 200


class CollectionModel(BaseModel):
    title: str
    description: str = ""
    clip_ids: List[int] = Field(default_factory=list)


class CollectionsResponse(BaseModel):
    collections: List[CollectionModel] = Field(default_factory=list)


class CollectionError(ValueError):
    pass


def _text(value, limit):
    return " ".join(str(value or "").split())[:limit]


def clip_digest(clips) -> List[dict]:
    """What the model reads per clip: an id (1-based, as the dashboard numbers
    them), the title, the hook, why it was picked, its length and score."""
    out = []
    for index, clip in enumerate(clips[:MAX_CLIPS]):
        if not isinstance(clip, dict):
            continue
        try:
            seconds = max(0.0, float(clip.get("end") or 0) - float(clip.get("start") or 0))
        except (TypeError, ValueError):
            seconds = 0.0
        out.append({
            "id": index + 1,
            "title": _text(clip.get("video_title_for_youtube_short") or clip.get("title"), 140),
            "hook": _text(clip.get("hook_text") or clip.get("viral_hook_text"), 160),
            "why": _text(clip.get("why") or clip.get("video_description_for_tiktok"), 240),
            "seconds": round(seconds, 1),
            "score": clip.get("predicted_score") if isinstance(clip.get("predicted_score"), (int, float)) else None,
        })
    return out


def prompt(digest: List[dict], language: Optional[str] = None) -> str:
    lang = f" Write the titles and descriptions in the clips' language ({language})." if language else \
        " Write the titles and descriptions in the clips' language."
    return (
        "You are a short-form video editor planning how to post a batch of clips cut from one "
        "long video. Group the clips that belong together into themed collections: a series "
        "a viewer would binge, or clips that could be cut together into one montage.\n"
        "Rules:\n"
        f"- At most {MAX_COLLECTIONS} collections; each has at least 2 clips; a clip is in at most "
        "one collection. Leave out clips that fit no theme; do not force everything in.\n"
        "- Group by subject, story or argument, not by tone or length.\n"
        "- List each collection's clip ids in the order a viewer should watch them.\n"
        "- title: specific to what the clips say (names, topics), at most 60 characters, no "
        "clickbait words, no emojis. description: one sentence on what the collection covers."
        + lang + "\n"
        "- Base everything on the clip data below; never invent a topic it does not show.\n\n"
        "CLIPS_JSON:\n" + json.dumps(digest, ensure_ascii=False) + "\n\n"
        'Return only: {"collections": [{"title": "...", "description": "...", "clip_ids": [1, 2]}]}'
    )


def clean(raw, clip_count: int) -> List[dict]:
    """The model's answer kept only where it is well formed: known ids, no
    clip twice, at least two clips per collection, at most MAX_COLLECTIONS."""
    items = raw.get("collections") if isinstance(raw, dict) else None
    used, out = set(), []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = _text(item.get("title"), _TITLE_CHARS)
        ids = []
        for value in item.get("clip_ids") or []:
            if type(value) is int and 1 <= value <= clip_count and value not in used and value not in ids:
                ids.append(value)
        if not title or len(ids) < 2:
            continue
        used.update(ids)
        out.append({"title": title, "description": _text(item.get("description"), _DESCRIPTION_CHARS),
                    "clip_indexes": [i - 1 for i in ids]})
        if len(out) == MAX_COLLECTIONS:
            break
    return out


def ask_model(text: str, api_key: Optional[str]) -> dict:
    """One JSON answer: the local OpenAI-compatible model when there is no
    Gemini key and one is configured, else Gemini."""
    import llm_backend
    if not api_key:
        if not llm_backend.active():
            raise CollectionError("Grouping clips needs a Gemini key or a local model.")
        parsed, _ = llm_backend.generate_json(text, CollectionsResponse)
        return parsed
    from google import genai
    from google.genai import types
    import gemini_worker
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite",
        contents=text,
        config=types.GenerateContentConfig(response_mime_type="application/json",
                                           response_schema=CollectionsResponse))
    return CollectionsResponse.model_validate(
        gemini_worker._parse_json_response_text(response.text or "")).model_dump()


def build(clips, api_key: Optional[str], language: Optional[str] = None, ask=ask_model) -> List[dict]:
    digest = clip_digest(clips)
    if len(digest) < MIN_CLIPS:
        raise CollectionError(f"Grouping needs at least {MIN_CLIPS} clips.")
    return clean(ask(prompt(digest, language), api_key), len(digest))


def save(job_dir: str, collections: List[dict], clip_count: int) -> dict:
    record = {"v": 1, "clip_count": clip_count, "collections": collections}
    path = os.path.join(job_dir, SIDECAR)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    os.replace(tmp, path)
    return record


def load(job_dir: str, clip_count: int) -> Optional[dict]:
    """The saved grouping, re-checked against the clips as they are now: a
    clip index past the end (clips removed since) drops out, and a collection
    left under two clips with it."""
    try:
        with open(os.path.join(job_dir, SIDECAR), encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    raw = {"collections": [{"title": c.get("title"), "description": c.get("description"),
                            "clip_ids": [i + 1 for i in c.get("clip_indexes") or [] if type(i) is int]}
                           for c in record.get("collections") or [] if isinstance(c, dict)]}
    return {"v": 1, "clip_count": clip_count, "collections": clean(raw, clip_count)}
