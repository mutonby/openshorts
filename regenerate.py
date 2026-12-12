"""Replacing a clip with the next moment the job already found.

An automatic gaming job (gaming_moments.choose, candidate_review.assess)
proposes more moments than it delivers and checks them best first only until
enough hold up. The ones never checked are paid for and fitted to their
incident: they are kept here as the job's reserve, best first, and a clip is
replaced from it in two cases:

- its render fails twice (main.py, after the retry): at most AUTO_REPLACE_MAX
  per job;
- the user asks for another moment (``main.py --replace-clip N``).

Each candidate is checked like any other before it is used, at most
CHECKS_PER_REPLACE per replacement, and one that does not hold up is dropped
from the reserve. Nothing is invented: when the reserve runs out the clip
stays as it was and the job says so. Never filler.
"""
RESERVE_MAX = 10
AUTO_REPLACE_MAX = 2
CHECKS_PER_REPLACE = 3

# What a reserve entry keeps of a proposal (gaming_moments.proposals +
# choose): enough to check and render it, nothing from a previous check.
FIELDS = ("start", "end", "skip", "cuts", "proposed", "moment", "predicted_score", "score_parts",
          "viral_hook_text", "video_title_for_youtube_short", "video_description_for_tiktok",
          "video_description_for_instagram", "why")


def _entry(clip):
    return {key: clip[key] for key in FIELDS if key in clip}


def reserve(proposed, delivered):
    """The moments that were fitted but never checked, best first: those
    the user can still get without a new watch of the footage. Moments
    that were checked (kept or refused) are not in it."""
    taken = {(round(float(c["start"]), 3), round(float(c["end"]), 3)) for c in delivered}
    left = [c for c in proposed if not c.get("assessment") and c.get("moment")
            and (round(float(c["start"]), 3), round(float(c["end"]), 3)) not in taken]
    left.sort(key=lambda c: -float(c.get("predicted_score") or 0))
    return [_entry(c) for c in left[:RESERVE_MAX]]


def next_candidate(pool, check, holds, *, tries=CHECKS_PER_REPLACE):
    """(clip, refused): the first moment of ``pool`` that holds up, checked
    with ``check(entry) -> assessed clip``; ``pool`` loses every entry looked
    at. (None, refused) when none of ``tries`` did, or the pool is empty."""
    refused = 0
    while pool and refused < tries:
        entry = pool.pop(0)
        assessed = check(dict(entry))
        if assessed is not None and holds(assessed):
            return assessed, refused
        refused += 1
    return None, refused


def replaced(clip, reason):
    """What the new clip records about the one it replaced."""
    return {"reason": reason, "start": clip.get("start"), "end": clip.get("end"),
            "title": str(clip.get("video_title_for_youtube_short") or "")[:100]}


def _number(value, low, high):
    if type(value) not in (int, float) or value != value or not low <= value <= high:
        return None
    return float(value)


def clean(entry, duration):
    """A reserve entry read back from the job directory, rebuilt from its
    numbers and its text only, or None when it is not a moment of this
    source. Nothing in it is used as markup, a path or a filter."""
    import gaming_moments

    if not isinstance(entry, dict):
        return None
    start, end = _number(entry.get("start"), 0, duration), _number(entry.get("end"), 0, duration)
    moment = entry.get("moment") if isinstance(entry.get("moment"), dict) else {}
    if start is None or end is None or end - start < 1.0:
        return None
    payoff = _number(moment.get("payoff"), start, end)
    out = {"start": round(start, 3), "end": round(end, 3),
           "predicted_score": _number(entry.get("predicted_score"), 0, 100) or 0.0,
           "moment": {"payoff": round(payoff if payoff is not None else start + (end - start) * 0.7, 3),
                      "kind": gaming_moments.kind(moment.get("kind")),
                      **{key: " ".join(str(moment.get(key) or "").split())[:240]
                         for key in ("setup", "event", "outcome")}}}
    for key, size in (("viral_hook_text", 80), ("video_title_for_youtube_short", 100),
                      ("video_description_for_tiktok", 300), ("video_description_for_instagram", 300),
                      ("why", 200)):
        out[key] = " ".join(str(entry.get(key) or "").split())[:size]
    skip = []
    for pair in entry.get("skip") or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = _number(pair[0], start, end), _number(pair[1], start, end)
            if a is not None and b is not None and a < b:
                skip.append([round(a, 3), round(b, 3)])
    if skip:
        out["skip"] = skip[:1]
    cuts = [round(c, 3) for c in (_number(v, start, end) for v in entry.get("cuts") or ()) if c is not None]
    if cuts:
        out["cuts"] = cuts[:50]
    parts = []
    for part in entry.get("score_parts") or ():
        if not isinstance(part, dict):
            continue
        value, top = _number(part.get("value"), 0, 100), _number(part.get("max"), 0, 100)
        if value is None or not top:
            continue
        parts.append({"key": str(part.get("key") or "")[:40], "label": str(part.get("label") or "")[:60],
                      "value": value, "max": top, "source": "measured" if part.get("source") == "measured" else "ai"})
    out["score_parts"] = parts
    return out


# ---------------------------------------------------------------------------
# The files of a clip being replaced. The old clip is moved aside, never
# deleted: the new one is the only file of its name while it renders, and the
# old one comes back if the replacement does not commit (render failed, job
# killed, server stopped). A stash keeps PENDING until the job's metadata
# names the new clip.
# ---------------------------------------------------------------------------
STASH_DIR = ".replaced"
PENDING = ".pending"


def _base(output_dir):
    """The job's file stem, from its one metadata file; None without one."""
    import os

    found = [name[:-len("_metadata.json")] for name in os.listdir(output_dir)
             if name.endswith("_metadata.json") and not name.startswith(".")]
    return found[0] if len(found) == 1 else None


def _clip_files(output_dir, number):
    """Clip ``number``'s files: ``<base>_clip_<n>.*`` and its derived copies
    (``hooked_<ts>_<base>_clip_<n>.mp4``..). Matched on the job's own stem, so a
    title that itself reads ``_clip_1.`` does not take the other clips along."""
    import os

    base = _base(output_dir)
    if base is None:
        raise OSError("The job's metadata file was not found.")
    marker = f"{base}_clip_{int(number)}."
    out = []
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        at = name.find(marker)
        if (at == 0 or (at > 0 and name[at - 1] == "_")) and not name.startswith(".") \
                and os.path.isfile(path) and not os.path.islink(path):
            out.append(name)
    return out


def stash(output_dir, number, now=None):
    """Move clip ``number``'s files (the clean clip, its sidecars, every
    derived copy) into a new pending stash of the job. Returns its path."""
    import os
    import time

    directory = os.path.join(output_dir, STASH_DIR, f"clip_{int(number)}_{int(now or time.time() * 1000)}")
    os.makedirs(directory)
    with open(os.path.join(directory, PENDING), "w"):
        pass
    for name in _clip_files(output_dir, number):
        os.replace(os.path.join(output_dir, name), os.path.join(directory, name))
    return directory


def read_metadata(path):
    """The job's metadata as it is on disk now, or None."""
    import json

    try:
        with open(path) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def merge(current, ours, number):
    """``current`` (the metadata on disk) with clip ``number``, the reserve and
    the replacement's outcome taken from ``ours``; None when ``current`` is not
    the same job's clip list."""
    if not isinstance(current, dict):
        return None
    shorts, mine = current.get("shorts"), ours.get("shorts")
    if not isinstance(shorts, list) or not isinstance(mine, list) or len(shorts) != len(mine) \
            or not 1 <= int(number) <= len(mine):
        return None
    current["shorts"][int(number) - 1] = mine[int(number) - 1]
    for key in ("reserve", "replacement"):
        if key in ours:
            current[key] = ours[key]
    return current


def _committed(output_dir, name):
    """The metadata already names stash ``name`` as its replacement: the job
    was stopped between writing it and marking the stash done."""
    base = _base(output_dir)
    record = (read_metadata(f"{output_dir}/{base}_metadata.json") or {}).get("replacement") if base else None
    return isinstance(record, dict) and record.get("status") == "replaced" and record.get("stash") == name


def commit(directory):
    """The job's metadata names the new clip: the stash is the old version."""
    import os

    try:
        os.remove(os.path.join(directory, PENDING))
    except FileNotFoundError:
        pass


def restore_pending(output_dir, number):
    """Put back every uncommitted stash of clip ``number``, oldest last so the
    clip that was delivered ends up in place. What a failed replacement left
    under the clip's name goes. Returns how many stashes came back."""
    import os

    root = os.path.join(output_dir, STASH_DIR)
    prefix = f"clip_{int(number)}_"
    try:
        pending = sorted((name for name in os.listdir(root) if name.startswith(prefix)
                          and os.path.isfile(os.path.join(root, name, PENDING))),
                         key=lambda name: int(name[len(prefix):]) if name[len(prefix):].isdigit() else 0,
                         reverse=True)
    except OSError:
        return 0
    restored = 0
    for name in pending:
        directory = os.path.join(root, name)
        if _committed(output_dir, name):
            commit(directory)
            continue
        restored += 1
        try:
            leftovers = _clip_files(output_dir, number)
        except OSError:
            leftovers = []  # no metadata to name them by: nothing is removed
        for leftover in leftovers:
            os.remove(os.path.join(output_dir, leftover))
        for kept in os.listdir(directory):
            if kept != PENDING:
                os.replace(os.path.join(directory, kept), os.path.join(output_dir, kept))
        os.remove(os.path.join(directory, PENDING))
        os.rmdir(directory)
    return restored
