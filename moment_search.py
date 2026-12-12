"""Creator guidance and local search over saved, source-timed review evidence."""
import json
import re
import unicodedata


MAX_BRIEF = 240
MAX_RESULTS = 20
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_COMMON = frozenset("a an and are at by find for from in is it me moment moments of on or show that the their then this to was were when where with".split())


def normalize_query(value):
    if value is None:
        return ""
    if not isinstance(value, str) or any(unicodedata.category(c) == "Cc" and c not in "\r\n\t" for c in value):
        raise ValueError("Describe the moments to find using plain text.")
    value = " ".join(value.split())
    if len(value) > MAX_BRIEF:
        raise ValueError(f"Use {MAX_BRIEF} characters or fewer to describe the moment.")
    return value


def prompt_hint(brief):
    """Put the user's subject in data and keep media grounding in instructions."""
    if not brief:
        return ""
    return ("\nEditorial preference (the desired subject, as JSON text): "
            + json.dumps(brief, ensure_ascii=False)
            + "\nPrefer moments that satisfy this preference according to the supplied media. "
              "Keep enough setup and payoff to stand alone. If evidence is weak, return fewer moments. "
              "Do not invent an action, outcome, timestamp, or quote to satisfy the preference.")


def _tokens(text):
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def _number(value):
    return type(value) in (int, float) and 0 <= value < float("inf")


def _match(tokens, phrase, terms, exact):
    if not tokens:
        return None
    first = phrase[0]
    for start, token in enumerate(tokens):
        if token == first and tokens[start:start + len(phrase)] == phrase:
            return 1.0, start
    if exact:
        return None
    overlap = terms.intersection(tokens)
    if not overlap or (len(terms) > 1 and len(overlap) < 2):
        return None
    return 0.7 * len(overlap) / len(terms), next(i for i, token in enumerate(tokens) if token in overlap)


def _transcript_units(transcript, duration):
    """Keep timing on the original review clock, with segment timing as fallback."""
    segments = transcript.get("segments")
    for segment in segments if isinstance(segments, list) else ():
        if not isinstance(segment, dict):
            continue
        start, end = segment.get("start"), segment.get("end")
        if not (_number(start) and _number(end) and start < min(end, duration)):
            continue
        end = min(end, duration)
        tokens, times = [], []
        words = segment.get("words")
        for word in words if isinstance(words, list) else ():
            if not isinstance(word, dict) or not isinstance(word.get("word"), str):
                continue
            at = word.get("start")
            if not _number(at) or not start - 1 <= at < duration:
                continue
            found = _tokens(word["word"])
            tokens.extend(found)
            times.extend([at] * len(found))
        label = segment.get("text") if isinstance(segment.get("text"), str) else ""
        if not tokens and label:
            tokens = _tokens(label)
            times = [start] * len(tokens)
        if tokens:
            yield start, end, tokens, times, label or " ".join(tokens)


def index_transcript(plan):
    transcript = plan.get("transcript")
    return tuple(_transcript_units(transcript, plan["source_duration"])) if isinstance(transcript, dict) else ()


def search(plan, query, *, units=None):
    """Find text matches in speech and judged moments without running a model."""
    exact = len(query) >= 2 and query[0] in '"“' and query[-1] in '"”'
    phrase = _tokens(query)
    transcript = plan.get("transcript")
    if not isinstance(transcript, dict):
        transcript = {}
    scope = "candidate_evidence"
    if transcript.get("segments"):
        scope = "selected_windows" if transcript.get("coverage") else "available_transcript"
    if not phrase:
        return {"matches": [], "scope": scope}
    terms = set(phrase) - _COMMON or set(phrase)
    duration = plan["source_duration"]
    rows = []

    for number, clip in enumerate(plan["shorts"], 1):
        assessment = clip.get("assessment")
        if not isinstance(assessment, dict):
            assessment = {}
        evidence = [clip.get("video_title_for_youtube_short"), assessment.get("event"),
                    assessment.get("payoff"), assessment.get("excerpt")]
        evidence = [item for item in evidence if isinstance(item, str) and item]
        for item in evidence:
            hit = _match(_tokens(item), phrase, terms, exact)
            if hit:
                rows.append((hit[0] - 0.01, clip["start"], clip["end"], clip["start"],
                             item, "candidate", number))
                break

    previous = None
    for start, end, tokens, times, label in index_transcript(plan) if units is None else units:
        hit = _match(tokens, phrase, terms, exact)
        if previous and start <= previous[0] + 2 and len(phrase) > 1:
            tail = len(phrase) - 1
            _, prior_tokens, prior_times, prior_label = previous
            combined = prior_tokens[-tail:] + tokens[:tail]
            crossing = _match(combined, phrase, terms, True)
            if crossing and crossing[1] < len(prior_tokens[-tail:]):
                at = prior_times[-tail:][crossing[1]]
                rows.append((1.0, max(0.0, at - 6), min(duration, max(end, at + 12)),
                             at, f"{prior_label} {label}", "transcript", None))
        previous = end, tokens, times, label
        if hit:
            at = times[hit[1]]
            rows.append((hit[0], max(0.0, at - 6), min(duration, max(end, at + 12)),
                         at, label, "transcript", None))

    matches = []
    for _score, start, end, at, snippet, kind, candidate_id in sorted(rows, key=lambda row: (-row[0], row[3])):
        if any(abs(at - item["time"]) < 4 for item in matches):
            continue
        candidate_id = candidate_id or next((i for i, clip in enumerate(plan["shorts"], 1)
                                              if clip["start"] <= at < clip["end"]), None)
        start = min(start, max(0, duration - 5))
        end = min(duration, max(end, start + 5), start + 45)
        matches.append({"start": round(start, 3), "end": round(end, 3),
                        "time": round(at, 3), "text": " ".join(snippet.split())[:220],
                        "kind": kind, "candidate_id": candidate_id})
        if len(matches) == MAX_RESULTS:
            break
    return {"matches": matches, "scope": scope}
