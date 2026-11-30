"""Clip-relative caption edits shared by the editor, burn, and downloads."""

import math


MAX_OVERRIDES = 2000


class CaptionControlError(ValueError):
    pass


def normalize_overrides(overrides, duration_seconds=None):
    """Validate the body-relative millisecond ranges from the caption editor."""
    if overrides is None:
        return []
    if not isinstance(overrides, list) or len(overrides) > MAX_OVERRIDES:
        raise CaptionControlError("Invalid caption overrides.")
    bound = round(duration_seconds * 1000) if duration_seconds is not None else math.inf
    result = []
    for item in overrides:
        if not isinstance(item, dict):
            raise CaptionControlError("Invalid caption override.")
        start, end = item.get("startMs"), item.get("endMs")
        hidden, y = item.get("hidden", False), item.get("y")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= bound:
            raise CaptionControlError("A caption override must stay within the clip.")
        if not isinstance(hidden, bool):
            raise CaptionControlError("Invalid caption visibility.")
        if y is not None and (type(y) not in (float, int) or not 0.10 <= y <= 0.90):
            raise CaptionControlError("A caption position must be between 10% and 90%.")
        if hidden or y is not None:
            result.append({"startMs": start, "endMs": end, "hidden": hidden,
                           "y": round(y, 3) if y is not None else None})
    result.sort(key=lambda item: item["startMs"])
    if any(a["endMs"] > b["startMs"] for a, b in zip(result, result[1:])):
        raise CaptionControlError("Caption overrides cannot overlap.")
    return result


def with_overrides(transcript, overrides):
    """Attach saved controls without modifying the shared source transcript."""
    try:
        controls = normalize_overrides(overrides)
    except CaptionControlError:
        controls = []
    return {**transcript, "caption_overrides": controls} if controls else transcript


def recut_caption_state(words, overrides, spans):
    """Carry caption edits across cuts on their already-rendered timeline."""
    moved_words, moved_overrides = [], []
    position = 0.0
    for span in spans:
        start, end = span['start'], span['end']
        for word in words or []:
            if 'start' not in word or 'end' not in word:
                continue
            left, right = max(start, word['start']), min(end, word['end'])
            if left < right:
                moved_words.append({**word, 'start': round(left - start + position, 3),
                                    'end': round(right - start + position, 3)})
        start_ms, end_ms, position_ms = round(start * 1000), round(end * 1000), round(position * 1000)
        for control in overrides or []:
            left, right = max(start_ms, control['startMs']), min(end_ms, control['endMs'])
            if left < right:
                moved_overrides.append({**control, 'startMs': left - start_ms + position_ms,
                                        'endMs': right - start_ms + position_ms})
        position += end - start
    return moved_words, moved_overrides


def translated_words(blocks, lines):
    """Build preview words with each translated line on its original cue span."""
    result = []
    for block, line in zip(blocks, lines):
        text = str(line).split()
        if not text:
            continue
        first, last = round(block[0]["start"] * 1000), round(block[-1]["end"] * 1000)
        if last <= first:
            continue
        if " ".join(text) == " ".join(word["word"] for word in block):
            result += [{"text": word["word"], "startMs": round(word["start"] * 1000),
                        "endMs": round(word["end"] * 1000)} for word in block]
            continue
        if len(text) > last - first:
            text = [" ".join(text)]
        for i, word in enumerate(text):
            begin = first + round(i * (last - first) / len(text))
            end = first + round((i + 1) * (last - first) / len(text))
            result.append({"text": word, "startMs": begin, "endMs": end})
    return result
