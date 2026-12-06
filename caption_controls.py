"""Clip-relative caption edits shared by the editor, burn, and downloads."""

import math
import re


MAX_OVERRIDES = 2000
SPEAKER_IDS = frozenset(str(i) for i in range(1, 9))


class CaptionControlError(ValueError):
    pass


def normalize_speakers(speakers):
    """Validate the clip's named speaker colors before they reach the render."""
    if speakers is None:
        return {}
    if not isinstance(speakers, dict) or len(speakers) > len(SPEAKER_IDS):
        raise CaptionControlError("A clip can have up to eight caption speakers.")
    result = {}
    for ident, style in speakers.items():
        if ident not in SPEAKER_IDS or not isinstance(style, dict):
            raise CaptionControlError("Invalid caption speaker.")
        name, color = style.get("name"), style.get("color")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 32 or re.search(r"[\x00-\x1f\x7f]", name):
            raise CaptionControlError("Enter a speaker name of up to 32 characters.")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise CaptionControlError("Choose a valid speaker color.")
        result[ident] = {"name": name.strip(), "color": color.upper()}
    return result


def normalize_overrides(overrides, duration_seconds=None, *, speakers=None):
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
        hidden, y, group = item.get("hidden", False), item.get("y"), item.get("group", False)
        speaker = item.get("speaker")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= bound:
            raise CaptionControlError("A caption override must stay within the clip.")
        if not isinstance(hidden, bool):
            raise CaptionControlError("Invalid caption visibility.")
        if not isinstance(group, bool):
            raise CaptionControlError("Invalid caption grouping.")
        if y is not None and (type(y) not in (float, int) or not 0.10 <= y <= 0.90):
            raise CaptionControlError("A caption position must be between 10% and 90%.")
        if speaker is not None and (not isinstance(speaker, str) or speaker not in SPEAKER_IDS
                                    or (speakers is not None and speaker not in speakers)):
            raise CaptionControlError("Choose an existing caption speaker.")
        if hidden or y is not None or group or speaker is not None:
            result.append({"startMs": start, "endMs": end, "hidden": hidden,
                           "y": round(y, 3) if y is not None else None,
                           **({"group": True} if group else {}),
                           **({"speaker": speaker} if speaker else {})})
    result.sort(key=lambda item: item["startMs"])
    if any(a["endMs"] > b["startMs"] for a, b in zip(result, result[1:])):
        raise CaptionControlError("Caption overrides cannot overlap.")
    return result


def with_overrides(transcript, overrides, speakers=None):
    """Attach saved controls without modifying the shared source transcript."""
    try:
        controls = normalize_overrides(overrides)
    except CaptionControlError:
        controls = []
    if not controls:
        return transcript
    try:
        roster = normalize_speakers(speakers)
    except CaptionControlError:
        roster = {}
    return {**transcript, "caption_overrides": controls, **({"caption_speakers": roster} if roster else {})}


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
