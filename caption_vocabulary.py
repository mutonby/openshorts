"""Literal, timed corrections for transcripts and caption drafts."""

from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Annotated
from unicodedata import category, normalize

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator


OPTION = "CLIP_CAPTION_VOCABULARY"
MAX_RULES = 100
MAX_LENGTH = 96
MAX_PHRASE_WORDS = 8
_MAX_WIRE_BYTES = 85_000
_MAX_WORD_GAP = 0.75
_LEADING = '([{“‘«‹「『【（《〈\'"¿¡'
_TRAILING = ')]}”’»›」』】）》〉\'".,!?;:…。，、！？；：'


def _fold(text):
    return normalize("NFC", text).casefold()


def _phrase_key(tokens):
    parts = list(tokens)
    parts[0] = parts[0].lstrip(_LEADING)
    parts[-1] = parts[-1].rstrip(_TRAILING)
    return tuple(parts)


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    heard: str = Field(min_length=1, max_length=MAX_LENGTH)
    preferred: str = Field(min_length=1, max_length=MAX_LENGTH)

    @field_validator("heard", "preferred")
    @classmethod
    def phrase(cls, value):
        words = normalize("NFC", value).split()
        if (not words or len(words) > MAX_PHRASE_WORDS
                or any(category(char) in {"Cc", "Cs"} for char in value)):
            raise ValueError(f"Enter up to {MAX_PHRASE_WORDS} words on one line.")
        if not all(_phrase_key(words)):
            raise ValueError("Enter a word or phrase with each correction.")
        return " ".join(words)

    @model_validator(mode="after")
    def spelling_changed(self):
        if self.heard == self.preferred:
            raise ValueError("The two spellings must differ.")
        return self


RuleList = Annotated[list[Correction], Field(max_length=MAX_RULES)]
_wire_rules = TypeAdapter(RuleList)


def unique_rules(rules):
    keys = [_phrase_key(_fold(rule.heard).split()) for rule in rules]
    if len(set(keys)) != len(keys):
        raise ValueError("Each misheard phrase can have one correction.")
    return rules


def parse_option(value):
    if not isinstance(value, str) or len(value.encode("utf-8")) > _MAX_WIRE_BYTES:
        raise ValueError("Invalid saved caption vocabulary.")
    return unique_rules(_wire_rules.validate_json(value))


def compile_rules(rules):
    by_first_word = defaultdict(list)
    for rule in rules:
        key = _phrase_key(_fold(rule.heard).split())
        by_first_word[key[0].rstrip(_TRAILING)].append((key, rule))
    for candidates in by_first_word.values():
        candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return by_first_word


def _replacement(spoken, text, rule, boundary):
    preferred = rule.preferred.split()
    left = text[0].lstrip(_LEADING)
    right = text[-1].rstrip(_TRAILING)
    prefix, suffix = text[0][:len(text[0]) - len(left)], text[-1][len(right):]
    if prefix and not preferred[0].startswith(prefix):
        preferred[0] = prefix + preferred[0]
    if suffix and not preferred[-1].endswith(suffix):
        preferred[-1] += suffix
    if preferred == text:
        return spoken
    if len(preferred) == len(spoken):
        return [{**word, "word": " " + spelling} for word, spelling in zip(spoken, preferred)]

    first = round(spoken[0]["start"] * 1000)
    end = round(min(boundary, max(word["end"] for word in spoken)) * 1000)
    if end - first < len(preferred):
        return spoken
    intervals = [(first + (end - first) * i // len(preferred)) / 1000 for i in range(len(preferred) + 1)]
    context = {name: value for name, value in spoken[0].items() if name not in {"word", "start", "end"}}
    return [{**context, "word": " " + spelling, "start": start, "end": stop}
            for spelling, start, stop in zip(preferred, intervals, intervals[1:])]


def correct_words(words, rules_index, boundaries=()):
    """Correct the longest whole phrase at each position on the existing timeline."""
    text = [word["word"].strip() for word in words]
    folded = [_fold(item) for item in text]
    corrected = []
    matches = Counter()
    index = 0
    while index < len(words):
        candidates = rules_index.get(folded[index].lstrip(_LEADING).rstrip(_TRAILING), ())
        for key, rule in candidates:
            stop = index + len(key)
            if stop > len(words) or _phrase_key(folded[index:stop]) != key:
                continue
            spoken = words[index:stop]
            after = bisect_right(boundaries, spoken[0]["start"])
            boundary = boundaries[after] if after < len(boundaries) else float("inf")
            if (spoken[-1]["start"] >= boundary or any(
                    second["start"] - first["end"] > _MAX_WORD_GAP
                    for first, second in zip(spoken, spoken[1:]))):
                continue
            next_start = words[stop]["start"] if stop < len(words) else boundary
            revised = _replacement(spoken, text[index:stop], rule, min(boundary, next_start))
            if revised is not spoken:
                matches[rule] += 1
            corrected.extend(revised)
            index = stop
            break
        else:
            corrected.append(words[index])
            index += 1
    return corrected, matches


def correct_transcript(transcript, rules):
    """Correct only the job's delivery transcript and leave shared ASR caches raw."""
    if not transcript or not rules:
        return transcript, 0
    from subtitles import merge_continuation_words

    rules_index = compile_rules(rules)
    segments = []
    count = 0
    for segment in transcript.get("segments", []):
        words = merge_continuation_words(segment.get("words") or [])
        corrected, matches = correct_words(words, rules_index)
        if matches:
            count += sum(matches.values())
            segment = {**segment, "words": corrected, "text": " ".join(word["word"].strip() for word in corrected)}
        segments.append(segment)
    if not count:
        return transcript, 0
    result = {**transcript, "segments": segments}
    if "text" in result:
        result["text"] = " ".join(segment["text"].strip() for segment in segments if isinstance(segment.get("text"), str))
    return result, count
