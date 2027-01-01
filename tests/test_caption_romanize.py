"""Devanagari captions can be romanized to Hinglish (issue #220)."""
import pytest

subtitles = pytest.importorskip("subtitles")


def test_romanize_hindi_greeting():
    assert subtitles.romanize_devanagari("नमस्ते") == "namaste"
    assert subtitles.romanize_devanagari("आप कैसे हैं?") == "aap kaise hain?"


def test_romanize_leaves_latin_text_unchanged():
    assert subtitles.romanize_devanagari("Hello world") == "Hello world"
    assert subtitles.romanize_devanagari("") == ""


def _hindi_transcript():
    return {"language": "hi", "segments": [{"words": [
        {"word": "नमस्ते", "start": 0.0, "end": 0.5},
        {"word": " आप", "start": 0.6, "end": 1.0},
    ]}]}


def test_caption_romanize_env_applies_to_export(monkeypatch):
    monkeypatch.setenv("CAPTION_ROMANIZE", "1")
    srt = subtitles.clip_subtitle_text(_hindi_transcript(), 0.0, 2.0, fmt="srt")
    assert "namaste aap" in srt


def test_captions_stay_devanagari_by_default(monkeypatch):
    monkeypatch.delenv("CAPTION_ROMANIZE", raising=False)
    srt = subtitles.clip_subtitle_text(_hindi_transcript(), 0.0, 2.0, fmt="srt")
    assert "नमस्ते" in srt
