import os
import re
import subprocess
import sys

from ffmpeg_utils import (video_encode_args, escape_filter_value, QUALITY,
                          METADATA_SCRUB, finished_before_crash)
import gpu_decode


_STDIO_CONFIGURED = False

# Shared faster-whisper config so both transcription paths (this module and
# main.transcribe_video) behave identically. "small" is meaningfully better at
# German than "base" without being much slower on CPU.
DEFAULT_WHISPER_MODEL = "small"


def get_whisper_config():
    """Return the faster-whisper model config, overridable via env vars."""
    return {
        "model_size": os.environ.get("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
        "device": os.environ.get("WHISPER_DEVICE", "cpu"),
        "compute_type": os.environ.get("WHISPER_COMPUTE", "int8"),
    }


# Decode params shared by both transcription paths. condition_on_previous_text
# is off to avoid repetition/hallucination loops; vad_filter drops silence.
WHISPER_TRANSCRIBE_PARAMS = {
    "beam_size": 5,
    "vad_filter": True,
    "condition_on_previous_text": False,
    "word_timestamps": True,
}


def merge_continuation_words(words):
    """Merge faster-whisper continuation fragments into their base word.

    faster-whisper marks a word boundary with a LEADING SPACE on each token.
    Compound-word fragments (e.g. "-Kanal.", ".200") arrive WITHOUT a leading
    space and belong to the preceding word. Without merging, "YouTube" and
    "-Kanal." get space-joined into "YouTube -Kanal." or split across subtitle
    blocks. We concatenate such fragments onto the previous word and extend its
    end time. Normal words keep their leading space, so real word boundaries
    (e.g. "ich habe") are never glued together.

    Returns a new list; the input dicts are not mutated.
    """
    merged = []
    for word in words:
        text = word.get("word", "")
        if merged and isinstance(text, str) and text and not text.startswith(" "):
            prev = merged[-1]
            prev["word"] = f"{prev.get('word', '')}{text}"
            if word.get("end") is not None:
                prev["end"] = word["end"]
        else:
            merged.append(dict(word))
    return merged


def _configure_stdio():
    global _STDIO_CONFIGURED
    if _STDIO_CONFIGURED:
        return
    _STDIO_CONFIGURED = True
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if not stream or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _log(message):
    _configure_stdio()
    stream = sys.stdout
    text = str(message)
    try:
        stream.write(text + "\n")
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        stream.write(safe_text + "\n")
    stream.flush()


def _escape_ffmpeg_filter_value(value):
    """Escape a path/value for use inside a quoted FFmpeg filter argument.

    NOTE: an apostrophe in the path cannot be made safe here. ffmpeg's
    filtergraph parser is not a shell — the shell idiom ``'\\''`` was tried on
    29-jul-2026 and is worse than doing nothing: it drops the apostrophe AND
    swallows the following option, so ``ass='…Earth'\\''s.ass':fontsdir='…'``
    resolved to a filename of "…Earths.ass:fontsdir=…" and failed to open.

    The only reliable answer is to keep apostrophes OUT of any path that is
    interpolated into a filter. Callers generate their own subtitle filenames,
    so they control this: use a neutral name (``subs_<i>_<ts>.ass``), never one
    derived from a video title.

    The implementation now lives in ffmpeg_utils so the reframe engine can use
    it too: it was building `sendcmd=f='<abs path>'` unescaped, which is the
    same bug this function was written for.
    """
    return escape_filter_value(value)


def _normalize_subtitle_word(value):
    return " ".join(str(value or "").split())


def transcribe_audio(video_path):
    """
    Transcribe audio from a video file via the configured ASR backend.
    Returns transcript in the same format as main.py for compatibility.
    """
    # Lazy import: transcribe_backends imports helpers from this module.
    from transcribe_backends import transcribe_media

    _log(f"🎙️  Transcribing audio from: {video_path}")
    transcript = transcribe_media(video_path)
    _log(f"✅ Transcription complete. Language: {transcript['language']}")
    return transcript


def generate_srt_from_video(video_path, output_path, max_chars=20, max_duration=2.0,
                            style="classic", **style_opts):
    """
    Transcribe a video and generate a subtitle file directly (SRT, or karaoke
    ASS when style="karaoke"). Used for dubbed videos without a transcript.
    """
    transcript = transcribe_audio(video_path)

    # Get video duration to use as clip_end
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0
    cap.release()

    if style == "karaoke":
        return generate_ass(transcript, 0, duration, output_path, max_chars, max_duration, **style_opts)
    return generate_srt(transcript, 0, duration, output_path, max_chars, max_duration,
                        max_words=style_opts.get("max_words"))


def caption_offset_seconds():
    """A global caption sync nudge, in seconds, read from CAPTION_OFFSET_SECONDS.

    Positive delays every caption, negative pulls them earlier. The cut itself
    is frame-accurate (cut_clip re-encodes with an input seek), so a steady
    lead/lag is ASR word-timing drift on a given source; this lets a self-host
    dial it out without re-transcribing. Default 0 keeps today's behaviour, and
    it applies at the one place every burned and exported caption is grouped
    (``_collect_word_blocks``), so the download matches the burned-in text.
    """
    try:
        return float(os.environ.get("CAPTION_OFFSET_SECONDS", "0") or 0)
    except ValueError:
        return 0.0


def _collect_word_blocks(transcript, clip_start, clip_end, max_chars=20, max_duration=2.0,
                         fits=None, max_words=None, *, apply_offset=True):
    """
    Flatten transcript words for a clip range and group them into short blocks
    suitable for vertical video. Returns a list of blocks; each block is a list
    of {'word', 'start', 'end'} dicts with times relative to the clip.

    ``fits`` (see ``line_fitter``) is asked before a word joins a block: the
    character budget is only a proxy for width, and a block that passes it can
    still be wider than the frame.

    Continuation fragments are merged defensively here too, because transcripts
    from old jobs on disk store unmerged tokens (the leading space is still
    present, so the boundary signal survives).
    """
    flat_words = []
    for segment in transcript.get('segments', []):
        flat_words.extend(segment.get('words', []))
    flat_words = merge_continuation_words(flat_words)

    from bisect import bisect_right

    overrides = transcript.get('caption_overrides') or []
    cue_starts = [cue['startMs'] for cue in overrides]
    pinned_starts = [cue['startMs'] for cue in overrides if cue.get('group') or cue.get('speaker')]
    offset = caption_offset_seconds() if apply_offset else 0.0
    duration = max(0.0, clip_end - clip_start)
    words = []
    for word_info in flat_words:
        if word_info.get('end', 0) > clip_start and word_info.get('start', 0) < clip_end:
            cleaned_word = _normalize_subtitle_word(word_info.get('word', ''))
            if not cleaned_word:
                continue
            word = {
                'word': cleaned_word,
                'start': max(0, min(duration, max(clip_start, word_info['start']) - clip_start + offset)),
                'end': max(0, min(duration, min(clip_end, word_info['end']) - clip_start + offset)),
            }
            if word['end'] <= word['start']:
                continue
            start_ms = round(max(0, word_info['start'] - clip_start) * 1000)
            index = bisect_right(cue_starts, start_ms) - 1
            if index >= 0 and start_ms < overrides[index]['endMs']:
                word['cue'] = overrides[index]
                if overrides[index].get('group') or overrides[index].get('speaker'):
                    word['end'] = min(word['end'], overrides[index]['endMs'] / 1000 + offset)
            next_boundary = bisect_right(pinned_starts, start_ms)
            if next_boundary < len(pinned_starts):
                word['end'] = min(word['end'], pinned_starts[next_boundary] / 1000 + offset)
            if word['end'] <= word['start']:
                continue
            words.append(word)

    blocks = []
    current_block = []
    block_start = None

    for word in words:
        if current_block and word.get('cue') != current_block[0].get('cue'):
            blocks.append(current_block)
            current_block = []
        if (word.get('cue') or {}).get('hidden'):
            continue
        if not current_block:
            current_block = [word]
            block_start = word['start']
            continue
        if (word.get('cue') or {}).get('group'):
            current_block.append(word)
            continue

        current_text_len = sum(len(w['word']) + 1 for w in current_block)
        duration = word['end'] - block_start

        too_wide = fits is not None and not fits(
            [w['word'] for w in current_block] + [word['word']])
        word_limit = max_words is not None and len(current_block) >= max_words
        if current_text_len + len(word['word']) > max_chars or duration > max_duration or too_wide or word_limit:
            blocks.append(current_block)
            current_block = [word]
            block_start = word['start']
        else:
            current_block.append(word)

    if current_block:
        blocks.append(current_block)
    return blocks


def generate_srt(transcript, clip_start, clip_end, output_path, max_chars=20, max_duration=2.0, max_words=None):
    """
    Generates an SRT file from the transcript for a specific time range.
    Groups words into short lines suitable for vertical video.
    """
    blocks = _collect_word_blocks(transcript, clip_start, clip_end, max_chars, max_duration, max_words=max_words)
    if not blocks:
        return False

    srt_content = ""
    for index, block in enumerate(blocks, 1):
        text = " ".join(w['word'] for w in block).strip()
        srt_content += format_srt_block(index, block[0]['start'], _caption_block_end(block), text)

    # Write UTF-8 with BOM so Windows/FFmpeg subtitle readers reliably detect Unicode text.
    with open(output_path, 'w', encoding='utf-8-sig') as f:
        f.write(srt_content)

    return True


def _format_vtt_time(seconds):
    total_seconds, millis = divmod(round(max(0.0, seconds) * 1000), 1000)
    hours, remaining = divmod(total_seconds, 3600)
    minutes, secs = divmod(remaining, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _caption_block_end(block):
    if (block[0].get('cue') or {}).get('group'):
        return max(word['end'] for word in block)
    return block[-1]['end']


def clip_subtitle_text(transcript, clip_start, clip_end, fmt="srt",
                       max_chars=20, max_duration=2.0):
    """Clip captions as an SRT or WebVTT string, grouped the same way the
    burned captions are (so a downloaded file matches what is rendered) and
    carrying the same CAPTION_OFFSET_SECONDS nudge. Returns "" (SRT) or a bare
    "WEBVTT" header (VTT) when the clip has no words.
    """
    blocks = _collect_word_blocks(transcript, clip_start, clip_end, max_chars, max_duration)
    is_vtt = (fmt or "srt").lower() == "vtt"
    out = ["WEBVTT\n\n"] if is_vtt else []
    for index, block in enumerate(blocks, 1):
        text = " ".join(w['word'] for w in block).strip()
        start, end = block[0]['start'], _caption_block_end(block)
        if is_vtt:
            out.append(f"{index}\n{_format_vtt_time(start)} --> "
                       f"{_format_vtt_time(end)}\n{text}\n\n")
        else:
            out.append(format_srt_block(index, start, end, text))
    return "".join(out)


# Vertical margin for burned captions, in PlayResY=288 units (so ~15% of the
# frame height). The old hardcoded 25 (8.7%) put captions underneath TikTok's
# and Reels' own bottom UI — the caption/username block and the music ticker —
# where they were partly covered on the platform even though the exported file
# looked fine.
SAFE_MARGIN_V = 43


# The caption look applied automatically to every generated clip. Chosen by
# rendering four candidates on a real clip and comparing them (25-jul-2026):
# white Anton uppercase with a yellow active word, black outline, gentle pop.
# Yellow because it is the one colour that almost never occurs in footage, so
# the active word reads instantly on any background; the base text stays fully
# opaque (dimming it tested worse over bright scenes). Size and outline came
# down from 44 / 4 to 40 / 2 (17-nov-2026): at 44 a line held one or two words
# and the outline ate the letter shapes. This is a starting point, not a cage:
# the subtitle modal still overrides every field.
AUTO_CAPTION_STYLE = {
    "style": "karaoke",
    "alignment": "bottom",
    "font_name": "Anton",
    "font_size": 40,
    "font_color": "#FFFFFF",
    "highlight_color": "#FFE500",
    "border_color": "#000000",
    "border_width": 2,
    "effect": "pop",
    "base_opacity": 1.0,
    "uppercase": True,
    "max_chars": 18,
    "max_duration": 1.4,
}

# Stream highlights with the viral edit (viral_edit.py): the bold default
# look plus emphasis, the words that carry a reaction ("no", "wait", "insane",
# numbers, anything shouted with "!") in their own colour while not active.
STREAM_CAPTION_STYLE = {
    **AUTO_CAPTION_STYLE,
    "font_size": 38,
    "effect": "pop",
    "highlight_color": "#FFE500",
    "emphasis_color": "#FF4D4D",
    "uppercase": True,
    "max_chars": 16,
    "max_duration": 1.2,
}

EMPHASIS_WORDS = frozenset({
    "no", "nope", "nah", "what", "wait", "why", "bro", "insane", "crazy", "never", "omg", "wow",
    "run", "stop", "help", "dead", "huge", "impossible", "clutch", "yes", "yo", "dude", "wtf",
})


def is_emphasis(word):
    """A caption word that gets STREAM_CAPTION_STYLE's emphasis colour."""
    raw = str(word or "").strip()
    bare = re.sub(r"[^\w']", "", raw.casefold())
    return bool(bare) and (bare in EMPHASIS_WORDS or "!" in raw or any(c.isdigit() for c in bare))


GAMEPLAY_CAPTION_STYLE = {
    **AUTO_CAPTION_STYLE,
    "font_size": 29,
    "effect": "none",
    "highlight_color": "#FFFFFF",
    "uppercase": False,
    "max_chars": 24,
    "max_duration": 2.2,
}


# Named looks for /api/subtitle `preset` (and the MCP add_subtitles tool), in
# request-field names. Mirrors the dashboard's CAPTION_PRESETS in
# SubtitleModal.jsx (a test checks the ids): "default" is what every clip
# ships with, the rest are the short-form looks trending in 2026.
_PRESET_BASE = {"style": "karaoke", "font_color": "#FFFFFF", "bg_opacity": 0.0,
                "base_opacity": 1.0, "reveal": False, "shadow": 0,
                "max_duration": 1.4}
CAPTION_PRESETS = {
    "default": {**_PRESET_BASE, "font_name": "Anton", "font_size": 40,
                "highlight_color": "#FFE500", "border_width": 2, "effect": "pop",
                "uppercase": True, "max_chars": 18},
    # Words appear as they are spoken, yellow active word, shadow.
    "hormozi": {**_PRESET_BASE, "font_name": "Montserrat ExtraBold", "font_size": 44,
                "highlight_color": "#FFE500", "border_width": 4, "shadow": 2,
                "effect": "pop", "uppercase": True, "reveal": True, "max_chars": 9},
    # Solid box behind the active word (CapCut / Submagic).
    "pill": {**_PRESET_BASE, "font_name": "Montserrat ExtraBold", "font_size": 44,
             "highlight_color": "#7C3AED", "border_width": 3, "effect": "highlight",
             "uppercase": True, "max_chars": 9},
    "lime": {**_PRESET_BASE, "font_name": "Montserrat ExtraBold", "font_size": 44,
             "highlight_color": "#A3FF12", "border_width": 3, "effect": "highlight",
             "uppercase": True, "max_chars": 9},
    # One big word at a time.
    "oneword": {**_PRESET_BASE, "font_name": "Anton", "font_size": 70,
                "highlight_color": "#FFFFFF", "border_width": 5, "effect": "pop",
                "uppercase": True, "max_chars": 1},
    # Pro mode's captions (pro_mode.py): sentence case, no outline, soft
    # shadow, the words not being said dimmed and the spoken one in the
    # title's orange. Sized between "clean" and the default: the reference
    # look is smaller still, and reads badly on a phone.
    "cine": {**_PRESET_BASE, "font_name": "Montserrat ExtraBold", "font_size": 36,
             "highlight_color": "#FF5A1F", "border_width": 0, "shadow": 2,
             "effect": "none", "uppercase": False, "base_opacity": 0.8,
             "max_chars": 14},
    # No outline, soft shadow, sentence case.
    "clean": {**_PRESET_BASE, "font_name": "Montserrat ExtraBold", "font_size": 34,
              "highlight_color": "#FFFFFF", "border_width": 0, "shadow": 2,
              "effect": "none", "uppercase": False, "base_opacity": 0.7,
              "max_chars": 12},
}

# Characters per line at font size 44, per font (Anton is condensed,
# Montserrat wide). Mirrors lineBudget in SubtitleModal.jsx.
_LINE_CHARS = {"Anton": 16, "Montserrat ExtraBold": 9, "Impact": 16}


def line_budget(font_name, font_size):
    """max_chars that keeps one line inside the 9:16 frame at this size."""
    size = _clamp_number(font_size, 10, 200, 44)
    return max(6, round(_LINE_CHARS.get(font_name, 14) * 44 / size))


# A caption block is ONE line, always. The character budget cannot promise
# that: "MMMM WWWW" and "ill it is" count the same and are not the same width,
# so libass wrapped the wide ones and the caption jumped to two lines in the
# middle of a sentence. Blocks are now also checked against the real advance
# width of the font, for the fonts shipped in fonts/ (the ones libass renders
# with); any other font keeps the budget and libass's own wrapping.
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_FONT_FILES = {"Anton": "Anton-Regular.ttf", "Impact": "Anton-Regular.ttf",
               "Montserrat ExtraBold": "Montserrat-ExtraBold.ttf"}
# PlayResX that libass derives for a 9:16 frame from PlayResY 288, minus the
# style's MarginL + MarginR (10 each).
_LINE_UNITS = 288 * 9 / 16 - 20
_font_metrics = {}


def _font_metric(font_name):
    """(Pillow font at 1000 px, width of 1000 px in ASS font-size units, faux-bold
    advance per glyph in the same units), or None when it cannot be measured."""
    if font_name in _font_metrics:
        return _font_metrics[font_name]
    metric = None
    filename = _FONT_FILES.get(font_name)
    try:
        if filename:
            import struct
            from PIL import ImageFont
            path = os.path.join(_FONT_DIR, filename)
            with open(path, "rb") as fh:
                data = fh.read()
            tables = {}
            for i in range(struct.unpack(">H", data[4:6])[0]):
                tag, _, offset, _ = struct.unpack(">4sIII", data[12 + 16 * i:28 + 16 * i])
                tables[tag] = offset
            units_per_em = struct.unpack(">H", data[tables[b"head"] + 18:tables[b"head"] + 20])[0]
            os2 = tables[b"OS/2"]
            weight = struct.unpack(">H", data[os2 + 4:os2 + 6])[0]
            win_ascent, win_descent = struct.unpack(">HH", data[os2 + 74:os2 + 78])
            # libass sizes a face so that usWinAscent + usWinDescent spans the
            # ASS font size, so one em is this fraction of it.
            em = units_per_em / float(win_ascent + win_descent)
            # The style asks for bold; on a regular-weight face libass
            # synthesises it, which widens every glyph by 1/64 em.
            metric = (ImageFont.truetype(path, 1000), em, em / 64.0 if weight < 550 else 0.0)
    except Exception:
        metric = None
    _font_metrics[font_name] = metric
    return metric


def line_width(font_name, final_fontsize, text):
    """Width of ``text`` on one line in PlayRes units, or None if the font
    is not one we can measure. ``final_fontsize`` is the ASS style size."""
    metric = _font_metric(font_name)
    if metric is None:
        return None
    font, em, bold = metric
    return (font.getlength(text) / 1000.0 * em + len(text) * bold) * final_fontsize


def line_fitter(font_name, final_fontsize, uppercase=False, grow=0.0, padding=0.0):
    """fits(words) -> bool: do these words stay on one line of a 9:16 frame?

    ``grow`` is how much the active word swells (0.08 for the pop effect: the
    widest word is the worst case), ``padding`` what the outline or box adds
    at both ends. None when the font cannot be measured."""
    if _font_metric(font_name) is None:
        return None
    budget = _LINE_UNITS * 0.97 - 2 * padding

    def fits(words):
        if len(words) < 2:
            return True     # a lone word cannot be split; generate_ass narrows it
        shown = [w.upper() if uppercase else w for w in words]
        widest = max(line_width(font_name, final_fontsize, w) for w in shown)
        return line_width(font_name, final_fontsize, " ".join(shown)) + grow * widest <= budget

    fits.budget = budget
    return fits


def _ass_time(seconds):
    """Format seconds as ASS timestamp H:MM:SS.cc (centiseconds)."""
    seconds = max(0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        centis = 99
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _hex_to_ass_inline_color(hex_color, fallback="FFFFFF"):
    """Convert #RRGGBB to the &HBBGGRR& form used by inline \\c override tags."""
    hex_digits = str(hex_color or "").lstrip('#')
    if not _HEX_COLOR_RE.match(hex_digits):
        hex_digits = fallback
    r = hex_digits[0:2]
    g = hex_digits[2:4]
    b = hex_digits[4:6]
    return f"&H{b}{g}{r}&".upper()


def _escape_ass_text(text):
    """Neutralize characters that would start ASS override blocks."""
    # Line breaks too: one inside a word would end the Dialogue line and let
    # the rest be read as an event or a section of its own.
    return (str(text).replace('\\', '/').replace('{', '(').replace('}', ')')
            .replace('\r', ' ').replace('\n', ' '))


def _dim_hex_color(hex_color, opacity, fallback="FFFFFF"):
    """Fully-opaque 'dimmed' variant of a color (scaled toward black).

    Dimming via alpha looks muddy in ASS: libass draws the outline as a
    filled shape UNDER the fill, so a semi-transparent white fill blends
    with its own black outline into dark grey. Scaling the RGB instead
    keeps the text crisp on every player."""
    hex_digits = str(hex_color or "").lstrip('#')
    if not _HEX_COLOR_RE.match(hex_digits):
        hex_digits = fallback
    # Gentle curve: even strong dimming stays a readable light silver, matching
    # the airy look of browser-alpha dimming over bright video.
    factor = 0.5 + 0.5 * _clamp_number(opacity, 0.05, 1.0, 1.0)
    r = min(255, round(int(hex_digits[0:2], 16) * factor))
    g = min(255, round(int(hex_digits[2:4], 16) * factor))
    b = min(255, round(int(hex_digits[4:6], 16) * factor))
    return f"{r:02X}{g:02X}{b:02X}"


def generate_ass(transcript, clip_start, clip_end, output_path,
                 max_chars=20, max_duration=2.0, alignment='bottom',
                 fontsize=16, font_name="Verdana", font_color="#FFFFFF",
                 border_color="#000000", border_width=2,
                 highlight_color="#FFD700", bg_color="#000000", bg_opacity=0.0,
                 effect="none", base_opacity=1.0, uppercase=False,
                 margin_v=SAFE_MARGIN_V, split_ranges=None,
                 reveal=False, shadow=0, emphasis_color=None, max_words=None, karaoke=True):
    """
    Generates a karaoke-style ASS file: each block is shown like the SRT path,
    but the currently spoken word is rendered in highlight_color (modern
    TikTok/CapCut caption look). One dialogue event per word, back to back, so
    the highlight moves with the audio without flicker.

    effect: "none" | "glow" (neon shine around the active word) |
            "pop" (active word scales up) | "box" (thick colored outline) |
            "highlight" (active word on a solid box in highlight_color, the
            CapCut / Submagic look).
    base_opacity: opacity of the non-active words — dimmed base text is the
    modern captioneer look (e.g. 0.4).
    reveal: words not spoken yet are invisible, so the line builds up word
    by word (Hormozi style). They keep their slot (alpha, not removal), so
    the line never reflows while it fills.
    shadow: drop shadow depth in PlayRes units (0 = none). With border_width
    0 it is the soft "clean" look; a hard outline does not need it.
    max_chars=1 puts one word on screen at a time.
    emphasis_color: words is_emphasis() picks out are drawn in it while not
    the active word (None: off, every existing look unchanged).
    """
    # Match the SRT burn path: PlayResY 288 keeps font sizes consistent.
    final_fontsize = int(_clamp_number(fontsize, 10, 200, 16) * 0.85)
    if final_fontsize < 10:
        final_fontsize = 10

    align_map = {'top': 8, 'middle': 5, 'bottom': 2}
    ass_alignment = align_map.get(str(alignment).lower(), 2)

    # On a SPLIT scene the two speakers are stacked and the seam between the
    # halves (exactly mid-frame) is the one place the text covers nobody, so
    # every word event inside such a stretch is anchored there with an inline
    # \an5, per event rather than per style: a clip mixes stacked and single
    # shots, and the text moves with the cut. ``split_ranges`` is a list of
    # (start, end) in clip seconds (layout_ranges.split_ranges); the style's
    # own alignment still rules everywhere else. Only the ASS path can do
    # this: SRT burns carry one alignment for the whole file.
    # A streamer stack's captions sit wherever composition.py put them (its
    # seam, or the blurred fill under the game): those ranges carry a third
    # value, the centre as a share of the height, and are placed with a
    # bottom-anchored per-event MarginV (PlayResY units), which needs no
    # knowledge of the frame width.
    seam_ranges = []
    for r in split_ranges or []:
        try:
            a, b = float(r[0]), float(r[1])
            y = float(r[2]) if len(r) > 2 else 0.5
        except (TypeError, ValueError, IndexError):
            continue
        seam_ranges.append((a, b, y))

    def seam_at(t):
        return next((y for a, b, y in seam_ranges if a <= t < b), None)

    def cue_prefix(y):
        if y is None:
            return ""
        return "{\\an5}" if abs(y - 0.5) < 1e-3 else "{\\an2}"

    def cue_margin(y):
        if y is None or abs(y - 0.5) < 1e-3:
            return 0
        return max(4, int(round(288 * (1.0 - y) - 0.5 * final_fontsize)))

    safe_font = _sanitize_font_name(font_name)
    base_opacity = _clamp_number(base_opacity, 0.05, 1.0, 1.0)
    # Dim inactive words via a fully-opaque scaled color (NOT alpha — see
    # _dim_hex_color); the active word overrides the color inline.
    primary_colour = hex_to_ass_color(_dim_hex_color(font_color, base_opacity), 1.0)
    bg_opacity = _clamp_number(bg_opacity, 0.0, 1.0, 0.0)
    border_width = _clamp_number(border_width, 0, 10, 2)
    shadow = int(_clamp_number(shadow, 0, 6, 0))

    if bg_opacity > 0:
        border_style = 3
        outline_colour = hex_to_ass_color(bg_color, bg_opacity, fallback="000000")
        outline_width = 1
    else:
        border_style = 1
        outline_colour = hex_to_ass_color(border_color, 1.0, fallback="000000")
        # 0 is a real choice now (the shadow-only "clean" look); before the
        # slider's "None" still drew a 1px outline. Without a shadow keep the
        # old floor, or white text on a white wall disappears.
        outline_width = int(border_width) if shadow else max(1, int(border_width))

    back_colour = hex_to_ass_color("#000000", 0.55 if shadow else 0.0)
    highlight_inline = _hex_to_ass_inline_color(highlight_color, fallback="FFD700")
    emphasis_inline = (_hex_to_ass_inline_color(emphasis_color, fallback="FF4D4D")
                       if emphasis_color else None)

    # One line per block (see line_fitter). The widest thing drawn around the
    # text is the active word's own border: glow and box thicken it.
    edge = {"glow": max(3, int(outline_width) + 2), "box": max(4, int(outline_width) + 3),
            "highlight": max(2, round(final_fontsize * 0.12))}.get(effect, int(outline_width))
    fits = None if max_chars == 1 else line_fitter(
        font_name, final_fontsize, uppercase=uppercase,
        grow=0.08 if effect == "pop" else 0.0, padding=edge + shadow)
    blocks = _collect_word_blocks(transcript, clip_start, clip_end, max_chars, max_duration,
                                  fits=fits, max_words=max_words)
    if not blocks and not transcript.get('caption_overrides'):
        return False

    def active_look(name, color, inline, text_color):
        # {\r} resets the active word's overrides for the rest of the block.
        if effect == "glow":
            return f"{{\\c&HFFFFFF&\\3c{inline}\\bord{max(3, int(outline_width) + 2)}\\blur4}}", ""
        if effect == "box":
            return f"{{\\c&HFFFFFF&\\3c{inline}\\bord{max(4, int(outline_width) + 3)}\\blur0}}", ""
        if effect == "pop":
            return f"{{\\c{inline}\\fscx90\\fscy90\\t(0,110,\\fscx108\\fscy108)}}", ""
        if effect != "highlight":
            return f"{{\\c{inline}}}", ""
        # BorderStyle 3 draws an opaque box around just this style run.
        box_colour = hex_to_ass_color(color, 1.0, fallback="FFD700")
        on_box = hex_to_ass_color("#000000" if _luminance(color) > 0.6 else text_color, 1.0)
        pad = max(2, round(final_fontsize * 0.12))
        return f"{{\\r{name}}}", (
            f"Style: {name},{safe_font},{final_fontsize},{on_box},{on_box},"
            f"{box_colour},{box_colour},1,0,0,0,100,100,0,0,3,{pad},0,"
            f"{ass_alignment},10,10,{int(_clamp_number(margin_v, 0, 200, SAFE_MARGIN_V))},1\n"
        )

    from caption_controls import CaptionControlError, normalize_speakers

    active_prefix, active_style = active_look("Active", highlight_color, highlight_inline, font_color)
    try:
        speaker_profiles = normalize_speakers(transcript.get('caption_speakers'))
    except CaptionControlError:
        speaker_profiles = {}
    speaker_colors = {ident: _hex_to_ass_inline_color(profile['color']) for ident, profile in speaker_profiles.items()}
    speaker_prefixes = {}
    if karaoke:
        for ident, profile in speaker_profiles.items():
            prefix, extra_style = active_look(f"Speaker{ident}", profile['color'], speaker_colors[ident], "#FFFFFF")
            speaker_prefixes[ident] = prefix
            active_style += extra_style

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResY: 288\n"
        # Measured blocks never need wrapping, so it is switched off for them:
        # a rounding difference must not bring the two-line jump back.
        f"WrapStyle: {2 if fits else 0}\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{safe_font},{final_fontsize},{primary_colour},{primary_colour},"
        f"{outline_colour},{back_colour},1,0,0,0,100,100,0,0,{border_style},"
        f"{outline_width},{shadow},{ass_alignment},10,10,{int(_clamp_number(margin_v, 0, 200, SAFE_MARGIN_V))},1\n"
        f"{active_style}"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events = []
    for block in blocks:
        cue = block[0].get('cue') or {}
        cue_y = cue.get('y')
        speaker = cue.get('speaker')
        inline = speaker_colors.get(speaker)
        # Let authored groups wrap if the selected font needs more room.
        wrap = r"{\q0}" if cue.get('group') else ""
        block_end = _caption_block_end(block)
        # A single word wider than the frame (a URL, a German compound) cannot
        # be split and no longer wraps: it is narrowed to fit instead.
        squeeze = ""
        if fits and len(block) == 1:
            lone = _escape_ass_text(block[0]['word'])
            wide = line_width(font_name, final_fontsize, lone.upper() if uppercase else lone)
            if wide > fits.budget:
                pct = max(40, int(100 * fits.budget / wide))
                squeeze = f"{{\\c{inline or highlight_inline}\\fscx{pct}\\fscy{pct}}}"
        if not karaoke:
            ev_start, ev_end = block[0]['start'], block_end
            y = seam_at(ev_start) if cue_y is None else cue_y
            color_prefix = f"{{\\c{inline}}}" if inline else ""
            text = color_prefix + ' '.join(_escape_ass_text(word['word']) for word in block)
            if ev_end > ev_start:
                events.append(
                    f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},Default,,0,0,"
                    f"{cue_margin(y)},,{wrap}{cue_prefix(y)}{text}"
                )
            continue
        for i, word in enumerate(block):
            # Event runs until the next word starts (no flicker in gaps);
            # the last word holds until the block ends.
            ev_start = block[0]['start'] if i == 0 else word['start']
            ev_end = block[i + 1]['start'] if i < len(block) - 1 else block_end
            if ev_end <= ev_start:
                continue

            parts = []
            for j, other in enumerate(block):
                text = _escape_ass_text(other['word'])
                if uppercase:
                    text = text.upper()
                if j == i:
                    prefix = squeeze or speaker_prefixes.get(speaker, active_prefix)
                    parts.append(f"{prefix}{text}{{\\r}}")
                elif reveal and j > i:
                    parts.append(f"{{\\alpha&HFF&}}{text}{{\\r}}")
                elif emphasis_inline and is_emphasis(other['word']):
                    parts.append(f"{{\\c{emphasis_inline}}}{text}{{\\r}}")
                else:
                    parts.append(text)

            y = seam_at(ev_start) if cue_y is None else cue_y
            events.append(
                f"Dialogue: 0,{_ass_time(ev_start)},{_ass_time(ev_end)},Default,,0,0,"
                f"{cue_margin(y)},,{wrap}{cue_prefix(y)}{' '.join(parts)}"
            )

    if not events and not transcript.get('caption_overrides'):
        return False

    with open(output_path, 'w', encoding='utf-8-sig') as f:
        f.write(header + "\n".join(events) + "\n")

    return True

def format_srt_block(index, start, end, text):
    def format_time(seconds):
        total_seconds, millis = divmod(round(seconds * 1000), 1000)
        hours, remaining_seconds = divmod(total_seconds, 3600)
        minutes, secs = divmod(remaining_seconds, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
        
    return f"{index}\n{format_time(start)} --> {format_time(end)}\n{text}\n\n"

_HEX_COLOR_RE = re.compile(r'^[0-9A-Fa-f]{6}$')
_FONT_NAME_RE = re.compile(r'[^A-Za-z0-9 _-]')


def hex_to_ass_color(hex_color, opacity=1.0, fallback="FFFFFF"):
    """Convert #RRGGBB to ASS &HAABBGGRR format. opacity: 0.0=transparent, 1.0=opaque.

    Invalid hex (e.g. "#GGGGGG", None, wrong length) falls back to `fallback`
    instead of raising, so a bad color from the client can't 500 the request.
    """
    hex_digits = str(hex_color or "").lstrip('#')
    if not _HEX_COLOR_RE.match(hex_digits):
        hex_digits = fallback
    opacity = _clamp_number(opacity, 0.0, 1.0, 1.0)
    r = int(hex_digits[0:2], 16)
    g = int(hex_digits[2:4], 16)
    b = int(hex_digits[4:6], 16)
    alpha = round((1.0 - opacity) * 255)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _luminance(hex_color):
    """Relative brightness 0-1 of #RRGGBB (Rec. 601 weights); 1.0 if invalid."""
    hex_digits = str(hex_color or "").lstrip('#')
    if not _HEX_COLOR_RE.match(hex_digits):
        return 1.0
    r, g, b = (int(hex_digits[i:i + 2], 16) for i in (0, 2, 4))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255


def _clamp_number(value, lo, hi, default):
    """Coerce value to float and clamp to [lo, hi]; use default if not numeric."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        num = float(default)
    return max(lo, min(hi, num))


def _sanitize_font_name(name):
    """Strip anything but [A-Za-z0-9 _-] so the font name can't inject extra
    ASS override fields (commas/braces/backslashes) into force_style."""
    cleaned = _FONT_NAME_RE.sub('', str(name or '')).strip()
    return cleaned or "Verdana"


def subtitles_filter(srt_path, alignment=2, fontsize=16,
                     font_name="Verdana", font_color="#FFFFFF",
                     border_color="#000000", border_width=2,
                     bg_color="#000000", bg_opacity=0.0):
    """The -vf string burn_subtitles uses (also fed to hooks.add_hook_to_video)."""
    # Position mapping
    ass_alignment = 2
    align_lower = str(alignment).lower()
    if align_lower == 'top':
        ass_alignment = 6
    elif align_lower == 'middle':
        ass_alignment = 10
    elif align_lower == 'bottom':
        ass_alignment = 2

    # Font size scaling for ASS virtual resolution (PlayResY=288 default)
    # For vertical 1080x1920 video, we need larger text for readability
    final_fontsize = int(_clamp_number(fontsize, 10, 200, 16) * 0.85)
    if final_fontsize < 10:
        final_fontsize = 10

    safe_font_name = _sanitize_font_name(font_name)
    bg_opacity = _clamp_number(bg_opacity, 0.0, 1.0, 0.0)
    border_width = _clamp_number(border_width, 0, 10, 2)

    # Path handling for FFmpeg filter syntax
    safe_srt_path = _escape_ffmpeg_filter_value(srt_path)

    # Convert colors to ASS format and build style
    primary_colour = hex_to_ass_color(font_color, 1.0)

    if bg_opacity > 0:
        # Box mode: opaque background box
        border_style = 3
        outline_colour = hex_to_ass_color(bg_color, bg_opacity, fallback="000000")
        outline_width = 1
    else:
        # Outline mode: text border/outline
        border_style = 1
        outline_colour = hex_to_ass_color(border_color, 1.0, fallback="000000")
        outline_width = max(1, int(border_width))

    back_colour = hex_to_ass_color("#000000", 0.0)

    style_string = (
        f"Alignment={ass_alignment},"
        f"Fontname={safe_font_name},"
        f"Fontsize={final_fontsize},"
        f"PrimaryColour={primary_colour},"
        f"OutlineColour={outline_colour},"
        f"BackColour={back_colour},"
        f"BorderStyle={border_style},"
        f"Outline={outline_width},"
        f"Shadow=0,"
        f"MarginV={SAFE_MARGIN_V},"
        f"Bold=1"
    )

    # Let libass see the fonts bundled with the app (e.g. Anton for Impact)
    # even when the system fontconfig has no cache for them.
    fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    safe_fonts_dir = _escape_ffmpeg_filter_value(fonts_dir)

    # The first option is named explicitly (filename=) rather than positional:
    # ffmpeg 8's filtergraph parser rejects a quoted positional value that is
    # followed by more :name=value options ("No option name near ..."), while
    # the named form parses on every version back to 4.x.
    if str(srt_path).lower().endswith('.ass'):
        # ASS files (karaoke style) carry their own styles; force_style would
        # override the per-word color tags.
        vf = f"ass=filename='{safe_srt_path}':fontsdir='{safe_fonts_dir}'"
    else:
        vf = (f"subtitles=filename='{safe_srt_path}':fontsdir='{safe_fonts_dir}'"
              f":charenc=UTF-8:force_style='{style_string}'")

    return vf


def _video_size(path):
    """(width, height) of the first video stream, or None."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
            stderr=subprocess.DEVNULL, timeout=60).decode().strip()
        w, h = out.split("\n")[0].split("x")[:2]
        return int(w), int(h)
    except Exception as e:
        print(f"⚠️ Subtitles: could not read the video size of {os.path.basename(str(path))}: "
              f"{type(e).__name__}: {e}")
        return None


def burn_subtitles(video_path, srt_path, output_path, alignment=2, fontsize=16,
                   font_name="Verdana", font_color="#FFFFFF",
                   border_color="#000000", border_width=2,
                   bg_color="#000000", bg_opacity=0.0, mark=None, clean=True):
    """
    Burns subtitles into the video using FFmpeg.
    Supports two modes:
    - Outline mode (bg_opacity=0): Text with colored outline/border
    - Box mode (bg_opacity>0): Text with semi-transparent background box

    ``mark``: optional (logo_path, make_filter, path): ALSO write ``path`` =
    the captioned picture with the free-plan mark (the served ``wm_`` copy,
    main.mark_delivery), from the same decode. ``make_filter(vw, vh, video=,
    logo=, out=)`` is main.watermark_filter.

    ``clean``: with ``mark``, False writes only the marked copy and keeps a
    recipe for ``output_path`` instead (clean_twin.py), made from
    ``video_path`` and the .ass ``srt_path``.
    """
    vf = subtitles_filter(srt_path, alignment=alignment, fontsize=fontsize,
                          font_name=font_name, font_color=font_color,
                          border_color=border_color, border_width=border_width,
                          bg_color=bg_color, bg_opacity=bg_opacity)

    tail = ['-c:a', 'copy', *video_encode_args(QUALITY), *METADATA_SCRUB,
            '-movflags', '+faststart']
    size = _video_size(video_path) if mark else None
    clean = clean or not size or not str(srt_path).lower().endswith(".ass")
    outputs = [output_path] if clean else []
    if size:
        logo_path, make_filter, mark_path = mark
        marked = make_filter(size[0], size[1], video="[sm]", logo="[1:v]", out="[m]")
        captioned = f"[0:v]{vf},split=2[s][sm]" if clean else f"[0:v]{vf}[sm]"
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-i', logo_path,
            '-filter_complex', f"{captioned};{marked}",
            *(['-map', '[s]', '-map', '0:a?', *tail, output_path] if clean else []),
            '-map', '[m]', '-map', '0:a?', *tail, mark_path,
        ]
        outputs.append(mark_path)
    else:
        cmd = ['ffmpeg', '-y', '-i', video_path, '-vf', vf, *tail, output_path]

    def done():
        if not clean:
            # Only the marked copy was encoded: keep how to make the clean one.
            import clean_twin
            clean_twin.write_recipe(output_path, video_path, srt_path)
        return True

    import gpu_burn
    # The same pictures from the card when it can (gpu_burn.py), else ffmpeg.
    stages = ([("ass", output_path)] if clean else []) + ([("mark", mark[2])] if size else [])
    if gpu_burn.burn(video_path, stages, ass_vf=vf,
                     mark=(mark[0], mark[1]) if size else None, video_size=size):
        return done()

    _log(f"🎬 Burning subtitles: {' '.join(cmd)}")
    result = gpu_decode.run(
        lambda on_gpu: gpu_decode.on_card(cmd, video_path) if on_gpu else cmd,
        lambda c: subprocess.run(c, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 timeout=1800),
        ok=lambda r: r.returncode == 0 or finished_before_crash(r, outputs),
        path=video_path)

    if result.returncode != 0 and not finished_before_crash(result, outputs):
        stderr_text = result.stderr.decode(errors='replace')
        _log(f"❌ FFmpeg Subtitle Error: {stderr_text}")
        raise Exception(f"FFmpeg failed: {stderr_text}")

    return done()

