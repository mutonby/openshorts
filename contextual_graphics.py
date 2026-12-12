"""Speech-grounded, locally rendered motion graphics for an edited clip."""

import base64
from bisect import bisect_right
from functools import lru_cache
from io import BytesIO
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace
from uuid import uuid4

import broll
import cue_effects
import recut
from ffmpeg_utils import METADATA_SCRUB, QUALITY_FAST, video_encode_args


MIN_SECONDS = 1.1
MAX_SECONDS = 3.5
MAX_GRAPHICS = 6
MAX_SUGGESTIONS = 4
EDGE_SECONDS = .20
TRAVEL = .022
POSITIONS = {
    "upper-left": {"left": .075, "top": .135},
    "upper-right": {"right": .115, "top": .135},
    "middle-left": {"left": .075, "top": .315},
}
_ACCENTS = {"score": "#FFB774", "timer": "#85E4FF", "stat": "#C6F77E", "milestone": "#D7C4FF"}
_FONT = Path(__file__).resolve().parent / 'fonts' / 'Montserrat-ExtraBold.ttf'
_CANVAS = (720, 216)
_WORD_NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_HUNDRED = {word: value for word, value in _WORD_NUMBERS.items() if 1 <= value <= 9}
_DIGITS = re.compile(r"(?P<currency>[$€£])?(?P<value>\d{1,7}(?:,\d{3})*(?:\.\d{1,2})?)(?P<scale>[km]?)(?P<percent>%?)", re.I)
_TOKENS = re.compile(r"[$€£]?\d+(?:[.,]\d+)*(?:[km]\b|%)?|[^\W\d_]+(?:['’][^\W\d_]+)?|[-–—:!?;.%]", re.I)
_SCORE_CONTEXT = {"score", "scoreline", "won", "winning", "leading", "beat", "tied", "finished"}
_DOUBT = {"if", "maybe", "could", "would", "need", "want", "hope", "will", "might", "not", "never", "without",
          "about", "around", "roughly", "nearly", "minus", "negative", "least", "than"}
_MONEY = {"raised", "earned", "donated", "spent", "cost"}
_UNITS = {
    "viewer": "Viewers", "viewers": "Viewers", "kill": "Kills", "kills": "Kills", "points": "Points",
    "point": "Points", "goal": "Goals", "goals": "Goals", "followers": "Followers", "subscribers": "Subscribers",
    "wins": "Wins", "deaths": "Deaths", "laps": "Laps", "dollar": "Dollars", "dollars": "Dollars",
    "percent": "Percent", "%": "Percent",
}
_TIME = {"second": "sec", "seconds": "sec", "minute": "min", "minutes": "min", "hour": "hr", "hours": "hr"}
_MILESTONES = (("new personal best", "New personal best"), ("new world record", "New world record"),
               ("got my first win", "First win"),
               ("got our first win", "First win"), ("that's my first win", "First win"),
               ("new record", "New record"), ("match point", "Match point"))


def _clauses(transcript, boundaries):
    """Token runs with timings. Avoid matching across pauses or edit boundaries."""
    run = []
    previous_span = None
    for word in recut.transcript_words(transcript):
        if not (0 <= word['s'] < word['e'] and math.isfinite(word['e'])):
            continue
        span = bisect_right(boundaries, word['s'])
        if run and (span != previous_span or word['s'] - run[-1].end > .65):
            yield run
            run = []
        previous_span = span
        for token in _TOKENS.findall(word['w']):
            if token in {"!", "?", ".", ";"}:
                if run:
                    yield run
                    run = []
            else:
                run.append(SimpleNamespace(text=token.casefold().replace('’', "'"), start=word['s'], end=word['e']))
    if run:
        yield run


def _small_number(tokens, i):
    if i >= len(tokens):
        return 0, i
    if tokens[i] in _TENS:
        n = _TENS[tokens[i]]
        tail = i + 2 if tokens[i + 1:i + 2] == ['-'] else i + 1
        if tail < len(tokens) and tokens[tail] in _HUNDRED:
            return n + _HUNDRED[tokens[tail]], tail + 1
        return n, i + 1
    return (_WORD_NUMBERS[tokens[i]], i + 1) if tokens[i] in _WORD_NUMBERS else (0, i)


def _read_number(tokens, i):
    if i >= len(tokens):
        return None
    if match := _DIGITS.fullmatch(tokens[i]):
        number = float(match['value'].replace(',', ''))
        if number > 999_999_999 or (match['percent'] and (match['scale'] or match['currency'])):
            return None
        formatted = f'{int(number):,}' if number.is_integer() else f'{number:,.2f}'.rstrip('0')
        symbol = match['currency'] or ''
        suffix = match['scale'].upper() or match['percent']
        return formatted + suffix, number, i + 1, symbol, suffix
    number, stop = _small_number(tokens, i)
    if stop == i:
        return None
    if 1 <= number <= 9 and tokens[stop:stop + 1] == ['hundred']:
        stop += 1
        tail = stop + 1 if tokens[stop:stop + 1] == ['and'] else stop
        rest, following = _small_number(tokens, tail)
        number = number * 100 + rest
        if following > tail:
            stop = following
    return f'{number:,}', number, stop, '', ''


def _candidate(tokens, i):
    context = tokens[max(0, i - 5):i]
    if any(word in _DOUBT or word.endswith("n't") for word in context):
        return None
    for phrase, value in _MILESTONES:
        parts = phrase.split()
        if tokens[i:i + len(parts)] == parts:
            if phrase == 'new record' and not {'set', 'broke', 'hit', "that's"}.intersection(context):
                continue
            return 'milestone', '', value, None, i + len(parts)
    read = _read_number(tokens, i)
    if read is None:
        return None
    if context and (context[-1] in ('-', 'hundred') or context[-2:] == ['hundred', 'and']):
        return None
    value, number, stop, currency, suffix = read
    unit = tokens[stop] if stop < len(tokens) else ''
    if unit in {'to', '–', '—', '-', ':'} and _SCORE_CONTEXT.intersection(context):
        other = _read_number(tokens, stop + 1)
        if other and not (currency or suffix or other[3] or other[4]) and number % 1 == other[1] % 1 == 0:
            if max(number, other[1]) <= 199 and tokens[other[2]:other[2] + 1] not in (['or'], ['minutes'], ['seconds']):
                return 'score', 'Score', f'{value}–{other[0]}', None, other[2]
    if unit in _TIME and not (currency or suffix):
        tail = tokens[stop + 1:stop + 3]
        if tail[:1] in (['remaining'], ['left']) or tail == ['to', 'go']:
            return 'timer', 'Time left', f'{value} {_TIME[unit]}', None, stop + (3 if tail == ['to', 'go'] else 2)
    if suffix == '%' or unit in ('percent', '%'):
        if 0 <= number <= 100 and not currency and suffix in ('', '%'):
            return 'stat', 'Percent', f"{value.rstrip('%')}%", number, stop + int(suffix != '%')
    if currency:
        if _MONEY.intersection(context):
            label = next(word.capitalize() for word in reversed(context) if word in _MONEY)
            return 'stat', label, currency + value, None, stop
    elif unit in _UNITS and suffix != '%':
        return 'stat', _UNITS[unit], value, None, stop + 1
    return None


def _overlaps(start, end, ranges):
    return any(start < right and end > left for left, right in ranges)


def _protected(clip, segments, duration):
    hook = clip.get('auto_hook') or {}
    start = float(hook.get('duration_seconds') or 4) if hook.get('text') else .65
    tail = float(hook['cta'].get('duration_seconds') or 3) if hook.get('cta') else .6
    layers = list(broll.active_layers(clip.get('broll') or [], segments)) + list(clip.get('graphics') or [])
    layers += [cue for cue in cue_effects.placements(clip.get('cue_effects'), segments)
               if cue['kind'] in {'wipe_left', 'dip_to_black', 'dip_to_white'}]
    return [(0.0, min(duration, start)), (max(0, duration - tail), duration),
            *((layer['start'] - .10, layer['start'] + layer['duration'] + .10) for layer in layers)]


def suggest(clip, segments, transcript):
    saved = clip.get('graphics') or []
    if len(saved) >= MAX_GRAPHICS:
        return [], 'This clip already uses all of its graphic placements.'
    duration = recut.total_duration(segments)
    protected = _protected(clip, segments, duration)
    boundaries = [0.0]
    for segment in segments:
        boundaries.append(round(boundaries[-1] + segment['end'] - segment['start'], 3))
    seen = {(row['kind'], row['label'], row['value']) for row in saved}
    candidates = []
    priorities = {'score': 0, 'timer': 1, 'milestone': 2, 'stat': 3}
    for clause in _clauses(transcript, boundaries):
        tokens = [token.text for token in clause]
        i = 0
        while i < len(tokens):
            first = i
            i += 1
            result = _candidate(tokens, first)
            if result is None:
                continue
            kind, label, value, progress, i = result
            if (kind, label, value) in seen:
                continue
            anchor = clause[first].start
            spoken_end = clause[i - 1].end
            scene = next(((left, right) for left, right in zip(boundaries, boundaries[1:])
                          if left <= anchor < right and spoken_end <= right + .001), None)
            if scene is None or _overlaps(anchor, anchor + .001, protected):
                continue
            floor = max([scene[0], anchor - .45] + [right for _, right in protected if right <= anchor])
            ceiling = min([scene[1], anchor + MAX_SECONDS] + [left for left, _ in protected if left > anchor])
            start = round(max(floor, anchor - .08), 3)
            latest_start = round(min(anchor + .35, ceiling - MIN_SECONDS), 3)
            length = round(min(2.65, ceiling - start), 3)
            if length < MIN_SECONDS or latest_start < start or start + length < spoken_end - .001:
                continue
            top_captions = (clip.get('caption_style') or {}).get('position') == 'top'
            nearby = (clip.get('caption_overrides') or [])
            if not top_captions:
                top_captions = any(cue.get('y') is not None and cue['y'] < .30 and cue['startMs'] / 1000 < start + length
                                   and cue['endMs'] / 1000 > start for cue in nearby)
            candidates.append((priorities[kind], start, dict(kind=kind, label=label, value=value, progress=progress,
                start=start, duration=length, position='middle-left' if top_captions else 'upper-left',
                earliest=round(floor, 3), earliest_end=round(spoken_end, 3), latest_start=latest_start,
                latest_end=round(ceiling, 3), quote=' '.join(tokens[max(0, first - 3):min(len(tokens), i + 3)])[:200])))

    selected = []
    occupied = []
    for _, start, row in sorted(candidates, key=lambda candidate: candidate[:2]):
        key = (row['kind'], row['label'], row['value'])
        end = start + row['duration']
        if key in seen or _overlaps(start, end, occupied):
            continue
        seen.add(key)
        occupied.append((start - .12, end + .12))
        selected.append(row)
        if len(selected) >= min(MAX_SUGGESTIONS, MAX_GRAPHICS - len(saved)):
            break
    selected.sort(key=lambda row: row['start'])
    return [{**row, 'id': index + 1} for index, row in enumerate(selected)], (
        '' if selected else 'No clear scores, countdowns, numbers, or milestones fit in this cut.')


def retime(graphics, spans):
    """Carry existing graphics through a cut on the saved clip's clock."""
    result = []
    position = 0
    for span in spans:
        start, end = span['start'], span['end']
        for row in graphics:
            left, right = max(start, row['start']), min(end, row['start'] + row['duration'])
            if right - left >= .025:
                result.append({**row, 'start': round(position + left - start, 3), 'duration': round(right - left, 3)})
        position += end - start
    return sorted(result, key=lambda row: row['start'])


def for_cut(graphics, previous, current):
    if not graphics or previous == current:
        return graphics
    spans = recut.remap_canonical_segments(current, previous)
    if spans is not None:
        return retime(graphics, spans)
    # A cut can include both retained footage and newly added source material.
    # Preserve the parts with a known position in the previous edit.
    result = []
    position = 0
    old_edges = [part[key] for part in previous for key in ('start', 'end')]
    for segment in current:
        start, end = segment['start'], segment['end']
        stops = sorted({start, end, *(edge for edge in old_edges if start < edge < end)})
        for left, right in zip(stops, stops[1:]):
            spans = recut.remap_canonical_segments([{'start': left, 'end': right}], previous)
            result.extend({**row, 'start': round(position + left - start + row['start'], 3)}
                          for row in retime(graphics, spans or ()))
        position += end - start
    return result


@lru_cache(maxsize=64)
def artwork(kind, label, value, progress):
    from PIL import Image, ImageDraw, ImageFont

    width, height = _CANVAS
    image = Image.new('RGBA', _CANVAS)
    draw = ImageDraw.Draw(image)
    accent = _ACCENTS[kind]
    draw.rounded_rectangle((5, 10, width - 5, height - 4), radius=34, fill=(0, 0, 0, 100))
    draw.rounded_rectangle((5, 4, width - 5, height - 10), radius=34, fill=(16, 24, 35, 246),
                           outline=(152, 169, 185, 175), width=2)
    draw.rounded_rectangle((29, 32, 37, height - 39), radius=4, fill=accent)
    if label and progress is None:
        draw.text((59, 29), label, font=ImageFont.truetype(str(_FONT), 32), fill=accent, anchor='lt')
    largest = 99 if label and progress is None else 104 if progress is not None else 77
    font = ImageFont.truetype(str(_FONT), largest)
    while font.getlength(value) > width - 106 and largest > 30:
        largest -= 3
        font = ImageFont.truetype(str(_FONT), largest)
    draw.text((59, height * (.57 if label and progress is None else .45 if progress is not None else .49)),
              value, font=font, fill='white' if progress is None else accent, anchor='lm')
    if progress is not None:
        draw.rounded_rectangle((58, 163, 660, 174), radius=5, fill='#364450')
        if progress > 0:
            draw.rounded_rectangle((58, 163, 58 + round(602 * progress / 100), 174), radius=5, fill=accent)
    output = BytesIO()
    image.save(output, format='PNG', optimize=True)
    return output.getvalue()


def artwork_url(row):
    png = artwork(row['kind'], row['label'], row['value'], row.get('progress'))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def geometry(width, height):
    aspect = width / height
    fraction = .69 if aspect < .82 else .56 if aspect < 1.25 else .39
    return {'aspect': aspect, 'width': fraction, 'positions': POSITIONS, 'edge': EDGE_SECONDS, 'travel': TRAVEL}


def render(path, graphics):
    """Burn the same artwork used in preview and stream-copy the audio."""
    if not graphics:
        return
    from export_quality import inspect, video_track

    path = Path(path)
    track = video_track(inspect(path))
    width, height = track['width'], track['height']
    frame = geometry(width, height)
    card_width = max(2, round(width * frame['width'] / 2) * 2)
    card_height = max(2, round(card_width * _CANVAS[1] / _CANVAS[0] / 2) * 2)
    work = path.with_name(f'temp_graphic_{uuid4().hex}.mp4')
    try:
        with tempfile.TemporaryDirectory(prefix='.graphic-artwork-', dir=path.parent) as directory:
            command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-filter_complex_threads', '1',
                       '-protocol_whitelist', 'file,pipe', '-i', str(path)]
            filters = ['[0:v]null[base0]']
            for index, row in enumerate(graphics, 1):
                image = Path(directory, f'{index}.png')
                image.write_bytes(artwork(row['kind'], row['label'], row['value'], row.get('progress')))
                command += ['-i', str(image)]
                filters.append(f'[{index}:v]format=rgba,scale={card_width}:{card_height}[card{index}]')
                start, end = row['start'], row['start'] + row['duration']
                edge = min(EDGE_SECONDS, row['duration'] / 3)
                position = POSITIONS[row['position']]
                x = round(width * position['left']) if 'left' in position else round(width * (1 - position['right'])) - card_width
                y = round(height * position['top'])
                pull = round(height * TRAVEL)
                motion = (f'{y}+{pull}*(pow(clip(1-(t-{start:.3f})/{edge:.4f},0,1),2)'
                          f'-pow(clip(1-({end:.3f}-t)/{edge:.4f},0,1),2))')
                filters.append(f"[base{index - 1}][card{index}]overlay=x={x}:y='{motion}':eof_action=repeat:"
                               f"enable='gte(t,{start:.3f})*lt(t,{end:.3f})'[base{index}]")
            command += ['-filter_complex', ';'.join(filters), '-map', f'[base{len(graphics)}]', '-map', '0:a?',
                        *video_encode_args(QUALITY_FAST), '-c:a', 'copy', *METADATA_SCRUB, '-movflags', '+faststart']
            for flag, key in (('-colorspace', 'color_space'), ('-color_trc', 'color_transfer'),
                              ('-color_primaries', 'color_primaries'), ('-color_range', 'color_range')):
                if (value := track.get(key)) and value not in {'unknown', 'reserved'}:
                    command += [flag, value]
            subprocess.run([*command, str(work)], capture_output=True, check=True, timeout=600)
        os.replace(work, path)
    finally:
        work.unlink(missing_ok=True)
