"""Assemble saved exports on a common frame and audio clock."""

import asyncio
import logging
import math
import os
import tempfile
from pathlib import Path

import export_quality
from ffmpeg_utils import AI_DISCLOSURE, LOUDNORM_FILTER, METADATA_SCRUB, QUALITY_FAST, video_encode_args


MAX_CLIPS = 12
MAX_SECONDS = 600
MIN_CUT = 0.5
FRAME_RATES = (30, 60)
SAMPLE_RATE = 48000
logger = logging.getLogger(__name__)


class MontageError(ValueError):
    pass


def _seconds(track, key, fallback):
    try:
        value = float(track.get(key))
    except (ValueError, TypeError):
        return fallback
    return value if math.isfinite(value) else fallback


def probe(path):
    media = export_quality.inspect(path)
    video = export_quality.video_track(media)
    container = media.get('format') or {}
    start = _seconds(container, 'start_time', 0.0)
    video_start = _seconds(video, 'start_time', start)
    offset = max(0.0, video_start - start)
    duration = _seconds(video, 'duration', _seconds(container, 'duration', 0.0) - offset)
    width, height = export_quality.oriented_size(video)
    if not video or min(width, height) < 2 or duration < MIN_CUT:
        raise MontageError('This clip has no readable picture of at least half a second.')
    audio = sorted((track for track in media.get('streams', []) if track.get('codec_type') == 'audio'),
                   key=lambda track: not (track.get('disposition') or {}).get('default'))
    track = audio[0] if audio else None
    audio_start = _seconds(track, 'start_time', start) - start if track else 0.0
    audio_end = audio_start + _seconds(track, 'duration', duration + offset - audio_start) if track else 0.0
    tags = {key.lower(): str(value) for key, value in (container.get('tags') or {}).items()}
    return {'width': width, 'height': height, 'duration': duration, 'fps': export_quality.frame_rate(video),
            'video_index': video['index'], 'offset': offset, 'audio_index': track['index'] if track else None,
            'audio_start': audio_start, 'audio_end': audio_end, 'transfer': video.get('color_transfer'),
            'ai_generated': AI_DISCLOSURE in tags.get('comment', '')}


def make_timeline(parts, fps):
    timeline = []
    frame = 0
    for part, start, end in parts:
        duration = part['duration']
        # Displayed and submitted bounds have millisecond precision.
        end = duration if end is None else end
        if end > duration + .0005 or end - start < MIN_CUT - .0005:
            raise MontageError(f"Choose at least half a second within the saved clip '{part['title']}'.")
        length = min(end, duration) - start
        if length > MAX_SECONDS:
            raise MontageError('A montage can be up to 10 minutes long.')
        count = round(length * fps)
        timeline.append({**part, 'in': start, 'out': min(end, duration), 'frame': frame, 'frames': count})
        frame += count
    if frame > MAX_SECONDS * fps:
        raise MontageError('A montage can be up to 10 minutes long.')
    return timeline, frame


def _part_command(source, output, part, frame_rate, size, normalize, transition, first, last):
    width, height = size
    seek = part['offset'] + part['in']
    seconds = part['frames'] / frame_rate
    samples = part['frames'] * SAMPLE_RATE // frame_rate
    color = ''
    if part['transfer'] in ('smpte2084', 'arib-std-b67'):
        color = ('zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=mobius,'
                 'zscale=t=bt709:m=bt709:r=limited,format=yuv420p,')
    video = (f"[0:{part['video_index']}]{color}"
             f"scale=w='max(2,trunc(min({width},{height}*dar)/2)*2)':"
             f"h='max(2,trunc(min({height},{width}/dar)/2)*2)':flags=lanczos:out_color_matrix=bt709:out_range=tv,"
             f"setsar=1,format=yuv420p,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x101318,"
             f"fps={frame_rate}:start_time=0,tpad=stop_mode=clone:stop_duration=0.15,trim=end_frame={part['frames']}")
    source_has_audio = (part['audio_index'] is not None and seek < part['audio_end']
                        and seek + seconds > part['audio_start'])
    if source_has_audio:
        audio = f"[0:{part['audio_index']}]aresample={SAMPLE_RATE}:async=1:first_pts=0,"
        audio += f'atrim=end_sample={samples},'
        if normalize:
            audio += f'{LOUDNORM_FILTER},aresample={SAMPLE_RATE},'
        audio += f'aformat=channel_layouts=stereo,apad=whole_len={samples},atrim=end_sample={samples}'
    else:
        audio = f'anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=end_sample={samples}'
    if transition == 'dip':
        fade = min(.18, seconds / 4)
        if not first:
            video += f',fade=t=in:st=0:d={fade:.6f}'
            audio += f',afade=t=in:st=0:d={fade:.6f}'
        if not last:
            video += f',fade=t=out:st={seconds - fade:.6f}:d={fade:.6f}'
            audio += f',afade=t=out:st={seconds - fade:.6f}:d={fade:.6f}'
    return ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-xerror', '-filter_threads', '2',
            '-filter_complex_threads', '2', '-threads', '2', '-protocol_whitelist', 'file,pipe',
            '-f', 'mov', '-ss', f'{seek:.6f}', '-i', str(source), '-filter_complex', f'{video}[v];{audio}[a]',
            '-map', '[v]', '-map', '[a]', *video_encode_args(QUALITY_FAST), '-threads:v', '4',
            '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
            '-color_trc', 'bt709', '-video_track_timescale', '60000', '-c:a', 'pcm_s16le', *METADATA_SCRUB,
            '-progress', 'pipe:1', str(output)]


def _write_join_files(work, record):
    fps = record['fps']
    join, chapters = ['ffconcat version 1.0'], [';FFMETADATA1']
    for index, part in enumerate(record['clips']):
        join.extend([f'file part-{index:02d}.mov', f"duration {part['frames'] / fps:.8f}"])
        chapters.extend(['[CHAPTER]', f'TIMEBASE=1/{fps}', f"START={part['frame']}",
                         f"END={part['frame'] + part['frames']}"])
    (work / 'parts.txt').write_text('\n'.join(join) + '\n', encoding='utf-8')
    (work / 'chapters.txt').write_text('\n'.join(chapters) + '\n', encoding='utf-8')


async def _ffmpeg(command, work, timeout, on_progress=None):
    with tempfile.TemporaryFile() as errors:
        # Shield spawning so cancellation can reap the process even if it lands
        # between fork and create_subprocess_exec returning the handle.
        spawned = asyncio.create_task(asyncio.create_subprocess_exec(
            *command, cwd=work, stdout=asyncio.subprocess.PIPE, stderr=errors))
        try:
            process = await asyncio.shield(spawned)
        except asyncio.CancelledError:
            process = await spawned
            await _stop(process)
            raise
        try:
            async with asyncio.timeout(timeout):
                while line := await asyncio.wait_for(process.stdout.readline(), 120):
                    if on_progress and line.startswith(b'out_time_us='):
                        value = line.rstrip().partition(b'=')[2]
                        if value.isdigit():
                            on_progress(int(value) / 1_000_000)
                code = await process.wait()
        except TimeoutError as exc:
            raise MontageError('The video encoder stopped making progress. Try a shorter cut or 720p.') from exc
        finally:
            await _stop(process)
        if code:
            errors.seek(max(0, errors.seek(0, os.SEEK_END) - 2500))
            logger.warning('Montage encoder exited %s: %s', code, errors.read().decode(errors='replace').strip())
            raise MontageError('The video encoder could not complete this montage.')


async def _stop(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.wait()


async def render(directory, record, progress):
    size = tuple(record['size'])
    fps, parts, duration = record['fps'], record['clips'], record['duration']
    with tempfile.TemporaryDirectory(prefix='render-', dir=directory) as temp:
        work = Path(temp)
        for index, part in enumerate(parts):
            phase = f'Encoding clip {index + 1} of {len(parts)}'
            seconds = part['frames'] / fps
            done = part['frame'] / fps
            progress(phase, int(90 * done / duration))

            def report(elapsed):
                progress(phase, int(90 * (done + min(seconds, elapsed)) / duration))

            command = _part_command(directory / f'input-{index:02d}.mp4', f'part-{index:02d}.mov', part, fps, size,
                                    record['normalize_audio'], record['transition'], index == 0, index == len(parts) - 1)
            await _ffmpeg(command, work, min(1800, max(180, seconds * 16)), report)
        progress('Joining clips', 91)
        _write_join_files(work, record)
        output = work / 'montage.mp4'
        command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-xerror', '-protocol_whitelist', 'file,pipe',
                   '-f', 'concat', '-safe', '1', '-i', 'parts.txt', '-f', 'ffmetadata', '-i', 'chapters.txt',
                   '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                   '-af', f'aresample={SAMPLE_RATE}:async=1:first_pts=0', *METADATA_SCRUB, '-map_chapters', '1',
                   '-metadata', f"title={record['title']}", '-movflags', '+faststart', '-progress', 'pipe:1']
        for index, part in enumerate(parts):
            command.extend([f'-metadata:c:{index}', f"title={part['title']}"])
        if any(part['ai_generated'] for part in parts):
            command.extend(['-metadata', f'comment={AI_DISCLOSURE}: includes marked clips'])
        await _ffmpeg([*command, str(output)], work, max(180, duration * 2))
        progress('Checking export', 97)
        checks = asyncio.create_task(asyncio.to_thread(export_quality.validate, output, expected_duration=duration,
                                     output_format=record['orientation'], audio_expected=True,
                                     expected_size=size, expected_fps=fps))
        try:
            quality = await asyncio.shield(checks)
        except asyncio.CancelledError:
            await asyncio.gather(checks, return_exceptions=True)
            raise
        if not quality['valid']:
            raise MontageError(' '.join(quality['issues']))
        os.replace(output, directory / 'montage.mp4')
        return quality
