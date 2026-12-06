import asyncio
from array import array
import json
import math
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

import export_quality
import local_montages
import montage
from local_store import Store


def _video(path, *, color, size, fps, audio=None):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'color={color}:s={size}:r={fps}:d=2']
    if audio:
        frequency, gain, delay = audio
        command += ['-itsoffset', str(delay), '-f', 'lavfi', '-i', f'sine=frequency={frequency}:sample_rate=48000:duration=2',
                    '-af', f'volume={gain}', '-c:a', 'aac']
    subprocess.run([*command, '-t', '2', '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p', str(path)],
                   check=True, capture_output=True, timeout=25)


def _pixel(path, timestamp, x, y):
    return subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(timestamp), '-i', str(path),
        '-frames:v', '1', '-vf', f'crop=2:2:{x}:{y},format=rgb24', '-threads', '1', '-f', 'rawvideo', 'pipe:1'])[:3]


def _rms(path, timestamp):
    samples = array('h', subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(timestamp),
        '-i', str(path), '-t', '0.18', '-vn', '-ac', '1', '-f', 's16le', 'pipe:1']))
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg is required')
def test_mixed_sources_keep_color_order_and_audio_clock(tmp_path):
    blue, red, green = (tmp_path / f'input-{i:02d}.mp4' for i in range(3))
    _video(blue, color='blue', size='180x320', fps=24)
    _video(red, color='red', size='320x180', fps=60, audio=(330, '.20', '0.48'))
    _video(green, color='lime', size='180x320', fps=30, audio=(660, '1.8', '0'))
    parts = [({**montage.probe(path), 'title': title}, start, end) for path, title, start, end in [
        (blue, 'Blue', .25, 1.75), (red, 'Red = #1; \\', .16, 1.66), (green, 'Green', .1, 1.6)]]
    timeline, frames = montage.make_timeline(parts, 60)
    progress = []
    output = tmp_path / 'montage.mp4'
    result = asyncio.run(montage.render(tmp_path, {'title': 'Mixed', 'clips': timeline, 'duration': frames / 60,
        'size': [180, 320], 'fps': 60, 'orientation': 'vertical', 'normalize_audio': True, 'transition': 'cut'},
        lambda phase, pct: progress.append((phase, pct))))
    assert result['valid'] and result['video']['fps'] == 60 and result['video']['duration'] == pytest.approx(4.5, abs=.04)
    assert progress[-1] == ('Checking export', 97)
    assert list(sorted({pct for _, pct in progress}))[-2:] == [91, 97]
    assert _pixel(output, .6, 90, 160)[2] > 180
    assert _pixel(output, 2.2, 90, 160)[0] > 180
    assert max(_pixel(output, 2.2, 90, 24)) < 45
    assert _pixel(output, 3.6, 90, 160)[1] > 180
    assert _rms(output, .6) < 150 and _rms(output, 1.51) < 160
    quiet, loud = _rms(output, 2.11), _rms(output, 3.55)
    assert min(quiet, loud) > 1000 and max(quiet, loud) / min(quiet, loud) < 1.8
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_chapters', '-of', 'json', str(output)]))
    assert [chapter['tags']['title'] for chapter in probe['chapters']] == ['Blue', 'Red = #1; \\', 'Green']
    assert [float(chapter['start_time']) for chapter in probe['chapters']] == [0.0, 1.5, 3.0]


def _fixture(tmp_path, monkeypatch):
    paths = []
    refs = []
    for title in ('First', 'Second'):
        job = str(uuid4())
        folder = tmp_path / job
        folder.mkdir()
        path = folder / 'Source_clip_1.mp4'
        path.write_bytes(title.encode())
        (folder / 'Source_metadata.json').write_text(json.dumps({'title': f'{title} project', 'shorts': [{'title': title}]}))
        refs.append({'job_id': job, 'clip_index': 0})
        paths.append(path)
    monkeypatch.setattr(montage, 'probe', lambda path: {'width': 1280, 'height': 720, 'fps': 60, 'duration': 2.0})
    runner = local_montages.Runner(lambda: tmp_path, lambda *_: 'Source_clip_1.mp4', lambda: True)
    app = FastAPI()
    app.include_router(local_montages.build_router(runner))
    return runner, app, refs, paths


def test_montage_uses_reviewed_versions_and_resumes_with_pinned_inputs(tmp_path, monkeypatch):
    runner, app, refs, paths = _fixture(tmp_path, monkeypatch)
    prefix = '/api/local/montages'
    identity = str(uuid4())

    async def run():
        transport = ASGITransport(app=app, client=('127.0.0.1', 1234))
        store = Store(tmp_path)
        async with AsyncClient(transport=transport, base_url='http://localhost') as client:
            assert (await client.post(prefix + '/sources', json={'clips': refs}, headers={'Origin': 'https://other.test'})).status_code == 403
            sources = (await client.post(prefix + '/sources', json={'clips': refs})).json()['clips']
            clips = [{**ref, 'revision': source['revision'], 'start': .25, 'end': 1.75}
                     for ref, source in zip(refs, sources)]
            assert (await client.post(prefix + '/sources', json={'clips': [refs[0], refs[0]]})).status_code == 422
            changed = {'request_id': identity, 'title': 'Mixed reel', 'clips': [{**clips[1], 'revision': '0' * 64}, clips[0]]}
            assert (await client.post(prefix, json=changed)).status_code == 409
            body = {**changed, 'clips': clips[::-1], 'orientation': 'horizontal', 'transition': 'dip'}
            created = await client.post(prefix, json=body)
            assert created.status_code == 202, created.text
            assert created.json()['fps'] == 60 and created.json()['size'] == [1920, 1080]
            assert (await client.post(prefix, json=body)).json()['id'] == identity
            assert (await client.post(prefix, json={**body, 'request_id': str(uuid4())})).status_code == 409
            assert (await client.delete(f'{prefix}/{identity}')).status_code == 409
            assert (await client.get(f'{prefix}/{identity}/video')).status_code == 404
            paths[0].unlink()

            started = asyncio.Event()

            async def interrupted(directory, record, progress):
                assert (directory / 'input-01.mp4').read_bytes() == b'First'
                started.set()
                await asyncio.Future()

            monkeypatch.setattr(montage, 'render', interrupted)
            work = tmp_path / '.montages'
            task = asyncio.create_task(runner._render(store, work, identity))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert store.get('montages', identity)['status'] == 'rendering'

            async def finish(directory, record, progress):
                assert (directory / 'input-00.mp4').read_bytes() == b'Second'
                assert (directory / 'input-01.mp4').read_bytes() == b'First'
                assert record['phase'] == 'Restarting export'
                (directory / 'montage.mp4').write_bytes(b'123456789')
                return {'valid': True}

            monkeypatch.setattr(montage, 'render', finish)
            await runner._render(store, work, identity)
            finished = (await client.get(prefix)).json()['montages'][0]
            assert finished['status'] == 'completed' and finished['percent'] == 100
            assert not list((work / identity).glob('input-*'))
            download = await client.get(finished['download_url'])
            assert download.read() == b'123456789' and 'attachment' in download.headers['Content-Disposition']
            credits = (await client.get(finished['credits_url'])).text.splitlines()[2:]
            assert credits[0].startswith('00:00.000  Second · Second project')
            assert credits[1].startswith('00:01.500  First · First project')
            assert (await client.delete(f'{prefix}/{identity}')).status_code == 200
            assert paths[1].read_bytes() == b'Second' and not (work / identity).exists()

    asyncio.run(run())


def test_queued_cancellation_releases_the_render_slot(tmp_path, monkeypatch):
    runner, app, refs, _ = _fixture(tmp_path, monkeypatch)
    ident = str(uuid4())

    async def run():
        transport = ASGITransport(app=app, client=('127.0.0.1', 1234))
        url = '/api/local/montages'
        async with AsyncClient(transport=transport, base_url='http://localhost') as client:
            sources = (await client.post(f'{url}/sources', json={'clips': refs})).json()['clips']
            body = {'request_id': ident, 'title': 'Cancel', 'clips': [{**ref, 'revision': source['revision']}
                    for ref, source in zip(refs, sources)]}
            assert (await client.post(url, json=body)).status_code == 202
            assert (await client.post(f'{url}/{ident}/cancel')).json()['status'] == 'cancelling'
            await runner._render(Store(tmp_path), Path(tmp_path, '.montages'), ident)
            assert (await client.get(url)).json()['montages'][0]['status'] == 'cancelled'
            assert (await client.post(url, json={**body, 'request_id': str(uuid4())})).status_code == 202

    asyncio.run(run())
