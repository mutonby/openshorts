"""Private montage library, saved inputs, and a resumable local render worker."""

import asyncio
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, StrictInt

import export_quality
import local_projects
from local_store import RECORD_STATUS, Store, require_local_admin
import media_auth
import montage
import project_files


COLLECTION = 'montages'
ACTIVE = ('queued', 'rendering', 'cancelling')
_ACTIVE_SQL = f"{RECORD_STATUS} IN ('queued', 'rendering', 'cancelling')"
_UUID = f'^{project_files.JOB_ID.pattern}$'
_PRIVATE = {'Cache-Control': 'private, no-store'}
logger = logging.getLogger(__name__)


class ClipRef(BaseModel):
    job_id: str = Field(pattern=_UUID)
    clip_index: StrictInt = Field(ge=0, le=10000)


class InspectRequest(BaseModel):
    clips: list[ClipRef] = Field(min_length=1, max_length=montage.MAX_CLIPS)


class TrimmedClip(ClipRef):
    revision: str = Field(pattern=r'^[0-9a-f]{64}$')
    start: float = Field(default=0, ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class ExportRequest(BaseModel):
    request_id: str = Field(pattern=_UUID)
    title: str = Field(min_length=1, max_length=100)
    clips: list[TrimmedClip] = Field(min_length=2, max_length=montage.MAX_CLIPS)
    orientation: Literal['vertical', 'horizontal'] = 'vertical'
    resolution: Literal['720p', '1080p'] = '1080p'
    fps: Literal[30, 60] | None = None
    normalize_audio: bool = True
    transition: Literal['cut', 'dip'] = 'cut'


def _root(output):
    root = Path(output).resolve() / '.montages'
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink():
        raise OSError('Montage storage is unavailable.')
    return root


@contextmanager
def _lease(root, name):
    with (root / name).open('ab') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def _text(value, fallback, length=140):
    text = ''.join(char for char in str(value or '') if char.isprintable() or char.isspace())
    return ' '.join(text.split())[:length] or fallback


def _version(path):
    stat = path.stat()
    return hashlib.sha256(f'{path.name}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()


def _snapshot(path, copy, revision):
    try:
        os.link(path, copy, follow_symlinks=False)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(path, copy, follow_symlinks=False)
    if copy.is_symlink() or _version(path) != revision or copy.stat().st_size != path.stat().st_size:
        raise HTTPException(409, 'A saved clip changed. Review the montage again.')


def _sources(output, canonical, refs, snapshot=None):
    keys = [(ref.job_id, ref.clip_index) for ref in refs]
    if len(set(keys)) != len(keys):
        raise HTTPException(422, 'Choose distinct saved clips for the montage.')
    sources, projects = [], {}
    for index, ref in enumerate(refs):
        directory = local_projects.directory(output, ref.job_id)
        try:
            with project_files.lock(output, ref.job_id):
                if ref.job_id not in projects:
                    projects[ref.job_id] = local_projects.read_project(directory, canonical, compact=True)
                project = projects[ref.job_id] or {}
                video = next((item for item in project.get('videos', []) if item['clip_index'] == ref.clip_index), None)
                if not video or not media_auth.is_servable(video['filename']) or not video['filename'].lower().endswith('.mp4'):
                    raise HTTPException(404, 'A selected clip is no longer in the library.')
                path = directory / video['filename']
                if path.is_symlink() or not path.is_file():
                    raise HTTPException(404, 'A selected clip is no longer in the library.')
                revision = _version(path)
                title = _text(video['title'], 'Untitled clip')
                if snapshot:
                    if revision != ref.revision:
                        raise HTTPException(409, f"'{title}' has changed. Review the saved version again.")
                    media_path = snapshot / f'input-{index:02d}.mp4'
                    _snapshot(path, media_path, revision)
                else:
                    media_path = path
                try:
                    track = montage.probe(media_path)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    raise HTTPException(422, f"Could not read the saved clip '{title}'.") from exc
        except (FileNotFoundError, project_files.Busy) as exc:
            raise HTTPException(409, 'A selected project is busy or was removed. Review the current library.') from exc
        sources.append({**track, 'revision': revision, 'job_id': ref.job_id, 'clip_index': ref.clip_index,
                        'title': title, 'project_title': _text(project.get('title'), 'Project'),
                        'saved_at': video['created_at'], 'view_url': video['view_url']})
    return sources


def _public_source(source):
    return {key: source[key] for key in ('job_id', 'clip_index', 'revision', 'title', 'project_title', 'saved_at',
                                         'width', 'height', 'fps', 'duration', 'view_url')}


def _public(record):
    base = f"/api/local/montages/{record['id']}"
    view = {key: record.get(key) for key in ('id', 'title', 'created_at', 'status', 'phase', 'percent',
                                            'duration', 'size', 'fps', 'error', 'quality')}
    view['clip_count'] = len(record['clips'])
    if view['status'] == 'completed':
        view.update(view_url=f'{base}/video', download_url=f'{base}/video?download=true', credits_url=f'{base}/credits')
    return view


def _record(store, ident):
    record = store.get(COLLECTION, ident) if project_files.JOB_ID.fullmatch(ident) else None
    if record is None:
        raise HTTPException(404, 'Montage not found.')
    return record


def _clean_inputs(directory):
    for path in directory.glob('input-*.mp4'):
        path.unlink(missing_ok=True)


def _remove_render_scratch(directory):
    for old in directory.glob('render-*'):
        if old.is_dir() and not old.is_symlink():
            shutil.rmtree(old)


def _recover_storage(root, store):
    # Intake can leave input links behind if the process exits before the
    # record is committed. A completed render can be left with staging files.
    with _lease(root, 'intake.lock') as intake, _lease(root, 'render.lock') as renderer:
        if not intake or not renderer:
            return False
        with store.reader() as db:
            states = dict(db.execute(f'SELECT id, {RECORD_STATUS} FROM records WHERE collection=?', (COLLECTION,)))
        for directory in root.iterdir():
            ident = directory.name
            if not project_files.JOB_ID.fullmatch(ident) or directory.is_symlink() or not directory.is_dir():
                continue
            if ident not in states:
                shutil.rmtree(directory)
            elif states[ident] not in ACTIVE:
                _clean_inputs(directory)
                _remove_render_scratch(directory)
        return True


class Runner:
    def __init__(self, output_dir, canonical, is_active):
        self.output_dir = output_dir
        self.canonical = canonical
        self.is_active = is_active

    def start(self, body):
        if not self.is_active():
            raise HTTPException(503, 'OpenShorts is restarting. Try the montage again shortly.')
        title = _text(body.title, '', 100)
        if not title:
            raise HTTPException(422, 'Enter a title for the montage.')
        output = self.output_dir()
        root, store = _root(output), Store(output)
        key = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
        with _lease(root, 'intake.lock') as locked:
            if not locked:
                raise HTTPException(409, 'Another montage is being prepared. Check your exports in a moment.')
            previous = store.get(COLLECTION, body.request_id)
            if previous:
                if previous['request_key'] != key:
                    raise HTTPException(409, 'This export request already has different settings.')
                return previous
            if store.all(COLLECTION, limit=1, where=_ACTIVE_SQL):
                raise HTTPException(409, 'A montage is already in progress. Check your montage exports.')
            directory = root / body.request_id
            if directory.is_dir() and not directory.is_symlink():
                # An interrupted intake with this request ID never entered the queue.
                shutil.rmtree(directory)
            directory.mkdir(mode=0o700)
            try:
                sources = _sources(output, self.canonical, body.clips, directory)
                fps = body.fps or (60 if any((source['fps'] or 0) >= 48 for source in sources) else 30)
                parts, frames = montage.make_timeline([(source, ref.start, ref.end)
                    for source, ref in zip(sources, body.clips)], fps)
                record = {'id': body.request_id, 'request_key': key, 'title': title,
                          'created_at': datetime.now(timezone.utc).isoformat(), 'status': 'queued',
                          'phase': 'Waiting to render', 'percent': 0, 'clips': parts, 'duration': frames / fps,
                          'orientation': body.orientation, 'size': export_quality.resolution_size(body.resolution, body.orientation),
                          'fps': fps, 'normalize_audio': body.normalize_audio, 'transition': body.transition}
                return store.put(COLLECTION, body.request_id, record)
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise

    async def run(self):
        recovered = False
        while True:
            try:
                if self.is_active():
                    output = self.output_dir()
                    root, store = _root(output), Store(output)
                    if not recovered:
                        recovered = await asyncio.to_thread(_recover_storage, root, store)
                    pending = store.all(COLLECTION, limit=1, where=_ACTIVE_SQL)
                    if pending:
                        with _lease(root, 'render.lock') as locked:
                            if locked:
                                await self._render(store, root, pending[0]['id'])
            except Exception:
                logger.exception('Local montage worker could not update the queue')
            await asyncio.sleep(1.5)

    async def _render(self, store, root, ident):
        record = store.get(COLLECTION, ident)
        if not record or record['status'] not in ACTIVE:
            return
        directory = root / ident
        last_write = 0.0

        def publish(*, finish=None, **fields):
            with store.transaction() as db:
                current = Store.read(db, COLLECTION, ident)
                if current['status'] == 'cancelling':
                    if finish:
                        Store.write(db, COLLECTION, ident, {**current, 'status': 'cancelled', 'phase': 'Cancelled'})
                    return False
                Store.write(db, COLLECTION, ident, {**current, **fields})
                return True

        def progress(phase, percent):
            nonlocal last_write
            now = time.monotonic()
            if phase != record['phase'] or (percent != record['percent'] and now - last_write >= 1):
                if publish(status='rendering', phase=phase, percent=percent):
                    record.update(phase=phase, percent=percent)
                last_write = now

        keep_inputs = False
        task = None
        try:
            phase = 'Restarting export' if record['status'] == 'rendering' else 'Preparing export'
            if not publish(status='rendering', phase=phase, percent=0):
                publish(finish=True)
                return
            record.update(phase=phase, percent=0)
            if directory.is_symlink() or not directory.is_dir():
                raise montage.MontageError('The saved montage inputs are unavailable.')
            _remove_render_scratch(directory)
            task = asyncio.create_task(montage.render(directory, record, progress))
            while not (await asyncio.wait({task}, timeout=1))[0]:
                if store.get(COLLECTION, ident)['status'] == 'cancelling':
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                    publish(finish=True)
                    return
            result = await task
            publish(finish=True, status='completed', phase='Ready', percent=100, quality=result)
        except asyncio.CancelledError:
            # Keep a stable snapshot for the next API instance.
            keep_inputs = True
            raise
        except montage.MontageError as exc:
            publish(finish=True, status='failed', phase='Export failed', error=str(exc))
        except Exception:
            logger.exception('Local montage render failed')
            publish(finish=True, status='failed', phase='Export failed', error='Could not complete this montage.')
        finally:
            if task and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if not keep_inputs and not directory.is_symlink():
                current = store.get(COLLECTION, ident)
                if current and current['status'] not in ACTIVE:
                    _clean_inputs(directory)
                    if current['status'] != 'completed':
                        (directory / 'montage.mp4').unlink(missing_ok=True)


def _timestamp(seconds):
    milliseconds = round(seconds * 1000)
    minutes, rest = divmod(milliseconds, 60000)
    return f'{minutes:02d}:{rest / 1000:06.3f}'


def build_router(runner):
    router = APIRouter(prefix='/api/local/montages')

    @router.post('/sources')
    def inspect(body: InspectRequest, request: Request):
        require_local_admin(request)
        rows = _sources(runner.output_dir(), runner.canonical, body.clips)
        return {'clips': [_public_source(row) for row in rows], 'max_seconds': montage.MAX_SECONDS}

    @router.post('', status_code=202)
    def create(body: ExportRequest, request: Request):
        require_local_admin(request)
        try:
            return _public(runner.start(body))
        except montage.MontageError as exc:
            raise HTTPException(422, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(507, 'Could not save the montage inputs. Check available storage and try again.') from exc

    @router.get('')
    def list_montages(request: Request, limit: int = Query(12, ge=1, le=5000)):
        require_local_admin(request)
        rows = Store(runner.output_dir()).all(COLLECTION, limit, order='created DESC, id DESC')
        return {'montages': [_public(row) for row in rows]}

    @router.post('/{ident}/cancel')
    def cancel(ident: str, request: Request):
        require_local_admin(request)
        store = Store(runner.output_dir())
        record = _record(store, ident)
        with store.transaction() as db:
            record = Store.read(db, COLLECTION, record['id'])
            if not record:
                raise HTTPException(404, 'Montage not found.')
            if record['status'] in ('queued', 'rendering'):
                record = Store.write(db, COLLECTION, ident, {**record, 'status': 'cancelling', 'phase': 'Cancelling export'})
        return _public(record)

    @router.get('/{ident}/video')
    def video(ident: str, request: Request, download: bool = False):
        require_local_admin(request)
        output = runner.output_dir()
        record = _record(Store(output), ident)
        path = _root(output) / ident / 'montage.mp4'
        if record['status'] != 'completed' or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise HTTPException(404, 'Montage video is unavailable.')
        name = re.sub(r'[^\w -]', '', record['title'])[:65].strip() or 'montage'
        return FileResponse(path, media_type='video/mp4', filename=f'{name}.mp4' if download else None, headers=_PRIVATE)

    @router.get('/{ident}/credits')
    def credits(ident: str, request: Request):
        require_local_admin(request)
        record = _record(Store(runner.output_dir()), ident)
        if record['status'] != 'completed':
            raise HTTPException(404, 'Montage credits are unavailable.')
        lines = [record['title'], '']
        for part in record['clips']:
            position = _timestamp(part['frame'] / record['fps'])
            start, end = _timestamp(part['in']), _timestamp(part['out'])
            lines.append(f"{position}  {part['title']} · {part['project_title']} · saved {part['saved_at'][:10]} · clip {start}–{end}")
        return PlainTextResponse('\n'.join(lines) + '\n', headers={**_PRIVATE,
            'Content-Disposition': 'attachment; filename="montage-credits.txt"'})

    @router.delete('/{ident}')
    def remove(ident: str, request: Request):
        require_local_admin(request)
        output = runner.output_dir()
        store = Store(output)
        _record(store, ident)
        with store.transaction() as db:
            record = Store.read(db, COLLECTION, ident)
            if record and record['status'] in ACTIVE:
                raise HTTPException(409, 'Cancel the active export before deleting it.')
            directory = _root(output) / ident
            try:
                if directory.is_dir() and not directory.is_symlink():
                    shutil.rmtree(directory)
            except OSError as exc:
                raise HTTPException(409, 'Could not remove the saved montage.') from exc
            db.execute('DELETE FROM records WHERE collection=? AND id=?', (COLLECTION, ident))
        return {'deleted': True}

    return router
