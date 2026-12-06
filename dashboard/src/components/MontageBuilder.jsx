import { useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowUp, Loader2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import { marketplaceRequestId as requestId } from '../lib/creatorMarketplace';
import { getApiUrl } from '../config';
import Modal from './ui/Modal';

const ENDPOINT = '/api/local/montages';
const bounds = value => Math.round(value * 1000) / 1000;
const clipKey = row => `${row.job_id}:${row.clip_index}`;
const timeLabel = seconds => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
const hasRange = row => row.start !== '' && row.end !== '' && Number(row.start) >= 0
  && Number(row.end) <= bounds(row.duration) && Number(row.end) - Number(row.start) >= 0.5 - 0.0005;

export default function MontageBuilder({ clips, onClose, onSubmitted }) {
  const [rows, setRows] = useState([]);
  const [active, setActive] = useState('');
  const [title, setTitle] = useState('Highlight montage');
  const [orientation, setOrientation] = useState('vertical');
  const [resolution, setResolution] = useState('1080p');
  const [fps, setFps] = useState('auto');
  const [normalize, setNormalize] = useState(true);
  const [transition, setTransition] = useState('cut');
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [ready, setReady] = useState('');
  const [maxSeconds, setMaxSeconds] = useState(600);
  const video = useRef(null);
  const previewFrame = useRef(0);
  const submitted = useRef(null);
  const pending = useRef(false);
  const selected = rows.find(row => clipKey(row) === active);
  const duration = rows.reduce((total, row) => total + Math.max(0, Number(row.end) - Number(row.start)), 0);
  const valid = rows.length >= 2 && rows.every(hasRange) && title.trim() && duration <= maxSeconds + .001;

  useEffect(() => {
    const controller = new AbortController();
    const refs = clips.map(({ job_id, clip_index }) => ({ job_id, clip_index }));
    apiJson(`${ENDPOINT}/sources`, { method: 'POST', signal: controller.signal,
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ clips: refs }) })
      .then(data => {
        if (controller.signal.aborted) return;
        setRows(data.clips.map(row => ({ ...row, start: 0, end: bounds(row.duration) })));
        setActive(clipKey(data.clips[0]));
        setMaxSeconds(data.max_seconds);
      })
      .catch(failure => {
        if (!controller.signal.aborted) setError(failure.detail || 'Could not read the selected clips.');
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [clips, refresh]);

  useEffect(() => () => cancelAnimationFrame(previewFrame.current), []);

  function stopPreview() {
    cancelAnimationFrame(previewFrame.current);
    video.current?.pause();
  }

  function preview() {
    if (!selected || !hasRange(selected) || !video.current) return;
    stopPreview();
    const player = video.current;
    const end = Number(selected.end);
    player.currentTime = Number(selected.start);
    const check = () => {
      if (player.paused) return;
      if (player.currentTime >= end) {
        player.pause();
        player.currentTime = end;
      } else {
        previewFrame.current = requestAnimationFrame(check);
      }
    };
    player.play().then(check).catch(failure => {
      if (failure.name !== 'AbortError') setError('Could not play this clip preview.');
    });
  }

  function move(index, step) {
    setRows(current => {
      const next = [...current];
      [next[index], next[index + step]] = [next[index + step], next[index]];
      return next;
    });
  }

  function changeTrim(field, value) {
    stopPreview();
    setRows(current => current.map(row => clipKey(row) === active ? { ...row, [field]: value } : row));
  }

  function reloadSources() {
    stopPreview();
    setLoading(true);
    setRows([]);
    setReady('');
    setError('');
    setRefresh(count => count + 1);
  }

  async function render() {
    if (!valid || pending.current) return;
    pending.current = true;
    stopPreview();
    setSending(true);
    setError('');
    const payload = { title: title.trim(), orientation, resolution, fps: fps === 'auto' ? null : Number(fps),
      normalize_audio: normalize, transition, clips: rows.map(({ job_id, clip_index, revision, start, end }) =>
        ({ job_id, clip_index, revision, start: Number(start), end: Number(end) })) };
    const key = JSON.stringify(payload);
    if (submitted.current?.key !== key) submitted.current = { key, id: requestId() };
    try {
      const record = await apiJson(ENDPOINT, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, request_id: submitted.current.id }) });
      onSubmitted(record);
    } catch (failure) {
      setError(failure.detail || 'Could not start the montage export.');
    } finally {
      pending.current = false;
      setSending(false);
    }
  }

  const close = () => { stopPreview(); onClose(); };
  const portrait = orientation === 'vertical';
  return <Modal isOpen onClose={sending ? undefined : close} hideClose={sending} title="Build montage" size="xl"
    fillHeight={!!selected} footer={<div className="flex flex-wrap items-center justify-end gap-2">
      {!!rows.length && <p className="mr-auto text-xs text-muted">{rows.length} clips · {timeLabel(duration)}</p>}
      <button type="button" className="btn-quiet text-xs" onClick={close} disabled={sending}>Close</button>
      <button type="button" className="btn-primary text-xs" onClick={render} disabled={!valid || loading || sending}>
        {sending && <Loader2 size={15} className="animate-spin" />}{sending ? 'Saving selection…' : 'Render montage'}
      </button>
    </div>}>
    {loading && <p role="status" className="flex items-center gap-2 text-sm text-muted"><Loader2 size={16} className="animate-spin" /> Reading saved clips…</p>}
    {error && <div className="mb-3 flex shrink-0 flex-wrap items-center gap-2">
      <p role="alert" className="text-sm text-danger">{error}</p>
      <button type="button" className="btn-quiet text-xs" onClick={reloadSources}>Reload source clips</button>
    </div>}
    {selected && <div className="grid min-h-0 flex-1 grid-rows-[auto_minmax(0,1fr)] gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] sm:grid-rows-1 sm:gap-6">
      <div className="min-w-0 space-y-2">
        <div className={`mx-auto overflow-hidden rounded-input bg-[#101318] ${portrait ? 'aspect-[9/16] w-[min(100%,17vh)] sm:w-[min(100%,30vh)]' : 'aspect-video w-full'}`}>
          <video key={active} ref={video} src={getApiUrl(selected.view_url)} controls playsInline preload="metadata"
            aria-label="Selected clip preview" className="block h-full w-full object-contain" onLoadedMetadata={() => setReady(active)} />
        </div>
        <div className="flex items-center justify-between gap-2">
          <p className="min-w-0 truncate text-xs text-muted" title={selected.title}>{selected.title}</p>
          <button type="button" className="btn-ghost shrink-0 px-3 py-2 text-xs" onClick={preview}
            disabled={ready !== active || !hasRange(selected) || sending}>Preview cut</button>
        </div>
      </div>
      <div className="min-h-0 min-w-0 space-y-4 overflow-y-auto overscroll-contain custom-scrollbar pr-1">
        <label className="block text-xs">Montage title
          <input className="input-field mt-1" value={title} maxLength={100} onChange={event => setTitle(event.target.value)} disabled={sending} />
        </label>
        <ol aria-label="Clip order" className="space-y-1.5">
          {rows.map((row, index) => {
            const id = clipKey(row);
            return <li key={id} className={`flex items-center gap-1 rounded-input border p-1 ${id === active ? 'border-brass bg-paper3' : 'border-rule'}`}>
              <button type="button" aria-pressed={id === active} onClick={() => { stopPreview(); setActive(id); }} disabled={sending}
                className="min-w-0 flex-1 px-2 py-1 text-left text-xs">
                <span className="block truncate font-medium" title={row.title}>{row.title}</span>
                <span className="block truncate text-muted" title={row.project_title}>{row.project_title}</span>
              </button>
              <button type="button" className="btn-quiet px-2 text-xs" aria-label={`Move ${row.title} up`}
                disabled={index === 0 || sending} onClick={() => move(index, -1)}><ArrowUp size={14} /></button>
              <button type="button" className="btn-quiet px-2 text-xs" aria-label={`Move ${row.title} down`}
                disabled={index === rows.length - 1 || sending} onClick={() => move(index, 1)}><ArrowDown size={14} /></button>
            </li>;
          })}
        </ol>
        <div>
          <div className="grid grid-cols-2 gap-2">
            {Object.entries({ start: 'Cut start (s)', end: 'Cut end (s)' }).map(([field, label]) => <label key={field} className="min-w-0 text-xs">{label}
              <input type="number" className="input-field mt-1" min={0} max={bounds(selected.duration)} step="0.001"
                value={selected[field]} disabled={sending} onChange={event => changeTrim(field, event.target.value)} />
            </label>)}
          </div>
          <p className="mt-1 text-xs text-muted">Saved clip · {bounds(selected.duration)} s</p>
          {!hasRange(selected) && <p className="mt-1 text-xs text-danger">Select at least half a second inside this clip.</p>}
          {duration > maxSeconds + .001 && <p className="mt-1 text-xs text-danger">Trim the montage to 10 minutes or less.</p>}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <label className="min-w-0 text-xs">Canvas
            <select className="input-field mt-1" value={orientation} onChange={event => setOrientation(event.target.value)} disabled={sending}>
              <option value="vertical">Vertical 9:16</option><option value="horizontal">Landscape 16:9</option>
            </select>
          </label>
          <label className="min-w-0 text-xs">Resolution
            <select className="input-field mt-1" value={resolution} onChange={event => setResolution(event.target.value)} disabled={sending}>
              <option>1080p</option><option>720p</option>
            </select>
          </label>
          <label className="min-w-0 text-xs">Frame rate
            <select className="input-field mt-1" value={fps} onChange={event => setFps(event.target.value)} disabled={sending}>
              <option value="auto">Auto</option><option value="30">30 fps</option><option value="60">60 fps</option>
            </select>
          </label>
          <label className="min-w-0 text-xs">Transitions
            <select className="input-field mt-1" value={transition} onChange={event => setTransition(event.target.value)} disabled={sending}>
              <option value="cut">Hard cuts</option><option value="dip">Dip to black</option>
            </select>
          </label>
        </div>
        <label className="flex items-center gap-2 text-xs text-ink2">
          <input type="checkbox" checked={normalize} onChange={event => setNormalize(event.target.checked)} disabled={sending} />
          Match volume across clips
        </label>
      </div>
    </div>}
  </Modal>;
}
