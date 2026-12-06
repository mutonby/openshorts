import { useEffect, useState } from 'react';
import { Download, Film, ScrollText, Trash2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import { getApiUrl } from '../config';
import Modal from './ui/Modal';

const ENDPOINT = '/api/local/montages';
const ACTIVE = new Set(['queued', 'rendering', 'cancelling']);

export default function MontageExports({ update }) {
  const [records, setRecords] = useState([]);
  const [limit, setLimit] = useState(8);
  const [reload, setReload] = useState(0);
  const [view, setView] = useState(null);
  const [removing, setRemoving] = useState(null);
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [actionError, setActionError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    let polling = false;
    async function load() {
      try {
        const data = await apiJson(`${ENDPOINT}?limit=${limit}`, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setRecords(data.montages);
        setLoadError('');
        polling = data.montages.some(row => ACTIVE.has(row.status));
        if (polling) timer = setTimeout(load, 1500);
      } catch {
        if (!controller.signal.aborted) {
          setLoadError('Could not refresh montage exports.');
          if (polling) timer = setTimeout(load, 3500);
        }
      }
    }
    load();
    return () => { clearTimeout(timer); controller.abort(); };
  }, [limit, reload, update]);

  async function act(record, remove) {
    if (busy) return;
    setBusy(true);
    setActionError('');
    try {
      await apiJson(`${ENDPOINT}/${encodeURIComponent(record.id)}${remove ? '' : '/cancel'}`, { method: remove ? 'DELETE' : 'POST' });
      if (remove) setRemoving(null);
      setReload(count => count + 1);
    } catch (failure) {
      setActionError(failure.detail || 'Could not update this export.');
    } finally {
      setBusy(false);
    }
  }

  if (!records.length && !loadError && !view && !removing) return null;
  return <section aria-label="Montage exports" className="mb-8 space-y-3 border-b border-rule pb-5">
    <h2 className="font-display text-xl text-ink">Montage exports</h2>
    {loadError && <div className="flex flex-wrap items-center gap-2 text-xs text-danger" role="alert">
      <span>{loadError}</span><button type="button" className="btn-quiet text-xs" onClick={() => setReload(count => count + 1)}>Refresh exports</button>
    </div>}
    {actionError && !removing && <p role="alert" className="text-xs text-danger">{actionError}</p>}
    <ul className="space-y-2">
      {records.map(row => {
        const running = ACTIVE.has(row.status);
        return <li key={row.id} className="card flex flex-wrap items-center justify-between gap-3 p-3 sm:p-4">
          <div className="min-w-0 flex-1 basis-44">
            <p className="break-words text-sm font-medium text-ink">{row.title}</p>
            <p className="mt-1 text-xs text-muted">
              {row.clip_count} clips · {Math.round(row.duration)} s · {row.size.join('×')} · {row.fps} fps
            </p>
            {running && <div className="mt-2">
              <p className="text-xs text-muted" role="status">{row.phase} · {row.percent}%</p>
              <progress className="mt-1 block h-2 w-full max-w-sm accent-brass" max={100} value={row.percent}
                aria-label={`Render progress for ${row.title}`} />
            </div>}
            {row.status === 'failed' && <p className="mt-1 break-words text-xs text-danger" role="status">{row.error}</p>}
            {row.status === 'cancelled' && <p className="mt-1 text-xs text-muted">Export cancelled</p>}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {row.status === 'completed' && <>
              <button type="button" className="btn-ghost px-3 py-2 text-xs" onClick={() => setView(row)}><Film size={14} /> Play montage</button>
              <a className="btn-quiet px-3 py-2 text-xs" href={getApiUrl(row.download_url)}><Download size={14} /> MP4</a>
              <a className="btn-quiet px-3 py-2 text-xs" href={getApiUrl(row.credits_url)}><ScrollText size={14} /> Source credits</a>
            </>}
            {running ? <button type="button" className="btn-quiet px-3 py-2 text-xs" onClick={() => act(row, false)} disabled={busy || row.status === 'cancelling'}>
              Cancel render
            </button> : <button type="button" className="btn-quiet px-3 py-2 text-xs" aria-label={`Delete montage ${row.title}`}
              disabled={busy} onClick={() => { setActionError(''); setRemoving(row); }}><Trash2 size={14} /></button>}
          </div>
        </li>;
      })}
    </ul>
    {records.length === limit && limit < 5000 && <button type="button" className="btn-ghost text-xs" onClick={() => setLimit(count => Math.min(5000, count + 12))}>
      Show older montages
    </button>}
    {view && <Modal isOpen onClose={() => setView(null)} title={view.title} size="lg">
      <video src={getApiUrl(view.view_url)} controls playsInline preload="metadata" aria-label="Finished montage"
        className="mx-auto block max-h-[62vh] max-w-full rounded-input bg-black" />
    </Modal>}
    {removing && <Modal isOpen onClose={busy ? undefined : () => setRemoving(null)} hideClose={busy} title="Delete montage"
      footer={<div className="flex flex-wrap justify-end gap-2">
        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setRemoving(null)}>Keep montage</button>
        <button type="button" className="btn-danger text-xs" disabled={busy} onClick={() => act(removing, true)}>Delete montage</button>
      </div>}>
      <p className="break-words text-sm text-ink2">Delete the saved export of “{removing.title}”?</p>
      {actionError && <p role="alert" className="mt-2 text-xs text-danger">{actionError}</p>}
    </Modal>}
  </section>;
}
