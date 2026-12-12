import { useEffect, useState } from 'react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import { plainError } from '../lib/errors';

export default function MediaLibraryPicker({ kind, label, action, jobId, clipIndex, onSelect, disabled }) {
    const [open, setOpen] = useState(false);
    const [items, setItems] = useState(null);
    const [selection, setSelection] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const item = items?.find(({ id }) => id === selection) || items?.[0];

    useEffect(() => {
        if (!open || items) return undefined;
        const controller = new AbortController();
        apiJson('/api/media-library', { signal: controller.signal }).then((data) => {
            if (!controller.signal.aborted) setItems((data.items || []).filter((entry) => entry.kind === kind));
        }).catch((err) => {
            if (!controller.signal.aborted) setError(plainError(err, 'Could not open the media library.'));
        });
        return () => controller.abort();
    }, [items, kind, open]);

    async function select() {
        if (!item || busy) return;
        setBusy(true);
        setError('');
        try {
            const value = kind === 'intro' ? item : await apiJson(
                `/api/clip/${jobId}/${clipIndex}/library/${kind}/${item.id}`, { method: 'POST' });
            onSelect(value);
            setOpen(false);
        } catch (err) {
            setError(plainError(err, 'Could not add the item.'));
        } finally {
            setBusy(false);
        }
    }

    return (
        <div className="space-y-2 text-xs">
            <button type="button" className="btn-ghost py-1 text-xs" aria-expanded={open} disabled={disabled || busy}
                onClick={() => { setOpen(!open); setError(''); }}>{open ? 'Close library' : label}</button>
            {open && <div className="space-y-2 rounded-input border border-rule p-2">
                {error && <p role="alert" className="text-danger">{error}</p>}
                {!items && !error && <p role="status" className="text-muted">Loading original media…</p>}
                {item && <>
                    <label className="block space-y-1">
                        <span className="text-muted">{label}</span>
                        <select className="input-field" value={item.id} disabled={disabled || busy}
                            onChange={(event) => { setSelection(event.target.value); setError(''); }}>
                            {items.map((entry) => <option key={entry.id} value={entry.id}>{entry.name} · {entry.duration}s</option>)}
                        </select>
                    </label>
                    <p className="text-muted">{item.description}</p>
                    {kind === 'music' ? <audio key={item.id} controls preload="none" aria-label={`${item.name} preview`}
                        className="w-full" src={getApiUrl(item.preview_url)} />
                        : <video key={item.id} controls playsInline muted loop={kind === 'loop'} preload="metadata"
                            aria-label={`${item.name} preview`} className="max-h-36 w-full rounded-input bg-black"
                            src={getApiUrl(item.preview_url)} />}
                    <div className="flex flex-wrap items-center justify-between gap-2">
                        <button type="button" className="btn-ghost py-1 text-xs" disabled={disabled || busy}
                            onClick={select}>{busy ? 'Adding…' : action}</button>
                        <a className="text-muted underline" href={item.attribution.license_url} target="_blank" rel="noreferrer">Original CC0 media</a>
                    </div>
                </>}
            </div>}
        </div>
    );
}
