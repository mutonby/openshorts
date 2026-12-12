import { useEffect, useRef, useState } from 'react';
import { apiJson } from '../lib/api';
import { getApiUrl } from '../config';

const DEFAULT = { text: 'Follow for more', handle: '', duration: 2, sound: 'chime' };

function ArtworkPicker({ value, onChange, disabled, onBusyChange }) {
    const [assets, setAssets] = useState([]);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const input = useRef(null);
    const request = useRef(null);
    const revision = useRef(0);
    const selected = assets.find((asset) => asset.id === value.asset_id);

    useEffect(() => {
        const controller = new AbortController();
        const current = revision.current;
        apiJson('/api/local/endcard-assets', { signal: controller.signal }).then((data) => {
            if (!controller.signal.aborted && revision.current === current) setAssets(data.assets || []);
        }).catch((failure) => {
            if (!controller.signal.aborted && revision.current === current) setError(failure.detail || 'Could not load reusable artwork.');
        });
        return () => { controller.abort(); request.current?.abort(); onBusyChange(false); };
    }, [onBusyChange]);

    async function upload(event) {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (!file) return;
        if (file.size > 10 * 1024 * 1024) { setError('End-card artwork can be up to 10 MB.'); return; }
        setBusy(true); onBusyChange(true); setError('');
        const current = ++revision.current;
        const controller = new AbortController();
        request.current = controller;
        try {
            const form = new FormData();
            form.set('file', file);
            const asset = await apiJson('/api/local/endcard-assets', { method: 'POST', body: form, signal: controller.signal });
            if (!controller.signal.aborted) {
                setAssets((previous) => [...previous, asset]);
                onChange({ ...value, asset_id: asset.id });
                try {
                    const data = await apiJson('/api/local/endcard-assets', { signal: controller.signal });
                    if (!controller.signal.aborted && revision.current === current) setAssets(data.assets || []);
                } catch (_) { /* The new selection remains usable if a library refresh fails. */ }
            }
        } catch (failure) {
            if (!controller.signal.aborted) setError(failure.detail || 'Could not upload end-card artwork.');
        } finally { if (!controller.signal.aborted) { setBusy(false); onBusyChange(false); } }
    }

    async function remove() {
        if (!selected) return;
        setBusy(true); onBusyChange(true); setError('');
        revision.current += 1;
        const controller = new AbortController();
        request.current = controller;
        try {
            await apiJson(`/api/local/endcard-assets/${selected.id}`, { method: 'DELETE', signal: controller.signal });
            if (!controller.signal.aborted) {
                setAssets((previous) => previous.filter((asset) => asset.id !== selected.id));
                onChange({ ...value, asset_id: null });
            }
        } catch (failure) {
            if (!controller.signal.aborted) setError(failure.detail || 'Could not remove end-card artwork.');
        } finally { if (!controller.signal.aborted) { setBusy(false); onBusyChange(false); } }
    }

    return <fieldset className="space-y-2 sm:col-span-2" disabled={disabled || busy}>
        <label className="block text-sm">Reusable artwork
            <select className="input-field mt-1" value={value.asset_id || ''}
                onChange={(event) => onChange({ ...value, asset_id: event.target.value || null })}>
                <option value="">Text card</option>
                {value.asset_id && !selected && <option value={value.asset_id}>Artwork unavailable; choose another image</option>}
                {assets.map((asset) => <option key={asset.id} value={asset.id}>{asset.name}{asset.animated ? ' (animated)' : ''}</option>)}
            </select>
        </label>
        {selected && <img src={getApiUrl(selected.preview_url)} alt="Reusable end-card artwork" className="max-h-32 mx-auto rounded-input" />}
        <input ref={input} type="file" accept=".png,.jpg,.jpeg,.gif,.webp" className="hidden"
            aria-label="Upload reusable end-card artwork" onChange={upload} />
        <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-quiet text-xs" onClick={() => input.current?.click()}>
                {busy ? 'Saving…' : 'Upload image or animation'}
            </button>
            {selected && <button type="button" className="btn-ghost text-xs" onClick={remove}>Remove from library</button>}
        </div>
        <p className="text-xs text-muted">Each new project keeps its own copy. Artwork in use by an automation stays in the library.</p>
        {error && <p role="alert" className="text-sm text-danger">{error}</p>}
    </fieldset>;
}

export default function GenerationEndCardEditor({ value, onChange, disabled, allowArtwork = false }) {
    const [artworkBusy, setArtworkBusy] = useState(false);
    return (
        <fieldset className="space-y-2 border-t border-rule pt-3" disabled={disabled || artworkBusy}>
            <label className="flex items-center gap-2 text-sm text-ink2">
                <input type="checkbox" checked={Boolean(value)} className="w-4 h-4 accent-brass"
                    onChange={(event) => onChange(event.target.checked ? { ...DEFAULT } : null)} />
                Add end card
            </label>
            {value && <div className="grid sm:grid-cols-2 gap-2">
                <label className="text-sm">Message
                    <input className="input-field mt-1" maxLength={96} value={value.text || ''}
                        onChange={(event) => onChange({ ...value, text: event.target.value })} />
                </label>
                <label className="text-sm">Channel handle
                    <input className="input-field mt-1" maxLength={40} value={value.handle || ''}
                        onChange={(event) => onChange({ ...value, handle: event.target.value })} />
                </label>
                <label className="text-sm">End card length
                    <select className="input-field mt-1" value={value.duration || 2}
                        onChange={(event) => onChange({ ...value, duration: Number(event.target.value) })}>
                        {[1, 2, 3].map((seconds) => <option key={seconds} value={seconds}>{seconds} seconds</option>)}
                    </select>
                </label>
                <label className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={value.sound === 'chime'} className="w-4 h-4 accent-brass"
                        onChange={(event) => onChange({ ...value, sound: event.target.checked ? 'chime' : 'silent' })} />
                    Chime
                </label>
                {allowArtwork && <ArtworkPicker value={value} onChange={onChange} disabled={disabled} onBusyChange={setArtworkBusy} />}
            </div>}
        </fieldset>
    );
}
