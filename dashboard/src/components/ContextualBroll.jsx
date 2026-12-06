import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import Modal from './ui/Modal';
import { roundBrollTime as millis } from '../lib/brollTimeline';

const JSON_HEADERS = { 'Content-Type': 'application/json' };

function DescribeVideo({ path, asset, disabled, onSaved }) {
    const savedDescription = asset.description || '';
    const [description, setDescription] = useState(savedDescription);
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState('');

    async function save() {
        setSaving(true);
        setError('');
        try {
            const saved = await apiJson(`${path}/assets/${asset.id}/description`, {
                method: 'PUT', headers: JSON_HEADERS, body: JSON.stringify({ description }),
            });
            setDescription(saved.description || '');
            onSaved(saved);
        } catch (err) {
            setError(err.detail || 'Could not save the video description.');
        } finally {
            setSaving(false);
        }
    }

    return <details className="text-xs text-ink2">
        <summary className="w-fit cursor-pointer">Describe this video</summary>
        <label className="mt-2 block text-muted">
            <span className="break-words">What does {asset.name} show?</span>
            <input className="input-field mt-1 py-1.5" maxLength={160} disabled={disabled || saving}
                value={description} onChange={event => setDescription(event.target.value)} placeholder="e.g. Dogs crossing a bridge" />
        </label>
        <button type="button" className="btn-quiet mt-1.5 px-2 py-1 text-xs" disabled={disabled || saving || description === savedDescription}
            onClick={save}>{saving ? 'Saving…' : 'Save description'}</button>
        {error && <p role="alert" className="mt-1 text-danger">{error}</p>}
    </details>;
}

export default function ContextualBroll({ jobId, clipIndex, previewUrl, currentFile, canUndo, hasDraft,
    asset, onAssetSaved, onReview, onEdited, disabled }) {
    const path = `/api/clip/${jobId}/${clipIndex}/broll`;
    const suggestionsPath = `${path}/suggestions`;
    const [open, setOpen] = useState(false);
    const [plan, setPlan] = useState(null);
    const [selection, setSelection] = useState(null);
    const [busy, setBusy] = useState('');
    const [error, setError] = useState('');
    const [aspect, setAspect] = useState(9 / 16);
    const [showCutaway, setShowCutaway] = useState(false);
    const [playing, setPlaying] = useState(false);
    const player = useRef(null);
    const assetPlayer = useRef(null);
    const scan = useRef(null);
    const preview = useRef({ from: 0, to: 0, until: Infinity, cutaway: false, frame: 0 });
    const row = plan?.suggestions.find(item => item.asset_id === selection?.id);
    const start = millis(Number(selection?.start));
    const duration = millis(Number(selection?.duration));
    const validTiming = row && selection.start !== '' && selection.duration !== '' && start >= row.earliest
        && duration >= 1 && duration <= row.max_duration && millis(start + duration) <= row.latest_end;

    useEffect(() => () => {
        scan.current?.abort();
        cancelAnimationFrame(preview.current.frame);
    }, []);

    function stopPreview() {
        cancelAnimationFrame(preview.current.frame);
        preview.current.frame = 0;
        assetPlayer.current?.pause();
        setPlaying(false);
    }

    function updatePreview() {
        const program = player.current;
        const media = assetPlayer.current;
        if (!program || program.paused) {
            stopPreview();
            return;
        }
        const { from, to, until, cutaway } = preview.current;
        if (program.currentTime >= until) {
            program.pause();
            return;
        }
        const active = !!media && cutaway && program.currentTime >= from && program.currentTime < to;
        if (active && media.readyState) {
            const expected = program.currentTime - from;
            if (!media.seeking && Math.abs(media.currentTime - expected) > 0.18) media.currentTime = expected;
            if (media.paused && !media.ended) media.play().catch(() => {});
        } else {
            media?.pause();
        }
        setShowCutaway(active && media.readyState >= 2);
        preview.current.frame = requestAnimationFrame(updatePreview);
    }

    function play(cutaway) {
        if (!validTiming || !player.current) return;
        player.current.pause();
        stopPreview();
        const from = (plan.intro_duration || 0) + start;
        const to = from + duration;
        Object.assign(preview.current, { from, to, until: to + 0.55, cutaway });
        if (assetPlayer.current?.readyState) assetPlayer.current.currentTime = 0;
        setShowCutaway(false);
        player.current.currentTime = Math.max(0, from - 0.7);
        player.current.play().catch(err => { if (err.name !== 'AbortError') setError('The preview could not play.'); });
    }

    function choose(next) {
        player.current?.pause();
        Object.assign(preview.current, { cutaway: false, until: Infinity });
        setShowCutaway(false);
        setSelection(next ? { id: next.asset_id, start: next.start, duration: next.duration } : null);
    }

    function close() {
        if (busy === 'apply') return;
        scan.current?.abort();
        scan.current = null;
        stopPreview();
        setOpen(false);
        setBusy('');
        setError('');
    }

    async function analyze() {
        onReview();
        setOpen(true);
        setPlan(null);
        setSelection(null);
        setShowCutaway(false);
        setError('');
        setBusy('scan');
        const request = new AbortController();
        scan.current = request;
        try {
            const result = await apiJson(suggestionsPath, { method: 'POST', signal: request.signal });
            if (request.signal.aborted) return;
            setPlan(result);
            choose(result.suggestions[0]);
        } catch (err) {
            if (!request.signal.aborted) setError(err.detail || 'Could not look for B-roll suggestions.');
        } finally {
            if (scan.current === request) {
                scan.current = null;
                setBusy('');
            }
        }
    }

    async function update(action, payload) {
        player.current?.pause();
        setError('');
        setBusy(action);
        try {
            const data = await apiJson(`${suggestionsPath}/${action}`, { method: 'POST', headers: JSON_HEADERS,
                body: JSON.stringify(payload) });
            stopPreview();
            setOpen(false);
            onEdited(data);
        } catch (err) {
            setError(err.detail || (action === 'undo' ? 'Could not restore the previous export.' : 'Could not render the cutaway.'));
            if (action === 'apply' && err.status === 409) setPlan(null);
        } finally {
            setBusy('');
        }
    }

    const editTiming = (key, value) => {
        player.current?.pause();
        Object.assign(preview.current, { cutaway: false, until: Infinity });
        setShowCutaway(false);
        setSelection(previous => ({ ...previous, [key]: value }));
    };

    return <div className="space-y-2">
        {asset && <DescribeVideo key={asset.id} path={path} asset={asset} onSaved={onAssetSaved} disabled={disabled || !!busy} />}
        <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-ghost py-1.5 text-xs" disabled={!asset || disabled || hasDraft || !!busy}
                onClick={analyze}>Find B-roll suggestions</button>
            {canUndo && <button type="button" className="btn-quiet py-1.5 text-xs" disabled={disabled || hasDraft || !!busy}
                onClick={() => update('undo', { current_file: currentFile })}>
                {busy === 'undo' ? 'Restoring…' : 'Undo suggested B-roll'}
            </button>}
        </div>
        {asset && hasDraft && <p className="text-xs text-muted">Save the current edit to review suggestions.</p>}
        {!open && error && <p className="text-xs text-danger" role="alert">{error}</p>}
        <Modal isOpen={open} onClose={close} hideClose={busy === 'apply'} title="B-roll suggestions" size="xl" footer={
            <div className="flex flex-wrap justify-end gap-2">
                <button type="button" className="btn-quiet text-sm" disabled={busy === 'apply'} onClick={close}>Close</button>
                {row && <button type="button" className="btn-primary text-sm" disabled={!validTiming || !!busy}
                    onClick={() => update('apply', { revision: plan.revision, asset_id: row.asset_id, start, duration })}>
                    {busy === 'apply' ? 'Rendering cutaway…' : 'Apply cutaway'}
                </button>}
            </div>
        }>
            {busy === 'scan' && <p className="flex items-center gap-2 text-sm text-muted" role="status">
                <Loader2 size={16} className="animate-spin" /> Matching the clip transcript to your videos…
            </p>}
            {error && <p className="mb-3 text-sm text-danger" role="alert">{error}</p>}
            {plan && !row && <p className="text-sm text-ink2">{plan.message}</p>}
            {row && <div className="grid gap-5 sm:grid-cols-2">
                <div className="min-w-0 space-y-2">
                    <div className="relative mx-auto overflow-hidden rounded-input bg-black"
                        style={{ aspectRatio: aspect, width: `min(100%, ${46 * aspect}vh)` }}>
                        <video ref={player} src={previewUrl} controls playsInline preload="metadata" aria-label="Clip with B-roll preview"
                            className="block h-full w-full object-contain"
                            onLoadedMetadata={event => {
                                const { videoWidth, videoHeight } = event.currentTarget;
                                if (videoWidth && videoHeight) setAspect(videoWidth / videoHeight);
                            }}
                            onPlay={() => { setPlaying(true); cancelAnimationFrame(preview.current.frame); updatePreview(); }}
                            onPause={stopPreview} onEnded={stopPreview} />
                        <video key={row.asset_id} ref={assetPlayer} src={getApiUrl(row.asset.url)} muted playsInline preload="auto"
                            aria-hidden="true" className={`pointer-events-none absolute inset-0 h-full w-full object-cover ${showCutaway ? 'visible' : 'invisible'}`} />
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                        <button type="button" className="btn-quiet text-xs" disabled={!validTiming || !!busy} onClick={() => play(false)}>Play original</button>
                        <button type="button" className="btn-ghost text-xs" disabled={!validTiming || !!busy} onClick={() => play(true)}>Preview cutaway</button>
                        {playing && <button type="button" className="btn-quiet text-xs" onClick={() => player.current?.pause()}>Pause</button>}
                    </div>
                    <p className="text-xs text-muted">The preview plays the clip’s audio. Captions and titles are added in the export.</p>
                </div>
                <div className="min-w-0 space-y-3">
                    <fieldset className="space-y-2">
                        <legend className="mb-1 text-sm text-ink2">Suggested videos</legend>
                        {plan.suggestions.map(item => <label key={item.asset_id} className="flex items-start gap-2 rounded-input border border-rule bg-paper p-2.5 text-sm">
                            <input type="radio" name="contextual-broll" className="mt-0.5 size-4 shrink-0 accent-brass"
                                checked={item.asset_id === row.asset_id} disabled={!!busy} onChange={() => choose(item)} />
                            <span className="min-w-0 break-words">
                                {item.asset.name} <span className="text-xs text-muted">· {item.start.toFixed(1)} s</span>
                                <span className="block text-xs text-ink2">“{item.quote}”</span>
                                <span className="block text-xs text-muted">Matched {item.matches.join(', ')}</span>
                            </span>
                        </label>)}
                    </fieldset>
                    {row.asset.attribution && <div className="flex flex-wrap gap-2 text-xs text-brass">
                        <a href={row.asset.attribution.source_url} target="_blank" rel="noopener noreferrer" className="underline">
                            {row.asset.attribution.creator} · {row.asset.attribution.provider}
                        </a>
                        {row.asset.attribution.license_url && <a href={row.asset.attribution.license_url} target="_blank"
                            rel="noopener noreferrer" className="underline">{row.asset.attribution.license || 'License'}</a>}
                    </div>}
                    <div className="grid grid-cols-2 gap-2">
                        <label className="min-w-0 text-xs text-muted">Start (s)
                            <input type="number" className="input-field mt-1" step="0.1" min={row.earliest} max={row.latest_end - 1}
                                disabled={!!busy} value={selection.start} onChange={event => editTiming('start', event.target.value)} />
                        </label>
                        <label className="min-w-0 text-xs text-muted">Length (s)
                            <input type="number" className="input-field mt-1" step="0.1" min="1" max={row.max_duration}
                                disabled={!!busy} value={selection.duration} onChange={event => editTiming('duration', event.target.value)} />
                        </label>
                    </div>
                    {!validTiming && <p className="text-xs text-warn" role="status">
                        Keep the cutaway between {row.earliest.toFixed(2)} and {row.latest_end.toFixed(2)} seconds, with a length of 1–{row.max_duration.toFixed(2)} seconds.
                    </p>}
                </div>
            </div>}
        </Modal>
    </div>;
}
