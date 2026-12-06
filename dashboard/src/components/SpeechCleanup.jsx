import { useEffect, useRef, useState } from 'react';
import { Loader2, Play } from 'lucide-react';
import { apiJson } from '../lib/api';
import Modal from './ui/Modal';

const JSON_HEADERS = { 'Content-Type': 'application/json' };

function clock(ms) {
    const seconds = ms / 1000;
    return `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, '0')}`;
}

export default function SpeechCleanup({ jobId, clipIndex, currentFile, previewUrl, canUndo,
    disabled, hasDraft, onReview, onEdited }) {
    const endpoint = `/api/clip/${jobId}/${clipIndex}/speech-cleanup`;
    const [open, setOpen] = useState(false);
    const [busy, setBusy] = useState('');
    const [plan, setPlan] = useState(null);
    const [selected, setSelected] = useState([]);
    const [error, setError] = useState('');
    const video = useRef(null);
    const scan = useRef(null);
    const playback = useRef({ cuts: [], until: null, frame: 0 });
    const cuts = plan?.suggestions.filter(cut => selected.includes(cut.id)) || [];
    const removed = cuts.reduce((sum, cut) => sum + cut.body_end_ms - cut.body_start_ms, 0);

    useEffect(() => () => {
        scan.current?.abort();
        cancelAnimationFrame(playback.current.frame);
    }, []);

    function stopPlayback() {
        cancelAnimationFrame(playback.current.frame);
        playback.current.frame = 0;
    }

    function followPlayback() {
        stopPlayback();
        const player = video.current;
        if (!player || player.paused) return;
        const { cuts, until } = playback.current;
        if (until !== null && player.currentTime >= until) {
            player.pause();
            return;
        }
        const cut = cuts.find(([start, end]) => player.currentTime >= start - 0.02 && player.currentTime < end);
        if (cut) player.currentTime = cut[1];
        playback.current.frame = requestAnimationFrame(followPlayback);
    }

    function playPreview(skip, near, stopAfter = false) {
        const player = video.current;
        if (!player || !near) return;
        const intro = plan.intro_duration || 0;
        const end = intro + near.body_end_ms / 1000;
        player.pause();
        playback.current.cuts = skip.map(cut => [intro + cut.body_start_ms / 1000, intro + cut.body_end_ms / 1000]);
        playback.current.until = stopAfter ? end + 0.55 : null;
        player.currentTime = intro + Math.max(0, near.body_start_ms / 1000 - 0.8);
        player.play().catch((err) => {
            if (err.name !== 'AbortError') setError('Could not play this preview.');
        });
    }

    function close() {
        if (busy === 'apply') return;
        scan.current?.abort();
        scan.current = null;
        stopPlayback();
        setOpen(false);
        setBusy('');
        setError('');
    }

    async function analyze() {
        onReview();
        setOpen(true);
        setPlan(null);
        setSelected([]);
        setError('');
        setBusy('scan');
        const request = new AbortController();
        scan.current = request;
        try {
            const data = await apiJson(endpoint, { method: 'POST', signal: request.signal });
            if (request.signal.aborted) return;
            setPlan(data);
            setSelected(data.suggestions.filter(cut => cut.kind === 'pause').map(cut => cut.id));
        } catch (err) {
            if (!request.signal.aborted) setError(err.detail || 'Could not check the clip audio.');
        } finally {
            if (scan.current === request) {
                scan.current = null;
                setBusy('');
            }
        }
    }

    async function update(action, payload) {
        video.current?.pause();
        setError('');
        setBusy(action);
        try {
            const data = await apiJson(`${endpoint}/${action}`, { method: 'POST', headers: JSON_HEADERS,
                body: JSON.stringify(payload) });
            setOpen(false);
            onEdited(data);
        } catch (err) {
            setError(err.detail || (action === 'undo' ? 'Could not restore the previous export.' : 'Could not save the cleanup.'));
            if (action === 'apply' && err.status === 409) setPlan(null);
        } finally {
            setBusy('');
        }
    }

    return <section aria-label="Speech cleanup" className="rounded-input border border-rule bg-paper2 p-3 space-y-2">
        <h3 className="eyebrow">Speech cleanup</h3>
        <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-ghost py-1.5 text-xs" disabled={disabled || hasDraft || !!busy}
                onClick={analyze}>Review pauses and fillers</button>
            {canUndo && <button type="button" className="btn-quiet py-1.5 text-xs" disabled={disabled || hasDraft || !!busy}
                onClick={() => update('undo', { current_file: currentFile })}>
                {busy === 'undo' ? 'Restoring…' : 'Undo saved cleanup'}
            </button>}
        </div>
        {hasDraft && <p className="text-xs text-muted">Save the current edit to review cleanup.</p>}
        {!open && error && <p className="text-xs text-danger" role="alert">{error}</p>}
        <Modal isOpen={open} onClose={close} hideClose={busy === 'apply'} title="Speech cleanup" size="xl" footer={
            <div className="flex flex-wrap items-center justify-between gap-3">
                {plan?.suggestions.length > 0 && <p className="text-sm text-muted" role="status">
                    {clock(plan.duration * 1000)} → {clock(plan.duration * 1000 - removed)}
                </p>}
                <div className="ml-auto flex flex-wrap gap-2">
                    <button type="button" className="btn-quiet text-sm" onClick={close} disabled={busy === 'apply'}>Close</button>
                    {plan?.suggestions.length > 0 && <button type="button" className="btn-primary text-sm" disabled={!cuts.length || !!busy}
                        onClick={() => update('apply', { plan: plan.plan, selected })}>
                        {busy === 'apply' ? 'Rendering cleanup…' : 'Apply selected cuts'}
                    </button>}
                </div>
            </div>
        }>
            {busy === 'scan' && <p className="flex items-center gap-2 text-sm text-muted" role="status">
                <Loader2 size={16} className="animate-spin" /> Checking the clip audio…
            </p>}
            {error && <p className="mb-3 text-sm text-danger" role="alert">{error}</p>}
            {plan && !plan.suggestions.length && <p className="text-sm text-ink2">
                {plan.message || 'No quiet pauses or clear filler words fit this clip.'}
            </p>}
            {plan?.suggestions.length > 0 && <div className="grid gap-5 sm:grid-cols-2">
                <div className="min-w-0 space-y-2">
                    <video ref={video} src={previewUrl} controls playsInline preload="metadata" aria-label="Clip preview"
                        className="mx-auto max-h-[46vh] w-full rounded-input bg-black object-contain"
                        onPlay={followPlayback} onPause={stopPlayback} onEnded={stopPlayback} />
                    <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-quiet text-xs" disabled={!!busy}
                            onClick={() => playPreview([], cuts[0] || plan.suggestions[0])}>Play original</button>
                        <button type="button" className="btn-ghost text-xs" disabled={!cuts.length || !!busy}
                            onClick={() => playPreview(cuts, cuts[0])}>Preview selected cuts</button>
                    </div>
                </div>
                <div className="min-w-0 space-y-2">
                    <p className="text-sm text-ink2">Choose which pauses and filler words to cut.</p>
                    {plan.suggestions.map(cut => <div key={cut.id}
                        className="flex items-center justify-between gap-2 rounded-input border border-rule bg-paper p-2.5">
                        <label className="flex min-w-0 items-center gap-2 text-sm text-ink2">
                            <input type="checkbox" checked={selected.includes(cut.id)} disabled={!!busy} className="size-4 shrink-0 accent-brass"
                                onChange={event => {
                                    video.current?.pause();
                                    setSelected(current => event.target.checked ? [...current, cut.id] : current.filter(id => id !== cut.id));
                                }} />
                            <span>{cut.kind === 'pause' ? 'Quiet pause' : `Filler “${cut.word}”`}
                                <span className="block text-xs text-muted">
                                    {clock(cut.body_start_ms)} · {((cut.body_end_ms - cut.body_start_ms) / 1000).toFixed(1)} s
                                </span>
                            </span>
                        </label>
                        <button type="button" className="btn-quiet shrink-0 p-2" disabled={!!busy}
                            aria-label={`Play around ${clock(cut.body_start_ms)}`} onClick={() => playPreview([], cut, true)}>
                            <Play size={14} />
                        </button>
                    </div>)}
                </div>
            </div>}
        </Modal>
    </section>;
}
