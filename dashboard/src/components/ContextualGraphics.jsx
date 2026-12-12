import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import { roundBrollTime as millis } from '../lib/brollTimeline';
import Modal from './ui/Modal';

const POSITIONS = { 'upper-left': 'Upper left', 'upper-right': 'Upper right', 'middle-left': 'Middle left' };
const MIN_DURATION = 1.1;
const MAX_DURATION = 3.5;

export default function ContextualGraphics({ jobId, clipIndex, previewUrl, currentFile, graphics, canUndo,
    disabled, hasDraft, onReview, onEdited }) {
    const endpoint = `/api/clip/${jobId}/${clipIndex}/graphics/suggestions`;
    const [open, setOpen] = useState(false);
    const [plan, setPlan] = useState(null);
    const [draft, setDraft] = useState(null);
    const [busy, setBusy] = useState('');
    const [playing, setPlaying] = useState(false);
    const [error, setError] = useState('');
    const videoRef = useRef(null);
    const artRef = useRef(null);
    const requestRef = useRef(null);
    const play = useRef({ graphic: false, until: Infinity, frame: 0 });
    const row = plan?.suggestions.find(item => item.id === draft?.id);
    const start = millis(Number(draft?.start));
    const length = millis(Number(draft?.duration));
    const end = millis(start + length);
    const valid = row && draft.start !== '' && draft.duration !== '' && start >= row.earliest
        && start <= row.latest_start && end >= row.earliest_end && end <= row.latest_end
        && length >= MIN_DURATION && length <= MAX_DURATION;
    const position = plan?.frame?.positions[draft?.position];

    useEffect(() => () => {
        requestRef.current?.abort();
        cancelAnimationFrame(play.current.frame);
    }, []);

    function sync() {
        const video = videoRef.current;
        const art = artRef.current;
        if (!video || !art || !position) return;
        const time = video.currentTime - (plan.intro_duration || 0);
        const visible = valid && play.current.graphic && time >= start && time < end;
        art.hidden = !visible;
        if (!visible) return;
        const edge = Math.min(plan.frame.edge, length / 3);
        const enter = Math.max(0, 1 - (time - start) / edge);
        const exit = Math.max(0, 1 - (end - time) / edge);
        const top = position.top + plan.frame.travel * (enter * enter - exit * exit);
        art.style.top = `${top * 100}%`;
    }

    function tick() {
        const video = videoRef.current;
        if (!video || video.paused) return;
        if (video.currentTime >= play.current.until) {
            Object.assign(play.current, { graphic: false, until: Infinity });
            video.pause();
            sync();
            return;
        }
        sync();
        play.current.frame = requestAnimationFrame(tick);
    }

    function pause() {
        cancelAnimationFrame(play.current.frame);
        setPlaying(false);
    }

    function resetPreview() {
        videoRef.current?.pause();
        pause();
        Object.assign(play.current, { graphic: false, until: Infinity });
        if (artRef.current) artRef.current.hidden = true;
    }

    function preview(withGraphic) {
        if (!valid || !videoRef.current) return;
        resetPreview();
        const intro = plan.intro_duration || 0;
        Object.assign(play.current, { graphic: withGraphic, until: intro + end + .45 });
        videoRef.current.currentTime = intro + Math.max(0, start - .5);
        videoRef.current.play().catch(failure => {
            if (failure.name !== 'AbortError') setError('Could not play this preview.');
        });
    }

    function select(proposal) {
        resetPreview();
        setDraft(proposal ? {
            id: proposal.id, start: proposal.start, duration: proposal.duration, position: proposal.position,
        } : null);
    }

    function close() {
        if (busy === 'apply') return;
        requestRef.current?.abort();
        requestRef.current = null;
        resetPreview();
        setOpen(false);
        setBusy('');
        setError('');
    }

    async function analyze() {
        onReview();
        setOpen(true);
        setPlan(null);
        select(null);
        setBusy('scan');
        setError('');
        const controller = new AbortController();
        requestRef.current = controller;
        try {
            const data = await apiJson(endpoint, { method: 'POST', signal: controller.signal });
            if (controller.signal.aborted) return;
            setPlan(data);
            select(data.suggestions[0]);
        } catch (failure) {
            if (!controller.signal.aborted) setError(failure.detail || 'Could not match graphics to this clip.');
        } finally {
            if (requestRef.current === controller) {
                requestRef.current = null;
                setBusy('');
            }
        }
    }

    function change(field, value) {
        resetPreview();
        setDraft(current => ({ ...current, [field]: value }));
    }

    async function save(action, body) {
        resetPreview();
        setError('');
        setBusy(action);
        try {
            const data = await apiJson(`${endpoint}/${action}`, { method: 'POST',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
            setOpen(false);
            onEdited(data);
        } catch (failure) {
            setError(failure.detail || (action === 'undo' ? 'Could not restore the earlier export.' : 'Could not render the graphic.'));
            if (action === 'apply' && failure.status === 409) setPlan(null);
        } finally {
            setBusy('');
        }
    }

    return <section className="space-y-2 border-t border-rule pt-3" aria-label="Contextual graphics">
        <h3 className="eyebrow">Contextual graphics</h3>
        {!!graphics.length && <ul className="max-h-28 space-y-1 overflow-y-auto text-xs text-ink2">
            {graphics.map((graphic, i) => <li key={`${graphic.start}-${i}`}>
                <span className="font-mono text-muted">{graphic.start.toFixed(1)}s</span> · {graphic.value}{graphic.label && ` · ${graphic.label}`}
            </li>)}
        </ul>}
        <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-ghost py-1.5 text-xs" disabled={disabled || hasDraft || !!busy}
                onClick={analyze}>Find graphic suggestions</button>
            {canUndo && <button type="button" className="btn-quiet py-1.5 text-xs" disabled={disabled || hasDraft || !!busy}
                onClick={() => save('undo', { current_file: currentFile })}>
                {busy === 'undo' ? 'Restoring…' : 'Undo saved graphic'}
            </button>}
        </div>
        {hasDraft && <p className="text-xs text-muted">Save the current edit to review graphics.</p>}
        {!open && error && <p role="alert" className="text-xs text-danger">{error}</p>}
        <Modal isOpen={open} onClose={close} hideClose={busy === 'apply'} title="Graphic suggestions" size="xl" fillHeight={!!row}
            footer={<div className="flex flex-wrap justify-end gap-2">
                <button type="button" className="btn-quiet text-sm" onClick={close} disabled={busy === 'apply'}>Close</button>
                {!plan && !busy && <button type="button" className="btn-quiet text-sm" onClick={analyze}>Check again</button>}
                {row && <button type="button" className="btn-primary text-sm" disabled={!valid || !!busy}
                    onClick={() => save('apply', { revision: plan.revision, suggestion_id: row.id, start, duration: length, position: draft.position })}>
                    {busy === 'apply' ? 'Rendering graphic…' : 'Apply graphic'}
                </button>}
            </div>}>
            {busy === 'scan' && <p className="flex items-center gap-2 text-sm text-muted" role="status">
                <Loader2 size={16} className="animate-spin" /> Checking the transcript…
            </p>}
            {error && <p className="mb-3 text-sm text-danger" role="alert">{error}</p>}
            {plan && !row && <p className="text-sm text-ink2">{plan.message}</p>}
            {row && <div className="grid min-h-0 flex-1 grid-rows-[auto_minmax(0,1fr)] gap-4 sm:grid-cols-2 sm:grid-rows-1 sm:gap-5">
                <div className="min-w-0 space-y-2">
                    <div className="relative mx-auto overflow-hidden rounded-input bg-black"
                        style={{ aspectRatio: plan.frame.aspect, width: `min(100%, ${45 * plan.frame.aspect}vh)` }}>
                        <video ref={videoRef} src={previewUrl} controls playsInline preload="metadata" aria-label="Clip with graphic preview"
                            className="block h-full w-full object-contain" onSeeked={sync} onTimeUpdate={sync}
                            onPlay={() => { setPlaying(true); cancelAnimationFrame(play.current.frame); tick(); }} onPause={pause} onEnded={pause} />
                        <img ref={artRef} src={row.artwork} alt="" aria-hidden="true" hidden
                            className="pointer-events-none absolute z-10" style={{
                                width: `${plan.frame.width * 100}%`, top: `${position.top * 100}%`,
                                left: position.left == null ? undefined : `${position.left * 100}%`,
                                right: position.right == null ? undefined : `${position.right * 100}%`,
                            }} />
                    </div>
                    <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-quiet text-xs" disabled={!valid || !!busy} onClick={() => preview(false)}>Play saved clip</button>
                        <button type="button" className="btn-ghost text-xs" disabled={!valid || !!busy} onClick={() => preview(true)}>Preview graphic</button>
                        {playing && <button type="button" className="btn-quiet text-xs" onClick={() => videoRef.current?.pause()}>Pause</button>}
                    </div>
                </div>
                <div className="min-h-0 min-w-0 space-y-3 overflow-y-auto overscroll-contain custom-scrollbar pr-1">
                    <label className="block text-xs">Suggested graphic
                        <select value={row.id} className="input-field mt-1" disabled={!!busy}
                            onChange={event => select(plan.suggestions.find(item => item.id === Number(event.target.value)))}>
                            {plan.suggestions.map(item => <option key={item.id} value={item.id}>
                                {item.start.toFixed(1)}s · {item.value}{item.label ? ` · ${item.label}` : ''}
                            </option>)}
                        </select>
                    </label>
                    <blockquote className="border-l border-rule pl-3 text-sm text-ink2 break-words">“{row.quote}”</blockquote>
                    <div className="grid grid-cols-2 gap-2">
                        <label className="min-w-0 text-xs">Start (s)
                            <input type="number" min={row.earliest} max={row.latest_start} step="0.001" className="input-field mt-1"
                                value={draft.start} onChange={event => change('start', event.target.value)} disabled={!!busy} />
                        </label>
                        <label className="min-w-0 text-xs">Length (s)
                            <input type="number" min={MIN_DURATION} max={MAX_DURATION} step="0.001" className="input-field mt-1"
                                value={draft.duration} onChange={event => change('duration', event.target.value)} disabled={!!busy} />
                        </label>
                    </div>
                    <label className="block text-xs">Position
                        <select className="input-field mt-1" value={draft.position} disabled={!!busy}
                            onChange={event => change('position', event.target.value)}>
                            {Object.entries(POSITIONS).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                        </select>
                    </label>
                    {!valid && <p role="status" className="text-xs text-muted">Keep the graphic near its spoken cue and within the suggested time range.</p>}
                </div>
            </div>}
        </Modal>
    </section>;
}
