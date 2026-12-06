import { useEffect, useRef, useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import { apiJson } from '../lib/api';

const COLORS = ['#7DE8FF', '#FDB76E', '#BCA8FF', '#9CE879', '#FFA7D3', '#FFF18A', '#7EEBC5', '#E4E9F3'];
const SIDES = { left: 'Left speaker', right: 'Right speaker' };

function addSpeaker(speakers, name) {
    const i = COLORS.findIndex((_, index) => !speakers[String(index + 1)]);
    if (i < 0) return null;
    const id = String(i + 1);
    speakers[id] = { name: name || `Speaker ${id}`, color: COLORS[i] };
    return id;
}

export default function CaptionSpeakerTools({ speakers, disabled, onChange, scan, cues, onUse }) {
    const rows = Object.entries(speakers);
    const [checking, setChecking] = useState(false);
    const [outcome, setOutcome] = useState(null);
    const [mapping, setMapping] = useState({});
    const [error, setError] = useState('');
    const requestRef = useRef(null);
    useEffect(() => () => requestRef.current?.abort(), []);

    const available = COLORS.length - rows.length;
    const cueRevision = cues.map(({ index, startMs, endMs }) => `${index}/${startMs}/${endMs}`).join(';');
    const current = outcome?.revision === cueRevision ? outcome : null;
    const sides = current ? Object.keys(SIDES).filter(side => current.assignments.some(item => item.side === side)) : [];
    const selected = sides.map(side => speakers[mapping[side]] ? mapping[side] : '');
    const existing = selected.filter(Boolean);
    const mappingValid = existing.length === new Set(existing).size && selected.length - existing.length <= available;

    function add() {
        const next = { ...speakers };
        if (addSpeaker(next)) onChange(next);
    }

    function update(id, fields) {
        onChange({ ...speakers, [id]: { ...speakers[id], ...fields } });
    }

    function remove(id) {
        const next = { ...speakers };
        delete next[id];
        onChange(next);
    }

    async function check() {
        requestRef.current?.abort();
        const controller = new AbortController();
        requestRef.current = controller;
        setChecking(true);
        setError('');
        setOutcome(null);
        try {
            const data = await apiJson(scan, {
                method: 'POST', signal: controller.signal,
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ cues: cues.map(({ startMs, endMs }) => ({ startMs, endMs })) }),
            });
            if (controller.signal.aborted) return;
            setOutcome({ ...data, revision: cueRevision,
                assignments: data.assignments.map(item => ({ index: cues[item.index].index, side: item.side })) });
            setMapping(Object.fromEntries(Object.entries(SIDES).map(([side, name]) =>
                [side, rows.find(([, speaker]) => speaker.name === name)?.[0] || ''])));
        } catch (failure) {
            if (!controller.signal.aborted) setError(failure.detail || 'Could not scan the clip for speakers.');
        } finally {
            if (!controller.signal.aborted) setChecking(false);
        }
    }

    function useSuggestions() {
        if (!current || !mappingValid) return;
        const next = { ...speakers };
        const use = Object.fromEntries(sides.map((side, i) => [side, selected[i] || addSpeaker(next, SIDES[side])]));
        onUse(next, current.assignments.map(({ index, side }) => ({ index, speaker: use[side] })));
        setOutcome(null);
    }

    return (
        <details className="rounded-input border border-rule px-3 py-2">
            <summary className="cursor-pointer text-xs font-medium">Speaker colors</summary>
            <div className="mt-3 space-y-3">
                {rows.map(([id, speaker]) => (
                    <div key={id} className="flex items-end gap-2">
                        <label className="min-w-0 flex-1 text-xs">Speaker name
                            <input className="input-field mt-1" maxLength={32} value={speaker.name} disabled={disabled}
                                aria-label={`Speaker ${id} name`} onChange={event => update(id, { name: event.target.value })} />
                        </label>
                        <label className="shrink-0 text-xs">Color
                            <input className="mt-1 block h-11 w-9 cursor-pointer rounded-input border border-rule bg-paper p-1"
                                type="color" value={speaker.color} disabled={disabled} aria-label={`Speaker ${id} color`}
                                onChange={event => update(id, { color: event.target.value })} />
                        </label>
                        <button type="button" className="btn-quiet mb-1 p-2" disabled={disabled}
                            aria-label={`Remove speaker ${id}`} onClick={() => remove(id)}><Trash2 size={15} /></button>
                    </div>
                ))}
                <div className="flex flex-wrap gap-2">
                    <button type="button" className="btn-ghost text-xs" disabled={disabled || !available} onClick={add}>
                        <Plus size={14} /> Add speaker
                    </button>
                    {scan && <button type="button" className="btn-ghost text-xs" onClick={check} disabled={disabled || checking || !cues.length}>
                        {checking ? 'Scanning video…' : 'Suggest speakers'}
                    </button>}
                </div>
                {checking && <p role="status" className="text-xs text-muted">Checking visible speakers against the clip audio.</p>}
                {error && <p role="alert" className="text-xs text-danger">{error}</p>}
                {current?.message && <p role="status" className="text-xs text-muted">{current.message}</p>}
                {outcome && !current && <p role="status" className="text-xs text-muted">Caption timing changed. Scan again to see current suggestions.</p>}
                {sides.length > 0 && <div className="space-y-2">
                    {sides.map((side, i) => <label key={side} className="block text-xs">
                        {SIDES[side]} · {current.assignments.filter(item => item.side === side).length} captions
                        <select className="input-field mt-1" value={selected[i]} disabled={disabled}
                            onChange={event => setMapping(previous => ({ ...previous, [side]: event.target.value }))}>
                            <option value="">Add {SIDES[side].toLowerCase()}</option>
                            {rows.map(([id, speaker]) => <option key={id} value={id}>{speaker.name || `Speaker ${id}`}</option>)}
                        </select>
                    </label>)}
                    <button type="button" className="btn-quiet text-xs" disabled={disabled || !mappingValid} onClick={useSuggestions}>Use suggestions</button>
                    {!mappingValid && <p className="text-xs text-muted">Choose a separate speaker for each side. A clip supports up to eight speakers.</p>}
                </div>}
            </div>
        </details>
    );
}
