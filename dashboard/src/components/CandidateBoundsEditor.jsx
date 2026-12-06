import { useState } from 'react';
import { Loader2 } from 'lucide-react';
import { timecode } from '../lib/highlightPoints';

const precision = seconds => Number(seconds.toFixed(3));

export default function CandidateBoundsEditor({ candidate, offset, duration, playhead, onSave, disabled }) {
    const [start, setStart] = useState(precision(candidate.start + offset));
    const [end, setEnd] = useState(precision(candidate.end + offset));
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState('');
    const availableEnd = precision(duration + offset);
    const startLocal = precision(Number(start) - offset);
    const endLocal = precision(Number(end) - offset);
    const length = endLocal - startLocal;
    const valid = start !== '' && end !== '' && startLocal >= 0 && Number(end) <= availableEnd
        && length >= Math.min(5, duration) - 0.001 && length <= 180.001;
    const changed = startLocal !== precision(candidate.start) || endLocal !== precision(candidate.end);
    const original = candidate.original_bounds;

    async function submit(event) {
        event.preventDefault();
        if (!valid || !changed) return;
        setError('');
        setSaving(true);
        try {
            await onSave(candidate.id, { start: startLocal, end: endLocal, revision: candidate.revision || 0 });
        } catch (err) {
            setError(err.detail || 'Could not update the preview range.');
        } finally {
            setSaving(false);
        }
    }

    function setFromPlayhead(setBoundary) {
        const seconds = playhead();
        if (Number.isFinite(seconds)) setBoundary(precision(seconds + offset));
    }

    return (
        <form onSubmit={submit} className="mt-4 space-y-2 border-t border-rule pt-3" aria-label="Clip boundaries">
            <p className="text-xs text-muted">Adjust the start and end on the recording’s timeline.</p>
            <div className="grid grid-cols-2 gap-2">
                {[[start, setStart, 'Start'], [end, setEnd, 'End']].map(([value, setValue, label]) => (
                    <div key={label} className="min-w-0">
                        <label className="block text-xs text-ink2">{label} (seconds)
                            <input type="number" min={precision(offset)} max={availableEnd} step="0.001"
                                className="input-field mt-1" value={value} disabled={disabled || saving}
                                onChange={event => setValue(event.target.value)} />
                        </label>
                        <button type="button" className="mt-1 text-xs text-brass hover:underline disabled:opacity-50"
                            aria-label={`Use playhead for ${label.toLowerCase()}`} disabled={disabled || saving}
                            onClick={() => setFromPlayhead(setValue)}>Use playhead</button>
                    </div>
                ))}
            </div>
            {valid && <p className="readout">{timecode(Number(start))}–{timecode(Number(end))} · {length.toFixed(1)}s</p>}
            {!valid && <p className="text-xs text-muted">Choose 5–180 seconds within the recording.</p>}
            <div className="flex flex-wrap gap-2">
                <button type="submit" className="btn-primary text-xs" disabled={!valid || !changed || saving || disabled}>
                    {saving && <Loader2 size={13} className="animate-spin" />}
                    {saving ? 'Updating preview…' : 'Apply boundaries'}
                </button>
                {original && (
                    <button type="button" className="btn-quiet text-xs" disabled={saving || disabled}
                        onClick={() => { setStart(precision(original.start + offset)); setEnd(precision(original.end + offset)); }}>
                        Load original range
                    </button>
                )}
            </div>
            {error && <p role="alert" className="text-xs text-danger">{error}</p>}
        </form>
    );
}
