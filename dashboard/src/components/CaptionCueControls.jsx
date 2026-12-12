import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Redo2, Undo2 } from 'lucide-react';
import { groupCaptionsIntoBlocks } from '../remotion/lib/captions';
import { captionLineBounds, changeCaptionCue, clearRemovedCaptionSpeakers, mergeCaptionLines, splitCaptionLine } from '../lib/captionLines';
import CaptionSpeakerTools from './CaptionSpeakerTools';

export default function CaptionCueControls({ captions, overrides, speakers, speakerScan, onChange, onPreview, maxChars, maxWords, maxDuration, duration, disabled }) {
    const [index, setIndex] = useState(0);
    const [boundary, setBoundary] = useState(null);
    const [history, setHistory] = useState({ past: [], future: [] });
    const blocks = groupCaptionsIntoBlocks(captions, maxChars, maxDuration * 1000, maxWords, overrides);
    if (!blocks.length) return null;
    const selected = Math.min(index, blocks.length - 1);
    const block = blocks[selected];
    const original = block.override;
    const durationMs = Math.round(duration * 1000);
    const { startMs, endMs } = captionLineBounds(blocks, selected, durationMs);
    const editable = !disabled && endMs > startMs;
    const boundaries = block.words.slice(1)
        .filter((word, i) => word.startMs > block.words[i].startMs && word.startMs < endMs);
    const splitAt = boundaries.some((word) => word.startMs === boundary) ? boundary : boundaries[0]?.startMs;
    const nextLine = blocks[selected + 1];
    const selectedState = { overrides, speakers, index: selected };
    const availableCues = speakerScan ? blocks.flatMap((item, i) => {
        if (item.override?.speaker || item.override?.hidden) return [];
        const range = captionLineBounds(blocks, i, durationMs);
        return range.endMs > range.startMs ? [{ ...range, index: i }] : [];
    }) : [];

    function apply(next, selectedIndex = selected, nextSpeakers = speakers) {
        if (disabled || (next === overrides && nextSpeakers === speakers)) return;
        setHistory((previous) => ({ past: [...previous.past.slice(-49), selectedState], future: [] }));
        setIndex(selectedIndex);
        setBoundary(null);
        onChange(next, nextSpeakers);
    }

    function undo() {
        if (disabled || !history.past.length) return;
        const previous = history.past.at(-1);
        setHistory({ past: history.past.slice(0, -1), future: [selectedState, ...history.future] });
        setIndex(previous.index);
        setBoundary(null);
        onChange(previous.overrides, previous.speakers);
    }

    function redo() {
        if (disabled || !history.future.length) return;
        const next = history.future[0];
        setHistory({ past: [...history.past, selectedState], future: history.future.slice(1) });
        setIndex(next.index);
        setBoundary(null);
        onChange(next.overrides, next.speakers);
    }

    function shortcut(event) {
        if (event.target.matches('input, textarea') || !(event.ctrlKey || event.metaKey)) return;
        const key = event.key.toLowerCase();
        if (key === 'z' || key === 'y') {
            event.preventDefault();
            if (key === 'y' || event.shiftKey) redo();
            else undo();
        }
    }

    const update = (changes) => apply(changeCaptionCue(overrides, blocks, selected, durationMs, changes));
    const updateSpeakers = (next) => apply(clearRemovedCaptionSpeakers(overrides, next), selected, next);
    const useSuggestedSpeakers = (next, assignments) => {
        const assigned = assignments.reduce((current, { index: i, speaker }) =>
            changeCaptionCue(current, blocks, i, durationMs, { speaker }), overrides);
        apply(assigned, selected, next);
    };
    const choose = (i) => {
        setIndex(i);
        setBoundary(null);
    };

    return (
        <details className="rounded-input border border-rule px-3 py-2">
            <summary className="cursor-pointer text-sm font-medium">Individual captions</summary>
            <div className="space-y-3 mt-3" onKeyDown={shortcut}>
                <label className="block text-xs">Caption
                    <select value={selected} className="input-field mt-1" onChange={(event) => choose(Number(event.target.value))}>
                        {blocks.map((item, i) => (
                            <option key={`${item.startMs}-${i}`} value={i}>
                                {(item.startMs / 1000).toFixed(2)}s · {item.text.slice(0, 52)}{item.override?.hidden ? ' (hidden)' : ''}
                            </option>
                        ))}
                    </select>
                </label>
                <div className="flex flex-wrap items-center gap-1.5">
                    <button type="button" className="btn-ghost p-2" aria-label="Previous caption" disabled={selected === 0}
                        onClick={() => choose(selected - 1)}><ChevronUp size={15} /></button>
                    <button type="button" className="btn-ghost p-2" aria-label="Next caption" disabled={!nextLine}
                        onClick={() => choose(selected + 1)}><ChevronDown size={15} /></button>
                    {onPreview && <button type="button" className="btn-ghost text-xs" onClick={() => onPreview(block.startMs)}>Preview cue</button>}
                    <button type="button" className="btn-quiet ml-auto p-2" aria-label="Undo caption change" title="Undo caption change"
                        disabled={disabled || !history.past.length} onClick={undo}><Undo2 size={15} /></button>
                    <button type="button" className="btn-quiet p-2" aria-label="Redo caption change" title="Redo caption change"
                        disabled={disabled || !history.future.length} onClick={redo}><Redo2 size={15} /></button>
                </div>
                {Object.keys(speakers).length > 0 && <label className="block text-xs">Speaker
                    <select value={original?.speaker || ''} className="input-field mt-1" disabled={!editable}
                        onChange={event => update({ speaker: event.target.value || null })}>
                        <option value="">Caption style default</option>
                        {Object.entries(speakers).map(([id, speaker]) => (
                            <option key={id} value={id}>{speaker.name || `Speaker ${id}`}</option>
                        ))}
                    </select>
                </label>}
                <CaptionSpeakerTools speakers={speakers} disabled={disabled} onChange={updateSpeakers}
                    scan={speakerScan} cues={availableCues} onUse={useSuggestedSpeakers} />
                {boundaries.length > 0 && <div className="space-y-1.5">
                    <label className="block text-xs">Split before
                        <select className="input-field mt-1" value={splitAt} disabled={!editable}
                            onChange={event => setBoundary(Number(event.target.value))}>
                            {boundaries.map((word) => <option key={word.startMs} value={word.startMs}>
                                {word.text} · {(word.startMs / 1000).toFixed(2)}s
                            </option>)}
                        </select>
                    </label>
                    <button type="button" className="btn-ghost text-xs" disabled={!editable}
                        onClick={() => apply(splitCaptionLine(overrides, blocks, selected, splitAt, durationMs), selected + 1)}>Split line</button>
                </div>}
                <div className="flex flex-wrap gap-2">
                    <button type="button" className="btn-ghost text-xs" disabled={!editable || !nextLine}
                        onClick={() => apply(mergeCaptionLines(overrides, blocks, selected, durationMs))}>Merge with next</button>
                    {original?.group && <button type="button" className="btn-quiet text-xs" disabled={!editable}
                        onClick={() => update({ group: false })}>Reset grouping</button>}
                </div>
                {nextLine && (Boolean(original?.hidden) !== Boolean(nextLine.override?.hidden)
                    || (original?.y ?? null) !== (nextLine.override?.y ?? null)
                    || original?.speaker !== nextLine.override?.speaker) &&
                    <p className="text-xs text-muted">Merging uses the selected line’s speaker, visibility, and position.</p>}
                <div className="flex items-center justify-between gap-2">
                    <label className="inline-flex items-center gap-2 text-xs">
                        <input type="checkbox" className="accent-brass" checked={Boolean(original?.hidden)}
                            disabled={!editable} onChange={(event) => update({ hidden: event.target.checked })} />
                        Hide this caption
                    </label>
                </div>
                <label className="block text-xs">Vertical position {original?.y == null ? '· automatic' : `· ${Math.round(original.y * 100)}%`}
                    <input type="range" min="10" max="90" step="1" className="block w-full accent-brass mt-1"
                        value={Math.round((original?.y ?? 0.75) * 100)} disabled={!editable}
                        onChange={(event) => update({ y: Number(event.target.value) / 100 })} />
                </label>
                {original?.y != null && <button type="button" className="btn-ghost text-xs" disabled={!editable}
                    onClick={() => update({ y: null })}>Reset position</button>}
            </div>
        </details>
    );
}
