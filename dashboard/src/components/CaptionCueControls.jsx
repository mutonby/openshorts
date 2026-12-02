import React, { useState } from 'react';
import { groupCaptionsIntoBlocks } from '../remotion/lib/captions';

export default function CaptionCueControls({ captions, overrides, onChange, onPreview, maxChars, maxWords, maxDuration, duration }) {
    const [index, setIndex] = useState(0);
    const blocks = groupCaptionsIntoBlocks(captions, maxChars, maxDuration * 1000, maxWords, overrides);
    if (!blocks.length) return null;
    const selected = Math.min(index, blocks.length - 1);
    const block = blocks[selected];
    const original = block.override;
    const startMs = original?.startMs ?? block.startMs;
    const endMs = original?.endMs ?? Math.min(block.endMs, blocks[selected + 1]?.startMs ?? Math.round(duration * 1000));
    const editable = endMs > startMs;

    const update = (changes) => {
        const next = { startMs, endMs, hidden: false, y: null, ...original, ...changes };
        const rest = overrides.filter((item) => item.startMs !== startMs);
        if (next.hidden || next.y !== null) rest.push(next);
        rest.sort((a, b) => a.startMs - b.startMs);
        onChange(rest);
    };

    return (
        <details className="rounded-input border border-rule px-3 py-2">
            <summary className="cursor-pointer text-sm font-medium">Individual captions</summary>
            <div className="space-y-3 mt-3">
                <label className="block text-xs">Caption
                    <select value={selected} className="input-field mt-1" onChange={(event) => setIndex(Number(event.target.value))}>
                        {blocks.map((item, i) => (
                            <option key={`${item.startMs}-${i}`} value={i}>
                                {(item.startMs / 1000).toFixed(2)}s · {item.text.slice(0, 52)}{item.override?.hidden ? ' (hidden)' : ''}
                            </option>
                        ))}
                    </select>
                </label>
                <div className="flex items-center justify-between gap-2">
                    <label className="inline-flex items-center gap-2 text-xs">
                        <input type="checkbox" className="accent-brass" checked={Boolean(original?.hidden)}
                            disabled={!editable} onChange={(event) => update({ hidden: event.target.checked })} />
                        Hide this caption
                    </label>
                    {onPreview && <button type="button" className="btn-ghost text-xs" onClick={() => onPreview(block.startMs)}>Preview cue</button>}
                </div>
                <label className="block text-xs">Vertical position {original?.y == null ? '· automatic' : `· ${Math.round(original.y * 100)}%`}
                    <input type="range" min="10" max="90" step="1" className="block w-full accent-brass mt-1"
                        value={Math.round((original?.y ?? 0.75) * 100)} disabled={!editable}
                        onChange={(event) => update({ y: Number(event.target.value) / 100 })} />
                </label>
                {original?.y != null && <button type="button" className="btn-ghost text-xs" onClick={() => update({ y: null })}>Reset position</button>}
            </div>
        </details>
    );
}
