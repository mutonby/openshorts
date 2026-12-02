import React from 'react';

export default function HookDesignControls({ design, onChange }) {
    const update = (field, value) => onChange({ ...design, [field]: value });
    return (
        <div className="grid grid-cols-2 gap-3" aria-label="Custom hook design">
            <label className="text-xs text-ink2">Background shape
                <select className="input-field mt-1" value={design.shape} onChange={(event) => update('shape', event.target.value)}>
                    <option value="pill">Box per line</option>
                    <option value="box">One box</option>
                    <option value="none">Text only</option>
                </select>
            </label>
            <label className="text-xs text-ink2">Letter case
                <select className="input-field mt-1" value={design.text_case} onChange={(event) => update('text_case', event.target.value)}>
                    <option value="as_written">As written</option>
                    <option value="uppercase">Uppercase</option>
                </select>
            </label>
            {[
                ['text_color', 'Text color'], ['outline_color', 'Outline color'],
                ...(design.shape === 'none' ? [] : [['background_color', 'Background color']]),
            ].map(([field, label]) => (
                <label key={field} className="flex items-center justify-between gap-2 text-xs text-ink2">
                    {label}
                    <input type="color" value={design[field]} onChange={(event) => update(field, event.target.value)}
                        className="h-8 w-10 cursor-pointer rounded-input bg-transparent" />
                </label>
            ))}
            <label className="flex flex-col gap-1 text-xs text-ink2">Outline width
                <input type="range" min="0" max="20" value={design.outline_width}
                    onChange={(event) => update('outline_width', Number(event.target.value))} />
            </label>
            {design.shape !== 'none' && (
                <label className="flex flex-col gap-1 text-xs text-ink2">Corner radius
                    <input type="range" min="0" max="120" value={design.corner_radius}
                        onChange={(event) => update('corner_radius', Number(event.target.value))} />
                </label>
            )}
        </div>
    );
}
