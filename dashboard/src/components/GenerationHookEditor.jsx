import React, { useEffect, useState } from 'react';
import { apiJson } from '../lib/api';
import { hookProfile, readHookDesigns } from '../lib/hookDesigns';
import HookDesignControls from './HookDesignControls';

export default function GenerationHookEditor({ accountId, profile, onChange }) {
    const [preview, setPreview] = useState(null);
    const [error, setError] = useState('');
    const saved = readHookDesigns(accountId);
    const { design, font, size, position } = profile;
    useEffect(() => {
        const controller = new AbortController();
        const delay = setTimeout(async () => {
            try {
                const artwork = await apiJson('/api/hook/design-preview', {
                    method: 'POST', signal: controller.signal,
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ width: 1080, text: 'Your opening title', design, font, size }),
                });
                if (!controller.signal.aborted) {
                    setPreview(artwork.opening?.src || null);
                    setError('');
                }
            } catch (e) {
                if (!controller.signal.aborted) setError(e.detail || 'Could not preview this design.');
            }
        }, 250);
        return () => { clearTimeout(delay); controller.abort(); };
    }, [design, font, size]);

    const update = (field, value) => onChange({ ...profile, [field]: value });
    return (
        <div className="w-full grid gap-3 rounded-card border border-rule p-3">
            {saved.length > 0 && (
                <label className="text-xs">Load a saved design
                    <select className="input-field mt-1" value="" onChange={(event) => {
                        const match = saved.find((item) => item.name === event.target.value);
                        if (match) onChange(hookProfile(match));
                    }}>
                        <option value="">Choose a design</option>
                        {saved.map((item) => <option key={item.name} value={item.name}>{item.name}</option>)}
                    </select>
                </label>
            )}
            <div className="grid grid-cols-3 gap-2">
                <label className="text-xs">Font
                    <select value={font || ''} className="input-field mt-1" onChange={(event) => update('font', event.target.value || null)}>
                        <option value="">Default</option><option value="montserrat">Montserrat</option>
                        <option value="anton">Anton</option><option value="serif">Serif</option>
                    </select>
                </label>
                <label className="text-xs">Size
                    <select value={size} className="input-field mt-1" onChange={(event) => update('size', event.target.value)}>
                        <option value="S">Small</option><option value="M">Medium</option><option value="L">Large</option>
                    </select>
                </label>
                <label className="text-xs">Placement
                    <select value={position} className="input-field mt-1" onChange={(event) => update('position', event.target.value)}>
                        <option value="auto">Auto</option><option value="top">Top</option>
                        <option value="center">Center</option><option value="bottom">Bottom</option>
                    </select>
                </label>
            </div>
            <HookDesignControls design={design} onChange={(value) => update('design', value)} />
            {preview && <div className="grid min-h-20 place-items-center rounded-input bg-black px-3 py-2">
                <img src={preview} alt="Opening title artwork preview" className="w-4/5 max-w-xs" />
            </div>}
            {error && <p role="status" className="text-xs text-warn">{error}</p>}
        </div>
    );
}
