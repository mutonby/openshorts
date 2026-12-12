import React, { useEffect, useRef, useState } from 'react';
import { getApiUrl } from '../config';
import { apiFetch, apiJson } from '../lib/api';
import { plainError } from '../lib/errors';

const LIBRARY = '/api/local/layout-presets';
const JSON_HEADERS = { 'Content-Type': 'application/json' };
const bounded = (value, min, max) => Math.min(max, Math.max(min, value));
const percent = (value) => `${value * 100}%`;
const names = { top: 'Top', bottom: 'Bottom' };

function resize(region, patch) {
    const value = { ...region, ...patch };
    const x = bounded(value.x, 0, patch.x == null ? 0.96 : 1 - region.width);
    const y = bounded(value.y, 0, patch.y == null ? 0.96 : 1 - region.height);
    return { x, y, width: bounded(value.width, 0.04, 1 - x), height: bounded(value.height, 0.04, 1 - y) };
}

function overlap(a, b) {
    return Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x) > 0.001
        && Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y) > 0.001;
}

export default function LayoutPresetEditor({ jobId, clipIndex, data, layout, onChange, disabled }) {
    const [library, setLibrary] = useState(null);
    const [selected, setSelected] = useState('');
    const [name, setName] = useState('');
    const [message, setMessage] = useState('');
    const [error, setError] = useState('');
    const [busy, setBusy] = useState(false);
    const [scene, setScene] = useState(null);
    const [panel, setPanel] = useState('top');
    const [preview, setPreview] = useState(null);
    const [guides, setGuides] = useState(false);
    const sourceBox = useRef(null);
    const drag = useRef(null);

    useEffect(() => {
        const request = new AbortController();
        apiJson(LIBRARY, { signal: request.signal }).then(setLibrary).catch((err) => {
            if (!request.signal.aborted) setError(err.detail || 'Could not load the layout presets.');
        });
        return () => request.abort();
    }, []);

    const samples = data.scenes.filter((entry) => entry.thumbnail_url);
    const sample = samples.find((entry) => entry.index === scene) || samples[0];
    const sampleIndex = sample?.index;
    useEffect(() => {
        if (!layout || sampleIndex == null) return undefined;
        const request = new AbortController();
        let url;
        const timer = setTimeout(async () => {
            try {
                const response = await apiFetch(`/api/clip/${jobId}/${clipIndex}/layout-preview`, {
                    method: 'POST', headers: JSON_HEADERS, signal: request.signal,
                    body: JSON.stringify({ scene: sampleIndex, panel_layout: layout }),
                });
                if (!response.ok) {
                    const detail = (await response.json().catch(() => ({}))).detail;
                    throw new Error(typeof detail === 'string' ? detail : 'Could not render the layout preview.');
                }
                const image = await response.blob();
                if (request.signal.aborted) return;
                url = URL.createObjectURL(image);
                const captionY = Number.parseFloat(response.headers.get('X-OpenShorts-Caption-Y'));
                setPreview({ url, captionY, layout, sampleIndex });
            } catch (err) {
                if (!request.signal.aborted) setPreview({ error: plainError(err, 'The preview failed.'), layout, sampleIndex });
            }
        }, 240);
        return () => {
            clearTimeout(timer);
            request.abort();
            if (url) URL.revokeObjectURL(url);
        };
    }, [jobId, clipIndex, layout, sampleIndex]);

    const activePreview = preview?.layout === layout && preview?.sampleIndex === sampleIndex ? preview : null;
    const saved = library?.saved.find((preset) => preset.id === selected);
    const current = layout?.[panel];
    const guide = data.output_format === 'vertical' ? library?.guide : null;

    function selectPreset(id) {
        const preset = [...library.built_in, ...library.saved].find((entry) => entry.id === id);
        setSelected(id);
        setMessage('');
        if (preset) onChange(preset.layout);
    }

    async function savePreset() {
        setBusy(true);
        setError('');
        setMessage('');
        try {
            const preset = await apiJson(LIBRARY, { method: 'POST', headers: JSON_HEADERS,
                body: JSON.stringify({ name: name.trim(), layout }) });
            setLibrary((currentLibrary) => ({ ...currentLibrary, saved: [preset, ...currentLibrary.saved] }));
            setSelected(preset.id);
            setName('');
            setMessage('Preset saved.');
        } catch (err) {
            setError(err.detail || 'Could not save the preset.');
        } finally {
            setBusy(false);
        }
    }

    async function removePreset() {
        setBusy(true);
        setError('');
        setMessage('');
        try {
            const response = await apiFetch(`${LIBRARY}/${saved.id}`, { method: 'DELETE' });
            if (!response.ok) throw new Error('Could not remove the preset.');
            setLibrary((currentLibrary) => ({ ...currentLibrary,
                saved: currentLibrary.saved.filter((preset) => preset.id !== saved.id) }));
            setSelected('');
            setMessage('Preset removed from the library.');
        } catch (err) {
            setError(plainError(err, 'Could not save the layout.'));
        } finally {
            setBusy(false);
        }
    }

    function updateRegion(which, base, patch) {
        onChange({ ...layout, [which]: resize(base, patch) });
    }

    function startDrag(event, which, sizing = false) {
        if (disabled || event.button !== 0) return;
        event.stopPropagation();
        event.preventDefault();
        setPanel(which);
        sourceBox.current.setPointerCapture(event.pointerId);
        const bounds = sourceBox.current.getBoundingClientRect();
        drag.current = { which, sizing, region: layout[which], pointer: event.pointerId,
            x: event.clientX, y: event.clientY, width: bounds.width, height: bounds.height };
    }

    function moveDrag(event) {
        const active = drag.current;
        if (!active || active.pointer !== event.pointerId) return;
        const dx = (event.clientX - active.x) / active.width;
        const dy = (event.clientY - active.y) / active.height;
        const { region } = active;
        updateRegion(active.which, region, active.sizing
            ? { width: region.width + dx, height: region.height + dy }
            : { x: region.x + dx, y: region.y + dy });
    }

    function endDrag(event) {
        if (drag.current?.pointer === event.pointerId) drag.current = null;
    }

    return (
        <fieldset disabled={disabled || busy} className="space-y-4">
            <div className="flex flex-wrap items-end gap-2">
                <label className="min-w-44 flex-1 text-sm text-ink2">
                    Layout preset
                    <select className="input-field mt-1" value={selected}
                        disabled={!library} onChange={(event) => selectPreset(event.target.value)}>
                        <option value="">{layout ? 'Current layout' : 'Choose a preset'}</option>
                        <optgroup label="Starter layouts">
                            {library?.built_in.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
                        </optgroup>
                        {library?.saved.length > 0 && <optgroup label="Saved layouts">
                            {library.saved.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
                        </optgroup>}
                    </select>
                </label>
                {saved && <button type="button" className="btn-quiet text-sm" onClick={removePreset}>Remove saved preset</button>}
            </div>
            {error && <p role="alert" className="text-sm text-warn">{error}</p>}
            {message && <p role="status" className="text-xs text-muted">{message}</p>}

            {layout && (
                <>
                    <div className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(140px,34%)]">
                        <div className="space-y-2 min-w-0">
                            {samples.length > 1 && <label className="block text-sm text-ink2">
                                Preview scene
                                <select className="input-field mt-1" value={sampleIndex}
                                    onChange={(event) => setScene(Number(event.target.value))}>
                                    {samples.map((entry) => <option key={entry.index} value={entry.index}>Scene {entry.index + 1}</option>)}
                                </select>
                            </label>}
                            {sample ? (
                                <div ref={sourceBox} onPointerMove={moveDrag} onPointerUp={endDrag}
                                    onPointerCancel={endDrag} onLostPointerCapture={endDrag}
                                    className="relative overflow-hidden m-auto select-none rounded-input border border-rule bg-black"
                                    style={{ aspectRatio: `${data.source_width}/${data.source_height}`,
                                        maxWidth: data.source_width < data.source_height ? 280 : undefined }}>
                                    <img src={getApiUrl(sample.thumbnail_url)} alt="Source frame" draggable={false}
                                        className="absolute inset-0 h-full w-full pointer-events-none" />
                                    {Object.keys(names).map((which) => {
                                        const region = layout[which];
                                        return <div key={which} onPointerDown={(event) => startDrag(event, which)}
                                            className={`absolute touch-none cursor-move border-2 ${which === panel ? 'z-10 border-brass' : 'border-white/75'}`}
                                            style={{ left: percent(region.x), top: percent(region.y), width: percent(region.width), height: percent(region.height) }}>
                                            <span className="absolute left-0 top-0 bg-black/80 px-1 text-[10px] text-white">
                                                {names[which]}
                                            </span>
                                            <span onPointerDown={(event) => startDrag(event, which, true)}
                                                className="absolute bottom-0 right-0 h-4 w-4 cursor-nwse-resize bg-brass" />
                                        </div>;
                                    })}
                                </div>
                            ) : <p className="text-sm text-muted">Source preview is unavailable.</p>}
                            <p className="text-xs text-muted">Drag either region to move it. Drag its lower-right handle to resize.</p>
                            {!layout.mask_top_in_bottom && overlap(layout.top, layout.bottom) && (
                                <p className="text-xs text-warn" role="status">The source regions overlap. Shared parts of the picture appear twice.</p>
                            )}
                        </div>

                        <div className="space-y-2 mx-auto w-full max-w-52 sm:max-w-none">
                            <p className="eyebrow">Export preview</p>
                            <div className="relative overflow-hidden rounded-input border border-rule bg-black"
                                style={{ aspectRatio: data.output_format === 'square' ? 1 : 9 / 16 }}>
                                {activePreview?.url ? <img src={activePreview.url} alt="Composed export preview"
                                    className="absolute inset-0 w-full h-full object-contain" /> : (
                                    <p className="absolute inset-0 grid place-content-center px-3 text-center text-xs text-zinc-300" role="status">
                                        {activePreview?.error || (sample ? 'Rendering preview…' : 'Preview unavailable')}
                                    </p>
                                )}
                                {guides && activePreview?.url && (
                                    <>
                                        {guide && <div aria-label="Portrait safe area" role="img"
                                            className="absolute border border-dashed border-brass bg-black/10 pointer-events-none"
                                            style={Object.fromEntries(Object.entries(guide).map(([key, value]) => [key, percent(value)]))} />}
                                        {Number.isFinite(activePreview.captionY) && (
                                            <div aria-label="Automatic caption position" role="img"
                                                className="absolute left-2 right-2 border-t border-dashed border-white pointer-events-none"
                                                style={{ top: percent(activePreview.captionY) }} />
                                        )}
                                    </>
                                )}
                            </div>
                            <label className="flex gap-2 text-xs text-ink2">
                                <input type="checkbox" checked={guides} className="accent-brass"
                                    onChange={(event) => setGuides(event.target.checked)} />
                                {guide ? 'Safe area and caption guides' : 'Caption guide'}
                            </label>
                            {guide && <label className="flex gap-2 text-xs text-ink2">
                                <input type="checkbox" checked={Boolean(layout.safe_area)} className="accent-brass"
                                    onChange={(event) => onChange({ ...layout, safe_area: event.target.checked })} />
                                Keep panels inside safe area
                            </label>}
                        </div>
                    </div>
                    <label className="flex gap-2 text-xs text-ink2">
                        <input type="checkbox" checked={Boolean(layout.mask_top_in_bottom)} className="accent-brass"
                            onChange={(event) => onChange({ ...layout, mask_top_in_bottom: event.target.checked })} />
                        Cover the top region in the bottom panel
                    </label>

                    <div className="grid gap-4 sm:grid-cols-2">
                        <div className="space-y-2">
                            <div className="flex items-center gap-2" role="group" aria-label="Panel to adjust">
                                {Object.keys(names).map((which) => <button key={which} type="button"
                                    className={which === panel ? 'btn-ghost py-2 px-4 text-xs border-brass' : 'btn-quiet text-xs'}
                                    onClick={() => setPanel(which)} aria-pressed={which === panel}>{names[which]} region</button>)}
                            </div>
                            <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                                {[['x', 'Left'], ['y', 'Top'], ['width', 'Width'], ['height', 'Height']].map(([key, label]) => (
                                    <label key={key} className="text-xs text-muted">{label} · {Math.round(current[key] * 100)}%
                                        <input aria-label={`${names[panel]} region ${label.toLowerCase()}`} type="range"
                                            className="block w-full accent-brass" min={key.length === 1 ? 0 : 4} max={100}
                                            value={Math.round(current[key] * 100)} onChange={(event) =>
                                                updateRegion(panel, current, { [key]: Number(event.target.value) / 100 })} />
                                    </label>
                                ))}
                            </div>
                        </div>
                        <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                            {[['top_share', 'Top panel height', 25, 72], ['gap', 'Panel gap', 0, 10], ['padding', 'Outer padding', 0, 8]]
                                .map(([key, label, min, max]) => <label key={key} className="text-xs text-muted">
                                    {label} · {Math.round(layout[key] * 100)}%
                                    <input aria-label={label} type="range" className="block w-full accent-brass"
                                        min={min} max={max} value={Math.round(layout[key] * 100)} onChange={(event) =>
                                            onChange({ ...layout, [key]: Number(event.target.value) / 100 })} />
                                </label>)}
                            <label className="text-xs text-muted">Background color
                                <input type="color" className="block h-7 w-full cursor-pointer rounded-input"
                                    value={layout.background} onChange={(event) => onChange({ ...layout, background: event.target.value })} />
                            </label>
                        </div>
                    </div>

                    <div className="flex flex-wrap items-end gap-2">
                        <label className="min-w-44 flex-1 text-sm text-ink2">Save for other clips
                            <input className="input-field mt-1" value={name} maxLength={48} placeholder="Preset name"
                                onChange={(event) => setName(event.target.value)} />
                        </label>
                        <button type="button" className="btn-ghost py-2 px-4 text-sm" disabled={!library || !name.trim()}
                            onClick={savePreset}>Save preset</button>
                    </div>
                </>
            )}
        </fieldset>
    );
}
