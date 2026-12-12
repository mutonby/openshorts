import { useEffect, useRef, useState } from 'react';
import { FileVideo, Link2, Loader2, Settings2, Upload } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import {
    CLIP_COUNTS, CONTENT_PRESETS, DEFAULTS, FORMATS, LENGTHS, campaignDefaults, generationSettings, problem,
} from '../lib/autoClips';
import { BASIC_RESOLUTION_PRESETS, RESOLUTION_LABELS } from '../lib/exportResolution';
import CampaignEditor from './CampaignEditor';
import MediaInput from './MediaInput';
import SegmentedControl from './ui/SegmentedControl';
import { plainError } from '../lib/errors';

const SAVED = 'kz_quick_form';
const MODES = [
    { value: 'quick', label: 'Quick' },
    { value: 'campaign', label: 'Campaign' },
    { value: 'advanced', label: 'Advanced' },
];

function savedForm() {
    try {
        const saved = JSON.parse(localStorage.getItem(SAVED)) || {};
        // Rights belong to one source: they are asked every time.
        const form = Object.fromEntries(Object.keys(DEFAULTS).filter((key) => typeof saved[key] === typeof DEFAULTS[key]
            || (['count', 'length'].includes(key) && saved[key] === 'custom')).map((key) => [key, saved[key]]));
        const merged = { ...DEFAULTS, ...form, rights: '', campaignId: '' };
        return problem({ ...merged, brief: merged.brief || 'x' }) || !CONTENT_PRESETS.some(({ id }) => id === merged.content)
            || !FORMATS.some(({ value }) => value === merged.format) ? DEFAULTS : merged;
    } catch { return DEFAULTS; }
}

function Field({ label, children }) {
    return (
        <div role="group" aria-label={label}>
            <p className="eyebrow mb-1.5">{label}</p>
            {children}
        </div>
    );
}

// Which of a campaign's files are test files (sample, placeholder, or uploaded
// as a test): a real campaign may not use them; a test run may.
function testFilesOf(campaign, library) {
    if (!campaign?.settings || !library?.files) return [];
    return ['watermark', 'ending'].filter((kind) => {
        const id = campaign.settings[kind]?.asset_id;
        return id && library.files.some((file) => file.id === id && file.test);
    });
}

export default function CreateClips({ onProcess, isProcessing }) {
    const [config, setConfig] = useState(null);
    const [mode, setMode] = useState('quick');
    const [form, setForm] = useState(savedForm);
    const [url, setUrl] = useState('');
    const [file, setFile] = useState(null);
    const [acknowledged, setAcknowledged] = useState(false);
    const [library, setLibrary] = useState(null);
    const [libraryError, setLibraryError] = useState('');
    const [editing, setEditing] = useState(null);
    const picker = useRef(null);
    const set = (change) => setForm((current) => ({ ...current, ...change }));

    useEffect(() => {
        fetch(getApiUrl('/api/config')).then((r) => (r.ok ? r.json() : null)).then((value) => {
            setConfig(value || {});
            // A link pasted before the app opened goes to whichever form is shown.
            if (value?.autoClips) {
                const pending = localStorage.getItem('os_pending_url');
                if (pending) { localStorage.removeItem('os_pending_url'); setUrl(pending); }
            }
        }).catch((error) => {
            // Without the server's settings the full form is shown.
            console.error('Reading /api/config failed', error);
            setConfig({});
        });
    }, []);

    const loadLibrary = () => apiJson('/api/local/clip-campaigns')
        .then((value) => {
            // Lists the screen walks over are lists, whatever came back.
            const list = (key) => (Array.isArray(value?.[key]) ? value[key] : []);
            const loaded = { ...(value || {}), saved: list('saved'), templates: list('templates'), files: list('files'), positions: list('positions') };
            setLibrary(loaded); setLibraryError(''); return loaded;
        })
        .catch((error) => {
            console.error('Loading the campaign library failed', error);
            setLibraryError(plainError(error, 'Campaigns could not be loaded.'));
            return null;
        });
    const simple = config?.autoClips === true;
    useEffect(() => { if (simple) loadLibrary(); }, [simple]);

    if (!config) return <div className="card p-6 flex justify-center"><Loader2 size={20} className="animate-spin text-brass" /></div>;
    // A cloud edition, or an API that was not restarted since the update.
    if (!simple) return <MediaInput onProcess={onProcess} isProcessing={isProcessing} />;

    const campaigns = library ? [...library.saved, ...library.templates] : [];
    const campaign = mode === 'campaign' ? campaigns.find(({ id }) => id === form.campaignId) || null : null;
    const preset = CONTENT_PRESETS.find(({ id }) => id === form.content) || CONTENT_PRESETS[0];
    const qualities = (config.exportResolutions || BASIC_RESOLUTION_PRESETS).filter((value) => value !== 'source');
    const missing = campaign?.missing || [];
    const testFiles = testFilesOf(campaign, library);
    const testRun = Boolean(campaign?.settings?.test_run);
    const wrong = problem(form) || (mode === 'campaign' && !campaign ? 'Choose a campaign.' : '')
        || (missing.length ? `Add the campaign's ${missing.join(' and ')} first.` : '')
        || (testFiles.length && !testRun ? `This campaign uses a test ${testFiles.join(' and ')}. Upload the sponsor's files, or mark it as a test run.` : '');
    const hasSource = file || /^https?:\/\/\S+$/i.test(url.trim());

    const chooseCampaign = (id, list = campaigns) => {
        const next = list.find((item) => item.id === id);
        set(next ? campaignDefaults(next) : { campaignId: '' });
    };

    const submit = (event) => {
        event.preventDefault();
        if (wrong || !hasSource || !acknowledged || isProcessing) return;
        try { localStorage.setItem(SAVED, JSON.stringify(form)); } catch { /* ignore */ }
        onProcess({
            ...(file ? { type: 'file', payload: file } : { type: 'url', payload: url.trim() }),
            acknowledged: true, ...generationSettings(form, campaign),
        });
    };

    return (
        <div className="space-y-3">
            <SegmentedControl options={MODES} value={mode} onChange={setMode} columns={3} size="sm" label="Form" />
            {mode === 'advanced' ? <MediaInput onProcess={onProcess} isProcessing={isProcessing} automatic /> : (
                <form onSubmit={submit} className="card p-4 sm:p-6 animate-fade text-left space-y-5" data-tutorial="source-tabs">
                    <div data-tutorial="drop-zone" onDragOver={(e) => e.preventDefault()}
                        onDrop={(e) => { e.preventDefault(); if (e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0]); }}>
                        {file ? (
                            <div className="flex items-center gap-2 rounded-input border border-brass px-3 py-2.5 text-sm min-w-0">
                                <FileVideo size={16} className="text-brass shrink-0" />
                                <span className="truncate flex-1 text-ink">{file.name}</span>
                                <button type="button" className="text-xs text-muted hover:text-brass" onClick={() => setFile(null)}>remove</button>
                            </div>
                        ) : (
                            <div className="flex flex-col sm:flex-row gap-2">
                                {config.youtubeUrlEnabled !== false && (
                                    <label className="relative flex-1">
                                        <span className="sr-only">Video link</span>
                                        <Link2 size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" aria-hidden="true" />
                                        <input type="url" className="input-field pl-9" placeholder="Paste a video link" value={url}
                                            onChange={(e) => setUrl(e.target.value)} />
                                    </label>
                                )}
                                <button type="button" className="btn-ghost px-4 py-2.5 shrink-0" onClick={() => picker.current?.click()}>
                                    <Upload size={15} /> Upload a video
                                </button>
                            </div>
                        )}
                        <input ref={picker} type="file" accept="video/*,.mkv" className="hidden" aria-label="Video file"
                            onChange={(e) => { if (e.target.files?.[0]) setFile(e.target.files[0]); e.target.value = ''; }} />
                    </div>

                    {mode === 'campaign' && (
                        <Field label="Campaign">
                            {libraryError && <p className="text-xs text-danger mb-2" role="alert">{libraryError}</p>}
                            <div className="flex gap-2">
                                <select className="input-field flex-1" aria-label="Campaign" value={campaign?.id || ''}
                                    onChange={(e) => chooseCampaign(e.target.value)}>
                                    <option value="">Choose a campaign</option>
                                    {library?.saved.map((item) => (
                                        <option key={item.id} value={item.id}>
                                            {item.name}{item.settings?.test_run ? ' (test run)' : testFilesOf(item, library).length ? ' (test files)' : ''}
                                        </option>
                                    ))}
                                    {library?.templates.length > 0 && (
                                        <optgroup label="Templates">
                                            {library.templates.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
                                        </optgroup>
                                    )}
                                </select>
                                <button type="button" className="btn-ghost px-3 shrink-0" disabled={!library}
                                    onClick={() => setEditing(campaign || { settings: null })}>
                                    <Settings2 size={15} /> {campaign ? 'Edit' : 'New'}
                                </button>
                            </div>
                            {campaign && (
                                <div className="mt-2 text-xs text-muted leading-relaxed">
                                    {campaign.settings.description && <p>{campaign.settings.description}</p>}
                                    {testRun && (
                                        <p className="text-danger mt-1">
                                            Test run: every export is marked as a test and is not for posting.
                                        </p>
                                    )}
                                    {!testRun && testFiles.length > 0 && (
                                        <p className="text-warn mt-1">
                                            This campaign uses a test {testFiles.join(' and ')}, not the sponsor's.{' '}
                                            <button type="button" className="underline underline-offset-2" onClick={() => setEditing(campaign)}>Replace or mark as a test run</button>
                                        </p>
                                    )}
                                    {missing.length > 0 && (
                                        <p className="text-warn mt-1">
                                            This campaign still needs its official {missing.join(' and ')}.{' '}
                                            <button type="button" className="underline underline-offset-2" onClick={() => setEditing(campaign)}>Add {missing.length > 1 ? 'them' : 'it'}</button>
                                        </p>
                                    )}
                                </div>
                            )}
                        </Field>
                    )}

                    <Field label="How many clips">
                        <SegmentedControl size="sm" columns={5} label="How many clips" value={form.count} onChange={(count) => set({ count })}
                            options={[...CLIP_COUNTS.map((value) => ({ value, label: String(value) })), { value: 'custom', label: 'Custom' }]} />
                        {form.count === 'custom' && (
                            <input type="number" min="1" max="60" className="input-field mt-2" aria-label="Number of clips" placeholder="Number of clips"
                                value={form.customCount} onChange={(e) => set({ customCount: e.target.value })} />
                        )}
                    </Field>

                    <Field label="Length of each clip">
                        <SegmentedControl size="sm" columns={5} label="Length of each clip" value={form.length} onChange={(length) => set({ length })}
                            options={[...LENGTHS.map(([min, max], value) => ({ value, label: `${min}–${max}s` })), { value: 'custom', label: 'Custom' }]} />
                        {form.length === 'custom' && (
                            <div className="grid grid-cols-2 gap-2 mt-2">
                                <input type="number" min="5" max="595" className="input-field" aria-label="Shortest clip in seconds" placeholder="Shortest (s)"
                                    value={form.minSeconds} onChange={(e) => set({ minSeconds: e.target.value })} />
                                <input type="number" min="10" max="600" className="input-field" aria-label="Longest clip in seconds" placeholder="Longest (s)"
                                    value={form.maxSeconds} onChange={(e) => set({ maxSeconds: e.target.value })} />
                            </div>
                        )}
                        {campaign?.settings.ending && <p className="text-xs text-muted mt-1.5">The campaign ending is added after this.</p>}
                    </Field>

                    <Field label="What to look for">
                        <select className="input-field" aria-label="What to look for" value={form.content} onChange={(e) => set({ content: e.target.value })}>
                            {CONTENT_PRESETS.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                        </select>
                        <p className="text-xs text-muted mt-1.5">{preset.hint}</p>
                        {form.content === 'custom' && (
                            <textarea className="input-field mt-2" rows={2} maxLength={500} aria-label="Moments you want"
                                placeholder="For example: every time the car flips over" value={form.brief} onChange={(e) => set({ brief: e.target.value })} />
                        )}
                    </Field>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
                        <div data-tutorial="output-format">
                            <Field label="Shape">
                                <SegmentedControl size="sm" columns={3} label="Shape" options={FORMATS} value={form.format} onChange={(format) => set({ format })} />
                            </Field>
                        </div>
                        <Field label="Quality">
                            <SegmentedControl size="sm" columns={Math.min(qualities.length, 4)} label="Quality" value={form.quality} onChange={(quality) => set({ quality })}
                                options={qualities.map((value) => ({ value, label: RESOLUTION_LABELS[value] || value }))} />
                        </Field>
                    </div>

                    <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm text-ink2">
                        <label className="flex items-center gap-2 cursor-pointer">
                            <input type="checkbox" className="accent-brass w-4 h-4" checked={form.captions} onChange={(e) => set({ captions: e.target.checked })} />
                            Captions
                        </label>
                        <label className="flex items-center gap-2 cursor-pointer">
                            <input type="checkbox" className="accent-brass w-4 h-4" checked={form.titles} onChange={(e) => set({ titles: e.target.checked })} />
                            Opening title
                        </label>
                    </div>

                    <div className="space-y-2.5 border-t border-rule pt-4">
                        <label className="block text-xs text-muted">
                            Whose footage is this?
                            <select className="input-field mt-1.5" value={form.rights} onChange={(e) => set({ rights: e.target.value })}>
                                <option value="">Choose one</option>
                                {Object.entries(library?.rights || {}).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                            </select>
                        </label>
                        {(form.rights === 'unknown') && (
                            <p className="text-xs text-warn">A public video is not free to reuse. Get permission before you post or monetise these clips.</p>
                        )}
                        <label className="flex items-start gap-2.5 text-xs text-muted cursor-pointer select-none">
                            <input type="checkbox" className="mt-0.5 w-4 h-4 shrink-0 accent-brass" checked={acknowledged} onChange={(e) => setAcknowledged(e.target.checked)} />
                            <span>I own this video or have permission to use it, and I am responsible for what I post.</span>
                        </label>
                    </div>

                    <div>
                        <button type="submit" data-tutorial="generate" className="w-full btn-primary" disabled={isProcessing || !hasSource || !acknowledged || !!wrong}>
                            {isProcessing ? <><Loader2 size={16} className="animate-spin" /> Working…</> : 'Generate clips'}
                        </button>
                        {wrong && <p className="text-xs text-warn mt-2 text-center" role="status">{wrong}</p>}
                    </div>
                </form>
            )}
            {editing && library && (
                <CampaignEditor campaign={editing} library={library} onClose={() => setEditing(null)} onFiles={loadLibrary}
                    onSaved={async (saved) => {
                        const fresh = await loadLibrary();
                        setEditing(null);
                        chooseCampaign(saved?.id || '', fresh ? [...fresh.saved, ...fresh.templates] : undefined);
                    }} />
            )}
        </div>
    );
}
