import { useState } from 'react';
import { Loader2, Upload } from 'lucide-react';
import { apiJson } from '../lib/api';
import { CONTENT_PRESETS, FORMATS } from '../lib/autoClips';
import { getApiUrl } from '../config';
import Modal from './ui/Modal';

const BLANK = {
    description: '', content_type: 'gaming', output_format: 'vertical', min_seconds: 15, max_seconds: 30, watermark: null, ending: null,
    burn_captions: true, require_audio: true, required_text: [], hashtags: [], disclosure: '#ad',
    platforms: ['tiktok', 'instagram', 'facebook', 'youtube'], footage_rule: '', manual_checks: [], test_run: false,
};
const PLATFORMS = [['tiktok', 'TikTok'], ['instagram', 'Instagram Reels'], ['youtube', 'YouTube Shorts'], ['facebook', 'Facebook Reels']];
const FILE_URL = (id) => getApiUrl(`/api/local/clip-campaigns/files/${id}`);
const lines = (text) => text.split('\n').map((line) => line.trim()).filter(Boolean);

function Asset({ kind, label, hint, accept, value, files, onPick, onUploaded, testRun, children }) {
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [testFile, setTestFile] = useState(false);
    const chosen = files.find(({ id }) => id === value?.asset_id);

    const upload = async (file) => {
        if (!file) return;
        setBusy(true);
        setError('');
        try {
            const body = new FormData();
            body.append('file', file);
            const record = await apiJson(`/api/local/clip-campaigns/files/${kind}${testFile ? '?test=true' : ''}`, { method: 'POST', body });
            // The box speaks of the *next* file only: the sponsor's real file
            // uploaded after a test one must not be stored as a test file too.
            setTestFile(false);
            await onUploaded();
            onPick(record.id);
        } catch (e) {
            console.error(`Campaign ${kind} upload failed`, e);
            setError(e.detail || 'This file could not be added.');
        } finally { setBusy(false); }
    };

    return (
        <div className="rounded-input border border-rule p-3 space-y-2.5">
            <label className="flex items-center gap-2 text-sm text-ink cursor-pointer">
                <input type="checkbox" className="accent-brass w-4 h-4" checked={!!value} onChange={(e) => onPick(e.target.checked ? null : undefined)} />
                {label}
            </label>
            {value && (
                <>
                    <p className="text-xs text-muted">{hint}</p>
                    <div className="flex gap-2">
                        <select className="input-field flex-1" aria-label={`${label} file`} value={chosen?.id || ''} onChange={(e) => onPick(e.target.value || null)}>
                            <option value="">No file yet</option>
                            {files.filter((item) => item.kind === kind).map((item) => <option key={item.id} value={item.id}>{item.name}{item.test ? ' (test file)' : ''}</option>)}
                        </select>
                        <label className={`btn-ghost px-3 shrink-0 cursor-pointer ${busy ? 'opacity-60 pointer-events-none' : ''}`}>
                            {busy ? <Loader2 size={15} className="animate-spin" /> : <Upload size={15} />} Upload
                            <input type="file" accept={accept} className="sr-only" disabled={busy}
                                onChange={(e) => { upload(e.target.files?.[0]); e.target.value = ''; }} />
                        </label>
                    </div>
                    <label className="flex items-center gap-2 text-xs text-muted cursor-pointer">
                        <input type="checkbox" className="accent-brass w-3.5 h-3.5" checked={testFile} onChange={(e) => setTestFile(e.target.checked)} />
                        The next file I upload is a test file, not the sponsor's
                    </label>
                    {error && <p className="text-xs text-danger" role="alert">{error}</p>}
                    {chosen?.test && (
                        <p className="text-xs text-danger" role="alert">
                            Test file. {testRun ? 'Clips made with it are marked not for posting.' : 'A real campaign will not start with it: upload the official file, or mark this campaign as a test run.'}
                        </p>
                    )}
                    {chosen && kind === 'watermark' && (
                        <>
                            <img src={FILE_URL(chosen.id)} alt="Watermark preview" className="max-h-16 rounded bg-paper3 p-2" />
                            {chosen.transparent === false && <p className="text-xs text-warn">This image has no transparent area, so its background will show.</p>}
                        </>
                    )}
                    {chosen && kind === 'ending' && (
                        <div className="flex items-center gap-3">
                            <video src={FILE_URL(chosen.id)} className="max-h-28 rounded" controls preload="metadata" />
                            <p className="text-xs text-muted">{Number.isFinite(Number(chosen.duration)) ? `${Number(chosen.duration).toFixed(1)}s · ` : ''}{chosen.width}×{chosen.height}{chosen.audio ? '' : ' · no sound'}</p>
                        </div>
                    )}
                    {children}
                </>
            )}
        </div>
    );
}

export default function CampaignEditor({ campaign, library, onClose, onSaved, onFiles }) {
    const template = library.templates.some(({ id }) => id === campaign.id);
    const saved = library.saved.find(({ id }) => id === campaign.id);
    const [name, setName] = useState(campaign.name || '');
    const [settings, setSettings] = useState(() => ({ ...BLANK, ...(campaign.settings || {}) }));
    const [texts, setTexts] = useState(() => ({
        required_text: (Array.isArray(settings.required_text) ? settings.required_text : []).join('\n'),
        hashtags: (Array.isArray(settings.hashtags) ? settings.hashtags : []).join(' '),
        manual_checks: (Array.isArray(settings.manual_checks) ? settings.manual_checks : []).join('\n'),
    }));
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const set = (change) => setSettings((current) => ({ ...current, ...change }));
    // onPick(undefined) = the campaign has none (stored as null); onPick(null)
    // = wanted but no file yet (stored as { asset_id: null }).
    const pick = (kind) => (id) => setSettings((current) => ({ ...current, [kind]: id === undefined ? null : { ...(current[kind] || {}), asset_id: id } }));
    const number = (value) => (value === '' ? null : Number(value));

    const save = async () => {
        setBusy(true);
        setError('');
        try {
            const body = JSON.stringify({
                name, ...(saved ? { expected_revision: saved.revision } : {}),
                settings: { ...settings, required_text: lines(texts.required_text), hashtags: texts.hashtags.split(/[\s,]+/).filter(Boolean), manual_checks: lines(texts.manual_checks) },
            });
            onSaved(await apiJson(`/api/local/clip-campaigns${saved ? `/${saved.id}` : ''}`, {
                method: saved ? 'PUT' : 'POST', headers: { 'Content-Type': 'application/json' }, body,
            }));
        } catch (e) {
            console.error('Campaign save failed', e);
            setError(e.detail || 'The campaign could not be saved.');
            setBusy(false);
        }
    };

    const remove = async () => {
        if (!window.confirm(`Delete ${saved.name}? Finished clips are kept.`)) return;
        try {
            await apiJson(`/api/local/clip-campaigns/${saved.id}`, { method: 'DELETE' });
            onSaved(null);
        } catch (e) {
            console.error('Campaign delete failed', e);
            setError(e.detail || 'The campaign could not be deleted.');
        }
    };

    return (
        <Modal isOpen onClose={onClose} size="lg" title={saved ? 'Edit campaign' : 'New campaign'} footer={(
            <div className="flex items-center gap-2">
                {saved && <button type="button" className="btn-quiet text-danger" onClick={remove}>Delete</button>}
                <button type="button" className="btn-ghost ml-auto px-4 py-2" onClick={onClose}>Cancel</button>
                <button type="button" className="btn-primary px-4 py-2" disabled={busy || !name.trim()} onClick={save}>{busy ? 'Saving…' : 'Save campaign'}</button>
            </div>
        )}>
            <div className="space-y-4 text-left">
                {template && <p className="text-xs text-muted">Saving makes your own copy of this template. Add the files the campaign gave you; they stay on this computer.</p>}
                {error && <p className="text-xs text-danger" role="alert">{error}</p>}
                <label className="block text-xs text-muted">Name
                    <input className="input-field mt-1" maxLength={60} value={name} onChange={(e) => setName(e.target.value)} />
                </label>
                <div className="grid grid-cols-2 gap-3 text-xs text-muted">
                    <label>Content
                        <select className="input-field mt-1" value={settings.content_type} onChange={(e) => set({ content_type: e.target.value })}>
                            {CONTENT_PRESETS.filter(({ id }) => id !== 'custom').map(({ id, type, label }) => <option key={id} value={type || ''}>{label}</option>)}
                        </select>
                    </label>
                    <label>Shape
                        <select className="input-field mt-1" value={settings.output_format} onChange={(e) => set({ output_format: e.target.value })}>
                            {FORMATS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
                        </select>
                    </label>
                    <label>Shortest clip (s)
                        <input type="number" min="5" max="595" className="input-field mt-1" value={settings.min_seconds ?? ''} onChange={(e) => set({ min_seconds: number(e.target.value) })} />
                    </label>
                    <label>Longest clip (s)
                        <input type="number" min="10" max="600" className="input-field mt-1" value={settings.max_seconds ?? ''} onChange={(e) => set({ max_seconds: number(e.target.value) })} />
                    </label>
                </div>

                <Asset kind="watermark" label="Watermark over the whole clip" hint="The official image the campaign gave you, unchanged. PNG or WebP. Never a test or home-made file for a real post." accept="image/png,image/webp"
                    value={settings.watermark} files={library.files} onPick={pick('watermark')} onUploaded={onFiles} testRun={settings.test_run}>
                    <div className="grid grid-cols-2 gap-3 text-xs text-muted">
                        <label>Position
                            <select className="input-field mt-1" value={settings.watermark?.position || 'top-right'}
                                onChange={(e) => set({ watermark: { ...settings.watermark, position: e.target.value } })}>
                                {library.positions.map((value) => <option key={value} value={value}>{value.replace('-', ' ')}</option>)}
                            </select>
                        </label>
                        <label>Width: {Math.round((settings.watermark?.width_share ?? 0.28) * 100)}% of the picture
                            <input type="range" min="0.08" max="0.8" step="0.01" className="w-full mt-3 accent-brass" value={settings.watermark?.width_share ?? 0.28}
                                onChange={(e) => set({ watermark: { ...settings.watermark, width_share: Number(e.target.value) } })} />
                        </label>
                    </div>
                </Asset>
                <Asset kind="ending" label="Ending after the clip" hint="The official video the campaign gave you. It plays whole and unchanged, with its own sound." accept="video/*"
                    value={settings.ending} files={library.files} onPick={pick('ending')} onUploaded={onFiles} testRun={settings.test_run} />

                <label className="block text-xs text-muted">Words the caption must include, one per line
                    <textarea className="input-field mt-1" rows={2} value={texts.required_text} onChange={(e) => setTexts({ ...texts, required_text: e.target.value })} />
                </label>
                <div className="grid grid-cols-2 gap-3 text-xs text-muted">
                    <label>Ad disclosure
                        <input className="input-field mt-1" maxLength={60} value={settings.disclosure} onChange={(e) => set({ disclosure: e.target.value })} />
                    </label>
                    <label>Hashtags
                        <input className="input-field mt-1" value={texts.hashtags} onChange={(e) => setTexts({ ...texts, hashtags: e.target.value })} />
                    </label>
                </div>
                <fieldset className="text-xs text-muted">
                    <legend>Where its clips may be posted</legend>
                    <div className="flex flex-wrap gap-x-4 gap-y-1 mt-1">
                        {PLATFORMS.map(([value, label]) => (
                            <label key={value} className="flex items-center gap-1.5 text-sm text-ink2 cursor-pointer">
                                <input type="checkbox" className="accent-brass w-4 h-4" checked={(settings.platforms || []).includes(value)}
                                    disabled={(settings.platforms || []).length === 1 && settings.platforms[0] === value}
                                    onChange={(e) => set({ platforms: PLATFORMS.map(([name]) => name).filter((name) => (name === value ? e.target.checked : (settings.platforms || []).includes(name))) })} />
                                {label}
                            </label>
                        ))}
                    </div>
                </fieldset>
                <label className="block text-xs text-muted">Footage rule
                    <input className="input-field mt-1" maxLength={300} value={settings.footage_rule} onChange={(e) => set({ footage_rule: e.target.value })} />
                </label>
                <label className="block text-xs text-muted">Things only you can check, one per line
                    <textarea className="input-field mt-1" rows={3} value={texts.manual_checks} onChange={(e) => setTexts({ ...texts, manual_checks: e.target.value })} />
                </label>
                <label className="flex items-center gap-2 text-sm text-ink2 cursor-pointer">
                    <input type="checkbox" className="accent-brass w-4 h-4" checked={settings.burn_captions} onChange={(e) => set({ burn_captions: e.target.checked })} />
                    Captions on the clips
                </label>
                <label className="flex items-center gap-2 text-sm text-ink2 cursor-pointer">
                    <input type="checkbox" className="accent-brass w-4 h-4" checked={settings.require_audio ?? true} onChange={(e) => set({ require_audio: e.target.checked })} />
                    The clips keep the footage's sound
                </label>
                <label className="flex items-start gap-2 text-sm text-ink2 cursor-pointer">
                    <input type="checkbox" className="accent-brass w-4 h-4 mt-0.5" checked={!!settings.test_run} onChange={(e) => set({ test_run: e.target.checked })} />
                    <span>Test run<span className="block text-xs text-muted">Try the campaign with test files. Every clip it makes is checked as not for posting.</span></span>
                </label>
            </div>
        </Modal>
    );
}
