import { useState } from 'react';
import { Loader2, Save } from 'lucide-react';
import { platformOptions } from '../lib/socialPlatforms';
import SegmentedControl from './ui/SegmentedControl';
import PinterestBoardSelect from './PinterestBoardSelect';
import GenerationHookEditor from './GenerationHookEditor';
import GenerationEndCardEditor from './GenerationEndCardEditor';
import IntroLibraryEditor from './IntroLibraryEditor';
import { hookProfile, readGenerationHookDesign } from '../lib/hookDesigns';

const browserTimezone = () => Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
const FORMATS = { vertical: 'Vertical', square: 'Square', horizontal: 'Horizontal' };
const FRAMING = {
    auto: 'Automatic', motion: 'Follow the action', detail: 'Preserve detail',
    fit: 'Fit the whole frame', gameplay: 'Gameplay', streamer: 'Streamer', sports: 'Sports',
};
const CLIP_PRESETS = {
    conversation: { label: 'Conversation', framing_method: 'auto', captions: true, auto_hook: true },
    gameplay: { label: 'Gameplay highlights', framing_method: 'streamer', captions: true, auto_hook: true },
    footage: { label: 'Footage with original text', framing_method: 'fit', captions: false, auto_hook: false },
};
const publishPlatforms = platformOptions();

function initialDraft(workflow) {
    let endcard = workflow?.clip_settings?.endcard_settings || null;
    if (typeof endcard === 'string') {
        try { endcard = JSON.parse(endcard); } catch (_) { endcard = null; }
    }
    return {
        name: '', kind: 'channel', source_url: '', rights_acknowledged: false, enabled: false,
        interval_minutes: 360, target_clips: 3, min_publish_score: null, autopublish: false, publish_hour: 17,
        batch_minutes: 20, max_videos_per_check: 1,
        timezone: browserTimezone(), template_id: '', prompt: '', schedule_interval_hours: 24,
        require_approval: true, pinterest_board_id: '', ...workflow,
        platforms: Array.isArray(workflow?.platforms) ? workflow.platforms : [],
        clip_settings: { output_format: workflow?.output_format || 'vertical', framing_method: 'auto',
            clip_min_seconds: workflow?.clip_min_seconds || 15, clip_max_seconds: workflow?.clip_max_seconds || 60,
            captions: true, auto_hook: false, color_filter: 'original',
            ...(workflow?.clip_settings || {}), endcard_settings: endcard },
    };
}

function NumberField({ label, value, onChange, min, max, step = 1, optional }) {
    return (
        <label className="block text-sm text-ink2">
            {label}
            <input className="input-field mt-1" type="number" required={!optional} min={min} max={max}
                step={step} value={value ?? ''} onChange={(event) => onChange(event.target.value)} />
        </label>
    );
}

function CheckField({ label, value, onChange, required, disabled }) {
    return (
        <label className="flex items-start gap-2 text-sm text-ink2">
            <input type="checkbox" className="mt-0.5 w-4 h-4 accent-brass shrink-0" checked={Boolean(value)}
                required={required} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
            {label}
        </label>
    );
}

export default function LocalAutomationForm({ workflow, templates, canPublish, publishProfile, saving, onSave, onSettings }) {
    const [draft, setDraft] = useState(() => initialDraft(workflow));
    const [preset, setPreset] = useState('');
    const [validation, setValidation] = useState('');
    const channel = draft.kind === 'channel';
    const clip = draft.clip_settings;
    const change = (name, value) => setDraft((current) => ({ ...current, [name]: value }));
    const changeClip = (name, value) => {
        setPreset('');
        setDraft((current) => ({ ...current, clip_settings: { ...current.clip_settings, [name]: value } }));
    };

    const applyPreset = (name) => {
        setPreset(name);
        const values = CLIP_PRESETS[name];
        if (values) {
            const { label: _label, ...layout } = values;
            setDraft((current) => ({ ...current, clip_settings: { ...current.clip_settings, ...layout } }));
        }
    };

    function submit(event) {
        event.preventDefault();
        if (saving) return;
        setValidation('');
        if (!draft.name.trim() || (!channel && !draft.prompt?.trim())) {
            setValidation(channel ? 'Enter a workflow name.' : 'Enter a workflow name and a video prompt.');
            return;
        }
        if (!channel && !templates.some((template) => template.id === draft.template_id && template.available !== false)) {
            setValidation('Choose a video template with local speech available.');
            return;
        }
        if (channel && Number(clip.clip_max_seconds) < Number(clip.clip_min_seconds) + 5) {
            setValidation('Set the maximum clip length at least 5 seconds above the minimum.');
            return;
        }
        if (draft.autopublish && draft.platforms.length === 0) {
            setValidation('Choose at least one publishing platform.');
            return;
        }
        if (draft.autopublish && draft.platforms.includes('pinterest') && !draft.pinterest_board_id) {
            setValidation('Choose a Pinterest board.');
            return;
        }
        const payload = {
            name: draft.name.trim(), kind: draft.kind, enabled: draft.enabled,
            min_publish_score: !channel || draft.min_publish_score === '' || draft.min_publish_score == null
                ? null : Number(draft.min_publish_score),
            autopublish: draft.autopublish, platforms: draft.platforms, publish_hour: Number(draft.publish_hour),
            timezone: draft.timezone.trim(), require_approval: draft.require_approval,
            pinterest_board_id: draft.pinterest_board_id || null,
        };
        if (channel) {
            const { output_format, clip_min_seconds, clip_max_seconds, ...clipSettings } = clip;
            Object.assign(payload, {
                source_url: draft.source_url.trim(), rights_acknowledged: draft.rights_acknowledged,
                output_format, clip_min_seconds: Number(clip_min_seconds), clip_max_seconds: Number(clip_max_seconds),
                interval_minutes: Number(draft.interval_minutes), target_clips: Number(draft.target_clips),
                batch_minutes: Number(draft.batch_minutes), max_videos_per_check: Number(draft.max_videos_per_check),
                clip_settings: clipSettings,
            });
        } else {
            Object.assign(payload, {
                template_id: draft.template_id, prompt: draft.prompt.trim(),
                schedule_interval_hours: Number(draft.schedule_interval_hours),
            });
        }
        onSave(payload);
    }

    return (
        <form className="card p-4 sm:p-6 space-y-5" onSubmit={submit}>
            <fieldset className="space-y-5" disabled={saving}>
                <div className="grid gap-3 sm:grid-cols-2">
                    <label className="text-sm text-ink2">
                        Workflow name
                        <input className="input-field mt-1" required value={draft.name} onChange={(event) => change('name', event.target.value)} />
                    </label>
                    <label className="text-sm text-ink2">
                        Workflow type
                        <select className="input-field mt-1" value={draft.kind} onChange={(event) => change('kind', event.target.value)}>
                            <option value="channel">Clip a source channel</option>
                            <option value="generated">Generate videos</option>
                        </select>
                    </label>
                </div>

                {channel ? (
                    <>
                        <div className="space-y-3">
                            <label className="block text-sm text-ink2">
                                Public source channel URL
                                <input type="url" className="input-field mt-1" required value={draft.source_url || ''}
                                    placeholder="https://www.youtube.com/@creator" maxLength={2083}
                                    onChange={(event) => setDraft((current) => ({
                                        ...current, source_url: event.target.value, rights_acknowledged: false,
                                    }))} />
                            </label>
                            <CheckField label="I own this content or have permission to process and publish clips from this channel."
                                value={draft.rights_acknowledged} required onChange={(value) => change('rights_acknowledged', value)} />
                        </div>
                        <fieldset className="space-y-3 border-t border-rule pt-3">
                            <legend className="text-sm text-ink font-medium pr-2">Clip settings</legend>
                            <div className="grid gap-3 sm:grid-cols-2">
                                <label className="text-sm text-ink2">
                                    Clip preset
                                    <select className="input-field mt-1" value={preset} onChange={(event) => applyPreset(event.target.value)}>
                                        <option value="">Custom settings</option>
                                        {Object.entries(CLIP_PRESETS).map(([value, config]) =>
                                            <option key={value} value={value}>{config.label}</option>)}
                                    </select>
                                </label>
                                <label className="text-sm text-ink2">
                                    Video format
                                    <select className="input-field mt-1" value={clip.output_format} onChange={(event) => changeClip('output_format', event.target.value)}>
                                        {Object.entries(FORMATS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                                    </select>
                                </label>
                                <label className="text-sm text-ink2">
                                    Framing
                                    <select className="input-field mt-1" value={clip.framing_method} onChange={(event) => changeClip('framing_method', event.target.value)}>
                                        {Object.entries(FRAMING).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                                    </select>
                                </label>
                                <NumberField label="Clips per batch" value={draft.target_clips} min={1} max={60}
                                    onChange={(value) => change('target_clips', value)} />
                                <NumberField label="Minimum clip length in seconds" value={clip.clip_min_seconds} min={5} max={595}
                                    onChange={(value) => changeClip('clip_min_seconds', value)} />
                                <NumberField label="Maximum clip length in seconds" value={clip.clip_max_seconds} min={10} max={600}
                                    onChange={(value) => changeClip('clip_max_seconds', value)} />
                                <NumberField label="Source batch length in minutes" value={draft.batch_minutes} min={1} max={180}
                                    onChange={(value) => change('batch_minutes', value)} />
                                <label className="text-sm text-ink2">
                                    Color filter
                                    <select className="input-field mt-1" value={clip.color_filter} onChange={(event) => changeClip('color_filter', event.target.value)}>
                                        {['original', 'vivid', 'warm', 'cool', 'cinematic', 'monochrome'].map((look) => <option key={look} value={look}>{look}</option>)}
                                    </select>
                                </label>
                            </div>
                            <div className="flex flex-wrap gap-4">
                                <CheckField label="Add captions" value={clip.captions} onChange={(value) => changeClip('captions', value)} />
                                <CheckField label="Add an opening title" value={clip.auto_hook} onChange={(value) => changeClip('auto_hook', value)} />
                            </div>
                            {clip.auto_hook && (
                                <div className="space-y-2">
                                    <label className="block text-sm text-ink2 max-w-sm">
                                        Opening title style
                                        <select className="input-field mt-1" value={clip.auto_hook_design ? 'custom' : clip.auto_hook_style || 'pill'}
                                            onChange={(event) => {
                                                if (event.target.value === 'custom') {
                                                    changeClip('auto_hook_design', readGenerationHookDesign());
                                                } else {
                                                    changeClip('auto_hook_style', event.target.value);
                                                    changeClip('auto_hook_design', null);
                                                }
                                            }}>
                                            {['pill', 'classic', 'dark', 'yellow', 'red', 'outline', 'outline_yellow'].map((style) => (
                                                <option key={style} value={style}>{style.replace('_', ' ')}</option>
                                            ))}
                                            <option value="custom">Custom design</option>
                                        </select>
                                    </label>
                                    {clip.auto_hook_design && <GenerationHookEditor profile={hookProfile(clip.auto_hook_design)}
                                        onChange={(design) => changeClip('auto_hook_design', design)} />}
                                </div>
                            )}
                            <IntroLibraryEditor value={clip.intro_id || null} disabled={saving}
                                onChange={(value) => changeClip('intro_id', value)} />
                            <GenerationEndCardEditor value={clip.endcard_settings || null} disabled={saving} allowArtwork
                                onChange={(value) => changeClip('endcard_settings', value)} />
                        </fieldset>
                    </>
                ) : (
                    <div className="space-y-3">
                        <label className="block text-sm text-ink2">
                            Video template
                            <select className="input-field mt-1" required value={draft.template_id || ''}
                                onChange={(event) => change('template_id', event.target.value)}>
                                <option value="">Choose a template</option>
                                {templates.map((template) => (
                                    <option key={template.id} value={template.id} disabled={template.available === false}>
                                        {template.label || template.name}{template.available === false ? ' (provider setup required)' : ''}
                                    </option>
                                ))}
                            </select>
                        </label>
                        <label className="block text-sm text-ink2">
                            Video prompt
                            <textarea className="input-field mt-1" rows={3} required value={draft.prompt || ''}
                                onChange={(event) => change('prompt', event.target.value)} />
                        </label>
                        <CheckField label="Require approval before generating videos" value={draft.require_approval}
                            onChange={(value) => change('require_approval', value)} />
                    </div>
                )}

                <fieldset className="space-y-3 border-t border-rule pt-3">
                    <legend className="text-sm text-ink font-medium pr-2">Schedule</legend>
                    <CheckField label="Run automatically" value={draft.enabled} onChange={(value) => change('enabled', value)} />
                    <div className="grid gap-3 sm:grid-cols-2">
                        {channel ? (
                            <>
                                <NumberField label="Minutes between channel checks" value={draft.interval_minutes} min={15} max={10080}
                                    onChange={(value) => change('interval_minutes', value)} />
                                <NumberField label="Source videos per check" value={draft.max_videos_per_check} min={1} max={10}
                                    onChange={(value) => change('max_videos_per_check', value)} />
                            </>
                        ) : (
                            <NumberField label="Hours between generated videos" value={draft.schedule_interval_hours} min={1} max={720}
                                onChange={(value) => change('schedule_interval_hours', value)} />
                        )}
                        <label className="text-sm text-ink2">
                            Time zone
                            <input className="input-field mt-1" required value={draft.timezone || ''}
                                onChange={(event) => change('timezone', event.target.value)} />
                        </label>
                    </div>
                    <CheckField label={channel ? 'Schedule eligible clips for publishing' : 'Schedule generated videos for publishing'} value={draft.autopublish}
                        disabled={!canPublish && !draft.autopublish} onChange={(value) => change('autopublish', value)} />
                    {!canPublish && (
                        <button type="button" className="btn-quiet text-xs" onClick={onSettings}>Set up a publishing provider</button>
                    )}
                    {draft.autopublish && (
                        <>
                            <SegmentedControl multi options={publishPlatforms} value={draft.platforms}
                                onChange={(values) => change('platforms', values)} />
                            {draft.platforms.includes('pinterest') && (
                                <PinterestBoardSelect disabled={saving} providerConfigured={canPublish}
                                    uploadUserId={publishProfile} value={draft.pinterest_board_id}
                                    onChange={(value) => change('pinterest_board_id', value)} />
                            )}
                            <div className="grid gap-3 sm:grid-cols-2">
                                <label className="text-sm text-ink2">
                                    Publish at
                                    <select className="input-field mt-1" value={draft.publish_hour} onChange={(event) => change('publish_hour', event.target.value)}>
                                        {Array.from({ length: 24 }, (_, hour) => (
                                            <option key={hour} value={hour}>{String(hour).padStart(2, '0')}:00</option>
                                        ))}
                                    </select>
                                </label>
                                {channel && (
                                    <NumberField label="Minimum publish score (0–100)" value={draft.min_publish_score} min={0} max={100} optional
                                        onChange={(value) => change('min_publish_score', value)} />
                                )}
                            </div>
                        </>
                    )}
                </fieldset>
            </fieldset>

            {validation && <p role="alert" className="text-sm text-danger">{validation}</p>}
            <button type="submit" className="btn-primary" disabled={saving}>
                {saving ? <Loader2 size={16} className="animate-spin" aria-hidden="true" /> : <Save size={16} aria-hidden="true" />}
                {saving ? 'Saving…' : 'Save workflow'}
            </button>
        </form>
    );
}
