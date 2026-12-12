import { useState } from 'react';
import { ChevronDown, ChevronUp, Clapperboard, Loader2, Plus } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import { plainError } from '../lib/errors';

const ROOT = '/api/local/automation/generated';
const STATUSES = {
    draft: 'Awaiting approval', approved: 'Approved', rendering: 'Rendering',
    completed: 'Video ready', failed: 'Failed', cancelled: 'Cancelled',
    publishing: 'Scheduling post', publish_unconfirmed: 'Publishing needs review',
};

function jsonPost(path, data) {
    return apiJson(path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
    });
}

function formatDate(value) {
    if (!value) return null;
    const date = new Date(value);
    return Number.isFinite(date.getTime()) ? date.toLocaleString() : null;
}

function futureLocalTime(value) {
    const date = new Date(value || 0);
    if (!(date > new Date())) return '';
    return new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
}

function ScheduleInput({ time, onChange, disabled }) {
    return (
        <label className="block text-sm text-ink2 max-w-72">
            Scheduled date and time
            <input className="input-field mt-1" type="datetime-local" value={time} disabled={disabled}
                onChange={(event) => onChange(event.target.value)} />
        </label>
    );
}

function QueueItem({ item, busy, onAction, onOpenProject, canMoveUp, canMoveDown, onMove }) {
    const [approving, setApproving] = useState(false);
    const [cancelling, setCancelling] = useState(false);
    const [draft, setDraft] = useState(null);
    const [time, setTime] = useState(() => futureLocalTime(item.scheduled_date));
    const idea = item.idea || item;
    const title = idea.title || 'Generated video';
    const scheduled = formatDate(item.scheduled_date);
    const url = item.video_url || item.preview_url;
    const description = [STATUSES[item.status] || item.status, scheduled].filter(Boolean).join(' · ');
    const canCancel = ['draft', 'approved', 'rendering', 'failed'].includes(item.status);
    const canApprove = ['draft', 'failed'].includes(item.status);
    const canEdit = canApprove || item.status === 'approved';

    return (
        <article className="p-4 space-y-3 border-b border-rule last:border-b-0">
            <div className="flex flex-wrap gap-2 justify-between">
                <div className="min-w-0">
                    <h3 className="text-sm font-medium text-ink break-words">{title}</h3>
                    {description && <p className="text-xs text-muted">{description}</p>}
                </div>
                <div className="flex flex-wrap gap-2">
                    {canEdit && !draft && !approving && !cancelling && (
                        <button type="button" className="btn-ghost text-xs" disabled={busy}
                            onClick={() => setDraft({
                                title: idea.title || '', script: idea.script || '', visual_prompt: idea.visual_prompt || '',
                                scheduled: futureLocalTime(item.scheduled_date),
                            })}>
                            Edit draft
                        </button>
                    )}
                    {canApprove && !draft && !approving && !cancelling && (
                        <button type="button" className="btn-quiet text-xs" disabled={busy}
                            onClick={() => { setTime(futureLocalTime(item.scheduled_date)); setApproving(true); setCancelling(false); }}>
                            {item.status === 'failed' ? 'Retry' : 'Approve'}
                        </button>
                    )}
                    {canCancel && !draft && !cancelling && !approving && (
                        <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => setCancelling(true)}>
                            Cancel queue entry
                        </button>
                    )}
                    {(canMoveUp || canMoveDown) && (
                        <>
                            <button type="button" className="btn-quiet px-2 py-1" disabled={busy || !canMoveUp}
                                aria-label={`Move ${title} up`} onClick={() => onMove(-1)}><ChevronUp size={14} /></button>
                            <button type="button" className="btn-quiet px-2 py-1" disabled={busy || !canMoveDown}
                                aria-label={`Move ${title} down`} onClick={() => onMove(1)}><ChevronDown size={14} /></button>
                        </>
                    )}
                    {url && item.job_id && onOpenProject && (
                        <button type="button" className="btn-quiet text-xs" disabled={busy}
                            onClick={() => onAction(() => onOpenProject(item.job_id))}>
                            Open project
                        </button>
                    )}
                </div>
            </div>
            {idea.script && !draft && (
                <details className="text-sm">
                    <summary className="text-ink2 cursor-pointer">Script</summary>
                    <p className="mt-2 text-muted whitespace-pre-wrap">{idea.script}</p>
                </details>
            )}
            {url && (
                <div className="space-y-2">
                    <video controls preload="metadata" aria-label={title} src={getApiUrl(url)}
                        className="max-w-64 max-h-72 w-full rounded-input bg-black" />
                    <a href={getApiUrl(url)} download className="btn-quiet inline-flex text-xs">Download video</a>
                </div>
            )}
            {(item.message || item.error) && (
                <p className={item.status === 'failed' ? 'text-xs text-danger' : 'text-xs text-muted'}>
                    {item.message || item.error}
                </p>
            )}
            {draft && canEdit && (
                <form className="space-y-3" onSubmit={async (event) => {
                    event.preventDefault();
                    const saved = await onAction(() => apiJson(`${ROOT}/queue/${encodeURIComponent(item.id)}`, {
                        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
                            title: draft.title.trim(), script: draft.script.trim(), visual_prompt: draft.visual_prompt.trim(),
                            scheduled_date: draft.scheduled ? new Date(draft.scheduled).toISOString() : null,
                        }),
                    }));
                    if (saved) {
                        setTime(draft.scheduled);
                        setDraft(null);
                    }
                }}>
                    <label className="block text-sm text-ink2">
                        Video title
                        <input className="input-field mt-1" required maxLength={180} value={draft.title} disabled={busy}
                            onChange={(event) => setDraft({ ...draft, title: event.target.value })} />
                    </label>
                    <label className="block text-sm text-ink2">
                        Script
                        <textarea className="input-field mt-1" required maxLength={3000} rows={4} value={draft.script} disabled={busy}
                            onChange={(event) => setDraft({ ...draft, script: event.target.value })} />
                    </label>
                    <label className="block text-sm text-ink2">
                        Visual direction
                        <textarea className="input-field mt-1" maxLength={2000} rows={2} value={draft.visual_prompt} disabled={busy}
                            onChange={(event) => setDraft({ ...draft, visual_prompt: event.target.value })} />
                    </label>
                    <ScheduleInput time={draft.scheduled} onChange={(scheduled) => setDraft({ ...draft, scheduled })} disabled={busy} />
                    {item.status === 'approved' && <p className="text-xs text-muted">Saving the draft returns it to the approval queue.</p>}
                    <div className="flex gap-2">
                        <button type="submit" className="btn-primary text-xs" disabled={busy}>Save draft</button>
                        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setDraft(null)}>Cancel</button>
                    </div>
                </form>
            )}
            {approving && canApprove && (
                <form className="space-y-3" onSubmit={async (event) => {
                    event.preventDefault();
                    const saved = await onAction(() => jsonPost(`${ROOT}/queue/${encodeURIComponent(item.id)}/approve`,
                        time ? { scheduled_date: new Date(time).toISOString() } : {}));
                    if (saved) setApproving(false);
                }}>
                    <ScheduleInput time={time} onChange={setTime} disabled={busy} />
                    <div className="flex gap-2">
                        <button type="submit" className="btn-primary text-xs" disabled={busy}>Confirm approval</button>
                        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setApproving(false)}>Back</button>
                    </div>
                </form>
            )}
            {cancelling && canCancel && (
                <div className="space-y-2">
                    {item.status === 'rendering' && <p className="text-xs text-muted">A render already in progress may finish in your project library.</p>}
                    <div className="flex gap-2">
                    <button type="button" className="btn-danger text-xs" disabled={busy}
                        onClick={async () => {
                            const saved = await onAction(() => jsonPost(`${ROOT}/queue/${encodeURIComponent(item.id)}/cancel`, {}));
                            if (saved) setCancelling(false);
                        }}>
                        Confirm cancellation
                    </button>
                    <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setCancelling(false)}>Keep queued</button>
                    </div>
                </div>
            )}
        </article>
    );
}

export default function GeneratedAutomationPanel({ workflow, templates, queue, onRefresh, onOpenProject }) {
    const [templateId, setTemplateId] = useState(workflow?.template_id || templates.find((item) => item.available !== false)?.id || '');
    const template = templates.find((item) => item.id === templateId);
    const [prompt, setPrompt] = useState(workflow?.prompt || '');
    const [count, setCount] = useState(1);
    const [scenes, setScenes] = useState(template?.defaults?.scenes || 4);
    const [language, setLanguage] = useState(template?.defaults?.language || 'en');
    const [voice, setVoice] = useState('');
    const [scheduled, setScheduled] = useState('');
    const [preview, setPreview] = useState(null);
    const [selected, setSelected] = useState([]);
    const [busy, setBusy] = useState('');
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const ordered = queue.slice().sort((a, b) => (a.order ?? 0) - (b.order ?? 0)
        || String(a.created_at).localeCompare(String(b.created_at)));
    const movable = ordered.filter((item) => ['draft', 'approved', 'failed'].includes(item.status));

    function changeTemplate(id) {
        setTemplateId(id);
        const defaults = templates.find((item) => item.id === id)?.defaults;
        setScenes(defaults?.scenes || 4);
        setLanguage(defaults?.language || 'en');
    }

    async function action(label, operation, refresh = true) {
        if (busy) return null;
        setBusy(label);
        setError('');
        setNotice('');
        try {
            const result = await operation();
            if (refresh) await onRefresh();
            return result || true;
        } catch (failure) {
            setError(plainError(failure, 'Could not update generated videos.'));
            return null;
        } finally {
            setBusy('');
        }
    }

    async function createPreview(event) {
        event.preventDefault();
        if (!template || template.available === false) {
            setError('Set up local speech before using this video template.');
            return;
        }
        if (!prompt.trim()) { setError('Enter a video prompt.'); return; }
        const result = await action('preview', () => jsonPost(`${ROOT}/preview`, {
            ...(workflow?.id ? { workflow_id: workflow.id } : {}),
            template_id: templateId, prompt: prompt.trim(), count: Number(count), scenes: Number(scenes),
            language: language.trim(), ...(voice.trim() ? { voice: voice.trim() } : {}),
        }), false);
        if (!result) return;
        setPreview(result);
        setSelected((result.ideas || []).map((idea) => idea.id));
    }

    async function addToQueue(event) {
        event.preventDefault();
        if (!preview || selected.length === 0) return;
        const result = await action('queue', () => jsonPost(`${ROOT}/queue`, {
            preview_id: preview.preview_id, idea_ids: selected, approved: false,
            ...(workflow?.id ? { workflow_id: workflow.id } : {}),
            ...(scheduled ? { scheduled_date: new Date(scheduled).toISOString() } : {}),
        }));
        if (!result) return;
        setPreview(null);
        setSelected([]);
        setScheduled('');
        setNotice('Selected videos added to the approval queue.');
    }

    async function move(itemIndex, delta) {
        const next = movable.map((item) => item.id);
        const index = itemIndex + delta;
        if (index < 0 || index >= next.length) return;
        [next[index], next[itemIndex]] = [next[itemIndex], next[index]];
        await action('order', () => apiJson(`${ROOT}/queue/order`, {
            method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ entry_ids: next }),
        }));
    }

    return (
        <div className="space-y-5">
            <form className="card p-4 sm:p-6 space-y-3" onSubmit={createPreview}>
                <h2 className="text-lg text-ink font-medium flex items-center gap-2">
                    <Clapperboard size={17} className="text-brass" aria-hidden="true" /> Storyboard preview
                </h2>
                {workflow && <p className="text-sm text-muted">Workflow · {workflow.name}</p>}
                <div className="grid sm:grid-cols-2 gap-3">
                    <label className="text-sm text-ink2">
                        Template
                        <select className="input-field mt-1" value={templateId} disabled={Boolean(busy)} required
                            onChange={(event) => changeTemplate(event.target.value)}>
                            <option value="">Choose a template</option>
                            {templates.map((option) => (
                                <option key={option.id} value={option.id} disabled={option.available === false}>
                                    {option.name || option.label}
                                </option>
                            ))}
                        </select>
                    </label>
                    <label className="text-sm text-ink2">
                        Language
                        <input className="input-field mt-1" value={language} pattern="[a-z]{2,3}" required disabled={Boolean(busy)}
                            onChange={(event) => setLanguage(event.target.value)} />
                    </label>
                    <label className="text-sm text-ink2">
                        Number of ideas
                        <input className="input-field mt-1" type="number" min="1" max="10" value={count} required disabled={Boolean(busy)}
                            onChange={(event) => setCount(event.target.value)} />
                    </label>
                    <label className="text-sm text-ink2">
                        Scenes per video
                        <input className="input-field mt-1" type="number" min="1" max="8" value={scenes} required disabled={Boolean(busy)}
                            onChange={(event) => setScenes(event.target.value)} />
                    </label>
                </div>
                {template?.description && <p className="text-sm text-muted">{template.description}</p>}
                {template?.available === false && <p className="text-sm text-warn">Set up local speech before using this video template.</p>}
                <label className="block text-sm text-ink2">
                    Video prompt
                    <textarea className="input-field mt-1" value={prompt} rows={3} required maxLength={10000} disabled={Boolean(busy)}
                        onChange={(event) => setPrompt(event.target.value)} />
                </label>
                {template?.supports_voice && (
                    <label className="block text-sm text-ink2">
                        Voice (optional)
                        <input className="input-field mt-1" value={voice} maxLength={80} disabled={Boolean(busy)} placeholder="Use the server default"
                            onChange={(event) => setVoice(event.target.value)} />
                    </label>
                )}
                <button type="submit" className="btn-primary" disabled={Boolean(busy) || !template || template.available === false}>
                    {busy === 'preview' && <Loader2 size={14} className="animate-spin" aria-hidden="true" />}
                    {busy === 'preview' ? 'Preparing preview…' : 'Preview ideas'}
                </button>
            </form>

            {preview && (
                <form className="card p-4 sm:p-6 space-y-3" onSubmit={addToQueue}>
                    <h2 className="text-lg text-ink font-medium">
                        {preview.method === 'local_model' ? 'Local model ideas' : 'Template ideas'}
                    </h2>
                    {(preview.warnings || []).map((warning, index) => <p className="text-sm text-warn" key={index}>{warning}</p>)}
                    {(preview.ideas || []).map((idea) => (
                        <div className="space-y-2 py-2 border-t border-rule" key={idea.id}>
                            <label className="flex items-start gap-2 text-sm text-ink2">
                                <input type="checkbox" className="mt-0.5 w-4 h-4 accent-brass" disabled={Boolean(busy)}
                                    checked={selected.includes(idea.id)} onChange={() => setSelected((previous) => (
                                        previous.includes(idea.id) ? previous.filter((id) => id !== idea.id) : [...previous, idea.id]
                                    ))} />
                                <span className="font-medium">{idea.title}</span>
                                {idea.duration_seconds && <span className="text-xs text-muted">{idea.duration_seconds}s</span>}
                            </label>
                            <p className="text-sm text-muted whitespace-pre-wrap">{idea.script}</p>
                            {idea.visual_prompt && <p className="text-xs text-ink2">{idea.visual_prompt}</p>}
                        </div>
                    ))}
                    <ScheduleInput time={scheduled} onChange={setScheduled} disabled={Boolean(busy)} />
                    <button type="submit" className="btn-primary" disabled={Boolean(busy) || selected.length === 0}>
                        {busy === 'queue' ? <Loader2 size={14} className="animate-spin" aria-hidden="true" /> : <Plus size={14} aria-hidden="true" />}
                        Add selected to queue
                    </button>
                </form>
            )}

            {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
            <section className="card" aria-label="Generated video queue">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule p-4">
                    <h2 className="text-lg text-ink font-medium">Generated video queue</h2>
                    <button type="button" className="btn-quiet text-xs" disabled={Boolean(busy)}
                        onClick={() => action('refresh', onRefresh, false)}>Refresh</button>
                </div>
                {queue.length === 0 && <p className="p-4 text-sm text-muted">No generated videos queued.</p>}
                {ordered.map((item) => {
                    const index = movable.indexOf(item);
                    return <QueueItem key={item.id} item={item} busy={Boolean(busy)} onOpenProject={onOpenProject}
                        canMoveUp={index > 0} canMoveDown={index >= 0 && index < movable.length - 1}
                        onMove={(delta) => move(index, delta)} onAction={(operation) => action('entry', operation)} />;
                })}
            </section>
        </div>
    );
}
