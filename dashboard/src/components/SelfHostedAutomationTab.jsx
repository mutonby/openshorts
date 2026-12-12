import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2, Plus, RefreshCw, Rocket, Trash2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import LocalAutomationForm from './LocalAutomationForm';
import GeneratedAutomationPanel from './GeneratedAutomationPanel';
import Modal from './ui/Modal';
import { plainError } from '../lib/errors';

const AUTOMATION = '/api/local/automation';
const EMPTY = { workflows: [], runs: [], queue: [], templates: [] };
const RUNNING = ['submitting', 'queued', 'processing', 'publishing'];

function formatDate(value) {
    if (!value) return null;
    const date = new Date(typeof value === 'number' ? value * 1000 : value);
    return Number.isFinite(date.getTime()) ? date.toLocaleString() : null;
}

function RunHistory({ runs, busy, onOpenProject }) {
    return (
        <section className="card divide-y divide-rule" aria-label="Automation run history">
            <h2 className="p-4 text-lg font-medium text-ink">Run history</h2>
            {runs.length === 0 && <p className="p-4 text-sm text-muted">No runs recorded.</p>}
            {runs.map((run) => (
                <article key={run.id} className="flex flex-wrap items-center justify-between gap-3 p-4">
                    <div className="min-w-0">
                        <h3 className="text-sm text-ink font-medium break-words">{run.title || 'Source video'}</h3>
                        <p className="text-xs text-muted">
                            {[run.status?.replaceAll('_', ' '), formatDate(run.created_at)].filter(Boolean).join(' · ')}
                        </p>
                        {run.message && <p className="mt-1 text-sm text-ink2">{run.message}</p>}
                    </div>
                    {run.job_id && ['completed', 'publish_unconfirmed'].includes(run.status) && (
                        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => onOpenProject(run.job_id)}>
                            Open project
                        </button>
                    )}
                </article>
            ))}
        </section>
    );
}

export default function SelfHostedAutomationTab({ canPublish, publishProfile, onOpenProject, onSettings }) {
    const [data, setData] = useState(null);
    const [selectedId, setSelectedId] = useState('');
    const [section, setSection] = useState('workflows');
    const [busy, setBusy] = useState('');
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [deleting, setDeleting] = useState(null);
    const requestId = useRef(0);
    const { workflows, runs, queue, templates } = data || EMPTY;
    const selected = workflows.find((workflow) => workflow.id === selectedId);
    const selectedRuns = selected ? runs.filter((run) => run.workflow_id === selected.id) : runs;
    const pending = workflows.some((workflow) => workflow.enabled)
        || runs.some((run) => RUNNING.includes(run.status))
        || queue.some((item) => ['approved', 'rendering', 'publishing'].includes(item.status));

    const refresh = useCallback(async (signal) => {
        const sequence = ++requestId.current;
        try {
            const result = await apiJson(AUTOMATION, { signal });
            if (signal?.aborted || sequence !== requestId.current) return null;
            setData({ ...EMPTY, ...result });
            return result;
        } catch (failure) {
            if (!signal?.aborted && sequence === requestId.current) {
                setError(failure.detail || 'Could not load local automation.');
            }
            return null;
        }
    }, []);

    useEffect(() => {
        const controller = new AbortController();
        refresh(controller.signal);
        return () => controller.abort();
    }, [refresh]);

    useEffect(() => {
        if (!pending) return undefined;
        const controller = new AbortController();
        const timer = setInterval(() => {
            // Nobody is looking at a hidden tab; the next tick after it shows catches up.
            if (!document.hidden) refresh(controller.signal);
        }, 8000);
        return () => { clearInterval(timer); controller.abort(); };
    }, [pending, refresh]);

    function select(id) {
        setSelectedId(id);
        setError('');
        setNotice('');
    }

    async function action(label, operation, refreshAfter = true) {
        if (busy) return null;
        setBusy(label);
        setError('');
        setNotice('');
        try {
            const response = await operation();
            if (refreshAfter) await refresh();
            return response || true;
        } catch (failure) {
            setError(plainError(failure, 'Could not update this workflow.'));
            return null;
        } finally {
            setBusy('');
        }
    }

    async function save(payload) {
        const path = selected ? `${AUTOMATION}/workflows/${encodeURIComponent(selected.id)}` : `${AUTOMATION}/workflows`;
        const saved = await action('save', () => apiJson(path, {
            method: selected ? 'PATCH' : 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
        }));
        if (saved) {
            setSelectedId(saved.id || selectedId);
            setNotice('Workflow saved.');
        }
    }

    async function runWorkflow() {
        const path = `${AUTOMATION}/workflows/${encodeURIComponent(selected.id)}/run`;
        const response = await action('run', () => apiJson(path, { method: 'POST' }));
        if (response?.message) setNotice(response.message);
        if (response?.queue?.length) setSection('generated');
    }

    async function remove() {
        const path = `${AUTOMATION}/workflows/${encodeURIComponent(deleting.id)}`;
        const removed = await action('delete', () => apiJson(path, { method: 'DELETE' }));
        if (removed) {
            select('');
            setDeleting(null);
            setNotice('Workflow deleted.');
        }
    }

    return (
        <div className="h-full overflow-y-auto p-4 sm:p-8 custom-scrollbar">
            <div className="max-w-6xl mx-auto space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                        <h1 className="font-display text-2xl text-ink flex items-center gap-2">
                            <Rocket className="text-brass" size={21} aria-hidden="true" /> Automation
                        </h1>
                        <p className="mt-1 text-sm text-muted">Clip authorized channels or generate videos on this server.</p>
                    </div>
                    <button type="button" className="btn-quiet" disabled={Boolean(busy)}
                        onClick={() => action('refresh', () => refresh(), false)}>
                        <RefreshCw size={15} aria-hidden="true" /> Refresh
                    </button>
                </div>
                <div className="flex flex-wrap gap-2" role="group" aria-label="Automation views">
                    <button type="button" aria-pressed={section === 'workflows'}
                        className={section === 'workflows' ? 'btn-primary' : 'btn-quiet'} onClick={() => setSection('workflows')}>
                        Workflows
                    </button>
                    <button type="button" aria-pressed={section === 'generated'}
                        className={section === 'generated' ? 'btn-primary' : 'btn-quiet'} onClick={() => setSection('generated')}>
                        Generated videos
                    </button>
                </div>
                {!data && !error && <p className="text-sm text-muted" role="status">Loading local automation…</p>}
                {error && !deleting && <p className="text-sm text-danger" role="alert">{error}</p>}
                {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
                {data && section === 'workflows' && (
                    <div className="grid lg:grid-cols-[16rem_minmax(0,1fr)] gap-5 items-start">
                        <section className="card p-3 space-y-2" aria-label="Saved workflows">
                            <button type="button" className="btn-quiet w-full" disabled={Boolean(busy)}
                                onClick={() => select('')}>
                                <Plus size={15} aria-hidden="true" /> New workflow
                            </button>
                            {workflows.map((workflow) => (
                                <button type="button" key={workflow.id} className={`w-full text-left rounded-input border p-2.5 ${selected?.id === workflow.id ? 'border-brass bg-paper3' : 'border-rule'}`}
                                    aria-pressed={selected?.id === workflow.id} disabled={Boolean(busy)} onClick={() => select(workflow.id)}>
                                    <span className="block text-sm text-ink break-words">{workflow.name}</span>
                                    <span className="block text-xs text-muted">
                                        {workflow.kind === 'channel' ? 'Source channel' : 'Generated videos'} · {workflow.enabled ? 'Scheduled' : 'Manual'}
                                    </span>
                                </button>
                            ))}
                        </section>
                        <div className="space-y-4 min-w-0">
                            {selected && (
                                <div className="card p-3 flex flex-wrap items-center justify-between gap-3">
                                    <div className="text-sm">
                                        <p className="text-ink font-medium">{selected.name}</p>
                                        {selected.enabled && selected.next_run_at && (
                                            <p className="text-xs text-muted">Next run · {formatDate(selected.next_run_at)}</p>
                                        )}
                                        {selected.last_error && <p className="text-xs text-danger">Last check failed · {selected.last_error}</p>}
                                    </div>
                                    <div className="flex flex-wrap gap-2">
                                        <button type="button" className="btn-quiet text-xs" onClick={runWorkflow} disabled={Boolean(busy)}>
                                            {busy === 'run' && <Loader2 size={14} className="animate-spin" aria-hidden="true" />}
                                            {selected.kind === 'channel' ? 'Check channel now' : 'Run generation now'}
                                        </button>
                                        <button type="button" className="btn-ghost text-xs" onClick={() => setDeleting(selected)} disabled={Boolean(busy)}>
                                            <Trash2 size={14} aria-hidden="true" /> Delete workflow
                                        </button>
                                    </div>
                                </div>
                            )}
                            <LocalAutomationForm key={selected?.id || 'new'} workflow={selected} templates={templates}
                                canPublish={canPublish} publishProfile={publishProfile} saving={Boolean(busy)}
                                onSave={save} onSettings={onSettings} />
                            <RunHistory runs={selectedRuns} busy={Boolean(busy)}
                                onOpenProject={(jobId) => action('project', () => onOpenProject(jobId), false)} />
                        </div>
                    </div>
                )}
                {data && section === 'generated' && (
                    <GeneratedAutomationPanel key={selected?.kind === 'generated' ? selected.id : 'preview'}
                        workflow={selected?.kind === 'generated' ? selected : null}
                        templates={templates} queue={queue} onRefresh={refresh} onOpenProject={onOpenProject} />
                )}
            </div>
            {deleting && (
                <Modal isOpen title="Delete workflow?" onClose={busy ? undefined : () => setDeleting(null)}
                    footer={(
                        <div className="flex gap-2">
                            <button type="button" className="btn-danger" disabled={Boolean(busy)} onClick={remove}>Delete workflow</button>
                            <button type="button" className="btn-quiet" disabled={Boolean(busy)} onClick={() => setDeleting(null)}>Cancel</button>
                        </div>
                    )}>
                    <p className="text-sm text-ink2">Delete {deleting.name} from your workflows?</p>
                    {error && <p className="mt-2 text-sm text-danger" role="alert">{error}</p>}
                </Modal>
            )}
        </div>
    );
}
