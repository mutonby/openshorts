import { useEffect, useState } from 'react';
import { apiJson } from '../lib/api';
import { usd, LIMIT_FIELDS, limitsForm, limitsProblem } from '../lib/aiUsage';

// Gemini on this computer: what it is estimated to have cost, what the AI
// cache saved, and the limits that stop a job, a day or a month from going
// further (ai_usage.py). Estimates, not the bill.
export default function LocalAiUsage() {
    const [data, setData] = useState(null);
    const [form, setForm] = useState(null);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [saving, setSaving] = useState(false);

    useEffect(() => {
        const controller = new AbortController();
        apiJson('/api/local/ai-usage', { signal: controller.signal }).then((loaded) => {
            if (controller.signal.aborted) return;
            setData(loaded);
            setForm(limitsForm(loaded?.limits));
        }).catch((failure) => {
            if (controller.signal.aborted) return;
            console.error('AI usage: could not load', failure);
            setError(failure?.detail || 'Could not load AI usage.');
        });
        return () => controller.abort();
    }, []);

    const problem = form ? limitsProblem(form) : '';

    async function save(event) {
        event.preventDefault();
        if (problem) return;
        setSaving(true);
        setError('');
        setNotice('');
        try {
            const body = Object.fromEntries(LIMIT_FIELDS.map(({ key }) => [key, Number(form[key])]));
            const saved = await apiJson('/api/local/ai-usage/limits', {
                method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
            });
            setData((old) => ({ ...old, limits: saved?.limits || old?.limits }));
            setNotice('Limits saved. They apply from the next Gemini call.');
        } catch (failure) {
            console.error('AI usage: could not save limits', failure);
            setError(failure?.detail || 'Could not save the limits.');
        } finally {
            setSaving(false);
        }
    }

    return (
        <section className="card p-4 sm:p-6 my-6 space-y-4" aria-label="Gemini usage and limits">
            <div>
                <h2 className="text-base text-ink font-medium">Gemini usage and limits</h2>
                <p className="text-xs text-muted mt-1">
                    Estimated from token counts and list prices. Your Google bill is the actual charge and can differ.
                </p>
            </div>
            {!data && !error && <p className="text-sm text-muted" role="status">Loading AI usage…</p>}
            {data && (
                <dl className="grid grid-cols-2 gap-3 text-sm">
                    {[['Today', data.today || {}], ['This month', data.month || {}]].map(([label, totals]) => (
                        <div key={label} className="rounded-input border border-rule p-3">
                            <dt className="text-muted text-xs">{label}</dt>
                            <dd className="text-ink readout">{usd(totals.est_usd)} <span className="text-muted">est.</span></dd>
                            <dd className="text-xs text-muted">
                                {totals.calls || 0} call{totals.calls === 1 ? '' : 's'}{totals.errors ? ` · ${totals.errors} failed` : ''}
                                {totals.cache_hits ? ` · ${totals.cache_hits} reused (≈${usd(totals.saved_usd)} saved)` : ''}
                            </dd>
                        </div>
                    ))}
                </dl>
            )}
            {Array.isArray(data?.jobs) && data.jobs.length > 0 && (
                <details className="text-xs">
                    <summary className="cursor-pointer text-ink2">Recent jobs</summary>
                    <table className="mt-2 w-full text-left">
                        <thead className="text-muted"><tr><th className="font-normal">Job</th><th className="font-normal">Calls</th><th className="font-normal">Est.</th><th className="font-normal">Reused</th></tr></thead>
                        <tbody>
                            {data.jobs.map((job) => (
                                <tr key={job.job} className="text-ink2">
                                    <td className="readout pr-2">{String(job.job || '').slice(0, 8)}</td>
                                    <td>{job.calls}</td>
                                    <td className="readout">{usd(job.est_usd)}</td>
                                    <td>{job.cache_hits ? `${job.cache_hits} (≈${usd(job.saved_usd)})` : '—'}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </details>
            )}
            {form && (
                <form onSubmit={save} className="space-y-3">
                    <p className="text-xs text-muted">A call that would go past a limit is not sent: the job keeps what it has and says why. 0 turns a limit off.</p>
                    <div className="grid grid-cols-2 gap-3">
                        {LIMIT_FIELDS.map(({ key, label, step }) => (
                            <label key={key} className="block text-xs text-ink2">{label}
                                <input className="input-field mt-1" type="number" min="0" step={step} value={form[key]}
                                    disabled={saving} onChange={(event) => setForm((old) => ({ ...old, [key]: event.target.value }))} />
                            </label>
                        ))}
                    </div>
                    {problem && <p className="text-xs text-warn" role="alert">{problem}</p>}
                    <button type="submit" className="btn-ghost px-3 py-1.5 text-xs" disabled={saving || Boolean(problem)}>
                        {saving ? 'Saving…' : 'Save limits'}
                    </button>
                </form>
            )}
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
            {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
        </section>
    );
}
