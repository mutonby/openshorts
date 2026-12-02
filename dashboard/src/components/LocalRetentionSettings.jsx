import { useEffect, useState } from 'react';
import { apiJson } from '../lib/api';

export default function LocalRetentionSettings({ onChange }) {
    const [settings, setSettings] = useState(null);
    const [keep, setKeep] = useState(true);
    const [days, setDays] = useState('');
    const [saving, setSaving] = useState(false);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');

    useEffect(() => {
        const controller = new AbortController();
        apiJson('/api/local/settings', { signal: controller.signal }).then((data) => {
            if (controller.signal.aborted) return;
            setSettings(data);
            setKeep(data.keep_projects ?? (data.retention_days == null));
            setDays(data.retention_days == null ? '' : String(data.retention_days));
            onChange?.(data);
        }).catch(() => {
            if (!controller.signal.aborted) setError('Could not load project retention settings.');
        });
        return () => controller.abort();
    }, [onChange]);

    async function save(event) {
        event.preventDefault();
        setSaving(true);
        setError('');
        setNotice('');
        try {
            const data = await apiJson('/api/local/settings', {
                method: 'PUT', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ keep_projects: keep, retention_days: keep ? null : Number(days) }),
            });
            setSettings(data);
            setKeep(data.keep_projects ?? (data.retention_days == null));
            setDays(data.retention_days == null ? '' : String(data.retention_days));
            onChange?.(data);
            setNotice('Project retention saved.');
        } catch (failure) {
            setError(failure.detail || 'Could not save project retention.');
        } finally {
            setSaving(false);
        }
    }

    return (
        <section className="card p-4 sm:p-6 my-6 space-y-3" aria-label="Project retention">
            <h2 className="text-base text-ink font-medium">Project retention</h2>
            {!settings && !error && <p className="text-sm text-muted" role="status">Loading retention settings…</p>}
            {settings && (
                <form onSubmit={save} className="space-y-3">
                    <label className="flex items-center gap-2 text-sm text-ink2">
                        <input type="checkbox" className="accent-brass" checked={keep}
                            disabled={saving} onChange={(event) => setKeep(event.target.checked)} />
                        Keep projects until manually deleted
                    </label>
                    {!keep && (
                        <label className="block text-sm text-ink2">
                            Days to keep projects
                            <input type="number" className="input-field mt-1 max-w-44" min="1" max="3650" step="1" required value={days}
                                disabled={saving} onChange={(event) => setDays(event.target.value)} />
                            <span className="block mt-1 text-xs text-muted">Projects older than this limit can be removed by cleanup.</span>
                        </label>
                    )}
                    <button type="submit" className="btn-quiet" disabled={saving}>{saving ? 'Saving…' : 'Save retention'}</button>
                </form>
            )}
            {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
        </section>
    );
}
