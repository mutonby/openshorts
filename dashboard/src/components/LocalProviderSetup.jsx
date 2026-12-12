import { useState } from 'react';
import { KeyRound, Loader2 } from 'lucide-react';
import { apiJson } from '../lib/api';

function ProviderEditor({ provider, onRefresh }) {
    const [draft, setDraft] = useState({});
    const [action, setAction] = useState('');
    const [confirmClear, setConfirmClear] = useState(false);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const hasChanges = Object.keys(draft).length > 0;
    const hasSavedSettings = provider.fields.some((field) => field.configured);

    async function update(method) {
        if (action) return;
        const path = `/api/local/providers/${encodeURIComponent(provider.id)}`;
        const values = Object.fromEntries(provider.fields.flatMap((field) => {
            const value = draft[field.name];
            if (value === undefined || (field.secret && !value.trim())) return [];
            return [[field.name, value.trim()]];
        }));
        if (method === 'PUT' && Object.keys(values).length === 0) return;
        setAction(method);
        setError('');
        setNotice('');
        try {
            await apiJson(path, method === 'PUT' ? {
                method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ values }),
            } : { method });
            setDraft({});
            setConfirmClear(false);
            setNotice(method === 'PUT' ? 'Provider settings saved.' : 'Saved provider settings cleared.');
            await onRefresh(provider.id);
        } catch (failure) {
            setError(failure.detail || 'Could not update this provider.');
        } finally {
            setAction('');
        }
    }

    return (
        <form className="space-y-3" onSubmit={(event) => { event.preventDefault(); update('PUT'); }}>
            <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-medium text-ink">{provider.label}</h3>
                <span className={provider.configured ? 'badge-ok' : 'text-xs text-muted'}>
                    {provider.configured ? 'Configured' : 'Setup available'}
                </span>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
                {provider.fields.map((field) => {
                    const configured = field.configured ?? (field.required && provider.configured);
                    const value = draft[field.name] ?? (field.secret ? '' : field.value ?? '');
                    return (
                        <label className="text-sm text-ink2" key={field.name}>
                            {field.label}
                            <input type={field.secret ? 'password' : 'text'} value={value}
                                className="input-field mt-1" autoComplete="off" spellCheck={false} disabled={Boolean(action)}
                                required={field.required && !configured && !field.value}
                                placeholder={field.secret && configured ? 'Saved credential' : undefined}
                                onChange={(event) => setDraft((previous) => ({ ...previous, [field.name]: event.target.value }))} />
                        </label>
                    );
                })}
            </div>
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
            {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
            <div className="flex flex-wrap gap-2">
                <button type="submit" className="btn-primary" disabled={Boolean(action) || !hasChanges}>
                    {action === 'PUT' && <Loader2 size={14} className="animate-spin" aria-hidden="true" />}
                    Save settings
                </button>
                {hasSavedSettings && !confirmClear && (
                    <button type="button" className="btn-quiet" disabled={Boolean(action)} onClick={() => setConfirmClear(true)}>
                        Clear saved settings
                    </button>
                )}
                {confirmClear && (
                    <>
                        <button type="button" className="btn-danger" disabled={Boolean(action)} onClick={() => update('DELETE')}>
                            Confirm clear
                        </button>
                        <button type="button" className="btn-quiet" disabled={Boolean(action)} onClick={() => setConfirmClear(false)}>
                            Cancel
                        </button>
                    </>
                )}
            </div>
        </form>
    );
}

export default function LocalProviderSetup({ providers, loading, error, onRefresh }) {
    const [selected, setSelected] = useState('');
    const provider = providers.find((item) => item.id === selected) || providers[0];
    return (
        <section className="card p-4 sm:p-6 my-6 space-y-4" aria-label="Server providers">
            <div>
                <h2 className="flex items-center gap-2 text-base text-ink font-medium">
                    <KeyRound size={16} className="text-brass" aria-hidden="true" /> Server providers
                </h2>
                <p className="text-sm text-muted mt-1">Credentials saved here are used by unattended workflows on this server.</p>
            </div>
            {loading ? <p role="status" className="text-sm text-muted">Loading providers…</p> : error ? (
                <div className="flex flex-wrap items-center gap-2">
                    <p role="alert" className="text-sm text-danger">{error}</p>
                    <button type="button" className="btn-quiet" onClick={onRefresh}>Retry</button>
                </div>
            ) : provider ? (
                <>
                    <label className="block text-sm text-ink2">
                        Provider
                        <select className="input-field mt-1" value={provider.id} onChange={(event) => setSelected(event.target.value)}>
                            {providers.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                        </select>
                    </label>
                    <ProviderEditor key={provider.id} provider={provider} onRefresh={onRefresh} />
                </>
            ) : (
                <p className="text-sm text-muted">No server providers are available.</p>
            )}
        </section>
    );
}
