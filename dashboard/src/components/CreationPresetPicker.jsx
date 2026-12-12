import React, { useEffect, useId, useState } from 'react';
import { apiJson } from '../lib/api';
import { plainError } from '../lib/errors';
import { normalisePresets, presetsAfterDelete } from '../lib/creationPresets';

const JSON_HEADERS = { 'Content-Type': 'application/json' };

export default function CreationPresetPicker({ kind, label, settings, onApply }) {
    const path = `/api/local/creation-presets/${kind}`;
    const id = useId();
    const [library, setLibrary] = useState(null);
    const [selected, setSelected] = useState('');
    const [revision, setRevision] = useState(null);
    const [history, setHistory] = useState(null);
    const [name, setName] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [message, setMessage] = useState('');
    const saved = library?.saved.find(entry => entry.id === selected);

    useEffect(() => {
        const request = new AbortController();
        apiJson(path, { signal: request.signal }).then(value => setLibrary(normalisePresets(value))).catch(err => {
            if (request.signal.aborted) return;
            console.error(`Creation presets: loading ${kind} failed`, err);
            setError(plainError(err, 'Could not load saved settings.'));
        });
        return () => request.abort();
    }, [path, kind]);

    function applyVersion(preset) {
        setName(preset?.name || '');
        setRevision(preset?.revision ?? null);
        if (preset) onApply(preset.settings);
    }

    function select(id) {
        setSelected(id);
        setHistory(null);
        setError('');
        setMessage('');
        const preset = [...library.built_in, ...library.saved].find(entry => entry.id === id);
        applyVersion(preset);
    }

    async function refresh() {
        setBusy(true);
        setError('');
        try {
            setLibrary(normalisePresets(await apiJson(path)));
            setSelected('');
            setRevision(null);
            setHistory(null);
            setMessage('Library refreshed. Choose a saved entry to load its latest version.');
        } catch (err) {
            console.error(`Creation presets: refreshing ${kind} failed`, err);
            setError(plainError(err, 'Could not refresh the library.'));
        } finally {
            setBusy(false);
        }
    }

    async function save(asRevision) {
        setBusy(true);
        setError('');
        setMessage('');
        try {
            const body = { name: name.trim(), settings };
            if (asRevision) body.expected_revision = saved.revision;
            const updated = await apiJson(asRevision ? `${path}/${saved.id}` : path, {
                method: asRevision ? 'PUT' : 'POST', headers: JSON_HEADERS, body: JSON.stringify(body),
            });
            setLibrary(current => ({ ...current, saved: [updated, ...current.saved.filter(entry => entry.id !== updated.id)] }));
            setSelected(updated.id);
            setRevision(updated.revision);
            setName(updated.name);
            setHistory(null);
            setMessage(`Saved ${updated.name} · version ${updated.revision}.`);
        } catch (err) {
            console.error(`Creation presets: saving ${kind} failed`, err);
            setError(plainError(err, 'Could not save these settings.'));
        } finally {
            setBusy(false);
        }
    }

    async function loadHistory() {
        setBusy(true);
        setError('');
        try {
            const data = await apiJson(`${path}/${saved.id}/versions`);
            if (!Array.isArray(data?.versions) || data.versions[0]?.revision !== saved.revision) {
                setError('This entry has a newer version. Refresh the library to load it.');
                return;
            }
            setHistory(data.versions);
        } catch (err) {
            console.error(`Creation presets: loading versions failed`, err);
            setError(plainError(err, 'Could not load version history.'));
        } finally {
            setBusy(false);
        }
    }

    // Deleting removes every version of a saved entry; a 404 means it was
    // already gone, so the list is read again instead of showing an error.
    async function remove() {
        if (!saved || !window.confirm(`Delete "${saved.name}" and all its versions? Clips already made keep their settings.`)) return;
        setBusy(true);
        setError('');
        setMessage('');
        const gone = saved;
        try {
            await apiJson(`${path}/${encodeURIComponent(gone.id)}`, { method: 'DELETE' });
            setLibrary(current => presetsAfterDelete(current, gone.id));
            setMessage(`Deleted ${gone.name}.`);
        } catch (err) {
            if (err?.status === 404) {
                try {
                    setLibrary(normalisePresets(await apiJson(path)));
                    setMessage(`${gone.name} was already deleted. The list is up to date.`);
                } catch (reload) {
                    console.error(`Creation presets: reloading ${kind} failed`, reload);
                    setLibrary(current => presetsAfterDelete(current, gone.id));
                    setError(plainError(reload, 'It was already deleted, but the list could not be reloaded.'));
                }
            } else {
                console.error(`Creation presets: deleting ${kind} ${gone.id} failed`, err);
                setError(plainError(err, 'Could not delete it.'));
                return;
            }
        } finally {
            setBusy(false);
        }
        setSelected('');
        setRevision(null);
        setHistory(null);
        setName('');
    }

    return <section className="min-w-0 space-y-2 rounded-input border border-rule bg-paper p-3">
        <label htmlFor={id} className="eyebrow block">{label}</label>
        <select id={id} className="input-field text-sm" value={selected} disabled={!library || busy}
            onChange={event => select(event.target.value)}>
            <option value="">Current settings</option>
            {library?.built_in.length > 0 && <optgroup label="Starter recipes">
                {library.built_in.map(entry => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
            </optgroup>}
            {library?.saved.length > 0 && <optgroup label={`Saved ${kind.replace('-', ' ')}`}>
                {library.saved.map(entry => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
            </optgroup>}
        </select>
        {saved && <p className="text-xs text-muted">Version {revision} loaded</p>}
        <details>
            <summary className="w-fit cursor-pointer text-sm text-ink2">Manage {label.toLowerCase()}s</summary>
            <div className="mt-2 space-y-2">
                {library && <>
                    <label className="block text-xs text-muted">
                        {label} name
                        <input className="input-field mt-1 text-sm" value={name} maxLength={48} disabled={busy}
                            onChange={event => setName(event.target.value)}
                            onKeyDown={event => { if (event.key === 'Enter') event.preventDefault(); }} />
                    </label>
                    <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-ghost text-xs" disabled={busy || !name.trim()}
                            onClick={() => save(false)}>Save as new</button>
                        {saved && <button type="button" className="btn-ghost text-xs" disabled={busy || !name.trim()}
                            onClick={() => save(true)}>Save revision</button>}
                        {saved && <button type="button" className="btn-quiet text-xs text-danger" disabled={busy}
                            onClick={remove}>Delete</button>}
                    </div>
                    {saved && (history ? <label className="block text-xs text-muted">
                        {label} version
                        <select className="input-field mt-1 text-sm" value={revision} disabled={busy}
                            onChange={event => {
                                setMessage('');
                                setError('');
                                applyVersion(history.find(entry => entry.revision === Number(event.target.value)));
                            }}>
                            {history.map(entry => <option key={entry.revision} value={entry.revision}>
                                Version {entry.revision}{entry.revision === saved.revision ? ' (latest)' : ''}
                            </option>)}
                        </select>
                    </label> : <button type="button" className="btn-quiet text-xs" disabled={busy}
                        onClick={loadHistory}>Show versions</button>)}
                </>}
                <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={refresh}>Refresh library</button>
            </div>
        </details>
        {error && <p className="text-xs text-danger" role="alert">{error}</p>}
        {message && <p className="text-xs text-muted" role="status">{message}</p>}
    </section>;
}
