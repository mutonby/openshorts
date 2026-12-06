import { useCallback, useEffect, useRef, useState } from 'react';
import { Trash2 } from 'lucide-react';
import { apiJson } from '../lib/api';

const PATH = '/api/local/caption-vocabulary';

export default function LocalCaptionVocabulary() {
    const [saved, setSaved] = useState(null);
    const [automatic, setAutomatic] = useState(true);
    const [rules, setRules] = useState([]);
    const [saving, setSaving] = useState(false);
    const [reload, setReload] = useState(0);
    const [error, setError] = useState(null);
    const [notice, setNotice] = useState('');
    const nextKey = useRef(0);

    const open = useCallback((data) => {
        setSaved(data);
        setAutomatic(data.automatic);
        setRules(data.rules.map(rule => ({ ...rule, key: nextKey.current++ })));
    }, []);

    useEffect(() => {
        const controller = new AbortController();
        apiJson(PATH, { signal: controller.signal }).then(data => {
            if (!controller.signal.aborted) open(data);
        }).catch(failure => {
            if (!controller.signal.aborted) setError(failure);
        });
        return () => controller.abort();
    }, [open, reload]);

    const draft = rules.map(({ heard, preferred }) => ({ heard, preferred }));
    const dirty = saved && (automatic !== saved.automatic || JSON.stringify(draft) !== JSON.stringify(saved.rules));
    const complete = rules.every(rule => rule.heard.trim() && rule.preferred.trim());

    function refresh() {
        setSaved(null);
        setNotice('');
        setError(null);
        setReload(attempt => attempt + 1);
    }

    function addRule() {
        const key = nextKey.current++;
        setRules(previous => [...previous, { key, heard: '', preferred: '' }]);
        setNotice('');
    }

    function editRule(key, field, value) {
        setRules(previous => previous.map(rule => rule.key === key ? { ...rule, [field]: value } : rule));
        setNotice('');
    }

    async function save(event) {
        event.preventDefault();
        if (!dirty || !complete || saving) return;
        setSaving(true);
        setError(null);
        setNotice('');
        try {
            open(await apiJson(PATH, {
                method: 'PUT', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ revision: saved.revision, automatic, rules: draft }),
            }));
            setNotice('Caption vocabulary saved.');
        } catch (failure) {
            setError(failure);
        } finally {
            setSaving(false);
        }
    }

    return (
        <section className="card p-4 sm:p-6 my-6 space-y-3" aria-label="Caption vocabulary">
            <h2 className="text-base text-ink font-medium">Caption vocabulary</h2>
            <p className="text-sm text-muted">Save recurring corrections for names, terms, and phrases that speech recognition gets wrong.</p>
            {!saved && !error && <p role="status" className="text-sm text-muted">Loading caption vocabulary…</p>}
            {saved && <form onSubmit={save} className="space-y-3">
                <label className="flex items-center gap-2 text-sm text-ink2">
                    <input type="checkbox" className="accent-brass" checked={automatic} disabled={saving}
                        onChange={event => { setAutomatic(event.target.checked); setNotice(''); }} />
                    Apply automatically to new clips
                </label>
                {rules.map((rule, i) => (
                    <fieldset key={rule.key} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-end gap-2" disabled={saving}>
                        <legend className="sr-only">Correction {i + 1}</legend>
                        <label className="text-xs text-ink2">Misheard phrase
                            <input className="input-field mt-1" required maxLength={96} value={rule.heard}
                                onChange={event => editRule(rule.key, 'heard', event.target.value)} />
                        </label>
                        <label className="text-xs text-ink2">Preferred spelling
                            <input className="input-field mt-1" required maxLength={96} value={rule.preferred}
                                onChange={event => editRule(rule.key, 'preferred', event.target.value)} />
                        </label>
                        <button type="button" className="btn-quiet p-2 mb-1" aria-label={`Remove correction ${i + 1}`}
                            onClick={() => { setRules(previous => previous.filter(item => item.key !== rule.key)); setNotice(''); }}>
                            <Trash2 size={16} />
                        </button>
                    </fieldset>
                ))}
                <div className="flex flex-wrap gap-2">
                    <button type="button" className="btn-quiet" disabled={saving || rules.length >= saved.limit} onClick={addRule}>Add correction</button>
                    <button type="submit" className="btn-primary" disabled={saving || !dirty || !complete}>
                        {saving ? 'Saving…' : 'Save vocabulary'}
                    </button>
                </div>
            </form>}
            {notice && <p role="status" className="text-sm text-ok">{notice}</p>}
            {error && <p role="alert" className="text-sm text-danger">{error.detail || 'Could not load or save caption vocabulary.'}</p>}
            {error && (!saved || error.status === 409) && <button type="button" className="btn-quiet" onClick={refresh}>Reload saved vocabulary</button>}
        </section>
    );
}
