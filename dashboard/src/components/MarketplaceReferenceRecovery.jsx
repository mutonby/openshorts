import { useState } from 'react';

export default function MarketplaceReferenceRecovery({ kind, path, busy, onUpdate }) {
    const [reference, setReference] = useState('');
    const types = {
        checkout: { field: 'session_id', prefix: 'cs_', label: 'Checkout session ID' },
        transfer: { field: 'transfer_id', prefix: 'tr_', label: 'Transfer ID' },
        account: { field: 'account_id', prefix: 'acct_', label: 'Connected account ID' },
    };
    const type = types[kind];
    async function submit(event) {
        event.preventDefault();
        if (await onUpdate(path, 'POST', { [type.field]: reference.trim() })) setReference('');
    }
    return <details className="text-xs text-muted space-y-2">
        <summary className="cursor-pointer">Recover using a known provider {kind} ID</summary>
        <p className="mt-2">Use the ID of the existing operation from the provider dashboard. The server verifies its campaign, account, amount, and mode before linking it.</p>
        <form onSubmit={submit} className="space-y-2 mt-2">
            <label className="block text-sm text-ink2">{type.label}
                <input className="input-field mt-1" required maxLength={200} pattern={`${type.prefix}[A-Za-z0-9_]+`} placeholder={`${type.prefix}…`}
                    value={reference} disabled={busy} onChange={(event) => setReference(event.target.value)} />
            </label>
            <button type="submit" className="btn-quiet text-xs" disabled={busy}>Reconcile known {kind}</button>
        </form>
    </details>;
}
