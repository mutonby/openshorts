import { useState } from 'react';
import { ExternalLink, Settings } from 'lucide-react';
import { marketplacePortalUrl } from '../lib/creatorMarketplace';
import MarketplaceReferenceRecovery from './MarketplaceReferenceRecovery';

export default function MarketplaceOwnerSetup({ settings, capabilities, creators = [], busy, onUpdate, onSettings }) {
    const [enabled, setEnabled] = useState(Boolean(settings.public_enabled));
    const [origin, setOrigin] = useState(settings.public_base_url || '');
    const [country, setCountry] = useState(settings.default_country || '');
    const [native, setNative] = useState(Boolean(settings.native_enabled));
    const [automatic, setAutomatic] = useState(Boolean(settings.auto_transfers_enabled));
    const [recoveryCreator, setRecoveryCreator] = useState('');
    const portal = settings.public_enabled && marketplacePortalUrl(settings.public_base_url);
    async function submit(event) {
        event.preventDefault();
        await onUpdate('/settings', 'PUT', { public_enabled: enabled, public_base_url: origin.trim(), default_country: country.trim().toUpperCase(),
            native_enabled: native, auto_transfers_enabled: native && automatic });
    }
    return <section className="card p-4 sm:p-5 space-y-4" aria-label="Creator marketplace setup">
        <div className="flex flex-wrap gap-2 items-start justify-between">
            <div><h2 className="text-lg font-medium text-ink">Creator portal and transfers</h2>
                <p className="mt-1 text-sm text-muted">Choose when creators can register and submit to funded campaigns.</p></div>
            <div className="flex flex-wrap gap-2">
                {portal && <a className="btn-quiet text-xs" href={portal} target="_blank" rel="noreferrer">
                    <ExternalLink size={14} aria-hidden="true" /> Open creator portal
                </a>}
                {onSettings && <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={onSettings}>
                    <Settings size={14} aria-hidden="true" /> Payment provider settings
                </button>}
            </div>
        </div>
        <form className="space-y-3" onSubmit={submit}>
            <fieldset className="space-y-3" disabled={busy}>
                <label className="flex gap-2 items-start text-sm text-ink2">
                    <input type="checkbox" className="accent-brass mt-1" checked={enabled}
                        onChange={(event) => setEnabled(event.target.checked)} />
                    Enable the creator portal
                </label>
                <label className="flex gap-2 items-start text-sm text-ink2">
                    <input type="checkbox" className="accent-brass mt-1" checked={native}
                        onChange={(event) => { setNative(event.target.checked); if (!event.target.checked) setAutomatic(false); }} />
                    Enable source campaign clipping, posting, and view-based rewards
                </label>
                {capabilities.auto_transfers_supported && <label className="flex gap-2 items-start text-sm text-ink2">
                    <input type="checkbox" className="accent-brass mt-1" checked={automatic && native} disabled={!native}
                        onChange={(event) => setAutomatic(event.target.checked)} />
                    <span>Allow automatic provider transfers for eligible source campaign rewards
                        <span className="block mt-1 text-xs text-muted">Applies the campaign hold period and minimum payout. Eligible rewards transfer to creators’ connected provider balances.</span>
                    </span>
                </label>}
                <div className="grid sm:grid-cols-[minmax(0,1fr)_12rem] gap-3">
                    <label className="text-sm text-ink2">Creator portal address
                        <input className="input-field mt-1" type="url" required={enabled} maxLength={2083} value={origin}
                            placeholder="https://creators.example.com" onChange={(event) => setOrigin(event.target.value)} />
                        <span className="block mt-1 text-xs text-muted">Use the separate creator service’s address. Keep the owner dashboard private.</span>
                    </label>
                    <label className="text-sm text-ink2">Payout account country
                        <input className="input-field mt-1" maxLength={2} pattern="[A-Za-z]{2}|" value={country}
                            onChange={(event) => setCountry(event.target.value.toUpperCase())} />
                        <span className="block mt-1 text-xs text-muted">Two-letter country supported by the provider; required for account onboarding.</span>
                    </label>
                </div>
                <button type="submit" className="btn-quiet text-xs">Save marketplace setup</button>
            </fieldset>
        </form>
        <p className="text-xs text-muted">
            {capabilities.funding ? 'Provider funding is configured. Complete checkout, then verify the payment before offering funded rewards.'
                : 'Provider funding and transfers need a configured payment provider and creator portal address. The local ledger remains available.'}
        </p>
        {capabilities.test_mode && <p className="text-sm text-warn">Payment provider test mode is active. Test payments and transfers do not move real funds.</p>}
        {capabilities.transfers && creators.length > 0 && <details className="border-t border-rule pt-3 text-sm text-muted">
            <summary className="cursor-pointer">Recover interrupted creator payout onboarding</summary>
            <label className="block mt-3 text-sm text-ink2">Creator account to recover
                <select className="input-field mt-1" value={recoveryCreator} disabled={busy} onChange={(event) => setRecoveryCreator(event.target.value)}>
                    <option value="">Choose a creator</option>
                    {creators.map((creator) => <option value={creator.id} key={creator.id}>{creator.display_name || creator.username}</option>)}
                </select>
            </label>
            {recoveryCreator && <MarketplaceReferenceRecovery key={recoveryCreator} kind="account" busy={busy} onUpdate={onUpdate}
                path={`/creators/${encodeURIComponent(recoveryCreator)}/payout-account/reconcile`} />}
        </details>}
    </section>;
}
