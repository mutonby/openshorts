import { useState } from 'react';
import { marketplaceMoney as money } from '../lib/creatorMarketplace';
import MarketplaceReferenceRecovery from './MarketplaceReferenceRecovery';

export default function MarketplaceBatchTransfers({ creators, earnings, campaigns, payouts, currencies, busy, onUpdate }) {
    const [creatorId, setCreatorId] = useState('');
    const [currency, setCurrency] = useState(currencies[0] || 'usd');
    const [quote, setQuote] = useState(null);
    const creator = creators.find((item) => item.id === (quote?.creator_id || creatorId));
    const existing = quote && payouts.find((payout) => payout.quote_id === quote.id);
    const expired = quote && new Date(quote.expires_at).getTime() <= Date.now();
    async function preview(event) {
        event.preventDefault();
        const result = await onUpdate('/payout-quotes', 'POST', { creator_id: creatorId, currency });
        if (result) setQuote(result.quote || result);
    }
    async function confirm() {
        const result = await onUpdate(`/payout-quotes/${encodeURIComponent(quote.id)}/confirm`, 'POST', {});
        if (result?.payout) setQuote(null);
    }
    const pending = payouts.filter((payout) => payout.method === 'stripe_connect' && payout.quote_id
        && ['pending', 'unconfirmed'].includes(payout.status));
    return <section className="card p-4 sm:p-5 space-y-4" aria-label="Eligible creator transfers">
        <div><h2 className="text-lg font-medium text-ink">Eligible creator transfers</h2>
            <p className="mt-1 text-sm text-muted">Preview the exact eligible rewards for one creator and currency. The quote applies hold periods and the minimum payout threshold.</p></div>
        <form onSubmit={preview} className="flex flex-wrap gap-3 items-end">
            <label className="text-sm text-ink2">Creator
                <select className="input-field mt-1 min-w-48" value={creatorId} required disabled={busy}
                    onChange={(event) => { setCreatorId(event.target.value); setQuote(null); }}>
                    <option value="">Choose a creator</option>
                    {creators.map((item) => <option value={item.id} key={item.id}>{item.display_name || item.username}</option>)}
                </select>
            </label>
            <label className="text-sm text-ink2">Transfer currency
                <select className="input-field mt-1" value={currency} required disabled={busy}
                    onChange={(event) => { setCurrency(event.target.value); setQuote(null); }}>
                    {currencies.map((value) => <option key={value} value={value}>{value.toUpperCase()}</option>)}
                </select>
            </label>
            <button type="submit" className="btn-quiet text-xs" disabled={busy || !creatorId}>Preview eligible transfer</button>
        </form>
        {quote && <div className="rounded-input border border-rule p-4 space-y-3" aria-label="Transfer quote">
            <p className="text-sm text-ink">Transfer <strong>{money(quote.amount_cents, quote.currency)}</strong> to{' '}
                <strong>{creator?.display_name || creator?.username || 'the selected creator'}</strong>’s connected provider balance.</p>
            <p className="text-xs text-muted">This quote contains exactly {quote.earning_ids.length} rewards and expires {new Date(quote.expires_at).toLocaleString()}. New rewards will need another quote.</p>
            <details className="text-sm text-ink2"><summary className="cursor-pointer">Included rewards</summary>
                <ul className="mt-2 divide-y divide-rule">{quote.earning_ids.map((id) => {
                    const earning = earnings.find((item) => item.id === id);
                    const campaign = campaigns.find((item) => item.id === earning?.campaign_id);
                    return <li className="py-2" key={id}>{campaign?.title || 'Campaign reward'}
                        {earning && <span> · {money(earning.amount_cents, earning.currency)}</span>}</li>;
                })}</ul>
            </details>
            <p className="text-xs text-muted">This transfers the quoted amount to the creator’s provider balance. Bank settlement is handled separately.</p>
            {existing ? <p className="text-sm text-muted">This transfer has started. Reconcile its existing record below.</p> : expired ? <p className="text-sm text-warn">This quote expired. Preview a fresh quote before confirming.</p> : <button type="button" className="btn-primary text-xs" disabled={busy} onClick={confirm}>Confirm exact transfer</button>}
            <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => setQuote(null)}>Dismiss quote</button>
        </div>}
        {pending.length > 0 && <div className="border-t border-rule pt-3 space-y-2">
            <h3 className="text-sm text-ink font-medium">Transfers to reconcile</h3>
            {pending.map((payout) => <div className="space-y-2 text-sm" key={payout.id}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                <span>{creators.find((item) => item.id === payout.creator_id)?.display_name || 'Creator'} · {money(payout.amount_cents, payout.currency)}</span>
                <button type="button" className="btn-quiet text-xs" disabled={busy}
                    onClick={() => onUpdate(`/payouts/${encodeURIComponent(payout.id)}/sync`, 'POST', {})}>Reconcile transfer</button>
                </div>
                <MarketplaceReferenceRecovery kind="transfer" path={`/payouts/${encodeURIComponent(payout.id)}/reconcile`} busy={busy} onUpdate={onUpdate} />
            </div>)}
        </div>}
    </section>;
}
