import { useState } from 'react';
import { marketplaceMoney as money, marketplaceProviderUrl, marketplaceRequestId, marketplaceCurrencyScale } from '../lib/creatorMarketplace';
import MarketplaceReferenceRecovery from './MarketplaceReferenceRecovery';

const FUNDING_LABELS = { creating: 'Creating checkout', open: 'Checkout awaiting payment', unconfirmed: 'Checkout creation needs reconciliation',
    credited: 'Payment verified', expired: 'Checkout expired', refunded: 'Refund verified', partially_refunded: 'Partial refund verified',
    abandoned: 'Abandoned after review (no checkout was created)' };

export default function MarketplaceFundingPanel({ campaign, funding, enabled, disabledReason, busy, onUpdate }) {
    const outstanding = funding.filter((record) => ['creating', 'open', 'unconfirmed'].includes(record.status))
        .reduce((total, record) => total + record.amount_cents, 0);
    const remaining = Math.max(0, campaign.budget_cents - Number(campaign.funded_cents || 0) - outstanding);
    const scale = marketplaceCurrencyScale(campaign.currency);
    const [amount, setAmount] = useState(remaining > 0 ? String(remaining / scale) : '');
    const [requestId, setRequestId] = useState(marketplaceRequestId);
    const [error, setError] = useState('');
    const [checkout, setCheckout] = useState('');

    async function create(event) {
        event.preventDefault();
        const cents = Math.round(Number(amount) * scale);
        if (!Number.isFinite(cents) || cents < 1 || cents > remaining) {
            setError('Choose an amount within the remaining campaign budget.'); return;
        }
        setError('');
        const result = await onUpdate(`/campaigns/${encodeURIComponent(campaign.id)}/fund`, 'POST', { amount_cents: cents, request_id: requestId });
        if (result) setCheckout(marketplaceProviderUrl((result.funding || result).checkout_url));
    }
    return <section className="card p-4 sm:p-5 space-y-3" aria-label="Campaign funding">
        <h2 className="font-medium text-lg text-ink">Campaign funding</h2>
        <p className="text-sm text-ink2">{money(campaign.funded_cents || 0, campaign.currency)} in verified payments</p>
        {outstanding > 0 && <p className="text-xs text-muted">{money(outstanding, campaign.currency)} is reserved by unverified checkouts.</p>}
        <p className="text-xs text-muted">The budget is a spending limit. Checkout does not count as funding until its payment is verified with the provider.</p>
        {enabled ? <>
            {remaining > 0 && <form onSubmit={create} className="flex flex-wrap items-end gap-3">
                <label className="text-sm text-ink2">Funding amount
                    <input type="number" className="input-field mt-1 max-w-44" required min={1 / scale} max={remaining / scale} step={1 / scale}
                        disabled={busy} value={amount} onChange={(event) => {
                            setAmount(event.target.value); setRequestId(marketplaceRequestId()); setCheckout('');
                        }} />
                </label>
                <button type="submit" disabled={busy} className="btn-quiet text-xs">Create secure checkout</button>
            </form>}
            {checkout && <a href={checkout} className="btn-primary text-xs" target="_blank" rel="noreferrer">Continue to provider checkout</a>}
        </> : <p className="text-sm text-muted">{disabledReason || 'Set up the payment provider and portal address to fund campaigns.'}</p>}
        {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        {funding.length > 0 && <ul className="divide-y divide-rule border-t border-rule">{funding.map((record) => {
            const url = marketplaceProviderUrl(record.checkout_url);
            return <li key={record.id} className="py-3 space-y-2">
                <p className="text-sm text-ink2">{money(record.amount_cents, record.currency)} · {FUNDING_LABELS[record.status] || record.status}</p>
                <div className="flex flex-wrap gap-2">
                    {enabled && url && record.status === 'open' && <a className="btn-quiet text-xs" href={url} target="_blank" rel="noreferrer">Open checkout</a>}
                    {enabled && record.status !== 'creating' && <button type="button" className="btn-ghost text-xs" disabled={busy}
                        onClick={() => onUpdate(`/funding/${encodeURIComponent(record.id)}/sync`, 'POST', {})}>Verify payment status</button>}
                    {enabled && ['creating', 'unconfirmed'].includes(record.status) && record.request_id && <button type="button" className="btn-quiet text-xs" disabled={busy}
                        onClick={() => onUpdate(`/campaigns/${encodeURIComponent(campaign.id)}/fund`, 'POST', {
                            amount_cents: record.amount_cents, request_id: record.request_id,
                        })}>Reconcile checkout creation</button>}
                </div>
                {enabled && ['creating', 'unconfirmed'].includes(record.status) && <MarketplaceReferenceRecovery
                    kind="checkout" path={`/funding/${encodeURIComponent(record.id)}/reconcile`} busy={busy} onUpdate={onUpdate} />}
            </li>;
        })}</ul>}
    </section>;
}
