import { useCallback, useEffect, useRef, useState } from 'react';
import { Plus, RefreshCw, Users } from 'lucide-react';
import { apiJson } from '../lib/api';
import { platformLabel, platformOptions } from '../lib/socialPlatforms';
import MarketplaceSubmissionReview from './MarketplaceSubmissionReview';
import SegmentedControl from './ui/SegmentedControl';
import MarketplaceOwnerSetup from './MarketplaceOwnerSetup';
import MarketplaceFundingPanel from './MarketplaceFundingPanel';
import MarketplaceBatchTransfers from './MarketplaceBatchTransfers';
import MarketplaceRewardPolicyEditor from './MarketplaceRewardPolicyEditor';
import MarketplaceNativeReview from './MarketplaceNativeReview';
import { marketplaceMoney as money, marketplaceCurrencyScale } from '../lib/creatorMarketplace';
import { plainError } from '../lib/errors';
import { canAbandonFunding, canReleasePayout, mergeOverview, nextOffset, normaliseOverview, reviewBody, reviewProblem, truncationNotes, REASON_MAX } from '../lib/marketplaceReview';

const MARKETPLACE = '/api/local/marketplace';
const PLATFORMS = platformOptions();
const EMPTY = { campaigns: [], submissions: [], earnings: [], payouts: [], creators: [], funding: [], settings: null, capabilities: {} };
const CAMPAIGN_COLLECTIONS = ['submissions', 'earnings', 'payouts', 'funding'];

function CampaignForm({ busy, onCreate }) {
    const [title, setTitle] = useState('');
    const [brief, setBrief] = useState('');
    const [platforms, setPlatforms] = useState([]);
    const [reward, setReward] = useState('');
    const [budget, setBudget] = useState('');
    const [currency, setCurrency] = useState('USD');
    const [publicCampaign, setPublicCampaign] = useState(false);
    const [rewardPolicy, setRewardPolicy] = useState(null);
    const [error, setError] = useState('');
    const scale = marketplaceCurrencyScale(currency);

    async function create(event) {
        event.preventDefault();
        const reward_cents = Math.round(Number(reward) * scale);
        const budget_cents = Math.round(Number(budget) * scale);
        if (!title.trim() || !brief.trim() || !platforms.length) {
            setError('Enter a title and brief, then choose at least one platform.');
            return;
        }
        if (reward_cents > budget_cents) {
            setError('The budget must cover at least one reward.');
            return;
        }
        if (rewardPolicy && platforms.some((id) => !['youtube', 'instagram', 'tiktok'].includes(id))) {
            setError('Source campaigns support YouTube, Instagram, and TikTok.');
            return;
        }
        setError('');
        await onCreate({ title: title.trim(), brief: brief.trim(), platforms, reward_cents, budget_cents,
            currency: currency.trim().toLowerCase(), public: publicCampaign, reward_policy: rewardPolicy });
    }

    return (
        <form className="card p-4 sm:p-6 space-y-3" onSubmit={create}>
            <h2 className="text-lg font-medium text-ink">New campaign</h2>
            <label className="block text-sm text-ink2">Title
                <input className="input-field mt-1" required maxLength={180} value={title}
                    disabled={busy} onChange={(event) => setTitle(event.target.value)} />
            </label>
            <label className="block text-sm text-ink2">Campaign brief
                <textarea className="input-field mt-1" rows={4} required maxLength={10000} value={brief}
                    disabled={busy} onChange={(event) => setBrief(event.target.value)} />
            </label>
            <fieldset className="space-y-2" disabled={busy}>
                <legend className="text-sm text-ink2 mb-1">Eligible platforms</legend>
                <SegmentedControl multi options={PLATFORMS} value={platforms} onChange={setPlatforms} />
            </fieldset>
            <div className="grid gap-3 sm:grid-cols-3">
                <label className="text-sm text-ink2">Reward per approved post
                    <input className="input-field mt-1" required type="number" min={1 / scale} max={100000000 / scale} step={1 / scale} value={reward}
                        disabled={busy} onChange={(event) => setReward(event.target.value)} />
                </label>
                <label className="text-sm text-ink2">Budget limit
                    <input className="input-field mt-1" required type="number" min={1 / scale} max={100000000 / scale} step={1 / scale} value={budget}
                        disabled={busy} onChange={(event) => setBudget(event.target.value)} />
                </label>
                <label className="text-sm text-ink2">Currency code
                    <input className="input-field mt-1" required pattern="[A-Za-z]{3}" maxLength={3} value={currency}
                        disabled={busy} onChange={(event) => setCurrency(event.target.value)} />
                </label>
            </div>
            <label className="flex items-start gap-2 text-sm text-ink2">
                <input type="checkbox" className="accent-brass mt-1" checked={publicCampaign} disabled={busy}
                    onChange={(event) => setPublicCampaign(event.target.checked)} />
                Offer this campaign in the creator portal after verified funding
            </label>
            <MarketplaceRewardPolicyEditor value={rewardPolicy} currency={currency} onChange={setRewardPolicy} disabled={busy} />
            {rewardPolicy && <p className="text-xs text-muted">Source campaigns support YouTube, Instagram, and TikTok. Choose only these platforms above.</p>}
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
            <button type="submit" className="btn-primary" disabled={busy}>Create campaign</button>
        </form>
    );
}

function SubmissionForm({ selected, busy, onSubmitPost }) {
    const [url, setUrl] = useState('');
    const [platform, setPlatform] = useState(selected.platforms[0] || '');
    const [note, setNote] = useState('');

    async function submit(event) {
        event.preventDefault();
        if (await onSubmitPost({ post_url: url.trim(), platform, note: note.trim() })) {
            setUrl('');
            setNote('');
        }
    }

    return (
        <form className="card p-4 sm:p-6 space-y-3" onSubmit={submit}>
            <h2 className="text-lg font-medium text-ink">Submit a published clip</h2>
            <div className="grid gap-3 sm:grid-cols-[2fr_1fr]">
                <label className="text-sm text-ink2">Public post URL
                    <input className="input-field mt-1" type="url" required pattern="https://.+" maxLength={2083}
                        value={url} disabled={busy} onChange={(event) => setUrl(event.target.value)} />
                </label>
                <label className="text-sm text-ink2">Platform
                    <select className="input-field mt-1" required value={platform} disabled={busy}
                        onChange={(event) => setPlatform(event.target.value)}>
                        {selected.platforms.map((id) => <option value={id} key={id}>{platformLabel(id)}</option>)}
                    </select>
                </label>
            </div>
            <label className="block text-sm text-ink2">Submission note
                <textarea className="input-field mt-1" rows={2} maxLength={4000} value={note} disabled={busy}
                    onChange={(event) => setNote(event.target.value)} />
            </label>
            <button type="submit" className="btn-quiet" disabled={busy}>Submit post</button>
        </form>
    );
}

function MoneyLedger({ campaign, payouts }) {
    const owed = Math.max(0, campaign.committed_cents - campaign.settled_cents);
    return (
        <section className="card p-4 sm:p-5 space-y-3" aria-label="Campaign earnings">
            <h2 className="text-lg text-ink font-medium">Earnings and receipts</h2>
            <dl className="grid gap-3 sm:grid-cols-2 text-sm">
                <div><dt className="text-muted">Rewards owed</dt><dd className="text-ink font-medium">{money(owed, campaign.currency)}</dd></div>
                <div><dt className="text-muted">Settlements recorded</dt><dd className="text-ink font-medium">{money(campaign.settled_cents, campaign.currency)}</dd></div>
            </dl>
            {payouts.length > 0 && (
                <ul className="divide-y divide-rule border-t border-rule">
                    {payouts.map((receipt) => (
                        <li className="flex flex-wrap justify-between gap-2 py-2 text-sm" key={receipt.id}>
                            <span className="min-w-0">
                                <span className="block text-ink break-all">{receipt.reference || receipt.provider_reference || 'Provider transfer'}</span>
                                {receipt.note && <span className="block text-xs text-muted break-words">{receipt.note}</span>}
                                {receipt.method === 'stripe_connect' && <span className="block text-xs text-muted">
                                    {receipt.status === 'transferred' ? 'Transferred to creator balance; bank settlement is separate'
                                        : receipt.status === 'unconfirmed' ? 'Provider response needs reconciliation'
                                        : receipt.status === 'released' ? 'Released after review; its rewards are owed again' : 'Transfer in progress'}
                                </span>}
                            </span>
                            <span className="shrink-0 text-ink2">{money(receipt.campaign_allocations?.[campaign.id] ?? receipt.amount_cents, receipt.currency)}</span>
                        </li>
                    ))}
                </ul>
            )}
        </section>
    );
}

function Truncated({ notes, busy, onMore, label = 'Load more' }) {
    if (!notes.length) return null;
    return <div className="space-y-1 text-xs text-muted" role="status">
        {notes.map((note) => <p key={note.name}>{note.text}</p>)}
        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={onMore}>{label}</button>
    </div>;
}

// A refused provider payout or a funding request with no checkout: the owner
// checks the provider dashboard, then releases or abandons it with a reason
// (audit F-09). The server re-checks everything and answers 409 or 502 with
// its reason, which is shown as is.
function ReviewAction({ item, busy, onSend }) {
    const [open, setOpen] = useState(false);
    const [reviewed, setReviewed] = useState(false);
    const [reason, setReason] = useState('');
    const problem = reviewProblem({ reviewed, reason });
    async function send(event) {
        event.preventDefault();
        if (problem) return;
        if (await onSend(item, reviewBody(reason))) setOpen(false);
    }
    if (!open) {
        return <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setOpen(true)}>{item.action}</button>;
    }
    return <form className="w-full space-y-2 rounded-input border border-rule p-3" onSubmit={send}>
        <p className="text-xs text-ink2">{item.explain}</p>
        <label className="flex items-start gap-2 text-xs text-ink2">
            <input type="checkbox" className="accent-brass mt-0.5" checked={reviewed} disabled={busy}
                onChange={(event) => setReviewed(event.target.checked)} />
            I checked this in the provider dashboard
        </label>
        <label className="block text-xs text-ink2">Reason (kept with the record)
            <textarea className="input-field mt-1" rows={2} maxLength={REASON_MAX} value={reason} disabled={busy}
                onChange={(event) => setReason(event.target.value)} />
        </label>
        {problem && <p className="text-xs text-muted">{problem}</p>}
        <div className="flex gap-2">
            <button type="submit" className="btn-primary text-xs" disabled={busy || Boolean(problem)}>{item.action}</button>
            <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => setOpen(false)}>Cancel</button>
        </div>
    </form>;
}

function ReviewQueue({ payouts, funding, campaigns, busy, onUpdate }) {
    const now = Date.now();
    const title = (id) => campaigns.find((campaign) => campaign.id === id)?.title || 'Campaign';
    const items = [
        ...payouts.filter((payout) => canReleasePayout(payout, now)).map((payout) => ({
            key: `payout-${payout.id}`, id: payout.id, path: `/payouts/${encodeURIComponent(payout.id)}/release`,
            what: `${money(payout.amount_cents, payout.currency)} provider payout · ${payout.batch ? 'batch' : title(payout.campaign_id)} · ${payout.status}`,
            action: 'Release after review',
            explain: 'Releasing returns its rewards to "owed" and frees the campaign reservation. The server first asks the provider; if a transfer exists, that transfer is recorded instead.',
        })),
        ...funding.filter((record) => canAbandonFunding(record, now)).map((record) => ({
            key: `funding-${record.id}`, id: record.id, path: `/funding/${encodeURIComponent(record.id)}/abandon`,
            what: `${money(record.amount_cents, record.currency)} funding request · ${title(record.campaign_id)} · no checkout created`,
            action: 'Abandon',
            explain: 'Abandoning stops this request counting against the campaign budget. It is refused while the request could still be retried (about a day after it started).',
        })),
    ];
    if (!items.length) return null;
    return <section className="card p-4 space-y-3" aria-label="Needs your review">
        <h2 className="text-lg text-ink font-medium">Needs your review</h2>
        <ul className="divide-y divide-rule">
            {items.map((item) => <li key={item.key} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm">
                <span className="text-ink2 min-w-0 break-words">{item.what}</span>
                <ReviewAction item={item} busy={busy} onSend={(entry, body) => onUpdate(entry.path, 'POST', body)} />
            </li>)}
        </ul>
    </section>;
}

function CampaignPolicy({ campaign, busy, onUpdate }) {
    const [rules, setRules] = useState(campaign.reward_policy);
    async function save(event) {
        event.preventDefault();
        await onUpdate(`/native/campaigns/${encodeURIComponent(campaign.id)}/policy`, 'PUT', rules);
    }
    return <form className="card p-4 space-y-3" onSubmit={save}>
        <h2 className="text-lg text-ink font-medium">Source and reward terms</h2>
        <MarketplaceRewardPolicyEditor value={rules} currency={campaign.currency} onChange={setRules} disabled={busy} />
        <button type="submit" className="btn-quiet text-xs" disabled={busy || !rules}>Save source campaign terms</button>
        <p className="text-xs text-muted">The server prevents source and reward terms from changing after creators start using this campaign.</p>
    </form>;
}

function dedupe(records) {
    const seen = new Set();
    return records.filter((record) => record && !seen.has(record.id) && seen.add(record.id));
}

export default function LocalMarketplaceTab({ onSettings }) {
    const [data, setData] = useState(null);
    const [selectedId, setSelectedId] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    // The selected campaign's own records (?campaign_id=), complete up to a
    // page each, instead of whatever part of it the newest 500 overall held.
    const [scoped, setScoped] = useState(null);
    const requestSequence = useRef(0);
    const scopedSequence = useRef(0);
    const { campaigns, creators, settings, capabilities } = data || EMPTY;
    const scopedData = scoped && scoped.campaignId === selectedId ? scoped.data : null;
    const { submissions, earnings, payouts, funding } = scopedData || data || EMPTY;
    const selected = scopedData?.campaigns.find((campaign) => campaign.id === selectedId)
        || campaigns.find((campaign) => campaign.id === selectedId);
    const fundingCurrencyAllowed = selected && (Array.isArray(capabilities.funding_currencies)
        ? capabilities.funding_currencies.includes(selected.currency.toLowerCase()) : marketplaceCurrencyScale(selected.currency) === 100);
    const activeSubmissions = submissions.filter((submission) => submission.campaign_id === selectedId && !submission.native);
    const activeEarnings = earnings.filter((entry) => entry.campaign_id === selectedId);
    const activeEarningIds = new Set(activeEarnings.map((entry) => entry.submission_id));
    const activePayouts = payouts.filter((receipt) => receipt.campaign_id === selectedId || activeEarningIds.has(receipt.submission_id)
        || receipt.campaign_allocations?.[selectedId] != null);

    const loadCampaign = useCallback(async (campaignId, { signal, more = null } = {}) => {
        if (!campaignId) { setScoped(null); return; }
        const current = ++scopedSequence.current;
        const query = new URLSearchParams({ campaign_id: campaignId });
        if (more) query.set('offset', String(nextOffset(more)));
        try {
            const result = normaliseOverview(await apiJson(`${MARKETPLACE}?${query}`, { signal }));
            if (signal?.aborted || current !== scopedSequence.current) return;
            setScoped({ campaignId, data: more ? mergeOverview(more, result) : result });
        } catch (failure) {
            if (signal?.aborted || current !== scopedSequence.current) return;
            console.error('Marketplace: loading the campaign records failed', failure);
            setError(plainError(failure, "Could not load this campaign's records."));
        }
    }, []);

    const refresh = useCallback(async (signal, { more = null } = {}) => {
        const current = ++requestSequence.current;
        try {
            const result = normaliseOverview(await apiJson(more ? `${MARKETPLACE}?offset=${nextOffset(more)}` : MARKETPLACE, { signal }));
            if (!signal?.aborted && current === requestSequence.current) setData({ ...EMPTY, ...(more ? mergeOverview(more, result) : result) });
        } catch (failure) {
            if (!signal?.aborted && current === requestSequence.current) {
                console.error('Marketplace: loading the overview failed', failure);
                setError(plainError(failure, 'Could not load campaigns.'));
            }
        }
    }, []);

    useEffect(() => {
        const controller = new AbortController();
        refresh(controller.signal);
        return () => controller.abort();
    }, [refresh]);

    useEffect(() => {
        const controller = new AbortController();
        loadCampaign(selectedId, { signal: controller.signal });
        return () => controller.abort();
    }, [selectedId, loadCampaign]);

    const reloadAll = () => Promise.all([refresh(), loadCampaign(selectedId)]);

    async function update(path, method, body) {
        if (busy) return null;
        setBusy(true);
        setError('');
        requestSequence.current += 1;
        try {
            const response = await apiJson(`${MARKETPLACE}${path}`, {
                method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
            });
            await reloadAll();
            return response;
        } catch (failure) {
            console.error(`Marketplace: ${method} ${path} failed`, failure);
            await reloadAll();
            setError(plainError(failure, 'Could not save the marketplace change.'));
            return null;
        } finally {
            setBusy(false);
        }
    }

    return (
        <div className="h-full overflow-y-auto p-4 sm:p-8 custom-scrollbar">
            <div className="max-w-6xl mx-auto space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                        <h1 className="font-display text-2xl text-ink flex items-center gap-2">
                            <Users className="text-brass" size={21} aria-hidden="true" /> Campaign marketplace
                        </h1>
                        <p className="mt-1 text-sm text-muted">Manage briefs, review submitted posts, and record rewards in the local ledger.</p>
                    </div>
                    <button type="button" className="btn-quiet" disabled={busy} onClick={() => { setError(''); reloadAll(); }}>
                        <RefreshCw size={14} aria-hidden="true" /> Refresh
                    </button>
                </div>
                {!data && !error && <p className="text-sm text-muted" role="status">Loading campaigns…</p>}
                {error && <p className="text-sm text-danger" role="alert">{error}</p>}
                {capabilities.notice && <p className="text-sm text-muted">{capabilities.notice}</p>}
                {settings && <MarketplaceOwnerSetup key={JSON.stringify(settings)} settings={settings} capabilities={capabilities}
                    creators={creators} busy={busy} onUpdate={update} onSettings={onSettings} />}
                {data && <ReviewQueue busy={busy} onUpdate={update} campaigns={campaigns}
                    payouts={dedupe([...(data.payouts || []), ...(scopedData?.payouts || [])])}
                    funding={dedupe([...(data.funding || []), ...(scopedData?.funding || [])])} />}
                {settings?.native_enabled && capabilities.transfers && <MarketplaceBatchTransfers creators={creators} earnings={data?.earnings || []}
                    campaigns={campaigns} payouts={data?.payouts || []} currencies={capabilities.funding_currencies || []} busy={busy} onUpdate={update} />}
                {data && (
                    <div className="grid lg:grid-cols-[16rem_minmax(0,1fr)] gap-5 items-start">
                        <section className="card p-3 space-y-2" aria-label="Campaigns">
                            <button type="button" className="btn-quiet w-full" disabled={busy}
                                onClick={() => { setSelectedId(''); setError(''); }}>
                                <Plus size={15} aria-hidden="true" /> New campaign
                            </button>
                            {campaigns.map((campaign) => (
                                <button type="button" key={campaign.id} disabled={busy} aria-pressed={selectedId === campaign.id}
                                    className={`w-full text-left rounded-input border p-2.5 ${selectedId === campaign.id ? 'border-brass bg-paper3' : 'border-rule'}`}
                                    onClick={() => { setSelectedId(campaign.id); setError(''); }}>
                                    <span className="block text-sm text-ink break-words">{campaign.title}</span>
                                    <span className="block text-xs text-muted capitalize">{campaign.status}</span>
                                </button>
                            ))}
                            <Truncated notes={truncationNotes(data, ['campaigns'])} busy={busy}
                                onMore={() => { setError(''); refresh(undefined, { more: data }); }} />
                        </section>
                        {!selected ? (
                            <CampaignForm busy={busy} onCreate={async (payload) => {
                                const campaign = await update('/campaigns', 'POST', payload);
                                if (campaign?.id) setSelectedId(campaign.id);
                            }} />
                        ) : (
                            <div className="space-y-4 min-w-0">
                                <section className="card p-4 sm:p-5 space-y-3">
                                    <div className="flex flex-wrap justify-between items-start gap-2">
                                        <h2 className="font-medium text-lg text-ink break-words">{selected.title}</h2>
                                        <button type="button" disabled={busy} className="btn-quiet text-xs"
                                            onClick={() => update(`/campaigns/${encodeURIComponent(selected.id)}`, 'PATCH',
                                                { status: selected.status === 'open' ? 'closed' : 'open' })}>
                                            {selected.status === 'open' ? 'Close campaign' : 'Reopen campaign'}
                                        </button>
                                    </div>
                                    <p className="text-sm text-ink2 whitespace-pre-wrap">{selected.brief}</p>
                                    <p className="text-xs text-muted">{selected.platforms.map(platformLabel).join(' · ')}</p>
                                    <p className="text-sm text-ink2">
                                        {selected.reward_policy?.mode === 'cpm'
                                            ? `${money(selected.reward_policy.rate_cents_per_1000, selected.currency)} per 1,000 eligible views`
                                            : `${money(selected.reward_cents, selected.currency)} per approved post`}
                                        {' · '}{money(selected.budget_cents - selected.committed_cents, selected.currency)} of {money(selected.budget_cents, selected.currency)} budget available
                                    </p>
                                    {scopedData && <Truncated notes={truncationNotes(scopedData, CAMPAIGN_COLLECTIONS)} busy={busy}
                                        label="Load more for this campaign" onMore={() => { setError(''); loadCampaign(selectedId, { more: scopedData }); }} />}
                                    {settings && <label className="flex items-start gap-2 text-sm text-ink2">
                                        <input type="checkbox" className="accent-brass mt-1" checked={Boolean(selected.public)} disabled={busy}
                                            onChange={(event) => update(`/campaigns/${encodeURIComponent(selected.id)}`, 'PATCH', { public: event.target.checked })} />
                                        Offer in creator portal when open and funded
                                    </label>}
                                </section>
                                {settings && <MarketplaceFundingPanel key={selected.id} campaign={selected}
                                    funding={funding.filter((record) => record.campaign_id === selectedId)} enabled={capabilities.funding === true && fundingCurrencyAllowed}
                                    disabledReason={!fundingCurrencyAllowed ? 'Provider funding is not available for this currency. You can still use the local ledger.' : undefined}
                                    busy={busy} onUpdate={update} />}
                                {selected.reward_policy && <CampaignPolicy key={selected.id} campaign={selected} busy={busy} onUpdate={update} />}
                                {selected.reward_policy && <MarketplaceNativeReview campaign={selected} creators={creators} busy={busy} onUpdate={update} />}
                                {selected.status === 'open' && !selected.reward_policy && (
                                    <SubmissionForm key={selected.id} selected={selected} busy={busy}
                                        onSubmitPost={(body) => update(`/campaigns/${encodeURIComponent(selected.id)}/submissions`, 'POST', body)} />
                                )}
                                <section className="card" aria-label="Campaign submissions">
                                    <h2 className="border-b border-rule p-4 text-lg text-ink font-medium">Submissions</h2>
                                    {activeSubmissions.length === 0 && <p className="p-4 text-sm text-muted">No submitted posts.</p>}
                                    {activeSubmissions.map((submission) => (
                                        <MarketplaceSubmissionReview key={submission.id} submission={submission} busy={busy}
                                            canRecordMetrics={capabilities.manual_metrics === true && !submission.native && !submission.tracked_post_id}
                                            canRecordReceipt={capabilities.manual_settlement === true && !submission.native && !submission.tracked_post_id}
                                            canTransfer={capabilities.transfers === true && fundingCurrencyAllowed && !submission.native && !submission.tracked_post_id}
                                            nativeReward={Boolean(submission.native || submission.tracked_post_id)}
                                            payout={activePayouts.find((entry) => entry.submission_id === submission.id && entry.method === 'stripe_connect')}
                                            earning={activeEarnings.find((entry) => entry.submission_id === submission.id)}
                                            onUpdate={update} formatMoney={money} />
                                    ))}
                                </section>
                                <MoneyLedger campaign={selected} earnings={activeEarnings} payouts={activePayouts} />
                            </div>
                        )}
                    </div>
                )}
            </div>
        </div>
    );
}
