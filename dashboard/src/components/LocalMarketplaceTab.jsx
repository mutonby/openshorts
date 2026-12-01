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

const MARKETPLACE = '/api/local/marketplace';
const PLATFORMS = platformOptions();
const EMPTY = { campaigns: [], submissions: [], earnings: [], payouts: [], creators: [], funding: [], settings: null, capabilities: {} };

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
                                    {receipt.status === 'transferred' ? 'Transferred to creator balance; bank settlement is separate' : receipt.status === 'unconfirmed' ? 'Provider response needs reconciliation' : 'Transfer in progress'}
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

export default function LocalMarketplaceTab({ onSettings }) {
    const [data, setData] = useState(null);
    const [selectedId, setSelectedId] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const requestSequence = useRef(0);
    const { campaigns, submissions, earnings, payouts, creators, funding, settings, capabilities } = data || EMPTY;
    const selected = campaigns.find((campaign) => campaign.id === selectedId);
    const fundingCurrencyAllowed = selected && (Array.isArray(capabilities.funding_currencies)
        ? capabilities.funding_currencies.includes(selected.currency.toLowerCase()) : marketplaceCurrencyScale(selected.currency) === 100);
    const activeSubmissions = submissions.filter((submission) => submission.campaign_id === selectedId && !submission.native);
    const activeEarnings = earnings.filter((entry) => entry.campaign_id === selectedId);
    const activeEarningIds = new Set(activeEarnings.map((entry) => entry.submission_id));
    const activePayouts = payouts.filter((receipt) => receipt.campaign_id === selectedId || activeEarningIds.has(receipt.submission_id)
        || receipt.campaign_allocations?.[selectedId] != null);

    const refresh = useCallback(async (signal) => {
        const current = ++requestSequence.current;
        try {
            const result = await apiJson(MARKETPLACE, { signal });
            if (!signal?.aborted && current === requestSequence.current) setData({ ...EMPTY, ...result });
        } catch (failure) {
            if (!signal?.aborted && current === requestSequence.current) setError(failure.detail || 'Could not load campaigns.');
        }
    }, []);

    useEffect(() => {
        const controller = new AbortController();
        refresh(controller.signal);
        return () => controller.abort();
    }, [refresh]);

    async function update(path, method, body) {
        if (busy) return null;
        setBusy(true);
        setError('');
        requestSequence.current += 1;
        try {
            const response = await apiJson(`${MARKETPLACE}${path}`, {
                method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
            });
            await refresh();
            return response;
        } catch (failure) {
            await refresh();
            setError(failure.detail || 'Could not save the marketplace change.');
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
                    <button type="button" className="btn-quiet" disabled={busy} onClick={() => { setError(''); refresh(); }}>
                        <RefreshCw size={14} aria-hidden="true" /> Refresh
                    </button>
                </div>
                {!data && !error && <p className="text-sm text-muted" role="status">Loading campaigns…</p>}
                {error && <p className="text-sm text-danger" role="alert">{error}</p>}
                {capabilities.notice && <p className="text-sm text-muted">{capabilities.notice}</p>}
                {settings && <MarketplaceOwnerSetup key={JSON.stringify(settings)} settings={settings} capabilities={capabilities}
                    creators={creators} busy={busy} onUpdate={update} onSettings={onSettings} />}
                {settings?.native_enabled && capabilities.transfers && <MarketplaceBatchTransfers creators={creators} earnings={earnings}
                    campaigns={campaigns} payouts={payouts} currencies={capabilities.funding_currencies || []} busy={busy} onUpdate={update} />}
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
