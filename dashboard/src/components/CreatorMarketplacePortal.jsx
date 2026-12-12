import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2, LogOut, RefreshCw, Users } from 'lucide-react';
import { platformLabel } from '../lib/socialPlatforms';
import { creatorMarketplaceRequest as request, marketplaceMoney as money, marketplaceProviderUrl } from '../lib/creatorMarketplace';
import { marketplaceRequestId } from '../lib/creatorMarketplace';
import CreatorNativeCampaign from './CreatorNativeCampaign';
import { BRAND } from '../lib/brand';
import { plainError } from '../lib/errors';

const REVIEW_LABELS = { pending: 'Pending review', approved: 'Approved', rejected: 'Rejected', changes_requested: 'Changes requested' };
const EARNING_LABELS = { owed: 'Reward owed', transferring: 'Transfer in progress', transferred: 'Transferred to creator balance',
    receipt_recorded: 'Settlement receipt recorded', unconfirmed: 'Transfer needs reconciliation', transfer_unconfirmed: 'Transfer needs reconciliation' };

function CreatorSignIn({ busy, onSubmit }) {
    const [register, setRegister] = useState(false);
    const [username, setUsername] = useState('');
    const [displayName, setDisplayName] = useState('');
    const [password, setPassword] = useState('');
    async function submit(event) {
        event.preventDefault();
        const result = await onSubmit(register ? '/auth/register' : '/auth/login', {
            username: username.trim(), password, ...(register ? { display_name: displayName.trim() } : {}),
        });
        if (result) setPassword('');
    }
    return <section className="card p-4 sm:p-6 space-y-4" aria-label="Creator account">
        <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-lg font-medium text-ink">{register ? 'Create a creator account' : 'Creator sign in'}</h2>
            <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => { setRegister(!register); setPassword(''); }}>
                {register ? 'Use an existing account' : 'Create an account'}
            </button>
        </div>
        <form onSubmit={submit} className="space-y-3">
            <label className="block text-sm text-ink2">Username
                <input className="input-field mt-1" aria-label="Username" autoComplete="username" required minLength={3} maxLength={80}
                    pattern="[A-Za-z0-9_]{3,80}"
                    value={username} disabled={busy} onChange={(event) => setUsername(event.target.value)} />
                <span className="block mt-1 text-xs text-muted">Letters, numbers, and underscores.</span>
            </label>
            {register && <label className="block text-sm text-ink2">Display name
                <input className="input-field mt-1" autoComplete="nickname" required maxLength={120}
                    value={displayName} disabled={busy} onChange={(event) => setDisplayName(event.target.value)} />
            </label>}
            <label className="block text-sm text-ink2">Password
                <input className="input-field mt-1" aria-label="Password" type="password" autoComplete={register ? 'new-password' : 'current-password'}
                    required minLength={register ? 12 : undefined} maxLength={256} value={password}
                    disabled={busy} onChange={(event) => setPassword(event.target.value)} />
                {register && <span className="block mt-1 text-xs text-muted">Use at least 12 characters.</span>}
            </label>
            <button type="submit" className="btn-primary" disabled={busy}>
                {busy && <Loader2 size={14} className="animate-spin" aria-hidden="true" />}
                {register ? 'Create account' : 'Sign in'}
            </button>
        </form>
        <p className="text-xs text-muted">This creator account belongs to this marketplace.</p>
    </section>;
}

function CreatorProfile({ creator, busy, onAction }) {
    const [name, setName] = useState(creator.display_name || '');
    const [passwordPanel, setPasswordPanel] = useState(false);
    const [currentPassword, setCurrentPassword] = useState('');
    const [newPassword, setNewPassword] = useState('');
    const [confirmation, setConfirmation] = useState('');
    const [error, setError] = useState('');
    async function saveProfile(event) {
        event.preventDefault();
        await onAction('/profile', { display_name: name.trim() }, 'PATCH');
    }
    async function changePassword(event) {
        event.preventDefault();
        if (newPassword !== confirmation) { setError('The new passwords do not match.'); return; }
        setError('');
        if (await onAction('/auth/password', { current_password: currentPassword, new_password: newPassword })) {
            setCurrentPassword(''); setNewPassword(''); setConfirmation(''); setPasswordPanel(false);
        }
    }
    return <section className="card p-4 space-y-3" aria-label="Creator profile">
        <h2 className="text-lg font-medium text-ink">My profile</h2>
        <form className="space-y-2" onSubmit={saveProfile}>
            <label className="block text-sm text-ink2">Display name
                <input className="input-field mt-1" autoComplete="nickname" required maxLength={120}
                    value={name} disabled={busy} onChange={(event) => setName(event.target.value)} />
            </label>
            <button type="submit" className="btn-quiet text-xs" disabled={busy}>Save profile</button>
        </form>
        {!passwordPanel ? <button type="button" className="btn-ghost text-xs" disabled={busy}
            onClick={() => setPasswordPanel(true)}>Change password</button> : <form className="space-y-3 border-t border-rule pt-3" onSubmit={changePassword}>
            <label className="block text-sm text-ink2">Current password
                <input className="input-field mt-1" type="password" autoComplete="current-password" required maxLength={256}
                    value={currentPassword} disabled={busy} onChange={(event) => setCurrentPassword(event.target.value)} />
            </label>
            <label className="block text-sm text-ink2">New password
                <input className="input-field mt-1" type="password" autoComplete="new-password" required minLength={12} maxLength={256}
                    value={newPassword} disabled={busy} onChange={(event) => setNewPassword(event.target.value)} />
            </label>
            <label className="block text-sm text-ink2">Confirm new password
                <input className="input-field mt-1" type="password" autoComplete="new-password" required minLength={12} maxLength={256}
                    value={confirmation} disabled={busy} onChange={(event) => setConfirmation(event.target.value)} />
            </label>
            {error && <p role="alert" className="text-sm text-danger">{error}</p>}
            <p className="text-xs text-muted">Changing your password signs out your other sessions.</p>
            <div className="flex gap-2">
                <button type="submit" className="btn-primary text-xs" disabled={busy}>Save password</button>
                <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => {
                    setPasswordPanel(false); setCurrentPassword(''); setNewPassword(''); setConfirmation(''); setError('');
                }}>Cancel</button>
            </div>
        </form>}
    </section>;
}

function CreatorSubmission({ campaign, busy, onSubmit }) {
    const [url, setUrl] = useState('');
    const [platform, setPlatform] = useState(campaign.platforms[0] || '');
    const [note, setNote] = useState('');
    async function submit(event) {
        event.preventDefault();
        if (await onSubmit(`/campaigns/${encodeURIComponent(campaign.id)}/submissions`, {
            post_url: url.trim(), platform, note: note.trim(),
        })) { setUrl(''); setNote(''); }
    }
    return <form onSubmit={submit} className="space-y-3 border-t border-rule pt-4">
        <h3 className="font-medium text-sm text-ink">Submit your published clip</h3>
        <label className="block text-sm text-ink2">Public post URL
            <input className="input-field mt-1" type="url" required pattern="https://.+" maxLength={2083}
                value={url} disabled={busy} onChange={(event) => setUrl(event.target.value)} />
        </label>
        <label className="block text-sm text-ink2">Platform
            <select className="input-field mt-1" value={platform} required disabled={busy}
                onChange={(event) => setPlatform(event.target.value)}>
                {campaign.platforms.map((id) => <option value={id} key={id}>{platformLabel(id)}</option>)}
            </select>
        </label>
        <label className="block text-sm text-ink2">Submission note
            <textarea className="input-field mt-1" rows={2} maxLength={4000} value={note} disabled={busy}
                onChange={(event) => setNote(event.target.value)} />
        </label>
        <button type="submit" className="btn-primary text-sm" disabled={busy}>Submit for review</button>
        <p className="text-xs text-muted">The campaign owner reviews each submission. A submission does not reserve or earn a reward until approved.</p>
    </form>;
}

function CreatorPayoutSetup({ configured, busy, onAction }) {
    const [account, setAccount] = useState(null);
    const [link, setLink] = useState('');
    async function refresh() {
        const result = await onAction('/payout-account', undefined, 'GET');
        if (result) setAccount(result);
    }
    async function onboard() {
        const result = await onAction('/payout-account/onboard', {});
        if (result) setLink(marketplaceProviderUrl(result.url));
    }
    return <section className="card p-4 space-y-3" aria-label="Creator payout account">
        <h2 className="text-lg text-ink font-medium">Payout account</h2>
        {!configured ? <p className="text-sm text-muted">The campaign owner has not configured provider transfers. Contact the owner about settlement arrangements.</p> : <>
            <p className="text-sm text-muted">Set up your own connected account with the payment provider. Bank and identity details are entered on the provider’s site.</p>
            {account && <p className="text-sm text-ink2" role="status">
                {account.payouts_enabled ? 'Provider payouts enabled' : account.details_submitted ? 'Account details submitted; provider review may still be pending' : 'Account setup is incomplete'}
            </p>}
            <div className="flex flex-wrap gap-2">
                <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={onboard}>Set up or update payout account</button>
                <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={refresh}>Check account status</button>
                {link && <a href={link} className="btn-primary text-xs" rel="noreferrer">Continue account setup</a>}
            </div>
        </>}
    </section>;
}

function CreatorActivity({ account, native }) {
    return <section className="card p-4 sm:p-5 space-y-3" aria-label="My creator activity">
        <h2 className="text-lg font-medium text-ink">My submissions and rewards</h2>
        {account.submissions.length === 0 && <p className="text-sm text-muted">No submitted posts yet.</p>}
        <ul className="divide-y divide-rule">
            {account.submissions.map((submission) => {
                const earning = account.earnings.find((item) => item.submission_id === submission.id);
                return <li className="py-3 space-y-1" key={submission.id}>
                    <p className="text-sm text-ink font-medium">
                        {marketplaceProviderUrl(submission.post_url)
                            ? <a className="text-brass hover:underline" href={submission.post_url} target="_blank" rel="noreferrer">Open {platformLabel(submission.platform)} post</a>
                            : `Submitted ${platformLabel(submission.platform)} post`}
                    </p>
                    <p className="text-sm text-muted">{REVIEW_LABELS[submission.status] || submission.status}
                        {submission.reward_cents != null && <>{' · '}{money(submission.reward_cents, submission.currency)}</>}</p>
                    {submission.review_note && <p className="text-sm text-ink2 whitespace-pre-wrap">{submission.review_note}</p>}
                    {earning && <p className="text-sm text-ink2">{EARNING_LABELS[earning.status] || earning.status}</p>}
                    {earning?.status === 'transferred' && <p className="text-xs text-muted">The transfer reached your connected provider balance. Bank settlement is handled separately by the provider.</p>}
                </li>;
            })}
        </ul>
        {native && <div className="border-t border-rule pt-3 space-y-2">
            <h3 className="text-sm text-ink font-medium">Source campaign activity</h3>
            {[...(native.clip_requests || []), ...(native.post_requests || [])].map((item) => <p key={item.id} className="text-xs text-muted">{item.platform ? `${platformLabel(item.platform)} post` : 'Campaign clip'}: {item.message || item.status}</p>)}
            {(native.posts || []).map((item) => <div key={item.id} className="text-xs text-muted border-t border-rule pt-2 space-y-1">
                {marketplaceProviderUrl(item.post_url) && <a href={item.post_url} target="_blank" rel="noreferrer" className="text-brass hover:underline">Open {platformLabel(item.platform)} campaign post</a>}
                <p>{Number(item.latest_views || 0).toLocaleString()} observed views · {Number(item.eligible_views || 0).toLocaleString()} eligible views · {money(item.accrued_cents, item.currency)} accrued</p>
                <p>Eligibility: {item.eligibility}. {item.review_note}</p>
            </div>)}
        </div>}
        {account.payouts.length > 0 && <div className="border-t border-rule pt-3">
            <h3 className="text-sm text-ink font-medium">Transfer and receipt history</h3>
            <ul className="divide-y divide-rule">{account.payouts.map((payout) => <li className="py-2 text-sm text-muted" key={payout.id}>
                {money(payout.amount_cents, payout.currency)} · {EARNING_LABELS[payout.status] || payout.status}
                {payout.provider_reference && <span className="block text-xs break-all">Reference: {payout.provider_reference}</span>}
            </li>)}</ul>
        </div>}
    </section>;
}

function CreatorSocialSetup({ native, busy, onAction }) {
    const [requestId] = useState(marketplaceRequestId);
    const connection = native.social_connection;
    const url = marketplaceProviderUrl(connection?.url);
    return <section className="card p-4 space-y-3" aria-label="Campaign social accounts">
        <h2 className="text-lg font-medium text-ink">Campaign social accounts</h2>
        <p className="text-sm text-muted">Connect your own YouTube, Instagram, or TikTok account to publish campaign clips.</p>
        {!native.capabilities.publishing_configured ? <p className="text-xs text-muted">The owner has not configured campaign publishing yet.</p> : <>
            {connection && <p role="status" className="text-sm text-muted">{connection.message || connection.status}</p>}
            {url ? <a href={url} rel="noreferrer" className="btn-primary text-xs">Connect campaign social accounts</a> : <button type="button" className="btn-quiet text-xs" disabled={busy || ['requested', 'connecting', 'unconfirmed'].includes(connection?.status)}
                onClick={() => onAction('/native/social/connect', { request_id: requestId })}>Prepare social account connection</button>}
        </>}
    </section>;
}

export default function CreatorMarketplacePortal() {
    const [overview, setOverview] = useState(null);
    const [account, setAccount] = useState(null);
    const [native, setNative] = useState(null);
    const [csrf, setCsrf] = useState('');
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [selectedId, setSelectedId] = useState('');
    const sequence = useRef(0);
    const mounted = useRef(true);
    const selected = overview?.campaigns?.find((item) => item.id === selectedId);

    const refresh = useCallback(async (signal) => {
        const current = ++sequence.current;
        try {
            const result = await request('', { signal });
            let mine = null;
            let nativeState = null;
            if (result.capabilities?.enabled) {
                try { mine = await request('/me', { signal }); }
                catch (failure) { if (failure.status !== 401) throw failure; }
                if (mine?.creator && (result.capabilities?.native_enabled || result.campaigns?.some((item) => item.reward_policy))) {
                    try { nativeState = await request('/native', { signal }); }
                    catch (failure) { if (failure.status !== 404) throw failure; }
                }
            }
            if (signal?.aborted || current !== sequence.current || !mounted.current) return;
            setOverview(result);
            setNative(nativeState);
            setAccount(mine?.creator ? { ...mine, submissions: mine.submissions || [], earnings: mine.earnings || [], payouts: mine.payouts || [] } : null);
            setCsrf(mine?.csrf_token || '');
            setError('');
        } catch (failure) {
            if (!signal?.aborted && current === sequence.current && mounted.current) {
                if (failure.status === 404) { setOverview({ campaigns: [], capabilities: { enabled: false } }); setError(''); }
                else setError(plainError(failure, 'Could not load the campaigns.'));
            }
        }
    }, []);

    useEffect(() => {
        mounted.current = true;
        const controller = new AbortController();
        refresh(controller.signal);
        return () => { mounted.current = false; controller.abort(); sequence.current += 1; };
    }, [refresh]);

    useEffect(() => {
        if (!account?.creator?.id || !native?.capabilities?.enabled || busy) return;
        const controller = new AbortController();
        const timer = setInterval(() => {
            // Nobody is looking at a hidden tab; the next tick after it shows catches up.
            if (!document.hidden) refresh(controller.signal);
        }, 15000);
        return () => { clearInterval(timer); controller.abort(); };
    }, [account?.creator?.id, native?.capabilities?.enabled, busy, refresh]);

    async function action(path, body, method = 'POST', authenticated = true) {
        if (busy) return null;
        setBusy(true); setError(''); setNotice(''); sequence.current += 1;
        try {
            const result = await request(path, { method, body, csrf: authenticated ? csrf : undefined });
            if (!mounted.current) return null;
            if (result.csrf_token) setCsrf(result.csrf_token);
            if (result.creator) setAccount({ ...result, submissions: result.submissions || [], earnings: result.earnings || [], payouts: result.payouts || [] });
            if (path === '/auth/logout') { setAccount(null); setNative(null); setCsrf(''); }
            await refresh();
            if (path.includes('/submissions')) setNotice('Submission saved for review.');
            if (path === '/profile') setNotice('Profile saved.');
            if (path === '/auth/password') setNotice('Password updated. Your other sessions were signed out.');
            if (path.startsWith('/native/')) setNotice('Campaign request saved. Its status will update here.');
            return result;
        } catch (failure) {
            if (mounted.current) setError(plainError(failure, 'Something went wrong. Please try again.'));
            return null;
        } finally { if (mounted.current) setBusy(false); }
    }

    return <div className="min-h-screen bg-paper text-ink2">
        <header className="border-b border-rule p-4 sm:px-8 flex flex-wrap gap-3 justify-between items-center">
            <a href="#marketplace" className="font-display text-lg lowercase text-ink">{BRAND}</a>
            <div className="flex items-center gap-2">
                {account && <span className="text-sm text-muted">{account.creator.display_name || account.creator.username}</span>}
                <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => refresh()}>
                    <RefreshCw size={14} aria-hidden="true" /> Refresh
                </button>
                {account && <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => action('/auth/logout', {})}>
                    <LogOut size={14} aria-hidden="true" /> Sign out
                </button>}
            </div>
        </header>
        <main className="max-w-6xl mx-auto p-4 sm:p-8 space-y-5">
            <div><h1 className="font-display text-2xl text-ink flex items-center gap-2"><Users size={22} aria-hidden="true" /> Creator campaigns</h1>
                <p className="mt-1 text-sm text-muted">Read the brief and source permissions, create your clip, and follow the campaign’s publishing and reward rules.</p></div>
            {error && <p className="text-sm text-danger" role="alert">{error}</p>}
            {notice && <p className="text-sm text-ok" role="status">{notice}</p>}
            {overview?.capabilities?.test_mode && <p className="card p-4 text-sm text-warn">This is a test marketplace. Its provider payments and transfers do not move real funds.</p>}
            {!overview && !error && <p className="text-sm text-muted" role="status">Loading creator campaigns…</p>}
            {overview && !overview.capabilities?.enabled && <p className="card p-5 text-sm text-muted">The creator marketplace is not available on this server.</p>}
            {overview?.capabilities?.enabled && <div className="grid lg:grid-cols-[minmax(0,1fr)_minmax(18rem,.65fr)] gap-5 items-start">
                <div className="space-y-4">
                    {overview.campaigns.length === 0 && <p className="card p-5 text-sm text-muted">No funded campaigns are accepting creator submissions.</p>}
                    {overview.campaigns.map((campaign) => <article className="card p-4 sm:p-5 space-y-3" key={campaign.id}>
                        <h2 className="text-lg font-medium text-ink break-words">{campaign.title}</h2>
                        <p className="text-sm text-ink2 whitespace-pre-wrap">{campaign.brief}</p>
                        <p className="text-sm text-ink2">{campaign.reward_policy?.mode === 'cpm'
                            ? `${money(campaign.reward_policy.rate_cents_per_1000, campaign.currency)} per 1,000 eligible views`
                            : `${money(campaign.reward_cents, campaign.currency)} per approved post`}</p>
                        <p className="text-xs text-muted">{campaign.platforms.map(platformLabel).join(' · ')}</p>
                        {campaign.funding_available_cents != null && <p className="text-xs text-muted">{money(campaign.funding_available_cents, campaign.currency)} in verified funding remains available for rewards.</p>}
                        {account ? <>
                            <button type="button" className="btn-quiet text-xs" disabled={busy} aria-expanded={selectedId === campaign.id}
                                onClick={() => setSelectedId(selectedId === campaign.id ? '' : campaign.id)}>{campaign.reward_policy ? 'Create campaign clip' : 'Submit a clip'}</button>
                            {selected?.id === campaign.id && (campaign.reward_policy
                                ? <CreatorNativeCampaign key={campaign.id} campaign={campaign} native={native} busy={busy} onAction={action} />
                                : <CreatorSubmission key={campaign.id} campaign={campaign} busy={busy} onSubmit={action} />)}
                        </> : <p className="text-xs text-muted">Sign in or create a creator account to submit.</p>}
                    </article>)}
                </div>
                <div className="space-y-4">
                    {!account ? <CreatorSignIn busy={busy} onSubmit={(path, body) => action(path, body, 'POST', false)} /> : <>
                        <CreatorProfile key={`${account.creator.id}:${account.creator.display_name}`} creator={account.creator} busy={busy} onAction={action} />
                        <CreatorPayoutSetup configured={overview.capabilities.payouts_configured} busy={busy} onAction={action} />
                        {native?.capabilities?.enabled && <CreatorSocialSetup key={native.social_connection?.id || 'social'} native={native} busy={busy} onAction={action} />}
                        <CreatorActivity account={account} native={native} />
                    </>}
                </div>
            </div>}
        </main>
    </div>;
}
