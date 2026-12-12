import { useCallback, useEffect, useRef, useState } from 'react';
import { apiJson } from '../lib/api';
import { marketplaceMoney as money, marketplaceProviderUrl, marketplaceRequestId } from '../lib/creatorMarketplace';
import { platformLabel } from '../lib/socialPlatforms';

function NativeRequestRecovery({ item, busy, onUpdate }) {
    const [reason, setReason] = useState('');
    const [reviewed, setReviewed] = useState(false);
    async function submit(event) {
        event.preventDefault();
        await onUpdate(`/native/requests/${item.kind}/${encodeURIComponent(item.id)}/abandon`, 'POST',
            { reviewed_existing_work: reviewed, reason: reason.trim() });
    }
    return <details className="text-xs text-muted">
        <summary className="cursor-pointer">Resolve this interrupted {item.kind} request</summary>
        <form className="space-y-2 mt-2" onSubmit={submit}>
            <p>Check the existing local job or provider operation first. This records your decision without retrying, cancelling, or refunding an included clip.</p>
            <label className="block text-sm text-ink2">Resolution note
                <textarea className="input-field mt-1" required minLength={10} maxLength={4000} rows={2} value={reason} disabled={busy} onChange={(event) => setReason(event.target.value)} />
            </label>
            <label className="flex items-start gap-2 text-sm text-ink2"><input type="checkbox" className="accent-brass mt-1" checked={reviewed} required disabled={busy} onChange={(event) => setReviewed(event.target.checked)} />I checked the existing work and accept this resolution.</label>
            <button type="submit" className="btn-quiet text-xs" disabled={busy}>Mark request resolved</button>
        </form>
    </details>;
}

function NativePostReview({ post, creator, busy, onUpdate }) {
    const [panel, setPanel] = useState('');
    const [saving, setSaving] = useState(false);
    const disabled = busy || saving;
    const [decision, setDecision] = useState('held');
    const [note, setNote] = useState('');
    const [total, setTotal] = useState(post.latest_views ?? '');
    const [eligible, setEligible] = useState('');
    const [evidence, setEvidence] = useState('');
    const [isPublic, setIsPublic] = useState(post.public !== false);
    const [paid, setPaid] = useState(Boolean(post.paid_views_detected));
    const [confirmed, setConfirmed] = useState(false);
    const [eventId, setEventId] = useState(marketplaceRequestId);
    const [observedAt, setObservedAt] = useState(() => new Date().toISOString());
    const path = `/native/posts/${encodeURIComponent(post.id)}`;
    async function submit(event) {
        event.preventDefault();
        setSaving(true);
        try {
            const result = panel === 'review'
                ? await onUpdate(`${path}/review`, 'POST', { status: decision, review_note: note.trim() })
                : await onUpdate(`${path}/observations`, 'POST', { event_id: eventId, observed_at: observedAt,
                    total_views: Number(total), eligible_organic_views: Number(eligible), method: 'owner_reviewed',
                    public: isPublic, deleted: false, paid_views_detected: paid, evidence_url: evidence.trim() || null });
            if (result) { setPanel(''); setEventId(marketplaceRequestId()); setObservedAt(new Date().toISOString()); setConfirmed(false); }
        } finally { setSaving(false); }
    }
    return <article className="border-t border-rule pt-3 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="text-sm text-ink2 space-y-1">
                {marketplaceProviderUrl(post.post_url) && <a className="text-brass hover:underline" href={post.post_url} target="_blank" rel="noreferrer">Open {platformLabel(post.platform)} post</a>}
                <p>{creator?.display_name || creator?.username || 'Creator'} · Eligibility: {post.eligibility}</p>
                <p>{Number(post.latest_views || 0).toLocaleString()} observed views · {Number(post.eligible_views || 0).toLocaleString()} eligible views · {money(post.accrued_cents, post.currency)} accrued</p>
                {post.metrics_error && <p className="text-xs text-warn" role="status">{post.metrics_error}</p>}
                <p className="text-xs text-muted">Tracking ends {new Date(post.tracking_ends_at).toLocaleString()}. {post.review_note}</p>
            </div>
            <div className="flex flex-wrap gap-2">
                <button type="button" className="btn-quiet text-xs" disabled={disabled} onClick={() => setPanel('review')}>Review eligibility</button>
                <button type="button" className="btn-quiet text-xs" disabled={disabled} onClick={() => { setObservedAt(new Date().toISOString()); setPanel('observation'); }}>Verify organic views</button>
                <button type="button" className="btn-ghost text-xs" disabled={disabled} onClick={() => onUpdate(`${path}/refresh`, 'POST', {})}>Refresh provider metrics</button>
            </div>
        </div>
        {panel && <form className="space-y-3 rounded-input border border-rule p-3" onSubmit={submit}>
            {panel === 'review' ? <>
                <label className="block text-sm text-ink2">Eligibility decision
                    <select className="input-field mt-1" value={decision} disabled={disabled} onChange={(event) => setDecision(event.target.value)}>
                        <option value="held">Hold rewards for review</option><option value="approved">Approve eligibility</option><option value="rejected">Reject rewards</option>
                    </select>
                </label>
                <label className="block text-sm text-ink2">Review note
                    <textarea className="input-field mt-1" rows={2} value={note} maxLength={4000} disabled={disabled} onChange={(event) => setNote(event.target.value)} />
                </label>
                <p className="text-xs text-muted">Approval does not verify organic view counts. Use evidence to verify eligible views separately. Rejection voids unpaid rewards.</p>
            </> : <>
                <p className="text-xs text-muted">Provider totals alone do not prove organic eligibility. Enter the cumulative organic view count supported by your review, including any registration baseline. The server deducts that baseline ({Number(post.baseline_views || 0).toLocaleString()} views) before calculating rewards. Exclude paid and ineligible traffic.</p>
                <div className="grid sm:grid-cols-2 gap-3">
                    <label className="text-sm text-ink2">Observed total views
                        <input className="input-field mt-1" type="number" required min={0} max={1000000000000} step={1} value={total} disabled={disabled} onChange={(event) => setTotal(event.target.value)} />
                    </label>
                    <label className="text-sm text-ink2">Verified eligible organic views
                        <input className="input-field mt-1" type="number" required min={0} max={Number(total) || 0} step={1} value={eligible} disabled={disabled} onChange={(event) => setEligible(event.target.value)} />
                    </label>
                </div>
                <label className="block text-sm text-ink2">Review evidence URL
                    <input className="input-field mt-1" type="url" pattern="https://.+" maxLength={2083} required value={evidence} disabled={disabled} onChange={(event) => setEvidence(event.target.value)} />
                </label>
                <label className="flex items-start gap-2 text-sm text-ink2"><input type="checkbox" className="accent-brass mt-1" checked={isPublic} disabled={disabled} onChange={(event) => setIsPublic(event.target.checked)} />Post is still public</label>
                <label className="flex items-start gap-2 text-sm text-ink2"><input type="checkbox" className="accent-brass mt-1" checked={paid} disabled={disabled} onChange={(event) => setPaid(event.target.checked)} />Paid views or promotion detected</label>
                <label className="flex items-start gap-2 text-sm text-ink2"><input type="checkbox" className="accent-brass mt-1" required checked={confirmed} disabled={disabled} onChange={(event) => setConfirmed(event.target.checked)} />I reviewed this evidence and verified the organic eligibility of this view count.</label>
            </>}
            <div className="flex gap-2"><button type="submit" className="btn-primary text-xs" disabled={disabled}>Save {panel === 'review' ? 'eligibility review' : 'verified observation'}</button>
                <button type="button" className="btn-ghost text-xs" disabled={disabled} onClick={() => setPanel('')}>Cancel</button></div>
        </form>}
    </article>;
}

export default function MarketplaceNativeReview({ campaign, creators, busy, onUpdate }) {
    const [state, setState] = useState(null);
    const [error, setError] = useState('');
    const sequence = useRef(0);
    const refresh = useCallback(async (signal) => {
        const current = ++sequence.current;
        try {
            const result = await apiJson('/api/local/marketplace/native', { signal });
            if (current === sequence.current && !signal?.aborted) { setState(result); setError(''); }
        } catch (failure) {
            if (current === sequence.current && !signal?.aborted) setError(failure.detail || 'Could not load campaign tracking.');
        }
    }, []);
    useEffect(() => {
        const controller = new AbortController();
        refresh(controller.signal);
        return () => { controller.abort(); sequence.current += 1; };
    }, [refresh, campaign.id, campaign.committed_cents]);
    async function update(...args) {
        const result = await onUpdate(...args);
        await refresh();
        return result;
    }
    const posts = (state?.posts || []).filter((item) => item.campaign_id === campaign.id);
    const requests = [...(state?.clip_requests || []).map((item) => ({ ...item, kind: 'clip' })),
        ...(state?.post_requests || []).map((item) => ({ ...item, kind: 'post' })),
        ...(state?.social_connections || []).filter((item) => ['failed', 'unconfirmed'].includes(item.status)).map((item) => ({ ...item, kind: 'social' }))]
        .filter((item) => (item.campaign_id === campaign.id || item.kind === 'social') && !['completed', 'abandoned'].includes(item.status));
    return <section className="card p-4 space-y-3" aria-label="Source campaign tracking">
        <div className="flex flex-wrap items-center justify-between gap-2"><h2 className="text-lg text-ink font-medium">Source campaign tracking</h2>
            <button type="button" className="btn-ghost text-xs" disabled={busy} onClick={() => refresh()}>Refresh tracking</button></div>
        {error && <p className="text-sm text-danger" role="alert">{error}</p>}
        {state && posts.length === 0 && <p className="text-sm text-muted">No campaign clips have been published yet.</p>}
        {requests.map((item) => <div className="space-y-2" key={item.id}>
            <p className="text-xs text-muted">{creators.find((creator) => creator.id === item.creator_id)?.display_name || 'Creator'}: {item.message || item.status}</p>
            {['failed', 'unconfirmed'].includes(item.status) && <NativeRequestRecovery item={item} busy={busy} onUpdate={update} />}
        </div>)}
        {posts.map((post) => <NativePostReview key={post.id} post={post} creator={creators.find((creator) => creator.id === post.creator_id)} busy={busy} onUpdate={update} />)}
    </section>;
}
