import { useState } from 'react';
import MarketplaceReferenceRecovery from './MarketplaceReferenceRecovery';

const STATUS = { pending: 'Pending review', approved: 'Approved', rejected: 'Rejected', changes_requested: 'Changes requested' };
const REVIEW_OPTIONS = { approved: 'Approve reward', changes_requested: 'Request changes', rejected: 'Reject' };

function Link({ url, children }) {
    return /^https:\/\//.test(url || '')
        ? <a href={url} className="text-brass hover:underline" target="_blank" rel="noreferrer">{children}</a>
        : children;
}

const datetimeInput = () => {
    const now = new Date();
    return new Date(now.getTime() - now.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
};

export default function MarketplaceSubmissionReview({
    submission, earning, payout, nativeReward, canRecordMetrics, canRecordReceipt, canTransfer, busy, onUpdate, formatMoney,
}) {
    const [panel, setPanel] = useState('');
    const [decision, setDecision] = useState('');
    const [note, setNote] = useState('');
    const [views, setViews] = useState('');
    const [sourceUrl, setSourceUrl] = useState('');
    const [observedAt, setObservedAt] = useState(datetimeInput);
    const [reference, setReference] = useState('');
    const path = `/submissions/${encodeURIComponent(submission.id)}`;
    const activePanel = panel === 'transfer' && earning?.status !== 'owed' ? '' : panel;

    function openPanel(kind) {
        setNote('');
        setDecision('');
        setPanel(kind);
    }

    async function submit(event) {
        event.preventDefault();
        const routes = {
            review: () => [path, 'PATCH', { status: decision, review_note: note.trim() }],
            metrics: () => [`${path}/metrics`, 'PUT', {
                views: Number(views), source_url: sourceUrl.trim(),
                observed_at: new Date(observedAt).toISOString(),
            }],
            receipt: () => ['/payouts', 'POST', { submission_id: submission.id, reference: reference.trim(), note: note.trim() }],
            transfer: () => [`/earnings/${encodeURIComponent(earning.id || submission.id)}/transfer`, 'POST', {}],
        };
        const saved = await onUpdate(...routes[panel]());
        if (saved) setPanel('');
    }

    return (
        <article className="p-4 space-y-3 border-b border-rule last:border-b-0">
            <div className="flex flex-wrap gap-2 justify-between">
                <div>
                    <p className="font-medium text-sm text-ink">
                        <Link url={submission.post_url}>Open {submission.platform} post</Link>
                    </p>
                    <p className="text-sm text-muted">
                        {STATUS[submission.status] || submission.status} · {formatMoney(submission.reward_cents, submission.currency)}
                    </p>
                    {submission.creator_id && <p className="text-xs text-muted">
                        Creator: {submission.creator_display_name || submission.creator_username || 'Registered creator'}
                    </p>}
                </div>
                {!activePanel && (
                    <div className="flex flex-wrap items-start gap-2">
                        {submission.status !== 'approved' && (
                            <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => openPanel('review')}>Review</button>
                        )}
                        {canRecordMetrics && (
                            <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => openPanel('metrics')}>Record views</button>
                        )}
                        {canRecordReceipt && earning?.status === 'owed' && (
                            <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => openPanel('receipt')}>Record settlement receipt</button>
                        )}
                        {canTransfer && submission.creator_id && earning?.status === 'owed' && (
                            <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => openPanel('transfer')}>Transfer reward</button>
                        )}
                        {canTransfer && payout?.id && (
                            <button type="button" className="btn-quiet text-xs" disabled={busy}
                                onClick={() => onUpdate(`/payouts/${encodeURIComponent(payout.id)}/sync`, 'POST', {})}>
                                {payout.status === 'transferred' ? 'Verify transfer' : 'Reconcile transfer'}
                            </button>
                        )}
                    </div>
                )}
            </div>
            {submission.note && <p className="text-sm text-ink2 whitespace-pre-wrap">{submission.note}</p>}
            {submission.review_note && <p className="text-sm text-muted whitespace-pre-wrap">{submission.review_note}</p>}
            {submission.view_observation && (
                <p className="text-xs text-muted">
                    {Number(submission.views).toLocaleString()} views ·{' '}
                    <Link url={submission.view_observation.source_url}>Operator evidence</Link>
                    {' · '}{new Date(submission.view_observation.observed_at).toLocaleString()}
                </p>
            )}
            {earning?.status === 'receipt_recorded' && <p className="text-xs text-ok">Settlement receipt recorded</p>}
            {earning?.status === 'transferred' && <p className="text-xs text-ok">Transferred to the creator’s connected provider balance. Bank settlement is separate.</p>}
            {earning?.status === 'transferring' && <p className="text-xs text-muted">A provider transfer has started. Reconcile its existing record before recording another settlement.</p>}
            {canTransfer && payout?.id && ['pending', 'unconfirmed'].includes(payout.status) && <MarketplaceReferenceRecovery kind="transfer"
                path={`/payouts/${encodeURIComponent(payout.id)}/reconcile`} busy={busy} onUpdate={onUpdate} />}
            {nativeReward && earning?.status === 'owed' && <p className="text-xs text-muted">Source campaign rewards use the eligible creator transfer quote after their hold and minimum payout requirements are met.</p>}

            {activePanel && (
                <form className="space-y-3 border-t border-rule pt-3" onSubmit={submit}>
                    {panel === 'transfer' && <div className="space-y-2">
                        <p className="text-sm text-ink2">Transfer {formatMoney(earning.amount_cents, earning.currency)} to{' '}
                            <strong>{submission.creator_display_name || submission.creator_username || 'this creator'}</strong>’s connected provider balance?</p>
                        <p className="text-xs text-muted">The provider account must be ready and verified campaign funding must cover this reward. This transfers funds to the connected balance; bank settlement is separate.</p>
                    </div>}
                    {panel === 'review' && (
                        <label className="block text-sm text-ink2">
                            Decision
                            <select className="input-field mt-1" required value={decision} disabled={busy}
                                onChange={(event) => setDecision(event.target.value)}>
                                <option value="">Choose a decision</option>
                                {Object.entries(REVIEW_OPTIONS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                            </select>
                        </label>
                    )}
                    {panel === 'metrics' && (
                        <>
                            <div className="grid gap-3 sm:grid-cols-2">
                                <label className="text-sm text-ink2">Views
                                    <input className="input-field mt-1" required type="number" min="0" max="1000000000000" step="1"
                                        value={views} disabled={busy} onChange={(event) => setViews(event.target.value)} />
                                </label>
                                <label className="text-sm text-ink2">Observed date and time
                                    <input className="input-field mt-1" required type="datetime-local" value={observedAt}
                                        disabled={busy} onChange={(event) => setObservedAt(event.target.value)} />
                                </label>
                            </div>
                            <label className="block text-sm text-ink2">Evidence URL
                                <input className="input-field mt-1" required type="url" pattern="https://.+" maxLength={2083}
                                    value={sourceUrl} disabled={busy} onChange={(event) => setSourceUrl(event.target.value)} />
                            </label>
                        </>
                    )}
                    {panel === 'receipt' && (
                        <label className="block text-sm text-ink2">
                            Receipt reference
                            <input className="input-field mt-1" required maxLength={180} value={reference} disabled={busy}
                                onChange={(event) => setReference(event.target.value)} />
                            <span className="block mt-1 text-xs text-muted">Use the reference from the completed external transfer.</span>
                        </label>
                    )}
                    {panel !== 'metrics' && panel !== 'transfer' && (
                        <label className="block text-sm text-ink2">
                            Note
                            <textarea className="input-field mt-1" rows={2} maxLength={4000} value={note} disabled={busy}
                                onChange={(event) => setNote(event.target.value)} />
                        </label>
                    )}
                    <div className="flex gap-2">
                        <button type="submit" className="btn-primary text-xs" disabled={busy}>
                            {panel === 'review' ? 'Save review' : panel === 'metrics' ? 'Save observation' : panel === 'transfer' ? 'Confirm transfer' : 'Save receipt'}
                        </button>
                        <button type="button" className="btn-quiet text-xs" disabled={busy} onClick={() => setPanel('')}>Cancel</button>
                    </div>
                </form>
            )}
        </article>
    );
}
