import { useState } from 'react';
import { AlertTriangle, Check, HelpCircle, Loader2, X } from 'lucide-react';
import { apiJson } from '../lib/api';
import { isTestCampaign } from '../lib/clipSheet';
import { momentKind } from '../lib/autoClips';

const ICONS = {
    pass: <Check size={13} className="text-ok shrink-0 mt-0.5" aria-label="Passed" />,
    warn: <AlertTriangle size={13} className="text-warn shrink-0 mt-0.5" aria-label="Look at this" />,
    fail: <X size={13} className="text-danger shrink-0 mt-0.5" aria-label="Failed" />,
    manual: <HelpCircle size={13} className="text-muted shrink-0 mt-0.5" aria-label="For you to check" />,
};

function Rows({ rows }) {
    return (
        <ul className="space-y-1.5">
            {rows.map((row) => (
                <li key={row.id} className="flex items-start gap-2 text-ink2">
                    {ICONS[row.status]}
                    <span className="min-w-0">{row.label}{row.detail && <span className="block text-muted break-words">{row.detail}</span>}</span>
                </li>
            ))}
        </ul>
    );
}

// Five separate answers, never folded into one: a sound file is not a coherent
// clip, a coherent clip is not necessarily a good one, and a good one is not
// campaign-ready. Statuses come from clip_qa.tiers on the server.
const TIER_NAMES = { technical: 'File', semantic: 'One incident', entertainment: 'As a short', campaign: 'Campaign' };
const TIER_WORDS = {
    pass: ['Sound', 'text-ok'], warn: ['Look at it', 'text-warn'], fail: ['Failed', 'text-danger'], unknown: ['Not checked', 'text-muted'],
    verified: ['Checked', 'text-ok'], uncertain: ['Unsure', 'text-warn'], unverified: ['Not checked', 'text-warn'], failed: ['Mixed', 'text-danger'],
    strong: ['Strong', 'text-ok'], good: ['Good', 'text-ink2'], weak: ['Weak', 'text-warn'],
};

function Tiers({ tiers }) {
    const shown = Object.keys(TIER_NAMES).filter((key) => tiers[key] && !(key === 'campaign' && tiers[key].status === 'none'));
    return (
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5">
            {shown.map((key) => {
                const { status, detail } = tiers[key];
                const [word, tone] = TIER_WORDS[status] || [status, 'text-muted'];
                return (
                    <div key={key} className="contents">
                        <dt className="text-muted">{TIER_NAMES[key]}</dt>
                        <dd className="min-w-0"><span className={tone}>{word}</span>{detail && <span className="text-muted"> · {detail}</span>}</dd>
                    </div>
                );
            })}
            {tiers.manual?.items?.length > 0 && (
                <div className="contents">
                    <dt className="text-muted">For you</dt>
                    <dd className="text-ink2">{tiers.manual.items.join(' · ')}</dd>
                </div>
            )}
        </dl>
    );
}

// How many clips were asked for and what the source gave.
export function SelectionNote({ selection, replacement = null }) {
    const notes = [selection?.message, replacement?.message].filter(Boolean);
    if (!notes.length) return null;
    return notes.map((note) => (
        <p key={note} className="mb-3 rounded-input border border-rule bg-paper px-3 py-2.5 text-sm text-ink2" role="status">{note}</p>
    ));
}

export default function ClipReport({ clip, jobId, clipIndex }) {
    const [update, setUpdate] = useState(null);
    const [freshTiers, setFreshTiers] = useState(null);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState('');
    const file = String(clip.video_url || '').split('?')[0].split('/').pop();
    const qa = update?.file === file ? update : clip.qa;
    const parts = (Array.isArray(clip.score_parts) ? clip.score_parts : []);
    const [caption, setCaption] = useState(clip.video_description_for_tiktok || '');
    const tiers = freshTiers || clip.tiers;
    const testRun = isTestCampaign(clip.campaign);
    const kind = momentKind(clip);
    if (!qa && !parts.length && !tiers) return null;

    const stale = qa && qa.file !== file;
    const rows = qa?.checks || [];
    const bad = rows.filter(({ status }) => status === 'fail' || status === 'warn');
    const manual = rows.filter(({ status }) => status === 'manual');
    const passed = rows.filter(({ status }) => status === 'pass');

    const again = async () => {
        setBusy(true);
        setError('');
        try {
            const result = await apiJson(`/api/clip/${jobId}/${clipIndex}/qa`, {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(clip.campaign ? { caption } : {}),
            });
            setUpdate(result.qa);
            if (result.tiers) setFreshTiers(result.tiers);
        } catch (e) { setError(e.detail || 'The clip could not be checked.'); } finally { setBusy(false); }
    };

    const title = !qa ? 'Why this clip' : stale ? 'Changed since it was checked'
        : qa.status === 'fail' ? 'Problem found' : bad.length ? `Checked · ${bad.length} thing${bad.length > 1 ? 's' : ''} to look at`
            : manual.length ? 'File checks passed' : 'All file checks passed';

    return (
        <details className="mb-3 rounded-input border border-rule px-3 py-2 text-xs" open={qa?.status === 'fail' || undefined}>
            <summary className="cursor-pointer text-ink2">
                <span className={!stale && qa?.status === 'fail' ? 'text-danger' : stale || bad.length ? 'text-warn' : ''}>{title}</span>
                {kind && <span className="text-muted"> · {kind}</span>}
                {clip.replaced && <span className="text-muted"> · replaced {clip.replaced.reason === 'render_failed' ? 'a clip that failed to render' : 'on request'}</span>}
                {clip.campaign && <span className="text-muted"> · {clip.campaign.name}</span>}
                {testRun && <span className="ml-1.5 readout rounded-full bg-danger/10 px-1.5 py-0.5 text-danger">TEST · not for posting</span>}
                {tiers?.semantic?.status === 'unverified' && <span className="ml-1.5 text-warn">· not checked by a model</span>}
            </summary>
            <div className="space-y-3 mt-3">
                {tiers && <Tiers tiers={tiers} />}
                {parts.length > 0 && (
                    <div>
                        <p className="text-muted mb-1.5">Why it was picked. The score ranks moments within this video; it does not predict views.</p>
                        <p className="flex flex-wrap gap-1.5">
                            {parts.map(({ key, label, value, max }) => <span key={key} className="readout bg-paper3 px-2 py-0.5 rounded-full">{label} {Math.round(value)}/{max}</span>)}
                        </p>
                    </div>
                )}
                {bad.length > 0 && <Rows rows={bad} />}
                {passed.length > 0 && <Rows rows={passed} />}
                {manual.length > 0 && (
                    <div>
                        <p className="text-ink mb-1.5">Only you can check these</p>
                        <Rows rows={manual} />
                    </div>
                )}
                {clip.campaign && (
                    <p className="text-muted">
                        These checks show that the file matches the rules and the files you uploaded. They are not approval from
                        the campaign: the campaign decides when it reviews your post, and it can still refuse it.
                    </p>
                )}
                {clip.campaign && (
                    <label className="block text-muted">Caption to post
                        <textarea className="input-field mt-1" rows={3} value={caption} onChange={(e) => setCaption(e.target.value)} />
                    </label>
                )}
                {error && <p className="text-danger" role="alert">{error}</p>}
                {qa && (stale || clip.campaign) && (
                    <button type="button" className="btn-ghost px-3 py-1.5" disabled={busy} onClick={again}>
                        {busy && <Loader2 size={13} className="animate-spin" />} {clip.campaign ? 'Save caption and check again' : 'Check again'}
                    </button>
                )}
            </div>
        </details>
    );
}
