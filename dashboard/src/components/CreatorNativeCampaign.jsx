import { useState } from 'react';
import { marketplaceMoney as money, marketplaceProviderUrl, marketplaceRequestId } from '../lib/creatorMarketplace';
import { platformLabel } from '../lib/socialPlatforms';

function NativePostForm({ clip, campaign, posts, busy, configured, onAction }) {
    const [platform, setPlatform] = useState(campaign.platforms.find((id) => ['youtube', 'instagram', 'tiktok'].includes(id)) || 'youtube');
    const [title, setTitle] = useState(clip.title || '');
    const [caption, setCaption] = useState('');
    const [scheduled, setScheduled] = useState('');
    const [acknowledged, setAcknowledged] = useState(false);
    const [requestId] = useState(marketplaceRequestId);
    const availablePlatforms = campaign.platforms.filter((id) => ['youtube', 'instagram', 'tiktok'].includes(id)
        && !posts.some((item) => item.clip_id === clip.id && item.platform === id));
    const selectedPlatform = availablePlatforms.includes(platform) ? platform : availablePlatforms[0] || '';
    async function submit(event) {
        event.preventDefault();
        await onAction('/native/posts', { request_id: requestId, clip_id: clip.id, platform: selectedPlatform, title: title.trim(),
            caption: caption.trim(), scheduled_at: scheduled ? new Date(scheduled).toISOString() : null,
            organic_rules_acknowledged: acknowledged });
    }
    // Media is always read through this portal's authenticated route.
    const videoUrl = typeof clip.video_url === 'string' && /^\/api\/marketplace\/native\/clips\/[a-f0-9]{32}\/video$/.test(clip.video_url) ? clip.video_url : '';
    return <article className="border-t border-rule pt-3 space-y-3">
        <h4 className="font-medium text-sm text-ink">{clip.title || 'Your campaign clip'}</h4>
        {videoUrl && <video controls preload="metadata" src={videoUrl} className="max-h-80 w-full rounded-input bg-black" />}
        {availablePlatforms.length === 0 ? <p className="text-xs text-muted">Publishing has already been requested for every eligible platform. Follow the existing requests below.</p> : <form className="space-y-3" onSubmit={submit}>
            <label className="block text-sm text-ink2">Publish to
                <select className="input-field mt-1" value={selectedPlatform} disabled={busy || !configured} onChange={(event) => setPlatform(event.target.value)}>
                    {availablePlatforms.map((id) => <option key={id} value={id}>{platformLabel(id)}</option>)}
                </select>
            </label>
            <label className="block text-sm text-ink2">Post title
                <input className="input-field mt-1" value={title} maxLength={180} disabled={busy || !configured} onChange={(event) => setTitle(event.target.value)} />
            </label>
            <label className="block text-sm text-ink2">Post caption
                <textarea className="input-field mt-1" rows={3} value={caption} maxLength={5000} disabled={busy || !configured} onChange={(event) => setCaption(event.target.value)} />
            </label>
            {campaign.reward_policy.disclaimer && <p className="text-xs text-muted whitespace-pre-wrap">The required disclaimer is added to your caption: {campaign.reward_policy.disclaimer}</p>}
            <label className="block text-sm text-ink2">Schedule time (optional)
                <input className="input-field mt-1" type="datetime-local" value={scheduled} disabled={busy || !configured} onChange={(event) => setScheduled(event.target.value)} />
                <span className="block text-xs text-muted mt-1">Your local time, within the next seven days. Leave empty to publish now.</span>
            </label>
            <label className="flex gap-2 items-start text-sm text-ink2">
                <input className="accent-brass mt-1" type="checkbox" required checked={acknowledged} disabled={busy || !configured} onChange={(event) => setAcknowledged(event.target.checked)} />
                I will keep the post public and will not buy views or promote it with paid traffic. Only verified eligible organic views earn rewards.
            </label>
            <button className="btn-primary text-xs" type="submit" disabled={busy || !configured}>Confirm campaign post</button>
        </form>}
    </article>;
}

export default function CreatorNativeCampaign({ campaign, native, busy, onAction }) {
    const [start, setStart] = useState(0);
    const [end, setEnd] = useState(600);
    const [acknowledged, setAcknowledged] = useState(false);
    const [requestId] = useState(marketplaceRequestId);
    const rules = campaign.reward_policy;
    const requests = (native?.clip_requests || []).filter((item) => item.campaign_id === campaign.id);
    const clips = (native?.clips || []).filter((item) => item.campaign_id === campaign.id);
    const posts = (native?.post_requests || []).filter((item) => item.campaign_id === campaign.id);
    const tracked = (native?.posts || []).filter((item) => item.campaign_id === campaign.id);
    const configured = native?.capabilities?.enabled && native.capabilities.clipping_configured;
    async function create(event) {
        event.preventDefault();
        await onAction(`/native/campaigns/${encodeURIComponent(campaign.id)}/clips`, { request_id: requestId,
            source_start: Number(start), source_end: Number(end), rights_acknowledged: acknowledged });
    }
    return <section className="border-t border-rule pt-3 space-y-3" aria-label="Campaign clip workflow">
        <h3 className="font-medium text-ink text-sm">Create and post from the authorized source</h3>
        {marketplaceProviderUrl(rules.source_url) && <a className="text-sm text-brass hover:underline" href={rules.source_url} target="_blank" rel="noreferrer">Open campaign source</a>}
        <p className="text-sm text-ink2 whitespace-pre-wrap">{rules.rights_grant}</p>
        <p className="text-xs text-muted">{rules.mode === 'cpm' ? `${money(rules.rate_cents_per_1000, campaign.currency)} per 1,000 eligible views` : `${money(campaign.reward_cents, campaign.currency)} after the view minimum`}
            {' · '}{Number(rules.min_views).toLocaleString()} minimum eligible views · {rules.tracking_days} days of tracking · {rules.hold_days} day reward hold · {money(rules.payout_min_cents, campaign.currency)} minimum payout.</p>
        {rules.ends_at && <p className="text-xs text-muted">Campaign ends {new Date(rules.ends_at).toLocaleString()}.</p>}
        {!configured && <p className="text-sm text-muted">Campaign clipping is not configured by the owner yet.</p>}
        {requests.length === 0 && <form onSubmit={create} className="space-y-3">
            <p className="text-xs text-muted">One included clip per creator and campaign. Select 1–10 minutes of the source for the clip generator.</p>
            <div className="grid sm:grid-cols-2 gap-3">
                <label className="text-sm text-ink2">Source start (seconds)
                    <input className="input-field mt-1" type="number" min={0} max={86400} step="any" required value={start} disabled={busy || !configured} onChange={(event) => setStart(event.target.value)} />
                </label>
                <label className="text-sm text-ink2">Source end (seconds)
                    <input className="input-field mt-1" type="number" min={Number(start) + 60} max={Math.min(86400, Number(start) + 600)} step="any" required value={end} disabled={busy || !configured} onChange={(event) => setEnd(event.target.value)} />
                </label>
            </div>
            <label className="flex gap-2 items-start text-sm text-ink2"><input type="checkbox" className="accent-brass mt-1" required checked={acknowledged} disabled={busy || !configured} onChange={(event) => setAcknowledged(event.target.checked)} />I accept the source rights grant and campaign reward terms above.</label>
            <button type="submit" className="btn-primary text-xs" disabled={busy || !configured}>Create included campaign clip</button>
        </form>}
        {requests.map((item) => <p key={item.id} role="status" className="text-sm text-muted">Clip: {item.message || item.status}</p>)}
        {clips.map((clip) => <NativePostForm key={`${clip.id}:${posts.length}`} clip={clip} campaign={campaign} posts={posts} busy={busy}
            configured={native?.capabilities?.enabled && native.capabilities.publishing_configured} onAction={onAction} />)}
        {posts.map((item) => <p key={item.id} role="status" className="text-sm text-muted">{platformLabel(item.platform)} post: {item.message || item.status}</p>)}
        {tracked.map((item) => <div className="border-t border-rule pt-3 text-sm text-muted space-y-1" key={item.id}>
            {marketplaceProviderUrl(item.post_url) && <a href={item.post_url} target="_blank" rel="noreferrer" className="text-brass hover:underline">Open published {platformLabel(item.platform)} clip</a>}
            <p>{Number(item.latest_views || 0).toLocaleString()} observed views · {Number(item.eligible_views || 0).toLocaleString()} eligible views · {money(item.accrued_cents, item.currency)} accrued</p>
            <p>Eligibility: {item.eligibility}. {item.review_note}</p>
        </div>)}
    </section>;
}
