import { marketplaceCurrencyScale } from '../lib/creatorMarketplace';

const DEFAULT = { mode: 'cpm', source_url: '', rights_granted: false, rights_grant: '', disclaimer: '', ends_at: null,
    rate_cents_per_1000: 100, min_views: 1000, tracking_days: 30, hold_days: 5, payout_min_cents: 1000,
    max_reward_cents: null, inactivity_days: 30, native_only: true };

function localDate(value) {
    if (!value) return '';
    const date = new Date(value);
    return Number.isFinite(date.getTime()) ? new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16) : '';
}

export default function MarketplaceRewardPolicyEditor({ value, currency, onChange, disabled }) {
    const scale = marketplaceCurrencyScale(currency);
    const change = (name, next) => onChange({ ...value, [name]: next });
    return <fieldset className="space-y-3 border-t border-rule pt-3" disabled={disabled}>
        <label className="flex gap-2 items-start text-sm text-ink2">
            <input type="checkbox" className="accent-brass mt-1" checked={Boolean(value)}
                onChange={(event) => onChange(event.target.checked ? { ...DEFAULT } : null)} />
            Use a source campaign reward policy
        </label>
        {value && <>
            <p className="text-xs text-muted">Only clips created and posted through the campaign workflow qualify. Source and reward terms become fixed when creators start using them.</p>
            <label className="block text-sm text-ink2">Authorized source video URL
                <input type="url" className="input-field mt-1" required pattern="https://.+" maxLength={2083} value={value.source_url}
                    onChange={(event) => change('source_url', event.target.value)} />
            </label>
            <label className="block text-sm text-ink2">Creator rights grant
                <textarea className="input-field mt-1" required minLength={10} maxLength={10000} rows={3} value={value.rights_grant}
                    onChange={(event) => change('rights_grant', event.target.value)} />
            </label>
            <label className="flex gap-2 items-start text-sm text-ink2">
                <input type="checkbox" className="accent-brass mt-1" required checked={value.rights_granted}
                    onChange={(event) => change('rights_granted', event.target.checked)} />
                I have the rights to grant creators permission to clip and publish this source under these terms.
            </label>
            <label className="block text-sm text-ink2">Required post disclaimer
                <textarea className="input-field mt-1" maxLength={2000} rows={2} value={value.disclaimer}
                    onChange={(event) => change('disclaimer', event.target.value)} />
            </label>
            <div className="grid sm:grid-cols-2 gap-3">
                <label className="text-sm text-ink2">Reward calculation
                    <select className="input-field mt-1" value={value.mode} onChange={(event) => change('mode', event.target.value)}>
                        <option value="fixed">Fixed reward after minimum eligible views</option>
                        <option value="cpm">Reward per 1,000 eligible views</option>
                    </select>
                </label>
                {value.mode === 'cpm' && <label className="text-sm text-ink2">Rate per 1,000 eligible views
                    <input type="number" className="input-field mt-1" required min={1 / scale} max={100000000 / scale} step={1 / scale}
                        value={value.rate_cents_per_1000 / scale} onChange={(event) => change('rate_cents_per_1000', Math.round(Number(event.target.value) * scale))} />
                </label>}
                <label className="text-sm text-ink2">Minimum eligible views
                    <input type="number" className="input-field mt-1" required min="1" max="1000000000" step="1" value={value.min_views}
                        onChange={(event) => change('min_views', Number(event.target.value))} />
                </label>
                <label className="text-sm text-ink2">Track views for days
                    <input type="number" className="input-field mt-1" required min="1" max="90" step="1" value={value.tracking_days}
                        onChange={(event) => change('tracking_days', Number(event.target.value))} />
                </label>
                <label className="text-sm text-ink2">Hold rewards for days after publication
                    <input type="number" className="input-field mt-1" required min="0" max="90" step="1" value={value.hold_days}
                        onChange={(event) => change('hold_days', Number(event.target.value))} />
                </label>
                <label className="text-sm text-ink2">Minimum creator payout
                    <input type="number" className="input-field mt-1" required min={1 / scale} max={100000000 / scale} step={1 / scale}
                        value={value.payout_min_cents / scale} onChange={(event) => change('payout_min_cents', Math.round(Number(event.target.value) * scale))} />
                </label>
                <label className="text-sm text-ink2">Maximum reward per post (optional)
                    <input type="number" className="input-field mt-1" min={1 / scale} max={100000000 / scale} step={1 / scale}
                        value={value.max_reward_cents == null ? '' : value.max_reward_cents / scale}
                        onChange={(event) => change('max_reward_cents', event.target.value === '' ? null : Math.round(Number(event.target.value) * scale))} />
                </label>
                <label className="text-sm text-ink2">Campaign end (optional)
                    <input type="datetime-local" className="input-field mt-1" value={localDate(value.ends_at)}
                        onChange={(event) => change('ends_at', event.target.value ? new Date(event.target.value).toISOString() : null)} />
                </label>
                {!value.ends_at && <label className="text-sm text-ink2">Close after days without a campaign post
                    <input type="number" className="input-field mt-1" required min="1" max="365" step="1" value={value.inactivity_days}
                        onChange={(event) => change('inactivity_days', Number(event.target.value))} />
                </label>}
            </div>
        </>}
    </fieldset>;
}
