import React, { useEffect, useState } from 'react';
import { BarChart3, ExternalLink, Loader2, RefreshCw } from 'lucide-react';
import { apiJson } from '../lib/api';

const fmtNum = (n) => new Intl.NumberFormat('en-US', {
  notation: (n || 0) >= 10000 ? 'compact' : 'standard',
  maximumFractionDigits: 1,
}).format(n || 0);

const fmtDay = (iso) => {
  const d = iso ? new Date(iso) : null;
  return d && !Number.isNaN(d.getTime())
    ? d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
    : '';
};

const PERIODS = {
  last_week: 'Last 7 days',
  last_month: 'Last 30 days',
  last_3months: 'Last 90 days',
};

// Post-publication analytics: what the clips published from OpenShorts did out
// there. The server keeps only posts that went out through Upload-Post in the
// last 30 days (the vendor cache also holds the creator's native posts, with
// lifetime views), so every number is "views so far" on those posts, as of the
// cache's last snapshot. Paid-only by nature (social posting itself is paid in
// cloud): a 402 or any other failure simply hides the card.
export default function SocialAnalyticsCard({ uploadUserId, uploadPostKey, showControls = false } = {}) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [period, setPeriod] = useState('last_month');
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const query = new URLSearchParams({ period });
    if (uploadUserId) query.set('user', uploadUserId);
    const headers = uploadPostKey ? { 'X-Upload-Post-Key': uploadPostKey } : {};
    setData(null);
    setLoading(true);
    setError('');
    apiJson(`/api/social/analytics/impressions?${query}`, { headers, signal: controller.signal })
      .then((imp) => { if (!controller.signal.aborted) setData(imp); })
      .catch((failure) => {
        if (!controller.signal.aborted) setError(failure.detail || 'Could not load post analytics.');
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [period, revision, uploadPostKey, uploadUserId]);

  if (!data && !showControls) return null;

  const total = data?.total_impressions || 0;
  const perPlatform = Object.entries(data?.per_platform || {})
    .filter(([, v]) => Number(v) > 0)
    .sort((a, b) => Number(b[1]) - Number(a[1]));
  const top = data?.top_posts || [];

  return (
    <div className="card p-6">
      <div className="flex items-baseline justify-between gap-4 mb-1">
        <h3 className="font-display lowercase text-lg text-ink flex items-center gap-2">
          <BarChart3 size={16} className="text-brass" /> Your posts
        </h3>
        <span className="text-muted text-xs">
          {PERIODS[period]}
          {data?.refreshing ? ' · updating'
            : data?.updated_at ? ` · updated ${fmtDay(data.updated_at)}` : ''}
        </span>
      </div>

      {showControls && (
        <div className="my-3 flex flex-wrap items-center gap-2">
          <label className="text-xs text-muted">
            <span className="sr-only">Reporting period</span>
            <select className="input-field py-1.5" value={period} onChange={(event) => setPeriod(event.target.value)}>
              {Object.entries(PERIODS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </label>
          <button type="button" disabled={loading} className="btn-quiet px-3 py-1.5 text-xs"
            onClick={() => setRevision((value) => value + 1)}>
            <RefreshCw size={14} aria-hidden="true" /> Refresh
          </button>
        </div>
      )}
      {loading ? (
        <p className="flex items-center gap-2 text-sm text-muted" role="status"><Loader2 size={14} className="animate-spin" /> Loading analytics…</p>
      ) : error ? (
        <p className="text-sm text-danger" role="alert">{error}</p>
      ) : !data?.posts_count ? (
        <p className="text-muted text-sm lowercase">
          Nothing published yet. Post a clip from your results and its views show up here.
        </p>
      ) : (
        <>
          <div className="flex items-end gap-3 mb-3">
            <span className="readout text-2xl text-ink">{fmtNum(total)}</span>
            <span className="text-muted text-sm lowercase mb-0.5">
              views on {data.posts_count} post{data.posts_count === 1 ? '' : 's'}
            </span>
          </div>

          {perPlatform.length > 0 && (
            <div className="flex flex-wrap gap-x-4 gap-y-1 mb-4 text-sm">
              {perPlatform.map(([platform, v]) => (
                <span key={platform} className="text-ink2 lowercase">
                  {platform} <span className="text-brass">{fmtNum(Number(v))}</span>
                </span>
              ))}
            </div>
          )}

          {top.length > 0 && (
            <div className="space-y-2 border-t border-rule pt-3">
              {top.map((p, i) => (
                <div key={p.post_url || i}
                     className="flex items-center justify-between gap-3 text-sm">
                  <span className="text-ink2 truncate lowercase">
                    {p.platform} · {fmtDay(p.published_at)}
                    {/^https?:\/\//.test(p.post_url || '') && (
                      <a href={p.post_url} target="_blank" rel="noreferrer"
                         className="inline-flex align-middle ml-1.5 text-muted hover:text-ink">
                        <ExternalLink size={12} />
                      </a>
                    )}
                  </span>
                  <span className="text-ink shrink-0">{fmtNum(p.views)} views</span>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
