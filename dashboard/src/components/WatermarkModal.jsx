import React, { useEffect, useState, useRef } from 'react';
import { Loader2, Sparkles, Clock, Check, Lock } from 'lucide-react';
import Modal from './ui/Modal';
import SegmentedControl from './ui/SegmentedControl';
import { apiJson } from '../lib/api';
import { track } from '../lib/analytics';
import { useBackFromStripe } from '../lib/backFromStripe';

const DISMISS_KEY = 'os_watermark_notice_dismissed';
const SEEN_PREFIX = 'os_watermark_noticed_';

const getAmount = (e) => e?.amount ?? e?.unit_amount ?? 0;
const fmt = (amount, currency) => new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: (currency || 'usd').toUpperCase(),
  minimumFractionDigits: 0, maximumFractionDigits: 0,
}).format((amount || 0) / 100);

// eslint-disable-next-line react-refresh/only-export-components
export function watermarkNoticeDismissed(jobId = null) {
  try {
    if (localStorage.getItem(DISMISS_KEY) === '1') return true;
    // Once per job: the results view shows it when the clips land, so the
    // first download of the same job must not show it a second time.
    return !!(jobId && sessionStorage.getItem(SEEN_PREFIX + jobId) === '1');
  } catch { return false; }
}

// eslint-disable-next-line react-refresh/only-export-components
export function markWatermarkNoticed(jobId) {
  try { if (jobId) sessionStorage.setItem(SEEN_PREFIX + jobId, '1'); } catch { /* ignore */ }
}

export default function WatermarkModal({
  onClose,
  onContinue,
  onUpgrade,
  previewSrc = null,
  source = 'download',
  jobId = null,
  locked = false,
}) {
  const [dontShow, setDontShow] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [plans, setPlans] = useState([]);
  const [topups, setTopups] = useState([]);
  const [interval, setInterval] = useState('year');
  const [busyPrice, setBusyPrice] = useState(null);
  const inFlightRef = useRef(false);
  useBackFromStripe(() => { inFlightRef.current = false; setBusyPrice(null); });

  useEffect(() => {
    if (!locked) markWatermarkNoticed(jobId);
    track(locked ? 'FreeClipLockedModalSeen' : 'WatermarkNoticeSeen', { props: { source } });
  }, [jobId, source, locked]);

  useEffect(() => {
    apiJson('/api/billing/plans')
      .then((d) => {
        setPlans(d.plans || []);
        setTopups(d.topups || []);
      })
      .catch(() => {});
  }, []);

  const close = (proceed) => {
    if (!locked && dontShow) {
      try { localStorage.setItem(DISMISS_KEY, '1'); } catch { /* ignore */ }
    }
    if (proceed && !locked) onContinue?.();
    onClose();
  };

  const startCheckout = async (entry, kind = 'subscription') => {
    if (!entry?.price_id || inFlightRef.current) return;
    inFlightRef.current = true;
    setBusyPrice(entry.price_id);
    const checkoutSource = locked ? 'free_clip_locked' : 'watermark';
    const amt = getAmount(entry);
    const props = {
      kind,
      plan: entry.plan || null,
      interval: entry.interval || 'one_time',
      minutes: entry.minutes,
      source: checkoutSource,
    };
    track('WatermarkNoticeUpgrade', { props: { source, kind, plan: entry.plan || null } });
    track('CheckoutStarted', { props });
    if (kind === 'subscription') {
      try {
        localStorage.setItem('os_pending_checkout', JSON.stringify({
          plan: entry.plan, interval: entry.interval, amount: amt, currency: entry.currency,
        }));
      } catch (_) { /* ignore */ }
    }
    try {
      const { url } = await apiJson('/api/billing/checkout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ price_id: entry.price_id, source: checkoutSource }),
      });
      track('CheckoutRedirected', { props });
      window.location.href = url;
    } catch (e) {
      track('CheckoutFailed', { props: { ...props, reason: String(e?.detail || e?.message || 'unknown').slice(0, 120) } });
      inFlightRef.current = false;
      setBusyPrice(null);
      alert(e?.detail || 'Could not start checkout. Please try again.');
    }
  };

  const byPlanInterval = (p, intv) => plans.find((x) => x.plan === p && x.interval === intv);
  const starterMonthly = byPlanInterval('starter', 'month');
  const creatorEntry = interval === 'year'
    ? (byPlanInterval('creator', 'year') || byPlanInterval('creator', 'month'))
    : byPlanInterval('creator', 'month');
  const creatorMonthly = byPlanInterval('creator', 'month');
  const creatorIsYearly = creatorEntry?.interval === 'year';
  const creatorPerMonth = creatorIsYearly ? Math.round(getAmount(creatorEntry) / 12) : getAmount(creatorEntry);
  const creatorUpfrontMins = creatorIsYearly
    ? (creatorEntry?.upfront_annual || (creatorEntry?.minutes || 0) >= 1200 ? creatorEntry.minutes : (creatorEntry?.monthly_minutes || creatorEntry?.minutes || 300) * 12)
    : null;
  const topup60 = topups.find((t) => t.lookup_key === 'topup_60' || t.minutes === 60) || topups[0] || null;

  const src = previewSrc && !previewFailed ? previewSrc : '/demo/clip-vertical.mp4';

  return (
    <Modal
      isOpen
      onClose={() => close(false)}
      eyebrow={locked ? 'FREE PLAN · HD LOCKED' : 'FREE PLAN'}
      title={locked ? 'Unlock all clips in HD without watermark' : 'Want the watermark off?'}
      size="lg"
    >
      <p className="text-muted text-sm mb-4">
        {locked ? (
          <>
            Free accounts can preview every clip and download the first 2. Upgrade — or grab a one-off pack — to{' '}
            <b className="text-ink font-medium">unlock all clips in HD with zero watermark on the spot</b>, no re-render needed.
          </>
        ) : (
          <>
            Clips on the free plan carry the OpenShorts mark and are deleted after 7 days.
            Upgrade and <b className="text-ink font-medium">these exact clips lose the mark on the spot</b>,
            no re-render, and stay in your library for good.
          </>
        )}
      </p>

      {!locked && (
        <div className="rounded-card border border-rule overflow-hidden bg-paper mb-4">
          <video
            key={src}
            src={src}
            autoPlay
            muted
            loop
            playsInline
            onError={() => setPreviewFailed(true)}
            className="w-full max-h-40 object-cover"
          />
        </div>
      )}

      {/* Yearly (Save 52%) / Monthly toggle */}
      <div className="max-w-xs mx-auto mb-4">
        <SegmentedControl
          size="sm"
          value={interval}
          onChange={setInterval}
          options={[
            { value: 'year', label: 'Yearly', hint: 'Save 52%' },
            { value: 'month', label: 'Monthly' },
          ]}
        />
      </div>

      {/* Highlighted Creator + accessible Starter */}
      <div className="grid sm:grid-cols-2 gap-3 mb-4">
        {creatorEntry && (
          <div className="relative card p-4 border-brass flex flex-col">
            <span className="absolute -top-2.5 right-3 badge-float">
              <Sparkles size={10} /> Most popular
            </span>
            <div className="flex items-baseline justify-between gap-2 mb-1">
              <h4 className="font-display lowercase text-lg text-ink">creator</h4>
              <div className="flex items-baseline gap-1.5">
                {creatorIsYearly && creatorMonthly && getAmount(creatorMonthly) > creatorPerMonth && (
                  <span className="text-xs text-muted line-through tabular-nums">
                    {fmt(getAmount(creatorMonthly), creatorEntry.currency)}
                  </span>
                )}
                <span className="font-display text-2xl text-ink tabular-nums">
                  {fmt(creatorPerMonth, creatorEntry.currency)}
                </span>
                <span className="readout">/mo</span>
              </div>
            </div>
            <p className="text-xs text-muted mb-2.5">
              {creatorIsYearly
                ? `${fmt(getAmount(creatorEntry), creatorEntry.currency)} billed yearly · ${creatorUpfrontMins?.toLocaleString()} min upfront`
                : `${creatorEntry.monthly_minutes || creatorEntry.minutes} min/mo · billed monthly`}
            </p>
            <ul className="space-y-1 text-xs text-ink2 mb-3 flex-1">
              <li className="flex items-center gap-1.5"><Check size={13} className="text-ok shrink-0" /> No watermark · unused minutes roll over</li>
              <li className="flex items-center gap-1.5"><Check size={13} className="text-ok shrink-0" /> Auto-posting · Autopilot · Brand Kit</li>
            </ul>
            <button
              onClick={() => startCheckout(creatorEntry, 'subscription')}
              disabled={busyPrice !== null}
              className="btn-primary w-full py-2 text-xs"
            >
              {busyPrice === creatorEntry.price_id
                ? <Loader2 size={15} className="animate-spin" />
                : locked
                  ? `Unlock all clips · ${fmt(creatorPerMonth, creatorEntry.currency)}/mo`
                  : `Get creator · ${fmt(creatorPerMonth, creatorEntry.currency)}/mo`}
            </button>
          </div>
        )}

        {starterMonthly && (
          <div className="card p-4 flex flex-col">
            <div className="flex items-baseline justify-between gap-2 mb-1">
              <h4 className="font-display lowercase text-lg text-ink">starter</h4>
              <div className="flex items-baseline gap-1">
                <span className="font-display text-2xl text-ink tabular-nums">
                  {fmt(getAmount(starterMonthly), starterMonthly.currency)}
                </span>
                <span className="readout">/mo</span>
              </div>
            </div>
            <p className="text-xs text-muted mb-2.5">
              {starterMonthly.monthly_minutes || starterMonthly.minutes} source min / mo · monthly billing
            </p>
            <ul className="space-y-1 text-xs text-ink2 mb-3 flex-1">
              <li className="flex items-center gap-1.5"><Check size={13} className="text-ok shrink-0" /> No watermark · permanent library</li>
              <li className="flex items-center gap-1.5"><Check size={13} className="text-ok shrink-0" /> Cancel anytime</li>
            </ul>
            <button
              onClick={() => startCheckout(starterMonthly, 'subscription')}
              disabled={busyPrice !== null}
              className="btn-ghost w-full py-2 text-xs"
            >
              {busyPrice === starterMonthly.price_id
                ? <Loader2 size={15} className="animate-spin" />
                : `Get starter · ${fmt(getAmount(starterMonthly), starterMonthly.currency)}/mo`}
            </button>
          </div>
        )}
      </div>

      {/* $9 One-off pack secondary option */}
      {topup60 && (
        <div className="rounded-card border border-rule bg-paper px-3.5 py-3 mb-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-2.5 text-xs">
            <Clock size={15} className="text-brass shrink-0 mt-0.5" />
            <div>
              <span className="text-ink font-medium">
                Only need this video? One-off pack — {fmt(getAmount(topup60), topup60.currency)} ({topup60.minutes} min, no watermark, no subscription)
              </span>
              <span className="block text-muted mt-0.5">Priority queue · Minutes never expire · Unlocks all clips right away</span>
            </div>
          </div>
          <button
            onClick={() => startCheckout(topup60, 'topup')}
            disabled={busyPrice !== null}
            className="btn-quiet text-xs px-3 py-1.5 whitespace-nowrap shrink-0 border border-rule2 hover:border-brass"
          >
            {busyPrice === topup60.price_id
              ? <Loader2 size={14} className="animate-spin" />
              : `Buy ${fmt(getAmount(topup60), topup60.currency)} pack`}
          </button>
        </div>
      )}

      <div className="flex items-center justify-between gap-4 flex-wrap pt-1 border-t border-rule">
        {!locked ? (
          <label className="flex items-center gap-2 text-xs text-muted cursor-pointer">
            <input
              type="checkbox"
              checked={dontShow}
              onChange={(e) => setDontShow(e.target.checked)}
              className="accent-brass"
            />
            Don't show this again
          </label>
        ) : (
          <span className="flex items-center gap-1.5 text-xs text-muted">
            <Lock size={12} className="text-brass" /> Clips 1–2 remain free to download
          </span>
        )}
        <div className="flex items-center gap-2">
          {!locked ? (
            <button onClick={() => close(true)} disabled={busyPrice !== null} className="btn-ghost px-4 py-2 text-xs">
              {source === 'download' ? 'Download anyway' : 'Keep the watermark'}
            </button>
          ) : (
            <button onClick={() => close(false)} disabled={busyPrice !== null} className="btn-quiet px-4 py-2 text-xs">
              Maybe later
            </button>
          )}
          <button
            onClick={() => {
              close(false);
              if (onUpgrade) onUpgrade({ source: locked ? 'free_clip_locked' : 'watermark', highlight: 'creator' });
              else window.location.hash = '#/pricing';
            }}
            className="text-xs text-muted hover:text-ink underline underline-offset-2 px-2 py-1"
          >
            See all plans
          </button>
        </div>
      </div>
    </Modal>
  );
}
