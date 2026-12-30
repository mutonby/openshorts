import React, { useState, useEffect, useRef } from 'react';
import { Check, Loader2, Zap, ArrowRight } from 'lucide-react';
import { apiJson } from '../lib/api';
import { track } from '../lib/analytics';
import { useBackFromStripe } from '../lib/backFromStripe';
import Modal from './ui/Modal';
import SegmentedControl from './ui/SegmentedControl';

const PLAN_ORDER = ['starter', 'creator', 'pro'];
const FREE_MINUTES = 20;
const getAmount = (e) => e?.amount ?? e?.unit_amount ?? 0;
const fmt = (a, c) => new Intl.NumberFormat('en-US', { style: 'currency', currency: (c || 'usd').toUpperCase(), minimumFractionDigits: 0, maximumFractionDigits: 0 }).format((a || 0) / 100);

// Welcome popup after sign-up, instead of dumping the user on the pricing page.
// Free is the default (any Google or permanent-email account qualifies), paid
// plans check out inline with Yearly (Save 52%) / Monthly toggle.
export default function PlanChoiceModal({ onClose }) {
  const [plans, setPlans] = useState([]);
  const [interval, setInterval] = useState('year');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(null);
  // Same-tick guard against a double click before the buttons re-render.
  const inFlightRef = useRef(false);
  useBackFromStripe(() => { inFlightRef.current = false; setBusy(null); });

  useEffect(() => {
    apiJson('/api/billing/plans')
      .then((d) => setPlans(d.plans || []))
      .catch(() => setPlans([]))
      .finally(() => setLoading(false));
  }, []);

  const byPlanInterval = (p, intv) => plans.find((x) => x.plan === p && x.interval === intv);

  // Same three events and stash as TopUpModal/PricingSection, so a plan bought
  // here shows up in the funnel and in the Subscribed goal.
  const checkout = async (price_id) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setBusy(price_id);
    const entry = plans.find((p) => p.price_id === price_id) || {};
    const props = { kind: 'subscription', plan: entry.plan || null, interval: entry.interval || null, minutes: entry.minutes, source: 'plan_choice' };
    track('CheckoutStarted', { props });
    try {
      localStorage.setItem('os_pending_checkout', JSON.stringify({
        plan: entry.plan, interval: entry.interval, amount: getAmount(entry), currency: entry.currency,
      }));
    } catch (_) { /* ignore storage errors */ }
    try {
      const { url } = await apiJson('/api/billing/checkout', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ price_id, source: props.source }),
      });
      track('CheckoutRedirected', { props });
      window.location.href = url;
    } catch (e) {
      track('CheckoutFailed', { props: { ...props, reason: String(e?.detail || e?.message || 'unknown').slice(0, 120) } });
      inFlightRef.current = false;
      setBusy(null);
      alert(e?.detail || 'Could not start checkout. Please try again.');
    }
  };

  const startFree = () => {
    // A signed-in user with a valid account is already on Free — just start.
    onClose();
  };

  return (
    <Modal isOpen onClose={onClose} eyebrow="WELCOME" title="Pick how you want to start" size="lg">
      {loading ? (
        <div className="flex justify-center py-10"><Loader2 className="animate-spin text-brass" /></div>
      ) : (
        <div className="grid sm:grid-cols-2 gap-4">
          {/* Free — the default */}
          <div className="card p-5 flex flex-col">
            <div className="flex items-center justify-between mb-1">
              <h3 className="font-display lowercase text-lg text-ink">free</h3>
              <span className="badge-ok">$0</span>
            </div>
            <p className="text-muted text-xs mb-3 lowercase">try it on your own videos</p>
            <ul className="space-y-1.5 text-sm text-ink2 mb-4 flex-1">
              <li className="flex items-start gap-2"><Check size={15} className="text-ok shrink-0 mt-0.5" /> <span><b>{FREE_MINUTES} min</b> / month</span></li>
              <li className="flex items-start gap-2"><Check size={15} className="text-ok shrink-0 mt-0.5" /> <span>No credit card</span></li>
              <li className="flex items-start gap-2"><Check size={15} className="text-muted shrink-0 mt-0.5" /> <span className="text-muted">Watermark · clips kept 7 days</span></li>
            </ul>
            <button onClick={startFree} className="w-full btn-ghost text-sm">
              Start free <ArrowRight size={15} />
            </button>
            <p className="text-center text-[11px] text-muted mt-2 lowercase">no card · start clipping now</p>
          </div>

          {/* Paid — yearly (Save 52%) / monthly toggle with Creator highlighted */}
          <div className="card p-5 flex flex-col border-brass">
            <div className="flex items-center justify-between mb-1">
              <h3 className="font-display lowercase text-lg text-ink">paid plans</h3>
              <Zap size={16} className="text-brass" />
            </div>
            <p className="text-muted text-xs mb-3 lowercase">no watermark · auto-posting · autopilot · brand kit</p>
            <div className="mb-3">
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
            <div className="space-y-2 flex-1">
              {PLAN_ORDER.map((p) => {
                const monthly = byPlanInterval(p, 'month');
                const yearly = byPlanInterval(p, 'year');
                const starterMonthlyOnly = interval === 'year' && p === 'starter';
                const e = starterMonthlyOnly ? (monthly || yearly) : (interval === 'year' ? (yearly || monthly) : monthly);
                if (!e) return null;
                const isYearly = e.interval === 'year' && !starterMonthlyOnly;
                const perMonth = isYearly ? Math.round(getAmount(e) / 12) : getAmount(e);
                const monthlyAmt = getAmount(monthly);
                const isPopular = p === 'creator';
                const minsLabel = isYearly
                  ? `${(e.upfront_annual || e.minutes >= 1200 ? e.minutes : (e.monthly_minutes || e.minutes) * 12).toLocaleString()} min upfront`
                  : `${e.monthly_minutes || e.minutes} min/mo`;
                return (
                  <button
                    key={p}
                    onClick={() => checkout(e.price_id)}
                    disabled={busy !== null}
                    className={`w-full flex items-center justify-between border rounded-input px-3 py-2 text-left transition-colors disabled:opacity-50 ${
                      isPopular
                        ? 'border-brass bg-brass/5 hover:bg-brass/10'
                        : 'border-rule hover:border-brass'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="text-sm text-ink font-medium capitalize">{p}</span>
                        {isPopular && <span className="badge-brass text-[9px] py-0 px-1.5">popular</span>}
                      </div>
                      <span className="text-[11px] text-muted block">
                        {minsLabel}{starterMonthlyOnly ? ' · monthly only' : isYearly ? ` · ${fmt(getAmount(e), e.currency)}/yr` : ''}
                      </span>
                    </div>
                    <div className="text-right shrink-0 ml-2">
                      {isYearly && monthlyAmt > perMonth && (
                        <span className="text-[11px] text-muted line-through mr-1 tabular-nums">{fmt(monthlyAmt, e.currency)}</span>
                      )}
                      <span className="readout text-ink">{busy === e.price_id ? '…' : `${fmt(perMonth, e.currency)}/mo`}</span>
                    </div>
                  </button>
                );
              })}
            </div>
            <button onClick={() => { onClose(); window.location.hash = '#/pricing'; }}
              className="text-center text-[11px] text-muted mt-3 lowercase hover:text-ink transition-colors">
              see full pricing &amp; $9 one-off pack →
            </button>
          </div>
        </div>
      )}
    </Modal>
  );
}
