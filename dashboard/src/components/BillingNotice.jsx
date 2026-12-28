import React, { useState, useEffect, useRef } from 'react';
import { AlertTriangle, CalendarClock, Loader2, X } from 'lucide-react';
import { useAuth } from '../contexts/AuthContext';
import { apiJson } from '../lib/api';
import { track } from '../lib/analytics';
import { usePayOverdue } from '../lib/payOverdue';

// Billing states a subscriber has to act on, shown on every screen of the app
// and not only on the account page, which most people never open:
// - a renewal whose card was declined (Stripe keeps retrying, the plan's
//   minutes are off until it goes through): one click to pay that invoice;
// - a plan set to end at the period end: the date, what happens to the clips,
//   and one click to keep it (the same /api/billing/resume as the account page).
// Mirrors AccountPage's PAYMENT_ISSUE_STATES minus 'incomplete' (a checkout
// that never started is not a renewal to rescue).
const PAYMENT_ISSUE_STATES = ['past_due', 'unpaid', 'paused'];
// With an invoice to pay. A paused plan has none: it needs a card on file.
const OWING_STATES = ['past_due', 'unpaid'];
const KEEPABLE_STATES = ['active', 'trialing'];

const fmtDay = (iso) => {
  if (!iso) return null;
  try { return new Date(iso).toLocaleDateString('en-US', { month: 'long', day: 'numeric' }); } catch (_) { return null; }
};

// Dismissed per state and period, so a new period or a new problem shows again.
const dismissKey = (kind, me) => `os_billing_notice_${kind}_${me?.period_end || ''}`;

export default function BillingNotice() {
  const { me, plan, refreshMe } = useAuth();
  const { pay, paying } = usePayOverdue();
  const [busy, setBusy] = useState(false);
  const inFlightRef = useRef(false);
  const [dismissed, setDismissed] = useState(null);

  const status = me?.status;
  const kind = !me || !me.has_billing_account ? null
    : PAYMENT_ISSUE_STATES.includes(status) ? 'payment'
    : (me.cancel_at_period_end && KEEPABLE_STATES.includes(status)) ? 'ending'
    : null;

  let hidden = false;
  try { hidden = !!kind && localStorage.getItem(dismissKey(kind, me)) === '1'; } catch (_) { /* ignore */ }

  useEffect(() => {
    if (kind && !hidden) track('BillingNoticeSeen', { props: { kind, plan: plan || null } });
    // Once per kind and period end, not on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kind, me?.period_end]);

  if (!kind || hidden || dismissed === kind) return null;

  const claim = () => {
    if (inFlightRef.current) return false;
    inFlightRef.current = true;
    setBusy(true);
    return true;
  };
  const release = () => { inFlightRef.current = false; setBusy(false); };

  const openPortal = async () => {
    if (!claim()) return;
    track('BillingNoticeClicked', { props: { kind, plan: plan || null } });
    try {
      const { url } = await apiJson('/api/billing/portal', { method: 'POST' });
      window.location.href = url;
    } catch (_) { release(); alert('Could not open billing portal.'); }
  };

  const payNow = () => {
    track('BillingNoticeClicked', { props: { kind, plan: plan || null, action: 'pay_invoice' } });
    pay();
  };

  const keepPlan = async () => {
    if (!claim()) return;
    track('BillingNoticeClicked', { props: { kind, plan: plan || null } });
    try {
      await apiJson('/api/billing/resume', { method: 'POST' });
      track('SubscriptionResumed', { props: { plan: plan || null, source: 'billing_notice' } });
      await refreshMe();
    } catch (e) { alert(e?.detail || 'Could not resume your subscription.'); }
    release();
  };

  const dismiss = () => {
    try { localStorage.setItem(dismissKey(kind, me), '1'); } catch (_) { /* ignore */ }
    track('BillingNoticeDismissed', { props: { kind } });
    setDismissed(kind);
  };

  const endsOn = fmtDay(me.period_end);
  const isPayment = kind === 'payment';
  const owes = OWING_STATES.includes(status);
  const working = busy || paying;

  return (
    <div className={`mx-3 sm:mx-6 mt-3 px-3.5 sm:px-4 py-3 rounded-card border flex flex-wrap items-center justify-between gap-2.5 sm:gap-4 shrink-0 animate-fade ${isPayment ? 'border-warn/40 bg-warn/5' : 'border-brass/40 bg-brass/5'}`}>
      <div className="flex items-start sm:items-center gap-2.5 sm:gap-3 text-sm text-ink2 min-w-0 flex-1">
        {isPayment
          ? <AlertTriangle size={16} className="shrink-0 text-warn mt-0.5 sm:mt-0" />
          : <CalendarClock size={16} className="shrink-0 text-brass mt-0.5 sm:mt-0" />}
        <div className="min-w-0">
          {isPayment ? (
            <>
              <span className="font-medium text-ink">{owes ? "Your last payment didn't go through." : "We couldn't charge your card."}</span>{' '}
              <span className="text-muted">
                {owes
                  ? "Your plan's minutes are on hold. Pay the pending invoice with any card and they come back."
                  : "Your plan's minutes are on hold. Update your card to get them back."}
              </span>
            </>
          ) : (
            <>
              <span className="font-medium text-ink">
                Your <span className="capitalize">{plan}</span> plan ends {endsOn ? `on ${endsOn}` : 'at the end of this period'}.
              </span>{' '}
              <span className="text-muted">
                After that your clips are deleted 7 days later and new ones carry a watermark.
              </span>
            </>
          )}
        </div>
      </div>
      <div className="flex items-center gap-2 w-full sm:w-auto">
        <button onClick={owes ? payNow : isPayment ? openPortal : keepPlan} disabled={working}
                className="btn-primary px-3 py-1.5 text-xs shrink-0 flex-1 sm:flex-none">
          {working ? <Loader2 size={14} className="animate-spin" /> : owes ? 'Pay now' : isPayment ? 'Update card' : 'Keep my plan'}
        </button>
        <button onClick={dismiss} aria-label="dismiss" className="p-1.5 text-muted hover:text-ink shrink-0">
          <X size={14} />
        </button>
      </div>
    </div>
  );
}
