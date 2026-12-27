import React, { useState, useRef, useEffect } from 'react';
import { Loader2, Star, PauseCircle, Tag, AlertTriangle } from 'lucide-react';
import { apiJson } from '../lib/api';
import { track } from '../lib/analytics';
import { useAuth } from '../contexts/AuthContext';
import Modal from './ui/Modal';

// Mirrors cloud/cancellation.CANCEL_REASONS. A closed list so churn can be
// counted; the text box under it is where the specifics go.
const REASONS = [
  ['too_expensive', 'Too expensive'],
  ['not_using_it', "I'm not using it enough"],
  ['one_off_project', 'I only needed it for one project'],
  ['clip_quality', "The clips weren't good enough"],
  ['missing_feature', 'Missing a feature I need'],
  ['too_complex', 'Too hard to use'],
  ['found_alternative', 'I found something better'],
  ['support', 'Bad experience with support'],
  ['other', 'Something else'],
];

const DEFAULT_PAUSE_REASONS = [
  'not_using_it',
  'one_off_project',
  'too_expensive',
  'other',
  'too_complex',
];

const DETAIL_PROMPT = {
  too_expensive: 'What price would have worked for you?',
  clip_quality: 'What was wrong with the clips?',
  missing_feature: 'Which feature were you missing?',
  found_alternative: 'Which tool are you moving to, and what does it do better?',
  too_complex: 'Where did you get stuck?',
  support: 'What happened?',
};

const getAmount = (e) => e?.amount ?? e?.unit_amount ?? 0;

const fmtDate = (iso) => {
  if (!iso) return 'the end of your billing period';
  try {
    return new Date(iso).toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' });
  } catch (_) { return 'the end of your billing period'; }
};

// Streamlined 2-step cancel flow:
// Step 1: Reason + optional 1–5 star rating & comment (never blocks on rating).
// Step 2: Rollover/remaining minutes warning + equal-prominence Pause & Discount offers + Confirm.
export default function CancelPlanModal({ plan, periodEnd, onClose, onCanceled }) {
  const { balance, minutes } = useAuth();
  const [step, setStep] = useState(0);
  const [reason, setReason] = useState('');
  const [details, setDetails] = useState('');
  const [rating, setRating] = useState(0);
  const [hover, setHover] = useState(0);
  const [review, setReview] = useState('');
  const [publicOk, setPublicOk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [offer, setOffer] = useState(null);
  const [saved, setSaved] = useState(null);
  const [offerBalance, setOfferBalance] = useState({ rollover_minutes: null, remaining_minutes: null });
  const sending = useRef(false);

  const [pauseInfo, setPauseInfo] = useState(null);
  const [paused, setPaused] = useState(null);

  useEffect(() => {
    let cancelled = false;
    const applyPayload = (o) => {
      if (cancelled || !o) return;
      if (o?.eligible || o?.discount?.eligible) {
        setOffer(o.discount?.eligible ? o.discount : o);
      }
      if (o?.pause?.eligible || o?.pause_eligible) {
        const p = o.pause && typeof o.pause === 'object' ? o.pause : o;
        setPauseInfo({
          pause_from: p.pause_from || o.pause_from || periodEnd,
          pause_reasons: Array.isArray(p.pause_reasons) && p.pause_reasons.length
            ? p.pause_reasons
            : DEFAULT_PAUSE_REASONS,
        });
      }
      setOfferBalance({
        rollover_minutes: typeof o.rollover_minutes === 'number' ? o.rollover_minutes : null,
        remaining_minutes: typeof o.remaining_minutes === 'number' ? o.remaining_minutes : null,
      });
    };

    apiJson('/api/billing/retention-offer')
      .then(applyPayload)
      .catch(() => {});
    return () => { cancelled = true; };
  }, [periodEnd]);

  const pause = pauseInfo && (pauseInfo.pause_reasons || DEFAULT_PAUSE_REASONS).includes(reason) ? pauseInfo : null;

  const rolloverMinutes = offerBalance.rollover_minutes ?? balance?.rollover_minutes ?? minutes?.rollover_minutes ?? 0;
  const remainingMinutes = offerBalance.remaining_minutes ?? balance?.remaining ?? minutes?.remaining ?? 0;

  // What the plan costs a month, to put the discount in money.
  const [price, setPrice] = useState(null);
  useEffect(() => {
    apiJson('/api/billing/plans')
      .then((d) => setPrice((d.plans || []).find((p) => p.plan === plan && p.interval === 'month') || null))
      .catch(() => {});
  }, [plan]);
  const money = (cents) => new Intl.NumberFormat('en-US', {
    style: 'currency', currency: (price?.currency || 'usd').toUpperCase(),
    minimumFractionDigits: cents % 100 ? 2 : 0, maximumFractionDigits: 2,
  }).format(cents / 100);
  const priceAmount = getAmount(price);
  const deal = (percentOff) => (priceAmount && percentOff
    ? { was: money(priceAmount), now: money(Math.round(priceAmount * (100 - percentOff) / 100)) }
    : null);

  useEffect(() => {
    if (step === 1 && offer) track('RetentionOfferShown', { props: { plan, reason } });
    if (step === 1 && pause) track('PauseOfferShown', { props: { plan, reason } });
  }, [step, offer, pause]); // eslint-disable-line react-hooks/exhaustive-deps

  const feedback = () => JSON.stringify({
    reason,
    details: details.trim() || undefined,
    rating: rating || undefined,
    review: review.trim() || undefined,
    review_public_ok: publicOk,
  });

  const acceptOffer = async () => {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setError('');
    try {
      const out = await apiJson('/api/billing/retention-offer/accept', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: feedback(),
      });
      track('RetentionOfferAccepted', { props: { plan, reason, priced: deal(offer?.percent_off) ? '1' : '0' } });
      setSaved(out);
    } catch (e) {
      setError(e?.detail || 'Could not apply the discount. Please try again or email info@openshorts.app.');
    }
    sending.current = false;
    setBusy(false);
  };

  const acceptPause = async () => {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setError('');
    try {
      const out = await apiJson('/api/billing/pause', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: feedback(),
      });
      track('PauseOfferAccepted', { props: { plan, reason } });
      setPaused(out);
    } catch (e) {
      setError(e?.detail || 'Could not pause your plan. Please try again or email info@openshorts.app.');
    }
    sending.current = false;
    setBusy(false);
  };

  const keep = () => {
    track('CancelFlowAbandoned', { props: { step, reason: reason || undefined } });
    onClose();
  };

  const submit = async () => {
    if (sending.current) return;
    sending.current = true;
    setBusy(true);
    setError('');
    try {
      await apiJson('/api/billing/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: feedback(),
      });
      track('SubscriptionCanceled', { props: { plan, reason, rating: rating || undefined, offered: !!offer } });
      onCanceled();
    } catch (e) {
      setError(e?.detail || 'Could not cancel. Please try again or email info@openshorts.app.');
      sending.current = false;
      setBusy(false);
    }
  };

  const shown = hover || rating;
  const months = offer?.months ? ` for the next ${offer.months} months` : '';
  const offerDeal = deal(offer?.percent_off);
  const savedDeal = deal(saved?.percent_off);
  const renewals = (n) => (n ? `next ${n} renewal${n > 1 ? 's' : ''}` : 'renewals');
  const fmtMin = (v) => Math.round((v || 0) * 10) / 10;

  if (paused) {
    return (
      <Modal isOpen onClose={onCanceled} eyebrow="PLAN PAUSED" title="Next month is on us">
        <div className="space-y-4 text-sm text-ink2">
          <p>
            Your plan runs as usual until <b className="text-ink">{fmtDate(paused.pause_from)}</b>.
            Then it skips one month: <b className="text-ink">no charge</b>, your clips stay
            where they are, and you still get the free minutes. After that it picks up again on its own.
          </p>
          <p>Need it sooner? Restart it from your account page any time.</p>
          <div className="flex justify-end pt-1">
            <button onClick={onCanceled} className="btn-primary px-4 py-2 text-xs">Done</button>
          </div>
        </div>
      </Modal>
    );
  }

  if (saved) {
    return (
      <Modal isOpen onClose={onCanceled} eyebrow="YOU'RE STAYING" title="Discount applied">
        <div className="space-y-4 text-sm text-ink2">
          {savedDeal ? (
            <p>
              Thanks for giving us another go. Your plan stays as it is, and your {renewals(saved.months)} cost{' '}
              <b className="text-ink">{savedDeal.now} instead of {savedDeal.was}</b>, starting{' '}
              {fmtDate(periodEnd)}. Nothing was charged or refunded today.
            </p>
          ) : (
            <p>
              Thanks for giving us another go. Your plan stays as it is, and your next
              {saved.months ? ` ${saved.months}` : ''} invoice{saved.months > 1 ? 's are' : ' is'}{' '}
              <b className="text-ink">{saved.percent_off}% off</b>. Nothing was charged or refunded today.
            </p>
          )}
          <p>We read every answer you gave us and will work on it.</p>
          <div className="flex justify-end pt-1">
            <button onClick={onCanceled} className="btn-primary px-4 py-2 text-xs">Done</button>
          </div>
        </div>
      </Modal>
    );
  }

  return (
    <Modal
      isOpen
      onClose={busy ? undefined : keep}
      eyebrow={`CANCEL PLAN · ${step + 1}/2`}
      title={step === 0 ? 'Why are you cancelling?' : (offer || pause ? 'Before you go' : 'Confirm cancellation')}
      size={step === 1 && offer && pause ? 'lg' : 'md'}
    >
      {step === 0 && (
        <div className="space-y-4">
          <p className="text-sm text-muted">Your answer goes straight to the people building OpenShorts.</p>
          <div className="space-y-1.5">
            {REASONS.map(([value, label]) => (
              <label
                key={value}
                className={`flex items-center gap-2.5 rounded-card border px-3 py-2 text-sm cursor-pointer transition-colors
                  ${reason === value ? 'border-brass text-ink' : 'border-rule text-ink2 hover:border-brass/60'}`}
              >
                <input
                  type="radio"
                  name="cancel-reason"
                  value={value}
                  checked={reason === value}
                  onChange={() => setReason(value)}
                />
                {label}
              </label>
            ))}
          </div>

          {reason && (
            <label className="block">
              <span className="text-xs text-muted">{DETAIL_PROMPT[reason] || 'Anything else we should know?'} (optional)</span>
              <textarea
                value={details}
                onChange={(e) => setDetails(e.target.value)}
                maxLength={2000}
                rows={2}
                className="input-field w-full text-sm mt-1"
              />
            </label>
          )}

          {/* Optional rating & short review inline — NEVER blocks Continue */}
          <div className="pt-3 border-t border-rule space-y-2.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <span className="text-xs text-muted">How was OpenShorts? (optional)</span>
              <div className="flex items-center gap-0.5" onMouseLeave={() => setHover(0)}>
                {[1, 2, 3, 4, 5].map((n) => (
                  <button
                    key={n}
                    type="button"
                    aria-label={`${n} star${n > 1 ? 's' : ''}`}
                    onClick={() => setRating(rating === n ? 0 : n)}
                    onMouseEnter={() => setHover(n)}
                    className="p-0.5"
                  >
                    <Star size={20} className={n <= shown ? 'text-brass fill-current' : 'text-muted'} />
                  </button>
                ))}
              </div>
            </div>
            {(rating > 0 || review) && (
              <>
                <textarea
                  value={review}
                  onChange={(e) => setReview(e.target.value)}
                  maxLength={2000}
                  rows={2}
                  placeholder="Optional quick comment…"
                  className="input-field w-full text-xs"
                />
                {review.trim() && (
                  <label className="flex items-start gap-2 text-xs text-ink2 cursor-pointer">
                    <input type="checkbox" checked={publicOk} onChange={(e) => setPublicOk(e.target.checked)} className="mt-0.5" />
                    OpenShorts may quote this review publicly (first name only).
                  </label>
                )}
              </>
            )}
          </div>

          <div className="flex items-center justify-between gap-2 pt-1">
            <button onClick={keep} className="btn-quiet">Keep my plan</button>
            <button onClick={() => setStep(1)} disabled={!reason} className="btn-ghost px-4 py-2">Continue</button>
          </div>
        </div>
      )}

      {step === 1 && (
        <div className="space-y-4 text-sm text-ink2">
          {/* Prominent rollover / remaining minutes forfeiture warning */}
          {(rolloverMinutes > 0 || remainingMinutes > 0) && (
            <div className="rounded-card border border-warn/50 bg-warn/10 p-3.5 flex items-start gap-2.5 text-xs">
              <AlertTriangle size={16} className="text-warn shrink-0 mt-0.5" />
              <p className="text-ink leading-relaxed">
                <b>Cancelling forfeits your{' '}
                  {remainingMinutes > 0 ? `${fmtMin(remainingMinutes)} remaining min` : ''}
                  {remainingMinutes > 0 && rolloverMinutes > 0 ? ` (including ${fmtMin(rolloverMinutes)} rollover min)` : ''}
                  {remainingMinutes <= 0 && rolloverMinutes > 0 ? `${fmtMin(rolloverMinutes)} rollover min` : ''}
                </b>{' '}
                once your period ends, and your library expires in 7 days.
                {pause ? ' Pausing keeps your library safe.' : ''}
              </p>
            </div>
          )}

          {/* Equal-prominence Pause + Retention Discount cards */}
          {(pause || offer) && (
            <div className={`grid gap-3 ${pause && offer ? 'sm:grid-cols-2' : 'grid-cols-1'}`}>
              {pause && (
                <div className="rounded-card border border-brass bg-brass/5 p-4 flex flex-col justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="flex items-center gap-1.5 text-xs font-medium text-brass uppercase font-mono">
                      <PauseCircle size={14} /> Pause for 1 month
                    </div>
                    <p className="text-ink text-xs leading-relaxed">
                      Skip a month with <b>$0 charged</b> from {fmtDate(pause.pause_from)}. Your clips stay saved and your plan resumes automatically.
                    </p>
                  </div>
                  <button onClick={acceptPause} disabled={busy} className="btn-primary w-full px-4 py-2 text-xs">
                    {busy && <Loader2 size={15} className="animate-spin" />}
                    Pause for 1 month
                  </button>
                </div>
              )}

              {offer && (
                <div className="rounded-card border border-brass bg-brass/5 p-4 flex flex-col justify-between gap-3">
                  <div className="space-y-1.5">
                    <div className="flex items-center gap-1.5 text-xs font-medium text-brass uppercase font-mono">
                      <Tag size={14} /> Stay at {offer.percent_off || 50}% off
                    </div>
                    {offerDeal ? (
                      <p className="text-ink text-xs leading-relaxed">
                        Keep your plan and pay <b>{offerDeal.now} instead of {offerDeal.was}</b> for your {renewals(offer.months)}, starting {fmtDate(periodEnd)}.
                      </p>
                    ) : (
                      <p className="text-ink text-xs leading-relaxed">
                        Stay and get <b>{offer.percent_off}% off{months}</b>. Same plan, same minutes — starts with your next renewal.
                      </p>
                    )}
                  </div>
                  <button onClick={acceptOffer} disabled={busy} className="btn-primary w-full px-4 py-2 text-xs">
                    {busy && <Loader2 size={15} className="animate-spin" />}
                    {offerDeal ? `Keep plan at ${offerDeal.now}/mo` : `Keep plan · ${offer.percent_off}% off`}
                  </button>
                </div>
              )}
            </div>
          )}

          <p className="text-xs leading-relaxed">
            {offer || pause ? 'If you still want to leave, your' : 'Your'}
            {' '}{plan ? <b className="text-ink capitalize">{plan}</b> : null} plan stays active until{' '}
            <b className="text-ink">{fmtDate(periodEnd)}</b>. After that, clips are deleted 7 days after your plan ends. You can undo this from your account page any time before then.
          </p>

          {error && <p className="text-danger text-xs">{error}</p>}

          <div className="flex items-center justify-between gap-2 pt-1 border-t border-rule">
            <div className="flex items-center gap-2">
              <button onClick={() => setStep(0)} disabled={busy} className="btn-quiet text-xs">Back</button>
              <button
                onClick={keep}
                disabled={busy}
                className={offer || pause ? 'text-xs text-muted hover:text-ink underline underline-offset-2 px-2 py-1' : 'btn-primary px-4 py-2 text-xs'}
              >
                Keep my plan
              </button>
            </div>
            <button onClick={submit} disabled={busy} className="btn-danger px-4 py-2 text-xs">
              {busy && <Loader2 size={15} className="animate-spin" />}
              {busy ? 'Cancelling…' : 'Cancel subscription'}
            </button>
          </div>
        </div>
      )}
    </Modal>
  );
}
