import React, { useState, useEffect, useRef } from 'react';
import { Loader2, Check, Zap, Clock } from 'lucide-react';
import { apiJson } from '../lib/api';
import { track } from '../lib/analytics';
import { useBackFromStripe } from '../lib/backFromStripe';
import { useAuth } from '../contexts/AuthContext';
import Modal from './ui/Modal';
import SegmentedControl from './ui/SegmentedControl';

const getAmount = (e) => e?.amount ?? e?.unit_amount ?? 0;

// Opens when a job hits a 402 (quota exceeded). This is the highest-intent
// moment in the product — the user WANTS to clip a video and can't — so it
// sells the subscription first (recurring value: minutes, no watermark,
// permanent clips) and keeps one-time top-ups as a secondary escape hatch.
//
// Conversion techniques used (all honest — no fake scarcity or countdowns):
// - Goal-gradient: copy centers on finishing THIS video, not abstract quota.
// - Compromise effect: all three tiers shown, creator highlighted in the
//   middle — starter floors the price, pro anchors it, creator reads as the
//   sensible pick (and matches the pricing page's "most popular").
// - Outcome framing: every line says what the user GETS (clips ready to post,
//   a library that stays), with the free-plan fact stated second. The earlier
//   copy led with what free costs them, which reads as "pay to undo the
//   restrictions we added" — the losing side of an argument against our own
//   MIT repo, whose headline is literally "no watermarks, no limits".
// - Risk reversal: "cancel anytime" on the CTA.
//
// Deliberately NOT sold here: GPU rendering and the included Gemini key. Both
// are real and both are why the cloud beats self-hosting, but the free plan
// already gets them (the pricing page says "Same GPU rendering" on the free
// tier) — so they belong on the landing/pricing surface facing repo visitors,
// not in a modal shown to someone who is already using them.
const PLAN_BLURBS = {
  starter: 'for getting started',
  creator: 'for daily posting',
  pro: 'for power users',
};

// context: 'wall' (default) = user hit the 402 quota wall mid-task.
//          'upsell' = user opened it voluntarily (results banner, header meter)
//          — different framing: they still HAVE minutes, sell the watermark
//          removal + permanence instead of "you ran out".
// partialMinutes / onPartial: the server's offer to clip only the first N
// minutes of the blocked video on the minutes the user has (see
// app.partial_offer). Most walls open on an account that has not spent a
// single free minute and pasted a 21-90 min video (93 of 99 sampled,
// 16-sep-2026): they are being asked to pay before seeing one clip. The offer
// turns that wall into a first run; the plans stay the way to the whole video.
// source: the surface that opened it, when it is not the wall or the generic
// upsell (WatermarkModal passes 'watermark'), so CheckoutStarted can be split
// by origin. highlight: the plan put forward; the watermark notice asked about
// the cheapest way out, so it opens on starter instead of creator.
// context 'queue_full': the free queue's brake refused the submission (402
// free_queue_full; nothing was reserved or spent). Its own events
// (QueueFullSeen / QueueFullCheckout / QueueFullDismissed, plus the shared
// CheckoutStarted/Redirected with source 'queue_full') keep it out of the quota
// wall's numbers. The copy never says why the queue is full for this user.
// context 'post_wall': a free account used its few free posts (402
// post_requires_plan). Posting is what is being sold, so the cards lead with it
// and the one-time packs are hidden: minutes do not unlock posting.
// A subscriber who hits the wall (plan minutes used before the renewal) cannot
// buy a second plan: the checkout refuses it. Their wall leads with the one-time
// packs, open and as the main action, names the day the plan's minutes come
// back, and shows no plan cards.
// partialJob: { processed_minutes, total_minutes } of the job on screen when the
// "clip the whole video" banner opened it, so the copy talks about the rest of
// that video instead of the watermark.
export default function TopUpModal({ onClose, required, remaining, partialMinutes = 0, onPartial = null,
                                     context = 'wall', source: sourceOverride = null,
                                     highlight: highlightPlan = 'creator', partialJob = null }) {
  const [allPlans, setAllPlans] = useState([]);
  const [interval, setInterval] = useState('year');
  const [topups, setTopups] = useState([]);
  const { plan: accountPlan, me } = useAuth();
  const [viewMode, setViewMode] = useState('plans'); // 'plans' | 'topups'
  const [busyPrice, setBusyPrice] = useState(null);
  // Same-tick guard against a double click before the buttons re-render.
  const inFlightRef = useRef(false);
  useBackFromStripe(() => { inFlightRef.current = false; setBusyPrice(null); });
  const isUpsell = context === 'upsell';
  const isQueueFull = context === 'queue_full';
  // 'connect_wall': a free account tried to connect its socials (402
  // connect_requires_plan). Same offer as the post wall, its own words.
  const isConnectWall = context === 'connect_wall';
  const isPostWall = context === 'post_wall' || isConnectWall;
  // Opened from a video waiting in line (App's queue notice): the reason to
  // pay here is the wait, not the watermark.
  const fromQueue = isUpsell && sourceOverride === 'queue';
  const source = sourceOverride || (isUpsell ? 'upsell' : isQueueFull ? 'queue_full'
    : isConnectWall ? 'connect_wall' : isPostWall ? 'post_wall' : 'wall');
  const seenEvent = isUpsell ? 'UpsellModalSeen' : isQueueFull ? 'QueueFullSeen'
    : isConnectWall ? 'ConnectWallSeen' : isPostWall ? 'PostWallSeen' : 'QuotaWallSeen';
  const checkoutEvent = isUpsell ? 'UpsellModalCheckout' : isQueueFull ? 'QueueFullCheckout'
    : isConnectWall ? 'ConnectWallCheckout' : isPostWall ? 'PostWallCheckout' : 'QuotaWallCheckout';
  // Out of plan minutes with a live plan: packs first (see the header comment).
  const packsFirst = !isUpsell && !isQueueFull && !isPostWall && !!accountPlan && accountPlan !== 'free';
  const renewsOn = (() => {
    if (!me?.period_end) return null;
    try {
      return new Date(me.period_end).toLocaleDateString('en-US', { month: 'long', day: 'numeric' });
    } catch (_) { return null; }
  })();
  // A monthly subscriber who keeps running out is offered the next plan up.
  // The switch happens in the Stripe portal (a second plan cannot be bought
  // through checkout): the new period starts that day, with credit for what
  // is left of the current one.
  const PLAN_ORDER = ['starter', 'creator', 'pro'];
  const nextPlanName = PLAN_ORDER[PLAN_ORDER.indexOf(accountPlan) + 1] || null;
  const nextPlan = packsFirst && me?.interval === 'month' && me?.status === 'active'
    && !me?.cancel_at_period_end && PLAN_ORDER.includes(accountPlan)
    ? allPlans.find((p) => p.plan === nextPlanName && p.interval === 'month') || null
    : null;
  const switchPlan = async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setBusyPrice('switch');
    track('PlanSwitchClicked', { props: { from: accountPlan || null, to: nextPlanName, source } });
    try {
      const { url } = await apiJson('/api/billing/portal', { method: 'POST' });
      window.location.href = url;
    } catch (_) {
      inFlightRef.current = false;
      setBusyPrice(null);
      alert('Could not open billing portal.');
    }
  };

  useEffect(() => {
    track(seenEvent,
          { props: { required: required ?? null, remaining: remaining ?? null, source,
                     account_plan: accountPlan || null, packs_first: packsFirst ? '1' : '0' } });
    apiJson('/api/billing/plans')
      .then((d) => {
        setAllPlans(d.plans || []);
        setTopups(d.topups || []);
      })
      .catch(() => {});
    // Plans are fetched once per open; the props only shape the copy.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Instrumented in three steps on purpose. Between 25-jul and 1-ago the modals
  // logged 35 checkout clicks and Stripe recorded ONE new subscription, and
  // nothing in between was measured — this modal fired only its own
  // *ModalCheckout event, so "clicked but never reached Stripe" and "reached
  // Stripe and abandoned" were indistinguishable. CheckoutStarted (click, same
  // meaning as PricingSection's) → CheckoutRedirected (we hold a Stripe URL) →
  // CheckoutFailed (we don't) separates them.

  const buy = async (entry, kind) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setBusyPrice(entry.price_id);
    const props = { kind, plan: entry.plan || null, minutes: entry.minutes, source,
                    account_plan: accountPlan || null };
    track(checkoutEvent, { props });
    track('CheckoutStarted', { props });
    // Same stash PricingSection sets, so a plan bought from the modal also
    // carries its price into the Subscribed goal (AccountPage reads it back).
    // Top-ups deliberately don't set it — they never count as a subscription.
    if (kind === 'subscription') {
      try {
        localStorage.setItem('os_pending_checkout', JSON.stringify({
          plan: entry.plan, interval: entry.interval, amount: getAmount(entry),
          currency: entry.currency,
        }));
      } catch (_) { /* ignore storage errors */ }
    }
    try {
      const { url } = await apiJson('/api/billing/checkout', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ price_id: entry.price_id, source }),
      });
      track('CheckoutRedirected', { props });
      window.location.href = url;
    } catch (e) {
      track('CheckoutFailed', { props: { ...props, reason: String(e?.detail || e?.message || 'unknown').slice(0, 120) } });
      inFlightRef.current = false;
      setBusyPrice(null);
      alert(e?.detail || 'Could not start checkout.');
    }
  };

  const fmt = (a, c) => new Intl.NumberFormat('en-US', {
    style: 'currency', currency: (c || 'usd').toUpperCase(), minimumFractionDigits: 0, maximumFractionDigits: 0,
  }).format((a || 0) / 100);

  // A video longer than the minutes left. With under a minute left the 402
  // comes before the probe (no duration yet, minutes_required is a floor of 1),
  // so that case reads as "out of minutes", not "this video is 1 min long".
  const blockedByLength = typeof required === 'number' && typeof remaining === 'number'
    && remaining >= 1 && required > remaining;
  const partialOffer = !isUpsell && !isQueueFull && !isPostWall && partialMinutes > 0 && typeof onPartial === 'function';
  const remainingShown = Math.max(0, Math.round((remaining || 0) * 10) / 10);

  return (
    <Modal isOpen onClose={onClose} eyebrow={packsFirst ? 'ADD MINUTES' : 'UPGRADE'}
           title={isQueueFull ? 'The free queue is full right now'
             : isConnectWall ? 'Post your clips to your socials'
             : isPostWall ? 'Keep posting to your socials'
             : isUpsell
             ? (partialJob ? 'Clip the whole video' : fromQueue ? 'Skip the line' : 'Keep your clips forever')
             : (blockedByLength ? 'Your video is ready to clip' : "You've used this month's minutes")}
           size="xl">
      {/* Goal-gradient framing: they're one step from the thing they came for. */}
      <p className="text-muted text-sm mb-5">
        {isConnectWall
          ? <>Connecting your social accounts is part of the paid plans: every clip goes to{' '}
              <b className="text-ink font-medium">TikTok, Instagram, YouTube</b> and the rest of your
              accounts, scheduled or right away, with no watermark.</>
          : isPostWall
          ? <>You have used the free posts that come with the free plan. Posting is part of the
              paid plans: every clip goes to <b className="text-ink font-medium">TikTok, Instagram,
              YouTube</b> and the rest of your accounts, scheduled or right away, with no watermark.</>
          : isQueueFull
          ? <>Come back later, or skip the line with a plan: paid videos go to the{' '}
              <b className="text-ink font-medium">front of the queue</b>. Nothing was charged and your
              free minutes are still yours.</>
          : isUpsell
          ? (partialJob
            ? <>These clips come from the first <b className="text-ink font-medium">{partialJob.processed_minutes} min</b>{' '}
                of a {partialJob.total_minutes}-min video. A plan gives you the minutes to clip{' '}
                <b className="text-ink font-medium">all of it</b>, with no watermark, and the clips you already
                made lose the mark on the spot.</>
            : fromQueue
            ? <>Paid videos go to the <b className="text-ink font-medium">front of the queue</b> and are
                usually ready in minutes. Subscribe and the video you have in line{' '}
                <b className="text-ink font-medium">moves up right away</b>, with no watermark.</>
            : <>Every clip comes out <b className="text-ink font-medium">ready to post</b> and stays in your
                library for good. On the free plan they carry a watermark and are deleted after 7 days;
                upgrade now and the clips you already made <b className="text-ink font-medium">lose the mark on the spot</b>.</>)
          : blockedByLength
            ? <>This video is <b className="text-ink font-medium">{required} min</b> long and you have{' '}
                <b className="text-ink font-medium">{remainingShown} min</b> left this month.{' '}
                {packsFirst ? 'Add minutes with a one-time pack' : 'Pick a plan'} and clip the whole video.</>
            : packsFirst
            ? <>Your <span className="capitalize">{accountPlan}</span> minutes come back{' '}
                <b className="text-ink font-medium">{renewsOn ? `on ${renewsOn}` : 'at your next renewal'}</b>.
                Add minutes with a one-time pack and keep clipping now.</>
            : <>Your minutes come back {renewsOn ? `on ${renewsOn}` : 'next month'}. Pick a plan to keep clipping now.</>}
      </p>

      {isQueueFull && (
        <div className="mb-5 flex justify-end">
          <button onClick={() => { track('QueueFullDismissed', { props: { source } }); onClose(); }}
                  disabled={busyPrice !== null} className="btn-ghost whitespace-nowrap">
            I'll come back later
          </button>
        </div>
      )}

      {partialOffer && (
        <div className="mb-5 card p-4 flex flex-col sm:flex-row sm:items-center gap-3">
          <div className="flex-1 text-sm text-ink2">
            <b className="text-ink font-medium">Or see it first:</b> clip the first{' '}
            <b className="text-ink font-medium">{partialMinutes} min</b> now with the minutes you have,
            and decide with the clips in front of you.
          </div>
          <button onClick={onPartial} disabled={busyPrice !== null}
                  className="btn-ghost whitespace-nowrap">
            Clip the first {partialMinutes} min
          </button>
        </div>
      )}

      {packsFirst && (
        <div className="grid sm:grid-cols-2 gap-3">
          {topups.map((t) => (
            <div key={t.price_id} className="card p-5 flex flex-col">
              <div className="mb-1 flex items-baseline gap-1.5">
                <span className="font-display text-3xl text-ink tabular-nums">+{t.minutes}</span>
                <span className="readout">min</span>
              </div>
              <p className="text-xs text-brass font-medium mb-1">
                No watermark · Priority queue · Minutes never expire
              </p>
              <p className="text-sm text-ink2 mb-4 flex-1">
                {fmt(getAmount(t), t.currency)}, one-time. Added to your account as soon as you pay.
              </p>
              <button onClick={() => buy(t, 'topup')} disabled={busyPrice !== null} className="w-full btn-primary">
                {busyPrice === t.price_id
                  ? <Loader2 size={18} className="animate-spin" />
                  : `Add ${t.minutes} min for ${fmt(getAmount(t), t.currency)}`}
              </button>
            </div>
          ))}
          {topups.length === 0 && (
            <div className="sm:col-span-2 flex justify-center py-8">
              <Loader2 className="animate-spin text-brass" />
            </div>
          )}
        </div>
      )}

      {nextPlan && (
        <div className="mt-3 card p-4 flex flex-col sm:flex-row sm:items-center gap-3">
          <div className="flex-1 text-sm text-ink2">
            <b className="text-ink font-medium">Running out every month?</b>{' '}
            <span className="capitalize">{nextPlan.plan}</span> gives you{' '}
            <b className="text-ink font-medium">{nextPlan.monthly_minutes || nextPlan.minutes} min</b> a month for{' '}
            {fmt(getAmount(nextPlan), nextPlan.currency)}. Switch now and the new minutes start today;
            what is left of your current plan is credited.
          </div>
          <button onClick={switchPlan} disabled={busyPrice !== null} className="btn-ghost whitespace-nowrap">
            {busyPrice === 'switch'
              ? <Loader2 size={16} className="animate-spin" />
              : <>Switch to <span className="capitalize">{nextPlan.plan}</span></>}
          </button>
        </div>
      )}

      {/* Mode switcher for Free users: Subscriptions vs One-off packs (prominent, easy to switch) */}
      {!packsFirst && !isPostWall && (
        <div className="mb-4 flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="w-full sm:w-auto sm:min-w-[260px]">
            <SegmentedControl
              size="sm"
              value={viewMode}
              onChange={setViewMode}
              options={[
                { value: 'plans', label: 'Plans', hint: 'Save up to 52%' },
                { value: 'topups', label: 'One-off packs', hint: 'From $9 · no sub' },
              ]}
            />
          </div>
          {viewMode === 'plans' && (
            <div className="w-full sm:w-auto sm:min-w-[220px]">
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
          )}
        </div>
      )}

      {!packsFirst && isPostWall && (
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
      )}

      {!packsFirst && (viewMode === 'plans' || isPostWall) && <div className="grid sm:grid-cols-3 gap-3">
        {PLAN_ORDER.map((planName) => {
          const monthly = allPlans.find((p) => p.plan === planName && p.interval === 'month');
          const yearly = allPlans.find((p) => p.plan === planName && p.interval === 'year');
          const starterMonthlyOnly = interval === 'year' && planName === 'starter';
          const entry = starterMonthlyOnly ? (monthly || yearly) : (interval === 'year' ? (yearly || monthly) : monthly);
          if (!entry) return null;
          const highlight = entry.plan === highlightPlan;
          const isYearlyCard = entry.interval === 'year' && !starterMonthlyOnly;
          const entryAmount = getAmount(entry);
          const monthlyAmount = getAmount(monthly);
          const displayPerMonth = isYearlyCard ? Math.round(entryAmount / 12) : entryAmount;
          const monthlyMins = entry.monthly_minutes || (entry.upfront_annual || isYearlyCard ? Math.round((entry.minutes || 0) / 12) : entry.minutes);
          const upfrontMins = isYearlyCard
            ? (entry.upfront_annual || (entry.minutes && entry.minutes >= monthlyMins * 12) ? entry.minutes : monthlyMins * 12)
            : null;
          return (
            <div key={entry.price_id}
                 className={`relative card p-5 flex flex-col ${highlight ? 'border-brass' : ''}`}>
              {highlight && (
                <span className="absolute -top-3 left-1/2 -translate-x-1/2 badge-float">
                  {entry.plan === 'creator' ? 'Most popular' : 'Removes the mark'}
                </span>
              )}
              <h3 className="font-display lowercase text-lg text-ink">{entry.plan}</h3>
              <p className="text-muted text-xs mb-3 lowercase">{PLAN_BLURBS[entry.plan] || ''}</p>
              <div className="mb-1 flex items-baseline gap-1.5 flex-wrap">
                {isYearlyCard && monthlyAmount > displayPerMonth && (
                  <span className="text-sm text-muted line-through tabular-nums">{fmt(monthlyAmount, entry.currency)}</span>
                )}
                <span className="font-display text-3xl text-ink tabular-nums">{fmt(displayPerMonth, entry.currency)}</span>
                <span className="readout">/mo</span>
              </div>
              <p className="text-[11px] text-muted mb-3">
                {isYearlyCard ? `${fmt(entryAmount, entry.currency)} billed yearly` : starterMonthlyOnly ? 'Monthly billing only' : 'Billed monthly'}
              </p>
              <ul className="space-y-1.5 text-sm text-ink2 mb-4 flex-1">
                {isPostWall && (
                  <li className="flex items-start gap-2">
                    <Check size={15} className="text-ok shrink-0 mt-0.5" />
                    <span><b>Post every clip</b> to your socials</span>
                  </li>
                )}
                <li className="flex items-start gap-2">
                  <Check size={15} className="text-ok shrink-0 mt-0.5" />
                  {isYearlyCard && upfrontMins ? (
                    <span><b>{upfrontMins.toLocaleString()} min</b> available instantly</span>
                  ) : (
                    <span><b>{monthlyMins} min</b> every month ({Math.round(monthlyMins / 20)}× free)</span>
                  )}
                </li>
                <li className="flex items-start gap-2">
                  <Check size={15} className="text-ok shrink-0 mt-0.5" />
                  <span><b>No watermark</b> · unused minutes roll over</span>
                </li>
                <li className="flex items-start gap-2">
                  <Check size={15} className="text-ok shrink-0 mt-0.5" />
                  <span>Your library <b>stays</b> (free clips delete after 7 days)</span>
                </li>
                <li className="flex items-start gap-2">
                  <Zap size={15} className="text-brass shrink-0 mt-0.5" />
                  <span>Priority queue · Auto-post · Brand Kit</span>
                </li>
              </ul>
              <button onClick={() => buy(entry, 'subscription')} disabled={busyPrice !== null}
                      className={`w-full ${highlight ? 'btn-primary' : 'btn-ghost'}`}>
                {busyPrice === entry.price_id
                  ? <Loader2 size={18} className="animate-spin" />
                  : `Get ${entry.plan}`}
              </button>
              <p className="text-center text-xs text-muted mt-2 lowercase">cancel anytime.</p>
            </div>
          );
        })}
        {allPlans.length === 0 && (
          <div className="sm:col-span-3 flex justify-center py-8">
            <Loader2 className="animate-spin text-brass" />
          </div>
        )}
      </div>}

      {/* One-off top-up packs view for Free users — clearly labeled and easy to reach */}
      {!isPostWall && !packsFirst && viewMode === 'topups' && (
        <div className="grid sm:grid-cols-2 gap-3">
          {topups.map((t) => (
            <div key={t.price_id} className="card p-5 flex flex-col border-brass/50">
              <div className="mb-1 flex items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-1.5">
                  <span className="font-display text-3xl text-ink tabular-nums">+{t.minutes}</span>
                  <span className="readout">min</span>
                </div>
                <span className="font-display text-2xl text-ink tabular-nums">{fmt(getAmount(t), t.currency)}</span>
              </div>
              <p className="text-xs text-brass font-medium mb-2">
                No watermark · Priority queue · Minutes never expire
              </p>
              <p className="text-xs text-muted mb-4 flex-1">
                One-time payment, no subscription. Unlocks HD downloads without watermark on all your clips immediately.
              </p>
              <button onClick={() => buy(t, 'topup')} disabled={busyPrice !== null} className="w-full btn-primary">
                {busyPrice === t.price_id
                  ? <Loader2 size={18} className="animate-spin" />
                  : `Buy ${t.minutes} min pack · ${fmt(getAmount(t), t.currency)}`}
              </button>
            </div>
          ))}
          {topups.length === 0 && (
            <div className="sm:col-span-2 flex justify-center py-6">
              <Loader2 className="animate-spin text-brass" size={18} />
            </div>
          )}
        </div>
      )}

      {/* Quick strip below plans so even on the Plans tab, Free users see the $9 one-off pack clearly */}
      {!isPostWall && !packsFirst && viewMode === 'plans' && topups.length > 0 && (
        <div className="mt-4 rounded-card border border-rule bg-paper px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-2.5 text-xs">
            <Clock size={15} className="text-brass shrink-0 mt-0.5" />
            <div>
              <span className="text-ink font-medium">
                Just need 1 video? Grab a one-off pack from {fmt(getAmount(topups[0]), topups[0].currency)} ({topups[0].minutes} min)
              </span>
              <span className="block text-muted mt-0.5">No watermark · Priority queue · Minutes never expire</span>
            </div>
          </div>
          <button
            onClick={() => setViewMode('topups')}
            className="btn-quiet text-xs px-3 py-1.5 whitespace-nowrap shrink-0 border border-rule2 hover:border-brass"
          >
            View one-off packs →
          </button>
        </div>
      )}
    </Modal>
  );
}
