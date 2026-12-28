# Billing flows, lifecycle emails and account erasure

## What a minute pays for (`config.billable_minutes`, `EDITOR_ACTION_MINUTES`)

Minutes pay for the source a user imports: whole minutes **rounded down**, at
least 1 (a 4.6-min video costs 4). The download's safety cap
(`SOURCE_CAP_MINUTES`) still covers the whole file, so it uses the probed length
rounded **up**. Editing a clip that exists is free: AI edit and effects, the
hook overlay, recut/rerender and reframe reserve `EDITOR_ACTION_MINUTES` (0), and
`reserve_managed_action` bounds 0-minute actions (captions included) with
`EDITOR_ACTIONS_PER_HOUR` per user instead (429). AI edit and AI effects send
the clip to Gemini on the managed key, so only `AI_EDITS_FREE_PER_DAY` (5) a day
per user are free and each later one costs `MANAGED_ANALYSIS_MINUTES` again
(`app._ai_edit_minutes`, in memory per UTC day). Thumbnail image generation,
thumbnail transcription/analysis and SaaS-shorts analysis keep their fixed cost.

The probe bills the length yt-dlp reports, so two guards keep a charge to what
was really fetched:
- A live stream still on air, upcoming or still being processed by YouTube
  (`yt_clients.live_not_ready`: `is_live`, `is_upcoming`, `post_live`) is refused
  at the probe with `LiveStreamOnAir` (400, no route retried, nothing reserved):
  its reported duration is the time elapsed, but the download only gets the
  last seconds at the live edge.
- When a job completes, `app._trim_to_downloaded_source` reads the source on
  disk (ffprobe); if it is more than `SOURCE_SHORTFALL_MINUTES` (1) shorter than
  the reservation, `metering.trim_reservation` lowers the row to the source's
  billable minutes before the commit (bought minutes back first, then the
  plan's). It only ever lowers, and does nothing when no source is on disk.

A local file's length (`metering.probe_file_minutes`, the shortfall check
above, `main.cap_source_duration`) is `upload_media.media_seconds`: the longer
of what its header declares and what its packets run, never the header alone,
which a client can set to anything.

An upload (a `/api/process` file, an agent `PUT /api/uploads/{id}`, a Thumbnail
Studio file) is checked and rewritten by `upload_media.normalize` before
anything else reads it: only single-file containers (`-format_whitelist`, local
file only), no picture past `UPLOAD_MAX_PIXELS` (decoding stops there), no
timestamps squeezed under more than `UPLOAD_MAX_FPS` frames a second, only the
codecs cameras, phones, recorders and editors write (`upload_media.VIDEO_CODECS`
/ `AUDIO_CODECS`, 415 otherwise; a file from a link too); the copy
is an mp4 (mkv when mp4 cannot hold the codecs) under a name the server chose,
with the first video and audio stream. At most `UPLOAD_CHECK_CONCURRENCY` run
on the host and two per account (429/503 past that). A metered upload carries
`SOURCE_CAP_MINUTES` like a URL job, and a Thumbnail Studio copy stops a minute
past `THUMBNAIL_MAX_SOURCE_MINUTES` (then refused as too long).

## Cost line and picked stretch (`/api/process/estimate`, `SourceCost.jsx`)

Under the source input the dashboard says what the video will cost before it
runs. `POST /api/process/estimate` takes `{url}` (probed like the submit, but
never on the per-GB proxy, in its own hourly probe window, and cached per user
for 15 min so the submit does not probe again) or `{seconds}` (a local file the
browser already measured), and answers `estimate_outcome`: `whole`,
`first_video_free`, `first_part` or `needs_more`, mirroring
`reserve_process_minutes` without reserving. "Clip only part of it" opens a
from/to picker; `/api/process` then takes `source_start` / `source_end`
(seconds). `plan_source_range` validates them (at least `MIN_RANGE_SECONDS`; the
whole video is an ordinary job), only that stretch is billed (no free overflow,
no partial offer on its 402), and the job is a partial with `start_seconds`,
`end_seconds` and `chosen: true`. `_apply_source_cut` sets
`MAX_SOURCE_MINUTES` to the exact length and `SOURCE_START_SECONDS`; main.py
downloads up to the stretch's end and `cap_source_duration` cuts from the start,
leaving a `.range` stamp so a resumed job does not cut the cut file again. The
"first N minutes" banners stay off for a chosen stretch, and clip times seek the
source preview shifted by its start.

## Quota wall offers the first N minutes (`app.partial_offer`)

The wall (`TopUpModal`, context `wall`) opens on a 402 from `/api/process`. The
402 carries `partial_minutes` (the floored balance, when it is at least
`PARTIAL_MIN_MINUTES` and shorter than the source), so a user with free minutes
left is offered "clip the first N min" next to the plans instead of being asked
to pay before seeing a clip. The dashboard resubmits the same job with
`max_minutes=N`. `reserve_process_minutes` reserves N (never more than the
balance, whatever the client asks) and sets `MAX_SOURCE_MINUTES` for `main.py`,
whose `cap_source_duration` cuts the downloaded/uploaded file **in place** before
anything reads it, so transcription, the layout picker, the editor and
`/api/source` all see a short video. The cut travels in the resume manifest: a
resumed job downloads the source again and would otherwise process the full
length on a short reservation. `/api/status` and the process response carry
`partial`, and the results view says which part of the video the clips came
from, with the upsell for the rest.

## Free sources past the balance never meet the wall (`app.free_overflow`)

The wall only shows to paid plans and to free accounts with less than
`PARTIAL_MIN_MINUTES` left. For a free account whose source is longer than its
balance, `reserve_process_minutes` decides on its own (the client sends no
`max_minutes`):

- **First video, up to `FIRST_VIDEO_MAX_MINUTES` (60):** clipped whole. Only the
  floored balance is reserved (it lands at zero) and the download's safety cap
  (`SOURCE_CAP_MINUTES`) is the probed length, not the reservation. Once per
  account (`metering.has_processed_before`: any reserved/committed `process` row;
  a released one keeps the grant for the retry), and once per client IP every
  `FIRST_VIDEO_IP_WINDOW_DAYS` (30): `first_video_grants` holds an HMAC of the IP
  (never the IP), is not tied to the user row so account deletion does not reset
  it, and only counts grants whose job reservation is live. A blocked network
  gets the first-N-minutes cut. The response carries `first_video: true`; the
  dashboard says so and tracks `FirstVideoGrant`.
- **Anything else:** `max_minutes` becomes the balance, so the job clips the
  first N minutes as if the user had taken the wall's offer. Tracked
  client-side as `AutoPartial`.

## Free queue full (`free_queue_full`, saturation mode)

While the free slow lane's brake is on (`docs/architecture/jobs-and-deploys.md`,
`cloud/queue_mode.py`), `/api/process` refuses a slow-lane free submission with
a 402 through `payment_required`: `error: "free_queue_full"`, `retry_later:
true`, `upgrade_url`, and the message "The free queue is full right now. Come
back later, or skip the line with a plan." (plus the link). It names no
country or region. The check runs right after the out-of-minutes check and
before the probe, the reservation and the first-video grant, so a refused
user keeps their minutes and their first whole video. Accounts with top-up
credit and paid plans are never refused, and with the mode on a free-plan
account with top-up credit queues with the paid plans (it paid). The dashboard opens the plan modal
with context and source `queue_full` (its own `QueueFullSeen` /
`QueueFullCheckout` / `QueueFullDismissed`, plus `CheckoutStarted` /
`CheckoutRedirected` with that source); the server tracks `FreeQueueFull` for
every refusal, API and MCP included. Refusals are counted in the queue alerts.

## Paths to a plan (`TopUpModal.jsx`, `PricingSection.jsx`)

- Every surface that opens the plan modal passes a `source` (`meter`, `menu`, `results_banner`, `partial_banner`, `partial_processing`, `first_video_banner`, `watermark`, `autopilot`, `queue`, `queue_full`, `thumbnails`, `clip_editor`, `autopilot_run`); it rides on `UpsellModalSeen`/`QuotaWallSeen` and on the checkout events, so each surface can be measured on its own.
- A 402 outside the main clip flow calls `lib/api.openQuotaWall(err, source)`; the app shell listens for it and opens the quota wall instead of an error string.
- The wall's "this video is N min long" copy only applies when the user still has at least a minute: the pre-probe 402 sends a floor of 1 for `minutes_required`, which is not a duration.
- A subscriber who runs out of plan minutes gets the wall with the one-time packs as the main action (`packsFirst`): no plan cards (the checkout refuses a second plan), and the copy names the day the plan's minutes come back (`me.period_end`). `QuotaWallSeen` and the checkout events carry `account_plan`.
- The sign-in modal leads with Google when it is enabled and names the stashed plan and its price (`LoginModalSeen`, `LoginMethodChosen`).
- A plan picked while signed out is stashed (`lib/pendingPlan.js`, two-hour TTL). `#/pricing` opens the sign-in at once, AuthContext sends the new session back to `#/pricing`, and the section opens that checkout (`CheckoutStarted` with `resumed=1`).
- `#/pricing?plan=<plan>[&interval=year]` opens that plan's checkout (through the sign-in when signed out) and drops the param afterwards.
- Emails link to `#/pricing?src=email_<kind>`; checkouts from there are tagged `pricing_email_<kind>`. In nginx, `/pricing?<query>` redirects to the picker at `/#/pricing?<query>`; a bare `/pricing` goes to the homepage plan table (`/#pricing`).

## Lifecycle emails (`cloud/lifecycle.py`)

Welcome (minutes after sign-up), first-clip nudge (24-72 h, nothing processed),
win-back (2-7 days after the first committed video, no plan; with
`WINBACK_PROMO_CODE` when set) and checkout recovery (`checkout.session.expired`
with the `after_expiration.recovery` URL that `create_checkout` enables; sessions
keep Stripe's default 24 h expiry (a 1 h expiry was tried and reverted), and the
email names the plan or pack from the session metadata, `lifecycle.cart_label`). Each at
most once per account: a `lifecycle_emails` row is claimed before the send
(unique `user_id, kind`). The loop sends at most `BATCH` per 10-minute tick. All
four are commercial: `emails.send_commercial_email` skips `marketing_opt_out`
accounts and adds the unsubscribe footer and `List-Unsubscribe` headers (the
out-of-minutes upsell goes through it too). The Stripe webhook endpoint must
have `checkout.session.expired` enabled. Promotion codes and coupon ids live in
the env / Stripe, never in this repo.

Two more go to customers: `paid_idle` (a live paid plan 3+ days into its period
with nothing processed in it and 5+ days left, plans set to cancel included:
the minutes waiting plus Autopilot) and `comeback` (3+ days after the
subscription ended, free-plan accounts only: the free monthly minutes, no
discount). Both join the one-per-user subscription row and skip comp plans
(`sub_comp…`); `tests/test_lifecycle_emails.py` compiles every candidate query
for Postgres, since a correlation mistake only fails at run time.

## Cancel flow (`cloud/cancellation.py`, `CancelPlanModal.jsx`)

Account → "Cancel subscription" opens three steps: reason (closed list,
`CANCEL_REASONS`, plus an optional detail box), a 1-5 rating with an optional
review (and an "OK to quote publicly" box), then confirm.
`POST /api/billing/cancel` sets `cancel_at_period_end` in Stripe with
`cancellation_details` (our reason mapped to Stripe's feedback enum), and only
after Stripe accepts writes a `cancellation_feedback` row (user-owned, erased
with the account) and flips the local row, so the webhook sees no transition and
the generic churn alert does not fire twice. The alert names the reason and
rating, never the written text (see `alerts.user_ref`): read reviews in the
table.

The offer is worded in money and dates (each renewal's price with and without
the discount, the day it starts, nothing charged or refunded today), and the
confirm step says the library stops being permanent once the plan ends.

**What happens to the library** (`cloud/videos.py` sweeps, every 6 h): it is
kept `VIDEO_RETENTION_GRACE_DAYS` (7) after the plan ends, as the Terms
(section 13), the privacy policy and the History tab say. An account that
falls back to the free plan is skipped by `purge_free_expired` (and by the
"deleted tomorrow" warning) while `metering.in_paid_grace` holds, then follows
the free 7-days-per-clip expiry like any other. "Free" for retention
(`metering.is_free_user`) is any account without a live plan or a month on
hold, whether or not it may have free minutes: an account on a disposable
domain is not eligible for minutes and its clips still expire. Only a
deployment with no free plan has no free libraries; there an account whose
plan ended is emptied by `purge_expired` after the same grace. Once a day
`purge_orphan_jobs` walks the bucket for job folders no `projects` or
`user_videos` row names (an archive without a project row, rows deleted while
the folder stayed): untouched for the free retention plus the grace, they go
whole when the owner is gone or on the free expiry; a paid account's are kept.
The end is
`metering.plan_ended_at`: the webhook that cancelled it or marked it unpaid,
never later than the paid period; a checkout that never charged
(`incomplete*`) was never a plan and gets no grace. A change to this period
changes the Terms, the privacy policy, `docs/compliance/retencion.md` and the
copy of `HistoryTab.jsx` and `CancelPlanModal.jsx` with it.

The last step leads with a retention offer (`RETENTION_COUPON_ID` env):
`GET /api/billing/retention-offer` says whether this subscription gets it (live
monthly plan, no discount on it, never offered before: `retention_offer` in the
Stripe subscription metadata; any Stripe error means no offer),
`POST /api/billing/retention-offer/accept` applies it and stores the feedback row
with `outcome="retained"` (cancels store `"canceled"`). Cancelling is off in the
Stripe customer portal, so this flow is the only way to cancel;
`POST /api/billing/resume` undoes a scheduled cancel ("Keep my subscription" on
the account page). The webhook alert for a portal cancel stays for cancels made
from the Stripe Dashboard.

A renewal whose charge failed (`past_due`, `unpaid`) shows `BillingNotice.jsx` on
every screen and a line on the account page. Both open
`POST /api/billing/pay-invoice`: Stripe's payment page for the open invoice, or
the portal when there is none. The portal alone is not a way to pay: a card saved
there becomes the customer's default, but it does not settle the open invoice and
the subscription's own payment method goes before it.

For `PAUSE_REASONS` (not using it, one-off project) the last step first offers
a month on hold (`POST /api/billing/pause`, monthly live plans, once per
subscription). It sets Stripe `pause_collection` (`behavior: void`,
`resumes_at`) and a hold window `[hold_from, hold_until)` in the subscription
metadata, where `hold_from` is the end of the paid period and `hold_until` is
`HOLD_DAYS` (27) later, shorter than any month. The webhook mirrors the window
to `subscriptions.hold_from/hold_until` and `config.subscription_status` turns a
period that starts inside it into `on_hold`: no plan minutes (free plan
instead), checkout blocked, library durable (`metering.is_free_user` is False),
`/api/me` reports `hold_until`. The next period starts past the window, Stripe
charges it and the row is `active` again (and the library is unmarked, as on
any upgrade). `POST /api/billing/unpause` drops a hold not yet started, or ends
a running one by charging a new period now (`billing_cycle_anchor=now`,
window closed at that instant). Feedback rows store `outcome="paused"`.

## Sign-up survey (`cloud/onboarding.py`, `OnboardingSurvey.jsx`)

`signup_attribution` says which page a user came from, not why. Accounts younger
than 7 days get one skippable screen before the clip tutorial (never over a
running job): what they want to make (multi-select), how they heard of us, and
who they are. Closed lists mirrored in the JSX (a test checks), stored in
`onboarding_surveys` (user-owned; a skip is a row too, so it is asked once), and
tracked as `SignupSurveyAnswered` with one `goal_<x>` prop per goal.

## Affiliate referrals (`cloud/affiliates.py`, `dashboard/src/lib/affiliate.js`)

The programme (codes, commissions, payouts) runs in a separate portal that
listens to the same Stripe account and pays the code in the customer metadata
(`affiliate_code`, `affiliate_click_id`). This repo only carries the code there:

1. `/?ref=CODE` is kept in localStorage (`os_aff`, last click wins, 60 days) and
   the click is posted to `VITE_AFFILIATE_PORTAL_URL`. Only with marketing
   consent; without that build variable nothing happens. A click from a paid ad
   is reported and not kept. Static pages have no banner, so they store nothing
   and pass the code on in their links.
2. Right after sign-up the browser posts it to `/api/auth/affiliate`, which
   applies the programme terms: the account was created after the click and
   within the window, is minutes old, and its address did not have an erased
   account. One row per account in `affiliate_referrals` (user-owned).
3. `ensure_stripe_customer` creates the customer with it. Reading the referral
   can never fail the sale.

Top-ups are one-time payments without an invoice, so the portal earns nothing on
them. The figures the page states are `AFFILIATES` in `seo/data.js`.

## Account erasure (GDPR art. 17, `cloud/account.py`)

`DELETE /api/account` (dashboard: Account → Delete account) is immediate and
irreversible: after the delete there is nothing left to authenticate a recovery
request against. It refuses API-key auth (a leaked `osk_` must not destroy its own
account) and requires the caller to retype the account email.

The order of the steps is the design, and each one is a failure mode:

1. **Stripe cancel first**, aborting everything if it fails, so we never erase a
   user we are still billing.
2. **R2 before the database**: those rows are the only index of which objects
   are theirs; dropping them first turns a failed purge into permanent orphans.
3. The DB delete is **one transaction** over an explicit table list
   (`USER_OWNED_TABLES`) rather than declared ON DELETE CASCADEs, since
   `create_all` never ALTERs an existing table and a constraint added later
   exists in the models but not in the live schema.
   `tests/test_account_erasure.py` fails if a new table references `users.id`
   without joining that list.

`app.py` registers a callback for the local working files, which record ownership
three ways: the `.owner` file clip jobs write (so jobs recovered from disk after a
restart count too), `saas_jobs`, and `thumbnail_sessions`. That last one is the
only thing that ever deletes generated thumbnails: the hourly sweep skips their
directory and they are served publicly at `/thumbnails/`.

What deliberately survives: the Stripe customer and its invoices (6-year
retention, Spanish commercial law) and one `account_deletions` row holding a
sha256 of the email as proof the erasure happened, itself purged after 5 years.
It is taken of the mailbox's name (`email_policy.mailbox_email`); look one up with
`account.email_fingerprints`, which also covers rows stored under an older spelling.
The "why are you leaving" answer is a closed list (`DELETION_REASONS`), never
free text: anything typed would land in a row designed to outlive the user.
`_apply_topup` reads the user id from Stripe metadata, so it confirms the row
still exists before inserting; otherwise the FK violation makes Stripe retry the
same doomed event for days.

## Paid jobs keep their source for 30 days (`cloud/source_archive.py`)

The server keeps a job's source an hour at most (less under the disk caps);
without it the preview stops and the editor answers 409 to a cut past the
original range or a reframe. For an owner on a live paid plan when the job is
delivered (`metering.live_plans`, plan not `free`), `app._archive_source_bg`
uploads it to `users/<uid>/<job>/source/<random hex>.<ext>` after the clip
archive, as a background task (at most `UPLOAD_CONCURRENCY` = 2 uploads per
process, the file opened before queueing so a sweep cannot pull it away). A
missing source or a failed upload is logged and nothing else; the delivery
never waits for it.

- **Erasure and purges** take it by prefix with no code of their own (account
  erasure, lapsed and free purges). The project restore skips it
  (`is_source_key`): a reopened project must not pull hundreds of MB.
- **Back on demand**: `/api/source` redirects (307, `no-store`) to a one-hour
  R2 link when the file is not on disk, after the same owner/signature checks
  as before, and `/api/source-url` still mints for a job whose directory is
  gone when the server knows its owner and the source is archived; `/edl`
  reports it available with the duration stored as object
  metadata; `/rerender` (only off the fast path), `/scenes` and `/reframe`
  download it into the job dir as `.source_archive.<ext>` through
  `app._locate_or_fetch_source` (one download per job, off the loop). The
  owner is always the one the server knows for the job, never one the caller
  names.
- **Expiry** without a table: `purge_expired_sources`, on the retention
  sweeper but at most once a day, lists the bucket and deletes source objects
  older than `SOURCE_ARCHIVE_DAYS` (default 30) by their LastModified. `0`
  turns uploads off and lets the next sweep delete what is left.
- **The random name** is the lock on a public custom domain
  (`R2_PUBLIC_BASE`): a clip URL shows the user and job ids, which must not be
  enough to fetch the original.

## Support-ops API (`cloud/support_ops.py`)

A private API for the support back-office under `/api/support-ops/v1`: look up an
account (`GET /users?email=|id=|stripe_customer=`, `GET /users/{id}`), read its
recent activity (`GET /users/{id}/activity`) and fix it with one action at a time
(`GET /actions`, `POST /users/{id}/actions/{action}`).

- Off (404 on every path) unless `SUPPORT_OPS_READ_KEY` and/or
  `SUPPORT_OPS_WRITE_KEY` are set, each at least 32 characters. Bearer auth,
  constant-time compare; the read key cannot POST. No UI, no OpenAPI entry, no
  CORS (`CorsGuard` sits outside the CORS middleware).
- Every write is a dry run unless `dry_run: false`, which also needs a ticket.
  The action runs inside a transaction holding the user row lock and is rolled
  back on a dry run, so `after` is exactly what the write would leave.
  `before`/`after` carry only the touched fields and `restore` writes a `before`
  back. Real writes print one `support-ops audit` JSON line.
- Never emails the customer, never calls Stripe, only touches the account in the
  path. `set_plan` rewrites the subscription row app-side (minutes from
  `PLAN_MINUTES`) and Stripe's next webhook for that subscription wins.
  `add_credits` adds or consumes top-up minutes; `reset_usage` and usage restores
  write one committed `support_adjust` ledger row instead of rewriting history.
  `delete_account` runs `account.erase_account` without the Stripe step and
  without the goodbye email, and refuses a live subscription row.
- `change_email` hands the account to the new address: the linked Google account
  is unlinked (Google at the new address links again, `oauth._google_user`),
  unused sign-in links to the old one and Google sign-ins half way are deleted,
  and a session token names the address it was opened with, so the ones of the
  old address stop (`auth._session_ended`). The customer has to be told to sign
  in with the new address: the previous Google account would start a new, empty
  account. API keys are left alone: they run integrations.
- `ban` sets `users.ban_reason`: sign-in (magic link, Google, review login) is
  refused and `_load_current_user` treats the account as nobody, so sessions, API
  keys, OAuth tokens and Autopilot stop with it (`get_current_user_optional`
  answers 403).

## Checkout session (`create_checkout`)

- The client sends the surface that opened it as `source` (`wall`, `watermark`,
  `meter`, `plan_choice`, `account_topup`, `pricing_email_*`…). It is stored in the
  session metadata with `plan`, and decides the `cancel_url`: `#/pricing?checkout=cancel`
  for pricing-page clicks (the page scrolls to the plans), `#app?checkout=cancel`
  for everything opened inside the app. Both emit `CheckoutCanceled`.
- `allow_promotion_codes` for everyone (limiting it to win-back recipients was
  tried and reverted).
- The terms checkbox stays (`consent_collection`, art. 16(m) request for immediate
  performance) with a one-sentence `CONSENT_MESSAGE`.
- Checkout buttons reset their spinner on a back/forward-cache restore
  (`lib/backFromStripe.js`); without it every plan stayed disabled after Back.

## Webhook catch-up (`billing.reconcile_undelivered_events`)

Stripe waits about 20 s for the webhook's answer. When the API is saturated or
restarting the delivery times out or gets a 5xx, and Stripe retries it only 30
minutes to a few hours later: until then a customer who paid stays on the free
plan (and tends to pay again). The engine therefore asks Stripe every
`STRIPE_RECONCILE_SECONDS` (60; 0 turns it off) for the events of the handled
types whose delivery has not succeeded (`delivery_success=false`, created
between 24 h and 90 s ago) and applies the ones `stripe_events` does not have,
through `apply_event`, the webhook's own path. One application per event at a
time in the process (`_applying`); Stripe's later retry finds it recorded and
gets its 200. Paused while the instance drains, so one container of a deploy
runs it.

## Social posting and connecting are paid

Free accounts used to connect their channels through the managed Upload-Post
account freely, and thousands of YouTube channels of accounts that never
posted filled that account's platform quota. Now:

- `POST /api/social/connect` (the connect page, the scheduling calendar)
  answers a free account with a 402 `connect_requires_plan`
  (`cloud/social_profiles.require_paid_plan_to_connect`). A subscription or
  bought minutes count as paid. The dashboard opens the plans modal in its
  `connect_wall` context (events `ConnectWallSeen` / `ConnectWallCheckout`).
- A free account that connected before keeps `FREE_SOCIAL_POSTS` posts in
  total, then a 402 `post_requires_plan` (`post_wall` context).
