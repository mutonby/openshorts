# Self-hosted creator workflows

The self-hosted dashboard includes local projects, channel automations, generated
video queues, publishing controls, and optional creator campaigns. These routes are
mounted only when billing is disabled. They do not create Cloud users or bypass
Cloud entitlements.

## Projects and private settings

- History lists valid, playable project files and retains their original clip
  IDs when neighboring renders failed. Reopen restores the current server file
  and saved editor layers. Malformed projects cannot break the entire library.
- New installations keep projects and retained sources until manual deletion.
  Settings can enable an explicit retention period. Keeping projects disables
  automatic project/source deletion and size-cap purges; the retained files use
  local disk until the owner removes them. Explicit existing retention values
  are preserved at first startup.
- Provider credentials are write-only in the API. They are stored in a private
  SQLite database with owner-only directory/file permissions. Clearing a value
  also clears its environment fallback for subsequent requests.
- Local administrative routes validate the peer, Host, and browser Origin.
  Remote administration requires explicit `LOCAL_ALLOW_REMOTE_ADMIN=1`,
  `LOCAL_ADMIN_HOSTS`, and, for a browser, `LOCAL_ADMIN_ORIGINS`. These settings
  identify a trusted private deployment; they are not multi-user authentication.
  `LOCAL_ADMIN_PEERS` names the peers that count as this computer (addresses,
  networks, or names resolved through local DNS; docker-compose ships
  `frontend`, its dashboard container). `LOCAL_ALLOW_REMOTE_ADMIN=1` trusts
  every peer and logs a warning once.
- The API answers only its own host names (`localhost`, the loopback
  addresses, `backend`, `openshorts.internal`) plus those in `ALLOWED_HOSTS`,
  `ALLOWED_ORIGINS` and `LOCAL_ADMIN_HOSTS`; any other Host gets a 403 before a
  route runs. Private-network addresses need `LOCAL_ALLOW_PRIVATE_NETWORK=1`.
- Marketplace owner actions for a payout or funding left unconfirmed:
  `POST /api/local/marketplace/payouts/{id}/release` and
  `POST /api/local/marketplace/funding/{id}/abandon`, body
  `{"reviewed_provider_dashboard": true, "reason": "..."}`. Release asks the
  provider first: a transfer it finds is recorded, otherwise the reward is owed
  again under a new idempotency key. The overview takes `limit`, `offset` and
  `campaign_id` and reports `totals` and `truncated` per collection.
- Creation presets can be deleted
  (`DELETE /api/local/creation-presets/{recipes|brand-kits}/{id}`); a preset's
  history keeps its newest 50 versions.
- State normally lives under the output directory's `.local-workflows` folder.
  Different OS users use separate private state. If the output volume is not
  writable, private state uses the user's state directory. `LOCAL_STATE_DIR`
  explicitly chooses a state root; installations are separated by output path.
  Video generation still needs a writable output volume.

## Channel automation and generated queues

- Public YouTube, Twitch, and Kick channel workflows require source-rights
  acknowledgement. Automatic checks observe new recordings; an explicit manual
  run can process existing recordings. The first automatic check baselines
  undated Twitch/Kick entries rather than clipping the back catalogue.
- The workflow records claims before submission. Ambiguous submissions and
  interrupted publishing require manual reconciliation instead of duplicate
  automatic retries. Workflow edits, pauses, and deletion cannot be overwritten
  by a late check response.
- Long sources can be divided into batch windows. A short final tail joins the
  preceding batch so it is retained. Clip duration supports up to 600 seconds;
  the minimum must fit its batch. Self-hosted requests can target up to 60 clips.
- Generation settings include framing, captions, saved hook design, color look,
  intro and end card. Text settings survive resume and remote execution.
- Upload reusable PNG, JPEG, GIF, or WebP end-card artwork in initial generation
  or channel automation. Artwork is normalized, bounded, and copied into each
  project before queuing. Removing a library item cannot break existing project
  copies; automations keep referenced artwork protected. These jobs render on
  the local host because the remote worker does not transfer artwork inputs.
  REST and MCP accept its `asset_id`; CLI supports `--end-card-asset`.
- Automatic publishing requires an explicitly enabled workflow, configured
  publishing profile, and selected platforms. Optional score thresholds hold
  lower-scoring or unscored clips for review. Pause/delete is rechecked before
  each external submission.
- AI Shorts opens the local template workflow by default. The existing external
  provider editor remains available as a separate choice.
- Five local templates cover narrated stories, product showcases, facts,
  quotations, and photo stories. Preview storyboards, edit scripts and visual
  prompts, reorder the queue, approve a schedule, cancel pending work, download
  the result, and reopen its project in the standard editor.
- A configured OpenAI-compatible model produces script variations. Without one,
  offline template mode preserves the supplied script and says so. It does not
  label copied text as AI-generated output. Duplicate preview titles are claimed
  transactionally across requests.
- Approved rendering uses a preallocated project ID and can resume after a
  restart. It reads the latest approved script and schedule when claiming work.
  Changes require renewed approval. Publishing responses are never blindly
  replayed after an uncertain result.

## Local speech and images

The default CPU image includes eSpeak NG. Optional neural speech uses the pinned
packages in `requirements-local-voice.txt`:

```sh
docker build --build-arg LOCAL_VOICE=1 -t openshorts-backend .
```

Inside that runtime, download a voice with
`python -m piper.download_voices en_US-ljspeech-high --data-dir models/voices`.

Set the local speech provider's model field to the installed `.onnx` file. Its
matching `.onnx.json` must be beside it. The selected English voice uses
[LJ Speech](https://keithito.com/LJ-Speech-Dataset/) public-domain recordings;
[Piper](https://github.com/OHF-Voice/piper1-gpl) has its own GPL license. Other
language voices can use eSpeak or a separately installed suitable model.

The optional image service has separate dependencies and CPU/memory usage:

```sh
docker build -f Dockerfile.local-images --build-arg BASE_IMAGE=openshorts-backend -t openshorts-local-images .
```

Inside the image runtime, prepare the mounted model directory with
`python scripts/prepare_local_image_model.py models/tiny-sd`.

Run the image container with the prepared model mounted, set
`LOCAL_IMAGE_MODEL_PATH`, and keep its service bound to loopback. The default
service port is 11437. Configure the local image provider's endpoint and model
name in OpenShorts. The installation helper pins
[TinySD](https://huggingface.co/segmind/tiny-sd) to an immutable revision,
loads tensor-only weight dictionaries, and converts them to safetensors. The
model's CreativeML-OpenRAIL-M license remains applicable. Requests load only
installed local weights and do not fetch remote Python code or models.

Generated exports contain real speech and video streams, retain the clean
source and transcript, and use available local ASR for word timing. When ASR is
unavailable, estimated timings are recorded as estimated and remain editable.
Image-backed output keeps clean and captioned pictures separate so restyling
does not burn duplicate captions. Local model quality and latency depend on the
installed model and hardware; these implementations do not establish Ssemble
quality parity.

## Media, publishing, and campaigns

- The original offline catalog contains three music beds, three animated loops,
  and three opening intros. Preview and import them through the ordinary editor
  asset paths. Attribution is recorded with the asset.
- Keyless Wikimedia Commons search/import accepts explicit CC0 media. Optional
  Pexels search remains available with its own key. Redirects, payload sizes,
  media duration, and provenance are checked server-side.
- Upload cue sounds and attach them at the playhead or to caption words. Saved
  references prevent deleting a track that is still in use. White dips and
  left wipes extend the existing timed transitions.
- Hide individual caption groups, change their vertical position, edit timings,
  and burn translated captions while preserving the original audio. SRT and
  preview clocks account for delivery intros and end cards.
- Sports framing can use installed local weights for the ball and paired
  athletes, with bounded interpolation and full-picture fallbacks when a crop
  cannot reliably preserve the play. Real-footage coverage still needs labelled
  evaluation.
- Self-hosted publishing exposes profiles, the calendar, rescheduling,
  cancellation, and engagement analytics through configured provider accounts.
  Local hosting does not grant authorization to external social networks.
- Postiz publishing (`postiz_publish.py`): with a Postiz API key under server
  providers (`POSTIZ_API_KEY`, and `POSTIZ_URL` for a self-hosted Postiz,
  usually `https://<host>/api`; empty means Postiz Cloud), the post dialog
  offers "Send via Postiz". It lists the channels connected in Postiz
  (`GET /api/postiz/channels`), uploads the clip or its finished edit and
  publishes, schedules or saves it as a Postiz draft
  (`POST /api/postiz/post`). YouTube, TikTok, Instagram, X, Facebook, LinkedIn,
  Threads, Mastodon, Bluesky, Telegram and Nostr get the settings a short video
  needs, filled here; a channel that needs a choice only Postiz can make
  (Pinterest board, subreddit, Discord channel...) goes only as a draft. Only
  Postiz's public HTTP API is used. Not on the Cloud edition, where posting
  goes through the managed Upload-Post account and its plan checks.
- Campaigns provide briefs, selected platforms, fixed rewards, spending caps,
  submission review, recorded view evidence, earnings owed, and settlement
  receipts. Provider post IDs normalize duplicate URLs. Approval reserves budget
  exactly once; recording a receipt is atomic and cannot spend the reward twice.
- The owner ledger works without a payment provider. Its manual budgets are
  spending limits, and manually recorded evidence and receipts remain identified.
- An optional separate creator storefront supports registration, login, profile
  changes, password rotation, campaign browsing, authenticated submissions,
  earnings, and Stripe-hosted Connect onboarding. Creator cookies are HttpOnly;
  mutations require CSRF tokens. Passwords use salted scrypt hashes. Login and
  submission limits bound abuse. The storefront exposes no owner API or media.
- Optional Stripe Checkout funding is credited only after server verification of
  paid sessions, captured charges, currency, amount, campaign metadata, account
  mode, and the configured key. Reconciliation applies refunds and disputes.
  Funding is not escrow. A Connect transfer is not proof of bank settlement.
- Optional native campaigns bind an authorized source, rights grant, disclaimer,
  fixed or per-thousand reward, view minimum, tracking window, hold, payout
  minimum, and end or inactivity limits. Public campaign spend is bounded by
  verified funding. Included clipping is capped per creator and campaign.
- Creators can request a source-bound clip, connect their own social profile,
  and explicitly publish or schedule that clip to YouTube, Instagram, or TikTok.
  Owner workers perform the bounded jobs and external operations. Provider
  profile, account, request, post ID, and URL bindings prevent cross-creator
  attribution. Drafts and inbox fallbacks never count as public native posts.
- Tracking records provider totals separately from organic eligibility. The
  current Upload-Post adapter cannot certify organic views: an owner must review
  eligible counts before rewards accrue. Deleted/private/paid-view holds, fresh
  observations, campaign caps, immutable earning deltas, and exact payout quotes
  control eligibility. No code labels ordinary view totals as verified organic.
- Owners can confirm an exact payout batch or explicitly opt into automatic
  transfers. Both modes recheck funding, account readiness, holds, thresholds,
  current consent, and reservations. Uncertain external writes retain their
  claims instead of being blindly retried. Reversals are reconciled by campaign.

## Optional public creator service

Keep the owner API private. Build the ordinary dashboard, then run a separate
`marketplace_public_service:app` process against the same output directory and
private state. `Dockerfile.marketplace` compiles and includes the dashboard and
provides a loopback-only default on port 11438. Set `OPENSHORTS_OUTPUT_DIR` for
mounted project data; `PUBLIC_DASHBOARD_DIR` can override the bundled website.
Use the same OS user and output path as the owner process so both see the same
private database. Expose only this separate service through the chosen HTTPS
origin. The service injects a public-mode marker that selects the creator portal
without initializing owner authentication or requesting owner configuration.

In the owner marketplace settings, enter that HTTPS origin and enable public
access. HTTP is accepted only for loopback development. Configure the separate
marketplace Stripe key and onboarding country to enable payments; test and live
records are isolated. Native clipping/publishing and automatic transfers each
require their own explicit opt-in. Keep them disabled until the configured
providers and campaign policy have been reviewed. Local hosting supplies the
application and its local models; social networks and payment networks still
require authorized external accounts.

The implementation has mocked-provider and browser coverage. It has not moved
real funds or posted to real social profiles during these checks. Live account
acceptance, bank settlement, distribution reach, and comparative quality remain
separate verification work.

Run the full backend suite plus dashboard lint/build before release. Matched
source footage, authorized social profiles, GPU hardware, and paired Ssemble
exports are separate verification requirements for those capabilities.
