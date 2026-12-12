# OpenShorts regex code audit and remediation

**Updated December 1, 2026** · **Baseline `5ad1c26`** · **33 original findings addressed**

The follow-up covers the application, dashboard, renderer, and deployment wiring. It expands the original regular-expression search to tests, deployment configuration, and documentation, and cross-references declarations, UI imports, and environment settings. The term “bd” was treated as database and Beads was checked separately.

The December 5 follow-up records ten language-specific passes and the findings traced to their call sites. [Verified findings](regex-audit-findings.md) · [Full file and line index](regex-code-audit-10-pass.md)

## Original findings and fixes

| Finding | Change |
| --- | --- |
| 1 · Autosave dropped failed writes | Keep each project's pending draft in account-scoped browser storage until the server acknowledges it. Serialize saves, retry transient failures, and surface failures with a retry action. [Autosave queue](../dashboard/src/lib/projectEdits.js#L3) |
| 2 · Failed renders committed reservations | Preserve renderer rejection responses. Release the reservation when the renderer rejects the submission, and commit after the renderer returns a valid operation ID. [Submit and status](../app.py#L10838) |
| 3 · SQLite failure stopped automation | Retry lease acquisition, queue recovery, and worker ticks with a delay and a visible server log. [Automation worker](../local_automation.py#L545) |
| 4 · Failed metrics check consumed refresh | Preserve pending refreshes after a failure, record the attempt and its error, and advance the successful check timestamp after an observation. [Metrics worker](../local_campaign_rewards.py#L776) |
| 5 · Social polling stopped after a transient error | Keep polling when status is unavailable, reuse the BYOK key on status requests, and report terminal platform failures. [API status](../app.py#L12021) · [Dashboard polling](../dashboard/src/components/ResultCard.jsx#L27) |
| 6 · Unavailable actor was silently substituted | Resolve and stage the chosen image before creating the job. Report an unavailable image to the caller and tie the retry cache to the selected image. [Actor resolution](../app.py#L13846) |
| 7 · History and UGC gallery hid failures | Include matching projects in the same response as History clips. Show fetch failures and retry actions in History and the UGC gallery. [History](../dashboard/src/components/HistoryTab.jsx#L11) · [UGC gallery](../dashboard/src/components/UGCGallery.jsx#L7) |
| 8 · Failed deletion counted as freed space | Release disk accounting and forget terminal records after confirmed deletion. Log deletion errors and retain the records for the next sweep. [Output sweeps](../app.py#L3335) |
| 9 · Edit dialog showed raw JSON errors | Use the centralized JSON client and surface the server's readable error detail. [Clip editor actions](../dashboard/src/components/ResultCard.jsx) |
| 10 · Unreachable clip gallery | Remove the inactive Gallery and GalleryCard components, commented navigation, and abandoned backend route. [Dashboard entry point](../dashboard/src/App.jsx) |
| 11 · Saved layers missing from playback and publishing | Rebuild the preview when reopening a project. Render the saved composition for social publishing and verify its project, owner, and clip before attaching it. [Clip preview and publishing](../dashboard/src/components/ResultCard.jsx) |
| 12 · No dashboard fallback to server rendering | Fall back to the Remotion service when browser rendering fails. Both renderers use the same hook, caption, effect, and font sources. The server publishes completed media atomically and retains watermark naming on marked sources. [Renderer client](../dashboard/src/lib/renderInBrowser.js) · [Shared composition](../dashboard/src/remotion/compositions/ShortVideo.tsx) · [Render worker](../render-service/src/render-worker.ts) |
| 13 · Unwired native transfer branch | Remove the unused transfer callback. Automatic transfers run through the scheduled payments worker. [Campaign runner](../local_campaign_rewards.py) · [Payments](../local_marketplace_payments.py) |
| 14 · Thumbnail and actor retention missing | Sweep thumbnails after 24 hours since the last authorized access and staged actor uploads after one hour by default. [Media sweeps](../app.py#L5361) |
| 15 · Documented deployment controls unwired | Apply SQLite-backed request limits, HTTPS-only HSTS, and configurable forwarded IP trust at the public launcher. The private front-to-engine hop forwards the client and scheme determined by the front. [Traffic policy](../rate_limit.py) · [Launcher](../serve.py) · [Front proxy](../front_proxy.py) |
| 16 · Light source cache expired only when used | Prune full and light cache entries in the periodic cleanup loop. [Cleanup worker](../app.py#L3493) |
| 17 · Unused definitions and assignments | Remove the named dead helpers, exports, assignments, and the unregistered PANEL prototype. Point archive and edit tests at the production paths. [Cloud video archive](../cloud/videos.py) · [Clip selection](../clip_selection.py) |
| 18 · SQLite readers reserved the writer | Use WAL with separate read connections, schema versioning, and thread offloading for blocking route and worker reads. [SQLite store](../local_store.py#L70) |
| 19 · Run history filtered after the global limit | Filter by workflow inside the SQLite query before applying the limit. [Workflow runs](../local_automation.py#L653) |
| 20 · Workers loaded entire retained collections | Move active-state, due-date, and workflow filters into indexed SQL queries. Limit metric selections and fetch relevant earnings by ID. [Automation worker](../local_automation.py) · [Campaign worker](../local_campaign_rewards.py) |
| 21 · Failed schema changes could still report ready | Validate the required PostgreSQL schema before publishing its engine or claiming deploy ownership. A failed change leaves the healthy instance's marker in place. [Cloud database](../cloud/database.py) · [Engine startup](../app.py#L4807) |
| 22 · Missing PostgreSQL backup implementation | Ship the backup script with a compressed and encrypted stream, ciphertext dry run, S3 and GCS delivery, and prefix-scoped retention. [Script](../ops/pg_backup.sh) · [Runbook](../ops/README.md) |
| 23 · Older hosted library clips were unreachable | Add keyset paging ordered by creation time and ID. Supply matching project summaries with each page. [Cloud History](../cloud/videos.py#L538) |
| 24 · Reposts overwrote earlier metrics links | Store per-request links and observations, preserve legacy associations, and aggregate the linked posts for the original example. [Learning post tracking](../learning.py#L206) |
| 25 · Replaced render blobs accumulated | Abort superseded browser rendering and revoke object URLs on replacement and unmount. [Clip preview](../dashboard/src/components/ResultCard.jsx) |
| 26 · Local History materialized the whole library twice | Serve a single paged response, parse compact metadata for the chosen page, and handle job-scoped lookups directly. [Local History](../local_projects.py#L136) |
| 27 · Transient status maps grew and disappeared on restart | Persist short-lived owner and status records on the output volume. Expire thumbnail sessions and saved request records, and remove records during account erasure. [Status store](../operation_status.py) |
| 28 · SaaSShorts kept records for purged files | Retire terminal records when work directories are removed or are already gone. [Cleanup worker](../app.py#L3493) |
| 29 · Idle project locks and account buckets accumulated | Use weak per-job locks and periodically retire inactive rate-limit buckets. [Source locks](../app.py#L7899) · [Cleanup worker](../app.py#L3493) |
| 30 · Learning refits were unbounded and could collide | Bound the stored examples and training batch, use one refit worker, and atomically publish a serialized model update. [Learning worker](../learning.py#L290) |
| 31 · Downloads copied each clip into a browser Blob | Use native downloads from authorized attachment responses and signed archived URLs. Use the existing object URL for an already-rendered browser preview. [Dashboard download](../dashboard/src/components/ResultCard.jsx) · [Storage URLs](../cloud/storage.py#L143) |
| 32 · Dialogs lacked focus handling and accessible names | Use native modal dialogs for browser focus containment, programmatic names, Escape handling, and focus restoration. Move the Reframe Editor to the shared shell. [Modal](../dashboard/src/components/ui/Modal.jsx#L11) · [Reframe Editor](../dashboard/src/components/ReframeEditor.jsx) |
| 33 · Two UI elements used backdrop blur | Replace backdrop blur in the mobile navigation and floating landing form with opaque backgrounds. [Dashboard](../dashboard/src/App.jsx) · [Landing page](../dashboard/src/Landing.jsx) |

## Additional fixes from the expanded search

- The thumbnail workflow now surfaces frame extraction failures and offers a retry, opens its Settings destination, and checks upload status one request at a time. It identifies provider acceptance as a submission and distinguishes an unconfirmed status from a rejection. [Thumbnail Studio](../dashboard/src/components/ThumbnailStudio.jsx)
- The thumbnail and actor photo previews release their object URLs. Selecting a new actor photo cancels the previous upload request and the dashboard reports an unsuccessful upload. [Thumbnail Studio](../dashboard/src/components/ThumbnailStudio.jsx) · [Actor configuration](../dashboard/src/components/SaaShortsTab.jsx)
- The job wrapper releases its queue slot in a `finally` block while preserving cancellation and the persisted resume manifest. Social and thumbnail uploads stream the source file to the provider. [Job cleanup](../app.py#L3769) · [Publish handlers](../app.py)
- The two remaining dashboard or renderer files with no relative importers are bundle entry points. The environment sample has zero declared settings without a literal runtime or configuration reference. [Dashboard entry point](../dashboard/src/main.jsx) · [Remotion entry point](../remotion/src/index.ts)

Browser-only edits require the Remotion service when publishing. The Compose stack supplies it. A standalone API can point to its renderer using `RENDER_SERVICE_URL`. [Compose](../docker-compose.yml) · [Environment sample](../.env.example)

## Verification

- The full Python suite ran with disposable PostgreSQL and isolated working directories. **3,404 passed, 33 skipped.** The smoke checks verified equal-timestamp History paging and project ownership. A held PostgreSQL lock blocked a required schema change, and a later initialization applied it. [Regression tests](../tests/test_audit_repairs.py)
- Dashboard tests, ESLint, and the production build passed. Chromium exercised History retry and pagination, dialog keyboard focus and focus restoration, reopened edited playback via the server fallback, and reuse of the edited output for a post whose first status was unavailable. Social provider responses and account credentials were fixtures.
- TypeScript builds passed for the renderer service and the shared Remotion composition. All **4 renderer tests** passed. Chromium rendered a synthetic marked clip with audio, and FFmpeg found the expected hook and caption pixels in the published MP4. See the server and dashboard composition entry points. [Renderer tests](../render-service/src/composition-metadata.test.ts) · [Composition](../dashboard/src/remotion/compositions/ShortVideo.tsx)
- A real PostgreSQL dump was encrypted with age, decrypted, and checked for the expected fixture row. Local S3 and GCS fixture clients verified ciphertext uploads and date-based rotation of the configured prefix. [Backup script](../ops/pg_backup.sh)

The local Docker preflight rendered and decoded a marked clip with audio, a pill hook, and karaoke captions. In Docker, Chromium now loads the composition and the clip from the renderer's same loopback origin. [Renderer server](../render-service/src/server.ts)

The updated local Compose installation passed its API and renderer health checks. The live dashboard returned paged History and Automation data, Chromium opened the History view, and the existing SQLite store reported schema version 1 in WAL mode. The Compose ports are bound to loopback. The local admin checks rejected an untrusted Host and Origin.

## Reproduce the scan

Run `python3 scripts/regex_audit.py --baseline 5ad1c26 --details` from the repository root. The scanner reads tracked and unignored source files, including new files, and writes Markdown to standard output. Its index includes file paths and line numbers. The rules and search scope are in the script. [Regex scanner](../scripts/regex_audit.py)

## Expanded regex scan

Scanned **605** files in the working tree (314 runtime, 224 test, 31 config, 36 documentation).
Counts are unique matched lines within each rule. A line can match several rules. Imports, single-hit declarations, and environment names need call-site review.

| Search | Runtime | Tests | Config | Docs | Baseline Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beads tool markers | 0 | 0 | 0 | 0 | 0 |
| Commented-out wiring | 3 | 0 | 1 | 0 | 6 |
| Database scans and result bounds | 279 | 59 | 2 | 14 | 352 |
| Database transactions, setup, and durability | 160 | 95 | 2 | 11 | 252 |
| Definitions or exports with one runtime hit | 125 | 0 | 0 | 0 | 148 |
| Deployment trust and traffic settings | 20 | 12 | 17 | 2 | 35 |
| Detached tasks, threads, or interval timers | 53 | 33 | 0 | 0 | 91 |
| Explicit suppression and ignored failures | 54 | 2 | 0 | 0 | 56 |
| Filesystem durability and retention | 409 | 56 | 0 | 10 | 464 |
| HTTP sends, status checks, and JSON reads | 978 | 886 | 0 | 4 | 1895 |
| In-memory collections and resource bounds | 75 | 1 | 0 | 0 | 78 |
| JS empty catches and promise fallbacks | 128 | 0 | 0 | 0 | 132 |
| Legacy, feature gate, or unfinished markers | 65 | 20 | 0 | 22 | 104 |
| Process exits and subprocess results | 197 | 183 | 0 | 0 | 380 |
| Python broad handlers | 498 | 2 | 0 | 0 | 499 |
| Python return inside finally | 0 | 0 | 0 | 0 | 1 |
| Python silent handlers or literal fallbacks | 398 | 13 | 0 | 0 | 415 |
| Routes and callback registration | 257 | 38 | 0 | 0 | 294 |
| Sample settings with no literal runtime reference | 0 | 0 | 0 | 0 | 11 |
| Streaming and media content headers | 32 | 4 | 0 | 0 | 35 |
| Timeouts, retries, and expiration | 150 | 25 | 0 | 4 | 160 |
| UI dialogs, focus, and keyboard wiring | 182 | 6 | 1 | 1 | 188 |
| UI empty event handlers | 0 | 0 | 0 | 0 | 1 |
| UI or renderer modules with no relative runtime importer | 2 | 0 | 0 | 0 | 3 |
| UI visual-policy markers | 4 | 0 | 0 | 5 | 12 |
| Whole-payload and object URL calls | 48 | 47 | 0 | 0 | 94 |

<details>
<summary>Commented-out wiring</summary>

| File | Lines |
| --- | --- |
| [.env.example](../.env.example#L154) | 154 |
| [dashboard/src/config.js](../dashboard/src/config.js#L8) | 8 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L21) | 21 |
| [main.py](../main.py#L26) | 26 |

</details>

<details>
<summary>Database scans and result bounds</summary>

| File | Lines |
| --- | --- |
| [CLAUDE.md](../CLAUDE.md#L104) | 104 |
| [app.py](../app.py#L4459) | 4459, 6101, 6111, 6456, 6463, 6466, 6475, 6502, 7138, 7391, 9181, 9484, 9664, 9671, 10325, 10326, 12359, 14104, 14110 |
| [broll.py](../broll.py#L139) | 139, 143, 151, 153, 154, 166, 169, 173, 190 |
| [camera_inset.py](../camera_inset.py#L36) | 36, 39 |
| [chat_hype.py](../chat_hype.py#L80) | 80, 81, 94, 166, 174 |
| [cloud/account.py](../cloud/account.py#L116) | 116, 153, 322 |
| [cloud/api_keys.py](../cloud/api_keys.py#L126) | 126, 127 |
| [cloud/autopilot.py](../cloud/autopilot.py#L181) | 181, 908, 1033 |
| [cloud/digest.py](../cloud/digest.py#L81) | 81 |
| [cloud/evidence.py](../cloud/evidence.py#L132) | 132 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L177) | 177 |
| [cloud/media_redirect.py](../cloud/media_redirect.py#L88) | 88 |
| [cloud/metering.py](../cloud/metering.py#L633) | 633, 659, 782, 811, 832, 1098, 1155 |
| [cloud/project_deletion.py](../cloud/project_deletion.py#L22) | 22 |
| [cloud/support_ops.py](../cloud/support_ops.py#L347) | 347, 348, 353, 354, 361, 362, 365, 366, 370, 371, 386, 423, 424, 430, 433, 434, 476, 482, 491, 626 |
| [cloud/videos.py](../cloud/videos.py#L150) | 150, 197, 367, 460, 489, 491, 547, 550, 571, 581, 598, 600, 631, 634, 699, 700 |
| [cue_effects.py](../cue_effects.py#L94) | 94, 102, 104 |
| [dashboard/seo/landing-fallback.js](../dashboard/seo/landing-fallback.js#L37) | 37 |
| [dashboard/seo/nav.js](../dashboard/seo/nav.js#L163) | 163, 182 |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L41) | 41, 126, 156 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L2464) | 2464 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L254) | 254, 628, 773, 816 |
| [dashboard/src/Legal.jsx](../dashboard/src/Legal.jsx#L94) | 94, 105 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L210) | 210, 254 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L50) | 50, 107, 112, 114, 140, 141, 144, 146, 154 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L39) | 39, 129, 140, 181 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L365) | 365, 368, 369, 371, 534, 596, 597, 685, 687, 688, 1049, 1415, 1419, 1421, 1807, 1818 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L17) | 17, 18 |
| [dashboard/src/components/HighlightTimeline.jsx](../dashboard/src/components/HighlightTimeline.jsx#L28) | 28, 42, 53, 55, 75 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L40) | 40 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L401) | 401 |
| [dashboard/src/components/LoginModal.jsx](../dashboard/src/components/LoginModal.jsx#L167) | 167, 169 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L699) | 699 |
| [dashboard/src/components/MusicEditor.jsx](../dashboard/src/components/MusicEditor.jsx#L13) | 13, 47, 58, 59 |
| [dashboard/src/components/PricingPage.jsx](../dashboard/src/components/PricingPage.jsx#L94) | 94 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L236) | 236, 241, 257 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L737) | 737 |
| [dashboard/src/components/ScheduleWeekModal.jsx](../dashboard/src/components/ScheduleWeekModal.jsx#L266) | 266 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L119) | 119, 819 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L331) | 331 |
| [dashboard/src/index.css](../dashboard/src/index.css#L47) | 47 |
| [dashboard/src/lib/brollTimeline.test.js](../dashboard/src/lib/brollTimeline.test.js#L7) | 7, 8, 9, 14 |
| [docs/architecture/agent-access.md](../docs/architecture/agent-access.md#L38) | 38 |
| [docs/architecture/clip-selection.md](../docs/architecture/clip-selection.md#L92) | 92 |
| [docs/architecture/livestream-discovery.md](../docs/architecture/livestream-discovery.md#L86) | 86 |
| [docs/architecture/proxy-routing.md](../docs/architecture/proxy-routing.md#L336) | 336 |
| [docs/creator-workflow-audit.md](../docs/creator-workflow-audit.md#L20) | 20, 40, 57, 167 |
| [docs/ssemble-pr-description.md](../docs/ssemble-pr-description.md#L24) | 24 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L36) | 36, 88, 169, 278 |
| [examples/n8n/openshorts-content-machine.json](../examples/n8n/openshorts-content-machine.json#L72) | 72, 111 |
| [highlight_signals.py](../highlight_signals.py#L40) | 40, 47 |
| [hype_engine.py](../hype_engine.py#L89) | 89, 107, 492 |
| [layout_ranges.py](../layout_ranges.py#L174) | 174, 186, 187, 188 |
| [learning.py](../learning.py#L174) | 174, 218, 246, 295, 298, 299 |
| [light_source.py](../light_source.py#L262) | 262 |
| [livestream.py](../livestream.py#L411) | 411, 576 |
| [local_automation.py](../local_automation.py#L458) | 458, 462, 463, 641 |
| [local_campaign_provider.py](../local_campaign_provider.py#L71) | 71 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L202) | 202, 392, 473, 485, 589 |
| [local_marketplace_public.py](../local_marketplace_public.py#L274) | 274 |
| [local_projects.py](../local_projects.py#L124) | 124, 125, 131, 133, 142, 145 |
| [local_store.py](../local_store.py#L173) | 173 |
| [main.py](../main.py#L547) | 547, 1217, 1223, 1226, 1266, 1268, 1316, 1337, 1340, 1349, 1370, 3461, 3462, 3465, 3469, 3654, 3690, 4236, 4329 |
| [media_library.py](../media_library.py#L102) | 102, 103, 120 |
| [music.py](../music.py#L96) | 96 |
| [operation_status.py](../operation_status.py#L37) | 37 |
| [pro_mode.py](../pro_mode.py#L317) | 317, 321, 323, 324, 329 |
| [range_media.py](../range_media.py#L103) | 103, 109, 123, 220, 245 |
| [recut.py](../recut.py#L194) | 194, 195, 257, 271, 272, 275, 276, 280 |
| [reframe_v2.py](../reframe_v2.py#L288) | 288 |
| [remote_worker.py](../remote_worker.py#L77) | 77, 550, 551, 555, 558, 561, 563, 640, 659, 662, 663, 665, 668, 670, 672, 703 |
| [scene_detection.py](../scene_detection.py#L172) | 172 |
| [subtitles.py](../subtitles.py#L193) | 193, 203, 204, 450, 451 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L84) | 84 |
| [tests/test_caption_export.py](../tests/test_caption_export.py#L109) | 109 |
| [tests/test_chat_hype.py](../tests/test_chat_hype.py#L10) | 10, 11, 48 |
| [tests/test_chat_recorder.py](../tests/test_chat_recorder.py#L55) | 55, 57, 103 |
| [tests/test_cli_trends.py](../tests/test_cli_trends.py#L111) | 111 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L41) | 41, 43, 62, 73, 80, 83, 91 |
| [tests/test_hype_judge.py](../tests/test_hype_judge.py#L50) | 50 |
| [tests/test_library_grace.py](../tests/test_library_grace.py#L294) | 294 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L224) | 224, 380, 385, 388 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L122) | 122, 202, 214 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L263) | 263 |
| [tests/test_prepared_scenes.py](../tests/test_prepared_scenes.py#L31) | 31 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L32) | 32, 33, 84, 85 |
| [tests/test_punch_in.py](../tests/test_punch_in.py#L30) | 30 |
| [tests/test_recut.py](../tests/test_recut.py#L197) | 197 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L143) | 143, 146, 170, 911, 913, 915, 920, 924, 925, 1024 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L701) | 701 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L31) | 31, 92 |
| [tests/test_twitch_staged.py](../tests/test_twitch_staged.py#L168) | 168, 180, 190 |
| [tests/test_whisper_chunking.py](../tests/test_whisper_chunking.py#L48) | 48, 61, 62, 83, 84 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L309) | 309 |
| [transcribe_backends.py](../transcribe_backends.py#L355) | 355, 356, 391, 520, 524, 528, 529, 564, 611 |
| [worker.py](../worker.py#L345) | 345, 349, 353, 354, 363 |

</details>

<details>
<summary>Database transactions, setup, and durability</summary>

| File | Lines |
| --- | --- |
| [.env.example](../.env.example#L201) | 201 |
| [CLAUDE.md](../CLAUDE.md#L117) | 117, 126, 132 |
| [README.md](../README.md#L17) | 17 |
| [alembic.ini](../alembic.ini#L2) | 2 |
| [app.py](../app.py#L938) | 938, 1595, 3841, 5979, 8405 |
| [caption_controls.py](../caption_controls.py#L90) | 90, 92 |
| [cloud/account.py](../cloud/account.py#L53) | 53, 239, 423 |
| [cloud/api_keys.py](../cloud/api_keys.py#L68) | 68, 103, 147 |
| [cloud/auth.py](../cloud/auth.py#L300) | 300, 359, 378, 401, 451, 474, 543, 602 |
| [cloud/autopilot.py](../cloud/autopilot.py#L492) | 492, 523, 547, 553, 623, 698, 763, 962, 1075 |
| [cloud/billing.py](../cloud/billing.py#L97) | 97, 410, 466, 599, 601, 717 |
| [cloud/cancellation.py](../cloud/cancellation.py#L239) | 239, 284, 333, 366, 405 |
| [cloud/database.py](../cloud/database.py#L17) | 17, 19, 22, 24, 25, 27, 29, 31, 33, 34, 35, 36, 37, 75, 84, 91, 93, 94, 104, 114, 115, 142, 144 |
| [cloud/evidence.py](../cloud/evidence.py#L62) | 62, 99 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L111) | 111 |
| [cloud/marketing.py](../cloud/marketing.py#L84) | 84 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L236) | 236, 361, 412, 449, 488 |
| [cloud/metering.py](../cloud/metering.py#L1) | 1, 3, 12, 14, 101, 162, 823, 894, 904, 984, 994, 1003, 1028, 1059, 1123, 1124 |
| [cloud/models.py](../cloud/models.py#L34) | 34, 66, 67, 150, 183, 232, 360 |
| [cloud/oauth.py](../cloud/oauth.py#L142) | 142 |
| [cloud/onboarding.py](../cloud/onboarding.py#L98) | 98 |
| [cloud/project_deletion.py](../cloud/project_deletion.py#L39) | 39, 40, 42, 63 |
| [cloud/proxy_ledger.py](../cloud/proxy_ledger.py#L99) | 99 |
| [cloud/social_profiles.py](../cloud/social_profiles.py#L92) | 92 |
| [cloud/support_ops.py](../cloud/support_ops.py#L1128) | 1128, 1144, 1146, 1149 |
| [cloud/videos.py](../cloud/videos.py#L174) | 174, 324, 507, 607, 664, 724 |
| [dashboard/seo/data.js](../dashboard/seo/data.js#L369) | 369, 468, 527 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L697) | 697, 1817 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L73) | 73, 331, 341, 346, 354, 378, 428, 858, 867, 1440, 1447, 1459, 1473, 1476, 1477, 1488, 1490 |
| [docs/architecture/billing-and-account.md](../docs/architecture/billing-and-account.md#L27) | 27, 220 |
| [docs/architecture/multiprocess-api.md](../docs/architecture/multiprocess-api.md#L31) | 31, 114 |
| [docs/compliance/retencion.md](../docs/compliance/retencion.md#L9) | 9 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L148) | 148, 150 |
| [learning.py](../learning.py#L150) | 150, 152, 153, 160, 161, 165 |
| [local_endcard_assets.py](../local_endcard_assets.py#L47) | 47 |
| [local_store.py](../local_store.py#L22) | 22, 23, 24, 25, 26, 27, 112, 120, 121, 123, 124, 132, 137 |
| [reframe_v2.py](../reframe_v2.py#L962) | 962 |
| [remote_worker.py](../remote_worker.py#L282) | 282 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L9) | 9 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L114) | 114, 115, 128 |
| [tests/test_autopilot.py](../tests/test_autopilot.py#L97) | 97, 315 |
| [tests/test_billing_webhook_race.py](../tests/test_billing_webhook_race.py#L4) | 4, 11, 57, 142 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L40) | 40 |
| [tests/test_cleanup_live_jobs.py](../tests/test_cleanup_live_jobs.py#L236) | 236 |
| [tests/test_evidence_events.py](../tests/test_evidence_events.py#L39) | 39 |
| [tests/test_free_plan_denied.py](../tests/test_free_plan_denied.py#L129) | 129 |
| [tests/test_library_grace.py](../tests/test_library_grace.py#L137) | 137, 266, 268, 271 |
| [tests/test_live_stream_billing.py](../tests/test_live_stream_billing.py#L114) | 114 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L161) | 161 |
| [tests/test_pinterest_publishing.py](../tests/test_pinterest_publishing.py#L97) | 97 |
| [tests/test_prepared_scenes.py](../tests/test_prepared_scenes.py#L122) | 122 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L121) | 121 |
| [tests/test_project_deletion.py](../tests/test_project_deletion.py#L101) | 101, 103, 119, 132 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L20) | 20, 48, 74, 76, 78, 80, 82 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L213) | 213, 219 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L89) | 89, 106, 108, 125, 126, 145, 195, 207, 229, 243, 259, 269, 295, 299, 309, 523, 570, 617, 640, 747, 773, 786, 788, 799, 827, 838, 852, 869, 885, 896, 942, 975, 1009, 1200, 1202, 1215, 1369, 1371, 1391, 1580, 1604, 1613, 1619, 1663, 1699 |
| [tests/test_signup_email_lock.py](../tests/test_signup_email_lock.py#L10) | 10, 53 |
| [tests/test_social_profile_create.py](../tests/test_social_profile_create.py#L71) | 71 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L246) | 246 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L220) | 220, 223, 241, 264, 357, 398, 425, 647 |
| [tests/test_sweeper_live_jobs.py](../tests/test_sweeper_live_jobs.py#L5) | 5, 6 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L76) | 76 |
| [thumbnail.py](../thumbnail.py#L530) | 530 |

</details>

<details>
<summary>Definitions or exports with one runtime hit</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L5309) | 5309, 5325, 5429, 6175, 6242, 6256, 6272, 6287, 6302, 6349, 6371, 6391, 6446, 6455, 6506, 6536, 6782, 6813, 6891, 6916, 7790, 7919, 7933, 8040, 8061, 8198, 8233, 8288, 8376, 8697, 8991, 9053, 9089, 9295, 9338, 9356, 9392, 9437, 9497, 9507, 9556, 9727, 10100, 10343, 10523, 10838, 10876, 10919, 11288, 11362, 11452, 11577, 11582, 11724, 11730, 12021, 12112, 12227, 12237, 12252, 12296, 12308, 12449, 12458, 12478, 12637, 12901, 12981, 13091, 13128, 13269, 13379, 13420, 13469, 13491, 13601, 13702, 13820, 13885, 14034, 14049 |
| [cloud/api_keys.py](../cloud/api_keys.py#L98) | 98, 139 |
| [cloud/auth.py](../cloud/auth.py#L274) | 274, 398, 465, 520, 530, 591, 629 |
| [cloud/autopilot.py](../cloud/autopilot.py#L912) | 912, 945, 1016, 1048 |
| [cloud/billing.py](../cloud/billing.py#L132) | 132, 164, 269, 293, 353, 388 |
| [cloud/cancellation.py](../cloud/cancellation.py#L220) | 220, 264, 312, 350, 380 |
| [cloud/marketing.py](../cloud/marketing.py#L99) | 99, 104 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L155) | 155, 162, 200, 303 |
| [cloud/oauth.py](../cloud/oauth.py#L68) | 68 |
| [cloud/onboarding.py](../cloud/onboarding.py#L86) | 86 |
| [cloud/support_ops.py](../cloud/support_ops.py#L332) | 332, 378, 502, 1027, 1094 |
| [cloud/videos.py](../cloud/videos.py#L495) | 495 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L250) | 250 |
| [free_tools.py](../free_tools.py#L436) | 436, 889 |
| [mcp_server.py](../mcp_server.py#L876) | 876, 908 |
| [s3_uploader.py](../s3_uploader.py#L87) | 87 |

</details>

<details>
<summary>Deployment trust and traffic settings</summary>

| File | Lines |
| --- | --- |
| [.env.example](../.env.example#L167) | 167, 169, 170, 171, 172, 174, 178, 180, 182 |
| [Dockerfile](../Dockerfile#L174) | 174, 175, 190, 192 |
| [Dockerfile.local-images](../Dockerfile.local-images#L10) | 10 |
| [Dockerfile.marketplace](../Dockerfile.marketplace#L18) | 18 |
| [app.py](../app.py#L2194) | 2194, 6176, 7207 |
| [cloud/auth.py](../cloud/auth.py#L292) | 292 |
| [cloud/evidence.py](../cloud/evidence.py#L41) | 41 |
| [docker-compose.cloud.yml](../docker-compose.cloud.yml#L18) | 18 |
| [docker-compose.worker.yml](../docker-compose.worker.yml#L56) | 56 |
| [docs/architecture/jobs-and-deploys.md](../docs/architecture/jobs-and-deploys.md#L512) | 512 |
| [docs/architecture/multiprocess-api.md](../docs/architecture/multiprocess-api.md#L90) | 90 |
| [free_tools.py](../free_tools.py#L102) | 102 |
| [front_proxy.py](../front_proxy.py#L139) | 139, 145, 146 |
| [rate_limit.py](../rate_limit.py#L17) | 17, 18, 19, 71, 78, 79, 83 |
| [serve.py](../serve.py#L50) | 50, 78, 82, 83 |
| [tests/conftest.py](../tests/conftest.py#L14) | 14 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L201) | 201, 202, 203, 210, 214 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L204) | 204 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L346) | 346, 352, 361, 363, 364 |

</details>

<details>
<summary>Detached tasks, threads, or interval timers</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L354) | 354, 2615, 3148, 3704, 3906, 3984, 4085, 4142, 4231, 4515, 4866, 4870, 4893, 4916, 5819, 5983, 6366, 12386, 12732, 13264, 14028, 14143 |
| [cloud/analytics.py](../cloud/analytics.py#L93) | 93 |
| [cloud/autopilot.py](../cloud/autopilot.py#L746) | 746, 809 |
| [cloud/billing.py](../cloud/billing.py#L676) | 676, 772 |
| [cloud/digest.py](../cloud/digest.py#L182) | 182 |
| [cloud/evidence.py](../cloud/evidence.py#L81) | 81 |
| [cloud/geoip.py](../cloud/geoip.py#L263) | 263 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L294) | 294 |
| [cloud/log_archive.py](../cloud/log_archive.py#L355) | 355 |
| [cloud/metering.py](../cloud/metering.py#L1186) | 1186 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L765) | 765 |
| [cloud/support_ops.py](../cloud/support_ops.py#L692) | 692 |
| [cloud/usage_events.py](../cloud/usage_events.py#L129) | 129 |
| [cloud/videos.py](../cloud/videos.py#L763) | 763 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L47) | 47 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L154) | 154 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L920) | 920 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L275) | 275 |
| [dashboard/src/components/LocalGenerationTab.jsx](../dashboard/src/components/LocalGenerationTab.jsx#L37) | 37 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L164) | 164 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L83) | 83 |
| [learning.py](../learning.py#L82) | 82 |
| [local_image_service.py](../local_image_service.py#L77) | 77 |
| [main.py](../main.py#L875) | 875, 1700, 3875 |
| [range_media.py](../range_media.py#L90) | 90 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L52) | 52 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L87) | 87, 190 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L166) | 166 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L42) | 42, 45 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L290) | 290, 311 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L475) | 475 |
| [tests/test_openpanel_revenue.py](../tests/test_openpanel_revenue.py#L22) | 22 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L289) | 289 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L274) | 274, 278, 305 |
| [tests/test_queue_loop_blocking.py](../tests/test_queue_loop_blocking.py#L112) | 112 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L562) | 562, 917 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L153) | 153, 338 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L579) | 579, 649, 1095, 1407, 1521, 1806 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L234) | 234, 256 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L131) | 131 |
| [tests/test_ssrf_connect_guard.py](../tests/test_ssrf_connect_guard.py#L45) | 45, 96 |
| [tests/test_sweeper_live_jobs.py](../tests/test_sweeper_live_jobs.py#L212) | 212 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L460) | 460 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L109) | 109 |
| [worker.py](../worker.py#L507) | 507, 528, 620 |

</details>

<details>
<summary>Explicit suppression and ignored failures</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L559) | 559, 3329, 4586, 5130, 5411, 5826, 5831, 6135, 6637, 8337, 8525, 8544, 8548, 8557, 9331, 9385, 9425, 9469, 11434, 11436, 11545 |
| [dashboard/src/components/GeneratedAutomationPanel.jsx](../dashboard/src/components/GeneratedAutomationPanel.jsx#L220) | 220 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L101) | 101 |
| [gpu_burn.py](../gpu_burn.py#L202) | 202 |
| [gpu_render.py](../gpu_render.py#L444) | 444 |
| [main.py](../main.py#L1271) | 1271, 1279, 1380, 2741, 3614, 3948, 3962, 4244, 4563 |
| [media_library_routes.py](../media_library_routes.py#L41) | 41 |
| [recut.py](../recut.py#L442) | 442 |
| [reframe_v2.py](../reframe_v2.py#L1200) | 1200 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L40) | 40 |
| [sfx.py](../sfx.py#L97) | 97 |
| [source_cache.py](../source_cache.py#L179) | 179, 187, 218, 253, 299, 306, 308, 332, 500, 574, 579, 584, 616 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L85) | 85 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L497) | 497 |
| [transcribe_backends.py](../transcribe_backends.py#L757) | 757 |
| [worker.py](../worker.py#L588) | 588 |

</details>

<details>
<summary>Filesystem durability and retention</summary>

| File | Lines |
| --- | --- |
| [analysis_checkpoint.py](../analysis_checkpoint.py#L7) | 7, 66 |
| [app.py](../app.py#L62) | 62, 160, 552, 559, 924, 1255, 1393, 1415, 1558, 1756, 1837, 1869, 2109, 2362, 2631, 2757, 3303, 3504, 3880, 3942, 4586, 4635, 4829, 4830, 5223, 5302, 5413, 5611, 5728, 5749, 6324, 6575, 6637, 7354, 7668, 7684, 7912, 7955, 8027, 8112, 8308, 8525, 8544, 8548, 8557, 8577, 8578, 8600, 8602, 8875, 9318, 9330, 9371, 9375, 9384, 9413, 9424, 9456, 9468, 9531, 9534, 9606, 9769, 9990, 10120, 10146, 10266, 10627, 10686, 10747, 10770, 10777, 10887, 10896, 10904, 10908, 11128, 11131, 11267, 11316, 11337, 11432, 11541, 11637, 11693, 11738, 11942, 12331, 13513, 13583, 13584, 13585, 13944, 14078, 14079, 14107 |
| [broll.py](../broll.py#L13) | 13, 93, 95, 97, 99, 105, 233, 237 |
| [candidate_review.py](../candidate_review.py#L7) | 7, 52 |
| [chat_recorder.py](../chat_recorder.py#L61) | 61, 152, 209 |
| [clean_twin.py](../clean_twin.py#L65) | 65, 144, 157 |
| [cloud/account.py](../cloud/account.py#L356) | 356 |
| [cloud/alerts.py](../cloud/alerts.py#L156) | 156, 172, 243 |
| [cloud/autopilot.py](../cloud/autopilot.py#L118) | 118, 120, 123, 188, 370 |
| [cloud/digest.py](../cloud/digest.py#L157) | 157 |
| [cloud/email_policy.py](../cloud/email_policy.py#L64) | 64 |
| [cloud/geoip.py](../cloud/geoip.py#L20) | 20, 203, 206, 211 |
| [cloud/log_archive.py](../cloud/log_archive.py#L98) | 98 |
| [cloud/metering.py](../cloud/metering.py#L951) | 951 |
| [cloud/oauth.py](../cloud/oauth.py#L59) | 59, 63 |
| [cloud/proxy_ledger.py](../cloud/proxy_ledger.py#L82) | 82, 152 |
| [cloud/queue_mode.py](../cloud/queue_mode.py#L424) | 424 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L513) | 513, 599 |
| [cloud/source_archive.py](../cloud/source_archive.py#L261) | 261 |
| [cloud/static_proxy_budget.py](../cloud/static_proxy_budget.py#L64) | 64, 66, 102 |
| [cloud/support_ops.py](../cloud/support_ops.py#L169) | 169, 195, 206, 257, 496 |
| [cloud/videos.py](../cloud/videos.py#L553) | 553 |
| [cue_effects.py](../cue_effects.py#L229) | 229, 233, 234 |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/seo/clip-tools.js](../dashboard/seo/clip-tools.js#L1010) | 1010 |
| [dashboard/seo/components.js](../dashboard/seo/components.js#L19) | 19 |
| [dashboard/seo/data.js](../dashboard/seo/data.js#L526) | 526, 857 |
| [dashboard/seo/guide-pages.js](../dashboard/seo/guide-pages.js#L92) | 92 |
| [dashboard/seo/nav.js](../dashboard/seo/nav.js#L107) | 107, 108, 109, 110 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L413) | 413 |
| [dashboard/seo/product-pages.js](../dashboard/seo/product-pages.js#L396) | 396 |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L20) | 20, 21, 22, 23 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L284) | 284, 370 |
| [dashboard/src/components/CampaignChecklist.jsx](../dashboard/src/components/CampaignChecklist.jsx#L18) | 18 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L852) | 852, 856, 909, 1348, 1353 |
| [dashboard/src/components/InvoicesCard.jsx](../dashboard/src/components/InvoicesCard.jsx#L70) | 70 |
| [dashboard/src/components/LocalAutomationForm.jsx](../dashboard/src/components/LocalAutomationForm.jsx#L221) | 221 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L17) | 17, 18, 34, 37, 38 |
| [dashboard/src/components/OAuthConsent.jsx](../dashboard/src/components/OAuthConsent.jsx#L20) | 20 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L57) | 57, 124, 125, 129 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L1326) | 1326 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L23) | 23 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L10) | 10, 74 |
| [dashboard/tools/metadata.js](../dashboard/tools/metadata.js#L22) | 22 |
| [dashboard/tools/paste-link.js](../dashboard/tools/paste-link.js#L52) | 52 |
| [dashboard/tools/transcript.js](../dashboard/tools/transcript.js#L50) | 50 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L186) | 186 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L156) | 156, 157, 158, 159, 160, 161, 162, 243, 246, 247, 273, 300, 320 |
| [docs/architecture/jobs-and-deploys.md](../docs/architecture/jobs-and-deploys.md#L107) | 107, 392 |
| [docs/architecture/layouts-and-reframing.md](../docs/architecture/layouts-and-reframing.md#L261) | 261 |
| [docs/architecture/proxy-routing.md](../docs/architecture/proxy-routing.md#L277) | 277 |
| [docs/creator-workflow-audit.md](../docs/creator-workflow-audit.md#L101) | 101 |
| [docs/ssemble-pr-description.md](../docs/ssemble-pr-description.md#L69) | 69, 109 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L174) | 174, 219 |
| [editor.py](../editor.py#L413) | 413 |
| [endcard.py](../endcard.py#L16) | 16, 107, 109, 111, 113, 121, 237, 269 |
| [examples/n8n/README.md](../examples/n8n/README.md#L63) | 63 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L134) | 134, 200, 382, 532 |
| [frame_sampler.py](../frame_sampler.py#L124) | 124 |
| [free_tools.py](../free_tools.py#L247) | 247, 346, 541, 543, 830, 905 |
| [gemini_worker.py](../gemini_worker.py#L120) | 120, 123, 124, 292, 304, 473 |
| [gpu_burn.py](../gpu_burn.py#L152) | 152 |
| [gpu_decode.py](../gpu_decode.py#L137) | 137, 234 |
| [gpu_render.py](../gpu_render.py#L107) | 107, 419, 445 |
| [hooks.py](../hooks.py#L577) | 577, 824, 859, 865 |
| [hype_judge.py](../hype_judge.py#L37) | 37, 192, 330 |
| [jsonfile.py](../jsonfile.py#L9) | 9, 18, 25, 31, 39 |
| [learning.py](../learning.py#L36) | 36, 40, 322 |
| [light_source.py](../light_source.py#L286) | 286, 359 |
| [livestream.py](../livestream.py#L15) | 15, 424, 518, 536, 538, 634, 690 |
| [local_automation.py](../local_automation.py#L36) | 36, 220 |
| [local_campaign_provider.py](../local_campaign_provider.py#L70) | 70, 72, 174 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L37) | 37 |
| [local_endcard_assets.py](../local_endcard_assets.py#L13) | 13, 61, 62, 64, 67, 102, 136, 137 |
| [local_generation.py](../local_generation.py#L16) | 16, 249, 319, 322, 325, 333 |
| [local_projects.py](../local_projects.py#L13) | 13, 181 |
| [local_settings.py](../local_settings.py#L67) | 67, 118 |
| [main.py](../main.py#L51) | 51, 697, 785, 1036, 1317, 1737, 2286, 2489, 2801, 2940, 3614, 3718, 4296, 4301, 4554 |
| [mcp_ui.py](../mcp_ui.py#L249) | 249, 250 |
| [media_auth.py](../media_auth.py#L66) | 66, 70, 100 |
| [media_library.py](../media_library.py#L233) | 233, 240, 262, 280, 288 |
| [media_library_routes.py](../media_library_routes.py#L13) | 13, 28, 39, 120 |
| [music.py](../music.py#L11) | 11, 59, 60, 62, 64, 70, 101, 103 |
| [pro_mode.py](../pro_mode.py#L654) | 654, 866, 975, 982 |
| [project_files.py](../project_files.py#L56) | 56, 58, 63 |
| [range_media.py](../range_media.py#L213) | 213, 219, 222, 243, 244, 247 |
| [recut.py](../recut.py#L365) | 365 |
| [reframe_v2.py](../reframe_v2.py#L614) | 614, 673, 723, 1200 |
| [remote_worker.py](../remote_worker.py#L33) | 33, 239, 297, 378, 384, 449, 461, 562, 571, 734, 735, 917 |
| [render-service/src/render-worker.ts](../render-service/src/render-worker.ts#L85) | 85 |
| [s3_uploader.py](../s3_uploader.py#L148) | 148 |
| [saasshorts.py](../saasshorts.py#L63) | 63, 780, 910, 988, 1149, 1174 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L43) | 43, 54, 56, 59 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L24) | 24, 37, 40 |
| [serve.py](../serve.py#L62) | 62, 72 |
| [sfx.py](../sfx.py#L95) | 95 |
| [social_metrics.py](../social_metrics.py#L38) | 38, 41 |
| [source_cache.py](../source_cache.py#L152) | 152, 173, 177, 328, 331 |
| [sports_framing.py](../sports_framing.py#L60) | 60 |
| [stock_media.py](../stock_media.py#L145) | 145 |
| [subtitles.py](../subtitles.py#L74) | 74, 87, 526, 527, 991 |
| [tests/conftest.py](../tests/conftest.py#L25) | 25 |
| [tests/test_account_exit.py](../tests/test_account_exit.py#L36) | 36, 114 |
| [tests/test_age_gate.py](../tests/test_age_gate.py#L18) | 18, 127 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L164) | 164 |
| [tests/test_clean_twin.py](../tests/test_clean_twin.py#L128) | 128 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L319) | 319 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L280) | 280 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L85) | 85 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L73) | 73 |
| [tests/test_edit_builder.py](../tests/test_edit_builder.py#L89) | 89 |
| [tests/test_fdlimit.py](../tests/test_fdlimit.py#L86) | 86 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L147) | 147, 159 |
| [tests/test_hook_layers.py](../tests/test_hook_layers.py#L134) | 134 |
| [tests/test_job_files_are_data.py](../tests/test_job_files_are_data.py#L4) | 4 |
| [tests/test_jsonfile.py](../tests/test_jsonfile.py#L1) | 1, 13, 22, 42, 53, 68, 76, 80 |
| [tests/test_legacy_protobuf_patch.py](../tests/test_legacy_protobuf_patch.py#L24) | 24 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L363) | 363 |
| [tests/test_local_campaign_provider.py](../tests/test_local_campaign_provider.py#L63) | 63 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L98) | 98, 105 |
| [tests/test_media_access.py](../tests/test_media_access.py#L86) | 86, 120 |
| [tests/test_media_redirect.py](../tests/test_media_redirect.py#L128) | 128, 210 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L89) | 89, 497 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L310) | 310 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L104) | 104 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L127) | 127, 521, 530 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L68) | 68, 165 |
| [tests/test_refused_exit.py](../tests/test_refused_exit.py#L68) | 68 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1113) | 1113, 1340, 1543, 1824 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L382) | 382 |
| [tests/test_reuse_extraction.py](../tests/test_reuse_extraction.py#L229) | 229 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L573) | 573 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L77) | 77, 83, 208 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L201) | 201 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L365) | 365 |
| [transcribe_backends.py](../transcribe_backends.py#L348) | 348, 757, 872, 880 |
| [twitch_signals.py](../twitch_signals.py#L209) | 209 |
| [video_looks.py](../video_looks.py#L40) | 40, 41, 56, 58 |
| [viral_edit.py](../viral_edit.py#L170) | 170, 319, 533, 572 |
| [worker.py](../worker.py#L122) | 122, 354, 390, 417, 418, 495, 588 |
| [yt_account.py](../yt_account.py#L201) | 201, 514 |

</details>

<details>
<summary>HTTP sends, status checks, and JSON reads</summary>

| File | Lines |
| --- | --- |
| [CLAUDE.md](../CLAUDE.md#L102) | 102 |
| [app.py](../app.py#L282) | 282, 289, 312, 329, 371, 416, 510, 512, 522, 653, 675, 783, 785, 788, 1006, 1025, 1723, 1735, 1742, 1753, 3615, 4484, 4487, 4958, 4962, 5020, 5099, 5118, 5209, 5316, 5319, 5334, 6184, 6195, 6199, 6210, 6214, 6228, 6233, 6281, 6296, 6308, 6355, 6359, 6397, 6466, 6468, 6501, 6514, 6515, 6521, 6595, 6598, 6671, 6735, 6737, 6749, 6788, 6797, 6801, 6807, 6817, 6846, 6848, 6894, 6900, 6907, 6961, 7021, 7024, 7026, 7069, 7075, 7078, 7095, 7099, 7106, 7108, 7112, 7114, 7119, 7121, 7123, 7130, 7132, 7138, 7147, 7149, 7152, 7159, 7169, 7173, 7181, 7191, 7194, 7197, 7241, 7373, 7792, 7800, 7918, 7921, 7924, 7927, 7932, 7935, 7937, 7943, 7948, 7968, 7972, 7974, 7980, 7984, 7993, 7998, 8002, 8042, 8045, 8050, 8053, 8056, 8067, 8070, 8077, 8083, 8090, 8103, 8118, 8160, 8206, 8223, 8226, 8248, 8273, 8276, 8283, 8299, 8323, 8347, 8355, 8382, 8388, 8394, 8397, 8402, 8415, 8452, 8476, 8520, 8549, 8569, 8664, 8712, 8723, 8727, 8752, 8893, 8905, 8951, 8958, 8965, 8971, 9068, 9095, 9099, 9102, 9107, 9120, 9124, 9131, 9152, 9196, 9212, 9269, 9273, 9276, 9281, 9284, 9294, 9298, 9300, 9304, 9312, 9316, 9333, 9341, 9348, 9355, 9359, 9363, 9369, 9387, 9391, 9395, 9399, 9407, 9411, 9427, 9436, 9442, 9450, 9454, 9471, 9485, 9491, 9502, 9517, 9528, 9542, 9551, 9562, 9569, 9575, 9741, 9758, 9764, 9786, 9789, 9814, 9828, 9838, 9879, 10034, 10103, 10107, 10114, 10132, 10137, 10144, 10160, 10180, 10211, 10214, 10217, 10227, 10281, 10327, 10355, 10365, 10371, 10375, 10389, 10503, 10534, 10557, 10572, 10578, 10583, 10592, 10719, 10773, 10774, 10823, 10825, 10828, 10831, 10837, 10842, 10895, 10931, 10936, 10950, 10955, 11020, 11034, 11043, 11050, 11065, 11072, 11076, 11101, 11107, 11113, 11139, 11213, 11230, 11238, 11293, 11306, 11311, 11324, 11456, 11471, 11476, 11482, 11486, 11494, 11498, 11510, 11530, 11552, 11589, 11597, 11606, 11620, 11627, 11646, 11668, 11711, 11715, 11719, 11778, 11818, 11846, 11871, 11877, 11883, 11886, 11890, 11911, 11919, 11948, 11991, 11993, 11995, 12017, 12042, 12044, 12045, 12101, 12103, 12104, 12105, 12106, 12120, 12132, 12134, 12136, 12177, 12197, 12209, 12221, 12222, 12223, 12232, 12299, 12340, 12405, 12407, 12418, 12445, 12467, 12468, 12484, 12493, 12494, 12495, 12496, 12516, 12530, 12547, 12548, 12610, 12619, 12646, 12773, 12777, 12784, 12848, 12859, 12882, 12931, 12934, 12941, 12977, 13007, 13072, 13087, 13096, 13139, 13146, 13164, 13180, 13185, 13193, 13211, 13213, 13251, 13252, 13255, 13273, 13320, 13323, 13369, 13385, 13392, 13396, 13416, 13429, 13465, 13476, 13495, 13499, 13507, 13517, 13550, 13551, 13553, 13559, 13709, 13828, 13854, 13897, 13899, 14037, 14087, 14088, 14089 |
| [cloud/account.py](../cloud/account.py#L133) | 133, 216, 217, 279, 305, 324, 333, 349, 372 |
| [cloud/alerts.py](../cloud/alerts.py#L196) | 196, 571, 572 |
| [cloud/api_keys.py](../cloud/api_keys.py#L88) | 88, 110, 145, 152 |
| [cloud/auth.py](../cloud/auth.py#L200) | 200, 236, 243, 258, 284, 309, 311, 335, 337, 407, 423, 469, 487, 541, 548, 550 |
| [cloud/autopilot.py](../cloud/autopilot.py#L202) | 202, 211, 217, 219, 221, 226, 228, 230, 335, 338, 344, 380, 383, 411, 430, 459, 460, 588, 591, 950, 959, 992, 1002, 1005, 1054, 1060, 1063, 1068, 1071, 1083, 1085 |
| [cloud/billing.py](../cloud/billing.py#L169) | 169, 177, 181, 186, 282, 288, 324, 326, 327, 328, 359, 370, 393, 397 |
| [cloud/cancellation.py](../cloud/cancellation.py#L186) | 186, 188, 223, 227, 233, 267, 271, 278, 322, 328, 357, 362, 383, 395 |
| [cloud/geoip.py](../cloud/geoip.py#L168) | 168, 200, 203 |
| [cloud/marketing.py](../cloud/marketing.py#L68) | 68 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L147) | 147, 173, 199, 247, 278, 281, 298, 299, 307 |
| [cloud/oauth.py](../cloud/oauth.py#L70) | 70, 98 |
| [cloud/onboarding.py](../cloud/onboarding.py#L59) | 59, 61, 63, 65 |
| [cloud/project_deletion.py](../cloud/project_deletion.py#L30) | 30, 49 |
| [cloud/social_profiles.py](../cloud/social_profiles.py#L57) | 57, 63, 64, 70, 74, 132, 133, 154, 155, 172 |
| [cloud/source_archive.py](../cloud/source_archive.py#L245) | 245 |
| [cloud/storage.py](../cloud/storage.py#L149) | 149 |
| [cloud/support_ops.py](../cloud/support_ops.py#L109) | 109, 122, 124, 140, 222, 223, 337, 389, 508, 510, 515, 1044, 1046, 1054, 1057, 1066, 1069, 1080, 1084, 1098, 1102, 1105, 1109, 1114, 1121, 1136 |
| [cloud/videos.py](../cloud/videos.py#L503) | 503, 504, 512 |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L292) | 292, 293, 294, 489, 517, 697, 698, 699, 729, 759, 770, 788, 789, 927, 1088, 1091, 1092, 1281, 1312, 1425, 1427, 1428, 1502, 1518, 1540 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L82) | 82, 93, 99, 109, 119, 133 |
| [dashboard/src/components/ApiKeysCard.jsx](../dashboard/src/components/ApiKeysCard.jsx#L16) | 16, 23, 38 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L117) | 117, 121, 162, 180, 206 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L35) | 35, 58 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L65) | 65, 78, 110, 130, 155 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L81) | 81 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L224) | 224, 929, 948, 950, 953, 989, 990, 991 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L54) | 54, 107 |
| [dashboard/src/components/CueEffectsEditor.jsx](../dashboard/src/components/CueEffectsEditor.jsx#L82) | 82 |
| [dashboard/src/components/DeleteAccountCard.jsx](../dashboard/src/components/DeleteAccountCard.jsx#L48) | 48 |
| [dashboard/src/components/DeleteProjectDialog.jsx](../dashboard/src/components/DeleteProjectDialog.jsx#L17) | 17 |
| [dashboard/src/components/EndCardEditor.jsx](../dashboard/src/components/EndCardEditor.jsx#L35) | 35 |
| [dashboard/src/components/GeneratedAutomationPanel.jsx](../dashboard/src/components/GeneratedAutomationPanel.jsx#L14) | 14, 120, 266 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L19) | 19, 39, 44, 60 |
| [dashboard/src/components/GenerationHookEditor.jsx](../dashboard/src/components/GenerationHookEditor.jsx#L15) | 15 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L31) | 31 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L123) | 123 |
| [dashboard/src/components/InvoicesCard.jsx](../dashboard/src/components/InvoicesCard.jsx#L36) | 36 |
| [dashboard/src/components/LocalGenerationTab.jsx](../dashboard/src/components/LocalGenerationTab.jsx#L13) | 13 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L192) | 192, 211 |
| [dashboard/src/components/LocalProviderSetup.jsx](../dashboard/src/components/LocalProviderSetup.jsx#L27) | 27 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L14) | 14, 32 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L110) | 110 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L192) | 192, 193, 224 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L16) | 16, 29 |
| [dashboard/src/components/MusicEditor.jsx](../dashboard/src/components/MusicEditor.jsx#L26) | 26, 75 |
| [dashboard/src/components/OAuthConsent.jsx](../dashboard/src/components/OAuthConsent.jsx#L39) | 39, 40, 55, 66 |
| [dashboard/src/components/OnboardingSurvey.jsx](../dashboard/src/components/OnboardingSurvey.jsx#L71) | 71 |
| [dashboard/src/components/PinterestBoardSelect.jsx](../dashboard/src/components/PinterestBoardSelect.jsx#L18) | 18 |
| [dashboard/src/components/PlanChoiceModal.jsx](../dashboard/src/components/PlanChoiceModal.jsx#L24) | 24, 47 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L46) | 46, 75 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L31) | 31, 32 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L45) | 45, 132 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L33) | 33, 35, 178, 308, 318, 320, 323, 376, 377, 486, 500, 508, 542, 549, 550, 580, 596, 597, 625, 683, 694, 706, 782, 800, 806, 813 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L126) | 126, 127, 166, 175, 176, 199, 202, 203, 222, 238, 240, 244, 301, 344, 375, 392, 394, 398, 1037, 1042, 1043, 1046, 1048, 1463, 1468, 1469 |
| [dashboard/src/components/ScheduleWeekModal.jsx](../dashboard/src/components/ScheduleWeekModal.jsx#L146) | 146, 152 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L62) | 62, 112, 123, 130 |
| [dashboard/src/components/SocialAnalyticsCard.jsx](../dashboard/src/components/SocialAnalyticsCard.jsx#L44) | 44 |
| [dashboard/src/components/SourceCost.jsx](../dashboard/src/components/SourceCost.jsx#L51) | 51 |
| [dashboard/src/components/SourceCredit.jsx](../dashboard/src/components/SourceCredit.jsx#L14) | 14, 34 |
| [dashboard/src/components/StockVideoSearch.jsx](../dashboard/src/components/StockVideoSearch.jsx#L17) | 17, 26 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L249) | 249, 269, 287, 288 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L160) | 160, 165, 166, 194, 200, 202, 236, 259, 268, 269, 309, 315, 316, 320, 345, 360, 385, 394, 399, 437, 448 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L105) | 105, 146 |
| [dashboard/src/components/TrialUpgradeModal.jsx](../dashboard/src/components/TrialUpgradeModal.jsx#L18) | 18, 33 |
| [dashboard/src/components/UGCGallery.jsx](../dashboard/src/components/UGCGallery.jsx#L24) | 24 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L48) | 48 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L47) | 47, 86, 99, 149, 161, 167, 169, 177, 182, 183, 190, 195, 196 |
| [dashboard/src/lib/api.js](../dashboard/src/lib/api.js#L40) | 40, 45, 50, 71, 72, 73, 83 |
| [dashboard/src/lib/attribution.js](../dashboard/src/lib/attribution.js#L75) | 75 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L54) | 54 |
| [dashboard/src/lib/creatorMarketplace.js](../dashboard/src/lib/creatorMarketplace.js#L7) | 7, 11, 12 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L40) | 40, 45, 46, 47 |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L74) | 74, 90 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L81) | 81 |
| [dashboard/tools/metadata.js](../dashboard/tools/metadata.js#L78) | 78, 83, 89 |
| [dashboard/tools/transcript.js](../dashboard/tools/transcript.js#L114) | 114, 115, 122 |
| [docs/architecture/proxy-routing.md](../docs/architecture/proxy-routing.md#L228) | 228, 273 |
| [docs/architecture/remote-worker.md](../docs/architecture/remote-worker.md#L77) | 77 |
| [file_hosts.py](../file_hosts.py#L40) | 40, 44 |
| [free_tools.py](../free_tools.py#L110) | 110, 114, 439, 447, 455, 463, 702, 712, 720, 725, 892, 895, 902, 917 |
| [front_proxy.py](../front_proxy.py#L180) | 180 |
| [hype_judge.py](../hype_judge.py#L224) | 224, 242, 287 |
| [livestream.py](../livestream.py#L158) | 158 |
| [llm_backend.py](../llm_backend.py#L95) | 95, 133, 135, 136 |
| [local_automation.py](../local_automation.py#L201) | 201, 625 |
| [local_campaign_provider.py](../local_campaign_provider.py#L111) | 111, 112, 113, 115, 116, 118, 121 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L650) | 650, 755 |
| [local_generation.py](../local_generation.py#L160) | 160 |
| [local_marketplace.py](../local_marketplace.py#L179) | 179 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L103) | 103, 105 |
| [local_public_boundary.py](../local_public_boundary.py#L47) | 47, 50 |
| [main.py](../main.py#L692) | 692, 1137, 1141, 1665, 3086, 3387, 3813 |
| [marketplace_public_service.py](../marketplace_public_service.py#L23) | 23, 27, 33, 34, 39, 43, 44, 50, 65, 82, 92 |
| [mcp_server.py](../mcp_server.py#L490) | 490, 493, 524, 526, 538, 540, 545, 547, 556, 558, 565, 567, 652, 656, 658, 674, 676, 697, 699, 709, 711, 717, 719, 731, 733, 887, 893, 896, 903, 910 |
| [media_library_routes.py](../media_library_routes.py#L43) | 43, 59, 63, 67, 73, 84, 90, 99, 103, 106, 111, 118 |
| [range_media.py](../range_media.py#L225) | 225 |
| [rate_limit.py](../rate_limit.py#L94) | 94, 97 |
| [restoring_static.py](../restoring_static.py#L75) | 75, 87, 92, 107, 109, 112 |
| [saasshorts.py](../saasshorts.py#L183) | 183, 247, 601, 603, 606, 631, 643, 682, 683, 698, 817, 818, 834, 836 |
| [social_platforms.py](../social_platforms.py#L120) | 120, 122, 133, 135, 137, 138 |
| [source_cache.py](../source_cache.py#L11) | 11, 237, 631, 660 |
| [stock_media.py](../stock_media.py#L38) | 38, 40, 42, 45, 125, 156, 158 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L124) | 124, 129, 132, 137, 149, 164 |
| [tests/test_agent_uploads.py](../tests/test_agent_uploads.py#L30) | 30, 72, 74, 103, 116, 136, 145, 160, 175, 194, 195, 218, 234 |
| [tests/test_alerts_redaction.py](../tests/test_alerts_redaction.py#L36) | 36 |
| [tests/test_api_cpu_caches.py](../tests/test_api_cpu_caches.py#L143) | 143 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L110) | 110 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L99) | 99, 114, 115, 121, 129, 130, 139, 146, 222, 253, 255, 258, 259, 269, 272, 283, 301, 314 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L132) | 132, 210, 213 |
| [tests/test_autopilot.py](../tests/test_autopilot.py#L397) | 397 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L121) | 121, 122, 128, 129, 132, 135, 137, 138, 140 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L128) | 128, 135, 142, 149, 187, 253, 262, 282, 323 |
| [tests/test_candidate_review.py](../tests/test_candidate_review.py#L88) | 88, 95, 96, 97 |
| [tests/test_caption_bumpers.py](../tests/test_caption_bumpers.py#L25) | 25, 28, 29 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L91) | 91, 93, 98, 99, 107, 108, 129, 133, 135, 143, 144 |
| [tests/test_caption_export.py](../tests/test_caption_export.py#L37) | 37, 56, 57, 79, 93, 101, 102, 103 |
| [tests/test_caption_presets.py](../tests/test_caption_presets.py#L29) | 29, 72 |
| [tests/test_caption_translation.py](../tests/test_caption_translation.py#L61) | 61, 70 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L103) | 103, 108, 109, 129, 131, 132, 133, 142, 153, 161, 170, 175, 180, 220, 221, 249, 256, 257, 258, 273, 276, 283, 284, 289, 305, 306, 322, 361, 362, 369, 370, 378, 386, 392, 393, 402 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L93) | 93, 97, 98, 106 |
| [tests/test_connect_requires_plan.py](../tests/test_connect_requires_plan.py#L31) | 31, 56 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L139) | 139, 140, 141, 145, 146, 153, 157, 159, 160 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L218) | 218, 225, 229, 244, 245, 254, 265, 266, 272 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L76) | 76, 92 |
| [tests/test_edit_endpoint.py](../tests/test_edit_endpoint.py#L82) | 82, 83, 94, 95, 105, 108, 114, 115, 127, 138, 139 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L50) | 50, 52, 53 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L125) | 125, 126, 128, 129, 135, 140, 143, 145, 147, 148, 172, 177, 180, 182 |
| [tests/test_endcard.py](../tests/test_endcard.py#L144) | 144, 145, 148, 149, 153, 154 |
| [tests/test_filename_limits.py](../tests/test_filename_limits.py#L59) | 59 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L142) | 142, 163, 164, 167, 174, 175, 178, 371, 376, 377 |
| [tests/test_gemini_retry.py](../tests/test_gemini_retry.py#L158) | 158 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L42) | 42, 43, 50, 52, 56, 58, 59, 60, 66, 68, 107, 108, 124, 125, 127, 137, 148 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L51) | 51, 52 |
| [tests/test_hook_designs.py](../tests/test_hook_designs.py#L56) | 56, 59, 74 |
| [tests/test_id_path_guards.py](../tests/test_id_path_guards.py#L102) | 102, 103, 111, 112, 121, 151, 157, 168, 186, 193, 205, 206, 207 |
| [tests/test_jobs_concurrent_purge.py](../tests/test_jobs_concurrent_purge.py#L59) | 59 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L46) | 46, 340 |
| [tests/test_list_jobs.py](../tests/test_list_jobs.py#L21) | 21, 32, 45, 58 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L78) | 78, 79, 82, 83, 86, 172, 177, 179, 180 |
| [tests/test_local_campaign_provider.py](../tests/test_local_campaign_provider.py#L79) | 79 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L136) | 136, 216, 439, 441, 444, 446, 447, 449, 453, 454, 467, 472, 473, 474, 480, 481, 495, 503, 505, 507, 509, 510, 521, 524, 526, 527 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L29) | 29, 41, 64, 79, 91, 102 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L55) | 55, 57, 59 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L185) | 185, 215, 216, 217, 232, 251, 277, 279 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L30) | 30, 36, 48, 65, 76, 165, 166, 168, 171, 203, 205, 208, 241, 245, 246, 250, 251, 252, 253, 254, 255, 257, 258, 259, 281 |
| [tests/test_login_code_and_actors.py](../tests/test_login_code_and_actors.py#L46) | 46 |
| [tests/test_mcp_endpoint.py](../tests/test_mcp_endpoint.py#L35) | 35, 36, 40, 44, 51, 64, 75, 82, 88, 96, 108, 112, 122, 123, 148, 149 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L67) | 67, 69, 75, 78, 84, 87, 89, 93, 118, 119, 122, 125, 129, 138, 197, 205, 215, 225, 226, 235, 236, 241, 249, 255 |
| [tests/test_media_access.py](../tests/test_media_access.py#L75) | 75, 76, 79, 82, 87, 92, 96, 100, 105, 111, 114, 117, 123, 126, 133, 139, 145, 158, 208, 209, 226 |
| [tests/test_media_library.py](../tests/test_media_library.py#L54) | 54, 60, 61, 63, 64, 65, 73, 74, 80, 81, 91, 94, 97, 98, 99 |
| [tests/test_media_path_guard.py](../tests/test_media_path_guard.py#L78) | 78, 79, 80 |
| [tests/test_media_redirect.py](../tests/test_media_redirect.py#L109) | 109, 119, 124, 130, 139, 144, 147, 152, 157, 161, 166, 172, 176, 178, 182, 187, 193, 215, 220, 227, 234, 238, 246, 247, 252, 255, 258, 263, 268, 269, 270 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L55) | 55, 141, 143, 146, 170, 172, 184, 185, 225, 257, 259, 334, 342, 350 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L254) | 254, 347, 395 |
| [tests/test_oauth_scopes.py](../tests/test_oauth_scopes.py#L113) | 113 |
| [tests/test_onboarding_survey.py](../tests/test_onboarding_survey.py#L44) | 44 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L165) | 165, 166, 173, 186, 187, 193, 201, 202, 209, 215, 216, 218, 243, 244 |
| [tests/test_payment_required.py](../tests/test_payment_required.py#L24) | 24 |
| [tests/test_pinterest_publishing.py](../tests/test_pinterest_publishing.py#L72) | 72, 74, 75, 78, 79, 137 |
| [tests/test_process_handover.py](../tests/test_process_handover.py#L76) | 76, 77, 126, 132, 137, 173 |
| [tests/test_project_deletion.py](../tests/test_project_deletion.py#L55) | 55, 56, 57, 58, 59, 76, 79, 126, 128, 129, 163, 176 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L77) | 77 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L270) | 270 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L105) | 105, 106, 112, 113, 119, 120, 124, 125, 134, 136, 141, 143, 146, 150, 162, 165, 166, 167, 168, 170, 181, 192, 196, 197, 201, 202, 204, 206, 207, 210, 224, 228, 230, 232, 234, 236, 240, 241, 256, 257, 259, 263, 277, 309, 334, 378, 379, 385, 386, 391, 394, 405, 406, 407, 413, 442, 444, 447, 463, 530, 544, 582, 605, 609, 629, 633, 653, 663, 672, 675, 694 |
| [tests/test_public_marketplace_surface.py](../tests/test_public_marketplace_surface.py#L32) | 32, 34, 37, 41, 45, 47, 61, 62, 63, 64, 65, 79, 80 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L286) | 286 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L96) | 96, 116, 139, 466, 467, 649 |
| [tests/test_reframe_endpoint.py](../tests/test_reframe_endpoint.py#L94) | 94, 103, 110, 122, 123, 144, 158, 160, 168, 173 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L544) | 544, 547, 751, 752, 753, 756, 874, 876, 880, 887, 889, 890, 891, 898, 899, 903, 908, 912, 914, 916, 921, 924, 925, 928, 931, 934, 936, 947, 1013, 1017, 1019, 1020, 1021, 1025, 1285, 1461, 1465, 1469, 1666, 1669, 1680, 1683, 1688, 1690, 1694, 1704, 1705, 1715 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L108) | 108, 109, 138, 148, 154, 155, 163, 169, 175, 183, 190, 198, 199, 214, 225, 228, 229, 232, 233, 234, 238, 239, 245, 246, 264, 265, 280, 289, 290, 304, 305, 312, 313, 314, 323, 324, 345, 353, 386, 387, 392, 396, 407, 411 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L36) | 36, 54, 58, 70, 81, 87 |
| [tests/test_review_login.py](../tests/test_review_login.py#L21) | 21, 29, 31, 38, 39, 41, 49, 51, 52 |
| [tests/test_session_only_billing.py](../tests/test_session_only_billing.py#L28) | 28, 77 |
| [tests/test_short_source_gate.py](../tests/test_short_source_gate.py#L52) | 52, 53, 61, 67, 68, 74, 81, 89, 90, 106 |
| [tests/test_social_platforms.py](../tests/test_social_platforms.py#L65) | 65 |
| [tests/test_social_post_job_gone.py](../tests/test_social_post_job_gone.py#L35) | 35, 36, 60, 84 |
| [tests/test_social_profile_create.py](../tests/test_social_profile_create.py#L43) | 43 |
| [tests/test_social_tenant_isolation.py](../tests/test_social_tenant_isolation.py#L47) | 47, 69, 86, 145, 147, 148 |
| [tests/test_source_access.py](../tests/test_source_access.py#L85) | 85, 90, 92, 97, 105, 132, 184, 185, 186, 198, 199, 213, 222, 223 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L292) | 292, 431, 432, 441, 448, 452, 458, 463, 468, 561, 588, 592, 593, 598 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L135) | 135, 140, 141, 148, 152 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L59) | 59, 67, 86, 103, 104, 113, 121, 132, 140, 167, 168, 174, 175, 241 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L104) | 104, 105, 136, 140, 160, 168, 182, 200, 220, 281, 289, 299, 306, 313, 342, 344, 350, 358, 369, 372, 378, 386, 418, 419, 435, 450, 494, 534, 538, 541, 553, 556, 569, 571, 581, 582 |
| [tests/test_static_probe_cookies.py](../tests/test_static_probe_cookies.py#L46) | 46 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L80) | 80, 81, 86, 87, 88, 92, 93, 96, 102, 105, 114, 120, 132, 136, 163, 164, 169, 170, 171, 172, 173, 177, 180, 181, 311, 312, 326, 327, 332, 338, 344, 347, 348, 363, 367, 442, 443, 456, 460, 461, 462, 463, 472, 473, 477, 478, 483, 484, 503, 506, 511, 523, 529, 535, 548, 549, 563, 594, 597, 606, 629, 655, 677, 682, 691, 694, 695, 707 |
| [tests/test_translate_path_guards.py](../tests/test_translate_path_guards.py#L118) | 118, 128, 133, 138, 144, 173, 174, 199, 204, 224, 225 |
| [translate.py](../translate.py#L186) | 186, 187, 193, 196, 200, 202, 223, 224, 229, 232, 262, 263, 264 |
| [twitch_signals.py](../twitch_signals.py#L178) | 178, 180, 204, 219, 221 |
| [worker.py](../worker.py#L96) | 96, 98, 100, 209, 210, 240, 241, 248, 252, 266, 267, 297, 324, 359, 361, 368, 441, 543, 552, 614, 625, 626 |

</details>

<details>
<summary>In-memory collections and resource bounds</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L335) | 335, 340, 359, 381, 575, 691, 708, 1036, 1038, 1039, 1047, 1048, 1225, 1465, 2211, 2306, 3022, 3028, 3834, 3835, 4105, 4702, 5045, 5048, 5666, 6720, 7634, 7635, 7899, 8369, 9719, 9723, 11802, 11830, 12063, 12188, 12376, 12863, 13297 |
| [cloud/alerts.py](../cloud/alerts.py#L22) | 22, 220, 528, 529, 530, 531 |
| [cloud/analytics.py](../cloud/analytics.py#L56) | 56 |
| [cloud/auth.py](../cloud/auth.py#L130) | 130 |
| [cloud/autopilot.py](../cloud/autopilot.py#L107) | 107 |
| [cloud/billing.py](../cloud/billing.py#L313) | 313 |
| [cloud/cancellation.py](../cloud/cancellation.py#L110) | 110 |
| [cloud/email_policy.py](../cloud/email_policy.py#L94) | 94 |
| [cloud/evidence.py](../cloud/evidence.py#L34) | 34 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L181) | 181 |
| [cloud/media_redirect.py](../cloud/media_redirect.py#L43) | 43, 44 |
| [cloud/metering.py](../cloud/metering.py#L123) | 123, 131, 368 |
| [cloud/owner_cache.py](../cloud/owner_cache.py#L36) | 36, 92 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L84) | 84, 612 |
| [cloud/source_archive.py](../cloud/source_archive.py#L63) | 63 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L405) | 405, 435 |
| [free_tools.py](../free_tools.py#L284) | 284 |
| [front_proxy.py](../front_proxy.py#L15) | 15 |
| [gpu_decode.py](../gpu_decode.py#L37) | 37, 195 |
| [learning.py](../learning.py#L55) | 55 |
| [local_image_service.py](../local_image_service.py#L30) | 30 |
| [scene_detection.py](../scene_detection.py#L142) | 142 |
| [sports_framing.py](../sports_framing.py#L53) | 53 |
| [subtitles.py](../subtitles.py#L431) | 431 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L83) | 83 |
| [worker.py](../worker.py#L133) | 133 |

</details>

<details>
<summary>JS empty catches and promise fallbacks</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/seo/landing-fallback.js](../dashboard/seo/landing-fallback.js#L129) | 129 |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L545) | 545 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L121) | 121, 135, 147, 283, 597, 781, 860, 892, 957, 1136, 1152, 1155, 1194, 1214, 1234, 1245, 1246, 1250, 1251, 1283, 1289, 2810, 2828 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L409) | 409 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L62) | 62, 74, 84, 93 |
| [dashboard/src/components/ApiKeysCard.jsx](../dashboard/src/components/ApiKeysCard.jsx#L44) | 44 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L70) | 70, 80 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L177) | 177, 198, 441, 503, 729, 736, 800, 818, 891, 950, 991, 1496 |
| [dashboard/src/components/ClipTutorial.jsx](../dashboard/src/components/ClipTutorial.jsx#L103) | 103 |
| [dashboard/src/components/DeleteAccountCard.jsx](../dashboard/src/components/DeleteAccountCard.jsx#L61) | 61 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L46) | 46 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L419) | 419 |
| [dashboard/src/components/McpConnectCard.jsx](../dashboard/src/components/McpConnectCard.jsx#L92) | 92 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L54) | 54, 202, 213, 273 |
| [dashboard/src/components/OnboardingSurvey.jsx](../dashboard/src/components/OnboardingSurvey.jsx#L74) | 74 |
| [dashboard/src/components/PlanChoiceModal.jsx](../dashboard/src/components/PlanChoiceModal.jsx#L45) | 45 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L73) | 73, 120 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L33) | 33, 47 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L230) | 230 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L183) | 183, 278, 320, 383, 809, 813 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L41) | 41, 129 |
| [dashboard/src/components/ScheduleWeekModal.jsx](../dashboard/src/components/ScheduleWeekModal.jsx#L155) | 155 |
| [dashboard/src/components/SourceCost.jsx](../dashboard/src/components/SourceCost.jsx#L63) | 63 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L271) | 271 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L17) | 17, 243, 316 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L113) | 113, 143 |
| [dashboard/src/components/TrialUpgradeModal.jsx](../dashboard/src/components/TrialUpgradeModal.jsx#L23) | 23 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L21) | 21, 50, 55 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L30) | 30, 81, 129, 134, 136, 155, 169, 212 |
| [dashboard/src/lib/analytics.js](../dashboard/src/lib/analytics.js#L75) | 75, 100, 111 |
| [dashboard/src/lib/api.js](../dashboard/src/lib/api.js#L36) | 36, 52, 80 |
| [dashboard/src/lib/attribution.js](../dashboard/src/lib/attribution.js#L18) | 18, 38, 52, 81 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L42) | 42, 47, 53, 58, 60, 112, 137 |
| [dashboard/src/lib/creatorMarketplace.js](../dashboard/src/lib/creatorMarketplace.js#L11) | 11 |
| [dashboard/src/lib/hookDesigns.js](../dashboard/src/lib/hookDesigns.js#L45) | 45 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L21) | 21, 40, 53, 66 |
| [dashboard/src/lib/pendingPlan.js](../dashboard/src/lib/pendingPlan.js#L16) | 16, 23, 28 |
| [dashboard/src/lib/tabAfterLogin.js](../dashboard/src/lib/tabAfterLogin.js#L19) | 19, 28 |
| [dashboard/src/main.jsx](../dashboard/src/main.jsx#L47) | 47 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L18) | 18, 54, 85, 93 |
| [dashboard/tools/paste-link.js](../dashboard/tools/paste-link.js#L109) | 109, 145 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L184) | 184, 210 |
| [mcp_ui.py](../mcp_ui.py#L202) | 202 |

</details>

<details>
<summary>Legacy, feature gate, or unfinished markers</summary>

| File | Lines |
| --- | --- |
| [CLAUDE.md](../CLAUDE.md#L74) | 74 |
| [app.py](../app.py#L1609) | 1609, 1794, 5254, 5408, 5409, 5410, 8016, 9257, 10140, 10250, 10449, 11448, 11524 |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L34) | 34 |
| [clip_selection.py](../clip_selection.py#L16) | 16 |
| [cloud/billing.py](../cloud/billing.py#L780) | 780 |
| [dashboard/seo/legal.js](../dashboard/seo/legal.js#L340) | 340, 515, 951, 970, 1037, 1082, 1123, 1325, 1529 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L2597) | 2597 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L1146) | 1146 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L28) | 28, 108, 163, 501 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L301) | 301, 507, 579 |
| [dashboard/tailwind.config.js](../dashboard/tailwind.config.js#L24) | 24 |
| [design.md](../design.md#L50) | 50 |
| [docs/architecture/agent-access.md](../docs/architecture/agent-access.md#L8) | 8 |
| [docs/architecture/layouts-and-reframing.md](../docs/architecture/layouts-and-reframing.md#L7) | 7, 20, 29, 40, 77 |
| [docs/architecture/proxy-routing.md](../docs/architecture/proxy-routing.md#L56) | 56 |
| [docs/architecture/watermark.md](../docs/architecture/watermark.md#L53) | 53 |
| [docs/compliance/retencion.md](../docs/compliance/retencion.md#L40) | 40 |
| [docs/creator-workflow-audit.md](../docs/creator-workflow-audit.md#L17) | 17, 90, 94, 95, 100, 140, 159 |
| [docs/ssemble-pr-description.md](../docs/ssemble-pr-description.md#L98) | 98 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L82) | 82, 169, 218 |
| [facecam.py](../facecam.py#L41) | 41 |
| [framing.py](../framing.py#L6) | 6, 17, 18 |
| [hook_placement.py](../hook_placement.py#L179) | 179 |
| [hooks.py](../hooks.py#L459) | 459 |
| [main.py](../main.py#L2131) | 2131, 2252, 2314, 2392, 2464, 2557, 2576, 3256, 4006, 4028 |
| [mcp_server.py](../mcp_server.py#L166) | 166 |
| [recut.py](../recut.py#L121) | 121 |
| [reframe_v2.py](../reframe_v2.py#L7) | 7, 16, 742, 890, 903 |
| [scene_detection.py](../scene_detection.py#L8) | 8, 14, 17, 56 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L1) | 1, 33 |
| [tests/test_agent_uploads.py](../tests/test_agent_uploads.py#L184) | 184 |
| [tests/test_ai_disclosure.py](../tests/test_ai_disclosure.py#L65) | 65 |
| [tests/test_composition.py](../tests/test_composition.py#L329) | 329 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L106) | 106 |
| [tests/test_hook_placement.py](../tests/test_hook_placement.py#L34) | 34, 38, 39 |
| [tests/test_invoice_subscription_status.py](../tests/test_invoice_subscription_status.py#L17) | 17, 19, 37, 38, 39 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L372) | 372, 373, 377 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L30) | 30, 66, 67, 84 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L180) | 180 |
| [yt_clients.py](../yt_clients.py#L61) | 61 |

</details>

<details>
<summary>Process exits and subprocess results</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L81) | 81, 257 |
| [app.py](../app.py#L2420) | 2420, 2423, 5716, 5720, 5733, 5786, 5787, 5809, 5854, 5874, 5877, 5879, 5882, 6061, 6063, 6064, 6104, 6105, 6116, 6119, 6127, 6128, 6133, 6511, 6515, 6516, 6519, 6526, 6571, 6661, 10480, 10487, 10978 |
| [broll.py](../broll.py#L53) | 53, 89, 232 |
| [clean_twin.py](../clean_twin.py#L154) | 154 |
| [cloud/metering.py](../cloud/metering.py#L68) | 68, 569 |
| [composition_check.py](../composition_check.py#L89) | 89, 95 |
| [cue_effects.py](../cue_effects.py#L154) | 154, 228 |
| [editor.py](../editor.py#L405) | 405, 411, 463, 474, 554 |
| [endcard.py](../endcard.py#L145) | 145, 268 |
| [export_quality.py](../export_quality.py#L16) | 16, 18, 87, 93 |
| [facecam.py](../facecam.py#L67) | 67, 74, 352, 419 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L128) | 128, 129, 198, 206, 338, 344, 413, 444, 531, 536, 537 |
| [frame_sampler.py](../frame_sampler.py#L85) | 85, 127 |
| [gpu_burn.py](../gpu_burn.py#L93) | 93, 101, 177, 181, 183 |
| [gpu_decode.py](../gpu_decode.py#L58) | 58, 92, 95, 151 |
| [gpu_render.py](../gpu_render.py#L426) | 426, 428 |
| [highlight_signals.py](../highlight_signals.py#L17) | 17 |
| [hooks.py](../hooks.py#L560) | 560, 601, 602, 640, 728, 729, 740, 741, 794, 796, 862 |
| [hype_engine.py](../hype_engine.py#L191) | 191 |
| [hype_judge.py](../hype_judge.py#L185) | 185, 191 |
| [layout_picker.py](../layout_picker.py#L146) | 146, 156 |
| [light_source.py](../light_source.py#L245) | 245, 246 |
| [livestream.py](../livestream.py#L529) | 529, 535, 613, 640 |
| [local_generation.py](../local_generation.py#L100) | 100, 101 |
| [main.py](../main.py#L743) | 743, 1035, 2079, 2288, 2365, 2369, 2466, 2484, 2486, 2488, 2634, 2745, 2752, 2754, 2764, 3440, 3441 |
| [media_library.py](../media_library.py#L215) | 215, 219, 282, 287 |
| [music.py](../music.py#L55) | 55, 100 |
| [pro_mode.py](../pro_mode.py#L98) | 98, 172, 339, 815, 830, 865, 965, 980, 983 |
| [range_media.py](../range_media.py#L127) | 127, 129, 160, 175, 178, 208 |
| [recut.py](../recut.py#L358) | 358, 364 |
| [reframe_v2.py](../reframe_v2.py#L490) | 490, 562, 609, 613, 674, 679, 681, 703, 707 |
| [remote_worker.py](../remote_worker.py#L16) | 16, 566, 572, 590 |
| [render-service/src/server.ts](../render-service/src/server.ts#L169) | 169 |
| [saasshorts.py](../saasshorts.py#L1039) | 1039, 1062, 1196, 1287 |
| [scene_detection.py](../scene_detection.py#L93) | 93, 96, 98, 99 |
| [serve.py](../serve.py#L76) | 76, 80 |
| [subtitles.py](../subtitles.py#L913) | 913, 985, 987, 990 |
| [tests/test_api_cpu_caches.py](../tests/test_api_cpu_caches.py#L192) | 192 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L334) | 334, 337, 342 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L24) | 24, 28, 29, 34, 39, 45, 72, 75 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L73) | 73, 77, 111, 118 |
| [tests/test_clean_twin.py](../tests/test_clean_twin.py#L25) | 25, 65, 69, 76, 77, 162, 165 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L18) | 18, 22, 30, 42 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L46) | 46, 55, 64, 86, 90, 95 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L27) | 27, 28, 29, 30, 31, 32, 48, 56, 60, 65, 93, 95, 98 |
| [tests/test_endcard.py](../tests/test_endcard.py#L26) | 26, 27, 58, 60, 64, 76, 77, 79 |
| [tests/test_export_quality.py](../tests/test_export_quality.py#L38) | 38, 41, 67, 68 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L124) | 124, 128, 132, 135, 171, 174, 179, 182, 336, 337, 371 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L92) | 92, 94 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L30) | 30, 31, 39 |
| [tests/test_gpu_burn_equivalence.py](../tests/test_gpu_burn_equivalence.py#L57) | 57, 59, 86, 88, 107, 121, 143, 146, 147 |
| [tests/test_gpu_decode.py](../tests/test_gpu_decode.py#L74) | 74 |
| [tests/test_gpu_render.py](../tests/test_gpu_render.py#L102) | 102 |
| [tests/test_gpu_render_equivalence.py](../tests/test_gpu_render_equivalence.py#L32) | 32, 34, 39, 41, 45, 48, 52, 109, 112, 149, 151, 156, 157, 166, 167, 171, 173 |
| [tests/test_hook_placement.py](../tests/test_hook_placement.py#L148) | 148 |
| [tests/test_hype_engine.py](../tests/test_hype_engine.py#L119) | 119, 120, 138, 139 |
| [tests/test_light_source.py](../tests/test_light_source.py#L139) | 139, 144, 148, 152, 179 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L84) | 84, 89, 93, 97, 192, 193, 213, 217, 276, 278 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L102) | 102, 106, 127, 139, 143 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L37) | 37 |
| [tests/test_mcp_stdio.py](../tests/test_mcp_stdio.py#L33) | 33, 38 |
| [tests/test_media_library.py](../tests/test_media_library.py#L37) | 37, 40, 106, 109, 110, 112, 120, 126 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L270) | 270, 275, 278 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L39) | 39, 40, 89, 92, 136, 137, 177, 180 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L291) | 291, 296, 301 |
| [tests/test_rate_cap.py](../tests/test_rate_cap.py#L58) | 58 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L554) | 554, 557, 561, 751, 752, 756, 828, 936, 1103, 1468, 1532, 1814 |
| [tests/test_restored_session_poll.py](../tests/test_restored_session_poll.py#L32) | 32, 34 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L167) | 167, 173, 190 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L297) | 297, 413, 423, 425, 446, 452 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L301) | 301 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L236) | 236, 242, 249, 250 |
| [tests/test_whisper_chunking.py](../tests/test_whisper_chunking.py#L97) | 97, 103 |
| [transcribe_backends.py](../transcribe_backends.py#L342) | 342, 347, 879, 1248, 1251, 1261 |
| [video_looks.py](../video_looks.py#L55) | 55 |
| [viral_edit.py](../viral_edit.py#L273) | 273, 274, 527, 532, 570, 571 |
| [worker.py](../worker.py#L484) | 484, 555, 558, 565, 569, 580 |
| [youtube_io.py](../youtube_io.py#L48) | 48 |

</details>

<details>
<summary>Python broad handlers</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L161) | 161, 396, 406, 682, 780, 796, 862, 928, 1122, 1257, 1286, 1394, 1417, 1489, 1501, 1580, 1620, 1754, 1870, 1914, 1967, 2066, 2134, 2341, 2363, 2425, 2481, 2490, 2563, 2659, 2670, 2692, 2716, 2758, 2805, 2810, 3058, 3370, 3489, 3539, 3706, 3736, 3754, 3787, 3881, 3916, 3965, 4100, 4136, 4171, 4224, 4253, 4292, 4323, 4376, 4404, 4416, 4464, 4491, 4533, 4555, 4572, 4608, 4708, 4720, 4928, 4991, 5168, 5586, 5612, 5658, 5711, 5883, 5899, 6137, 6342, 6512, 6558, 6564, 6576, 6635, 6666, 6738, 6952, 7230, 7243, 7406, 7426, 7508, 7722, 7881, 8116, 8348, 8413, 8646, 8675, 8813, 8876, 8889, 9151, 9228, 9328, 9382, 9422, 9466, 10028, 10206, 10252, 10277, 10457, 10488, 10501, 10715, 10867, 11003, 11030, 11232, 11269, 11338, 11542, 11666, 11695, 11794, 11862, 12001, 12014, 12176, 12423, 12544, 12554, 12575, 12582, 12617, 12669, 12724, 12799, 12844, 12975, 13083, 13116, 13162, 13222, 13259, 13366, 13415, 13464, 13475, 13557, 13827, 14017, 14020, 14061, 14158, 14188 |
| [broll.py](../broll.py#L98) | 98 |
| [burned_subtitles.py](../burned_subtitles.py#L138) | 138 |
| [candidate_review.py](../candidate_review.py#L137) | 137 |
| [channel_watch.py](../channel_watch.py#L200) | 200, 220 |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L64) | 64 |
| [cloud/account.py](../cloud/account.py#L218) | 218, 331, 347, 359, 367, 394, 400, 405 |
| [cloud/alerts.py](../cloud/alerts.py#L197) | 197, 514, 585, 641, 695, 706, 730 |
| [cloud/analytics.py](../cloud/analytics.py#L71) | 71 |
| [cloud/auth.py](../cloud/auth.py#L66) | 66, 216, 364, 585 |
| [cloud/autopilot.py](../cloud/autopilot.py#L198) | 198, 357, 412, 431, 592, 646, 720, 733, 796, 838, 921 |
| [cloud/billing.py](../cloud/billing.py#L248) | 248, 287, 396, 447, 484, 519, 526, 554, 582, 828 |
| [cloud/cancellation.py](../cloud/cancellation.py#L200) | 200, 231, 276, 326, 360, 393 |
| [cloud/database.py](../cloud/database.py#L97) | 97, 147 |
| [cloud/digest.py](../cloud/digest.py#L129) | 129, 144, 172 |
| [cloud/email_policy.py](../cloud/email_policy.py#L143) | 143, 162, 195 |
| [cloud/emails.py](../cloud/emails.py#L44) | 44 |
| [cloud/evidence.py](../cloud/evidence.py#L46) | 46, 50, 64, 85 |
| [cloud/geoip.py](../cloud/geoip.py#L105) | 105, 135, 214, 249 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L233) | 233, 282 |
| [cloud/log_archive.py](../cloud/log_archive.py#L66) | 66, 106, 133, 152, 179, 190, 292, 313, 335, 372 |
| [cloud/marketing.py](../cloud/marketing.py#L87) | 87 |
| [cloud/media_redirect.py](../cloud/media_redirect.py#L112) | 112 |
| [cloud/metering.py](../cloud/metering.py#L302) | 302, 351, 395, 413, 522, 553, 1143, 1179 |
| [cloud/oauth.py](../cloud/oauth.py#L101) | 101 |
| [cloud/owner_cache.py](../cloud/owner_cache.py#L110) | 110 |
| [cloud/proxy_ledger.py](../cloud/proxy_ledger.py#L47) | 47, 100, 108, 139, 160, 187, 233 |
| [cloud/queue_mode.py](../cloud/queue_mode.py#L167) | 167, 174, 346 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L727) | 727 |
| [cloud/source_archive.py](../cloud/source_archive.py#L146) | 146, 162, 168, 174, 184, 192, 232, 262, 308 |
| [cloud/static_proxy_budget.py](../cloud/static_proxy_budget.py#L187) | 187 |
| [cloud/support_ops.py](../cloud/support_ops.py#L440) | 440, 688, 1147, 1154 |
| [cloud/usage_events.py](../cloud/usage_events.py#L58) | 58, 87, 131 |
| [cloud/videos.py](../cloud/videos.py#L117) | 117, 123, 205, 210, 611, 660, 673, 727, 733, 758 |
| [composition_check.py](../composition_check.py#L173) | 173, 183 |
| [editor.py](../editor.py#L48) | 48, 83, 145, 156, 286, 449, 476 |
| [endcard.py](../endcard.py#L112) | 112 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L136) | 136, 204, 419, 451 |
| [file_hosts.py](../file_hosts.py#L24) | 24, 47 |
| [free_tools.py](../free_tools.py#L406) | 406, 670, 849, 861, 914 |
| [front_proxy.py](../front_proxy.py#L173) | 173 |
| [gemini_worker.py](../gemini_worker.py#L293) | 293, 554, 612 |
| [gpu_burn.py](../gpu_burn.py#L64) | 64 |
| [gpu_decode.py](../gpu_decode.py#L66) | 66, 97 |
| [hook_grounding.py](../hook_grounding.py#L49) | 49, 189 |
| [hook_placement.py](../hook_placement.py#L218) | 218, 252 |
| [hooks.py](../hooks.py#L85) | 85, 90, 204, 311, 645, 735, 761 |
| [hype_judge.py](../hype_judge.py#L275) | 275, 323, 437 |
| [jsonfile.py](../jsonfile.py#L40) | 40 |
| [layout_picker.py](../layout_picker.py#L297) | 297 |
| [learning.py](../learning.py#L91) | 91, 166 |
| [livestream.py](../livestream.py#L188) | 188, 238, 341, 403 |
| [local_automation.py](../local_automation.py#L359) | 359, 377, 468, 506, 509, 529, 564, 569 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L652) | 652, 658, 669, 703, 756, 771, 808, 834 |
| [local_endcard_assets.py](../local_endcard_assets.py#L63) | 63 |
| [local_generation.py](../local_generation.py#L297) | 297 |
| [local_image_service.py](../local_image_service.py#L85) | 85 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L247) | 247, 271, 339, 397, 408, 415, 435, 501, 564, 581, 683, 757 |
| [main.py](../main.py#L708) | 708, 748, 1017, 1055, 1211, 1275, 1422, 1431, 1642, 1731, 1826, 1885, 2060, 2188, 2194, 2281, 2299, 2339, 2472, 2553, 2567, 2802, 2827, 2882, 2944, 2954, 2977, 3007, 3036, 3084, 3386, 3522, 3600, 3631, 3860, 4000, 4023, 4138, 4363, 4532, 4547 |
| [mcp_server.py](../mcp_server.py#L491) | 491, 592, 770, 892 |
| [mcp_stdio.py](../mcp_stdio.py#L106) | 106 |
| [media_library_routes.py](../media_library_routes.py#L37) | 37 |
| [music.py](../music.py#L63) | 63 |
| [pro_mode.py](../pro_mode.py#L207) | 207, 597, 868, 918, 942 |
| [project_files.py](../project_files.py#L43) | 43 |
| [quality_probe.py](../quality_probe.py#L53) | 53, 129, 135 |
| [recut.py](../recut.py#L439) | 439 |
| [reframe_v2.py](../reframe_v2.py#L157) | 157, 226, 748, 772, 1003 |
| [restoring_static.py](../restoring_static.py#L82) | 82, 99 |
| [s3_uploader.py](../s3_uploader.py#L40) | 40, 179, 183, 272, 297, 349, 419, 466, 470 |
| [saasshorts.py](../saasshorts.py#L123) | 123, 227, 253, 632, 1066, 1434 |
| [scene_detection.py](../scene_detection.py#L50) | 50, 211 |
| [screencast_layout.py](../screencast_layout.py#L387) | 387 |
| [source_cache.py](../source_cache.py#L178) | 178, 233, 257, 296, 339, 393, 465, 554 |
| [sports_framing.py](../sports_framing.py#L61) | 61, 110 |
| [stock_media.py](../stock_media.py#L143) | 143 |
| [subtitles.py](../subtitles.py#L75) | 75, 462, 919 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L87) | 87 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L192) | 192 |
| [thumbnail.py](../thumbnail.py#L53) | 53, 562, 711 |
| [transcribe_backends.py](../transcribe_backends.py#L134) | 134, 166, 232, 444, 718, 771, 850, 864, 1001, 1023, 1183, 1218, 1254, 1268, 1279, 1310, 1321 |
| [twitch_signals.py](../twitch_signals.py#L233) | 233 |
| [verify_aesthetic.py](../verify_aesthetic.py#L32) | 32 |
| [verify_hooks.py](../verify_hooks.py#L28) | 28 |
| [video_looks.py](../video_looks.py#L39) | 39 |
| [viral_edit.py](../viral_edit.py#L374) | 374 |
| [worker.py](../worker.py#L149) | 149, 282, 312, 339, 522, 539, 572, 582, 627 |

</details>

<details>
<summary>Python silent handlers or literal fallbacks</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L87) | 87 |
| [analysis_checkpoint.py](../analysis_checkpoint.py#L21) | 21, 58 |
| [app.py](../app.py#L161) | 161, 556, 796, 928, 1248, 1370, 1387, 1522, 1580, 1603, 1877, 2093, 2251, 2339, 2388, 2668, 2680, 2692, 2758, 2805, 2810, 2953, 3119, 3163, 3191, 3216, 3281, 3289, 3350, 3370, 3380, 3409, 3420, 3446, 3489, 3579, 3607, 3957, 4036, 4043, 4129, 4187, 4404, 4533, 4590, 4656, 4666, 4708, 4791, 4926, 4991, 5145, 5544, 5575, 5586, 5658, 5711, 5843, 5899, 5917, 6319, 6564, 6777, 6821, 6836, 7557, 7669, 7678, 7690, 7734, 7741, 7750, 7767, 7881, 8673, 9036, 9228, 10457, 10554, 10778, 11794, 12554, 12587, 12632, 14061, 14188 |
| [broll.py](../broll.py#L125) | 125 |
| [burned_subtitles.py](../burned_subtitles.py#L75) | 75 |
| [candidate_review.py](../candidate_review.py#L32) | 32 |
| [chat_hype.py](../chat_hype.py#L44) | 44 |
| [chat_recorder.py](../chat_recorder.py#L183) | 183, 225 |
| [clean_twin.py](../clean_twin.py#L72) | 72, 103 |
| [clip_selection.py](../clip_selection.py#L107) | 107 |
| [cloud/account.py](../cloud/account.py#L394) | 394, 405 |
| [cloud/alerts.py](../cloud/alerts.py#L244) | 244, 276, 641, 706 |
| [cloud/analytics.py](../cloud/analytics.py#L71) | 71, 94, 110 |
| [cloud/auth.py](../cloud/auth.py#L66) | 66, 216, 585 |
| [cloud/autopilot.py](../cloud/autopilot.py#L121) | 121, 384, 412, 431, 532, 646, 731 |
| [cloud/billing.py](../cloud/billing.py#L348) | 348, 519, 526, 836, 878 |
| [cloud/digest.py](../cloud/digest.py#L129) | 129, 170 |
| [cloud/email_policy.py](../cloud/email_policy.py#L36) | 36, 143, 160 |
| [cloud/evidence.py](../cloud/evidence.py#L120) | 120 |
| [cloud/geoip.py](../cloud/geoip.py#L88) | 88, 126, 147, 191, 221, 231, 247 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L280) | 280 |
| [cloud/log_archive.py](../cloud/log_archive.py#L66) | 66, 106, 133, 152, 164, 179, 190, 276, 285, 313, 372 |
| [cloud/marketing.py](../cloud/marketing.py#L87) | 87 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L106) | 106, 261 |
| [cloud/metering.py](../cloud/metering.py#L140) | 140, 395, 413, 620, 647, 1177 |
| [cloud/oauth.py](../cloud/oauth.py#L60) | 60 |
| [cloud/owner_cache.py](../cloud/owner_cache.py#L110) | 110, 146, 156 |
| [cloud/proxy_ledger.py](../cloud/proxy_ledger.py#L47) | 47, 57, 65, 108, 139, 187, 233 |
| [cloud/queue_mode.py](../cloud/queue_mode.py#L106) | 106, 245 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L531) | 531, 725 |
| [cloud/source_archive.py](../cloud/source_archive.py#L102) | 102, 174, 265 |
| [cloud/static_proxy_budget.py](../cloud/static_proxy_budget.py#L60) | 60, 68, 83, 104, 140 |
| [cloud/support_ops.py](../cloud/support_ops.py#L180) | 180, 207 |
| [cloud/usage_events.py](../cloud/usage_events.py#L58) | 58, 131 |
| [cloud/videos.py](../cloud/videos.py#L314) | 314, 756 |
| [composition_check.py](../composition_check.py#L93) | 93 |
| [cue_effects.py](../cue_effects.py#L65) | 65 |
| [edit_builder.py](../edit_builder.py#L55) | 55 |
| [editor.py](../editor.py#L286) | 286 |
| [endcard.py](../endcard.py#L136) | 136 |
| [export_quality.py](../export_quality.py#L28) | 28 |
| [facecam.py](../facecam.py#L71) | 71, 355, 424 |
| [fdlimit.py](../fdlimit.py#L31) | 31, 38 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L141) | 141, 202, 204, 419 |
| [file_hosts.py](../file_hosts.py#L24) | 24 |
| [free_tools.py](../free_tools.py#L139) | 139, 422, 503, 849, 861 |
| [front_proxy.py](../front_proxy.py#L187) | 187 |
| [gemini_worker.py](../gemini_worker.py#L293) | 293, 554 |
| [gpu_burn.py](../gpu_burn.py#L64) | 64 |
| [gpu_decode.py](../gpu_decode.py#L50) | 50, 201 |
| [gpu_render.py](../gpu_render.py#L351) | 351, 377 |
| [hook_grounding.py](../hook_grounding.py#L49) | 49 |
| [hook_placement.py](../hook_placement.py#L103) | 103, 136, 218 |
| [hooks.py](../hooks.py#L85) | 85, 90, 840, 849 |
| [hype_engine.py](../hype_engine.py#L465) | 465 |
| [hype_judge.py](../hype_judge.py#L317) | 317 |
| [jsonfile.py](../jsonfile.py#L43) | 43 |
| [layout_picker.py](../layout_picker.py#L151) | 151, 161, 176 |
| [layout_ranges.py](../layout_ranges.py#L50) | 50, 61, 72, 92, 115, 179 |
| [learning.py](../learning.py#L332) | 332 |
| [light_source.py](../light_source.py#L100) | 100, 308, 320, 366, 373 |
| [livestream.py](../livestream.py#L99) | 99, 219, 403, 644 |
| [local_campaign_provider.py](../local_campaign_provider.py#L270) | 270 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L658) | 658 |
| [local_generation.py](../local_generation.py#L220) | 220, 297 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L62) | 62 |
| [local_marketplace_public.py](../local_marketplace_public.py#L162) | 162 |
| [local_projects.py](../local_projects.py#L36) | 36, 57, 79, 112, 120 |
| [local_public_boundary.py](../local_public_boundary.py#L27) | 27 |
| [local_store.py](../local_store.py#L93) | 93 |
| [main.py](../main.py#L708) | 708, 735, 748, 791, 823, 849, 869, 956, 1009, 1042, 1058, 1211, 1332, 1338, 1422, 1431, 1618, 2060, 2867, 2952, 2977, 3146, 3522, 3735, 3738, 3867, 3937, 4111 |
| [mcp_stdio.py](../mcp_stdio.py#L120) | 120 |
| [media_auth.py](../media_auth.py#L67) | 67, 119, 173, 179, 200 |
| [music.py](../music.py#L38) | 38 |
| [pro_mode.py](../pro_mode.py#L126) | 126, 568, 942 |
| [quality_probe.py](../quality_probe.py#L135) | 135 |
| [range_media.py](../range_media.py#L86) | 86, 196, 230 |
| [recut.py](../recut.py#L62) | 62, 154, 176, 241 |
| [reframe_v2.py](../reframe_v2.py#L276) | 276, 301, 311 |
| [remote_worker.py](../remote_worker.py#L105) | 105, 112, 193, 386, 391, 416, 441, 471, 486, 490, 496, 508, 583, 591, 610, 624, 635, 690, 720, 728, 780, 793, 804, 847, 860 |
| [s3_uploader.py](../s3_uploader.py#L38) | 38, 40 |
| [saasshorts.py](../saasshorts.py#L123) | 123, 227 |
| [screencast_layout.py](../screencast_layout.py#L279) | 279 |
| [security_utils.py](../security_utils.py#L34) | 34 |
| [serve.py](../serve.py#L43) | 43, 73, 123 |
| [sfx.py](../sfx.py#L112) | 112 |
| [social_metrics.py](../social_metrics.py#L39) | 39 |
| [source_cache.py](../source_cache.py#L122) | 122, 168, 233, 368, 443, 465, 492, 525, 542, 554, 567 |
| [ssrf_guard.py](../ssrf_guard.py#L54) | 54 |
| [stock_media.py](../stock_media.py#L60) | 60, 80, 192, 230 |
| [subtitles.py](../subtitles.py#L75) | 75, 604, 919 |
| [tests/test_auto_retry.py](../tests/test_auto_retry.py#L78) | 78 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L95) | 95 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L87) | 87 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L296) | 296, 317 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L404) | 404, 411, 453 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L678) | 678 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L192) | 192 |
| [tests/test_screencast_wiring.py](../tests/test_screencast_wiring.py#L69) | 69 |
| [tests/test_translate_path_guards.py](../tests/test_translate_path_guards.py#L168) | 168, 220 |
| [thumbnail.py](../thumbnail.py#L562) | 562 |
| [transcribe_backends.py](../transcribe_backends.py#L166) | 166, 232, 444, 864, 884, 1001, 1066, 1254, 1268, 1279 |
| [translate.py](../translate.py#L198) | 198 |
| [twitch_signals.py](../twitch_signals.py#L45) | 45, 67 |
| [viral_edit.py](../viral_edit.py#L85) | 85, 260, 283 |
| [watermarked.py](../watermarked.py#L79) | 79, 86 |
| [worker.py](../worker.py#L113) | 113, 149, 286, 395, 419, 520, 582, 592 |
| [youtube_io.py](../youtube_io.py#L51) | 51 |
| [yt_account.py](../yt_account.py#L171) | 171, 222, 243, 264, 279, 329, 392, 587 |
| [yt_clients.py](../yt_clients.py#L103) | 103 |

</details>

<details>
<summary>Routes and callback registration</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L4973) | 4973, 4974, 5005, 5010, 5014, 5027, 5308, 5324, 5352, 5365, 6168, 6174, 6241, 6255, 6271, 6286, 6301, 6348, 6370, 6390, 6445, 6454, 6505, 6535, 6730, 6781, 6812, 6890, 6915, 6974, 7789, 7819, 7918, 7932, 7968, 8039, 8060, 8197, 8232, 8287, 8375, 8421, 8696, 8990, 9052, 9088, 9290, 9294, 9337, 9355, 9391, 9436, 9496, 9506, 9555, 9726, 10099, 10342, 10522, 10837, 10875, 10918, 11037, 11287, 11361, 11451, 11576, 11581, 11723, 11729, 11866, 12020, 12111, 12226, 12236, 12251, 12295, 12307, 12448, 12457, 12477, 12636, 12737, 12900, 12980, 13090, 13127, 13167, 13268, 13309, 13378, 13419, 13468, 13490, 13600, 13701, 13819, 13884, 14033, 14048, 14224, 14225, 14227, 14228, 14229, 14230, 14231, 14232 |
| [cloud/__init__.py](../cloud/__init__.py#L31) | 31, 38, 39, 40, 42, 44, 45, 46, 47, 48, 49, 51, 54, 58, 62 |
| [cloud/account.py](../cloud/account.py#L273) | 273 |
| [cloud/api_keys.py](../cloud/api_keys.py#L97) | 97, 120, 138 |
| [cloud/auth.py](../cloud/auth.py#L273) | 273, 397, 464, 519, 529, 590, 628 |
| [cloud/autopilot.py](../cloud/autopilot.py#L911) | 911, 944, 1015, 1047 |
| [cloud/billing.py](../cloud/billing.py#L131) | 131, 163, 268, 292, 352, 387 |
| [cloud/cancellation.py](../cloud/cancellation.py#L206) | 206, 219, 263, 311, 349, 379 |
| [cloud/marketing.py](../cloud/marketing.py#L98) | 98, 103 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L153) | 153, 154, 160, 161, 167, 199, 291, 302, 323, 343, 368, 456 |
| [cloud/oauth.py](../cloud/oauth.py#L67) | 67, 95 |
| [cloud/onboarding.py](../cloud/onboarding.py#L85) | 85 |
| [cloud/social_profiles.py](../cloud/social_profiles.py#L180) | 180 |
| [cloud/support_ops.py](../cloud/support_ops.py#L331) | 331, 377, 501, 1026, 1093 |
| [cloud/videos.py](../cloud/videos.py#L482) | 482, 494, 537 |
| [free_tools.py](../free_tools.py#L435) | 435, 698, 888 |
| [local_automation.py](../local_automation.py#L603) | 603, 610, 615, 620, 621, 633, 647, 652, 657, 662, 667, 680, 699, 713 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L894) | 894, 910, 918, 923, 949, 972, 982, 987, 992, 999, 1007 |
| [local_endcard_assets.py](../local_endcard_assets.py#L73) | 73, 79, 107, 122 |
| [local_image_service.py](../local_image_service.py#L62) | 62, 69 |
| [local_marketplace.py](../local_marketplace.py#L138) | 138, 159, 175, 198, 226, 262, 283 |
| [local_marketplace_public.py](../local_marketplace_public.py#L175) | 175, 188, 206, 225, 235, 246, 257, 282, 312, 320, 336, 341, 350, 355, 360, 365, 370, 375, 380, 385, 390 |
| [local_projects.py](../local_projects.py#L127) | 127, 135, 147 |
| [local_settings.py](../local_settings.py#L74) | 74, 79, 103, 109, 114 |
| [marketplace_public_service.py](../marketplace_public_service.py#L74) | 74, 75, 76 |
| [mcp_server.py](../mcp_server.py#L875) | 875, 907 |
| [media_library_routes.py](../media_library_routes.py#L50) | 50, 54, 67, 94, 106 |
| [remotion/src/index.ts](../remotion/src/index.ts#L4) | 4 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L113) | 113, 157 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L134) | 134 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L36) | 36 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L421) | 421, 422, 423 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L27) | 27, 39, 52, 70 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L195) | 195, 210, 227, 271 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L28) | 28, 46, 62, 72, 163, 240, 277 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L57) | 57, 111, 173 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L78) | 78, 79, 81 |
| [tests/test_public_marketplace_surface.py](../tests/test_public_marketplace_surface.py#L57) | 57, 75 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L21) | 21 |
| [tests/test_review_login.py](../tests/test_review_login.py#L12) | 12 |
| [tests/test_session_only_billing.py](../tests/test_session_only_billing.py#L75) | 75 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L566) | 566 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L31) | 31, 32, 34, 653 |

</details>

<details>
<summary>Streaming and media content headers</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L32) | 32, 5023, 6310, 6399, 8057, 8119, 8278, 8284, 8353, 8357, 9008, 9083, 9164, 9503, 13856 |
| [cloud/geoip.py](../cloud/geoip.py#L170) | 170 |
| [front_proxy.py](../front_proxy.py#L183) | 183 |
| [local_automation.py](../local_automation.py#L203) | 203 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L20) | 20, 963 |
| [local_endcard_assets.py](../local_endcard_assets.py#L119) | 119 |
| [local_generation.py](../local_generation.py#L162) | 162 |
| [marketplace_public_service.py](../marketplace_public_service.py#L12) | 12, 49 |
| [media_library_routes.py](../media_library_routes.py#L9) | 9, 64 |
| [range_media.py](../range_media.py#L57) | 57, 67 |
| [restoring_static.py](../restoring_static.py#L114) | 114 |
| [stock_media.py](../stock_media.py#L138) | 138, 161 |
| [tests/test_caption_export.py](../tests/test_caption_export.py#L39) | 39 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L116) | 116 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L652) | 652 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L56) | 56 |
| [translate.py](../translate.py#L270) | 270 |

</details>

<details>
<summary>Timeouts, retries, and expiration</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L1026) | 1026, 2574, 2577, 3998, 5335, 5336, 5337, 5338, 5340, 6562, 6946, 10211, 12049 |
| [chat_recorder.py](../chat_recorder.py#L132) | 132, 137, 143, 163, 164, 165 |
| [cloud/auth.py](../cloud/auth.py#L320) | 320, 382, 406, 455, 478 |
| [cloud/config.py](../cloud/config.py#L9) | 9 |
| [cloud/email_policy.py](../cloud/email_policy.py#L112) | 112, 184, 192, 194, 196, 202 |
| [cloud/emails.py](../cloud/emails.py#L164) | 164 |
| [cloud/geoip.py](../cloud/geoip.py#L165) | 165, 174 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L204) | 204, 360, 393 |
| [cloud/models.py](../cloud/models.py#L60) | 60, 85, 348 |
| [cloud/owner_cache.py](../cloud/owner_cache.py#L12) | 12, 29, 74 |
| [cloud/source_archive.py](../cloud/source_archive.py#L227) | 227, 228 |
| [cloud/videos.py](../cloud/videos.py#L682) | 682 |
| [dashboard/seo/tools.js](../dashboard/seo/tools.js#L660) | 660, 699, 705 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L108) | 108, 528, 854 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L53) | 53 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L267) | 267, 274 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L17) | 17, 34, 57 |
| [dashboard/src/components/GenerationHookEditor.jsx](../dashboard/src/components/GenerationHookEditor.jsx#L12) | 12 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L24) | 24 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L120) | 120 |
| [dashboard/src/components/LocalGenerationTab.jsx](../dashboard/src/components/LocalGenerationTab.jsx#L29) | 29, 36 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L200) | 200 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L13) | 13 |
| [dashboard/src/components/MarketplaceBatchTransfers.jsx](../dashboard/src/components/MarketplaceBatchTransfers.jsx#L11) | 11, 45 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L117) | 117 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L15) | 15 |
| [dashboard/src/components/PinterestBoardSelect.jsx](../dashboard/src/components/PinterestBoardSelect.jsx#L16) | 16 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L375) | 375, 404, 425 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L334) | 334 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L75) | 75, 82 |
| [dashboard/src/components/SocialAnalyticsCard.jsx](../dashboard/src/components/SocialAnalyticsCard.jsx#L37) | 37 |
| [dashboard/src/components/SourceCredit.jsx](../dashboard/src/components/SourceCredit.jsx#L12) | 12 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L244) | 244, 280 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L341) | 341, 417, 422, 465 |
| [dashboard/src/components/UGCGallery.jsx](../dashboard/src/components/UGCGallery.jsx#L21) | 21 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L18) | 18, 36, 52, 54 |
| [dashboard/src/lib/projectEdits.js](../dashboard/src/lib/projectEdits.js#L33) | 33 |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L86) | 86, 87 |
| [docs/architecture/billing-and-account.md](../docs/architecture/billing-and-account.md#L112) | 112 |
| [docs/architecture/jobs-and-deploys.md](../docs/architecture/jobs-and-deploys.md#L560) | 560 |
| [docs/architecture/livestream-discovery.md](../docs/architecture/livestream-discovery.md#L112) | 112 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L196) | 196 |
| [editor.py](../editor.py#L54) | 54, 64 |
| [free_tools.py](../free_tools.py#L452) | 452, 717, 909 |
| [front_proxy.py](../front_proxy.py#L198) | 198 |
| [hype_judge.py](../hype_judge.py#L227) | 227 |
| [local_image_service.py](../local_image_service.py#L9) | 9, 30 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L603) | 603, 608, 627 |
| [local_marketplace_public.py](../local_marketplace_public.py#L71) | 71, 72, 85, 99 |
| [main.py](../main.py#L1027) | 1027, 1384, 1385, 3044, 3089, 3485, 3494 |
| [media_auth.py](../media_auth.py#L136) | 136, 149, 157, 163, 186, 189 |
| [operation_status.py](../operation_status.py#L33) | 33, 35 |
| [pro_mode.py](../pro_mode.py#L920) | 920, 933 |
| [rate_limit.py](../rate_limit.py#L94) | 94, 97 |
| [s3_uploader.py](../s3_uploader.py#L72) | 72, 81, 157, 211, 214 |
| [source_cache.py](../source_cache.py#L279) | 279, 286, 606 |
| [sports_framing.py](../sports_framing.py#L8) | 8, 53 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L97) | 97 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L54) | 54, 213 |
| [tests/test_checkout_session.py](../tests/test_checkout_session.py#L51) | 51 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L154) | 154 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L44) | 44 |
| [tests/test_evidence_events.py](../tests/test_evidence_events.py#L176) | 176 |
| [tests/test_free_plan_denied.py](../tests/test_free_plan_denied.py#L105) | 105 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L395) | 395, 484 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L91) | 91, 93 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L326) | 326 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1107) | 1107, 1109, 1536, 1538, 1762, 1763, 1818, 1820 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L490) | 490 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L402) | 402, 404, 650 |
| [translate.py](../translate.py#L125) | 125, 126 |
| [worker.py](../worker.py#L242) | 242, 251, 438, 448 |
| [yt_account.py](../yt_account.py#L232) | 232, 250, 255, 274, 289, 290, 292 |

</details>

<details>
<summary>UI dialogs, focus, and keyboard wiring</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L213) | 213, 4663, 5421, 7360, 7867, 11593, 13027, 13575, 13614, 13615, 13616, 13617, 13620, 13715, 13716, 13717, 13719, 13723, 13724, 13727, 13728, 13731, 13734 |
| [cloud/alerts.py](../cloud/alerts.py#L330) | 330 |
| [cloud/emails.py](../cloud/emails.py#L97) | 97, 139 |
| [dashboard/index.html](../dashboard/index.html#L333) | 333 |
| [dashboard/seo/components.js](../dashboard/seo/components.js#L28) | 28, 133, 201 |
| [dashboard/seo/nav.js](../dashboard/seo/nav.js#L12) | 12, 134, 136, 137, 219, 246 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L2913) | 2913 |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L480) | 480 |
| [dashboard/seo/tools.js](../dashboard/seo/tools.js#L148) | 148, 160, 166, 634, 763 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L190) | 190, 302, 1623, 1627, 1727, 1728, 1729, 1746, 1816, 1844, 1856, 1941, 1963, 2673, 2773, 2787, 2812, 2830 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L175) | 175, 604, 651, 785, 800, 1195, 1197, 1199, 1208 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L69) | 69, 516, 552 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L65) | 65, 73, 115, 128 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L256) | 256 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L153) | 153, 191 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L875) | 875, 1261, 1278, 1337, 1626, 1627, 1647, 1657, 1663, 1665, 1666, 1667, 1668 |
| [dashboard/src/components/ClipTutorial.jsx](../dashboard/src/components/ClipTutorial.jsx#L185) | 185 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L193) | 193, 198 |
| [dashboard/src/components/CookieBanner.jsx](../dashboard/src/components/CookieBanner.jsx#L56) | 56, 57, 58 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L24) | 24, 33, 43, 76, 153, 170, 213 |
| [dashboard/src/components/CreatorNativeCampaign.jsx](../dashboard/src/components/CreatorNativeCampaign.jsx#L68) | 68 |
| [dashboard/src/components/CueEffectsEditor.jsx](../dashboard/src/components/CueEffectsEditor.jsx#L142) | 142, 164, 185, 225, 228 |
| [dashboard/src/components/EndCardEditor.jsx](../dashboard/src/components/EndCardEditor.jsx#L47) | 47, 72, 79 |
| [dashboard/src/components/GeneratedAutomationPanel.jsx](../dashboard/src/components/GeneratedAutomationPanel.jsx#L86) | 86, 88, 107, 357 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L81) | 81 |
| [dashboard/src/components/HighlightTimeline.jsx](../dashboard/src/components/HighlightTimeline.jsx#L18) | 18, 39, 53 |
| [dashboard/src/components/HookDesignControls.jsx](../dashboard/src/components/HookDesignControls.jsx#L6) | 6 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L270) | 270, 279 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L133) | 133, 248, 302 |
| [dashboard/src/components/LocalProviderSetup.jsx](../dashboard/src/components/LocalProviderSetup.jsx#L96) | 96 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L49) | 49 |
| [dashboard/src/components/MarketplaceBatchTransfers.jsx](../dashboard/src/components/MarketplaceBatchTransfers.jsx#L23) | 23, 42 |
| [dashboard/src/components/MarketplaceFundingPanel.jsx](../dashboard/src/components/MarketplaceFundingPanel.jsx#L28) | 28 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L131) | 131 |
| [dashboard/src/components/MarketplaceOwnerSetup.jsx](../dashboard/src/components/MarketplaceOwnerSetup.jsx#L19) | 19 |
| [dashboard/src/components/McpConnectCard.jsx](../dashboard/src/components/McpConnectCard.jsx#L108) | 108, 133 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L292) | 292, 330, 338, 366, 403, 423, 455, 621 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L56) | 56, 59 |
| [dashboard/src/components/MusicEditor.jsx](../dashboard/src/components/MusicEditor.jsx#L34) | 34, 40, 45, 66 |
| [dashboard/src/components/ProfileMenu.jsx](../dashboard/src/components/ProfileMenu.jsx#L28) | 28 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L92) | 92, 457, 470, 874, 977, 1017, 1031, 1198, 1214, 1229 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L20) | 20, 153, 168 |
| [dashboard/src/components/StockVideoSearch.jsx](../dashboard/src/components/StockVideoSearch.jsx#L63) | 63 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L472) | 472 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L12) | 12, 326 |
| [dashboard/src/components/ui/Modal.jsx](../dashboard/src/components/ui/Modal.jsx#L18) | 18, 32, 33, 34, 35, 48 |
| [dashboard/src/components/ui/StepIndicator.jsx](../dashboard/src/components/ui/StepIndicator.jsx#L14) | 14 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L5) | 5 |
| [dashboard/tools/metadata.js](../dashboard/tools/metadata.js#L57) | 57 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L238) | 238 |
| [docs/architecture/jobs-and-deploys.md](../docs/architecture/jobs-and-deploys.md#L365) | 365 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L366) | 366 |
| [ssrf_guard.py](../ssrf_guard.py#L88) | 88 |
| [subtitles.py](../subtitles.py#L93) | 93 |
| [tests/test_candidate_review.py](../tests/test_candidate_review.py#L111) | 111 |
| [tests/test_dockerfile_onnxruntime.py](../tests/test_dockerfile_onnxruntime.py#L18) | 18 |
| [tests/test_gemini_retry.py](../tests/test_gemini_retry.py#L4) | 4 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1745) | 1745, 1750 |
| [tests/test_ssrf_guard.py](../tests/test_ssrf_guard.py#L77) | 77 |

</details>

<details>
<summary>UI or renderer modules with no relative runtime importer</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/main.jsx](../dashboard/src/main.jsx#L1) | 1 |
| [remotion/src/index.ts](../remotion/src/index.ts#L1) | 1 |

</details>

<details>
<summary>UI visual-policy markers</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/index.css](../dashboard/src/index.css#L57) | 57 |
| [dashboard/src/landing.css](../dashboard/src/landing.css#L6) | 6, 7, 8 |
| [design.md](../design.md#L111) | 111, 116, 134, 153, 156 |

</details>

<details>
<summary>Whole-payload and object URL calls</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L7238) | 7238, 7369, 8494, 8603, 9309, 9404, 9447, 11374, 12604, 13039, 13045, 13390 |
| [cloud/videos.py](../cloud/videos.py#L393) | 393 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L790) | 790, 791, 798 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L1001) | 1001, 1008 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L62) | 62, 70 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L22) | 22, 24 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L137) | 137, 390, 410, 433 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L91) | 91, 332, 335, 353 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L30) | 30, 32, 361, 362, 369 |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L69) | 69 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L65) | 65, 70 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L182) | 182 |
| [local_endcard_assets.py](../local_endcard_assets.py#L52) | 52, 85, 116 |
| [local_generation.py](../local_generation.py#L173) | 173 |
| [local_image_service.py](../local_image_service.py#L57) | 57 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L37) | 37 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L31) | 31 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L136) | 136 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L113) | 113 |
| [tests/test_clip_ready_marker.py](../tests/test_clip_ready_marker.py#L21) | 21 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L34) | 34, 103 |
| [tests/test_edit_endpoint.py](../tests/test_edit_endpoint.py#L85) | 85, 96, 108, 117 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L124) | 124, 127 |
| [tests/test_endcard.py](../tests/test_endcard.py#L33) | 33, 38 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L294) | 294 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L27) | 27, 104 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L32) | 32, 35, 55 |
| [tests/test_hook_designs.py](../tests/test_hook_designs.py#L24) | 24, 34, 41, 43, 62 |
| [tests/test_legacy_protobuf_patch.py](../tests/test_legacy_protobuf_patch.py#L17) | 17, 31 |
| [tests/test_light_source.py](../tests/test_light_source.py#L91) | 91, 171 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L109) | 109 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L107) | 107, 277 |
| [tests/test_login_code_and_actors.py](../tests/test_login_code_and_actors.py#L82) | 82 |
| [tests/test_media_library.py](../tests/test_media_library.py#L70) | 70, 72, 87 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L202) | 202, 1736 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L103) | 103, 104 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L166) | 166 |
| [tests/test_stock_media.py](../tests/test_stock_media.py#L45) | 45, 102, 141 |
| [tests/test_unmark_after_paying.py](../tests/test_unmark_after_paying.py#L65) | 65 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L167) | 167 |
| [tests/test_watermark_delivery.py](../tests/test_watermark_delivery.py#L72) | 72, 91 |
| [thumbnail.py](../thumbnail.py#L598) | 598, 647 |

</details>

## Baseline findings and evidence

<details>
<summary>Original findings at 5ad1c26</summary>

File and line references in this section are from the original revision. Use `git show 5ad1c26:<path>` to inspect the cited source.

**Reviewed December 1, 2026** · **Revision `5ad1c26`** · **33 findings**

The audit covers the tracked OpenShorts backend, dashboard, renderer, and deployment configuration. It includes error swallowing, unused code, integration wiring, database durability, memory and resource lifetime, and dashboard design. I treated “bd” as database and also checked for Beads tooling. The checkout had zero Beads markers in the text scan and no `.beads` directory at the repository root.

**Verification.** Regex screened 309 non-test source files and cross-referenced definitions and paths across 604 tracked text files. I read the surrounding control flow, registrations, entry points, and relevant tests. Twelve isolated Python, SQLite, and JavaScript checks verified selected findings with temporary fixtures and mocked dependencies. Dashboard ESLint passed with caching disabled. The verification scope was this checkout and those fixtures.

**Priority.** P1 covers material edit loss, incorrect publishing or metering, a stopped worker, or missing retention for sensitive media. P2 covers degraded behavior and durability or scaling gaps. P3 covers narrower defects, unused code, and design drift.

## Swallowed errors and failed operations

### 1. P1 · A failed autosave discards pending browser edits

`flushClipState` empties its pending map before sending the PUT. It ignores rejected promises and never reads the returned response. `apiFetch` returns non-402 HTTP errors normally, so a local busy response, an expired session, or a server failure drops the same pending payload as a network rejection. A later project reopen reads the last successfully persisted layers. An isolated check verified that both HTTP 409 and a rejected fetch empty the pending map without a retry. Autosave (`dashboard/src/App.jsx:492`) · API wrapper (`dashboard/src/lib/api.js:39`) · Local busy response (`local_projects.py:121`) · Reopen flow (`dashboard/src/App.jsx:719`)

### 2. P1 · The render proxy treats renderer rejection as success and commits the reservation

The submit and status proxies parse upstream JSON and return it without preserving the HTTP status. A valid JSON error from the renderer takes the normal FastAPI response path. Submit commits the managed reservation even when the payload has no render ID. An isolated check returned upstream 429 on submit and 404 on status. Both handlers returned their error dictionaries normally, and submit committed its reservation. Submit proxy (`app.py:10677`) · Status proxy (`app.py:10710`) · Renderer rejection paths (`render-service/src/server.ts:43`)

### 3. P1 · A transient local SQLite error can stop automation until restart

The local worker gets its lease and recovers queued work outside the loop’s handled tick. An error there exits the task. The lifespan starts the task once and awaits it at shutdown, while readiness checks the API’s stopping flag. Errors in the inner tick are caught without a log or worker-wide error status, so a repeated tick failure can also leave an apparently healthy service. An injected lease-time SQLite error exited the worker on its first attempt. Worker lease and loop (`local_automation.py:507`) · Worker startup (`app.py:4873`) · Readiness (`app.py:6056`)

### 4. P2 · A failed marketplace metrics check consumes a requested refresh

The worker can catch an observation failure, advance `metrics_checked_at`, and delete the pending refresh. The provider adapter can also return no observation after an HTTP error and take the same path. The ordinary 20-minute skip window then applies unless another refresh is queued. An injected timeout produced zero observations, consumed the refresh, and stamped the check time. Owner’s refresh button (`dashboard/src/components/MarketplaceNativeReview.jsx:62`) · Refresh endpoint (`local_campaign_rewards.py:975`) · Metrics adapter (`local_campaign_provider.py:267`) · Observation loop (`local_campaign_rewards.py:777`)

### 5. P2 · A transient social status error ends browser polling early

The social status endpoint returns `unknown` for provider request or JSON errors. The dashboard immediately stops when it sees that status, then reports that publishing may still be in progress. Later platform failures can miss the result screen even though the dashboard has a retry loop for failed HTTP responses. In a fixture, the first `unknown` ended polling before the next mocked response could return `completed`. Status endpoint (`app.py:11825`) · Poll loop (`dashboard/src/components/ResultCard.jsx:23`) · Displayed outcome (`dashboard/src/components/ResultCard.jsx:799`)

### 6. P2 · SaaSShorts can silently substitute a different actor

A selected actor URL can fail to download or resolve and leave `selected_actor_path` empty. The generation job still starts. With no cached actor image, the pipeline generates an actor from the text description, which can change the person shown and trigger an additional image-generation operation. Selection resolution (`app.py:13752`) · Generation configuration (`app.py:13796`) · Actor generation (`saasshorts.py:1371`)

### 7. P2 · History and UGC Gallery mask partial load failures

History surfaces a failure from `/api/history`, while a rejected `/api/projects` request quietly leaves the project map empty. Clips can still display with their reopen actions missing. UGC Gallery maps failed HTTP responses to empty lists and ignores rejected requests. The avatar tab marks itself loaded even on failure, so switching tabs within the same visit leaves the empty state in place. History requests (`dashboard/src/components/HistoryTab.jsx:19`) · Reopen action (`dashboard/src/components/HistoryTab.jsx:94`) · UGC fetches (`dashboard/src/components/UGCGallery.jsx:17`) · UGC empty states (`dashboard/src/components/UGCGallery.jsx:75`)

### 8. P2 · The output size cap can count a failed deletion as freed space

The size-cap sweep deletes with `ignore_errors=True`, evicts the in-memory job, subtracts the old size, and logs a purge. A permission or filesystem error can therefore leave the files consuming disk while the loop believes it is under the cap. The age-based sweep also evicts its memory record after a best-effort removal. Size-cap sweep (`app.py:3372`) · Unconditional bookkeeping (`app.py:3400`) · Age sweep (`app.py:3284`)

### 9. P3 · The edit dialog loses the server’s readable error detail

The legacy edit branch parses a JSON error and throws its detail inside the same `try`. Its catch immediately replaces that exception with the raw response text. The edit banner can display a JSON envelope where the API supplied a readable message. Error parsing (`dashboard/src/components/ResultCard.jsx:503`) · Edit banner state (`dashboard/src/components/ResultCard.jsx:522`)

## Unused and unwired code

### 10. P3 · The old clip gallery has no live route or dashboard entry point

The `Gallery` import and tab body are commented out. Its `GalleryCard` child is reachable through that subtree alone, and its only backing endpoint, `/api/gallery/clips`, is also commented out. The active UGC Gallery is a separate surface with its own endpoints. Commented import (`dashboard/src/App.jsx:10`) · Commented tab (`dashboard/src/App.jsx:2432`) · Gallery component (`dashboard/src/components/Gallery.jsx:1`) · Commented route (`app.py:13085`) · Active UGC view (`dashboard/src/App.jsx:2349`)

### 11. P1 · Browser-only edits can be missing from reopened playback and published clips

The live edit path swaps playback to a Remotion blob. After reopening, the card restores the layer settings and initializes its player with the server file. The mount path leaves those layers unapplied to playback. The social request sends the job and clip IDs, and the API uploads the on-disk file selected from the job result. That can publish a version missing the previewed browser-only captions, hook, or effects. Initial player URL (`dashboard/src/components/ResultCard.jsx:127`) · Restored layers (`dashboard/src/components/ResultCard.jsx:366`) · Browser composition (`dashboard/src/components/ResultCard.jsx:413`) · Social request (`dashboard/src/components/ResultCard.jsx:754`) · File sent by API (`app.py:11740`)

### 12. P2 · The dashboard never uses the server Remotion renderer as a fallback

Self-hosted Compose provides a renderer and FastAPI proxies its submit and status endpoints. The first-party dashboard, CLI, and MCP source contain zero consumers of those proxy routes. ResultCard renders its browser-only layers with WebCodecs. On the effects path a renderer failure reaches the outer error handler before the legacy FFmpeg path. That FFmpeg branch covers missing effects and clips already requiring server editing. Compose renderer (`docker-compose.yml:27`) · Render API (`app.py:10677`) · Browser renderer (`dashboard/src/lib/renderInBrowser.js:18`) · Effects and fallback branches (`dashboard/src/components/ResultCard.jsx:467`) · Outer error handler (`dashboard/src/components/ResultCard.jsx:522`)

### 13. P3 · One native transfer branch has no caller

The campaign runner’s optional `transfer_batch` argument is never supplied by a repository caller, so the associated branch in its tick remains dormant. Automatic transfers have a live implementation through the separately scheduled `Payments.auto_tick` worker. Dormant constructor option (`local_campaign_rewards.py:551`) · Guarded branch (`local_campaign_rewards.py:609`) · Worker construction (`app.py:14050`) · Scheduled payment worker (`app.py:14025`) · Active implementation (`local_marketplace_payments.py:741`)

### 14. P1 · The documented thumbnail and actor media retention settings have no implementation

The environment sample and retention document name dedicated thumbnail and actor timers and sweeps. The source contains neither named sweeper nor consumption of either timer. Generic age and size sweeps explicitly skip the thumbnails directory. Uploaded actor photos now land in separate `saas_actors_…` directories, so general output retention governs them when enabled. The configured last-download thumbnail expiry and dedicated actor expiry are unavailable in this checkout. Environment settings (`.env.example:161`) · Documented retention (`docs/compliance/retencion.md:20`) · Thumbnail age exclusion (`app.py:3284`) · Output cap exclusion (`app.py:3384`) · Actor storage (`app.py:13235`)

### 15. P2 · The environment sample advertises deployment controls the shipped launcher does not apply

The sample names `rate_limit.py` and four `RATE_LIMIT_*` variables. The module and readers for those variables are absent from the tracked runtime. The sample also offers `HSTS_HEADER`, with no repository runtime reader. The shipped `serve.py` launcher supplies a fixed forwarded-IP setting via CLI, which takes precedence over the sample’s narrower `FORWARDED_ALLOW_IPS` value. Endpoint-specific limits still exist, for example for magic-link attempts. Deployment-layer behavior was outside the repository verification scope. Environment sample (`.env.example:167`) · Container entry point (`Dockerfile:200`) · Launcher (`serve.py:24`) · Existing auth limit (`cloud/auth.py:295`)

### 16. P3 · Light-source cache expiry relies on use

`prune_light` has no caller in the checkout. Write-time pruning still runs because `store_light` enters the light cache context before calling `store`, and a lookup drops the expired entry it touches. An untouched expired light copy can remain on disk until another light write or a lookup of that entry. Expiry check (`source_cache.py:193`) · Write-time prune (`source_cache.py:312`) · Light wrappers (`source_cache.py:628`)

### 17. P3 · Several definitions and assignments have no production reader

The symbol scan found the following examples after checking entry points and references. Public helpers may still have consumers outside this checkout.

| Evidence | Definitions |
| --- | --- |
| Python definitions with no in-repository reference beyond their own declaration | `get_db` (`cloud/database.py:162`), `has_topup_credit_sync` (`cloud/metering.py:893`), `_grow` (`facecam.py:326`), `in_split` (`layout_ranges.py:166`), `generate_srt_from_script` (`saasshorts.py:1159`), `truncate_ip` (`security_utils.py:17`) |
| Python definitions whose direct references are in tests or documentation | `compact_words` (`clip_selection.py:347`), `disposable_count` (`cloud/email_policy.py:68`), `_archived_twins` and `_superseded_names` (`cloud/videos.py:65`), `_persistent_face` (`facecam.py:93`), `reset_encoder_cache` (`ffmpeg_utils.py:250`), `friendly_log_line` (`log_view.py:80`), `panel_filtergraph` and `detect_panel_scenes` (`panel_layout.py:186`), `overlapping_width` (`screencast_layout.py:184`), `ball_detector` (`sports_framing.py:53`), `parse_helix_duration` (`twitch_signals.py:54`) |
| Dashboard exports with no repository consumer | `CITED_STATS` (`dashboard/seo/data.js:955`), `CATEGORIES` (`dashboard/src/lib/consent.js:26`), `getConsentRecord` (`dashboard/src/lib/consent.js:81`), `onConsentChange` (`dashboard/src/lib/consent.js:100`), `downloadBlobUrl` (`dashboard/src/lib/renderInBrowser.js:67`) |
| Assignments with no later read in the relevant function | `frame_bytes` in active-speaker analysis (`active_speaker.py:254`), `loop` in the estimate handler (`app.py:6827`), `mem_clips` and the first `url` assignment in the ZIP handler (`app.py:8191`), `user_id` in fallback profile listing (`app.py:11941`), `loop` in the thumbnail probe (`app.py:12348`), `caption` in gallery card generation (`app.py:13458`), `shadow_blur` in hook rendering (`hooks.py:282`) |

## Database and durable state

### 18. P2 · Local SQLite reads reserve the only writer slot

`Store.get` and `Store.all` enter the same `BEGIN IMMEDIATE` transaction as writes. Several async routes call the synchronous store inline, including the local automation overview. A competing write transaction can make a reader wait at SQLite’s busy timeout while occupying the event loop. In a WAL fixture a plain SELECT completed during a write transaction, while `Store.get` waited for that transaction to finish. Store transaction and busy timeout (`local_store.py:80`) · Read methods (`local_store.py:121`) · Async overview (`local_automation.py:595`)

### 19. P2 · A busy workflow can hide another workflow’s run history

The per-workflow runs endpoint reads the most recently updated 500 runs across the whole store and filters by workflow ID afterward. With 500 newer runs belonging to another workflow, a workflow can return an empty history even though its own runs remain stored. A SQLite fixture reproduced that exact result. Default store limit (`local_store.py:129`) · Runs endpoint (`local_automation.py:642`)

### 20. P2 · Local worker scans grow with all retained records

The generic table is indexed by collection and ID. The automation worker reads and decodes all runs for reconciliation. Generated-queue processing reads and sorts the full collection on each pass through the queue. The marketplace metrics tick loads all earnings and native posts before applying its per-tick limit. In a fixture, SQLite used a temporary sort for `ORDER BY updated DESC`. The amount of work spent finding eligible records grows with retained history. Store schema and listing (`local_store.py:94`) · Run reconciliation (`local_automation.py:421`) · Queue selection (`local_automation.py:466`) · Metrics selection (`local_campaign_rewards.py:777`)

### 21. P2 · Cloud readiness can turn green after a required schema change fails

The additive migration loop catches every exception and proceeds after printing a warning. A locked or failed required column change can therefore leave the API serving with a schema that a handler cannot use. The startup sequence reports the database as ready and the readiness endpoint checks the process’s stopping state. The checked-in Alembic directory contains configuration and a template with zero revision scripts. A mocked migration failure logged a warning, tried the next step, and returned normally. Additive migration loop (`cloud/database.py:134`) · Cloud startup (`cloud/__init__.py:85`) · Readiness (`app.py:6056`) · Alembic configuration (`alembic.ini:1`)

### 22. P2 · The PostgreSQL backup runbook depends on a missing script

The runbook’s install, dry-run, and schedule commands point to `ops/pg_backup.sh`. The tracked `ops/` directory contains just the README, so the backup and rotation procedure cannot be installed from a fresh checkout as written. The audit verified the repository artifact, with production backup operation outside its scope. Install command (`ops/README.md:25`) · Dry run and schedule (`ops/README.md:53`) · Retention reference (`docs/compliance/retencion.md:69`)

### 23. P2 · Cloud History has fixed list limits with no way to fetch older pages

Projects are capped at 200 and saved videos at 500. The endpoints accept no cursor, and the UI builds groups solely from returned videos. Projects beyond the project cap can lose their reopen action while some of their clips still appear, and older video rows can disappear entirely from the library view. Cloud project listing (`cloud/videos.py:470`) · Cloud history (`cloud/videos.py:532`) · Browser grouping (`dashboard/src/components/HistoryTab.jsx:32`) · Reopen render condition (`dashboard/src/components/HistoryTab.jsx:94`)

### 24. P2 · Reposting a clip replaces the learning system’s analytics link

Learning stores one request ID per clip example. A repost overwrites the ID and retains the earlier view count. Later metrics for the first post stop matching, while metrics for the second post must exceed the stored count before it changes. A temporary learning database reproduced the second ID paired with the first post’s views and discarded a later update for the first post. Learning post upsert (`learning.py:142`) · Metrics matching (`learning.py:152`)

## Memory and resource lifetime

### 25. P2 · Replaced browser render blobs can accumulate in one tab

Each Remotion render registers a new MP4 object URL. The clip card stores it as the current player URL, and neither replacing the preview nor unmounting the card revokes that URL. The download function revokes the separate URL it creates for the download. In a JavaScript fixture the first of two consecutive preview URLs remained resolvable after playback switched to the second. Blob creation (`dashboard/src/lib/renderInBrowser.js:60`) · Playback replacement (`dashboard/src/components/ResultCard.jsx:413`) · Download-specific cleanup (`dashboard/src/components/ResultCard.jsx:211`)

### 26. P2 · One self-hosted History visit walks and materializes the whole library twice

The dashboard fetches `/api/projects` and `/api/history` at mount. Both local async handlers synchronously traverse the output directory and read full project metadata, clip information, and saved editor state. They build and sort the full project list before projecting it into the response. On installations that keep projects until deletion, request cost and temporary memory can rise with the entire library and run on the API event loop. Dashboard requests (`dashboard/src/components/HistoryTab.jsx:19`) · Project materialization (`local_projects.py:28`) · Local listing routes (`local_projects.py:83`) · Default retention contract (`docs/self-hosted-creator-workflows.md:8`)

### 27. P2 · Thumbnail, publish, and owner maps outlive their useful records

Thumbnail sessions can retain transcripts, segments, and conversation. Account erasure removes an owner’s sessions, but regular cleanup has no age-based eviction for them. Thumbnail publish results, render owners, and immediate social-post owners are added to process maps with no normal retirement or size cap. The renderer service separately limits its own job map to 100 entries, so API ownership can outlive the underlying renderer status. Restart also loses the API-only ownership mapping while an upstream operation can still exist. Thumbnail allocation (`app.py:12480`) · Account erasure cleanup (`app.py:4640`) · Publish results (`app.py:13020`) · Render ownership (`app.py:10695`) · Social ownership (`app.py:11604`) · Renderer’s bounded history (`render-service/src/server.ts:68`)

### 28. P2 · The SaaSShorts expiry order keeps purged jobs in memory

Cleanup deletes old job directories before running the SaaSShorts memory sweep. The latter requires the output directory to exist, so it skips the terminal records whose directories were just deleted. SaaSShorts status can continue returning their logs and media URLs. A temporary-directory check reproduced the directory disappearing while its completed record remained in `saas_jobs`. Cleanup order (`app.py:3440`) · Memory expiry condition (`app.py:3466`) · SaaSShorts status (`app.py:13877`)

### 29. P2 · Per-project locks and idle account buckets are never retired

The restore, rerender, scenes, and source-fetch paths allocate locks per job ID. The project deletion path removes the job and media cache record while those lock maps retain their keys. Several account throttles also prune timestamps only when that same account returns. These long-lived containers grow with distinct jobs and accounts, independently of the size of the currently active workload. Source lock (`app.py:8022`) · Restore lock (`app.py:8254`) · Delete cleanup (`app.py:8299`) · Edit and scene locks (`app.py:9602`) · Editor account bucket (`app.py:355`) · Social account bucket (`app.py:11628`)

### 30. P2 · Learning refits reread all outcomes and can collide when saving

Each self-host learning event can start a daemon thread. A refit reads all viewed and approved rows into memory, builds NumPy arrays, and writes the same `model.partial` filename. The database lock protects the reads, then releases before fitting and publication. The learning table has no automatic history bound in the reviewed code. Two synchronized refits in an isolated test reached the common temporary filename, and one failed while publishing its result. Learning dispatch (`app.py:12089`) · Database lock and schema (`learning.py:92`) · Whole-history refit and model publication (`learning.py:203`)

### 31. P3 · Clip downloads buffer the whole file despite the progress reader

The progress-enabled download reads chunks into an array, then builds a Blob from the entire array. Its fallback also materializes the complete response as a Blob. Reporting progress therefore leaves client memory proportional to clip size, especially alongside retained preview blobs or concurrent downloads. Download loop (`dashboard/src/components/ResultCard.jsx:174`)

## Dashboard design and accessibility

### 32. P2 · Modal markup lacks a complete keyboard and accessible-name path

The shared modal sets `role="dialog"` and `aria-modal`. Its optional heading has no programmatic connection to the dialog. The shell lacks initial focus, focus containment and restoration, and a shared Escape handler. The reframe editor uses a separate overlay with no dialog role and an icon-only close button without an accessible label. Shared shell (`dashboard/src/components/ui/Modal.jsx:23`) · Modal heading (`dashboard/src/components/ui/Modal.jsx:44`) · Reframe overlay (`dashboard/src/components/ReframeEditor.jsx:146`) · Design contract (`design.md:107`)

### 33. P3 · Two active UI surfaces use backdrop blur against the design contract

The mobile dashboard bottom navigation uses `backdrop-blur-sm`, and the landing page’s floating link form uses `backdrop-blur`. These are active classes in the dashboard and landing page covered by the no-backdrop-blur rule. Design rule (`design.md:130`) · Mobile navigation (`dashboard/src/App.jsx:1787`) · Landing form (`dashboard/src/Landing.jsx:1183`)

## Regex evidence

The first pass used Git’s tracked-file inventory and Python’s regular expressions. The fallback and local-assignment counts also use Python syntax trees to confirm handler bodies and detect reads. “One source hit” means one identifier occurrence in non-test runtime source. It can include registrations, indirect consumers, and callbacks. Counts overlap. The line indexes below are screening evidence for this revision.

| Search family | Candidates | Files |
| --- | ---: | ---: |
| Python bare, `Exception`, or `BaseException` handlers | 497 | 85 |
| Python handlers whose sole statement is `pass`, `continue`, or `break` | 218 | 71 |
| Python handlers returning only a literal or an empty result | 234 | 76 |
| Python `suppress(…)` or `ignore_errors=True` | 52 | 12 |
| JavaScript and TypeScript empty catches or literal promise fallbacks | 133 | 45 |
| Python module-level empty collections or queues | 73 | 20 |
| `fetchall`, `read_bytes`, `BytesIO`, or `arrayBuffer` materialization | 21 | 12 |
| JavaScript and TypeScript object URL creation or cleanup | 20 | 11 |
| Python top-level declarations with one runtime identifier hit | 142 | 29 |
| JavaScript and TypeScript export declarations with one runtime identifier hit | 6 | 4 |
| JavaScript and TypeScript modules with no relative production importer | 3 | 3 |
| Python local assignment candidates before scope review | 11 | 4 |
| Source marker lines such as `TODO`, `FIXME`, or `placeholder` | 74 | 37 |
| Beads and `bd` tool markers | 0 | 0 |

<details>
<summary>Representative regexes and interpretation</summary>

~~~text
Python broad except     (?m)^[ \t]*except(?:[ \t]+(?:Exception|BaseException)(?:[ \t]+as[ \t]+\w+)?)?[ \t]*:
Python direct discard   (?m)^(?P<i>[ \t]*)except(?:[ \t]+[^:\n]+)?[ \t]*:[ \t]*(?:#[^\n]*)?\n(?:[ \t]*(?:#[^\n]*)?\n)*(?P=i)[ \t]+(?:pass|continue|break)[ \t]*(?=#|\n|$)
Python suppression      \b(?:contextlib\.)?suppress\s*\([^()\n]+\)|\bignore_errors\s*=\s*True\b
JS direct discard       \bcatch(?:\s*\([^)]*\))?\s*\{\s*(?:(?://[^\n]*\n|/\*[\s\S]*?\*/)\s*)*\}
JS promise fallback     \.catch\(\s*\([^)]*\)\s*=>\s*(?:\{\s*(?:(?://[^\n]*\n|/\*[\s\S]*?\*/)\s*)*\}|null\b|undefined\b|\[\s*\]|\(\s*\{\s*\}\s*\))\s*\)
Definition lookup       (?m)^(?:(?:async )?def|class)\s+([A-Za-z_]\w*)\s*[(\x40:]  then  \b<escaped name>\b
Export lookup           (?m)^export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let|type|interface)\s+([A-Za-z_]\w*)
Local assignment        ^[A-Za-z_]\w*\s*=  with follow-up inspection of scope and reads
Memory materialization  \b(?:fetchall|read_bytes|BytesIO|arrayBuffer)\s*\(
Blob lifecycle          \b(?:createObjectURL|revokeObjectURL)\s*\(
Environment sample      (?m)^#?[ \t]*([A-Z][A-Z0-9_]+)=  then  \b<escaped name>\b
Disabled registration   ^[[:space:]]*(//|#)[[:space:]]*(import |@(app|router)\.)
Backdrop classes        \bbackdrop-blur(-[[:alnum:]_-]+)?\b
Beads integration       (?<![\w])(?:\.beads\b|BEADS_DIR\b|BEADS_DB\b|[Bb]eads\b|bd\s+(?:init|list|sync|ready|doctor|show|create)\b)
~~~

Empty catches around autoplay, missing-file cleanup, and best-effort analytics were common expected matches. Identifier occurrences also miss indirect entry points. For example, the scanner found a single occurrence of `seoPlugin`, and Vite imports that default export under the name `seo`. The dashboard and Remotion each have an entry point supplied by HTML or build configuration. `audio_track_seen` is read in the outer scope of the function that assigns it. Global assignments and side-effectful calls that happen to store an unread return value also need a scope check. Autoplay handling (`dashboard/src/components/ProcessingAnimation.jsx:40`) · Vite registration (`dashboard/vite.config.js:1`) · Dashboard entry point (`dashboard/index.html:358`) · Remotion entry point (`render-service/src/bundle.ts:11`) · Outer-scope read (`main.py:1977`)

</details>

<details>
<summary>Python handler, fallback, and suppression matches</summary>

| File | Broad handler | Direct discard | Literal fallback | Suppression |
| --- | ---: | ---: | ---: | ---: |
| `active_speaker.py:87` | — | — | 87 | — |
| `analysis_checkpoint.py:21` | — | 58 | 21 | — |
| `app.py:157` | 157, 392, 402, 667, 765, 781, 847, 913, 1108, 1243, 1272, 1380, 1403, 1475, 1487, 1566, 1606, 1740, 1856, 1900, 1953, 2052, 2120, 2327, 2349, 2411, 2467, 2476, 2549, 2645, 2656, 2678, 2702, 2744, 2791, 2796, 3044, 3318, 3436, 3489, 3656, 3686, 3704, 3740, 3842, 3877, 3926, 4061, 4097, 4132, 4185, 4214, 4253, 4284, 4337, 4365, 4377, 4425, 4452, 4494, 4516, 4533, 4569, 4668, 4680, 4946, 5103, 5468, 5494, 5540, 5593, 5765, 5781, 6019, 6224, 6394, 6440, 6446, 6458, 6517, 6548, 6620, 6835, 7113, 7126, 7289, 7309, 7391, 7605, 7764, 7999, 8233, 8298, 8531, 8560, 8698, 8761, 8774, 9036, 9113, 9213, 9267, 9307, 9351, 9913, 10091, 10137, 10162, 10342, 10373, 10386, 10600, 10705, 10728, 10822, 10849, 11051, 11088, 11157, 11361, 11485, 11514, 11620, 11688, 11820, 11848, 11976, 12096, 12229, 12351, 12361, 12382, 12389, 12424, 12476, 12530, 12604, 12649, 12780, 12888, 12921, 12967, 13065, 13202, 13252, 13301, 13312, 13394, 13665, 13776, 13861, 13864, 13905, 14002, 14032 | 157, 541, 781, 913, 1234, 1508, 1589, 1863, 2237, 2654, 2666, 2678, 2744, 2791, 2796, 3105, 3149, 3199, 3272, 3298, 3318, 3357, 3368, 3394, 3436, 3478, 3918, 4004, 4365, 4551, 4616, 4626, 4751, 4946, 5426, 5457, 5468, 5593, 5725, 6446, 6659, 6703, 6718, 7440, 7552, 7561, 7573, 7764, 8921, 9113, 10342, 10439, 12361, 12394, 12439, 13776, 13905, 14032 | 445, 1356, 1373, 1566, 2079, 2325, 2374, 2476, 2757, 2939, 3174, 3264, 3328, 3529, 3557, 3997, 4090, 4148, 4494, 4668, 5080, 5507, 5540, 5781, 5799, 6201, 6266, 6548, 6831, 7617, 7624, 7633, 7650, 8558, 10638, 11620, 11848 | 544, 3303, 3404, 4547, 4882, 5708, 5713, 6017, 6519, 8222, 8410, 8429, 8433, 8442, 9216, 9270, 9310, 9354, 11253, 11255, 11364 |
| `broll.py:98` | 98 | 125 | — | — |
| `burned_subtitles.py:75` | 138 | 75 | — | — |
| `candidate_review.py:32` | 137 | — | 32 | — |
| `channel_watch.py:187` | 200, 220 | — | 187 | — |
| `chat_hype.py:44` | — | — | 44 | — |
| `chat_recorder.py:183` | — | 183, 225 | — | — |
| `clean_twin.py:72` | — | — | 72, 103 | — |
| `cli/openshorts_cli.py:64` | 64 | — | — | — |
| `clip_selection.py:107` | — | — | 107, 150, 267, 433, 439 | — |
| `cloud/account.py:218` | 218, 331, 347, 359, 367, 394, 400, 405 | 394, 405 | — | — |
| `cloud/alerts.py:197` | 197, 514, 585, 641, 695, 706, 730 | 244, 276, 641, 706 | 585 | — |
| `cloud/analytics.py:71` | 71 | 71, 94 | 110 | — |
| `cloud/auth.py:66` | 66, 216, 364, 585 | — | 66, 216, 585 | — |
| `cloud/autopilot.py:121` | 198, 357, 412, 431, 592, 646, 720, 733, 796, 838, 921 | — | 121, 384, 412, 431, 532, 646, 731, 1025 | — |
| `cloud/billing.py:248` | 248, 287, 396, 447, 484, 519, 526, 554, 582, 828 | 348 | 519, 526, 836, 878 | — |
| `cloud/cancellation.py:200` | 200, 231, 276, 326, 360, 393 | — | — | — |
| `cloud/config.py:201` | — | — | 201 | — |
| `cloud/database.py:147` | 147 | — | — | — |
| `cloud/digest.py:31` | 129, 144, 172 | 129 | 31, 170 | — |
| `cloud/email_policy.py:36` | 147, 166, 199 | 36, 147, 164 | 166 | — |
| `cloud/emails.py:44` | 44 | — | — | — |
| `cloud/evidence.py:46` | 46, 50, 64, 85 | 120 | — | — |
| `cloud/geoip.py:88` | 105, 135, 214, 249 | 191, 221 | 88, 105, 126, 147, 231, 247 | — |
| `cloud/lifecycle.py:233` | 233, 282 | — | 280 | — |
| `cloud/log_archive.py:66` | 66, 106, 133, 152, 179, 190, 292, 313, 335, 372 | 66, 106, 133, 164, 190, 276, 285, 372 | 152, 179, 313 | — |
| `cloud/marketing.py:87` | 87 | 87 | — | — |
| `cloud/mcp_oauth.py:106` | — | — | 106, 261 | — |
| `cloud/media_redirect.py:112` | 112 | — | — | — |
| `cloud/metering.py:140` | 302, 351, 395, 413, 522, 553, 1147, 1183 | 395, 413, 620, 647, 1181 | 140, 564 | — |
| `cloud/oauth.py:60` | 101 | — | 60 | — |
| `cloud/owner_cache.py:110` | 110 | 110, 146 | 156 | — |
| `cloud/proxy_ledger.py:47` | 47, 100, 108, 139, 160, 187, 233 | 139, 187 | 47, 57, 65, 108, 233 | — |
| `cloud/queue_mode.py:106` | 167, 174, 346 | 245 | 106, 174 | — |
| `cloud/queue_watch.py:531` | 727 | — | 531, 725 | — |
| `cloud/source_archive.py:102` | 146, 162, 168, 174, 184, 192, 232, 262, 308 | 174, 265 | 102 | — |
| `cloud/static_proxy_budget.py:60` | 187 | 60, 83, 140 | 68, 104 | — |
| `cloud/support_ops.py:180` | 440, 688, 1147, 1154 | 207 | 180 | — |
| `cloud/usage_events.py:58` | 58, 87, 131 | 131 | 58 | — |
| `cloud/videos.py:145` | 145, 151, 233, 238, 600, 649, 662, 716, 722, 747 | 745 | 342 | — |
| `composition_check.py:93` | 173, 183 | — | 93 | — |
| `cue_effects.py:65` | — | 65 | — | — |
| `edit_builder.py:55` | — | 55 | — | — |
| `editor.py:48` | 48, 83, 145, 156, 286, 449, 476 | 286 | 409 | — |
| `endcard.py:112` | 112 | 136 | — | — |
| `export_quality.py:28` | — | — | 28, 71 | — |
| `facecam.py:71` | — | — | 71, 379, 448 | — |
| `fdlimit.py:31` | — | 38 | 31 | — |
| `ffmpeg_utils.py:136` | 136, 204, 428, 460 | 141 | 202, 204, 428 | — |
| `file_hosts.py:24` | 24, 47 | — | 24 | — |
| `free_tools.py:139` | 406, 670, 849, 861, 914 | 422, 849 | 139, 503, 861 | — |
| `front_proxy.py:175` | 175 | 189 | — | — |
| `gemini_worker.py:293` | 293, 554, 612 | 293, 554 | — | — |
| `gpu_burn.py:64` | 64 | — | 64, 108 | 202 |
| `gpu_decode.py:50` | 66, 97 | — | 50, 201 | — |
| `gpu_render.py:351` | — | 351, 377 | — | 444 |
| `highlight_signals.py:49` | — | — | 49 | — |
| `hook_grounding.py:49` | 49, 189 | — | 49 | — |
| `hook_placement.py:103` | 218, 252 | 103, 136 | 218 | — |
| `hooks.py:85` | 85, 90, 204, 312, 646, 736, 762 | 85, 90 | 841, 850 | — |
| `hype_engine.py:465` | — | 465 | — | — |
| `hype_judge.py:275` | 275, 323, 437 | 317 | — | — |
| `jsonfile.py:40` | 40 | 43 | — | — |
| `layout_picker.py:151` | 297 | 161 | 151, 176 | — |
| `layout_ranges.py:50` | — | 50, 92, 115, 183 | 61, 72 | — |
| `learning.py:248` | — | — | 248 | — |
| `light_source.py:100` | — | 100 | 308, 320, 366, 373 | — |
| `livestream.py:99` | 188, 238, 341, 403 | 644 | 99, 219, 403, 581 | — |
| `local_automation.py:357` | 357, 375, 462, 498, 501, 554, 559 | 559 | — | — |
| `local_campaign_provider.py:261` | — | — | 261, 270 | — |
| `local_campaign_rewards.py:619` | 619, 660, 666, 677, 708, 757, 772, 795, 810 | 619, 666, 795, 810 | — | — |
| `local_endcard_assets.py:63` | 63 | — | — | — |
| `local_generation.py:220` | 297 | 297 | 220 | — |
| `local_image_service.py:85` | 85 | — | — | — |
| `local_marketplace_payments.py:62` | 247, 271, 339, 397, 408, 415, 435, 501, 564, 581, 683, 757 | 62 | — | — |
| `local_marketplace_public.py:162` | — | — | 162 | — |
| `local_projects.py:34` | — | 55, 71, 93 | 34 | — |
| `local_public_boundary.py:27` | — | — | 27 | — |
| `local_store.py:76` | 101 | 76 | — | — |
| `main.py:708` | 708, 748, 1017, 1055, 1211, 1275, 1422, 1431, 1642, 1731, 1826, 1885, 2060, 2188, 2194, 2281, 2299, 2339, 2472, 2553, 2567, 2802, 2827, 2882, 2944, 2954, 2977, 3007, 3036, 3084, 3386, 3522, 3600, 3631, 3860, 4000, 4023, 4138, 4363, 4532, 4547 | 791, 823, 849, 869, 1009, 1042, 1058, 1211, 1422, 1431, 1618, 2060, 2952, 2977, 3146, 3522, 3735, 3738, 3867, 4111 | 708, 735, 748, 956, 1084, 1332, 1338, 2867, 3937 | 1271, 1279, 1380, 2741, 3614, 3948, 3962, 4244, 4563 |
| `mcp_server.py:491` | 491, 592, 770, 892 | — | 592, 768, 770 | — |
| `mcp_stdio.py:106` | 106 | 120 | — | — |
| `media_auth.py:67` | — | — | 67, 119, 173, 179, 200 | — |
| `media_library_routes.py:37` | 37 | — | — | 41 |
| `music.py:38` | 63 | 38 | — | — |
| `pro_mode.py:126` | 207, 597, 868, 918, 942 | 126, 568, 942 | — | — |
| `project_files.py:43` | 43 | — | — | — |
| `quality_probe.py:53` | 53, 129, 135 | 135 | — | — |
| `range_media.py:86` | — | 196, 230 | 86 | — |
| `recut.py:62` | 439 | 62, 241 | 154, 176 | 442 |
| `reframe_v2.py:157` | 157, 226, 748, 772, 1003 | 276, 301, 311 | — | 1200 |
| `remote_worker.py:105` | — | 391, 486, 496, 508, 624, 635, 690, 720, 728, 804 | 105, 112, 193, 386, 416, 441, 471, 490, 515, 557, 583, 591, 610, 780, 793, 847, 860 | — |
| `restoring_static.py:78` | 78, 95 | — | — | — |
| `s3_uploader.py:38` | 40, 179, 183, 272, 297, 349, 419, 466, 470 | — | 38, 40, 297 | — |
| `saasshorts.py:123` | 123, 227, 253, 632, 1066, 1461 | 123, 227 | — | — |
| `scene_detection.py:50` | 50, 211 | — | — | — |
| `screencast_layout.py:287` | 395 | 287 | — | — |
| `scripts/prepare_local_image_model.py:40` | — | — | — | 40 |
| `security_utils.py:29` | — | — | 29, 53 | — |
| `serve.py:38` | — | 58, 107 | 38 | — |
| `sfx.py:97` | — | — | 112 | 97 |
| `social_metrics.py:39` | — | — | 39, 59 | — |
| `source_cache.py:122` | 178, 233, 257, 296, 339, 393, 465, 554 | — | 122, 168, 233, 368, 443, 465, 492, 525, 542, 554, 567 | 179, 187, 218, 253, 299, 306, 308, 332, 500, 574, 579, 584, 616 |
| `sports_framing.py:70` | 70, 136 | — | — | — |
| `ssrf_guard.py:54` | — | — | 54 | — |
| `stock_media.py:60` | 143 | — | 60, 80, 192, 230 | — |
| `subtitles.py:75` | 75, 462, 919 | 75, 604 | 165, 919 | — |
| `thumbnail.py:53` | 53, 562, 711 | 562 | — | — |
| `transcribe_backends.py:134` | 134, 166, 232, 444, 718, 771, 850, 864, 1001, 1023, 1183, 1218, 1254, 1268, 1279, 1310, 1321 | 166, 444, 864, 884, 1001, 1066 | 232, 316, 474, 718, 958, 1218, 1254, 1268, 1279 | 757 |
| `translate.py:198` | — | 198 | — | — |
| `twitch_signals.py:45` | 241 | 75 | 45 | — |
| `verify_aesthetic.py:32` | 32 | — | — | — |
| `verify_hooks.py:28` | 28 | — | — | — |
| `video_looks.py:39` | 39 | — | — | — |
| `viral_edit.py:85` | 374 | 283 | 85, 260 | — |
| `watermarked.py:79` | — | 79, 86 | — | — |
| `worker.py:113` | 149, 282, 312, 339, 522, 539, 572, 582, 627 | 286, 419, 520, 582, 592 | 113, 149, 395 | 588 |
| `youtube_io.py:51` | — | 51 | — | — |
| `yt_account.py:150` | — | 171, 222, 279, 329, 392, 587 | 150, 162, 185, 203, 243, 264, 320, 341, 356, 371 | — |
| `yt_clients.py:103` | — | — | 103 | — |

</details>

<details>
<summary>JavaScript and TypeScript catch matches</summary>

| File | Direct fallback |
| --- | ---: |
| `dashboard/public/op1.js:1` | 1 (×3) |
| `dashboard/seo/landing-fallback.js:129` | 129 |
| `dashboard/seo/render.js:545` | 545 |
| `dashboard/src/App.jsx:121` | 121, 135, 147, 283, 507, 592, 775, 852, 884, 949, 1128, 1144, 1147, 1186, 1206, 1226, 1237, 1238, 1242, 1243, 1275, 1281, 2807, 2825 |
| `dashboard/src/Landing.jsx:409` | 409 |
| `dashboard/src/components/AccountPage.jsx:62` | 62, 74, 84, 93 |
| `dashboard/src/components/ApiKeysCard.jsx:44` | 44 |
| `dashboard/src/components/CancelPlanModal.jsx:70` | 70, 80 |
| `dashboard/src/components/ClipEditor.jsx:177` | 177, 198, 441, 503, 729, 736, 800, 818, 891, 950, 991, 1496 |
| `dashboard/src/components/ClipTutorial.jsx:103` | 103 |
| `dashboard/src/components/DeleteAccountCard.jsx:61` | 61 |
| `dashboard/src/components/GenerationEndCardEditor.jsx:46` | 46 |
| `dashboard/src/components/HistoryTab.jsx:29` | 29 |
| `dashboard/src/components/HookModal.jsx:419` | 419 |
| `dashboard/src/components/McpConnectCard.jsx:92` | 92 |
| `dashboard/src/components/MediaInput.jsx:54` | 54, 202, 213, 273 |
| `dashboard/src/components/OnboardingSurvey.jsx:74` | 74 |
| `dashboard/src/components/PlanChoiceModal.jsx:45` | 45 |
| `dashboard/src/components/PricingSection.jsx:73` | 73, 120 |
| `dashboard/src/components/ProcessingAnimation.jsx:33` | 33, 47 |
| `dashboard/src/components/ReframeEditor.jsx:245` | 245 |
| `dashboard/src/components/ResultCard.jsx:304` | 304, 346, 409, 783, 787 |
| `dashboard/src/components/SaaShortsTab.jsx:41` | 41, 120 |
| `dashboard/src/components/ScheduleWeekModal.jsx:155` | 155 |
| `dashboard/src/components/SourceCost.jsx:63` | 63 |
| `dashboard/src/components/SubtitleModal.jsx:271` | 271 |
| `dashboard/src/components/ThumbnailStudio.jsx:15` | 15, 228, 301 |
| `dashboard/src/components/TopUpModal.jsx:113` | 113, 143 |
| `dashboard/src/components/TrialUpgradeModal.jsx:23` | 23 |
| `dashboard/src/components/UGCGallery.jsx:22` | 22, 32 |
| `dashboard/src/components/WatermarkModal.jsx:21` | 21, 50, 55 |
| `dashboard/src/contexts/AuthContext.jsx:30` | 30, 81, 129, 134, 136, 155, 169, 212 |
| `dashboard/src/lib/analytics.js:75` | 75, 100, 111 |
| `dashboard/src/lib/api.js:36` | 36, 52, 80 |
| `dashboard/src/lib/attribution.js:18` | 18, 38, 52, 81 |
| `dashboard/src/lib/consent.js:44` | 44, 49, 55, 60, 62, 124, 126, 151 |
| `dashboard/src/lib/creatorMarketplace.js:11` | 11 |
| `dashboard/src/lib/hookDesigns.js:45` | 45 |
| `dashboard/src/lib/mediaToken.js:21` | 21, 40, 53, 66 |
| `dashboard/src/lib/pendingPlan.js:16` | 16, 23, 28 |
| `dashboard/src/lib/tabAfterLogin.js:19` | 19, 28 |
| `dashboard/src/main.jsx:47` | 47 |
| `dashboard/tools/common.js:18` | 18, 54, 85, 93 |
| `dashboard/tools/paste-link.js:109` | 109, 145 |
| `dashboard/tools/vertical.js:184` | 184, 210 |

</details>

<details>
<summary>State and materialization matches</summary>

| File | Module collections | Materialization | Object URL |
| --- | ---: | ---: | ---: |
| `app.py:331` | 331, 336, 355, 377, 560, 676, 693, 1021, 1023, 1024, 1025, 1033, 1034, 1211, 1451, 2197, 2292, 3008, 3014, 3795, 3796, 4066, 4662, 5000, 5003, 5548, 6602, 7517, 7518, 7782, 8254, 9604, 9608, 10610, 11607, 11628, 11656, 11862, 11988, 12182, 12668, 13133 | 8379, 8488, 11193 | — |
| `cloud/alerts.py:22` | 22, 220, 528, 529, 530, 531 | — | — |
| `cloud/auth.py:130` | 130 | — | — |
| `cloud/autopilot.py:107` | 107 | — | — |
| `cloud/billing.py:313` | 313 | — | — |
| `cloud/cancellation.py:110` | 110 | — | — |
| `cloud/email_policy.py:98` | 98 | — | — |
| `cloud/evidence.py:34` | 34 | — | — |
| `cloud/mcp_oauth.py:181` | 181 | — | — |
| `cloud/media_redirect.py:43` | 43, 44 | — | — |
| `cloud/metering.py:123` | 123, 131, 368 | — | — |
| `cloud/owner_cache.py:36` | 36, 92 | — | — |
| `cloud/queue_watch.py:84` | 84, 612 | — | — |
| `cloud/source_archive.py:63` | 63 | — | — |
| `cloud/videos.py:421` | — | 421 | — |
| `dashboard/src/App.jsx:785` | — | — | 785, 792 |
| `dashboard/src/components/ClipEditor.jsx:1001` | — | — | 1001, 1008 |
| `dashboard/src/components/GalleryCard.jsx:54` | — | — | 54, 61 |
| `dashboard/src/components/MediaInput.jsx:62` | — | — | 62, 70 |
| `dashboard/src/components/ProcessingAnimation.jsx:22` | — | — | 22, 24 |
| `dashboard/src/components/ResultCard.jsx:213` | — | — | 213, 220 |
| `dashboard/src/components/SaaShortsTab.jsx:953` | — | — | 953 |
| `dashboard/src/components/ThumbnailStudio.jsx:41` | — | — | 41, 340, 347 |
| `dashboard/src/lib/renderInBrowser.js:61` | — | — | 61 |
| `dashboard/tools/common.js:65` | — | — | 65, 70 |
| `dashboard/tools/vertical.js:182` | — | — | 182 |
| `ffmpeg_utils.py:414` | 414, 444 | — | — |
| `free_tools.py:284` | 284 | — | — |
| `gpu_decode.py:37` | 37, 195 | — | — |
| `learning.py:211` | — | 211, 212 | — |
| `local_automation.py:630` | — | 630 | — |
| `local_campaign_rewards.py:200` | — | 200, 390, 471, 483, 585 | — |
| `local_endcard_assets.py:52` | — | 52, 116 | — |
| `local_generation.py:173` | — | 173 | — |
| `local_image_service.py:57` | — | 57 | — |
| `local_marketplace_public.py:274` | — | 274 | — |
| `scene_detection.py:142` | 142 | — | — |
| `scripts/patch_legacy_protobuf.py:37` | — | 37 | — |
| `scripts/prepare_local_image_model.py:31` | — | 31 | — |
| `subtitles.py:431` | 431 | — | — |
| `thumbnail.py:598` | — | 598, 647 | — |
| `worker.py:133` | 133 | — | — |

</details>

<details>
<summary>Declarations, import graph, and local assignment candidates</summary>

| File | Candidate declarations or assignments |
| --- | --- |
| `app.py:5240` | `media_url` (5240), `issue_media_token` (5255), `ProcessRequest` (5311), `health_ready` (6057), `worker_claim` (6124), `worker_job` (6138), `worker_transcript` (6154), `worker_scenes` (6169), `worker_source` (6184), `worker_windows_ask` (6231) |
| `app.py:6253` | `worker_windows_state` (6253), `worker_window_file` (6273), `worker_log` (6328), `worker_file` (6337), `worker_done` (6388), `get_config` (6418), `put_upload` (6664), `delete_upload` (6695), `process_audio_tracks` (6773), `process_estimate` (6798) |
| `app.py:7673` | `get_status` (7673), `pause_discovery` (7802), `resume_discovery` (7816), `candidate_preview` (7923), `candidate_layout` (7944), `get_source_url` (8081), `get_source_video` (8116), `download_all_clips` (8171), `delete_project` (8261), `edit_clip` (8582) |
| `app.py:8876` | `get_clip_transcript` (8876), `export_clip_captions` (8938), `translate_clip_captions` (8974), `upload_broll_asset` (9180), `search_stock_videos` (9223), `import_stock_video` (9241), `upload_music_asset` (9277), `upload_endcard_asset` (9322), `get_clip_cue_sound` (9382), `delete_editor_asset` (9392) |
| `app.py:9441` | `get_clip_edl` (9441), `rerender_clip` (9612), `set_clip_mode` (9985), `get_clip_scenes` (10228), `reframe_clip` (10408), `proxy_render` (10678), `proxy_render_status` (10711), `generate_effects_config` (10738), `remove_subtitles` (11107), `preview_hook_design` (11181) |
| `app.py:11271` | `add_hook` (11271), `get_languages` (11396), `translate_clip` (11401), `get_publishing_settings` (11543), `save_publishing_settings` (11549), `social_post_status` (11827), `get_social_user` (11911), `social_pinterest_boards` (12027), `social_profile_analytics` (12037), `social_post_analytics` (12052) |
| `app.py:12102` | `learning_status` (12102), `social_total_impressions` (12114), `social_scheduled` (12255), `social_cancel_scheduled` (12264), `social_reschedule` (12284), `thumbnail_upload` (12444), `thumbnail_titles` (12706), `thumbnail_generate` (12786), `thumbnail_frames` (12896), `thumbnail_describe` (12933) |
| `app.py:13076` | `thumbnail_publish_status` (13076), `saasshorts_actor_upload` (13215), `saasshorts_actor_options` (13257), `saasshorts_video_gallery` (13306), `saasshorts_post_to_socials` (13328), `gallery_html_page` (13438), `video_html_page` (13540), `saasshorts_actor_gallery` (13658), `saasshorts_generate` (13682), `saasshorts_status` (13878) |
| `app.py:13893` | `saasshorts_voices` (13893) |
| `clip_selection.py:347` | `compact_words` (347) |
| `cloud/api_keys.py:98` | `create_key` (98), `revoke_key` (139) |
| `cloud/auth.py:274` | `request_magic_link` (274), `verify_magic_link` (398), `exchange_login_code` (465), `login_method` (520), `review_login` (530), `record_attribution` (591), `get_me` (629) |
| `cloud/autopilot.py:912` | `get_autopilot` (912), `put_autopilot` (945), `list_channel_videos` (1016), `run_now` (1048) |
| `cloud/billing.py:132` | `list_plans` (132), `create_checkout` (164), `end_trial` (269), `create_portal` (293), `list_invoices` (353), `stripe_webhook` (388) |
| `cloud/cancellation.py:220` | `accept_retention_offer` (220), `pause_subscription` (264), `unpause_subscription` (312), `resume_subscription` (350), `cancel_subscription` (380) |
| `cloud/database.py:162` | `get_db` (162) |
| `cloud/email_policy.py:68` | `disposable_count` (68) |
| `cloud/marketing.py:99` | `unsubscribe_get` (99), `unsubscribe_post` (104) |
| `cloud/mcp_oauth.py:155` | `protected_resource` (155), `authorization_server` (162), `register_client` (200), `client_info` (303) |
| `cloud/metering.py:893` | `has_topup_credit_sync` (893) |
| `cloud/oauth.py:68` | `google_login` (68) |
| `cloud/onboarding.py:86` | `answer_survey` (86) |
| `cloud/support_ops.py:332` | `find_users` (332), `get_user` (378), `get_activity` (502), `list_actions` (1027), `run_action` (1094) |
| `cloud/videos.py:65` | `_archived_twins` (65), `_superseded_names` (79), `save_project_state` (490) |
| `facecam.py:93` | `_persistent_face` (93), `_grow` (326) |
| `ffmpeg_utils.py:250` | `reset_encoder_cache` (250) |
| `free_tools.py:436` | `youtube_transcript` (436), `youtube_metadata` (889) |
| `layout_ranges.py:166` | `in_split` (166) |
| `log_view.py:80` | `friendly_log_line` (80) |
| `mcp_server.py:876` | `mcp_endpoint` (876), `mcp_get` (908) |
| `panel_layout.py:186` | `panel_filtergraph` (186), `detect_panel_scenes` (214) |
| `saasshorts.py:1159` | `generate_srt_from_script` (1159) |
| `screencast_layout.py:184` | `overlapping_width` (184) |
| `security_utils.py:17` | `truncate_ip` (17) |
| `source_cache.py:653` | `prune_light` (653) |
| `sports_framing.py:53` | `ball_detector` (53) |
| `twitch_signals.py:54` | `parse_helix_duration` (54) |
| `dashboard/seo/data.js:955` | `CITED_STATS` (955) |
| `dashboard/src/lib/consent.js:26` | `CATEGORIES` (26), `getConsentRecord` (81), `onConsentChange` (100) |
| `dashboard/src/lib/renderInBrowser.js:67` | `downloadBlobUrl` (67) |
| `dashboard/vite-plugin-seo.js:250` | `seoPlugin` (250) |
| `active_speaker.py:254` | `frame_bytes` (254) |
| `app.py:4810` | `cleanup_task` (4810), `worker_task` (4825), `loop` (6827), `mem_clips` (8192), `user_id` (11941), `loop` (12348), `caption` (13458), `SOURCE_RETENTION_SECONDS` (13924) |
| `hooks.py:282` | `shadow_blur` (282) |
| `main.py:1676` | `audio_track_seen` (1676) |

The relative import scan produced three entry point candidates after resolving extensionless paths and TypeScript’s emitted JavaScript paths. Orphaned gallery (`dashboard/src/components/Gallery.jsx:1`) · Dashboard HTML entry point (`dashboard/index.html:358`) · Remotion bundler entry point (`render-service/src/bundle.ts:11`)

</details>

<details>
<summary>Literal source-marker matches</summary>

| File | Marker line |
| --- | ---: |
| `app.py:12633` | 12633 |
| `cloud/support_ops.py:1155` | 1155 |
| `dashboard/seo/clip-tools.js:50` | 50 |
| `dashboard/seo/components.js:27` | 27, 31 |
| `dashboard/seo/data.js:135` | 135 |
| `dashboard/seo/landing-fallback.js:126` | 126 |
| `dashboard/seo/legal.js:340` | 340, 515, 951, 970, 1037, 1082, 1123, 1325, 1529 |
| `dashboard/seo/pages.js:1185` | 1185, 2597, 3110, 3318 |
| `dashboard/seo/render.js:476` | 476, 595 |
| `dashboard/seo/tools.js:147` | 147, 152, 179, 186, 644, 647 |
| `dashboard/src/App.jsx:2060` | 2060, 2120, 2178, 2952 |
| `dashboard/src/Landing.jsx:602` | 602, 1194, 1196 |
| `dashboard/src/components/ApiKeysCard.jsx:104` | 104 |
| `dashboard/src/components/AutopilotTab.jsx:496` | 496 |
| `dashboard/src/components/CancelPlanModal.jsx:265` | 265 |
| `dashboard/src/components/ClipEditor.jsx:496` | 496 |
| `dashboard/src/components/GeneratedAutomationPanel.jsx:317` | 317 |
| `dashboard/src/components/HookModal.jsx:219` | 219, 279, 377 |
| `dashboard/src/components/KeyInput.jsx:38` | 38 |
| `dashboard/src/components/LocalAutomationForm.jsx:157` | 157 |
| `dashboard/src/components/LocalProviderSetup.jsx:59` | 59 |
| `dashboard/src/components/LoginModal.jsx:135` | 135, 147 |
| `dashboard/src/components/MarketplaceOwnerSetup.jsx:54` | 54 |
| `dashboard/src/components/MarketplaceReferenceRecovery.jsx:20` | 20 |
| `dashboard/src/components/MediaInput.jsx:329` | 329, 568, 578, 588, 683 |
| `dashboard/src/components/OnboardingSurvey.jsx:114` | 114 |
| `dashboard/src/components/ResultCard.jsx:1254` | 1254, 1265 |
| `dashboard/src/components/SaaShortsTab.jsx:468` | 468, 486, 1012 |
| `dashboard/src/components/SourceCredit.jsx:52` | 52 |
| `dashboard/src/components/StockVideoSearch.jsx:45` | 45 |
| `dashboard/src/components/SubtitleModal.jsx:461` | 461, 580 |
| `dashboard/src/components/ThumbnailStudio.jsx:588` | 588, 661, 828, 1090 |
| `dashboard/tools/common.js:13` | 13 |
| `dashboard/vite-plugin-seo.js:242` | 242 |
| `endcard.py:177` | 177 |
| `gemini_worker.py:672` | 672 |
| `llm_backend.py:76` | 76 |

</details>

</details>
