# Creator workflow regression audit

This audit covers the creator, publishing, stream-discovery, and persistence changes in PR #216, including their framing and highlight-review foundation. It combines code review, fault injection, a disposable PostgreSQL database, synthetic FFmpeg exports, and browser interaction checks. Passing these checks establishes the tested behavior; it does not establish Ssemble quality parity or prove every external service works.

## Corrected failures

| Area | Failure and resulting correction |
| --- | --- |
| Pinterest | Posting offered Pinterest without its required board. Board discovery and membership validation now use the resolved owner profile. Manual posts, weekly scheduling, Autopilot, CLI and MCP carry the selected board. |
| Publishing errors | Validation errors inside the upload path lost their HTTP status. Preserve the status and refund a claimed free post on failure. |
| Source credits | Delayed settings reads could erase a typed draft, and reopening a dialog could reuse stale credit. Separate saved values from explicit overrides and inherit the current server setting when untouched. |
| X attribution | Link removal could leave a dangling source label. Send the credit URL on its own line and explain the provider account requirement in the posting controls. |
| Filtered clip IDs | Failed renders make array positions differ from source clip IDs. Resolve IDs in dashboard edits, weekly publishing, CLI/MCP summaries, backend edits/dubbing/effects, upgrades, downloads, and restored results. |
| Completed-session cache | Reloading a completed browser session could keep a stale result URL. Refresh it after auth settles, preserving an intervening local edit or newly opened job. |
| Repaired results | Repairing another clip could restore a generation filename over a saved edit. Prefer the persisted edit URL when rebuilding delivered results. |
| Gameplay timeline | A teaser-first canonical file is already edited. Preserve its immutable source EDL and map subsequent cuts onto its actual file clock; recover valid older maps from recorded metadata. |
| Short generated cuts | Generated and legacy short kept segments must remain editable without relaxing the minimum for new cuts. See the regression tests for the preserved-segment exception. |
| Music duration | A short original audio stream stopped the music bed early. Pad the voice stream to the video duration before mixing and ducking. |
| Overlay sync | Resetting main-video timestamps could move B-roll and bottom-panel video away from the original audio clock. Preserve main timestamps and align overlay clocks. |
| Cue sync | Sound mixing could pull delayed source audio into its lead-in. Preserve the original audio offset while mixing cues. |
| Caption position | Fast recuts and Pro edits dropped stored seam and caption-height anchors. Carry them through sidecar remapping and writes. |
| Caption toggle | Reopening an uncaptioned clip could enable captions on its next save. Initialize and track the toggle from the rendered caption state. |
| Transcript access | Hiding or losing the source monitor also hid retained words and disabled word-linked effects. Keep the transcript available and seek the corresponding clip frame. |
| Cold upgrade restore | Frozen metadata could resurrect a watermark after the durable served pointer had advanced to the clean twin. Reconcile authoritative project pointers into restored metadata. |
| Warm upgrade restore | Existing working files could retain the free-plan delivery guard after upgrade. Clear the marker when the authoritative project state is clean. |
| Metadata revisions | A newer snapshot could be ignored when its basename and video filename stayed the same. Track the restored metadata key and content hash. Preserve locally modified metadata while its upload is pending. |
| Overlapping saves | AI editing and dubbing did not share the other editor operations’ job lock. Serialize their complete metadata read/modify/write sequence. |
| Metadata-only saves | Source-credit updates uploaded an unversioned object instead of advancing the saved project snapshot. Use the same captured snapshot archive as video edits. |
| Asset deletion | Deleting a current asset could break older snapshots; retaining it could resurrect it on restore. Keep immutable remote media and record current deletion tombstones. |
| Partial restore | One failed download could release the restore lock while other download threads still wrote into its directory. Drain all downloads before cleanup, including cancellation. |
| Upgrade/upload race | An older marked snapshot finishing after payment could repoint history to a watermark. Reconcile marked edit archives against the owner’s current paid plan. |
| Upgrade/deletion race | Background clean-twin rendering/uploading lacked a project file lease. Hold it until both finish. |
| Highlight count and lengths | Hype review could ignore the requested clip count and silently clamp supported duration bands. Respect the configured bounds. |
| Candidate playback | Missing previews were advertised as playable. Publish only existing browser previews; an optional analysis-copy failure can still leave a playable manual-review candidate. |
| Judge trim bounds | A suggested trim could leave its staged preview range. Clamp it to the exact interval that was reviewed. |
| Channel watcher | A transport error could stop the watcher, while a lost accepted response could cause duplicate submission. Retry definite connection refusals and retain an unconfirmed claim for ambiguous responses. |
| Chat offsets | A later selected Twitch range attached the start of the original chat. Select the matching VOD-relative interval and preserve its timestamps. |
| Media coverage | Long audio could conceal a shorter video stream. Require the requested range to fit both streams, accounting for their start clocks. |
| Format resume | A newly available higher format could invalidate a still-available saved choice. Match pinned video/audio IDs against all usable refreshed formats. |
| Caption intros | Translated SRT omitted the intro duration, and an old translation could overwrite a new clip draft. Offset delivery exports and cancel/ignore responses from a closed or replaced modal. |
| Automation edits | Late checks could recreate a deleted workflow or overwrite a pause. Merge runtime fields only into the same saved revision and recheck before each claim. |
| Queue content | A later queued item could render an old script after editing/rescheduling during an earlier render. Claim the current approved record and check its current schedule transactionally. |
| Duplicate publishing | Concurrent completion checks could both schedule one run. Claim publishing with a transactional state change and hold uncertain external responses for reconciliation. |
| Local state | Native MCP and a container could clash over private state ownership. Separate OS-user state and permit an explicit private state root without changing project storage. |
| Local deletion | Foreign browser origins could delete self-hosted projects. Enforce local administrative peer, Host, and Origin checks on deletion. |
| Artwork references | A reusable library image could disappear before use, or a worker could omit it. Validate workflow references under the deletion lease, copy into each job before queuing, and keep artwork renders on the local host. |
| Generation look | Saved automation color settings were accepted without rendering them. Validate and persist the look, grade an editable derivative before overlays, and retain the ungraded original. |
| Native publishing | Immediate requests became expired schedules, client request UUIDs were confused with internal claims, and inbox drafts never resolved. Preserve scheduling intent, use internal profile-bound claims, recheck public analytics, and start uncertain publication clocks at an explicitly labelled first public confirmation. |
| Public campaign eligibility | Key rotation, hidden campaigns, or stale observations could leave queued work or reward eligibility active. Recheck funding identity and visibility before external writes and require fresh payout evidence. |
| Payout reversals | Proportional rounding could credit a campaign above its allocation. Apply bounded monotonic reversal allocation and verify provider objects before reconciling interrupted requests. |
| Campaign records | Alternate URL forms could earn twice, or receipt totals could diverge. Normalize provider post IDs and update budget, earnings, and receipt counters in one transaction. |

## Verification and limits

The final upstream-integrated backend run passed **3,407 tests with 33 skips**, including the full synthetic viral render and the PostgreSQL tests. Dashboard lint and the production build also passed. The skipped tests require optional environment capabilities. Validation details are also recorded in the PR description. Database tests exercise concurrent project creation, monotonic revision publication, preservation of browser state, owner isolation, and retryable deletion while retaining Autopilot deduplication. Storage tests also inject missing files and download/upload failures; no production object store is mutated.

Synthetic media checks inspect stream timing and decoded pixels/audio, including offset tracks, short voice tracks, free-plan clean recipes, canonical teaser ordering, and a single appended end card. Browser checks cover manual and weekly publishing payloads, delayed settings responses, filtered IDs, and caption-linked cues with the source monitor hidden. Completed-session checks also delay authentication and server responses, verify end-card layer normalization, and preserve a new edit or reset against an older response. Provider responses are mocked; no social posts are sent.

Live keyless CC0 Commons imports and original offline media were exercised. Optional Pexels imports and live social delivery require authorized provider accounts. The installed local script, neural speech, and image models produced real output. GPU equivalence and full model-quality comparisons require suitable hardware and matched footage. The manual campaign ledger remains available. Optional isolated creator accounts, verified funding, source-bound clipping/publishing, tracked rewards and Connect transfer paths now have provider-mocked coverage. Organic eligibility still requires owner review, and live social delivery, real funds and bank settlement have not been exercised. The feature comparison in `ssemble-reference.md` records these limits.


## Interruption and security re-audit

The follow-up audit reproduced and fixed native publishing enum disagreement,
all public HTML entry-point isolation, malformed Host/Origin and CSRF handling,
stale generation reuse after approval changes, partially committed media reuse,
worker handover/recovery races, project-state deletion races, bounded image
responses, stale retry schedules, missing queue cancellation, account-specific
saved styles, and cached cloud-project data surviving an account switch.
New tests exercise the complete provider-to-worker-to-reward contract, rather
than only its components. Generated output now records both request identity
and committed media hashes before recovery can reuse it.

The final backend suite passed **3,407 tests with 33 skips**. The frontend,
renderer, and composition builds and type checks passed. Four renderer tests
include real Chromium metadata and local-project URL/resource bounds. Browser
checks cover marketplace flows, delayed authentication, real logout/login,
account switching/reload, style isolation, cancellation, and refreshed schedules.
The installed runtime completed a real export, restored the project, and rendered
it in Chromium. MediaPipe detection and segmentation also ran successfully with
network access disabled. A real image was also generated on the patched local model service; speech
and changed-script/cache recovery were verified with networking disabled. No live social posts or financial transactions were created.

Frontend, renderer, and composition lockfiles have zero known npm advisories at
the audit date. Remotion packages use the same exact version; the renderer uses
Node's UUID generator, restricts rendering to the requested local project, and
bounds frame sizes, durations, active work, and status history. Local Compose
ports default to loopback. Remote access requires deliberate configuration.

Three legacy dependency findings remain explicitly disclosed:

| Dependency | Treatment and remaining limitation |
| --- | --- |
| protobuf 4.25.9 | MediaPipe's legacy APIs require protobuf below 5. The Docker build applies the exact-source-hash-verified upstream Any JSON recursion fix using `scripts/patch_legacy_protobuf.py`. A real malicious nested-Any regression fails before the fix and is rejected afterward. Version metadata is preserved, so scanners still report [CVE-2026-0994](https://github.com/advisories/GHSA-7gcm-g887-7qv7). No application endpoint accepting protobuf JSON was identified. |
| setuptools 79.0.1 | Torch requires setuptools below 82; forcing the patched 84 release fails dependency consistency checks. Disclosed advisories concern source-distribution packaging on macOS ([PYSEC-2026-3447](https://osv.dev/vulnerability/PYSEC-2026-3447)) and legacy wheel installation on Windows ([GHSA-xmj3-9gf7-h52w](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w)). The Linux serving application performs neither operation. Publishing tools use a separate environment. |
| Torch 2.11 | [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) affects local TorchScript compilation. No application endpoint accepting Python code or calling `torch.jit.script` was identified. The model stack remains pinned and compatible; upgrading it requires separate GPU and model coverage. |

Patched DNS and multipart dependencies and the protobuf backport are installed
in the backend and local image-service runtimes. Their real `pip check` passes.
The known legacy findings are not suppressed in advisory reports. This audit
does not certify the absence of unknown vulnerabilities, replace an independent
penetration test, or establish Ssemble output-quality parity. Live provider
acceptance, payment settlement, GPU-only checks, and skipped optional tests remain
outside the verified results. GitHub's fork-workflow approval is controlled by
the original repository's maintainers.


## Current Ssemble function comparison and regressions

The [current function matrix](ssemble-reference.md) separates implemented and
locally tested operations, provider-dependent integrations, concrete missing
subfunctions, product/catalog differences, and unmeasured quality. Historical
baseline labels remain below it for review history. The comparison uses current
primary Ssemble help and API documentation rather than assuming that similar
feature names prove identical behavior.

The comparison-driven checks reproduced and corrected these defects:

- Word-anchored B-roll now replays in every repeated source cut and stops at that
  cut's boundary. Playhead placements retain their output-clock behavior. The
  browser's placement projection matches the exported picture; real FFmpeg tests
  check the repeated inserts, intervening footage and unchanged audio.
- Subtitle word timing is clamped to the selected clip after sync offsets, and
  WebVTT rounding carries correctly into the next minute/hour.
- Delayed artwork uploads preserve the newest end-card text, do not re-enable a
  card the user turned off, and cannot update a closed or different editor.
- A completed reframe response cannot update or close a later clip's editor.
- Invalid provider URL syntax/ports and malformed workflow/campaign JSON return
  client errors without changing saved credentials or workflow state.
- A hidden manual campaign cannot become a public payment campaign with an
  unsupported currency through a status-only update.
- Generic manual metrics cannot diverge from native tracked-post observations.
  Native submissions use their tracking review controls; manual partner rows
  keep their own manual settlement and transfer controls.

New JavaScript timeline tests run in CI alongside lint/build. The isolated
browser regression covers delayed uploads and reframe responses, and the
marketplace browser scenario checks the native metrics control boundary. These
checks establish the reproduced fixes, not perfection across every input or
provider. The product differences and legacy dependency findings remain explicit.


The full comparison run also exposed a resume-scan responsiveness regression:
registering hundreds of interrupted jobs in one event-loop batch could delay
status and health responses. Registration now shares one environment snapshot
and yields between bounded batches while retaining per-job duplicate checks,
queue order and reservation IDs. Dispatch waits for the whole recovery batch and
respects cancellations made during registration. Slow-registration and atomic
dispatch tests cover these behaviors.
The proxy-retry tests now isolate their downloader clock rather than replacing
the global sleep function used by subprocess timeout polling and other threads.

The final comparison checkpoint passed **3,436 backend tests with 33 optional
skips**, including disposable PostgreSQL integration checks. The two frontend
timeline tests, dashboard lint/build, editor asynchronous-response browser checks,
and public/owner/native marketplace browser regressions passed. Installed-runtime
checks verified a real FFmpeg export, ranged playback, project restoration and
Chromium rendering. Fresh audits of all three JavaScript dependency trees reported
zero known advisories; the legacy Python compatibility findings above remain.
The 64-function comparison records 36 locally tested functions, eight provider-
dependent integrations, 14 partial functions, three product differences and three
unmeasured comparisons. Those counts describe the inspected inventory, not a
percentage of complete parity or a guarantee against undiscovered defects.

The comparison checkpoint also integrates upstream light-source changes through
`28be61e`: only eligible YouTube links receive light mode, workers declare window
support, and selected source stretches carry their exact offset into full-quality
windows and fallback downloads. Conflict resolution preserves exact-range and
WebM exports, selected audio tracks, and full sources for candidate review and
advanced analysis. The combined source/worker/range/recovery suite passed 247
tests before the integrated full-suite rerun.

The upstream-integrated full run passed **3,436 tests with 33 optional skips**.
Dashboard timeline tests, lint and production build also passed after the merge.
