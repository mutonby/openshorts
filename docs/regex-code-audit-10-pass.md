# OpenShorts ten-pass regex audit

Scanned **714 files** across **47 repository folders**, including the root. The Git inventory contained **812 paths**.

Each pass used a different rule group on the same recursive file inventory. Counts are unique file-and-line pairs within each rule. One line can match several rules. A candidate calls for control-flow review. Inventory rules provide surrounding context.

## Coverage by language

| Language | Runtime | Tests | Config | Docs | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| CSS | 5 | 0 | 0 | 0 | 5 |
| CUDA | 2 | 0 | 0 | 0 | 2 |
| Config | 0 | 0 | 1 | 0 | 1 |
| Dockerfile | 0 | 0 | 5 | 0 | 5 |
| Dotenv | 0 | 0 | 1 | 0 | 1 |
| HTML | 1 | 0 | 0 | 0 | 1 |
| INI | 0 | 0 | 1 | 0 | 1 |
| Ignore | 0 | 0 | 6 | 0 | 6 |
| JSON | 0 | 0 | 13 | 0 | 13 |
| JavaScript | 151 | 4 | 0 | 0 | 155 |
| Lua | 1 | 0 | 0 | 0 | 1 |
| Mako | 1 | 0 | 0 | 0 | 1 |
| Markdown | 0 | 0 | 0 | 40 | 40 |
| Nginx | 0 | 0 | 1 | 0 | 1 |
| PTX | 2 | 0 | 0 | 0 | 2 |
| Python | 185 | 242 | 0 | 0 | 427 |
| Requirements | 0 | 0 | 7 | 0 | 7 |
| Rust | 4 | 0 | 0 | 0 | 4 |
| Shell | 3 | 0 | 0 | 0 | 3 |
| TOML | 0 | 0 | 2 | 0 | 2 |
| Text | 0 | 0 | 0 | 11 | 11 |
| TypeScript | 15 | 2 | 0 | 0 | 17 |
| XML | 2 | 0 | 0 | 0 | 2 |
| YAML | 0 | 0 | 6 | 0 | 6 |
| **Total** | 372 | 248 | 43 | 51 | 714 |

## Ten passes

| Pass | Focus | Files checked | Rules | Rule-line matches | New locations |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Swallowed exceptions and failed operations | 714 | 6 | 1099 | 991 |
| 2 | Explicit suppression and ignored results | 714 | 9 | 194 | 190 |
| 3 | Risky control flow and defaults | 714 | 7 | 7358 | 7357 |
| 4 | Growing collections, caches, and queue limits | 714 | 5 | 131 | 129 |
| 5 | Whole payloads, media buffers, and native memory | 714 | 7 | 488 | 407 |
| 6 | Resource ownership and cleanup | 714 | 8 | 323 | 319 |
| 7 | Async work, cancellation, and time limits | 714 | 6 | 682 | 607 |
| 8 | Database, filesystem, HTTP, and process reliability | 714 | 7 | 2707 | 1730 |
| 9 | Wiring, quality gates, and deployment | 714 | 14 | 784 | 762 |
| 10 | Independent review and missed patterns | 714 | 16 | 49 | 41 |

New locations are file-and-line pairs first seen in that pass.

## Coverage by folder

| Folder | Git paths below folder | Files scanned below folder |
| --- | ---: | ---: |
| . | 812 | 714 |
| .github | 2 | 2 |
| .github/workflows | 2 | 2 |
| .hallmark | 1 | 1 |
| alembic | 2 | 2 |
| assets | 5 | 3 |
| assets/models | 2 | 1 |
| bin | 1 | 1 |
| cli | 8 | 3 |
| cli/openshorts.egg-info | 5 | 0 |
| cloud | 43 | 43 |
| dashboard | 243 | 178 |
| dashboard/public | 68 | 6 |
| dashboard/public/demo | 18 | 0 |
| dashboard/public/fonts | 17 | 0 |
| dashboard/public/screens | 24 | 0 |
| dashboard/seo | 14 | 14 |
| dashboard/src | 144 | 142 |
| dashboard/src/assets | 1 | 1 |
| dashboard/src/components | 99 | 97 |
| dashboard/src/components/ui | 3 | 3 |
| dashboard/src/contexts | 1 | 1 |
| dashboard/src/lib | 26 | 26 |
| dashboard/src/remotion | 8 | 8 |
| dashboard/src/remotion/compositions | 4 | 4 |
| dashboard/src/remotion/lib | 4 | 4 |
| dashboard/tools | 5 | 5 |
| docs | 30 | 27 |
| docs/architecture | 15 | 15 |
| docs/compliance | 2 | 2 |
| examples | 3 | 3 |
| examples/n8n | 3 | 3 |
| fonts | 7 | 3 |
| integrations | 8 | 6 |
| integrations/chatgpt-app | 7 | 5 |
| integrations/chatgpt-app/plugin | 5 | 3 |
| integrations/chatgpt-app/plugin/assets | 2 | 0 |
| integrations/chatgpt-app/plugin/skills | 1 | 1 |
| integrations/chatgpt-app/plugin/skills/get-started | 1 | 1 |
| integrations/obs | 1 | 1 |
| ops | 2 | 2 |
| osrender | 11 | 10 |
| osrender/src | 7 | 7 |
| remotion | 15 | 6 |
| remotion/public | 1 | 0 |
| remotion/public/fonts | 1 | 0 |
| remotion/src | 9 | 2 |
| remotion/src/compositions | 4 | 0 |
| remotion/src/lib | 3 | 0 |
| render-service | 11 | 10 |
| render-service/src | 6 | 6 |
| screenshots | 1 | 0 |
| scripts | 5 | 5 |
| skills | 4 | 4 |
| skills/openshorts | 4 | 4 |
| skills/openshorts/.claude-plugin | 1 | 1 |
| tests | 243 | 242 |

Git-ignored paths are outside this inventory, including dependencies, caches, build outputs and local media.

| Excluded Git paths | Count |
| --- | ---: |
| absent from working tree | 12 |
| asset, binary, or unsupported file type | 74 |
| audit report | 3 |
| dependency lock or build metadata | 9 |

## Rules and counts

| Pass | Rule | Kind | Languages | Runtime | Tests | Config | Docs | Baseline |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Python handler discards failure or returns an empty result | Candidate | Python, Mako | 426 | 14 | 0 | 0 | 415 |
| 1 | Python bare or broad exception handler | Inventory | Python, Mako | 508 | 2 | 0 | 0 | 499 |
| 1 | Web catch block is empty or returns an empty value | Candidate | JavaScript, TypeScript | 116 | 0 | 0 | 0 | 115 |
| 1 | Web promise rejection is replaced with an empty value | Candidate | JavaScript, TypeScript | 33 | 0 | 0 | 0 | 34 |
| 1 | Rust result becomes an option or default | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 1 | Lua protected call discards the success flag | Candidate | Lua | 0 | 0 | 0 | 0 | 0 |
| 2 | Python context manager explicitly suppresses an error | Inventory | Python, Mako | 54 | 0 | 0 | 0 | 38 |
| 2 | Python subprocess check or filesystem errors explicitly disabled | Candidate | Python, Mako | 59 | 2 | 0 | 0 | 59 |
| 2 | Python warnings explicitly hidden | Candidate | Python, Mako | 1 | 1 | 0 | 0 | 1 |
| 2 | Python lint, type, or coverage suppression | Inventory | Python, Mako | 17 | 36 | 0 | 0 | 54 |
| 2 | Web type-check or lint suppression | Inventory | JavaScript, TypeScript | 21 | 0 | 0 | 0 | 21 |
| 2 | Rust ignored result from a resource operation | Candidate | Rust | 0 | 0 | 0 | 0 | 0 |
| 2 | Shell command status explicitly ignored | Candidate | Shell, Dockerfile, YAML | 1 | 0 | 0 | 0 | 1 |
| 2 | Workflow step allowed to fail | Candidate | YAML | 0 | 0 | 0 | 0 | 0 |
| 2 | TypeScript configuration weakens compiler checks | Inventory | JSON | 0 | 0 | 2 | 0 | 2 |
| 3 | Python control flow inside finally can discard an earlier failure | Candidate | Python, Mako | 1 | 0 | 0 | 0 | 1 |
| 3 | Python function default may share mutable state | Candidate | Python, Mako | 0 | 0 | 0 | 0 | 0 |
| 3 | Python assertion or exception placeholder in runtime logic | Inventory | Python, Mako | 1 | 7302 | 0 | 0 | 6697 |
| 3 | Web lossy or unchecked value coercion | Inventory | JavaScript, TypeScript | 8 | 0 | 0 | 0 | 9 |
| 3 | Web assignment in a conditional or loose comparison | Inventory | JavaScript, TypeScript | 46 | 0 | 0 | 0 | 42 |
| 3 | Rust panic-producing convenience call | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 3 | Shell tests a variable without quoting it | Candidate | Shell | 0 | 0 | 0 | 0 | 0 |
| 4 | Python collection kept at module level | Inventory | Python, Mako | 71 | 1 | 0 | 0 | 74 |
| 4 | Python queue, deque, or cache with no explicit bound | Candidate | Python, Mako | 1 | 26 | 0 | 0 | 26 |
| 4 | Python retention or resource limit setting | Inventory | Python, Mako, Dotenv, YAML, INI | 23 | 2 | 0 | 0 | 19 |
| 4 | Web module collection or unlimited in-flight fan-out | Inventory | JavaScript, TypeScript | 7 | 0 | 0 | 0 | 7 |
| 4 | Rust unbounded channels, streams, or caches | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 5 | Python materializes a file, response, or process output | Candidate | Python, Mako | 62 | 187 | 0 | 0 | 205 |
| 5 | Python memory-backed media and array operations | Inventory | Python, Mako | 51 | 43 | 0 | 0 | 85 |
| 5 | Web copies an entire payload or creates an in-memory media buffer | Inventory | JavaScript, TypeScript | 11 | 0 | 0 | 0 | 11 |
| 5 | Rust whole-payload read or materialization | Inventory | Rust | 2 | 0 | 0 | 0 | 2 |
| 5 | Rust transfers ownership of native memory | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 5 | CUDA allocation, copy, or manual buffer access | Inventory | CUDA | 0 | 0 | 0 | 0 | 0 |
| 5 | PTX local memory or global-memory access | Inventory | PTX | 132 | 0 | 0 | 0 | 132 |
| 6 | Python manual file, socket, or media resource lifetime | Inventory | Python, Mako | 72 | 34 | 0 | 0 | 101 |
| 6 | Python temporary resources and memory maps | Inventory | Python, Mako | 36 | 4 | 0 | 0 | 26 |
| 6 | Web object URL, listener, observer, or media lifecycle | Inventory | JavaScript, TypeScript | 150 | 0 | 0 | 0 | 123 |
| 6 | Web stream reader or response lifecycle | Inventory | JavaScript, TypeScript | 0 | 0 | 0 | 0 | 1 |
| 6 | Rust scope and native cleanup operations | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 6 | Lua OBS reference and callback lifetime | Inventory | Lua | 23 | 0 | 0 | 0 | 0 |
| 6 | Shell scratch path and cleanup trap | Inventory | Shell, Dockerfile, YAML | 4 | 0 | 0 | 0 | 0 |
| 6 | CUDA manual resource release and device boundaries | Inventory | CUDA | 0 | 0 | 0 | 0 | 0 |
| 7 | Python detached task, thread, or executor work | Candidate | Python, Mako | 22 | 6 | 0 | 0 | 34 |
| 7 | Python blocking sleep, HTTP, or subprocess call | Inventory | Python, Mako | 108 | 91 | 0 | 0 | 182 |
| 7 | Python timeout, retry, and thread coordination | Inventory | Python, Mako | 286 | 96 | 0 | 0 | 314 |
| 7 | Web detached promise or interval scheduling | Inventory | JavaScript, TypeScript | 72 | 0 | 0 | 0 | 49 |
| 7 | Rust spawned asynchronous or threaded work | Inventory | Rust | 0 | 0 | 0 | 0 | 0 |
| 7 | Shell or Dockerfile background job and bounded wait | Inventory | Shell, Dockerfile, YAML | 0 | 0 | 1 | 0 | 1 |
| 8 | SQL statement can materialize a large result or change many rows | Inventory | SQL, Python, Mako, JavaScript, TypeScript, Rust | 4 | 2 | 0 | 0 | 3 |
| 8 | Database result materialization, transaction, or durability | Inventory | Python, Mako, JavaScript, TypeScript, Rust, SQL | 197 | 115 | 0 | 0 | 296 |
| 8 | Python subprocess results and filesystem durability | Inventory | Python, Mako | 354 | 145 | 0 | 0 | 436 |
| 8 | Python HTTP response and status handling | Inventory | Python, Mako | 782 | 832 | 0 | 0 | 1464 |
| 8 | Web network requests and response consumption | Inventory | JavaScript, TypeScript | 275 | 0 | 0 | 0 | 269 |
| 8 | Shell HTTP or script pipeline can obscure the first failure | Candidate | Shell, Dockerfile, YAML | 0 | 0 | 1 | 0 | 1 |
| 8 | Nginx buffering, request limits, and proxy deadlines | Inventory | Nginx | 0 | 0 | 0 | 0 | 0 |
| 9 | Commented-out imports or route wiring | Candidate | Python, Mako, JavaScript, TypeScript | 3 | 1 | 0 | 0 | 6 |
| 9 | Route, callback, or renderer registration | Inventory | Python, Mako, JavaScript, TypeScript, Lua | 304 | 41 | 0 | 0 | 294 |
| 9 | Code markers that indicate incomplete or deferred work | Inventory | All | 16 | 2 | 2 | 22 | 41 |
| 9 | Beads or database task tooling references | Inventory | All | 1 | 0 | 0 | 0 | 0 |
| 9 | Web empty event handler or keyboard and dialog wiring | Inventory | JavaScript, TypeScript, HTML | 174 | 0 | 0 | 0 | 127 |
| 9 | CSS override and previously tracked visual markers | Inventory | JavaScript, TypeScript, CSS, HTML | 8 | 0 | 0 | 0 | 10 |
| 9 | Deployment traffic boundaries and health configuration | Inventory | Nginx, Python, YAML, Dockerfile, Dotenv | 20 | 12 | 5 | 0 | 19 |
| 9 | Docker shell-form startup or disabled health check | Candidate | Dockerfile | 0 | 0 | 3 | 0 | 3 |
| 9 | Workflow, Compose, or Cargo concurrency and failure settings | Inventory | YAML, TOML | 0 | 0 | 7 | 0 | 7 |
| 9 | Requirements and environment settings can loosen bounds or checks | Inventory | Requirements, Dotenv, INI, Config | 0 | 0 | 0 | 0 | 0 |
| 9 | Markup embeds resource references or inline handlers | Inventory | HTML, XML | 7 | 0 | 0 | 0 | 7 |
| 9 | Definitions or exports with one runtime word hit | Inventory | All | 154 | 0 | 0 | 0 | 151 |
| 9 | Frontend or renderer modules without a relative runtime importer | Inventory | All | 2 | 0 | 0 | 0 | 3 |
| 9 | Sample settings without a literal runtime or configuration reference | Inventory | All | 0 | 0 | 0 | 0 | 11 |
| 10 | Python fallback from an exception is returned or written into state | Candidate | Python, Mako | 4 | 1 | 0 | 0 | 5 |
| 10 | Python applies a process timeout after a blocking pipe read | Candidate | Python, Mako | 1 | 0 | 0 | 0 | 1 |
| 10 | Python async wait, join, or drain has no local deadline | Inventory | Python, Mako | 3 | 9 | 0 | 0 | 11 |
| 10 | Python fancy indexing materializes an overlapping NumPy window | Candidate | Python, Mako | 1 | 0 | 0 | 0 | 1 |
| 10 | Python reads an entire network response with no byte count | Candidate | Python, Mako | 2 | 0 | 0 | 0 | 2 |
| 10 | Python API polling loop has an unconditional sleep | Inventory | Python, Mako | 1 | 0 | 0 | 0 | 1 |
| 10 | Rust discards the status from a native FFmpeg operation | Candidate | Rust | 9 | 0 | 0 | 0 | 9 |
| 10 | Rust demux loop combines read errors with end of input | Candidate | Rust | 3 | 0 | 0 | 0 | 3 |
| 10 | Web async interval can overlap an unfinished callback | Candidate | JavaScript, TypeScript | 2 | 0 | 0 | 0 | 3 |
| 10 | Web reads a response body again after JSON parsing fails | Candidate | JavaScript, TypeScript | 2 | 0 | 0 | 0 | 3 |
| 10 | Web file creates an object URL without a local revoke call | Candidate | JavaScript, TypeScript | 2 | 0 | 0 | 0 | 3 |
| 10 | Web error handler resets authentication state | Inventory | JavaScript, TypeScript | 1 | 0 | 0 | 0 | 1 |
| 10 | Web rejected request is displayed as empty state | Candidate | JavaScript, TypeScript | 3 | 0 | 0 | 0 | 4 |
| 10 | Web failed HTTP response becomes empty data | Candidate | JavaScript, TypeScript | 1 | 0 | 0 | 0 | 1 |
| 10 | Lua discards the OBS JSON write result | Candidate | Lua | 1 | 0 | 0 | 0 | 0 |
| 10 | Workflow JSON continues after an operation fails | Inventory | JSON | 0 | 0 | 3 | 0 | 3 |

## File and line index

The scanner reports locations without copying source text.

<details>
<summary>Python handler discards failure or returns an empty result</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L88) | 88 |
| [analysis_checkpoint.py](../analysis_checkpoint.py#L21) | 21, 58 |
| [app.py](../app.py#L177) | 177, 572, 812, 944, 1264, 1386, 1403, 1538, 1596, 1619, 1893, 2109, 2271, 2359, 2408, 2688, 2700, 2712, 2778, 2825, 2830, 2973, 3139, 3183, 3211, 3236, 3301, 3309, 3370, 3390, 3400, 3429, 3440, 3466, 3509, 3599, 3627, 3977, 4056, 4063, 4149, 4207, 4424, 4553, 4610, 4676, 4686, 4728, 4811, 4947, 5012, 5166, 5565, 5596, 5607, 5679, 5732, 5873, 5933, 5951, 6353, 6600, 6815, 6859, 6874, 7646, 7771, 7780, 7792, 7836, 7843, 7852, 7869, 8015, 9347, 9789, 10000, 11759, 11915, 12152, 13167, 13927, 13960, 14005, 15434, 15561 |
| [broll.py](../broll.py#L127) | 127 |
| [burned_subtitles.py](../burned_subtitles.py#L75) | 75 |
| [candidate_review.py](../candidate_review.py#L34) | 34 |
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
| [cloud/metering.py](../cloud/metering.py#L140) | 140, 399, 417, 624, 651, 1181 |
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
| [export_quality.py](../export_quality.py#L65) | 65, 74 |
| [facecam.py](../facecam.py#L71) | 71, 355, 424 |
| [fdlimit.py](../fdlimit.py#L31) | 31, 38 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L141) | 141, 202, 204, 421 |
| [file_hosts.py](../file_hosts.py#L24) | 24 |
| [free_tools.py](../free_tools.py#L139) | 139, 422, 503, 849, 861 |
| [front_proxy.py](../front_proxy.py#L187) | 187 |
| [gemini_worker.py](../gemini_worker.py#L293) | 293, 554 |
| [gpu_burn.py](../gpu_burn.py#L64) | 64 |
| [gpu_decode.py](../gpu_decode.py#L50) | 50, 201 |
| [gpu_render.py](../gpu_render.py#L351) | 351, 377 |
| [highlight_context.py](../highlight_context.py#L62) | 62, 124 |
| [hook_grounding.py](../hook_grounding.py#L49) | 49 |
| [hook_placement.py](../hook_placement.py#L103) | 103, 136, 218 |
| [hooks.py](../hooks.py#L85) | 85, 90, 840, 849 |
| [hype_engine.py](../hype_engine.py#L484) | 484 |
| [hype_judge.py](../hype_judge.py#L354) | 354 |
| [jsonfile.py](../jsonfile.py#L43) | 43 |
| [layout_picker.py](../layout_picker.py#L151) | 151, 161, 176 |
| [layout_ranges.py](../layout_ranges.py#L50) | 50, 61, 72, 92, 115, 179 |
| [learning.py](../learning.py#L332) | 332 |
| [light_source.py](../light_source.py#L100) | 100, 308, 320, 366, 373 |
| [livestream.py](../livestream.py#L115) | 115, 215, 390, 599, 951, 1060 |
| [local_campaign_provider.py](../local_campaign_provider.py#L270) | 270 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L658) | 658 |
| [local_generation.py](../local_generation.py#L220) | 220, 297 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L62) | 62 |
| [local_marketplace_public.py](../local_marketplace_public.py#L162) | 162 |
| [local_projects.py](../local_projects.py#L36) | 36, 57, 79, 112, 120 |
| [local_public_boundary.py](../local_public_boundary.py#L27) | 27 |
| [local_store.py](../local_store.py#L93) | 93 |
| [main.py](../main.py#L713) | 713, 740, 753, 796, 828, 854, 874, 961, 1014, 1047, 1063, 1224, 1345, 1351, 1435, 1444, 1636, 2072, 2899, 2984, 3009, 3199, 3577, 3815, 3818, 3952, 4023, 4208 |
| [mcp_stdio.py](../mcp_stdio.py#L120) | 120 |
| [media_auth.py](../media_auth.py#L67) | 67, 119, 173, 179, 200 |
| [montage.py](../montage.py#L163) | 163 |
| [music.py](../music.py#L38) | 38 |
| [obs_chat.py](../obs_chat.py#L204) | 204 |
| [obs_gameplay.py](../obs_gameplay.py#L247) | 247 |
| [obs_gameplay_feed.py](../obs_gameplay_feed.py#L88) | 88 |
| [obs_replay.py](../obs_replay.py#L69) | 69, 103 |
| [obs_replay_control.py](../obs_replay_control.py#L79) | 79 |
| [obs_voice.py](../obs_voice.py#L119) | 119 |
| [pro_mode.py](../pro_mode.py#L126) | 126, 568, 942 |
| [quality_probe.py](../quality_probe.py#L135) | 135 |
| [range_media.py](../range_media.py#L90) | 90, 347, 388 |
| [recut.py](../recut.py#L62) | 62, 154, 176, 241 |
| [reframe_v2.py](../reframe_v2.py#L276) | 276, 301, 311 |
| [remote_worker.py](../remote_worker.py#L106) | 106, 113, 124, 131, 137, 223, 416, 421, 446, 471, 501, 516, 520, 526, 538, 613, 621, 640, 654, 665, 720, 750, 758, 810, 823, 834, 877, 890 |
| [s3_uploader.py](../s3_uploader.py#L38) | 38, 40 |
| [saasshorts.py](../saasshorts.py#L123) | 123, 227 |
| [screencast_layout.py](../screencast_layout.py#L279) | 279 |
| [scripts/benchmark_clipping.py](../scripts/benchmark_clipping.py#L55) | 55, 103, 118 |
| [scripts/regex_audit.py](../scripts/regex_audit.py#L149) | 149 |
| [security_utils.py](../security_utils.py#L34) | 34 |
| [semantic_moments.py](../semantic_moments.py#L54) | 54 |
| [serve.py](../serve.py#L43) | 43, 73, 123 |
| [sfx.py](../sfx.py#L112) | 112 |
| [social_metrics.py](../social_metrics.py#L39) | 39 |
| [source_cache.py](../source_cache.py#L104) | 104, 172, 228, 274, 339, 474, 549, 571, 598, 631, 648, 660, 673 |
| [ssrf_guard.py](../ssrf_guard.py#L54) | 54 |
| [stock_media.py](../stock_media.py#L60) | 60, 80, 192, 230 |
| [storyboard_signals.py](../storyboard_signals.py#L27) | 27, 87, 155 |
| [subtitles.py](../subtitles.py#L75) | 75, 621, 942 |
| [tests/test_auto_retry.py](../tests/test_auto_retry.py#L78) | 78 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L95) | 95 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L87) | 87 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L296) | 296, 317 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L404) | 404, 411, 453 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L53) | 53 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L678) | 678 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L192) | 192 |
| [tests/test_screencast_wiring.py](../tests/test_screencast_wiring.py#L69) | 69 |
| [tests/test_translate_path_guards.py](../tests/test_translate_path_guards.py#L168) | 168, 220 |
| [thumbnail.py](../thumbnail.py#L562) | 562 |
| [transcribe_backends.py](../transcribe_backends.py#L171) | 171, 237, 449, 625, 943, 963, 1080, 1145, 1333, 1347, 1358 |
| [translate.py](../translate.py#L198) | 198 |
| [twitch_live_chat.py](../twitch_live_chat.py#L68) | 68 |
| [twitch_signals.py](../twitch_signals.py#L45) | 45, 67 |
| [viral_edit.py](../viral_edit.py#L87) | 87, 240, 266 |
| [watermarked.py](../watermarked.py#L79) | 79, 86 |
| [worker.py](../worker.py#L113) | 113, 149, 286, 395, 419, 520, 582, 592 |
| [youtube_io.py](../youtube_io.py#L57) | 57 |
| [yt_account.py](../yt_account.py#L171) | 171, 222, 243, 264, 279, 329, 392, 587 |
| [yt_clients.py](../yt_clients.py#L103) | 103 |

</details>

<details>
<summary>Python bare or broad exception handler</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L177) | 177, 412, 422, 698, 796, 812, 878, 944, 1138, 1273, 1302, 1410, 1433, 1505, 1517, 1596, 1636, 1770, 1886, 1930, 1983, 2082, 2153, 2361, 2383, 2445, 2501, 2510, 2583, 2679, 2690, 2712, 2736, 2778, 2825, 2830, 3078, 3390, 3509, 3559, 3726, 3756, 3774, 3807, 3901, 3936, 3985, 4120, 4156, 4191, 4244, 4273, 4312, 4343, 4396, 4424, 4436, 4484, 4511, 4553, 4575, 4592, 4628, 4728, 4740, 4949, 5012, 5189, 5607, 5633, 5679, 5732, 5917, 5933, 6171, 6376, 6546, 6594, 6600, 6612, 6671, 6702, 6776, 6990, 7302, 7315, 7492, 7512, 7594, 7824, 8015, 8788, 9021, 9086, 9320, 9349, 9487, 9550, 9563, 9910, 10000, 10100, 10154, 10194, 10238, 10823, 10969, 11084, 11221, 11312, 11496, 11542, 11567, 11759, 11790, 11803, 12086, 12241, 12377, 12404, 12612, 12711, 12915, 13039, 13068, 13167, 13235, 13374, 13387, 13549, 13796, 13917, 13927, 13948, 13955, 13990, 14042, 14097, 14172, 14217, 14348, 14456, 14489, 14535, 14595, 14632, 14739, 14788, 14837, 14848, 14930, 15200, 15390, 15393, 15434, 15531, 15561 |
| [broll.py](../broll.py#L98) | 98 |
| [burned_subtitles.py](../burned_subtitles.py#L138) | 138 |
| [candidate_review.py](../candidate_review.py#L159) | 159 |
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
| [cloud/metering.py](../cloud/metering.py#L302) | 302, 351, 399, 417, 526, 557, 1147, 1183 |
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
| [composition_check.py](../composition_check.py#L175) | 175, 185 |
| [editor.py](../editor.py#L48) | 48, 83, 145, 156, 286, 449, 476 |
| [endcard.py](../endcard.py#L112) | 112 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L136) | 136, 204, 421, 453 |
| [file_hosts.py](../file_hosts.py#L24) | 24, 47 |
| [free_tools.py](../free_tools.py#L406) | 406, 670, 849, 861, 914 |
| [front_proxy.py](../front_proxy.py#L173) | 173 |
| [gemini_worker.py](../gemini_worker.py#L293) | 293, 554, 612 |
| [gpu_burn.py](../gpu_burn.py#L64) | 64 |
| [gpu_decode.py](../gpu_decode.py#L66) | 66, 97 |
| [hook_grounding.py](../hook_grounding.py#L49) | 49, 189 |
| [hook_placement.py](../hook_placement.py#L218) | 218, 252 |
| [hooks.py](../hooks.py#L85) | 85, 90, 204, 311, 645, 735, 761 |
| [hype_judge.py](../hype_judge.py#L305) | 305, 360, 487 |
| [jsonfile.py](../jsonfile.py#L40) | 40 |
| [layout_picker.py](../layout_picker.py#L297) | 297 |
| [learning.py](../learning.py#L91) | 91, 166 |
| [livestream.py](../livestream.py#L357) | 357, 410, 599, 802 |
| [local_automation.py](../local_automation.py#L359) | 359, 377, 468, 506, 509, 529, 564, 569 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L652) | 652, 658, 669, 703, 756, 771, 808, 834 |
| [local_endcard_assets.py](../local_endcard_assets.py#L63) | 63 |
| [local_generation.py](../local_generation.py#L297) | 297 |
| [local_image_service.py](../local_image_service.py#L85) | 85 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L247) | 247, 271, 339, 397, 408, 415, 435, 501, 564, 581, 683, 757 |
| [local_montages.py](../local_montages.py#L237) | 237, 255, 311 |
| [main.py](../main.py#L713) | 713, 753, 1022, 1060, 1224, 1288, 1435, 1444, 1660, 1753, 1847, 1906, 2072, 2200, 2206, 2293, 2311, 2351, 2504, 2585, 2599, 2834, 2859, 2914, 2976, 2986, 3009, 3039, 3070, 3137, 3441, 3577, 3658, 3689, 3945, 4086, 4109, 4235, 4487, 4689, 4704 |
| [mcp_server.py](../mcp_server.py#L491) | 491, 592, 770, 892 |
| [mcp_stdio.py](../mcp_stdio.py#L106) | 106 |
| [media_library_routes.py](../media_library_routes.py#L37) | 37 |
| [music.py](../music.py#L63) | 63 |
| [obs_voice.py](../obs_voice.py#L40) | 40, 51, 61 |
| [pro_mode.py](../pro_mode.py#L207) | 207, 597, 868, 918, 942 |
| [project_files.py](../project_files.py#L43) | 43 |
| [quality_probe.py](../quality_probe.py#L53) | 53, 129, 135 |
| [recut.py](../recut.py#L444) | 444 |
| [reframe_v2.py](../reframe_v2.py#L157) | 157, 226, 798, 822, 1053 |
| [restoring_static.py](../restoring_static.py#L82) | 82, 99 |
| [s3_uploader.py](../s3_uploader.py#L40) | 40, 179, 183, 272, 297, 349, 419, 466, 470 |
| [saasshorts.py](../saasshorts.py#L123) | 123, 227, 253, 632, 1066, 1434 |
| [scene_detection.py](../scene_detection.py#L50) | 50, 211 |
| [screencast_layout.py](../screencast_layout.py#L387) | 387 |
| [source_cache.py](../source_cache.py#L284) | 284, 339, 363, 402, 445, 499, 571, 660 |
| [sports_framing.py](../sports_framing.py#L61) | 61, 110 |
| [stock_media.py](../stock_media.py#L143) | 143 |
| [subtitles.py](../subtitles.py#L75) | 75, 479, 942 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L87) | 87 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L192) | 192 |
| [thumbnail.py](../thumbnail.py#L53) | 53, 562, 711 |
| [transcribe_backends.py](../transcribe_backends.py#L139) | 139, 171, 237, 449, 797, 850, 929, 943, 1080, 1102, 1262, 1297, 1333, 1347, 1358, 1389, 1400 |
| [twitch_live_chat.py](../twitch_live_chat.py#L152) | 152 |
| [twitch_signals.py](../twitch_signals.py#L233) | 233 |
| [verify_aesthetic.py](../verify_aesthetic.py#L32) | 32 |
| [verify_hooks.py](../verify_hooks.py#L28) | 28 |
| [video_looks.py](../video_looks.py#L39) | 39 |
| [viral_edit.py](../viral_edit.py#L375) | 375 |
| [worker.py](../worker.py#L149) | 149, 282, 312, 339, 522, 539, 572, 582, 627 |

</details>

<details>
<summary>Web catch block is empty or returns an empty value</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L124) | 124, 138, 150, 286, 389, 396, 634, 740, 804, 916, 1002, 1127, 1188, 1204, 1207, 1247, 1267, 1287, 1298, 1299, 1303, 1304, 1342, 2935, 2953 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L358) | 358, 409 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L62) | 62, 74, 84 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L184) | 184, 205, 453, 515, 741, 748, 812, 830, 989 |
| [dashboard/src/components/ClipTutorial.jsx](../dashboard/src/components/ClipTutorial.jsx#L103) | 103 |
| [dashboard/src/components/DeleteAccountCard.jsx](../dashboard/src/components/DeleteAccountCard.jsx#L61) | 61 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L46) | 46 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L62) | 62, 419 |
| [dashboard/src/components/LiveReplaysTab.jsx](../dashboard/src/components/LiveReplaysTab.jsx#L34) | 34 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L68) | 68, 251, 374 |
| [dashboard/src/components/OnboardingSurvey.jsx](../dashboard/src/components/OnboardingSurvey.jsx#L74) | 74 |
| [dashboard/src/components/PlanChoiceModal.jsx](../dashboard/src/components/PlanChoiceModal.jsx#L45) | 45 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L73) | 73, 120 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L185) | 185, 285, 327, 828 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L33) | 33, 41 |
| [dashboard/src/components/ScheduleWeekModal.jsx](../dashboard/src/components/ScheduleWeekModal.jsx#L155) | 155 |
| [dashboard/src/components/SiteNav.jsx](../dashboard/src/components/SiteNav.jsx#L15) | 15 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L121) | 121 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L17) | 17 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L98) | 98, 143 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L16) | 16, 21, 55 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L30) | 30, 81, 129, 134, 136, 155, 184, 212 |
| [dashboard/src/lib/analytics.js](../dashboard/src/lib/analytics.js#L75) | 75, 100, 111 |
| [dashboard/src/lib/api.js](../dashboard/src/lib/api.js#L36) | 36, 52, 80 |
| [dashboard/src/lib/attribution.js](../dashboard/src/lib/attribution.js#L17) | 17, 18, 38, 52, 61, 81 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L42) | 42, 47, 53, 58, 71, 112, 128, 137 |
| [dashboard/src/lib/hookDesigns.js](../dashboard/src/lib/hookDesigns.js#L28) | 28, 35, 45 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L21) | 21, 53, 66 |
| [dashboard/src/lib/pendingPlan.js](../dashboard/src/lib/pendingPlan.js#L16) | 16, 23, 28 |
| [dashboard/src/lib/tabAfterLogin.js](../dashboard/src/lib/tabAfterLogin.js#L19) | 19, 28 |
| [dashboard/src/main.jsx](../dashboard/src/main.jsx#L47) | 47 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L18) | 18, 54, 85, 93 |
| [dashboard/tools/paste-link.js](../dashboard/tools/paste-link.js#L109) | 109, 145 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L184) | 184, 210 |

</details>

<details>
<summary>Web promise rejection is replaced with an empty value</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L619) | 619, 884, 981, 1336 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L93) | 93 |
| [dashboard/src/components/ApiKeysCard.jsx](../dashboard/src/components/ApiKeysCard.jsx#L44) | 44 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L70) | 70, 80 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L904) | 904, 1013, 1524 |
| [dashboard/src/components/ContextualBroll.jsx](../dashboard/src/components/ContextualBroll.jsx#L95) | 95 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L59) | 59 |
| [dashboard/src/components/McpConnectCard.jsx](../dashboard/src/components/McpConnectCard.jsx#L92) | 92 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L240) | 240 |
| [dashboard/src/components/ObsVoiceMarker.jsx](../dashboard/src/components/ObsVoiceMarker.jsx#L17) | 17 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L33) | 33, 47 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L258) | 258 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L390) | 390, 832 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L129) | 129 |
| [dashboard/src/components/SourceCost.jsx](../dashboard/src/components/SourceCost.jsx#L63) | 63 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L272) | 272 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L243) | 243, 316 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L113) | 113 |
| [dashboard/src/components/TrialUpgradeModal.jsx](../dashboard/src/components/TrialUpgradeModal.jsx#L23) | 23 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L50) | 50 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L169) | 169 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L60) | 60 |
| [dashboard/src/lib/creatorMarketplace.js](../dashboard/src/lib/creatorMarketplace.js#L11) | 11 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L40) | 40 |

</details>

<details>
<summary>Python context manager explicitly suppresses an error</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L3349) | 3349, 5151, 5432, 5856, 5861, 6169, 8469, 9010, 10103, 10157, 10197, 10241, 10971, 12634, 12807, 12809, 12918 |
| [gpu_burn.py](../gpu_burn.py#L202) | 202 |
| [gpu_render.py](../gpu_render.py#L444) | 444 |
| [livestream.py](../livestream.py#L175) | 175 |
| [local_montages.py](../local_montages.py#L299) | 299 |
| [main.py](../main.py#L1284) | 1284, 1292, 1393, 2773, 4034, 4048, 4342, 4720 |
| [media_library_routes.py](../media_library_routes.py#L41) | 41 |
| [obs_chat.py](../obs_chat.py#L207) | 207 |
| [obs_gameplay.py](../obs_gameplay.py#L250) | 250 |
| [obs_replay_control.py](../obs_replay_control.py#L56) | 56 |
| [obs_voice.py](../obs_voice.py#L125) | 125 |
| [recut.py](../recut.py#L447) | 447 |
| [sfx.py](../sfx.py#L97) | 97 |
| [source_cache.py](../source_cache.py#L115) | 115, 119, 132, 163, 177, 285, 293, 324, 359, 405, 412, 414, 438, 606, 680, 685, 690, 722 |

</details>

<details>
<summary>Python subprocess check or filesystem errors explicitly disabled</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L86) | 86, 266 |
| [app.py](../app.py#L575) | 575, 4606, 6673, 9199, 9218, 9222, 9231 |
| [broll.py](../broll.py#L53) | 53, 89, 234 |
| [cue_effects.py](../cue_effects.py#L157) | 157 |
| [endcard.py](../endcard.py#L145) | 145, 268 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L199) | 199, 418, 449, 533 |
| [gameplay_signals.py](../gameplay_signals.py#L38) | 38 |
| [gpu_burn.py](../gpu_burn.py#L104) | 104 |
| [highlight_signals.py](../highlight_signals.py#L65) | 65 |
| [hype_engine.py](../hype_engine.py#L201) | 201 |
| [hype_judge.py](../hype_judge.py#L213) | 213 |
| [livestream.py](../livestream.py#L906) | 906, 937, 1030 |
| [local_montages.py](../local_montages.py#L238) | 238 |
| [main.py](../main.py#L751) | 751, 2381, 2516, 2672, 2786, 2796, 3672 |
| [media_library.py](../media_library.py#L219) | 219, 287 |
| [pro_mode.py](../pro_mode.py#L176) | 176, 343, 818, 831 |
| [range_media.py](../range_media.py#L165) | 165, 363, 364 |
| [recut.py](../recut.py#L361) | 361 |
| [reframe_v2.py](../reframe_v2.py#L494) | 494, 567, 679, 703, 1250 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L40) | 40 |
| [speech_cleanup.py](../speech_cleanup.py#L24) | 24 |
| [subtitles.py](../subtitles.py#L939) | 939, 1008 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L85) | 85 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L497) | 497 |
| [transcribe_backends.py](../transcribe_backends.py#L836) | 836, 958 |
| [viral_edit.py](../viral_edit.py#L523) | 523, 577 |
| [worker.py](../worker.py#L588) | 588 |

</details>

<details>
<summary>Python warnings explicitly hidden</summary>

| File | Lines |
| --- | --- |
| [main.py](../main.py#L59) | 59 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L28) | 28 |

</details>

<details>
<summary>Python lint, type, or coverage suppression</summary>

| File | Lines |
| --- | --- |
| [alembic/env.py](../alembic/env.py#L16) | 16 |
| [app.py](../app.py#L13144) | 13144 |
| [cloud/__init__.py](../cloud/__init__.py#L14) | 14, 34 |
| [cloud/analytics.py](../cloud/analytics.py#L130) | 130 |
| [cloud/auth.py](../cloud/auth.py#L173) | 173 |
| [cloud/database.py](../cloud/database.py#L85) | 85 |
| [cloud/support_ops.py](../cloud/support_ops.py#L552) | 552, 688 |
| [free_tools.py](../free_tools.py#L406) | 406, 670, 914 |
| [front.py](../front.py#L26) | 26, 27 |
| [mcp_stdio.py](../mcp_stdio.py#L33) | 33, 35, 36 |
| [tests/conftest.py](../tests/conftest.py#L19) | 19, 30 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L88) | 88, 90, 91, 92 |
| [tests/test_billing_webhook_race.py](../tests/test_billing_webhook_race.py#L20) | 20 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L19) | 19, 20 |
| [tests/test_connect_requires_plan.py](../tests/test_connect_requires_plan.py#L14) | 14 |
| [tests/test_jsonfile.py](../tests/test_jsonfile.py#L12) | 12, 13 |
| [tests/test_library_grace.py](../tests/test_library_grace.py#L23) | 23, 24, 237 |
| [tests/test_live_stream_billing.py](../tests/test_live_stream_billing.py#L16) | 16 |
| [tests/test_media_access.py](../tests/test_media_access.py#L17) | 17 |
| [tests/test_media_redirect.py](../tests/test_media_redirect.py#L14) | 14, 15 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L23) | 23 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L20) | 20 |
| [tests/test_pro_mode.py](../tests/test_pro_mode.py#L13) | 13 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L11) | 11 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L16) | 16 |
| [tests/test_reframe_endpoint.py](../tests/test_reframe_endpoint.py#L17) | 17 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L19) | 19 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L29) | 29 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L27) | 27 |
| [tests/test_ssrf_connect_guard.py](../tests/test_ssrf_connect_guard.py#L78) | 78 |
| [tests/test_static_proxy_budget.py](../tests/test_static_proxy_budget.py#L9) | 9 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L140) | 140 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L195) | 195, 213 |
| [tests/test_thumbnail_studio.py](../tests/test_thumbnail_studio.py#L10) | 10 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L21) | 21, 22 |

</details>

<details>
<summary>Web type-check or lint suppression</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L625) | 625, 869, 919, 967, 986, 1009 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L94) | 94 |
| [dashboard/src/components/LoginModal.jsx](../dashboard/src/components/LoginModal.jsx#L40) | 40 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L102) | 102, 125 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L267) | 267, 359, 484 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L120) | 120, 138, 157 |
| [dashboard/src/components/SourceCost.jsx](../dashboard/src/components/SourceCost.jsx#L68) | 68 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L115) | 115 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L9) | 9, 19 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L35) | 35 |

</details>

<details>
<summary>Shell command status explicitly ignored</summary>

| File | Lines |
| --- | --- |
| [bin/ffmpeg](../bin/ffmpeg#L67) | 67 |

</details>

<details>
<summary>TypeScript configuration weakens compiler checks</summary>

| File | Lines |
| --- | --- |
| [remotion/tsconfig.json](../remotion/tsconfig.json#L9) | 9 |
| [render-service/tsconfig.json](../render-service/tsconfig.json#L8) | 8 |

</details>

<details>
<summary>Python control flow inside finally can discard an earlier failure</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L4948) | 4948 |

</details>

<details>
<summary>Python assertion or exception placeholder in runtime logic</summary>

| File | Lines |
| --- | --- |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L75) | 75 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L31) | 31, 39, 44, 45, 56, 61, 62, 67, 71, 77, 81, 124, 129, 132, 137, 149, 164, 203, 247, 248 |
| [tests/test_account_exit.py](../tests/test_account_exit.py#L56) | 56, 57, 58, 89, 91, 130, 132, 138, 143, 146, 147, 153, 154, 159, 162, 163, 165, 177, 178, 187, 190, 219, 228, 232, 233, 237, 238, 244, 254, 274, 275, 276, 277 |
| [tests/test_account_local_purge.py](../tests/test_account_local_purge.py#L52) | 52, 53, 61, 62, 71, 72, 81, 91, 92, 104, 105, 106, 114, 124, 134, 143 |
| [tests/test_active_speaker.py](../tests/test_active_speaker.py#L16) | 16, 21, 22, 26, 32, 44, 47, 51, 57, 60, 61, 64, 68, 71, 76, 79, 82, 83, 84, 90, 94, 97, 100, 103, 111, 117, 121, 125 |
| [tests/test_age_gate.py](../tests/test_age_gate.py#L35) | 35, 36, 37, 38, 45, 46, 47, 51, 85, 86, 141, 142, 143, 152, 153, 154, 155 |
| [tests/test_agent_uploads.py](../tests/test_agent_uploads.py#L49) | 49, 51, 52, 53, 54, 59, 65, 66, 67, 72, 74, 85, 87, 88, 90, 91, 92, 93, 95, 103, 108, 109, 116, 119, 126, 128, 136, 137, 148, 149, 150, 151, 152, 160, 166, 175, 179, 194, 197, 198, 200, 202, 203, 218, 219, 234, 235 |
| [tests/test_ai_disclosure.py](../tests/test_ai_disclosure.py#L31) | 31, 36, 37, 44, 45, 51, 52, 67, 69 |
| [tests/test_alert_classify.py](../tests/test_alert_classify.py#L6) | 6, 10, 11, 12, 16, 17, 21, 22, 26, 30, 34, 38, 44, 66, 67, 80, 100, 101, 103 |
| [tests/test_alert_digest.py](../tests/test_alert_digest.py#L37) | 37, 39, 45, 51, 55, 57, 58, 67, 69, 76, 77, 90, 96, 110, 113, 116, 140, 148, 149, 150 |
| [tests/test_alerts_redaction.py](../tests/test_alerts_redaction.py#L42) | 42, 43, 49, 58, 81 |
| [tests/test_analysis_checkpoint.py](../tests/test_analysis_checkpoint.py#L18) | 18, 27, 28, 29, 43, 53, 54, 57 |
| [tests/test_api_cpu_caches.py](../tests/test_api_cpu_caches.py#L39) | 39, 45, 56, 57, 58, 67, 70, 109, 112, 120, 130, 138, 143, 144, 164, 165, 170, 171, 181, 182, 183, 184, 208 |
| [tests/test_api_keys.py](../tests/test_api_keys.py#L14) | 14, 18, 22, 24, 27, 31, 36, 39, 40, 41, 42 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L49) | 49, 50, 53, 60, 65, 75, 76, 85, 86, 105, 110, 117, 119, 120, 136, 137, 138, 142, 143, 144, 145, 153, 159, 160, 161, 163, 164, 165, 166, 175, 176, 191, 192, 195, 196, 197, 198, 217, 229 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L99) | 99, 100, 101, 114, 115, 116, 121, 122, 123, 129, 130, 131, 132, 133, 139, 140, 141, 148, 149, 151, 168, 169, 185, 188, 205, 213, 223, 224, 253, 255, 258, 259, 269, 272, 283, 301, 303, 304, 305, 314, 315, 316, 317, 349, 354 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L31) | 31, 32, 61, 62, 86, 87, 90, 91, 92, 132, 133, 147, 148, 166, 168, 181, 183, 184, 193, 195, 197, 210, 213, 214 |
| [tests/test_auto_retry.py](../tests/test_auto_retry.py#L87) | 87, 91, 95, 97, 98, 101, 109, 110, 111, 112, 113, 114, 115, 116, 123, 124, 125, 131, 137, 138, 139, 151, 153, 154, 159, 164, 175, 176, 177, 178, 180, 192 |
| [tests/test_autopilot.py](../tests/test_autopilot.py#L26) | 26, 30, 33, 38, 43, 48, 54, 60, 64, 67, 70, 78, 79, 80, 81, 140, 142, 145, 146, 150, 151, 154, 162, 167, 172, 176, 182, 185, 189, 193, 198, 202, 205, 210, 211, 217, 218, 219, 220, 221, 222, 225, 226, 227, 243, 244, 248, 249, 250, 259, 260, 262, 267, 268, 269, 270, 333, 335, 340, 341, 349, 354, 355, 356, 357, 358, 360, 363, 364, 368, 369, 370, 372, 373, 378, 380, 385, 387, 388, 389, 420, 421, 424, 425 |
| [tests/test_billing_states.py](../tests/test_billing_states.py#L28) | 28, 34, 38, 41, 49, 54, 58, 66, 70, 76, 84, 88, 95, 99 |
| [tests/test_billing_webhook_race.py](../tests/test_billing_webhook_race.py#L135) | 135, 137, 138, 146, 169, 178, 192, 199, 200, 201, 213 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L49) | 49, 59, 60, 62, 64, 65, 80, 81, 82, 85, 87, 88, 89, 90, 121, 122, 123, 128, 130, 132, 135, 137, 138, 139, 140 |
| [tests/test_broll_context.py](../tests/test_broll_context.py#L33) | 33, 34, 35, 36, 37, 46, 48, 76, 89, 91, 92, 93, 95, 98, 100, 102, 105, 107, 108, 109, 110, 111, 112, 116, 117, 118 |
| [tests/test_burned_subtitles.py](../tests/test_burned_subtitles.py#L9) | 9, 13, 19, 23, 26, 29, 30, 34, 39, 42 |
| [tests/test_camera_inset.py](../tests/test_camera_inset.py#L15) | 15, 16, 17, 18, 25, 28, 31, 37, 40, 48, 49, 55, 56, 61, 65, 75, 76, 77, 81, 89, 94, 97, 100, 106, 107, 108, 114, 115, 125, 131, 138, 144 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L108) | 108, 109, 110, 116, 117, 118, 122, 128, 129, 130, 135, 136, 142, 149, 154, 155, 171, 180, 184, 187, 188, 194, 198, 199, 200, 201, 203, 205, 209, 213, 225, 226, 227, 235, 239, 242, 243, 244, 246, 248, 253, 254, 262, 263, 268, 269, 275, 276, 277, 282, 286, 295, 299, 300, 304, 305, 307, 310, 316, 317, 318, 323, 324, 331, 336 |
| [tests/test_candidate_review.py](../tests/test_candidate_review.py#L31) | 31, 33, 34, 35, 43, 44, 45, 46, 56, 57, 83, 84, 85, 90, 91, 92, 96, 97, 98, 102, 104, 105, 106, 107, 108, 109, 110, 123, 131 |
| [tests/test_caption_bumpers.py](../tests/test_caption_bumpers.py#L25) | 25, 26, 28, 29 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L29) | 29, 31, 48, 50, 51, 52, 53, 54, 91, 98, 100, 101, 107, 115, 125, 127, 128, 130, 131, 132, 133, 135, 139, 143, 145, 146, 147 |
| [tests/test_caption_export.py](../tests/test_caption_export.py#L37) | 37, 38, 39, 40, 41, 56, 57, 79, 80, 81, 93, 94, 95, 101, 102, 103, 133, 134, 135, 141, 142, 143, 149, 154, 160, 161 |
| [tests/test_caption_lines.py](../tests/test_caption_lines.py#L25) | 25, 27, 28, 29, 30, 31, 33, 34, 41, 87, 88, 91, 93, 94, 96, 97, 98, 112, 113, 114 |
| [tests/test_caption_presets.py](../tests/test_caption_presets.py#L12) | 12, 19, 23, 24, 25, 40, 54, 55, 56, 60, 61, 63, 72, 80, 81, 96, 115, 118, 120, 121, 127, 132, 133, 142, 143, 145, 146 |
| [tests/test_caption_style_reapply.py](../tests/test_caption_style_reapply.py#L47) | 47, 48, 65, 66, 79, 80, 92, 93, 94, 95, 97, 98, 108, 111, 120, 124, 125 |
| [tests/test_caption_translation.py](../tests/test_caption_translation.py#L15) | 15, 19, 20, 21, 28, 29, 61, 62, 63, 64, 70 |
| [tests/test_caption_vocabulary.py](../tests/test_caption_vocabulary.py#L29) | 29, 31, 32, 41, 42, 52, 53, 55, 56, 58, 68, 69, 70, 71, 73, 74, 76, 77, 78, 79, 80, 82, 83, 113, 116, 120, 121, 122, 123, 125, 137, 146, 147, 149, 150 |
| [tests/test_channel_watch.py](../tests/test_channel_watch.py#L17) | 17, 50, 53, 56, 57, 58, 59, 61, 62, 63, 73, 74, 82, 83, 93, 95, 100, 110, 111, 113, 114, 120, 129, 130, 132, 133 |
| [tests/test_chat_hype.py](../tests/test_chat_hype.py#L21) | 21, 22, 24, 25, 26, 27, 28, 29, 30, 37, 46, 47, 48, 49, 61, 68, 69, 85, 93, 99 |
| [tests/test_chat_recorder.py](../tests/test_chat_recorder.py#L19) | 19, 20, 31, 39, 48, 49, 60, 62, 64, 68, 69, 79, 80, 82, 99, 102, 104, 105 |
| [tests/test_checkout_session.py](../tests/test_checkout_session.py#L50) | 50, 51, 57, 64, 65, 66, 71, 72, 77, 78, 83, 85 |
| [tests/test_clean_twin.py](../tests/test_clean_twin.py#L82) | 82, 83, 95, 96, 104, 106, 113, 125, 126, 131, 132, 149, 150, 151, 167, 171, 172, 176, 184, 189, 192, 203, 205, 209, 210, 228, 230, 239, 241, 253, 257, 277, 278, 279, 280 |
| [tests/test_cleanup_live_jobs.py](../tests/test_cleanup_live_jobs.py#L63) | 63, 64, 71, 79, 87, 94, 106, 119, 132, 141, 148, 157, 170, 193, 200, 207, 212, 226, 247 |
| [tests/test_cli_output_paths.py](../tests/test_cli_output_paths.py#L67) | 67, 77, 78, 80, 89, 96, 97, 104, 112, 119 |
| [tests/test_cli_process_flags.py](../tests/test_cli_process_flags.py#L35) | 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 53, 66, 67, 76, 84, 85 |
| [tests/test_cli_trends.py](../tests/test_cli_trends.py#L11) | 11, 12, 21, 31, 33, 34, 35, 36, 51, 52, 75, 77, 84, 85, 90, 95, 97, 98, 111, 125, 126, 127 |
| [tests/test_clip_floor.py](../tests/test_clip_floor.py#L73) | 73, 75, 76, 77, 78, 84, 85, 91, 92, 101, 138, 140, 141, 142, 143, 148, 149, 154, 155, 160, 177, 178 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L103) | 103, 104, 108, 110, 112, 113, 116, 117, 118, 120, 121, 124, 125, 126, 131, 132, 133, 134, 142, 143, 144, 145, 153, 154, 155, 161, 162, 170, 171, 172, 175, 180, 220, 223, 224, 226, 227, 228, 233, 235, 236, 238, 249, 250, 256, 257, 258, 260, 262, 263, 264, 273, 274, 276, 283, 284, 285, 289, 305, 306, 308, 322, 323, 324, 361, 362, 363, 364, 369, 370, 378, 379, 386, 387, 392, 393, 402, 403 |
| [tests/test_clip_ready_marker.py](../tests/test_clip_ready_marker.py#L37) | 37, 46, 54, 55, 59, 79 |
| [tests/test_clip_render_order.py](../tests/test_clip_render_order.py#L9) | 9, 14, 18 |
| [tests/test_clip_selection.py](../tests/test_clip_selection.py#L35) | 35, 36, 41, 44, 46, 50, 51, 52, 58, 70, 72, 76, 79, 85, 90, 95, 96, 99, 102, 103, 115, 116, 119, 120, 123, 124, 129, 132, 133, 138, 143, 149, 159, 160, 163, 179, 185, 189, 190, 197, 201, 209, 210, 214, 227, 228, 234, 239, 243, 247, 269, 274, 279, 280, 281, 287, 290, 291, 292, 297, 298, 299, 302, 303, 304, 307, 308, 334, 335, 336, 337, 338, 345, 347, 349, 350, 357, 358, 359, 364, 365, 367, 369, 375, 377, 379, 381, 387, 392, 393, 398, 399, 400, 406, 407, 408, 409, 413, 415, 420 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L39) | 39, 40, 41, 45, 68, 69, 70, 71, 72, 93, 95, 96, 97, 98, 99, 103, 106, 108, 109 |
| [tests/test_clips_ready_email.py](../tests/test_clips_ready_email.py#L20) | 20, 21, 22, 23, 32, 70, 71, 84, 85, 86, 87, 88, 89 |
| [tests/test_composition.py](../tests/test_composition.py#L61) | 61, 62, 63, 64, 75, 76, 87, 89, 92, 93, 102, 103, 104, 113, 114, 115, 120, 121, 126, 127, 134, 135, 145, 151, 152, 153, 159, 160, 161, 162, 163, 164, 165, 166, 168, 176, 177, 180, 185, 187, 197, 198, 210, 219, 220, 221, 223, 225, 233, 239, 241, 243, 249, 251, 252, 260, 264, 266, 280, 283, 292, 294, 308, 311, 312, 318, 320, 325, 326, 342, 345, 347, 356, 358, 359, 364, 365, 366 |
| [tests/test_connect_requires_plan.py](../tests/test_connect_requires_plan.py#L31) | 31, 32, 33, 56, 61, 62 |
| [tests/test_contextual_graphics.py](../tests/test_contextual_graphics.py#L22) | 22, 23, 25, 26, 28, 29, 37, 48, 50, 51, 57, 58, 60, 62, 96, 98, 101, 104, 105, 107, 109, 110, 111, 112, 114, 115 |
| [tests/test_creation_presets.py](../tests/test_creation_presets.py#L29) | 29, 31, 33, 34, 43, 45, 46, 50, 52, 53, 57, 59, 63, 65, 66, 67, 68, 69, 72, 73, 77, 78, 79, 80, 81, 82, 83, 103, 108, 111, 112, 113, 135, 145, 146 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L21) | 21, 22, 23, 28, 61, 62, 73, 74, 75, 76, 91, 98, 99, 138, 139, 141, 142, 144, 145, 149, 150, 151, 154, 155, 156, 160, 161 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L115) | 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 138, 145, 146, 156, 157, 178, 195, 205, 206, 207, 208, 219, 221, 222, 224, 225, 235, 236, 237, 238, 250, 251, 262, 263, 264, 272, 273, 281 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L48) | 48, 52, 56, 62, 65, 72, 73, 79, 80, 81, 82, 88, 89, 95, 96, 97, 111, 112, 113, 118, 119, 136, 137, 143, 144, 148, 149, 156, 172, 179, 186, 200, 218, 224, 225, 229, 244, 245, 254, 265, 266, 272, 278, 293, 311, 328, 333, 334, 338, 342, 352, 353, 354, 359, 360, 361, 366, 367, 372, 373, 374, 379, 380, 386, 388, 395 |
| [tests/test_dockerfile_onnxruntime.py](../tests/test_dockerfile_onnxruntime.py#L27) | 27, 33, 35, 42, 43, 45, 47, 54 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L41) | 41, 44, 45, 49, 50, 53, 76, 92 |
| [tests/test_download_plan.py](../tests/test_download_plan.py#L21) | 21, 36, 37, 40, 46, 51, 58, 59, 69, 71, 72, 73, 74, 75, 76, 86, 89, 93 |
| [tests/test_download_progress.py](../tests/test_download_progress.py#L19) | 19, 23, 36, 37, 39, 40 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L41) | 41, 42, 43, 93, 94, 95, 96, 97 |
| [tests/test_edit_builder.py](../tests/test_edit_builder.py#L14) | 14, 18, 19, 22, 26, 30, 41, 46, 50, 55, 58, 59, 60, 66, 67, 73, 74, 75, 76, 88, 90, 96, 97, 98, 104, 111, 112, 118 |
| [tests/test_edit_endpoint.py](../tests/test_edit_endpoint.py#L64) | 64, 82, 84, 85, 86, 94, 95, 96, 105, 107, 108, 114, 116, 117, 127, 128, 129, 130, 131, 138, 139 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L50) | 50, 52, 53, 54, 55, 56 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L45) | 45, 46, 50, 64, 69, 75, 76, 83, 85, 96, 100, 101, 125, 128, 135, 137, 138, 139, 141, 143, 145, 146, 147, 148, 172, 177, 178, 180, 181, 182 |
| [tests/test_email_policy.py](../tests/test_email_policy.py#L11) | 11, 12, 15, 16, 17, 21, 24, 27, 32, 33, 36, 38, 41, 42, 45, 51, 52, 55, 58, 59, 62, 66, 82, 92, 104, 116, 126, 130, 133, 134, 149, 150, 151, 155, 170, 172, 183, 194, 205, 217, 220, 221 |
| [tests/test_endcard.py](../tests/test_endcard.py#L36) | 36, 37, 38, 39, 50, 52, 62, 68, 69, 70, 81, 82, 89, 90, 91, 95, 103, 127, 132, 144, 145, 148, 150, 151, 153, 154, 164 |
| [tests/test_evidence_events.py](../tests/test_evidence_events.py#L70) | 70, 71, 73, 74, 77, 80, 81, 82, 94, 95, 98, 100, 108, 158, 160, 162, 163, 167, 168, 201, 203, 205, 214, 218, 223, 226, 231, 236 |
| [tests/test_export_quality.py](../tests/test_export_quality.py#L20) | 20, 21, 23, 30, 31, 40, 41, 45, 49, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 64, 72, 73, 89, 90, 91, 98, 100, 111 |
| [tests/test_fdlimit.py](../tests/test_fdlimit.py#L20) | 20, 41, 42, 47, 48, 53, 54, 59, 60, 65, 70, 78, 79, 80, 87 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L32) | 32, 34, 36, 44, 46, 47, 49, 53, 63, 64, 68, 76, 77, 80, 86, 100, 109, 115, 122, 123, 124, 131, 161, 163, 164, 174, 175, 176, 216, 217, 224, 225, 226, 227, 234, 241, 246, 247, 248, 260, 261, 262, 263, 269, 270, 276, 277, 278, 284, 291, 292, 293, 294, 298, 299, 304, 313, 314, 317, 322, 324, 326, 331, 356, 366, 372, 397, 400, 403, 406, 414, 415, 418, 431, 432, 434, 435, 437, 438, 441, 451, 452 |
| [tests/test_filename_limits.py](../tests/test_filename_limits.py#L19) | 19, 23, 30, 34, 40, 49, 52, 53, 65, 66, 67, 68, 72, 78 |
| [tests/test_frame_sampler.py](../tests/test_frame_sampler.py#L46) | 46, 48, 50, 62, 68, 78, 86, 89 |
| [tests/test_framing.py](../tests/test_framing.py#L15) | 15, 16, 17, 23, 24, 25, 26, 32, 33, 39, 45, 49, 50 |
| [tests/test_free_plan_denied.py](../tests/test_free_plan_denied.py#L26) | 26, 29, 33, 34, 37, 49, 52, 53, 77, 81, 84, 86, 89, 94, 95, 156, 160, 166, 167 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L29) | 29, 38, 50, 53, 58, 62, 66, 71, 72, 74, 85, 94, 95, 96, 97, 98, 100, 107, 108, 112, 117, 126, 127, 129, 142, 143, 163, 164, 167, 168, 174, 175, 178, 183, 185, 186, 202, 206, 208, 210, 224, 232, 237, 250, 251, 252, 253, 254, 255, 261, 264, 265, 266, 286, 328, 329, 330, 332, 334, 335, 336, 337, 345, 349, 353, 371, 372, 376, 377, 378 |
| [tests/test_gameplay_scout.py](../tests/test_gameplay_scout.py#L24) | 24, 33, 34, 35, 36, 53, 54, 55, 64, 70, 79, 80, 81, 97, 102, 130, 131, 132, 133, 134, 135 |
| [tests/test_gameplay_signals.py](../tests/test_gameplay_signals.py#L21) | 21, 22, 23, 24, 29, 30, 31, 32, 33, 40, 45, 48, 55, 58, 65, 68, 77, 78, 79, 86, 87, 91, 92, 100, 107, 108 |
| [tests/test_gemini_block_split.py](../tests/test_gemini_block_split.py#L28) | 28, 29, 32, 33, 43 |
| [tests/test_gemini_retry.py](../tests/test_gemini_retry.py#L53) | 53, 54, 60, 61, 68, 69, 82, 88, 118, 119, 172, 173 |
| [tests/test_gemini_upload_unicode_name.py](../tests/test_gemini_upload_unicode_name.py#L58) | 58, 60, 61, 63, 71, 84 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L42) | 42, 48, 50, 52, 56, 58, 59, 60, 66, 68, 69, 78, 79, 107, 111, 112, 114, 115, 124, 126, 127, 128, 132, 137, 148 |
| [tests/test_generation_controls.py](../tests/test_generation_controls.py#L23) | 23, 28, 33, 40, 45, 67, 68, 74, 75, 83, 84 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L17) | 17, 18, 19, 35, 36, 43, 51, 54, 55 |
| [tests/test_gpu_burn.py](../tests/test_gpu_burn.py#L23) | 23, 24, 27, 32, 36, 37, 41, 49, 50, 56, 61, 74, 75, 78, 82, 98, 99, 105, 107, 113, 116 |
| [tests/test_gpu_burn_equivalence.py](../tests/test_gpu_burn_equivalence.py#L110) | 110, 124, 125, 133, 151, 152 |
| [tests/test_gpu_decode.py](../tests/test_gpu_decode.py#L23) | 23, 25, 29, 30, 37, 38, 40, 42, 43, 49, 50, 60, 73, 74, 75, 84, 89, 90, 91, 92, 93, 94, 96, 97, 116, 121, 122, 123, 206, 215, 221, 222, 223, 224, 263, 264, 275, 278, 279, 288, 289, 295, 296, 297, 298, 325, 326, 338, 339, 340, 341 |
| [tests/test_gpu_render.py](../tests/test_gpu_render.py#L28) | 28, 29, 31, 32, 34, 39, 43, 44, 53, 69, 75, 80, 81, 86, 87, 92, 97, 117, 119, 120, 127, 133, 140, 172, 179, 208, 210, 211, 217, 218 |
| [tests/test_gpu_render_equivalence.py](../tests/test_gpu_render_equivalence.py#L82) | 82, 83, 84, 103, 104, 105, 129, 130, 133, 138, 158, 159, 160, 177, 179 |
| [tests/test_highlight_context.py](../tests/test_highlight_context.py#L27) | 27, 29, 31, 32, 33, 34, 36, 45, 62, 63, 64, 65, 78, 85, 91 |
| [tests/test_hook_designs.py](../tests/test_hook_designs.py#L32) | 32, 33, 36, 37, 38, 39, 42, 44, 56, 57, 61, 63, 74, 84, 85, 96, 97, 98, 99 |
| [tests/test_hook_grounding.py](../tests/test_hook_grounding.py#L24) | 24, 25, 26, 27, 36, 38, 44, 49, 56, 57, 58, 62, 73, 104, 105, 106, 107, 108, 109, 110, 111, 117, 118, 126, 127, 135, 136, 142, 143 |
| [tests/test_hook_layers.py](../tests/test_hook_layers.py#L37) | 37, 41, 45, 50, 61, 62, 88, 89, 94, 95, 101, 105, 109, 118, 124, 130, 142, 146 |
| [tests/test_hook_placement.py](../tests/test_hook_placement.py#L29) | 29, 30, 39, 41, 42, 43, 44, 52, 54, 55, 56, 58, 64, 71, 76, 83, 88, 92, 97, 102, 106, 109, 117, 131, 133, 134, 138, 168, 170, 181, 183, 184, 186, 204, 205, 207, 208, 211, 212, 222, 223, 224, 238, 242, 243, 244, 245, 248, 253, 259, 271, 272, 273, 286, 317, 329, 340, 346, 348 |
| [tests/test_hooks.py](../tests/test_hooks.py#L26) | 26, 33, 36, 39, 48, 49, 51, 55, 63, 69, 70, 71, 76, 77, 78, 83, 84, 86, 99, 103, 111, 116, 125, 126, 127, 132, 144, 147 |
| [tests/test_hype_engine.py](../tests/test_hype_engine.py#L31) | 31, 32, 33, 34, 35, 36, 45, 46, 47, 48, 55, 56, 66, 72, 81, 82, 84, 85, 87, 88, 97, 108, 111, 112, 114, 115, 122, 123, 133, 155, 157, 158, 166, 179, 181, 182, 183, 184, 195, 196, 197, 209, 210, 211 |
| [tests/test_hype_judge.py](../tests/test_hype_judge.py#L40) | 40, 41, 59, 60, 61, 62, 83, 84, 87, 108, 109, 110, 111, 112, 113, 114, 125, 134, 143, 144, 154, 155, 156, 157, 158, 171, 173, 179, 187, 195, 196, 204, 220, 221, 223, 234, 252, 257, 260, 275, 287, 288, 289, 309, 310, 311, 325, 356, 357, 358, 386, 387, 395, 396, 406 |
| [tests/test_id_path_guards.py](../tests/test_id_path_guards.py#L78) | 78, 84, 89, 94, 102, 104, 105, 111, 112, 113, 121, 122, 151, 157, 168, 169, 170, 177, 186, 193, 205, 206, 207 |
| [tests/test_invoice_subscription_status.py](../tests/test_invoice_subscription_status.py#L39) | 39, 43, 44, 49, 56, 61, 62 |
| [tests/test_job_error_text.py](../tests/test_job_error_text.py#L32) | 32, 43, 52, 57, 63, 64 |
| [tests/test_job_files_are_data.py](../tests/test_job_files_are_data.py#L27) | 27, 39, 40, 41, 58, 68, 69, 75, 89, 90, 108, 115 |
| [tests/test_jobs_concurrent_purge.py](../tests/test_jobs_concurrent_purge.py#L59) | 59, 60, 69, 70 |
| [tests/test_jsonfile.py](../tests/test_jsonfile.py#L23) | 23, 24, 44, 45, 46, 54, 55, 69, 77, 81 |
| [tests/test_layout_picker.py](../tests/test_layout_picker.py#L21) | 21, 24, 29, 33, 36, 43, 44, 50, 51, 52, 53, 61, 68, 73, 77, 78, 79, 86, 91, 99, 106, 111, 118, 124, 129, 140, 141, 149, 158, 159, 160, 174, 175, 194, 196, 199, 200 |
| [tests/test_layout_ranges.py](../tests/test_layout_ranges.py#L24) | 24, 26, 28, 31, 36, 42, 43, 59, 68, 69, 70, 73, 74, 81, 97, 106, 111, 114, 131, 134, 135, 141, 142, 143 |
| [tests/test_learning.py](../tests/test_learning.py#L31) | 31, 32, 33, 34, 40, 41, 50, 52, 63, 65, 66, 67, 75, 76, 82 |
| [tests/test_legacy_protobuf_patch.py](../tests/test_legacy_protobuf_patch.py#L17) | 17, 30, 31, 32, 33, 34, 44 |
| [tests/test_library_grace.py](../tests/test_library_grace.py#L41) | 41, 42, 47, 53, 58, 63, 68, 69, 73, 90, 93, 94, 95, 96, 97, 187, 194, 200, 201, 209, 225, 229, 301, 302 |
| [tests/test_lifecycle_emails.py](../tests/test_lifecycle_emails.py#L21) | 21, 24, 27, 28, 34, 38, 41, 42, 49, 54, 88, 89, 91, 92, 95, 96, 99, 101, 102, 106, 107, 120, 160, 161, 167, 171, 172, 173, 179, 180, 185, 186, 191, 192, 196, 197, 198, 222, 238, 239, 240, 250, 268, 269, 275, 277, 278, 279 |
| [tests/test_light_source.py](../tests/test_light_source.py#L25) | 25, 27, 32, 33, 55, 57, 59, 63, 64, 90, 92, 93, 94, 106, 108, 109, 110, 126, 133, 161, 177, 183, 184, 187 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L44) | 44, 45, 46, 50, 51, 57, 58, 59, 64, 65, 70, 72, 78, 169, 170, 172, 174, 175, 178, 180, 181, 183, 185, 186, 196, 219, 220, 221, 225, 227, 230, 232, 245, 247, 248, 249, 254, 263, 265, 281, 282, 297, 298, 299, 300, 301, 302, 303, 307, 308, 309, 310, 311, 313, 315, 318, 319, 332, 336, 337, 340, 355, 357, 365, 375, 377, 379, 380, 384, 385, 389, 392, 393 |
| [tests/test_list_jobs.py](../tests/test_list_jobs.py#L22) | 22, 23, 25, 26, 32, 46, 58, 63, 66, 67 |
| [tests/test_live_stream_billing.py](../tests/test_live_stream_billing.py#L62) | 62, 68, 72, 73, 83, 84, 90, 142, 143, 144, 145, 146, 157, 158, 159, 160, 169, 170, 187, 192, 198, 200 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L27) | 27, 47, 48, 49, 50, 71, 74, 76, 118, 119, 121, 123, 124, 125, 127, 132, 136, 138, 139, 140, 142, 143, 144, 145, 146, 148, 149, 150, 151, 152, 156, 172, 173, 175, 176, 189, 191, 197, 198, 199, 233, 234, 237, 238, 239, 241, 246, 247, 248, 286, 287, 288, 296, 308, 336, 337, 338, 342, 343, 344, 348, 349, 350, 365, 366, 378, 403, 404, 405, 406, 407, 408, 430, 432, 445, 446, 447, 448, 449, 469, 470, 484, 485, 486, 487, 488, 495, 520, 521, 522, 523, 546, 547, 548, 549, 561, 572, 585, 593, 594, 603 |
| [tests/test_llm_backend.py](../tests/test_llm_backend.py#L43) | 43, 44, 48, 49, 55, 72, 73, 74, 75, 76, 77, 78, 94, 95, 106, 113, 120, 138, 139, 140, 146, 148, 151 |
| [tests/test_local_campaign_provider.py](../tests/test_local_campaign_provider.py#L43) | 43, 46, 60, 79, 80, 81, 94, 96, 97, 110, 113, 114, 115, 137, 138, 142, 143, 144, 154, 155, 156, 165, 166, 168, 177, 178, 187, 190, 199, 200, 208 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L104) | 104, 106, 107, 108, 118, 133, 136, 139, 150, 164, 170, 181, 182, 211, 216, 223, 226, 227, 229, 230, 233, 240, 242, 252, 254, 264, 265, 276, 277, 284, 294, 295, 323, 326, 328, 334, 335, 354, 355, 356, 357, 370, 371, 383, 396, 397, 398, 414, 415, 439, 441, 444, 446, 447, 449, 453, 454, 468, 469, 470, 472, 473, 474, 480, 481, 495, 503, 505, 507, 509, 510, 521, 524, 526, 527, 528, 548, 549, 559, 560, 575, 582, 583, 587, 588, 610, 642, 648 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L29) | 29, 30, 41, 42, 43, 64, 65, 79, 80, 91, 92, 93, 102, 103 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L20) | 20, 21, 22, 23, 38, 39, 41, 42, 43, 46, 47, 55, 57, 59, 72, 73, 93, 104, 126, 127 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L54) | 54, 55, 65, 81, 82, 98, 119, 120, 135, 136, 153, 175, 197, 198, 215, 216, 217, 232, 234, 251, 252, 261, 277, 278, 279, 289, 292, 300, 313 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L30) | 30, 31, 32, 33, 34, 35, 36, 37, 48, 49, 65, 76, 112, 113, 114, 126, 142, 143, 151, 152, 160, 161, 165, 166, 168, 171, 183, 188, 189, 203, 205, 207, 208, 232, 234, 245, 250, 251, 252, 253, 254, 255, 257, 258, 260, 261, 262, 281, 282 |
| [tests/test_log_archive.py](../tests/test_log_archive.py#L43) | 43, 45, 46, 47, 56, 59, 61, 62, 63, 64, 65, 75, 84, 85, 87, 99, 107, 108, 109, 113, 118, 119, 125, 130, 150, 151, 156, 157, 176 |
| [tests/test_log_view.py](../tests/test_log_view.py#L27) | 27, 39, 40, 44, 45, 46, 47, 51, 54, 59, 74, 88 |
| [tests/test_login_code_and_actors.py](../tests/test_login_code_and_actors.py#L32) | 32, 33, 37, 46, 53, 104, 105, 106, 107, 115, 120, 129, 131, 132, 133 |
| [tests/test_mcp_endpoint.py](../tests/test_mcp_endpoint.py#L35) | 35, 36, 40, 44, 51, 65, 67, 68, 69, 76, 77, 83, 84, 88, 97, 98, 108, 110, 111, 112, 122, 123, 132, 148, 149 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L20) | 20, 21, 27, 28, 29, 30, 34, 38, 39, 43, 44, 45, 46, 48, 49, 67, 68, 70, 75, 78, 79, 84, 87, 89, 93, 118, 119, 122, 125, 130, 138, 185, 186, 187, 188, 192, 197, 205, 215, 225, 227, 228, 229, 230, 231, 235, 236, 241, 242, 249, 250, 255, 256 |
| [tests/test_mcp_protocol.py](../tests/test_mcp_protocol.py#L29) | 29, 34, 38, 39, 44, 48, 49, 53, 56, 63, 67, 69, 76, 78, 79, 85, 86, 87, 93, 105, 106, 107, 130, 131, 138, 156, 158, 159 |
| [tests/test_mcp_stdio.py](../tests/test_mcp_stdio.py#L38) | 38, 45, 46, 50, 51, 55 |
| [tests/test_mcp_ui.py](../tests/test_mcp_ui.py#L28) | 28, 33, 38, 40, 41, 47, 48, 50, 54, 58, 64, 65, 76, 78, 79, 80, 81, 88, 96, 103, 104, 111, 116, 122, 125 |
| [tests/test_media_access.py](../tests/test_media_access.py#L75) | 75, 76, 79, 82, 87, 92, 96, 100, 105, 111, 114, 117, 123, 126, 133, 139, 145, 157, 158, 168, 169, 172, 176, 183, 185, 192, 208, 210, 212, 213, 226, 247 |
| [tests/test_media_library.py](../tests/test_media_library.py#L55) | 55, 56, 60, 62, 63, 64, 65, 73, 80, 83, 84, 86, 87, 88, 90, 92, 93, 94, 97, 98, 99, 125, 129, 130, 131, 144, 145 |
| [tests/test_media_path_guard.py](../tests/test_media_path_guard.py#L26) | 26, 28, 29, 30, 39, 54, 78, 79, 80, 81 |
| [tests/test_media_redirect.py](../tests/test_media_redirect.py#L109) | 109, 111, 113, 119, 120, 124, 130, 131, 132, 139, 144, 147, 152, 157, 161, 166, 172, 176, 178, 182, 187, 193, 215, 216, 220, 227, 228, 234, 238, 246, 247, 252, 255, 258, 263, 268, 270, 298, 309 |
| [tests/test_metering_free_plan.py](../tests/test_metering_free_plan.py#L16) | 16, 20, 21, 24, 25, 28, 32, 45, 50, 55 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L28) | 28, 29, 30, 31, 34, 39, 40, 41, 43, 46, 48, 55, 61, 63, 67, 71, 75, 84, 85, 90, 95, 141, 142, 144, 145, 147, 170, 171, 173, 174, 175, 184, 185, 191, 192, 196, 211, 212, 214, 225, 234, 239, 240, 257, 259, 283, 284, 287, 297, 302, 334, 342, 350 |
| [tests/test_moment_search.py](../tests/test_moment_search.py#L25) | 25, 26, 34, 35, 40, 41, 42, 50, 51, 52, 53, 63, 64, 89, 93, 116, 119, 121, 122, 123, 126, 128, 129, 132, 134, 135, 137, 139, 140, 141, 142 |
| [tests/test_montage.py](../tests/test_montage.py#L55) | 55, 56, 57, 58, 59, 60, 61, 62, 64, 66, 67, 98, 102, 104, 107, 108, 109, 110, 111, 112, 118, 129, 132, 133, 134, 141, 142, 144, 146, 147, 148, 149, 165, 166, 168, 169 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L93) | 93, 97, 98, 122, 167, 178, 179, 188, 192, 193, 200, 206, 212, 214, 226, 227, 240, 254, 271, 276, 287, 297, 347, 349, 350, 351, 352, 354, 355, 362, 363, 364, 373, 376, 384, 387, 395, 482, 485, 504, 505, 507 |
| [tests/test_no_blocking_http_in_async.py](../tests/test_no_blocking_http_in_async.py#L48) | 48 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L55) | 55, 66, 67, 79, 80, 99, 100, 118, 119, 127, 138, 146, 147, 148, 150, 152, 165, 166, 178, 183, 185 |
| [tests/test_oauth_scopes.py](../tests/test_oauth_scopes.py#L21) | 21, 22, 23, 26, 31, 34, 37, 48, 51, 57, 64, 67, 70, 107, 113, 114 |
| [tests/test_obs_chat.py](../tests/test_obs_chat.py#L21) | 21, 22, 26, 39, 42, 43, 56, 77, 79, 80, 81, 82, 83, 84 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L23) | 23, 25, 28, 37, 48, 51, 79, 81, 85, 86, 87, 88, 93, 94, 96, 98, 100, 106, 107, 109, 110, 113, 114, 117, 118, 120 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L27) | 27, 29, 70, 72, 75, 78, 79, 81, 82, 83, 84 |
| [tests/test_onboarding_survey.py](../tests/test_onboarding_survey.py#L17) | 17, 20, 24, 27, 44, 52 |
| [tests/test_openpanel_revenue.py](../tests/test_openpanel_revenue.py#L34) | 34, 36, 37, 38, 40, 41, 42, 43, 44, 51, 52, 58, 62, 68, 76 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L25) | 25, 26, 30, 31, 32, 37, 38, 43, 47, 48, 51, 54, 57, 58, 63, 66, 79, 80, 82, 85, 89, 91, 96, 97, 98, 102, 165, 167, 168, 170, 171, 173, 177, 186, 188, 190, 193, 201, 203, 205, 209, 215, 217, 218, 219, 243, 245, 246, 249, 250, 251, 253, 275, 276, 277, 278, 308, 309, 310, 316, 317, 327, 328, 329, 333, 334, 335 |
| [tests/test_payment_required.py](../tests/test_payment_required.py#L17) | 17, 24, 26, 27, 28, 29, 36 |
| [tests/test_phantom_clips.py](../tests/test_phantom_clips.py#L49) | 49, 50, 58, 59, 60, 69, 70, 78, 79, 88, 89, 99, 109, 110, 123, 124, 134, 135 |
| [tests/test_pinterest_publishing.py](../tests/test_pinterest_publishing.py#L43) | 43, 44, 52, 72, 74, 75, 76, 78, 79, 82, 83, 84, 85, 86, 101, 112, 137, 139, 146, 149, 150, 151, 162, 165, 172, 177, 180, 181, 182, 192, 194, 195, 200, 202, 205, 210 |
| [tests/test_portable_layout.py](../tests/test_portable_layout.py#L29) | 29, 47, 48, 49, 63, 64, 66, 68 |
| [tests/test_prepared_scenes.py](../tests/test_prepared_scenes.py#L28) | 28, 31, 49, 52, 68, 73, 74, 76, 82, 83, 85, 86, 92, 117, 126, 130, 131, 134, 136, 141, 142, 150, 151, 179, 180, 181, 182 |
| [tests/test_pro_mode.py](../tests/test_pro_mode.py#L40) | 40, 47, 50, 54, 57, 60, 63, 66, 69, 75, 80, 83, 87, 93, 97, 98, 99, 100, 105, 112, 116, 128, 129, 131, 136, 140, 141, 145, 150, 157, 163, 168, 169, 171, 218, 219, 220, 221, 224, 226, 229, 231, 233, 241, 244, 245, 246, 247, 257, 259, 260, 261, 278, 283, 289, 298, 300, 311, 317, 324, 332, 334, 336, 338, 366, 367, 368, 375, 378, 385, 387, 395 |
| [tests/test_probe_anonymous_fallback.py](../tests/test_probe_anonymous_fallback.py#L66) | 66, 68, 80, 81, 96, 111 |
| [tests/test_probe_noplaylist.py](../tests/test_probe_noplaylist.py#L72) | 72, 73, 88, 89, 107, 108, 109, 122, 123 |
| [tests/test_probe_plan.py](../tests/test_probe_plan.py#L20) | 20, 24, 25, 28, 31, 32, 35, 53, 98, 99, 100, 101, 121, 122 |
| [tests/test_process_handover.py](../tests/test_process_handover.py#L76) | 76, 90, 91, 92, 93, 95, 99, 101, 103, 111, 112, 121, 126, 132, 137, 152, 153, 154, 173 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L42) | 42, 43, 44, 45, 57, 64, 75, 76, 77, 95, 96, 99, 100, 107, 124, 131, 133, 136, 137, 158, 159, 160, 192, 193, 194, 205, 208, 209, 221, 237, 238, 252, 253, 266, 267, 279, 283, 291, 293, 299, 320, 328 |
| [tests/test_project_deletion.py](../tests/test_project_deletion.py#L55) | 55, 56, 57, 58, 59, 62, 63, 64, 65, 66, 67, 76, 79, 80, 83, 99, 107, 108, 114, 115, 126, 127, 128, 129, 132, 133, 163, 164, 165, 176, 177, 196 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L34) | 34, 35, 36, 37, 38, 56, 58, 77, 78, 79, 80, 82, 84, 85, 86, 88, 89 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L34) | 34, 45, 48, 49, 53, 54, 55, 58, 80, 81, 117, 118, 121, 138, 139, 140, 148, 149, 154, 155, 165, 166, 189, 190, 191, 195, 196, 202, 203, 218, 228, 229, 230, 234, 256, 291, 297, 307, 313, 335, 341, 342, 344, 361 |
| [tests/test_proxy_watch.py](../tests/test_proxy_watch.py#L48) | 48, 53, 75, 83, 91, 93, 97, 98, 108, 110, 111, 122, 123, 130, 139, 140, 144, 154, 156, 159, 170, 172, 173, 176, 187, 196 |
| [tests/test_proxy_watch_alerts.py](../tests/test_proxy_watch_alerts.py#L27) | 27, 33, 34, 35, 41, 48, 54, 56 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L105) | 105, 112, 119, 124, 134, 136, 139, 141, 142, 143, 146, 150, 162, 165, 166, 167, 168, 169, 181, 192, 196, 197, 201, 204, 206, 208, 210, 211, 212, 228, 230, 232, 234, 237, 238, 240, 241, 256, 259, 263, 277, 282, 284, 289, 290, 293, 309, 310, 313, 314, 328, 329, 334, 335, 378, 380, 385, 387, 388, 389, 391, 394, 395, 406, 407, 413, 414, 425, 431, 432, 442, 447, 463, 464, 484, 485, 511, 512, 516, 530, 531, 544, 545, 556, 562, 563, 582, 605, 606, 609, 610, 629, 630, 633, 634, 635, 653, 663, 664, 672, 675, 676, 694, 705, 707, 710 |
| [tests/test_public_marketplace_surface.py](../tests/test_public_marketplace_surface.py#L32) | 32, 33, 34, 37, 38, 39, 40, 41, 45, 46, 47, 61, 62, 63, 64, 65, 79, 80 |
| [tests/test_punch_in.py](../tests/test_punch_in.py#L7) | 7, 11, 12, 13, 20, 24, 27, 31, 32, 35, 41, 45, 51, 56, 57, 62, 68, 69, 73, 78, 79, 84, 85, 93, 99, 107 |
| [tests/test_queue_loop_blocking.py](../tests/test_queue_loop_blocking.py#L40) | 40, 41, 42, 58, 64, 65, 125, 126, 127, 132, 133, 138, 139, 140 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L119) | 119, 142, 143, 144, 147, 148, 149, 153, 154, 155, 158, 159, 163, 164, 165, 166, 167, 170, 171, 172, 176, 177, 179, 181, 185, 186, 260, 261, 265, 271, 276, 277, 279, 286, 288, 289, 290, 291, 293, 294, 295, 296, 315, 316, 318, 320, 323, 324, 327, 328, 332, 335, 342, 349, 367, 373, 381, 382, 389, 400, 405, 408, 410, 418, 419, 434, 444, 445, 446, 447, 451, 453, 455, 456, 460, 474, 476, 478, 480, 482, 487, 489, 491, 492, 498, 500, 502, 507, 511, 515, 518, 519, 526, 527, 530, 534, 542, 547, 548, 576, 577, 578, 582, 583, 589, 592, 593, 595, 600, 609, 626, 627, 634, 636, 641, 643, 645, 647, 652, 654, 656, 661, 665, 666, 674, 675, 679, 680, 711, 712, 716, 717, 718, 719, 720, 721, 722, 724, 730, 731, 736, 742, 770, 771, 778, 788, 790, 791, 799, 824, 825, 827, 828, 837, 839, 843, 849, 852, 858, 860, 861, 866, 868, 869, 880, 889, 893, 899, 900, 944, 945, 946, 955, 960, 961, 970, 971, 972, 1006, 1012, 1013, 1014, 1016, 1033, 1037, 1038, 1039, 1040, 1068, 1070, 1072, 1074, 1075, 1076, 1078, 1079, 1080, 1086, 1095, 1096, 1098, 1103, 1106, 1107, 1116, 1125, 1153, 1154, 1186 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L61) | 61, 65, 66, 73, 81, 82, 87, 98, 99, 107, 108, 109, 118, 123, 143, 144, 145, 157, 169, 170, 171, 172, 178, 185, 186, 188, 189, 195, 201, 204, 205, 224, 225, 239, 240, 247, 249, 250, 262, 263, 268, 274, 275, 277, 278, 284, 294, 295, 296, 297, 307, 308, 316, 317, 318, 319, 342, 343, 344, 390, 400, 404, 405, 416, 417, 418, 424, 427, 435, 438, 441, 449, 462, 466, 468, 469, 484, 486, 491, 495, 497, 500, 510, 514, 523, 524, 525, 531, 532, 533, 551, 552, 553, 563, 564, 565, 583, 584, 585, 586, 598, 619, 621, 622, 661, 682 |
| [tests/test_queue_upgrade.py](../tests/test_queue_upgrade.py#L93) | 93, 96, 105, 106, 110, 111, 113, 114, 115, 116, 118, 124, 125, 126, 127, 131, 132, 133, 138, 146, 149, 150, 155, 156, 164, 167, 168, 175, 176, 192, 222, 223, 225, 226, 227, 228, 238, 244, 245, 246, 251, 252, 266, 291, 300, 301, 314, 317, 325 |
| [tests/test_queue_watch.py](../tests/test_queue_watch.py#L80) | 80, 81, 87, 89, 90, 91, 92, 93, 95, 96, 97, 103, 105, 106, 108, 109, 113, 114, 115, 120, 121, 122, 128, 129, 134, 139, 140, 144, 147, 149, 151, 153, 154, 155, 156, 161, 168, 174, 175, 181, 184, 185, 192, 198, 199, 205, 207, 208, 214, 215, 220, 222, 225, 226, 229, 230, 238, 239, 244, 254, 258, 259, 260, 261, 262, 276, 278, 302, 303, 304, 314, 316, 317, 318, 345, 346, 349, 351, 353, 354, 369, 371, 372, 377, 380, 381, 387, 388, 391, 392, 395, 396 |
| [tests/test_queue_watch_faults.py](../tests/test_queue_watch_faults.py#L98) | 98, 102, 103, 104, 110, 123, 129, 132, 133, 137, 139, 142, 143, 150, 156, 157, 158, 165, 167, 169, 170, 173, 174, 176, 179, 182, 183, 189, 192, 198, 199, 205, 206, 213, 218, 219, 226, 232, 239, 252, 255 |
| [tests/test_ranged_cut_short.py](../tests/test_ranged_cut_short.py#L82) | 82, 83, 84, 85, 86, 94, 95, 96, 102, 109, 110, 111, 112, 119, 120, 121, 122, 131, 132, 133, 134, 137, 138, 140, 180, 181, 183, 184, 194, 195 |
| [tests/test_rate_cap.py](../tests/test_rate_cap.py#L32) | 32, 40, 48, 69, 70, 78, 81, 85, 89 |
| [tests/test_recut.py](../tests/test_recut.py#L38) | 38, 43, 62, 67, 85, 86, 91, 94, 95, 96, 99, 103, 107, 111, 115, 121, 126, 127, 128, 137, 143, 154, 166, 178, 181, 182, 188, 189, 195, 196, 199, 200, 201, 207, 208, 209, 213, 214, 222, 223, 227, 231, 243, 248, 252, 262, 263, 270, 271, 285, 286, 287, 306, 307, 308, 310, 329, 331, 333, 334, 351, 352, 371, 380 |
| [tests/test_reframe_endpoint.py](../tests/test_reframe_endpoint.py#L99) | 99, 100, 101, 106, 107, 108, 111, 112, 113, 118, 120, 123, 124, 125, 127, 128, 137, 138, 146, 147, 153, 154, 165, 167, 170, 171, 172, 173, 174, 175, 177, 181, 187, 188, 201, 202, 203, 209, 214, 218, 233, 234, 240, 243, 251, 252, 253, 260, 261, 269, 271, 272 |
| [tests/test_reframe_v2.py](../tests/test_reframe_v2.py#L17) | 17, 25, 36, 40, 45, 77, 78, 79, 82, 97, 99, 106, 107, 108, 124, 125, 130, 131, 132, 139, 142, 146, 150, 153, 156, 161, 165, 170, 175, 176, 187, 196, 201, 208, 215, 227, 228, 229, 232, 233, 234, 240, 245, 254, 260 |
| [tests/test_refused_exit.py](../tests/test_refused_exit.py#L83) | 83, 84, 85, 86, 97, 98, 110, 111, 117, 126, 131, 132, 138 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L67) | 67, 68, 69, 70, 92, 93, 104, 105, 106, 107, 129, 131, 132, 133, 135, 136, 141, 142, 143 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L34) | 34, 41, 42, 44, 45, 52, 56, 59, 66, 82, 90, 91, 94, 96, 100, 101, 107, 109, 112, 113, 114, 117, 119, 120, 127, 134, 137, 140, 147, 158, 160, 161, 169, 171, 183, 190, 199, 202, 210, 214, 215, 224, 234, 248, 249, 261, 263, 264, 279, 280, 281, 282, 283, 289, 290, 303, 304, 316, 322, 323, 324, 325, 326, 333, 336, 342, 343, 346, 359, 360, 361, 362, 369, 371, 435, 436, 444, 445, 446, 447, 448, 450, 451, 460, 461, 462, 465, 476, 477, 478, 511, 512, 531, 534, 549, 551, 556, 586, 600, 601, 602, 603, 604, 605, 606, 607, 609, 627, 628, 629, 630, 632, 674, 675, 676, 677, 682, 697, 698, 699, 714, 715, 723, 736, 737, 742, 751, 752, 753, 754, 755, 757, 781, 782, 787, 789, 808, 809, 810, 816, 818, 819, 830, 831, 840, 841, 851, 853, 874, 876, 880, 887, 888, 890, 891, 898, 899, 904, 907, 908, 911, 913, 915, 917, 920, 922, 923, 924, 925, 927, 930, 932, 933, 935, 937, 947, 969, 970, 978, 980, 984, 985, 987, 989, 992, 996, 999, 1004, 1013, 1018, 1019, 1020, 1021, 1025, 1026, 1039, 1040, 1115, 1116, 1118, 1119, 1121, 1124, 1125, 1126, 1127, 1128, 1129, 1139, 1140, 1141, 1161, 1175, 1179, 1180, 1181, 1184, 1190, 1191, 1193, 1194, 1195, 1201, 1203, 1204, 1205, 1206, 1208, 1210, 1217, 1219, 1229, 1231, 1258, 1260, 1262, 1264, 1266, 1268, 1272, 1298, 1300, 1301, 1302, 1311, 1313, 1314, 1315, 1318, 1328, 1330, 1332, 1335, 1346, 1347, 1348, 1349, 1370, 1372, 1375, 1377, 1379, 1385, 1387, 1424, 1425, 1427, 1428, 1430, 1443, 1444, 1449, 1462, 1464, 1466, 1469, 1546, 1547, 1548, 1550, 1552, 1554, 1555, 1556, 1559, 1560, 1561, 1562, 1583, 1585, 1586, 1587, 1606, 1607, 1616, 1621, 1637, 1638, 1639, 1645, 1646, 1648, 1666, 1669, 1680, 1681, 1682, 1684, 1685, 1688, 1690, 1691, 1694, 1704, 1705, 1735, 1736, 1737, 1749, 1750, 1826, 1829, 1830, 1831, 1832 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L108) | 108, 110, 111, 112, 113, 114, 115, 116, 119, 120, 122, 139, 144, 149, 150, 151, 154, 155, 163, 169, 175, 176, 183, 184, 190, 191, 198, 199, 200, 214, 215, 225, 228, 229, 232, 233, 234, 235, 238, 239, 245, 247, 248, 249, 252, 253, 255, 258, 264, 265, 267, 268, 269, 272, 274, 280, 281, 289, 291, 292, 293, 295, 296, 297, 304, 305, 306, 312, 313, 314, 323, 330, 331, 333, 337, 338, 340, 341, 346, 349, 354, 357, 359, 361, 368, 369, 386, 387, 388, 392, 393, 396, 407, 408, 411 |
| [tests/test_restored_session_poll.py](../tests/test_restored_session_poll.py#L40) | 40, 44, 45, 51, 54, 55, 57, 58, 59 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L36) | 36, 50, 55, 56, 58, 70, 81, 82, 87, 93, 95 |
| [tests/test_reuse_extraction.py](../tests/test_reuse_extraction.py#L61) | 61, 63, 64, 65, 68, 69, 71, 78, 79, 89, 90, 96, 97, 99, 103, 106, 107, 111, 146, 148, 149, 150, 184, 185, 186, 195, 196, 197, 246, 249, 250, 252, 253, 254, 255, 263, 264, 265, 266, 267, 276, 282, 294 |
| [tests/test_review_login.py](../tests/test_review_login.py#L19) | 19, 21, 28, 30, 38, 39, 41, 49, 51, 52 |
| [tests/test_review_transcript.py](../tests/test_review_transcript.py#L36) | 36, 37, 42, 43, 44, 46, 47, 48, 49, 54, 56, 57, 58, 69, 73, 82, 83, 84, 85, 86, 120, 134, 135, 136, 137, 138, 140, 141, 142, 143, 144, 145, 146, 147, 148, 150, 151, 152, 155, 161, 163, 164, 165, 180, 188, 189 |
| [tests/test_scene_cut_reset.py](../tests/test_scene_cut_reset.py#L30) | 30, 40, 47, 56, 57, 64, 73, 75, 76 |
| [tests/test_screencast_layout.py](../tests/test_screencast_layout.py#L14) | 14, 18, 23, 27, 33, 34, 38, 43, 47, 58, 65, 66, 74, 75, 76, 77, 83, 87, 118, 123, 126 |
| [tests/test_screencast_wiring.py](../tests/test_screencast_wiring.py#L80) | 80, 88, 101, 112, 118, 124, 136, 153, 159, 169, 173, 174, 178, 183, 184, 189, 190, 191, 193, 198, 199, 200, 205, 206, 211, 216, 217, 221, 222, 223, 230, 231, 236, 238, 243, 244, 245, 248, 271, 273, 274, 275, 278, 282, 283 |
| [tests/test_session_only_billing.py](../tests/test_session_only_billing.py#L28) | 28, 36, 46, 47, 66, 77 |
| [tests/test_short_source_gate.py](../tests/test_short_source_gate.py#L52) | 52, 53, 61, 67, 68, 74, 81, 89, 90, 92, 93, 106, 108, 109 |
| [tests/test_signup_email_lock.py](../tests/test_signup_email_lock.py#L103) | 103, 104, 131, 132 |
| [tests/test_social_metrics.py](../tests/test_social_metrics.py#L16) | 16, 17, 25, 32, 33, 41, 42, 47, 48, 54, 55, 56, 68, 69, 74, 76, 85, 86, 87, 88 |
| [tests/test_social_platforms.py](../tests/test_social_platforms.py#L8) | 8, 9, 13, 17, 19, 20, 21, 22, 34, 35, 41, 42, 43, 44, 45, 47, 48, 53, 57, 65, 68, 74, 75 |
| [tests/test_social_post_job_gone.py](../tests/test_social_post_job_gone.py#L35) | 35, 36, 84, 85, 87 |
| [tests/test_social_profile_create.py](../tests/test_social_profile_create.py#L37) | 37, 43, 105, 107, 115 |
| [tests/test_social_tenant_isolation.py](../tests/test_social_tenant_isolation.py#L38) | 38, 41, 47, 64, 69, 79, 86, 102, 108, 109, 118, 122, 125, 130, 131, 145, 147, 148, 151, 178, 179, 180 |
| [tests/test_source_access.py](../tests/test_source_access.py#L85) | 85, 86, 90, 92, 97, 105, 115, 116, 117, 122, 123, 132, 133, 144, 145, 150, 151, 153, 158, 159, 167, 184, 185, 186, 198, 199, 213, 222, 223 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L135) | 135, 138, 139, 141, 142, 143, 150, 151, 156, 157, 161, 162, 166, 167, 168, 171, 172, 178, 179, 187, 188, 192, 193, 196, 197, 198, 208, 210, 212, 242, 243, 256, 269, 273, 277, 281, 286, 293, 294, 295, 307, 308, 312, 315, 316, 321, 322, 327, 332, 401, 404, 405, 414, 415, 417, 421, 425, 426, 431, 433, 434, 435, 441, 442, 443, 444, 448, 449, 452, 458, 463, 468, 492, 493, 515, 550, 551, 555, 556, 561, 562, 588, 591, 593, 597, 617, 618, 619 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L21) | 21, 22, 45, 47, 48, 76, 78, 79, 100, 101, 102, 106, 135, 140, 143, 144, 148, 152, 183, 194, 195, 196 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L52) | 52, 58, 59, 64, 68, 69, 70, 73, 87, 93, 94, 95, 96, 98, 99, 100, 103, 104, 113, 121, 122, 132, 141, 142, 157, 165, 166, 167, 168, 170, 174, 175, 182, 183, 185, 186, 187, 193, 194, 196, 199, 209, 210, 219, 241, 243, 262, 270, 274, 276, 277, 279, 286, 301, 304, 305, 306, 319 |
| [tests/test_sparse_speech.py](../tests/test_sparse_speech.py#L20) | 20, 23, 29, 33, 37, 42, 45, 48, 49 |
| [tests/test_speaker_captions.py](../tests/test_speaker_captions.py#L23) | 23, 25, 26, 27, 28, 30, 31, 32, 36, 44, 45, 51, 53, 54, 55, 64, 65, 66, 89, 90, 106, 108, 110, 112, 115, 116, 118, 119, 128, 129, 134, 136, 138, 139, 140 |
| [tests/test_speaker_tracker.py](../tests/test_speaker_tracker.py#L37) | 37, 45, 46, 52, 53, 60, 63, 68, 78, 93, 99, 105, 114, 120, 122, 127 |
| [tests/test_speech_cleanup.py](../tests/test_speech_cleanup.py#L27) | 27, 30, 33, 34, 40, 42, 43, 49, 50, 87, 89, 91, 93, 95, 99, 100, 101, 102, 103, 104, 105, 110, 111, 112, 113, 114 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L104) | 104, 106, 111, 136, 140, 142, 150, 153, 168, 169, 170, 182, 183, 184, 185, 194, 200, 220, 221, 281, 283, 284, 289, 290, 292, 293, 299, 300, 306, 307, 313, 314, 342, 344, 345, 350, 351, 352, 358, 359, 369, 372, 379, 386, 401, 414, 418, 420, 421, 427, 435, 450, 491, 494, 495, 496, 507, 509, 510, 534, 535, 541, 554, 556, 570, 571, 581, 582, 608, 610 |
| [tests/test_split_layout.py](../tests/test_split_layout.py#L23) | 23, 24, 28, 31, 37, 41, 45, 51, 57, 63, 70, 75, 81, 82, 83, 84, 89, 93, 94, 98, 105, 111, 115, 121, 122, 123, 131, 135 |
| [tests/test_sports_framing.py](../tests/test_sports_framing.py#L32) | 32, 33, 34, 35, 36, 37, 45, 57, 60, 61, 73, 75, 82, 93, 94, 104, 105, 106, 107, 121, 122, 123, 131, 145, 156, 157 |
| [tests/test_ssrf_connect_guard.py](../tests/test_ssrf_connect_guard.py#L32) | 32, 35, 48, 55, 56, 61, 122, 123 |
| [tests/test_ssrf_guard.py](../tests/test_ssrf_guard.py#L34) | 34, 39, 87, 115, 121, 122, 128, 129, 135, 136, 138, 139 |
| [tests/test_staged_audio_cache.py](../tests/test_staged_audio_cache.py#L26) | 26, 27, 28, 29, 30, 31, 32, 46, 48, 49, 62, 63, 77 |
| [tests/test_static_probe_cookies.py](../tests/test_static_probe_cookies.py#L75) | 75, 76, 77, 86, 94, 101, 109, 110, 111, 116 |
| [tests/test_static_proxy_budget.py](../tests/test_static_proxy_budget.py#L28) | 28, 38, 39, 44, 45, 46, 47, 48, 49, 50, 57, 59, 62, 63, 69, 89, 93, 108, 109, 110, 111, 113, 114, 115, 139, 140, 141, 147, 148, 151, 152, 159, 160 |
| [tests/test_stock_media.py](../tests/test_stock_media.py#L22) | 22, 23, 28, 29, 30, 36, 38, 39, 45, 46, 65, 66, 81, 82, 92, 95, 102, 123, 124, 127, 129, 131, 138, 140, 141, 142 |
| [tests/test_storyboard_signals.py](../tests/test_storyboard_signals.py#L23) | 23, 28, 30, 31, 37, 60, 61, 62, 68, 71 |
| [tests/test_subtitle_metering.py](../tests/test_subtitle_metering.py#L14) | 14, 18, 21, 25, 29, 32 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L23) | 23, 24, 25, 31, 36, 41, 46, 47, 63, 65, 66, 67, 68, 73, 80, 81, 82, 85, 86, 89, 90, 91, 96, 97, 98, 101, 106, 107, 108, 111, 115, 116, 119, 120, 123, 124, 127, 128, 129, 132, 133, 134, 135, 136, 149, 153, 154, 155, 156, 162, 168, 170, 171, 172, 173, 178, 184, 185, 186, 191, 195, 200, 201, 207, 209, 210, 216, 219, 225, 231, 233, 239, 242, 243, 249, 253, 254, 260, 262, 263, 269, 274, 276, 282, 285, 312, 313, 317, 319, 331, 337, 343, 349, 352, 355, 360, 362, 389, 390, 399, 403, 407, 439, 440, 441, 442, 443, 464, 465 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L59) | 59, 62, 64, 67, 68, 80, 81, 86, 87, 88, 92, 94, 97, 102, 105, 108, 114, 115, 120, 121, 132, 136, 163, 164, 169, 170, 171, 172, 173, 177, 180, 181, 186, 187, 311, 326, 327, 332, 338, 344, 347, 348, 364, 365, 366, 376, 377, 378, 379, 380, 381, 382, 387, 388, 389, 410, 411, 413, 442, 444, 446, 449, 450, 451, 452, 453, 454, 456, 460, 461, 462, 463, 472, 474, 475, 477, 479, 480, 481, 483, 484, 485, 492, 496, 497, 498, 503, 504, 506, 507, 512, 514, 519, 523, 529, 535, 538, 544, 546, 548, 549, 556, 563, 572, 573, 574, 575, 581, 582, 588, 594, 597, 606, 607, 625, 629, 634, 636, 655, 677, 682, 691, 692, 694, 695, 696, 697, 703, 704, 705, 706, 707 |
| [tests/test_sweeper_live_jobs.py](../tests/test_sweeper_live_jobs.py#L76) | 76, 110, 112, 113, 114, 115, 120, 127, 133, 134, 142, 151, 161, 167, 174, 179, 184, 199, 215, 222, 230, 259, 261, 263 |
| [tests/test_thumbnail_studio.py](../tests/test_thumbnail_studio.py#L19) | 19, 22, 27, 37, 38, 42, 44, 55, 65, 66, 68, 72, 76 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L30) | 30, 32, 33, 35, 36, 42, 50, 57, 58, 84, 85, 86, 89, 91, 93, 103, 119, 125, 129, 134, 147, 158, 197, 198, 206, 207, 213, 214, 242, 243, 266, 267, 268, 287, 288, 296, 300, 306, 313, 315, 317, 322, 326, 338, 364, 365, 366, 376, 377, 384, 393, 421, 434, 445, 446, 447, 463, 467, 479, 484, 496, 502, 507, 508, 509, 550, 552, 553, 554, 555, 566, 571, 575, 605, 606, 629, 630, 631, 633, 634, 657, 658, 660, 661, 663, 664, 665, 672, 684, 685, 695, 706, 709, 710, 711, 712, 725, 737, 745, 750, 753, 761, 779, 791, 792, 805, 811, 814, 836, 837, 868, 869, 889, 890, 891, 897, 898, 899, 901, 923, 924, 925, 933, 934, 940, 941, 942, 971, 972, 978, 979, 985, 986, 1020, 1021, 1026, 1027, 1038, 1044, 1053, 1054, 1066, 1068, 1077 |
| [tests/test_transcript_checkpoint.py](../tests/test_transcript_checkpoint.py#L34) | 34, 35, 41, 44, 52, 56, 60, 66, 70, 79, 84, 85, 86, 115, 127, 128, 129, 131, 132, 136, 137, 140, 141, 147, 148, 154, 155, 161, 164, 165 |
| [tests/test_translate.py](../tests/test_translate.py#L22) | 22, 23, 43 |
| [tests/test_translate_path_guards.py](../tests/test_translate_path_guards.py#L118) | 118, 121, 128, 133, 138, 144, 173, 199, 204, 224 |
| [tests/test_twitch_live_chat.py](../tests/test_twitch_live_chat.py#L49) | 49, 52, 53, 55, 77, 79, 86, 87, 88, 89, 90, 91, 94, 95, 111 |
| [tests/test_twitch_signals.py](../tests/test_twitch_signals.py#L6) | 6, 7, 8, 9, 10, 11, 12, 13, 21, 27, 41, 42, 43, 44, 56, 57, 58, 59, 60, 65, 67, 73, 74, 82, 88, 89, 90 |
| [tests/test_twitch_staged.py](../tests/test_twitch_staged.py#L43) | 43, 47, 48, 49, 76, 88, 89, 90, 91, 92, 120, 121, 130, 131, 132, 133, 151, 152, 153, 154, 176, 179, 181, 182, 193, 209, 210, 211, 213, 221, 222, 238, 239, 240, 241, 242, 250, 265, 266, 273, 274, 288, 297, 298, 306, 307 |
| [tests/test_unmark_after_paying.py](../tests/test_unmark_after_paying.py#L62) | 62, 63, 64, 65, 66, 67, 74, 75, 76, 83, 93, 101, 102, 103, 131, 132 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L166) | 166, 167, 168, 169, 170, 171, 174, 177, 178, 179, 180, 183, 184, 187, 193, 195, 196 |
| [tests/test_upload_long_name.py](../tests/test_upload_long_name.py#L12) | 12, 14, 15, 20, 27, 32, 34 |
| [tests/test_usage_events.py](../tests/test_usage_events.py#L13) | 13, 14, 15, 16, 17, 24, 27, 28, 29, 80, 81, 88, 93, 96, 105 |
| [tests/test_videocapture_leaks.py](../tests/test_videocapture_leaks.py#L41) | 41, 42, 49, 50 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L31) | 31, 32, 33, 35, 36, 42, 46, 53, 55, 56, 60, 63, 64, 70, 71, 73, 77, 87, 91, 108, 109, 110, 117, 119, 131, 133, 134, 135, 136, 137, 138, 139, 140, 141, 147, 148, 159, 160, 162, 163, 165, 166, 171, 178, 179, 180, 186, 187, 191, 195, 196, 197, 202, 213, 218, 219, 222, 231, 233, 234, 239, 242, 243, 261, 275, 276, 277, 278, 279, 296, 297, 298, 302, 304, 305, 306, 307 |
| [tests/test_watermark_delivery.py](../tests/test_watermark_delivery.py#L26) | 26, 27, 28, 30, 31, 37, 42, 46, 48, 50, 70, 71, 72, 80, 90, 91, 104, 106, 108, 113, 123, 145, 157, 164, 165, 166, 168, 169, 171, 177, 178, 197, 198, 200, 201, 202, 203, 211, 218, 220, 222, 233, 234, 235, 236, 237, 239, 243, 249, 250, 251, 252, 253, 254, 255, 256 |
| [tests/test_whisper_chunking.py](../tests/test_whisper_chunking.py#L23) | 23, 25, 27, 29, 35, 36, 37, 39, 48, 49, 69, 70, 71, 73, 74, 75, 90, 105, 109 |
| [tests/test_wide_layout.py](../tests/test_wide_layout.py#L34) | 34, 35, 37, 39, 44, 48, 51, 52, 56, 58, 60, 65, 69, 77, 80, 81, 86, 89, 95, 97, 104, 109, 134, 135, 139, 142, 149, 153, 155, 161, 167, 173, 176, 184, 185, 187, 196, 201, 205, 208, 212 |
| [tests/test_youtube_non_video_urls.py](../tests/test_youtube_non_video_urls.py#L31) | 31, 54, 87, 88, 89 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L39) | 39, 40, 41, 42, 56, 57, 58, 60, 61, 62, 64, 65, 69, 70, 71, 72, 73, 76, 83, 84, 89, 90, 97, 114, 124, 133, 183, 186, 187, 191, 193, 194, 221, 223, 250, 256, 259, 261, 296, 297, 300, 315, 316, 322, 331, 333, 347, 348, 349, 350, 352, 360, 381, 382, 383, 386, 392, 401, 408, 409, 411, 412, 418, 419, 420, 423, 424, 427, 433, 434, 444, 447, 458, 485, 487 |
| [tests/test_yt_clients.py](../tests/test_yt_clients.py#L14) | 14, 19, 20, 22, 23, 31, 32, 34, 38, 39, 45, 66 |

</details>

<details>
<summary>Web lossy or unchecked value coercion</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L497) | 497 |
| [dashboard/src/components/HighlightTimeline.jsx](../dashboard/src/components/HighlightTimeline.jsx#L10) | 10 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L87) | 87 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L486) | 486, 720, 753 |
| [dashboard/src/lib/api.js](../dashboard/src/lib/api.js#L19) | 19 |
| [dashboard/src/remotion/compositions/ShortVideo.tsx](../dashboard/src/remotion/compositions/ShortVideo.tsx#L15) | 15 |

</details>

<details>
<summary>Web assignment in a conditional or loose comparison</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L542) | 542, 677, 1459, 1469, 1480, 1504, 1574, 2650 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L48) | 48, 49, 110, 155, 156 |
| [dashboard/src/components/CaptionCueControls.jsx](../dashboard/src/components/CaptionCueControls.jsx#L142) | 142, 147 |
| [dashboard/src/components/ContextualGraphics.jsx](../dashboard/src/components/ContextualGraphics.jsx#L193) | 193, 194 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L183) | 183, 331 |
| [dashboard/src/components/CueEffectsEditor.jsx](../dashboard/src/components/CueEffectsEditor.jsx#L26) | 26, 94, 169, 173, 219 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L13) | 13, 14, 49 |
| [dashboard/src/components/LocalAutomationForm.jsx](../dashboard/src/components/LocalAutomationForm.jsx#L110) | 110 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L187) | 187 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L17) | 17, 18, 37, 38 |
| [dashboard/src/components/MarketplaceRewardPolicyEditor.jsx](../dashboard/src/components/MarketplaceRewardPolicyEditor.jsx#L70) | 70 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L118) | 118, 219 |
| [dashboard/src/components/UGCGallery.jsx](../dashboard/src/components/UGCGallery.jsx#L125) | 125 |
| [dashboard/src/lib/brollTimeline.js](../dashboard/src/lib/brollTimeline.js#L15) | 15 |
| [dashboard/src/lib/captionLines.js](../dashboard/src/lib/captionLines.js#L24) | 24 |
| [dashboard/src/lib/captionStyle.js](../dashboard/src/lib/captionStyle.js#L10) | 10, 15 |
| [dashboard/src/remotion/compositions/HookOverlay.tsx](../dashboard/src/remotion/compositions/HookOverlay.tsx#L67) | 67 |
| [dashboard/src/remotion/compositions/Subtitles.tsx](../dashboard/src/remotion/compositions/Subtitles.tsx#L95) | 95, 199 |
| [dashboard/src/remotion/lib/captions.ts](../dashboard/src/remotion/lib/captions.ts#L54) | 54 |

</details>

<details>
<summary>Python collection kept at module level</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L351) | 351, 356, 375, 397, 591, 707, 724, 1052, 1054, 1055, 1063, 1064, 1241, 1481, 2231, 2326, 3042, 3048, 3854, 3855, 4125, 4722, 5066, 5069, 5687, 6758, 7735, 7736, 8033, 9042, 10496, 10500, 13175, 13203, 13436, 13561, 13749, 14236, 14670 |
| [cloud/alerts.py](../cloud/alerts.py#L22) | 22, 220, 528, 529, 530, 531 |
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
| [ffmpeg_utils.py](../ffmpeg_utils.py#L407) | 407, 437 |
| [free_tools.py](../free_tools.py#L284) | 284 |
| [gpu_decode.py](../gpu_decode.py#L37) | 37, 195 |
| [learning.py](../learning.py#L55) | 55 |
| [scene_detection.py](../scene_detection.py#L142) | 142 |
| [subtitles.py](../subtitles.py#L448) | 448 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L83) | 83 |
| [worker.py](../worker.py#L133) | 133 |

</details>

<details>
<summary>Python queue, deque, or cache with no explicit bound</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L1052) | 1052 |
| [tests/test_account_exit.py](../tests/test_account_exit.py#L200) | 200 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L45) | 45 |
| [tests/test_auto_retry.py](../tests/test_auto_retry.py#L72) | 72, 168 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L31) | 31, 82 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L29) | 29, 108, 124 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L98) | 98 |
| [tests/test_jobs_concurrent_purge.py](../tests/test_jobs_concurrent_purge.py#L64) | 64 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L108) | 108 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L110) | 110 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L134) | 134 |
| [tests/test_queue_loop_blocking.py](../tests/test_queue_loop_blocking.py#L47) | 47, 79 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L79) | 79, 394, 986 |
| [tests/test_queue_upgrade.py](../tests/test_queue_upgrade.py#L33) | 33 |
| [tests/test_queue_watch.py](../tests/test_queue_watch.py#L287) | 287, 331 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L393) | 393 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L55) | 55 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L117) | 117 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L277) | 277 |

</details>

<details>
<summary>Python retention or resource limit setting</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L6679) | 6679, 6684, 8294 |
| [cloud/analytics.py](../cloud/analytics.py#L56) | 56 |
| [cloud/log_archive.py](../cloud/log_archive.py#L77) | 77, 184, 330 |
| [contextual_graphics.py](../contextual_graphics.py#L270) | 270 |
| [front_proxy.py](../front_proxy.py#L15) | 15 |
| [gameplay_signals.py](../gameplay_signals.py#L55) | 55 |
| [hooks.py](../hooks.py#L24) | 24 |
| [learning.py](../learning.py#L55) | 55 |
| [livestream.py](../livestream.py#L1025) | 1025, 1056 |
| [local_image_service.py](../local_image_service.py#L30) | 30 |
| [local_settings.py](../local_settings.py#L67) | 67 |
| [main.py](../main.py#L686) | 686 |
| [obs_replay.py](../obs_replay.py#L156) | 156 |
| [obs_voice.py](../obs_voice.py#L33) | 33 |
| [remote_worker.py](../remote_worker.py#L694) | 694, 695, 724 |
| [sports_framing.py](../sports_framing.py#L53) | 53 |
| [tests/test_log_archive.py](../tests/test_log_archive.py#L31) | 31, 92 |

</details>

<details>
<summary>Web module collection or unlimited in-flight fan-out</summary>

| File | Lines |
| --- | --- |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L3495) | 3495 |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L276) | 276 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L303) | 303 |
| [dashboard/src/components/MontageExports.jsx](../dashboard/src/components/MontageExports.jsx#L8) | 8 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L27) | 27 |
| [dashboard/src/lib/analytics.js](../dashboard/src/lib/analytics.js#L63) | 63 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L90) | 90 |

</details>

<details>
<summary>Python materializes a file, response, or process output</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L2140) | 2140, 2509, 3717, 4213, 4674, 5165, 6003, 7645, 7650, 9167, 9168, 9277, 10054, 10291, 10869, 10984, 11016, 11038, 11122, 11841, 13099, 13108, 13278, 14412, 14418, 15297 |
| [broll.py](../broll.py#L118) | 118 |
| [channel_watch.py](../channel_watch.py#L183) | 183 |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L413) | 413 |
| [cloud/autopilot.py](../cloud/autopilot.py#L467) | 467 |
| [cloud/billing.py](../cloud/billing.py#L389) | 389 |
| [cloud/log_archive.py](../cloud/log_archive.py#L275) | 275 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L207) | 207, 373, 465 |
| [cloud/support_ops.py](../cloud/support_ops.py#L1038) | 1038 |
| [cloud/videos.py](../cloud/videos.py#L412) | 412 |
| [endcard.py](../endcard.py#L134) | 134 |
| [facecam.py](../facecam.py#L53) | 53 |
| [hooks.py](../hooks.py#L202) | 202 |
| [hype_judge.py](../hype_judge.py#L345) | 345 |
| [learning.py](../learning.py#L336) | 336 |
| [livestream.py](../livestream.py#L476) | 476, 996 |
| [local_endcard_assets.py](../local_endcard_assets.py#L52) | 52, 55, 116 |
| [local_generation.py](../local_generation.py#L200) | 200 |
| [local_projects.py](../local_projects.py#L34) | 34, 75, 150 |
| [main.py](../main.py#L790) | 790, 795, 2695 |
| [marketplace_public_service.py](../marketplace_public_service.py#L25) | 25 |
| [mcp_server.py](../mcp_server.py#L891) | 891 |
| [music.py](../music.py#L33) | 33 |
| [saasshorts.py](../saasshorts.py#L690) | 690 |
| [scripts/benchmark_clipping.py](../scripts/benchmark_clipping.py#L34) | 34 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L37) | 37 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L31) | 31 |
| [tests/test_alert_digest.py](../tests/test_alert_digest.py#L38) | 38 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L136) | 136 |
| [tests/test_broll_context.py](../tests/test_broll_context.py#L108) | 108, 111, 118 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L49) | 49 |
| [tests/test_caption_lines.py](../tests/test_caption_lines.py#L26) | 26, 32, 98, 104, 113 |
| [tests/test_caption_presets.py](../tests/test_caption_presets.py#L100) | 100, 146 |
| [tests/test_caption_vocabulary.py](../tests/test_caption_vocabulary.py#L135) | 135, 150 |
| [tests/test_chat_recorder.py](../tests/test_chat_recorder.py#L48) | 48, 49 |
| [tests/test_cli_output_paths.py](../tests/test_cli_output_paths.py#L24) | 24 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L94) | 94, 99, 113, 137, 143, 151, 155, 168, 172, 269, 340 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L94) | 94, 103, 107 |
| [tests/test_clips_ready_email.py](../tests/test_clips_ready_email.py#L79) | 79 |
| [tests/test_composition.py](../tests/test_composition.py#L234) | 234 |
| [tests/test_contextual_graphics.py](../tests/test_contextual_graphics.py#L112) | 112 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L155) | 155 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L385) | 385, 392 |
| [tests/test_dockerfile_onnxruntime.py](../tests/test_dockerfile_onnxruntime.py#L17) | 17, 22 |
| [tests/test_edit_endpoint.py](../tests/test_edit_endpoint.py#L85) | 85, 96, 108, 117, 125, 128 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L30) | 30, 51 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L124) | 124, 127, 136 |
| [tests/test_endcard.py](../tests/test_endcard.py#L33) | 33, 38 |
| [tests/test_gameplay_scout.py](../tests/test_gameplay_scout.py#L109) | 109, 133 |
| [tests/test_gemini_upload_unicode_name.py](../tests/test_gemini_upload_unicode_name.py#L81) | 81 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L104) | 104, 113 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L32) | 32, 35, 55 |
| [tests/test_gpu_burn_equivalence.py](../tests/test_gpu_burn_equivalence.py#L77) | 77 |
| [tests/test_gpu_render.py](../tests/test_gpu_render.py#L178) | 178 |
| [tests/test_id_path_guards.py](../tests/test_id_path_guards.py#L84) | 84, 89, 94, 105, 113 |
| [tests/test_jsonfile.py](../tests/test_jsonfile.py#L23) | 23, 38, 45, 54 |
| [tests/test_layout_ranges.py](../tests/test_layout_ranges.py#L60) | 60, 80 |
| [tests/test_legacy_protobuf_patch.py](../tests/test_legacy_protobuf_patch.py#L17) | 17, 31, 44 |
| [tests/test_light_source.py](../tests/test_light_source.py#L91) | 91, 171 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L109) | 109, 376, 386 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L270) | 270, 522 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L40) | 40 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L233) | 233 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L206) | 206 |
| [tests/test_media_library.py](../tests/test_media_library.py#L70) | 70, 72, 87, 89 |
| [tests/test_montage.py](../tests/test_montage.py#L118) | 118, 132, 133, 149 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L209) | 209, 240 |
| [tests/test_no_blocking_http_in_async.py](../tests/test_no_blocking_http_in_async.py#L41) | 41 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L184) | 184 |
| [tests/test_oauth_scopes.py](../tests/test_oauth_scopes.py#L44) | 44 |
| [tests/test_obs_chat.py](../tests/test_obs_chat.py#L82) | 82 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L45) | 45 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L52) | 52 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L189) | 189, 204, 252 |
| [tests/test_pro_mode.py](../tests/test_pro_mode.py#L331) | 331 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L18) | 18, 193, 238, 247, 253 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L337) | 337 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L409) | 409, 789, 798, 1011, 1060, 1112 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L246) | 246, 313, 558, 586 |
| [tests/test_queue_upgrade.py](../tests/test_queue_upgrade.py#L70) | 70 |
| [tests/test_queue_watch.py](../tests/test_queue_watch.py#L352) | 352 |
| [tests/test_reframe_endpoint.py](../tests/test_reframe_endpoint.py#L101) | 101, 113, 141, 159, 180, 193, 217 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L202) | 202, 1113, 1543, 1736, 1824 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L128) | 128, 220, 335, 374, 400 |
| [tests/test_reuse_extraction.py](../tests/test_reuse_extraction.py#L98) | 98 |
| [tests/test_review_transcript.py](../tests/test_review_transcript.py#L73) | 73, 144 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L103) | 103, 104 |
| [tests/test_speaker_captions.py](../tests/test_speaker_captions.py#L24) | 24, 29, 111, 124, 140 |
| [tests/test_speech_cleanup.py](../tests/test_speech_cleanup.py#L91) | 91, 103, 113, 114 |
| [tests/test_staged_audio_cache.py](../tests/test_staged_audio_cache.py#L31) | 31, 49 |
| [tests/test_static_proxy_budget.py](../tests/test_static_proxy_budget.py#L63) | 63 |
| [tests/test_stock_media.py](../tests/test_stock_media.py#L45) | 45, 102, 141 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L64) | 64, 81, 82, 151, 163, 208, 218, 232, 241, 250, 261, 271, 284, 353, 362 |
| [tests/test_sweeper_live_jobs.py](../tests/test_sweeper_live_jobs.py#L229) | 229 |
| [tests/test_unmark_after_paying.py](../tests/test_unmark_after_paying.py#L65) | 65 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L167) | 167 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L216) | 216, 222, 261, 278 |
| [tests/test_watermark_delivery.py](../tests/test_watermark_delivery.py#L72) | 72, 91, 199 |
| [translate.py](../translate.py#L266) | 266 |

</details>

<details>
<summary>Python memory-backed media and array operations</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L12747) | 12747 |
| [cloud/videos.py](../cloud/videos.py#L393) | 393 |
| [cue_effects.py](../cue_effects.py#L145) | 145 |
| [facecam.py](../facecam.py#L179) | 179, 182, 183, 244, 247, 271, 280, 281 |
| [framing.py](../framing.py#L63) | 63 |
| [gameplay_scout.py](../gameplay_scout.py#L31) | 31, 33, 39, 58 |
| [gameplay_signals.py](../gameplay_signals.py#L127) | 127 |
| [hype_engine.py](../hype_engine.py#L200) | 200, 214, 228, 229, 243, 270, 309, 358, 359, 479, 565, 567, 591, 600 |
| [learning.py](../learning.py#L261) | 261, 269, 270, 315 |
| [local_generation.py](../local_generation.py#L173) | 173 |
| [local_image_service.py](../local_image_service.py#L57) | 57 |
| [media_library.py](../media_library.py#L98) | 98 |
| [pro_mode.py](../pro_mode.py#L219) | 219, 230, 454, 671, 747 |
| [screencast_layout.py](../screencast_layout.py#L540) | 540 |
| [scripts/regex_audit.py](../scripts/regex_audit.py#L286) | 286 |
| [sfx.py](../sfx.py#L44) | 44, 61, 87 |
| [tests/test_clip_ready_marker.py](../tests/test_clip_ready_marker.py#L21) | 21 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L34) | 34 |
| [tests/test_composition.py](../tests/test_composition.py#L275) | 275, 277, 282 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L38) | 38 |
| [tests/test_framing.py](../tests/test_framing.py#L7) | 7, 30 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L294) | 294 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L27) | 27 |
| [tests/test_gpu_decode.py](../tests/test_gpu_decode.py#L185) | 185 |
| [tests/test_hook_designs.py](../tests/test_hook_designs.py#L24) | 24, 34, 41, 43, 62 |
| [tests/test_hype_engine.py](../tests/test_hype_engine.py#L61) | 61, 71, 76, 93, 119, 127, 128, 188, 189 |
| [tests/test_login_code_and_actors.py](../tests/test_login_code_and_actors.py#L82) | 82 |
| [tests/test_prepared_scenes.py](../tests/test_prepared_scenes.py#L19) | 19, 28, 112, 175 |
| [tests/test_reframe_v2.py](../tests/test_reframe_v2.py#L55) | 55 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L166) | 166 |
| [tests/test_sports_framing.py](../tests/test_sports_framing.py#L88) | 88, 112, 153 |
| [tests/test_storyboard_signals.py](../tests/test_storyboard_signals.py#L12) | 12 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L642) | 642, 677 |
| [tests/test_wide_layout.py](../tests/test_wide_layout.py#L86) | 86, 89, 92, 100, 107 |
| [thumbnail.py](../thumbnail.py#L598) | 598, 647 |
| [transcribe_backends.py](../transcribe_backends.py#L508) | 508 |

</details>

<details>
<summary>Web copies an entire payload or creates an in-memory media buffer</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/obs-voice-worklet.js](../dashboard/public/obs-voice-worklet.js#L9) | 9, 26 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L813) | 813 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L1023) | 1023 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L62) | 62 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L361) | 361 |
| [dashboard/tools/transcript.js](../dashboard/tools/transcript.js#L162) | 162, 167 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L180) | 180 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L253) | 253, 325 |

</details>

<details>
<summary>Rust whole-payload read or materialization</summary>

| File | Lines |
| --- | --- |
| [osrender/src/burn.rs](../osrender/src/burn.rs#L134) | 134 |
| [osrender/src/main.rs](../osrender/src/main.rs#L344) | 344 |

</details>

<details>
<summary>PTX local memory or global-memory access</summary>

| File | Lines |
| --- | --- |
| [osrender/src/burn_kernels.ptx](../osrender/src/burn_kernels.ptx#L72) | 72, 79, 84, 88, 191, 198, 200, 202, 212, 219, 235, 243, 247, 248, 252, 256, 313, 332, 334, 338, 341, 346, 347, 352, 353, 357, 364, 366, 370, 373, 378, 379, 384, 385, 389, 396, 398, 402, 405, 410, 411, 416, 417, 421, 428, 430, 434, 437, 442, 443, 448, 449, 453, 475, 477, 481, 484, 489, 490, 495, 496, 500, 517, 576, 577, 594, 595, 597, 600, 602, 610, 611, 612, 613, 642, 651, 659, 677, 682, 687, 691, 725, 726 |
| [osrender/src/kernels.ptx](../osrender/src/kernels.ptx#L196) | 196, 202, 207, 213, 242, 248, 253, 259, 301, 307, 312, 318, 342, 431, 432, 433, 434, 456, 527, 540, 553, 576, 593, 610, 627, 648, 660, 672, 696, 712, 728, 744, 759, 812, 839, 842, 848, 849, 851, 857, 858, 860, 866, 867, 869, 875, 897, 899, 905 |

</details>

<details>
<summary>Python manual file, socket, or media resource lifetime</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L243) | 243, 264 |
| [app.py](../app.py#L3017) | 3017, 9469, 9993, 11712 |
| [camera_inset.py](../camera_inset.py#L210) | 210, 319, 375 |
| [chat_recorder.py](../chat_recorder.py#L109) | 109 |
| [cloud/geoip.py](../cloud/geoip.py#L230) | 230 |
| [cloud/log_archive.py](../cloud/log_archive.py#L98) | 98 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L530) | 530 |
| [frame_sampler.py](../frame_sampler.py#L85) | 85 |
| [gpu_render.py](../gpu_render.py#L376) | 376 |
| [hook_grounding.py](../hook_grounding.py#L107) | 107 |
| [hook_placement.py](../hook_placement.py#L220) | 220 |
| [layout_picker.py](../layout_picker.py#L213) | 213, 224, 239 |
| [local_automation.py](../local_automation.py#L521) | 521 |
| [local_endcard_assets.py](../local_endcard_assets.py#L29) | 29 |
| [main.py](../main.py#L584) | 584, 660, 1018, 2063, 2636, 2666, 2674, 2877, 2934, 4072, 4102, 4159 |
| [obs_replay.py](../obs_replay.py#L64) | 64, 76, 85 |
| [obs_replay_control.py](../obs_replay_control.py#L43) | 43 |
| [pro_mode.py](../pro_mode.py#L172) | 172, 339, 815, 830, 924 |
| [project_files.py](../project_files.py#L36) | 36 |
| [reframe_v2.py](../reframe_v2.py#L490) | 490, 562, 969 |
| [remote_worker.py](../remote_worker.py#L293) | 293 |
| [scene_detection.py](../scene_detection.py#L152) | 152, 238 |
| [screencast_layout.py](../screencast_layout.py#L331) | 331, 561, 645 |
| [serve.py](../serve.py#L76) | 76, 80 |
| [source_cache.py](../source_cache.py#L384) | 384 |
| [speaker_captions.py](../speaker_captions.py#L76) | 76 |
| [split_layout.py](../split_layout.py#L229) | 229 |
| [sports_framing.py](../sports_framing.py#L97) | 97 |
| [subtitles.py](../subtitles.py#L141) | 141 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L53) | 53 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L203) | 203 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L285) | 285, 334 |
| [tests/test_caption_presets.py](../tests/test_caption_presets.py#L9) | 9 |
| [tests/test_clip_ready_marker.py](../tests/test_clip_ready_marker.py#L72) | 72 |
| [tests/test_contextual_graphics.py](../tests/test_contextual_graphics.py#L49) | 49 |
| [tests/test_download_telemetry.py](../tests/test_download_telemetry.py#L36) | 36 |
| [tests/test_fdlimit.py](../tests/test_fdlimit.py#L86) | 86 |
| [tests/test_frame_sampler.py](../tests/test_frame_sampler.py#L14) | 14, 28, 39 |
| [tests/test_gpu_render.py](../tests/test_gpu_render.py#L147) | 147, 150, 154, 173 |
| [tests/test_hooks.py](../tests/test_hooks.py#L143) | 143 |
| [tests/test_light_source.py](../tests/test_light_source.py#L157) | 157 |
| [tests/test_log_archive.py](../tests/test_log_archive.py#L44) | 44 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L44) | 44, 89, 180 |
| [tests/test_onboarding_survey.py](../tests/test_onboarding_survey.py#L50) | 50 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L132) | 132, 354 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1103) | 1103, 1532, 1814 |
| [tests/test_restored_session_poll.py](../tests/test_restored_session_poll.py#L49) | 49 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L387) | 387, 397 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L232) | 232 |
| [tests/test_wide_layout.py](../tests/test_wide_layout.py#L114) | 114 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L476) | 476 |
| [thumbnail.py](../thumbnail.py#L271) | 271, 351, 647 |
| [transcribe_backends.py](../transcribe_backends.py#L147) | 147 |
| [worker.py](../worker.py#L484) | 484 |
| [yt_account.py](../yt_account.py#L184) | 184, 215, 241, 262, 354, 384, 400 |

</details>

<details>
<summary>Python temporary resources and memory maps</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L8269) | 8269, 8659, 11061, 11209, 11298 |
| [cloud/alerts.py](../cloud/alerts.py#L509) | 509 |
| [cloud/geoip.py](../cloud/geoip.py#L206) | 206 |
| [contextual_graphics.py](../contextual_graphics.py#L325) | 325 |
| [endcard.py](../endcard.py#L237) | 237 |
| [free_tools.py](../free_tools.py#L346) | 346 |
| [gameplay_scout.py](../gameplay_scout.py#L118) | 118 |
| [gpu_burn.py](../gpu_burn.py#L152) | 152 |
| [gpu_render.py](../gpu_render.py#L419) | 419 |
| [hooks.py](../hooks.py#L577) | 577 |
| [jsonfile.py](../jsonfile.py#L25) | 25 |
| [livestream.py](../livestream.py#L683) | 683 |
| [local_endcard_assets.py](../local_endcard_assets.py#L57) | 57, 94 |
| [local_generation.py](../local_generation.py#L249) | 249 |
| [main.py](../main.py#L3798) | 3798 |
| [media_library.py](../media_library.py#L233) | 233, 280 |
| [montage.py](../montage.py#L171) | 171 |
| [obs_replay_control.py](../obs_replay_control.py#L38) | 38 |
| [reframe_v2.py](../reframe_v2.py#L1161) | 1161 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L50) | 50 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L24) | 24 |
| [semantic_moments.py](../semantic_moments.py#L66) | 66 |
| [serve.py](../serve.py#L62) | 62 |
| [source_cache.py](../source_cache.py#L151) | 151, 279, 434 |
| [tests/conftest.py](../tests/conftest.py#L21) | 21 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L158) | 158, 170 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L430) | 430 |
| [transcribe_backends.py](../transcribe_backends.py#L824) | 824, 951 |
| [viral_edit.py](../viral_edit.py#L527) | 527 |
| [yt_account.py](../yt_account.py#L514) | 514 |

</details>

<details>
<summary>Web object URL, listener, observer, or media lifecycle</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/seo/nav.js](../dashboard/seo/nav.js#L229) | 229, 230, 231, 233, 234, 235 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L533) | 533, 534, 582, 583, 814, 821, 1100, 1105, 1250, 1251, 1280, 1281, 1737, 1738 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L33) | 33, 325, 343, 370, 371, 399, 400 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L97) | 97 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L196) | 196, 213, 222, 421, 422, 423, 468, 469, 470, 486, 487, 488, 522, 523, 524, 759, 768, 770, 800, 801, 802, 838, 839, 840, 925, 926, 1023, 1030 |
| [dashboard/src/components/ClipTutorial.jsx](../dashboard/src/components/ClipTutorial.jsx#L108) | 108, 109, 111, 112 |
| [dashboard/src/components/ContextualBroll.jsx](../dashboard/src/components/ContextualBroll.jsx#L69) | 69, 73, 100, 219 |
| [dashboard/src/components/ContextualGraphics.jsx](../dashboard/src/components/ContextualGraphics.jsx#L35) | 35, 63, 67, 189 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L64) | 64, 74 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L76) | 76, 84, 207, 208 |
| [dashboard/src/components/MontageBuilder.jsx](../dashboard/src/components/MontageBuilder.jsx#L56) | 56, 59, 75 |
| [dashboard/src/components/ObsVoiceMarker.jsx](../dashboard/src/components/ObsVoiceMarker.jsx#L56) | 56, 74, 100 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L22) | 22, 24 |
| [dashboard/src/components/ProfileMenu.jsx](../dashboard/src/components/ProfileMenu.jsx#L17) | 17, 18 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L260) | 260, 261, 280, 281, 282, 283, 285, 286, 287, 288 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L107) | 107, 108, 139, 401, 424, 448 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L91) | 91, 332, 335, 353 |
| [dashboard/src/components/SpeechCleanup.jsx](../dashboard/src/components/SpeechCleanup.jsx#L29) | 29, 33, 48 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L30) | 30, 32, 362, 369 |
| [dashboard/src/lib/backFromStripe.js](../dashboard/src/lib/backFromStripe.js#L13) | 13, 14 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L140) | 140, 141 |
| [dashboard/src/lib/jobPoll.js](../dashboard/src/lib/jobPoll.js#L38) | 38, 41 |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L69) | 69 |
| [dashboard/src/lib/useObsMarkerConnection.js](../dashboard/src/lib/useObsMarkerConnection.js#L35) | 35 |
| [dashboard/src/main.jsx](../dashboard/src/main.jsx#L48) | 48, 134, 135 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L29) | 29, 65, 70 |
| [dashboard/tools/metadata.js](../dashboard/tools/metadata.js#L28) | 28, 67, 105, 112 |
| [dashboard/tools/paste-link.js](../dashboard/tools/paste-link.js#L122) | 122, 140, 143 |
| [dashboard/tools/transcript.js](../dashboard/tools/transcript.js#L151) | 151, 157, 158, 159, 160, 165, 170, 173 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L37) | 37, 57, 58, 59, 60, 182, 184, 214, 215 |

</details>

<details>
<summary>Lua OBS reference and callback lifetime</summary>

| File | Lines |
| --- | --- |
| [integrations/obs/openshorts-replay.lua](../integrations/obs/openshorts-replay.lua#L34) | 34, 47, 54, 64, 72, 94, 141, 173, 175, 187, 188, 198, 199, 200, 211, 230, 274, 278, 291, 292, 293, 294, 295 |

</details>

<details>
<summary>Shell scratch path and cleanup trap</summary>

| File | Lines |
| --- | --- |
| [ops/pg_backup.sh](../ops/pg_backup.sh#L35) | 35, 42, 43, 44 |

</details>

<details>
<summary>Python detached task, thread, or executor work</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L370) | 370, 2635, 3724, 4004, 4105, 4251, 4535, 4913, 6017, 6400, 13759, 14105, 14637, 15401 |
| [cloud/billing.py](../cloud/billing.py#L676) | 676, 772 |
| [cloud/metering.py](../cloud/metering.py#L1190) | 1190 |
| [cloud/support_ops.py](../cloud/support_ops.py#L692) | 692 |
| [cloud/videos.py](../cloud/videos.py#L763) | 763 |
| [main.py](../main.py#L1718) | 1718, 3960 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L190) | 190 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L166) | 166 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1095) | 1095, 1521, 1806 |
| [tests/test_ssrf_connect_guard.py](../tests/test_ssrf_connect_guard.py#L96) | 96 |
| [worker.py](../worker.py#L507) | 507 |

</details>

<details>
<summary>Python blocking sleep, HTTP, or subprocess call</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L82) | 82 |
| [app.py](../app.py#L2440) | 2440, 2976, 6472, 6607, 6697, 11782, 11859 |
| [broll.py](../broll.py#L89) | 89, 234 |
| [channel_watch.py](../channel_watch.py#L286) | 286 |
| [chat_recorder.py](../chat_recorder.py#L164) | 164 |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L207) | 207 |
| [composition_check.py](../composition_check.py#L89) | 89 |
| [contextual_graphics.py](../contextual_graphics.py#L350) | 350 |
| [cue_effects.py](../cue_effects.py#L228) | 228 |
| [editor.py](../editor.py#L66) | 66, 405, 463, 554 |
| [endcard.py](../endcard.py#L268) | 268 |
| [export_quality.py](../export_quality.py#L41) | 41, 143 |
| [facecam.py](../facecam.py#L67) | 67, 352, 419 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L128) | 128, 198, 224, 533, 563 |
| [gameplay_signals.py](../gameplay_signals.py#L35) | 35 |
| [gpu_burn.py](../gpu_burn.py#L93) | 93, 177 |
| [gpu_decode.py](../gpu_decode.py#L58) | 58, 92 |
| [gpu_render.py](../gpu_render.py#L386) | 386, 426 |
| [hooks.py](../hooks.py#L794) | 794 |
| [hype_judge.py](../hype_judge.py#L207) | 207, 309 |
| [layout_picker.py](../layout_picker.py#L146) | 146, 156 |
| [light_source.py](../light_source.py#L245) | 245 |
| [livestream.py](../livestream.py#L900) | 900, 934, 1055 |
| [local_generation.py](../local_generation.py#L100) | 100 |
| [main.py](../main.py#L1040) | 1040, 1405, 1967, 2091, 2377, 2516, 2784, 2796, 3156, 3495, 3552, 4699 |
| [media_library.py](../media_library.py#L215) | 215, 282 |
| [music.py](../music.py#L55) | 55, 100 |
| [obs_replay.py](../obs_replay.py#L171) | 171, 191 |
| [pro_mode.py](../pro_mode.py#L98) | 98, 935, 965 |
| [range_media.py](../range_media.py#L131) | 131, 165, 325, 363 |
| [recut.py](../recut.py#L360) | 360 |
| [reframe_v2.py](../reframe_v2.py#L609) | 609, 679, 703 |
| [saasshorts.py](../saasshorts.py#L634) | 634, 653, 1039, 1062, 1196, 1287 |
| [scene_detection.py](../scene_detection.py#L93) | 93 |
| [scripts/benchmark_clipping.py](../scripts/benchmark_clipping.py#L92) | 92, 98 |
| [scripts/regex_audit.py](../scripts/regex_audit.py#L80) | 80 |
| [serve.py](../serve.py#L116) | 116 |
| [source_cache.py](../source_cache.py#L401) | 401 |
| [speech_cleanup.py](../speech_cleanup.py#L19) | 19 |
| [subtitles.py](../subtitles.py#L1008) | 1008 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L334) | 334 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L24) | 24, 29, 72 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L73) | 73 |
| [tests/test_clean_twin.py](../tests/test_clean_twin.py#L25) | 25, 65, 76, 162 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L18) | 18 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L45) | 45, 85 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L27) | 27, 29, 31, 56 |
| [tests/test_endcard.py](../tests/test_endcard.py#L26) | 26, 58, 76 |
| [tests/test_export_quality.py](../tests/test_export_quality.py#L80) | 80, 109, 110 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L135) | 135, 143, 347 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L92) | 92 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L30) | 30 |
| [tests/test_gpu_burn_equivalence.py](../tests/test_gpu_burn_equivalence.py#L57) | 57, 86, 107, 121, 143, 146 |
| [tests/test_gpu_render_equivalence.py](../tests/test_gpu_render_equivalence.py#L32) | 32, 39, 45, 52, 109, 149, 156, 166, 171 |
| [tests/test_highlight_context.py](../tests/test_highlight_context.py#L71) | 71 |
| [tests/test_hype_engine.py](../tests/test_hype_engine.py#L145) | 145, 164 |
| [tests/test_light_source.py](../tests/test_light_source.py#L139) | 139, 148, 179 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L84) | 84, 93, 192, 213, 276 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L258) | 258, 266, 303 |
| [tests/test_mcp_stdio.py](../tests/test_mcp_stdio.py#L33) | 33 |
| [tests/test_media_library.py](../tests/test_media_library.py#L37) | 37, 106, 110 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L270) | 270 |
| [tests/test_montage.py](../tests/test_montage.py#L26) | 26 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L39) | 39, 92, 94, 136, 177, 181 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L69) | 69 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L76) | 76 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L291) | 291 |
| [tests/test_queue_loop_blocking.py](../tests/test_queue_loop_blocking.py#L32) | 32, 94 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L940) | 940 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L654) | 654 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L8) | 8, 121, 122 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1110) | 1110, 1540, 1821 |
| [tests/test_restored_session_poll.py](../tests/test_restored_session_poll.py#L32) | 32 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L225) | 225 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L167) | 167 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L229) | 229 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L462) | 462 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L286) | 286, 299 |
| [tests/test_watermark_delivery.py](../tests/test_watermark_delivery.py#L120) | 120 |
| [tests/test_whisper_chunking.py](../tests/test_whisper_chunking.py#L97) | 97 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L111) | 111 |
| [transcribe_backends.py](../transcribe_backends.py#L163) | 163, 347, 958, 1327, 1340 |
| [translate.py](../translate.py#L140) | 140, 346 |
| [video_looks.py](../video_looks.py#L55) | 55 |
| [viral_edit.py](../viral_edit.py#L253) | 253, 523, 577 |
| [worker.py](../worker.py#L105) | 105, 253, 450, 550 |
| [yt_account.py](../yt_account.py#L252) | 252, 275 |

</details>

<details>
<summary>Python timeout, retry, and thread coordination</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L74) | 74, 87, 235 |
| [app.py](../app.py#L2442) | 2442, 2587, 2591, 2594, 2597, 3803, 3934, 3943, 4501, 4947, 5850, 5867, 6598, 6609, 6700, 6984, 8337, 8370, 9214, 11789, 11863, 12140, 12225, 12265, 13140, 13772, 13790, 14617, 15225, 15458, 15520, 15559 |
| [broll.py](../broll.py#L53) | 53, 89, 234 |
| [channel_watch.py](../channel_watch.py#L182) | 182 |
| [chat_recorder.py](../chat_recorder.py#L120) | 120, 137, 143, 163, 164, 165 |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L59) | 59, 302 |
| [cloud/account.py](../cloud/account.py#L210) | 210 |
| [cloud/alerts.py](../cloud/alerts.py#L194) | 194 |
| [cloud/analytics.py](../cloud/analytics.py#L55) | 55 |
| [cloud/autopilot.py](../cloud/autopilot.py#L330) | 330, 377, 408, 427, 456, 582, 731 |
| [cloud/billing.py](../cloud/billing.py#L323) | 323, 347 |
| [cloud/digest.py](../cloud/digest.py#L170) | 170 |
| [cloud/emails.py](../cloud/emails.py#L27) | 27, 31 |
| [cloud/geoip.py](../cloud/geoip.py#L160) | 160, 165, 166, 174, 247 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L280) | 280 |
| [cloud/log_archive.py](../cloud/log_archive.py#L356) | 356 |
| [cloud/metering.py](../cloud/metering.py#L578) | 578, 1181 |
| [cloud/owner_cache.py](../cloud/owner_cache.py#L74) | 74 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L725) | 725 |
| [cloud/videos.py](../cloud/videos.py#L756) | 756 |
| [composition_check.py](../composition_check.py#L92) | 92 |
| [contextual_graphics.py](../contextual_graphics.py#L350) | 350 |
| [cue_effects.py](../cue_effects.py#L157) | 157, 228 |
| [editor.py](../editor.py#L54) | 54, 64, 407, 464, 474, 554 |
| [endcard.py](../endcard.py#L145) | 145, 268 |
| [export_quality.py](../export_quality.py#L43) | 43, 143 |
| [facecam.py](../facecam.py#L70) | 70, 353, 421 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L128) | 128, 199, 418, 449 |
| [file_hosts.py](../file_hosts.py#L63) | 63 |
| [free_tools.py](../free_tools.py#L427) | 427, 452, 453, 690, 717, 718, 909 |
| [front_proxy.py](../front_proxy.py#L107) | 107 |
| [gameplay_signals.py](../gameplay_signals.py#L31) | 31, 32, 38, 165, 171, 207, 216, 224, 247, 255 |
| [gpu_burn.py](../gpu_burn.py#L93) | 93, 104, 174, 178 |
| [gpu_decode.py](../gpu_decode.py#L62) | 62, 94 |
| [gpu_render.py](../gpu_render.py#L423) | 423, 427 |
| [hooks.py](../hooks.py#L563) | 563, 640, 795 |
| [hype_engine.py](../hype_engine.py#L178) | 178, 226 |
| [hype_judge.py](../hype_judge.py#L213) | 213, 291 |
| [layout_picker.py](../layout_picker.py#L149) | 149, 160 |
| [learning.py](../learning.py#L82) | 82, 147 |
| [livestream.py](../livestream.py#L319) | 319, 687, 897, 906, 937, 1045 |
| [llm_backend.py](../llm_backend.py#L93) | 93 |
| [local_automation.py](../local_automation.py#L195) | 195 |
| [local_campaign_provider.py](../local_campaign_provider.py#L107) | 107 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L832) | 832 |
| [local_generation.py](../local_generation.py#L100) | 100, 157 |
| [local_image_service.py](../local_image_service.py#L80) | 80 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L100) | 100 |
| [local_montages.py](../local_montages.py#L296) | 296, 299, 305 |
| [local_store.py](../local_store.py#L108) | 108 |
| [main.py](../main.py#L751) | 751, 880, 1040, 1387, 1391, 1397, 1398, 1719, 2091, 2382, 2501, 2517, 2774, 2960, 3032, 3540, 3549, 3961 |
| [mcp_server.py](../mcp_server.py#L484) | 484 |
| [media_library.py](../media_library.py#L219) | 219, 287 |
| [montage.py](../montage.py#L137) | 137, 143, 204 |
| [music.py](../music.py#L55) | 55, 100 |
| [obs_chat.py](../obs_chat.py#L136) | 136, 165 |
| [obs_gameplay.py](../obs_gameplay.py#L135) | 135 |
| [obs_gameplay_feed.py](../obs_gameplay_feed.py#L55) | 55, 69, 105, 141 |
| [obs_replay.py](../obs_replay.py#L174) | 174, 195 |
| [obs_voice.py](../obs_voice.py#L94) | 94 |
| [pro_mode.py](../pro_mode.py#L920) | 920, 933, 970 |
| [range_media.py](../range_media.py#L25) | 25, 33, 94, 133, 165, 238, 310, 319, 328, 337, 364 |
| [recut.py](../recut.py#L362) | 362 |
| [reframe_v2.py](../reframe_v2.py#L609) | 609, 680, 704 |
| [saasshorts.py](../saasshorts.py#L175) | 175, 239, 598, 629, 641, 676, 692, 741, 748, 765, 815, 832, 881, 887, 929, 943, 961, 970, 999, 1008 |
| [scene_detection.py](../scene_detection.py#L94) | 94 |
| [scripts/benchmark_clipping.py](../scripts/benchmark_clipping.py#L95) | 95, 101 |
| [serve.py](../serve.py#L132) | 132 |
| [social_platforms.py](../social_platforms.py#L176) | 176 |
| [source_cache.py](../source_cache.py#L385) | 385, 392 |
| [speaker_captions.py](../speaker_captions.py#L94) | 94, 98 |
| [speech_cleanup.py](../speech_cleanup.py#L24) | 24 |
| [stock_media.py](../stock_media.py#L36) | 36, 96, 154 |
| [storyboard_signals.py](../storyboard_signals.py#L52) | 52, 55, 60, 65, 144, 146, 149 |
| [subtitles.py](../subtitles.py#L939) | 939, 1009 |
| [tests/test_account_exit.py](../tests/test_account_exit.py#L211) | 211 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L54) | 54, 57 |
| [tests/test_auto_retry.py](../tests/test_auto_retry.py#L63) | 63, 78 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L28) | 28, 34, 41, 48, 75 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L22) | 22, 33, 44 |
| [tests/test_delivery_outside_slot.py](../tests/test_delivery_outside_slot.py#L95) | 95, 193 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L169) | 169, 178, 185, 198 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L44) | 44 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L60) | 60, 68 |
| [tests/test_export_quality.py](../tests/test_export_quality.py#L83) | 83 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L94) | 94 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L31) | 31, 40 |
| [tests/test_highlight_context.py](../tests/test_highlight_context.py#L73) | 73, 82 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L354) | 354, 365 |
| [tests/test_live_stream_billing.py](../tests/test_live_stream_billing.py#L50) | 50 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L170) | 170, 262, 268, 294, 307 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L296) | 296, 317 |
| [tests/test_mcp_stdio.py](../tests/test_mcp_stdio.py#L36) | 36 |
| [tests/test_media_library.py](../tests/test_media_library.py#L40) | 40, 109, 112, 123, 128 |
| [tests/test_montage.py](../tests/test_montage.py#L27) | 27, 125, 127 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L484) | 484 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L40) | 40, 91, 93, 137, 177, 183 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L73) | 73 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L61) | 61, 87 |
| [tests/test_portable_layout.py](../tests/test_portable_layout.py#L28) | 28 |
| [tests/test_probe_anonymous_fallback.py](../tests/test_probe_anonymous_fallback.py#L91) | 91, 106 |
| [tests/test_probe_noplaylist.py](../tests/test_probe_noplaylist.py#L60) | 60 |
| [tests/test_probe_plan.py](../tests/test_probe_plan.py#L52) | 52, 65 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L326) | 326 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L77) | 77, 108, 253 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L660) | 660, 672, 678 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L1095) | 1095, 1107, 1109, 1113, 1521, 1536, 1538, 1543, 1806, 1818, 1820, 1824 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L490) | 490 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L173) | 173, 192 |
| [tests/test_ssrf_connect_guard.py](../tests/test_ssrf_connect_guard.py#L96) | 96 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L474) | 474, 478, 699, 704 |
| [tests/test_twitch_staged.py](../tests/test_twitch_staged.py#L199) | 199, 203, 263 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L102) | 102 |
| [tests/test_youtube_non_video_urls.py](../tests/test_youtube_non_video_urls.py#L81) | 81 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L339) | 339 |
| [transcribe_backends.py](../transcribe_backends.py#L115) | 115, 120, 350, 959, 1330, 1343 |
| [translate.py](../translate.py#L184) | 184, 221, 260 |
| [twitch_live_chat.py](../twitch_live_chat.py#L127) | 127, 181, 210 |
| [twitch_signals.py](../twitch_signals.py#L197) | 197 |
| [video_looks.py](../video_looks.py#L55) | 55 |
| [viral_edit.py](../viral_edit.py#L254) | 254, 523, 577 |
| [worker.py](../worker.py#L90) | 90, 95, 208, 242, 251, 265, 296, 323, 358, 438, 448, 508, 528, 621 |
| [youtube_io.py](../youtube_io.py#L54) | 54 |
| [yt_account.py](../yt_account.py#L232) | 232, 250, 255, 274, 289, 290, 292 |

</details>

<details>
<summary>Web detached promise or interval scheduling</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L295) | 295, 296, 877, 1020, 1112, 1130 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L47) | 47, 55, 89 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L153) | 153, 154, 155 |
| [dashboard/src/components/CaptionSpeakerTools.jsx](../dashboard/src/components/CaptionSpeakerTools.jsx#L50) | 50 |
| [dashboard/src/components/CaptionVocabularyPreview.jsx](../dashboard/src/components/CaptionVocabularyPreview.jsx#L18) | 18 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L933) | 933, 934 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L53) | 53 |
| [dashboard/src/components/ContextualBroll.jsx](../dashboard/src/components/ContextualBroll.jsx#L141) | 141 |
| [dashboard/src/components/ContextualGraphics.jsx](../dashboard/src/components/ContextualGraphics.jsx#L113) | 113 |
| [dashboard/src/components/CreationPresetPicker.jsx](../dashboard/src/components/CreationPresetPicker.jsx#L20) | 20 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L267) | 267, 274, 275, 276 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L17) | 17, 34, 57 |
| [dashboard/src/components/GenerationHookEditor.jsx](../dashboard/src/components/GenerationHookEditor.jsx#L12) | 12 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L32) | 32 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L120) | 120 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L38) | 38, 50 |
| [dashboard/src/components/LiveReplaysTab.jsx](../dashboard/src/components/LiveReplaysTab.jsx#L21) | 21, 26, 37 |
| [dashboard/src/components/LocalCaptionVocabulary.jsx](../dashboard/src/components/LocalCaptionVocabulary.jsx#L24) | 24 |
| [dashboard/src/components/LocalGenerationTab.jsx](../dashboard/src/components/LocalGenerationTab.jsx#L29) | 29, 36, 37, 38 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L200) | 200 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L13) | 13 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L117) | 117 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L15) | 15 |
| [dashboard/src/components/MontageBuilder.jsx](../dashboard/src/components/MontageBuilder.jsx#L39) | 39 |
| [dashboard/src/components/MontageExports.jsx](../dashboard/src/components/MontageExports.jsx#L21) | 21 |
| [dashboard/src/components/PinterestBoardSelect.jsx](../dashboard/src/components/PinterestBoardSelect.jsx#L16) | 16 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L35) | 35, 140 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L382) | 382, 418, 439 |
| [dashboard/src/components/ReviewMomentSearch.jsx](../dashboard/src/components/ReviewMomentSearch.jsx#L32) | 32 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L164) | 164, 172, 183, 187, 194, 334 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L75) | 75, 82, 83, 84 |
| [dashboard/src/components/SocialAnalyticsCard.jsx](../dashboard/src/components/SocialAnalyticsCard.jsx#L37) | 37 |
| [dashboard/src/components/SourceCredit.jsx](../dashboard/src/components/SourceCredit.jsx#L12) | 12 |
| [dashboard/src/components/SpeechCleanup.jsx](../dashboard/src/components/SpeechCleanup.jsx#L82) | 82 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L242) | 242, 281 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L341) | 341, 417 |
| [dashboard/src/components/UGCGallery.jsx](../dashboard/src/components/UGCGallery.jsx#L21) | 21 |
| [dashboard/src/lib/projectEdits.js](../dashboard/src/lib/projectEdits.js#L33) | 33 |

</details>

<details>
<summary>Shell or Dockerfile background job and bounded wait</summary>

| File | Lines |
| --- | --- |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml#L23) | 23 |

</details>

<details>
<summary>SQL statement can materialize a large result or change many rows</summary>

| File | Lines |
| --- | --- |
| [cloud/alerts.py](../cloud/alerts.py#L153) | 153 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L292) | 292 |
| [learning.py](../learning.py#L174) | 174, 218 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L59) | 59 |
| [tests/test_yt_account.py](../tests/test_yt_account.py#L309) | 309 |

</details>

<details>
<summary>Database result materialization, transaction, or durability</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L954) | 954, 6013, 9078 |
| [caption_controls.py](../caption_controls.py#L125) | 125, 127 |
| [cloud/account.py](../cloud/account.py#L239) | 239, 423 |
| [cloud/api_keys.py](../cloud/api_keys.py#L68) | 68, 103, 147 |
| [cloud/auth.py](../cloud/auth.py#L300) | 300, 359, 378, 401, 451, 474, 543, 602 |
| [cloud/autopilot.py](../cloud/autopilot.py#L492) | 492, 523, 547, 553, 623, 698, 763, 962, 1075 |
| [cloud/billing.py](../cloud/billing.py#L97) | 97, 410, 466, 599, 717 |
| [cloud/cancellation.py](../cloud/cancellation.py#L239) | 239, 284, 333, 366, 405 |
| [cloud/database.py](../cloud/database.py#L19) | 19, 22, 24, 25, 27, 29, 31, 33, 34, 35, 36, 37, 91, 114, 115 |
| [cloud/digest.py](../cloud/digest.py#L81) | 81 |
| [cloud/evidence.py](../cloud/evidence.py#L62) | 62, 99, 132 |
| [cloud/lifecycle.py](../cloud/lifecycle.py#L111) | 111 |
| [cloud/marketing.py](../cloud/marketing.py#L84) | 84 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L236) | 236, 361, 412, 449, 488 |
| [cloud/media_redirect.py](../cloud/media_redirect.py#L88) | 88 |
| [cloud/metering.py](../cloud/metering.py#L1) | 1, 3, 12, 14, 101, 162, 637, 663, 827, 908, 988, 998, 1007, 1032, 1063, 1127, 1128 |
| [cloud/oauth.py](../cloud/oauth.py#L142) | 142 |
| [cloud/onboarding.py](../cloud/onboarding.py#L98) | 98 |
| [cloud/project_deletion.py](../cloud/project_deletion.py#L39) | 39, 40, 42, 63 |
| [cloud/proxy_ledger.py](../cloud/proxy_ledger.py#L99) | 99 |
| [cloud/social_profiles.py](../cloud/social_profiles.py#L92) | 92 |
| [cloud/support_ops.py](../cloud/support_ops.py#L348) | 348, 354, 362, 366, 371, 424, 430, 434, 476, 482, 491, 1128, 1144, 1146, 1149 |
| [cloud/videos.py](../cloud/videos.py#L174) | 174, 324, 507, 581, 607, 664, 724 |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/seo/data.js](../dashboard/seo/data.js#L369) | 369, 468, 527 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L697) | 697, 1817 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L75) | 75, 343, 353, 358, 366, 390, 440, 870, 879, 1462, 1469, 1487, 1501, 1504, 1505, 1516, 1518 |
| [learning.py](../learning.py#L152) | 152, 160, 161, 246, 295, 299 |
| [local_automation.py](../local_automation.py#L372) | 372, 537, 606, 607, 641, 655 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L202) | 202, 392, 473, 485, 589, 900, 902, 977 |
| [local_creation_presets.py](../local_creation_presets.py#L64) | 64, 87 |
| [local_endcard_assets.py](../local_endcard_assets.py#L47) | 47, 130 |
| [local_layout_presets.py](../local_layout_presets.py#L27) | 27, 38 |
| [local_marketplace.py](../local_marketplace.py#L146) | 146, 147, 148, 149 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L551) | 551, 745 |
| [local_marketplace_public.py](../local_marketplace_public.py#L179) | 179, 242, 243, 244, 274 |
| [local_montages.py](../local_montages.py#L219) | 219, 250, 354 |
| [local_settings.py](../local_settings.py#L30) | 30 |
| [local_store.py](../local_store.py#L22) | 22, 23, 24, 25, 26, 27, 120, 121, 123, 137 |
| [remote_worker.py](../remote_worker.py#L312) | 312 |
| [scene_detection.py](../scene_detection.py#L172) | 172 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L9) | 9 |
| [scripts/regex_audit.py](../scripts/regex_audit.py#L267) | 267 |
| [scripts/regex_audit_rules.py](../scripts/regex_audit_rules.py#L114) | 114, 184, 185 |
| [semantic_moments.py](../semantic_moments.py#L36) | 36, 39, 52 |
| [sports_framing.py](../sports_framing.py#L218) | 218 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L114) | 114, 115, 128 |
| [tests/test_autopilot.py](../tests/test_autopilot.py#L97) | 97, 315 |
| [tests/test_billing_webhook_race.py](../tests/test_billing_webhook_race.py#L4) | 4, 11, 57 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L40) | 40 |
| [tests/test_cleanup_live_jobs.py](../tests/test_cleanup_live_jobs.py#L236) | 236 |
| [tests/test_cli_trends.py](../tests/test_cli_trends.py#L111) | 111 |
| [tests/test_evidence_events.py](../tests/test_evidence_events.py#L39) | 39 |
| [tests/test_free_plan_denied.py](../tests/test_free_plan_denied.py#L129) | 129 |
| [tests/test_library_grace.py](../tests/test_library_grace.py#L137) | 137, 266, 271 |
| [tests/test_live_stream_billing.py](../tests/test_live_stream_billing.py#L114) | 114 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L233) | 233, 265, 277, 357, 371, 397, 398, 415, 588 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L93) | 93 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L136) | 136 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L114) | 114, 161, 282 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L161) | 161 |
| [tests/test_pinterest_publishing.py](../tests/test_pinterest_publishing.py#L97) | 97 |
| [tests/test_prepared_scenes.py](../tests/test_prepared_scenes.py#L31) | 31, 122 |
| [tests/test_project_archive.py](../tests/test_project_archive.py#L121) | 121 |
| [tests/test_project_deletion.py](../tests/test_project_deletion.py#L101) | 101, 103, 119, 132 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L20) | 20, 48, 74, 76, 78, 80, 82 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L139) | 139, 285, 327, 623 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L213) | 213, 219 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L123) | 123 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L89) | 89, 106, 108, 125, 126, 145, 195, 207, 229, 243, 259, 269, 295, 299, 309, 523, 570, 617, 640, 747, 773, 786, 788, 799, 827, 838, 852, 869, 885, 896, 942, 975, 1009, 1200, 1202, 1215, 1369, 1371, 1391, 1580, 1604, 1613, 1619, 1663, 1699 |
| [tests/test_signup_email_lock.py](../tests/test_signup_email_lock.py#L10) | 10, 53 |
| [tests/test_social_profile_create.py](../tests/test_social_profile_create.py#L71) | 71 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L246) | 246 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L220) | 220, 241, 264, 357, 398, 425, 647, 701 |
| [tests/test_sweeper_live_jobs.py](../tests/test_sweeper_live_jobs.py#L5) | 5, 6 |
| [tests/test_twitch_staged.py](../tests/test_twitch_staged.py#L298) | 298 |
| [tests/test_unmark_after_paying_e2e.py](../tests/test_unmark_after_paying_e2e.py#L76) | 76 |
| [thumbnail.py](../thumbnail.py#L530) | 530 |

</details>

<details>
<summary>Python subprocess results and filesystem durability</summary>

| File | Lines |
| --- | --- |
| [active_speaker.py](../active_speaker.py#L82) | 82, 264, 303, 304 |
| [analysis_checkpoint.py](../analysis_checkpoint.py#L7) | 7, 66 |
| [app.py](../app.py#L77) | 77, 568, 575, 1271, 1409, 1431, 1885, 2382, 2440, 2443, 2651, 2777, 3323, 3900, 4606, 5737, 5743, 5751, 5755, 5758, 5763, 5816, 5817, 5839, 5884, 5904, 5907, 5908, 5911, 5916, 6095, 6097, 6098, 6138, 6139, 6150, 6153, 6161, 6162, 6167, 6358, 6545, 6550, 6553, 6560, 6607, 6673, 6697, 7440, 7770, 7786, 8046, 8089, 8261, 8273, 8513, 8589, 8657, 8665, 8784, 9199, 9218, 9222, 9231, 9274, 9276, 9549, 10147, 10303, 10784, 10921, 10962, 11026, 11129, 11556, 11744, 11782, 11859, 12057, 12352, 12628, 12710, 12805, 12914, 13066, 13111 |
| [broll.py](../broll.py#L13) | 13, 53, 89, 95, 97, 234, 235 |
| [candidate_review.py](../candidate_review.py#L7) | 7, 54 |
| [clean_twin.py](../clean_twin.py#L65) | 65, 144, 154, 157 |
| [cloud/geoip.py](../cloud/geoip.py#L211) | 211 |
| [cloud/metering.py](../cloud/metering.py#L68) | 68, 573 |
| [cloud/queue_mode.py](../cloud/queue_mode.py#L424) | 424 |
| [cloud/queue_watch.py](../cloud/queue_watch.py#L513) | 513 |
| [cloud/source_archive.py](../cloud/source_archive.py#L261) | 261 |
| [cloud/static_proxy_budget.py](../cloud/static_proxy_budget.py#L102) | 102 |
| [composition_check.py](../composition_check.py#L89) | 89, 95 |
| [contextual_graphics.py](../contextual_graphics.py#L350) | 350, 351 |
| [cue_effects.py](../cue_effects.py#L154) | 154, 228, 229 |
| [editor.py](../editor.py#L405) | 405, 411, 463, 474, 554 |
| [endcard.py](../endcard.py#L16) | 16, 109, 111, 145, 268, 269 |
| [export_quality.py](../export_quality.py#L41) | 41, 143, 149 |
| [facecam.py](../facecam.py#L67) | 67, 74, 352, 419 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L128) | 128, 129, 134, 198, 206, 340, 346, 415, 446, 533, 538, 539 |
| [frame_sampler.py](../frame_sampler.py#L85) | 85, 127 |
| [gameplay_signals.py](../gameplay_signals.py#L35) | 35 |
| [gpu_burn.py](../gpu_burn.py#L93) | 93, 101, 177, 181, 183 |
| [gpu_decode.py](../gpu_decode.py#L58) | 58, 92, 95, 151 |
| [gpu_render.py](../gpu_render.py#L426) | 426, 428 |
| [highlight_signals.py](../highlight_signals.py#L65) | 65 |
| [hooks.py](../hooks.py#L560) | 560, 601, 602, 640, 728, 729, 740, 741, 794, 796, 824, 859, 862, 865 |
| [hype_engine.py](../hype_engine.py#L201) | 201 |
| [hype_judge.py](../hype_judge.py#L38) | 38, 207, 214, 370 |
| [jsonfile.py](../jsonfile.py#L18) | 18, 39 |
| [layout_picker.py](../layout_picker.py#L146) | 146, 156 |
| [learning.py](../learning.py#L36) | 36, 322 |
| [light_source.py](../light_source.py#L245) | 245, 246, 286, 359 |
| [livestream.py](../livestream.py#L22) | 22, 173, 625, 885, 900, 934, 1029, 1056, 1132 |
| [local_endcard_assets.py](../local_endcard_assets.py#L13) | 13, 61, 62 |
| [local_generation.py](../local_generation.py#L16) | 16, 100, 101, 319, 322, 325, 333 |
| [local_montages.py](../local_montages.py#L173) | 173, 189, 224, 238, 408 |
| [local_projects.py](../local_projects.py#L13) | 13, 181 |
| [main.py](../main.py#L56) | 56, 748, 1040, 1041, 1330, 1759, 2091, 2300, 2377, 2498, 2516, 2518, 2520, 2521, 2666, 2777, 2784, 2796, 2833, 2972, 3495, 3496, 3672, 4404, 4409, 4711 |
| [media_library.py](../media_library.py#L215) | 215, 282 |
| [media_library_routes.py](../media_library_routes.py#L13) | 13, 28 |
| [montage.py](../montage.py#L160) | 160, 209 |
| [music.py](../music.py#L11) | 11, 55, 60, 62, 100, 101 |
| [obs_replay.py](../obs_replay.py#L171) | 171, 191 |
| [obs_replay_control.py](../obs_replay_control.py#L13) | 13, 60 |
| [pro_mode.py](../pro_mode.py#L98) | 98, 172, 339, 815, 830, 865, 965, 980, 983 |
| [project_files.py](../project_files.py#L58) | 58 |
| [range_media.py](../range_media.py#L131) | 131, 165, 325, 363 |
| [recut.py](../recut.py#L360) | 360, 366 |
| [reframe_v2.py](../reframe_v2.py#L490) | 490, 562, 609, 613, 674, 679, 681, 703, 707, 1250 |
| [remote_worker.py](../remote_worker.py#L33) | 33, 327, 408, 414, 479, 491, 596, 601, 602, 764, 765, 947 |
| [saasshorts.py](../saasshorts.py#L1039) | 1039, 1062, 1196, 1287 |
| [scene_detection.py](../scene_detection.py#L93) | 93, 96, 98, 99 |
| [scripts/benchmark_clipping.py](../scripts/benchmark_clipping.py#L45) | 45, 92, 98 |
| [scripts/patch_legacy_protobuf.py](../scripts/patch_legacy_protobuf.py#L54) | 54 |
| [scripts/prepare_local_image_model.py](../scripts/prepare_local_image_model.py#L40) | 40 |
| [scripts/regex_audit.py](../scripts/regex_audit.py#L80) | 80 |
| [semantic_moments.py](../semantic_moments.py#L71) | 71 |
| [serve.py](../serve.py#L76) | 76, 80 |
| [sfx.py](../sfx.py#L95) | 95 |
| [source_cache.py](../source_cache.py#L154) | 154, 283, 437 |
| [speech_cleanup.py](../speech_cleanup.py#L19) | 19 |
| [subtitles.py](../subtitles.py#L936) | 936, 1008, 1010, 1013 |
| [tests/test_api_cpu_caches.py](../tests/test_api_cpu_caches.py#L192) | 192 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L334) | 334, 342 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L24) | 24, 29, 39, 45, 72 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L73) | 73, 111, 118 |
| [tests/test_clean_twin.py](../tests/test_clean_twin.py#L25) | 25, 65, 76, 162 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L18) | 18, 30, 42 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L45) | 45, 54, 63, 85, 94 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L85) | 85 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L27) | 27, 29, 31, 48, 56, 65, 93, 95, 98 |
| [tests/test_endcard.py](../tests/test_endcard.py#L26) | 26, 58, 64, 76, 79 |
| [tests/test_export_quality.py](../tests/test_export_quality.py#L80) | 80, 109, 110 |
| [tests/test_ffmpeg_utils.py](../tests/test_ffmpeg_utils.py#L135) | 135, 143, 190, 193, 347 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L92) | 92 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L30) | 30, 39 |
| [tests/test_gpu_burn_equivalence.py](../tests/test_gpu_burn_equivalence.py#L57) | 57, 86, 107, 121, 143, 146 |
| [tests/test_gpu_decode.py](../tests/test_gpu_decode.py#L74) | 74 |
| [tests/test_gpu_render.py](../tests/test_gpu_render.py#L102) | 102 |
| [tests/test_gpu_render_equivalence.py](../tests/test_gpu_render_equivalence.py#L32) | 32, 39, 45, 52, 109, 149, 156, 166, 171 |
| [tests/test_highlight_context.py](../tests/test_highlight_context.py#L71) | 71, 81 |
| [tests/test_hype_engine.py](../tests/test_hype_engine.py#L145) | 145, 164 |
| [tests/test_jsonfile.py](../tests/test_jsonfile.py#L13) | 13, 22, 42, 53, 68, 76, 80 |
| [tests/test_light_source.py](../tests/test_light_source.py#L139) | 139, 148, 179 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L84) | 84, 93, 192, 213, 276 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L258) | 258, 266, 291, 303 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L37) | 37 |
| [tests/test_mcp_stdio.py](../tests/test_mcp_stdio.py#L33) | 33, 38 |
| [tests/test_media_library.py](../tests/test_media_library.py#L37) | 37, 106, 110, 120, 126 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L270) | 270, 278 |
| [tests/test_moment_search.py](../tests/test_moment_search.py#L109) | 109 |
| [tests/test_montage.py](../tests/test_montage.py#L26) | 26, 31, 36, 65 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L497) | 497 |
| [tests/test_nvenc_slots.py](../tests/test_nvenc_slots.py#L39) | 39, 89, 92, 136, 177, 180 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L69) | 69 |
| [tests/test_obs_voice.py](../tests/test_obs_voice.py#L8) | 8, 58 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L291) | 291, 301 |
| [tests/test_portable_layout.py](../tests/test_portable_layout.py#L24) | 24 |
| [tests/test_rate_cap.py](../tests/test_rate_cap.py#L58) | 58 |
| [tests/test_regex_audit.py](../tests/test_regex_audit.py#L8) | 8, 121, 122 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L554) | 554, 557, 561, 828, 1103, 1532, 1814 |
| [tests/test_restored_session_poll.py](../tests/test_restored_session_poll.py#L32) | 32 |
| [tests/test_review_transcript.py](../tests/test_review_transcript.py#L114) | 114 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L573) | 573 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L167) | 167, 190 |
| [tests/test_source_cache.py](../tests/test_source_cache.py#L83) | 83, 208 |
| [tests/test_subtitles.py](../tests/test_subtitles.py#L297) | 297, 413, 423, 446, 452 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L301) | 301 |
| [tests/test_viral_edit.py](../tests/test_viral_edit.py#L98) | 98, 286, 299 |
| [tests/test_whisper_chunking.py](../tests/test_whisper_chunking.py#L97) | 97 |
| [transcribe_backends.py](../transcribe_backends.py#L40) | 40, 347, 352, 674, 836, 958, 1327, 1340 |
| [video_looks.py](../video_looks.py#L55) | 55, 56 |
| [viral_edit.py](../viral_edit.py#L253) | 253, 523, 530, 531, 534, 536, 537, 577, 578 |
| [worker.py](../worker.py#L417) | 417, 418, 484, 555, 558, 565, 569, 588 |
| [youtube_io.py](../youtube_io.py#L54) | 54 |
| [yt_account.py](../yt_account.py#L201) | 201 |

</details>

<details>
<summary>Python HTTP response and status handling</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L33) | 33, 298, 305, 328, 345, 387, 432, 526, 528, 538, 669, 691, 799, 801, 804, 1022, 1041, 1739, 1751, 1758, 1769, 4504, 4507, 4979, 4983, 5120, 5139, 5230, 5337, 5340, 5355, 6218, 6229, 6233, 6244, 6248, 6262, 6267, 6315, 6330, 6342, 6344, 6389, 6393, 6431, 6433, 6500, 6502, 6535, 6548, 6549, 6555, 6631, 6634, 6707, 6773, 6787, 6826, 6835, 6839, 6845, 6855, 6884, 6886, 6932, 6938, 6945, 6999, 7068, 7070, 7114, 7117, 7119, 7128, 7134, 7137, 7141, 7145, 7162, 7166, 7173, 7175, 7179, 7181, 7185, 7188, 7190, 7192, 7199, 7201, 7207, 7216, 7218, 7221, 7228, 7238, 7242, 7250, 7260, 7263, 7266, 7313, 7459, 7921, 7930, 8052, 8055, 8058, 8061, 8066, 8069, 8071, 8077, 8082, 8198, 8285, 8289, 8298, 8309, 8311, 8317, 8325, 8329, 8347, 8351, 8358, 8374, 8389, 8397, 8402, 8408, 8417, 8423, 8433, 8438, 8443, 8448, 8488, 8494, 8498, 8507, 8544, 8548, 8552, 8558, 8562, 8571, 8576, 8580, 8619, 8683, 8684, 8691, 8694, 8699, 8703, 8706, 8707, 8717, 8721, 8728, 8734, 8741, 8743, 8763, 8790, 8791, 8878, 8895, 8898, 8920, 8946, 8949, 8956, 8957, 8972, 8996, 9020, 9028, 9030, 9055, 9061, 9067, 9070, 9075, 9088, 9126, 9150, 9194, 9223, 9243, 9338, 9386, 9397, 9401, 9426, 9567, 9596, 9643, 9650, 9657, 9663, 9825, 9856, 9859, 9864, 9877, 9881, 9890, 9911, 9955, 9984, 10041, 10045, 10048, 10053, 10056, 10066, 10070, 10072, 10076, 10084, 10088, 10105, 10113, 10120, 10127, 10131, 10135, 10141, 10159, 10163, 10167, 10171, 10179, 10183, 10199, 10208, 10214, 10222, 10226, 10243, 10257, 10263, 10274, 10275, 10289, 10300, 10314, 10323, 10334, 10341, 10347, 10518, 10535, 10541, 10563, 10566, 10597, 10611, 10624, 10666, 10829, 11393, 11397, 11404, 11422, 11427, 11434, 11450, 11470, 11501, 11504, 11507, 11517, 11571, 11623, 11651, 11661, 11667, 11671, 11685, 11805, 11889, 11920, 11935, 11941, 11948, 11957, 12092, 12147, 12148, 12197, 12199, 12202, 12205, 12211, 12269, 12305, 12310, 12324, 12329, 12394, 12408, 12417, 12424, 12439, 12446, 12450, 12475, 12481, 12489, 12518, 12592, 12609, 12618, 12666, 12679, 12684, 12697, 12829, 12844, 12849, 12855, 12859, 12867, 12871, 12883, 12903, 12925, 12962, 12970, 12979, 12993, 13000, 13019, 13041, 13084, 13088, 13092, 13151, 13191, 13219, 13244, 13250, 13256, 13259, 13263, 13284, 13292, 13321, 13364, 13366, 13368, 13390, 13415, 13417, 13418, 13474, 13476, 13477, 13478, 13479, 13493, 13505, 13507, 13509, 13550, 13570, 13582, 13594, 13595, 13596, 13605, 13672, 13713, 13778, 13780, 13791, 13818, 13840, 13841, 13857, 13866, 13867, 13868, 13869, 13889, 13903, 13920, 13921, 13983, 13992, 14019, 14146, 14150, 14157, 14221, 14232, 14255, 14304, 14307, 14314, 14350, 14380, 14445, 14460, 14469, 14512, 14519, 14537, 14553, 14558, 14566, 14584, 14586, 14624, 14625, 14628, 14646, 14693, 14696, 14742, 14758, 14765, 14769, 14789, 14802, 14838, 14849, 14868, 14872, 14880, 14890, 14923, 14924, 14926, 14932, 15082, 15201, 15227, 15229, 15270, 15272, 15410, 15460, 15461, 15462 |
| [cloud/account.py](../cloud/account.py#L133) | 133, 216, 217, 279, 305, 324, 333, 349, 372 |
| [cloud/alerts.py](../cloud/alerts.py#L196) | 196, 571, 572 |
| [cloud/api_keys.py](../cloud/api_keys.py#L88) | 88, 110, 145, 152 |
| [cloud/auth.py](../cloud/auth.py#L200) | 200, 236, 243, 258, 284, 309, 311, 335, 337, 407, 423, 469, 487, 541, 548, 550 |
| [cloud/autopilot.py](../cloud/autopilot.py#L202) | 202, 211, 217, 219, 221, 226, 228, 230, 335, 338, 344, 380, 383, 411, 430, 459, 460, 588, 591, 950, 959, 992, 1002, 1005, 1054, 1060, 1063, 1068, 1071, 1083, 1085 |
| [cloud/billing.py](../cloud/billing.py#L169) | 169, 177, 181, 186, 282, 288, 324, 326, 327, 359, 370, 393, 397 |
| [cloud/cancellation.py](../cloud/cancellation.py#L186) | 186, 188, 223, 227, 233, 267, 271, 278, 322, 328, 357, 362, 383, 395 |
| [cloud/geoip.py](../cloud/geoip.py#L168) | 168, 170 |
| [cloud/marketing.py](../cloud/marketing.py#L68) | 68 |
| [cloud/mcp_oauth.py](../cloud/mcp_oauth.py#L147) | 147, 173, 199, 247, 278, 281, 298, 299, 307 |
| [cloud/oauth.py](../cloud/oauth.py#L70) | 70, 98 |
| [cloud/onboarding.py](../cloud/onboarding.py#L59) | 59, 61, 63, 65 |
| [cloud/project_deletion.py](../cloud/project_deletion.py#L30) | 30, 49 |
| [cloud/social_profiles.py](../cloud/social_profiles.py#L57) | 57, 63, 64, 70, 74, 132, 133, 154, 155, 172 |
| [cloud/support_ops.py](../cloud/support_ops.py#L109) | 109, 122, 124, 140, 222, 223, 337, 389, 508, 510, 515, 1044, 1046, 1054, 1057, 1066, 1069, 1080, 1084, 1098, 1102, 1105, 1109, 1114, 1121, 1136 |
| [cloud/videos.py](../cloud/videos.py#L503) | 503, 512 |
| [free_tools.py](../free_tools.py#L110) | 110, 114, 439, 447, 455, 463, 702, 712, 720, 725, 892, 895, 902, 917 |
| [front_proxy.py](../front_proxy.py#L180) | 180, 183 |
| [llm_backend.py](../llm_backend.py#L96) | 96, 97, 112, 150, 152, 153 |
| [local_automation.py](../local_automation.py#L201) | 201, 203 |
| [local_campaign_provider.py](../local_campaign_provider.py#L111) | 111, 112, 113, 115, 116, 118, 121 |
| [local_campaign_rewards.py](../local_campaign_rewards.py#L20) | 20, 650, 755, 963 |
| [local_creation_presets.py](../local_creation_presets.py#L89) | 89 |
| [local_generation.py](../local_generation.py#L160) | 160, 162 |
| [local_layout_presets.py](../local_layout_presets.py#L30) | 30, 46, 50 |
| [local_marketplace_payments.py](../local_marketplace_payments.py#L103) | 103, 105 |
| [local_montages.py](../local_montages.py#L19) | 19, 341, 379 |
| [local_public_boundary.py](../local_public_boundary.py#L47) | 47, 50 |
| [marketplace_public_service.py](../marketplace_public_service.py#L12) | 12, 23, 27, 33, 34, 39, 43, 44, 49, 50, 65, 82, 92 |
| [mcp_server.py](../mcp_server.py#L490) | 490, 493, 524, 526, 538, 540, 545, 547, 556, 558, 565, 567, 652, 656, 658, 674, 676, 697, 699, 709, 711, 717, 719, 731, 733, 887, 893, 896, 903, 910 |
| [media_library_routes.py](../media_library_routes.py#L9) | 9, 43, 59, 63, 64, 67, 73, 84, 90, 99, 103, 106, 111, 118 |
| [rate_limit.py](../rate_limit.py#L94) | 94, 97 |
| [restoring_static.py](../restoring_static.py#L75) | 75, 87, 92, 107, 109, 112 |
| [saasshorts.py](../saasshorts.py#L183) | 183, 247, 601, 603, 606, 682, 683, 698, 817, 818, 834, 836 |
| [social_platforms.py](../social_platforms.py#L120) | 120, 122, 133, 135, 137, 138 |
| [stock_media.py](../stock_media.py#L38) | 38, 40, 42, 45, 125, 138, 156, 158, 161 |
| [storyboard_signals.py](../storyboard_signals.py#L61) | 61 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L124) | 124, 129, 132, 137, 149, 164 |
| [tests/test_agent_uploads.py](../tests/test_agent_uploads.py#L30) | 30, 72, 74, 103, 116, 136, 160, 175, 194, 195, 218, 234 |
| [tests/test_alerts_redaction.py](../tests/test_alerts_redaction.py#L36) | 36 |
| [tests/test_api_cpu_caches.py](../tests/test_api_cpu_caches.py#L143) | 143 |
| [tests/test_api_under_load.py](../tests/test_api_under_load.py#L110) | 110 |
| [tests/test_audit_hardening.py](../tests/test_audit_hardening.py#L99) | 99, 114, 115, 121, 129, 130, 139, 146, 222, 253, 255, 258, 259, 269, 272, 283, 301, 314 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L132) | 132, 210, 213 |
| [tests/test_autopilot.py](../tests/test_autopilot.py#L397) | 397 |
| [tests/test_bottom_video.py](../tests/test_bottom_video.py#L121) | 121, 132, 135, 137, 140 |
| [tests/test_broll_context.py](../tests/test_broll_context.py#L89) | 89, 91, 95, 100, 102, 105, 112, 116 |
| [tests/test_cancellation.py](../tests/test_cancellation.py#L128) | 128, 135, 142, 149, 187, 253, 262, 282, 323 |
| [tests/test_candidate_review.py](../tests/test_candidate_review.py#L96) | 96, 97, 98 |
| [tests/test_caption_bumpers.py](../tests/test_caption_bumpers.py#L25) | 25, 28 |
| [tests/test_caption_controls.py](../tests/test_caption_controls.py#L91) | 91, 98, 107, 135, 143 |
| [tests/test_caption_export.py](../tests/test_caption_export.py#L37) | 37, 56, 57, 79, 93, 102, 103 |
| [tests/test_caption_lines.py](../tests/test_caption_lines.py#L91) | 91, 112 |
| [tests/test_caption_presets.py](../tests/test_caption_presets.py#L29) | 29, 72 |
| [tests/test_caption_translation.py](../tests/test_caption_translation.py#L61) | 61, 70 |
| [tests/test_caption_vocabulary.py](../tests/test_caption_vocabulary.py#L69) | 69, 70, 71, 80, 113, 116, 121, 139, 146, 149 |
| [tests/test_clip_mode_endpoint.py](../tests/test_clip_mode_endpoint.py#L103) | 103, 108, 109, 131, 142, 153, 161, 170, 175, 180, 220, 221, 249, 256, 257, 258, 273, 276, 283, 284, 289, 305, 306, 322, 361, 362, 369, 370, 378, 386, 392, 393, 402 |
| [tests/test_clip_text_cta.py](../tests/test_clip_text_cta.py#L93) | 93, 97, 98, 106 |
| [tests/test_connect_requires_plan.py](../tests/test_connect_requires_plan.py#L31) | 31, 56 |
| [tests/test_contextual_graphics.py](../tests/test_contextual_graphics.py#L96) | 96, 98, 99, 104, 107, 111, 114 |
| [tests/test_creation_presets.py](../tests/test_creation_presets.py#L31) | 31, 34, 43, 57, 63, 72, 103, 108, 109, 145 |
| [tests/test_cue_effects.py](../tests/test_cue_effects.py#L138) | 138, 139, 144, 149, 154, 158, 160, 161 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L218) | 218, 225, 229, 244, 272 |
| [tests/test_download_all_zip.py](../tests/test_download_all_zip.py#L76) | 76, 92 |
| [tests/test_edit_endpoint.py](../tests/test_edit_endpoint.py#L82) | 82, 83, 94, 95, 105, 114, 115, 127, 138 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L50) | 50 |
| [tests/test_editor_media.py](../tests/test_editor_media.py#L125) | 125, 126, 128, 129, 135, 143, 145, 147, 148, 172, 177, 180, 182 |
| [tests/test_endcard.py](../tests/test_endcard.py#L144) | 144, 145, 148, 149, 153, 154 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L142) | 142, 163, 164, 167, 174, 175, 178, 371, 376, 377 |
| [tests/test_gemini_retry.py](../tests/test_gemini_retry.py#L158) | 158 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L42) | 42, 43, 50, 52, 56, 58, 59, 66, 68, 107, 108, 124, 127, 137, 148 |
| [tests/test_generation_looks.py](../tests/test_generation_looks.py#L51) | 51, 52 |
| [tests/test_hook_designs.py](../tests/test_hook_designs.py#L56) | 56, 59, 74 |
| [tests/test_id_path_guards.py](../tests/test_id_path_guards.py#L102) | 102, 103, 111, 112, 121, 151, 157, 168, 186, 193, 205, 206, 207 |
| [tests/test_jobs_concurrent_purge.py](../tests/test_jobs_concurrent_purge.py#L59) | 59 |
| [tests/test_light_source_jobs.py](../tests/test_light_source_jobs.py#L340) | 340 |
| [tests/test_livestream_discovery.py](../tests/test_livestream_discovery.py#L118) | 118, 119, 127, 136, 197, 233, 237, 238, 241, 336, 343, 344 |
| [tests/test_local_campaign_provider.py](../tests/test_local_campaign_provider.py#L79) | 79 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L136) | 136, 216, 439, 441, 444, 446, 447, 449, 454, 472, 473, 474, 481, 495, 503, 505, 507, 509, 521, 524, 526, 527 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L29) | 29, 41, 64, 79, 91, 102 |
| [tests/test_local_generation.py](../tests/test_local_generation.py#L55) | 55, 57, 59 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L185) | 185, 215, 216, 217, 232, 251, 277, 279 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L30) | 30, 36, 48, 65, 76, 165, 166, 168, 171, 203, 205, 245, 246, 250, 251, 252, 253, 254, 255, 257, 258, 281 |
| [tests/test_login_code_and_actors.py](../tests/test_login_code_and_actors.py#L46) | 46 |
| [tests/test_mcp_endpoint.py](../tests/test_mcp_endpoint.py#L35) | 35, 36, 40, 44, 51, 64, 75, 82, 88, 96, 108, 112, 122, 123, 148, 149 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L67) | 67, 75, 78, 84, 87, 89, 93, 118, 122, 125, 138, 197, 205, 215, 225, 235, 236, 241, 249, 255 |
| [tests/test_media_access.py](../tests/test_media_access.py#L75) | 75, 76, 79, 82, 87, 92, 96, 100, 105, 111, 114, 117, 123, 126, 133, 139, 145, 158, 208, 209, 226 |
| [tests/test_media_library.py](../tests/test_media_library.py#L60) | 60, 61, 64, 65, 73, 80, 81, 94, 97, 98, 99 |
| [tests/test_media_path_guard.py](../tests/test_media_path_guard.py#L78) | 78, 79, 80 |
| [tests/test_media_redirect.py](../tests/test_media_redirect.py#L109) | 109, 119, 124, 130, 139, 144, 147, 152, 157, 161, 166, 172, 176, 178, 182, 187, 193, 215, 220, 227, 234, 238, 246, 247, 252, 255, 258, 263, 268, 269, 270 |
| [tests/test_minutes_transparency.py](../tests/test_minutes_transparency.py#L55) | 55, 141, 143, 146, 170, 172, 184, 185, 225, 257, 259, 334, 342, 350 |
| [tests/test_moment_search.py](../tests/test_moment_search.py#L116) | 116, 119, 121, 126, 129, 132, 139, 142 |
| [tests/test_montage.py](../tests/test_montage.py#L98) | 98, 102, 104, 107, 110, 111, 112, 148, 165, 169 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L254) | 254, 347, 395 |
| [tests/test_oauth_scopes.py](../tests/test_oauth_scopes.py#L113) | 113 |
| [tests/test_obs_chat.py](../tests/test_obs_chat.py#L81) | 81 |
| [tests/test_obs_replay.py](../tests/test_obs_replay.py#L79) | 79, 85, 98, 100, 106, 109 |
| [tests/test_onboarding_survey.py](../tests/test_onboarding_survey.py#L44) | 44 |
| [tests/test_partial_processing.py](../tests/test_partial_processing.py#L165) | 165, 166, 186, 187, 193, 201, 202, 209, 215, 216, 218, 243, 244 |
| [tests/test_payment_required.py](../tests/test_payment_required.py#L24) | 24 |
| [tests/test_pinterest_publishing.py](../tests/test_pinterest_publishing.py#L74) | 74, 75, 79, 137 |
| [tests/test_process_handover.py](../tests/test_process_handover.py#L76) | 76, 77, 126, 132, 137, 173 |
| [tests/test_project_deletion.py](../tests/test_project_deletion.py#L55) | 55, 57, 58, 59, 76, 79, 126, 128, 129, 163, 176 |
| [tests/test_project_storage_db.py](../tests/test_project_storage_db.py#L77) | 77 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L270) | 270 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L105) | 105, 112, 119, 124, 134, 136, 141, 143, 146, 150, 162, 165, 166, 167, 168, 170, 181, 196, 201, 202, 206, 224, 228, 230, 256, 257, 259, 263, 277, 309, 334, 378, 379, 385, 391, 394, 406, 407, 413, 442, 447, 463, 530, 544, 582, 605, 609, 629, 633, 653, 663, 672, 675, 694 |
| [tests/test_public_marketplace_surface.py](../tests/test_public_marketplace_surface.py#L32) | 32, 34, 37, 41, 45, 47, 61, 62, 63, 64, 65, 79, 80 |
| [tests/test_queue_saturation.py](../tests/test_queue_saturation.py#L286) | 286 |
| [tests/test_queue_saturation_review.py](../tests/test_queue_saturation_review.py#L466) | 466, 649, 652 |
| [tests/test_reframe_endpoint.py](../tests/test_reframe_endpoint.py#L99) | 99, 106, 111, 118, 123, 124, 127, 137, 146, 153, 165, 166, 187, 201, 203, 211, 216 |
| [tests/test_remote_worker.py](../tests/test_remote_worker.py#L751) | 751, 752, 753, 756, 874, 876, 880, 887, 889, 890, 891, 899, 908, 912, 914, 916, 921, 924, 925, 928, 931, 934, 936, 947, 1013, 1020, 1021, 1025, 1285, 1469, 1666, 1669, 1688, 1694, 1704, 1715 |
| [tests/test_rerender_endpoint.py](../tests/test_rerender_endpoint.py#L108) | 108, 109, 154, 155, 163, 169, 175, 183, 190, 198, 199, 214, 228, 232, 238, 245, 246, 264, 265, 280, 289, 290, 304, 312, 323, 324, 386, 387, 392, 396, 407, 411 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L36) | 36, 54, 58, 70, 81, 87 |
| [tests/test_review_login.py](../tests/test_review_login.py#L21) | 21, 29, 31, 49, 51 |
| [tests/test_review_transcript.py](../tests/test_review_transcript.py#L134) | 134, 137, 138, 140, 145, 148, 152 |
| [tests/test_session_only_billing.py](../tests/test_session_only_billing.py#L28) | 28, 77 |
| [tests/test_short_source_gate.py](../tests/test_short_source_gate.py#L52) | 52, 53, 61, 67, 68, 74, 81, 89, 90, 106 |
| [tests/test_social_platforms.py](../tests/test_social_platforms.py#L65) | 65 |
| [tests/test_social_post_job_gone.py](../tests/test_social_post_job_gone.py#L35) | 35, 36, 60, 84 |
| [tests/test_social_profile_create.py](../tests/test_social_profile_create.py#L43) | 43 |
| [tests/test_social_tenant_isolation.py](../tests/test_social_tenant_isolation.py#L47) | 47, 69, 86, 145, 147 |
| [tests/test_source_access.py](../tests/test_source_access.py#L85) | 85, 90, 97, 105, 132, 184, 198, 213, 222 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L431) | 431, 441, 448, 452, 458, 463, 468, 561, 588, 592, 593, 598 |
| [tests/test_source_audio.py](../tests/test_source_audio.py#L140) | 140, 141, 148, 152 |
| [tests/test_speaker_captions.py](../tests/test_speaker_captions.py#L106) | 106, 108, 110, 134, 136, 138, 139 |
| [tests/test_speech_cleanup.py](../tests/test_speech_cleanup.py#L87) | 87, 89, 93, 95, 99, 104, 105, 110 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L104) | 104, 105, 136, 140, 160, 168, 182, 200, 220, 281, 289, 299, 306, 313, 342, 344, 350, 358, 369, 372, 378, 386, 418, 419, 435, 450, 494, 534, 538, 541, 553, 556, 569, 581 |
| [tests/test_static_probe_cookies.py](../tests/test_static_probe_cookies.py#L46) | 46 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L80) | 80, 86, 87, 88, 92, 102, 105, 114, 120, 132, 136, 163, 169, 170, 171, 172, 173, 177, 180, 181, 311, 326, 344, 347, 348, 442, 460, 461, 462, 463, 472, 477, 483, 506, 529, 535, 563, 594, 597, 606, 629, 655, 677, 682, 691, 694, 707 |
| [tests/test_translate_path_guards.py](../tests/test_translate_path_guards.py#L118) | 118, 128, 133, 138, 144, 173, 174, 199, 204, 224, 225 |
| [translate.py](../translate.py#L186) | 186, 187, 193, 196, 200, 202, 223, 224, 229, 232, 262, 263, 264, 270 |
| [twitch_live_chat.py](../twitch_live_chat.py#L83) | 83, 85, 86, 102, 104, 110 |
| [twitch_signals.py](../twitch_signals.py#L178) | 178, 180, 204, 219 |
| [worker.py](../worker.py#L96) | 96, 98, 100, 209, 210, 240, 241, 248, 252, 266, 267, 297, 324, 359, 361, 368, 441, 543, 614, 625, 626 |

</details>

<details>
<summary>Web network requests and response consumption</summary>

| File | Lines |
| --- | --- |
| [dashboard/public/op1.js](../dashboard/public/op1.js#L1) | 1 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L297) | 297, 298, 299, 511, 539, 719, 720, 721, 751, 782, 793, 811, 812, 951, 1140, 1143, 1144, 1334, 1365, 1485, 1487, 1488, 1562, 1578, 1600, 1613, 1623, 1693 |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L82) | 82, 93, 99, 109, 119, 133 |
| [dashboard/src/components/ApiKeysCard.jsx](../dashboard/src/components/ApiKeysCard.jsx#L16) | 16, 23, 38 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L117) | 117, 121, 162, 180, 206 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L36) | 36, 59 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L65) | 65, 78, 110, 130, 155 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L101) | 101, 124, 157 |
| [dashboard/src/components/CaptionSpeakerTools.jsx](../dashboard/src/components/CaptionSpeakerTools.jsx#L56) | 56 |
| [dashboard/src/components/CaptionVocabularyPreview.jsx](../dashboard/src/components/CaptionVocabularyPreview.jsx#L24) | 24 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L231) | 231, 968, 987, 989, 992, 1011, 1012, 1013, 1019 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L54) | 54, 107 |
| [dashboard/src/components/ContextualBroll.jsx](../dashboard/src/components/ContextualBroll.jsx#L20) | 20, 144, 163 |
| [dashboard/src/components/ContextualGraphics.jsx](../dashboard/src/components/ContextualGraphics.jsx#L116) | 116, 140 |
| [dashboard/src/components/CreationPresetPicker.jsx](../dashboard/src/components/CreationPresetPicker.jsx#L21) | 21, 46, 65, 85 |
| [dashboard/src/components/CueEffectsEditor.jsx](../dashboard/src/components/CueEffectsEditor.jsx#L82) | 82 |
| [dashboard/src/components/DeleteAccountCard.jsx](../dashboard/src/components/DeleteAccountCard.jsx#L48) | 48 |
| [dashboard/src/components/DeleteProjectDialog.jsx](../dashboard/src/components/DeleteProjectDialog.jsx#L17) | 17 |
| [dashboard/src/components/EndCardEditor.jsx](../dashboard/src/components/EndCardEditor.jsx#L35) | 35 |
| [dashboard/src/components/GeneratedAutomationPanel.jsx](../dashboard/src/components/GeneratedAutomationPanel.jsx#L14) | 14, 120, 266 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L19) | 19, 39, 44, 60 |
| [dashboard/src/components/GenerationHookEditor.jsx](../dashboard/src/components/GenerationHookEditor.jsx#L15) | 15 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L39) | 39 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L123) | 123 |
| [dashboard/src/components/InvoicesCard.jsx](../dashboard/src/components/InvoicesCard.jsx#L36) | 36 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L39) | 39, 54, 58, 59, 95, 113, 114 |
| [dashboard/src/components/LiveReplaysTab.jsx](../dashboard/src/components/LiveReplaysTab.jsx#L26) | 26, 57 |
| [dashboard/src/components/LocalCaptionVocabulary.jsx](../dashboard/src/components/LocalCaptionVocabulary.jsx#L25) | 25, 62 |
| [dashboard/src/components/LocalGenerationTab.jsx](../dashboard/src/components/LocalGenerationTab.jsx#L13) | 13 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L192) | 192, 211 |
| [dashboard/src/components/LocalProviderSetup.jsx](../dashboard/src/components/LocalProviderSetup.jsx#L27) | 27 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L14) | 14, 32 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L110) | 110 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L227) | 227, 228, 262 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L16) | 16, 29 |
| [dashboard/src/components/MontageBuilder.jsx](../dashboard/src/components/MontageBuilder.jsx#L41) | 41, 117 |
| [dashboard/src/components/MontageExports.jsx](../dashboard/src/components/MontageExports.jsx#L26) | 26, 48 |
| [dashboard/src/components/MusicEditor.jsx](../dashboard/src/components/MusicEditor.jsx#L26) | 26, 75 |
| [dashboard/src/components/OAuthConsent.jsx](../dashboard/src/components/OAuthConsent.jsx#L39) | 39, 40, 55, 66 |
| [dashboard/src/components/OnboardingSurvey.jsx](../dashboard/src/components/OnboardingSurvey.jsx#L71) | 71 |
| [dashboard/src/components/PinterestBoardSelect.jsx](../dashboard/src/components/PinterestBoardSelect.jsx#L18) | 18 |
| [dashboard/src/components/PlanChoiceModal.jsx](../dashboard/src/components/PlanChoiceModal.jsx#L24) | 24, 47 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L46) | 46, 75 |
| [dashboard/src/components/ProcessingAnimation.jsx](../dashboard/src/components/ProcessingAnimation.jsx#L31) | 31, 32 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L48) | 48, 132 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L34) | 34, 36, 180, 315, 325, 327, 330, 383, 384, 501, 515, 523, 557, 564, 565, 595, 612, 613, 641, 699, 710, 711, 722, 798, 819, 825, 826, 832 |
| [dashboard/src/components/ReviewMomentSearch.jsx](../dashboard/src/components/ReviewMomentSearch.jsx#L38) | 38 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L126) | 126, 127, 166, 175, 176, 199, 202, 203, 222, 238, 240, 244, 301, 344, 375, 392, 394, 398, 1037, 1042, 1043, 1046, 1048, 1463, 1468, 1469 |
| [dashboard/src/components/ScheduleWeekModal.jsx](../dashboard/src/components/ScheduleWeekModal.jsx#L146) | 146, 152, 153 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L62) | 62, 112, 123, 130 |
| [dashboard/src/components/SocialAnalyticsCard.jsx](../dashboard/src/components/SocialAnalyticsCard.jsx#L44) | 44 |
| [dashboard/src/components/SourceCost.jsx](../dashboard/src/components/SourceCost.jsx#L51) | 51 |
| [dashboard/src/components/SourceCredit.jsx](../dashboard/src/components/SourceCredit.jsx#L14) | 14, 34 |
| [dashboard/src/components/SpeechCleanup.jsx](../dashboard/src/components/SpeechCleanup.jsx#L85) | 85, 104 |
| [dashboard/src/components/StockVideoSearch.jsx](../dashboard/src/components/StockVideoSearch.jsx#L17) | 17, 26 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L247) | 247, 270, 288, 289 |
| [dashboard/src/components/ThumbnailStudio.jsx](../dashboard/src/components/ThumbnailStudio.jsx#L160) | 160, 165, 166, 194, 200, 202, 236, 259, 268, 269, 309, 315, 316, 320, 345, 360, 385, 394, 395, 399, 437, 448 |
| [dashboard/src/components/TopUpModal.jsx](../dashboard/src/components/TopUpModal.jsx#L105) | 105, 146 |
| [dashboard/src/components/TrialUpgradeModal.jsx](../dashboard/src/components/TrialUpgradeModal.jsx#L18) | 18, 33 |
| [dashboard/src/components/UGCGallery.jsx](../dashboard/src/components/UGCGallery.jsx#L24) | 24 |
| [dashboard/src/components/WatermarkModal.jsx](../dashboard/src/components/WatermarkModal.jsx#L48) | 48 |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L47) | 47, 86, 99, 149, 161, 167, 169, 177, 182, 183, 190, 195, 196 |
| [dashboard/src/lib/api.js](../dashboard/src/lib/api.js#L40) | 40, 45, 50, 71, 72, 73, 74, 83 |
| [dashboard/src/lib/attribution.js](../dashboard/src/lib/attribution.js#L75) | 75 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L54) | 54, 55 |
| [dashboard/src/lib/creatorMarketplace.js](../dashboard/src/lib/creatorMarketplace.js#L7) | 7, 11, 12 |
| [dashboard/src/lib/mediaToken.js](../dashboard/src/lib/mediaToken.js#L40) | 40, 45, 46, 47 |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L76) | 76, 93 |
| [dashboard/tools/common.js](../dashboard/tools/common.js#L81) | 81 |
| [dashboard/tools/metadata.js](../dashboard/tools/metadata.js#L78) | 78, 83, 89 |
| [dashboard/tools/transcript.js](../dashboard/tools/transcript.js#L114) | 114, 115, 122 |

</details>

<details>
<summary>Shell HTTP or script pipeline can obscure the first failure</summary>

| File | Lines |
| --- | --- |
| [Dockerfile](../Dockerfile#L98) | 98 |

</details>

<details>
<summary>Commented-out imports or route wiring</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/config.js](../dashboard/src/config.js#L8) | 8 |
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L21) | 21 |
| [main.py](../main.py#L27) | 27 |
| [tests/test_transcribe_backends.py](../tests/test_transcribe_backends.py#L574) | 574 |

</details>

<details>
<summary>Route, callback, or renderer registration</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L4994) | 4994, 4995, 5026, 5031, 5035, 5048, 5329, 5345, 5373, 5386, 6202, 6208, 6275, 6289, 6305, 6320, 6335, 6382, 6404, 6424, 6479, 6488, 6539, 6569, 6768, 6819, 6850, 6928, 6953, 7012, 7918, 7953, 8052, 8066, 8141, 8177, 8183, 8189, 8195, 8205, 8225, 8302, 8385, 8429, 8474, 8494, 8544, 8619, 8678, 8688, 8710, 8869, 8904, 8960, 9048, 9094, 9370, 9682, 9709, 9739, 9809, 9845, 10062, 10066, 10109, 10127, 10163, 10208, 10268, 10278, 10327, 10503, 10994, 11031, 11092, 11108, 11147, 11186, 11229, 11261, 11279, 11320, 11389, 11638, 11826, 11877, 12211, 12249, 12292, 12411, 12660, 12734, 12824, 12949, 12954, 13096, 13102, 13239, 13393, 13484, 13599, 13609, 13624, 13668, 13680, 13821, 13830, 13850, 14009, 14110, 14273, 14353, 14463, 14500, 14540, 14641, 14682, 14751, 14792, 14841, 14863, 14973, 15074, 15192, 15257, 15406, 15421, 15603, 15604, 15606, 15607, 15608, 15609, 15610, 15611, 15612, 15613, 15614, 15615 |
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
| [local_caption_vocabulary.py](../local_caption_vocabulary.py#L49) | 49, 54 |
| [local_creation_presets.py](../local_creation_presets.py#L83) | 83, 89, 94, 99 |
| [local_endcard_assets.py](../local_endcard_assets.py#L73) | 73, 79, 107, 122 |
| [local_image_service.py](../local_image_service.py#L62) | 62, 69 |
| [local_layout_presets.py](../local_layout_presets.py#L24) | 24, 30, 46 |
| [local_marketplace.py](../local_marketplace.py#L138) | 138, 159, 175, 198, 226, 262, 283 |
| [local_marketplace_public.py](../local_marketplace_public.py#L175) | 175, 188, 206, 225, 235, 246, 257, 282, 312, 320, 336, 341, 350, 355, 360, 365, 370, 375, 380, 385, 390 |
| [local_montages.py](../local_montages.py#L335) | 335, 341, 351, 357, 370, 381, 395 |
| [local_projects.py](../local_projects.py#L127) | 127, 135, 147 |
| [local_settings.py](../local_settings.py#L74) | 74, 79, 103, 109, 114 |
| [marketplace_public_service.py](../marketplace_public_service.py#L74) | 74, 75, 76 |
| [mcp_server.py](../mcp_server.py#L875) | 875, 907 |
| [media_library_routes.py](../media_library_routes.py#L50) | 50, 54, 67, 94, 106 |
| [remotion/src/index.ts](../remotion/src/index.ts#L4) | 4 |
| [tests/test_account_erasure.py](../tests/test_account_erasure.py#L113) | 113, 157 |
| [tests/test_caption_vocabulary.py](../tests/test_caption_vocabulary.py#L64) | 64 |
| [tests/test_creation_presets.py](../tests/test_creation_presets.py#L19) | 19 |
| [tests/test_free_tools.py](../tests/test_free_tools.py#L134) | 134 |
| [tests/test_generation_artwork.py](../tests/test_generation_artwork.py#L36) | 36 |
| [tests/test_local_campaign_rewards.py](../tests/test_local_campaign_rewards.py#L421) | 421, 422, 423 |
| [tests/test_local_endpoint_validation.py](../tests/test_local_endpoint_validation.py#L27) | 27, 39, 52, 70 |
| [tests/test_local_recovery.py](../tests/test_local_recovery.py#L195) | 195, 210, 227, 271 |
| [tests/test_local_workflows.py](../tests/test_local_workflows.py#L28) | 28, 46, 62, 72, 163, 240, 277 |
| [tests/test_mcp_oauth.py](../tests/test_mcp_oauth.py#L57) | 57, 111, 173 |
| [tests/test_montage.py](../tests/test_montage.py#L85) | 85 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L78) | 78, 79, 81 |
| [tests/test_public_marketplace_surface.py](../tests/test_public_marketplace_surface.py#L57) | 57, 75 |
| [tests/test_restoring_static.py](../tests/test_restoring_static.py#L21) | 21 |
| [tests/test_review_login.py](../tests/test_review_login.py#L12) | 12 |
| [tests/test_session_only_billing.py](../tests/test_session_only_billing.py#L75) | 75 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L566) | 566 |
| [tests/test_support_ops.py](../tests/test_support_ops.py#L31) | 31, 32, 34, 653 |

</details>

<details>
<summary>Code markers that indicate incomplete or deferred work</summary>

| File | Lines |
| --- | --- |
| [CLAUDE.md](../CLAUDE.md#L74) | 74 |
| [app.py](../app.py#L1625) | 1625, 10937 |
| [clip_selection.py](../clip_selection.py#L16) | 16 |
| [cloud/billing.py](../cloud/billing.py#L780) | 780 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L1198) | 1198 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L522) | 522, 594 |
| [dashboard/tailwind.config.js](../dashboard/tailwind.config.js#L24) | 24 |
| [design.md](../design.md#L50) | 50 |
| [docs/architecture/agent-access.md](../docs/architecture/agent-access.md#L8) | 8 |
| [docs/architecture/layouts-and-reframing.md](../docs/architecture/layouts-and-reframing.md#L7) | 7, 20, 29, 40, 77 |
| [docs/architecture/proxy-routing.md](../docs/architecture/proxy-routing.md#L56) | 56 |
| [docs/architecture/watermark.md](../docs/architecture/watermark.md#L53) | 53 |
| [docs/compliance/retencion.md](../docs/compliance/retencion.md#L40) | 40 |
| [docs/creator-workflow-audit.md](../docs/creator-workflow-audit.md#L17) | 17, 90, 94, 95, 100, 140, 159 |
| [docs/ssemble-pr-description.md](../docs/ssemble-pr-description.md#L98) | 98 |
| [docs/ssemble-reference.md](../docs/ssemble-reference.md#L85) | 85, 172, 221 |
| [facecam.py](../facecam.py#L41) | 41 |
| [main.py](../main.py#L2143) | 2143, 2496, 3311 |
| [recut.py](../recut.py#L121) | 121 |
| [reframe_v2.py](../reframe_v2.py#L792) | 792 |
| [requirements-cpu.lock](../requirements-cpu.lock#L80) | 80 |
| [requirements-gpu.lock](../requirements-gpu.lock#L105) | 105 |
| [scene_detection.py](../scene_detection.py#L56) | 56 |
| [tests/test_composition.py](../tests/test_composition.py#L329) | 329 |
| [tests/test_hook_placement.py](../tests/test_hook_placement.py#L34) | 34 |
| [yt_clients.py](../yt_clients.py#L61) | 61 |

</details>

<details>
<summary>Beads or database task tooling references</summary>

| File | Lines |
| --- | --- |
| [scripts/regex_audit_rules.py](../scripts/regex_audit_rules.py#L212) | 212 |

</details>

<details>
<summary>Web empty event handler or keyboard and dialog wiring</summary>

| File | Lines |
| --- | --- |
| [dashboard/index.html](../dashboard/index.html#L333) | 333 |
| [dashboard/seo/pages.js](../dashboard/seo/pages.js#L2913) | 2913 |
| [dashboard/seo/tools.js](../dashboard/seo/tools.js#L634) | 634, 763 |
| [dashboard/src/App.jsx](../dashboard/src/App.jsx#L193) | 193, 1837, 1838, 1855, 1925, 1958, 1970, 2055, 2077, 2798, 2898, 2912, 2937, 2955 |
| [dashboard/src/Landing.jsx](../dashboard/src/Landing.jsx#L175) | 175, 604, 651, 785, 800, 1195, 1197, 1199, 1208 |
| [dashboard/src/components/AutopilotTab.jsx](../dashboard/src/components/AutopilotTab.jsx#L69) | 69, 516, 552 |
| [dashboard/src/components/BrollEditor.jsx](../dashboard/src/components/BrollEditor.jsx#L66) | 66, 74, 120, 133 |
| [dashboard/src/components/CancelPlanModal.jsx](../dashboard/src/components/CancelPlanModal.jsx#L256) | 256 |
| [dashboard/src/components/CandidateBoundsEditor.jsx](../dashboard/src/components/CandidateBoundsEditor.jsx#L41) | 41, 52 |
| [dashboard/src/components/CandidateReview.jsx](../dashboard/src/components/CandidateReview.jsx#L264) | 264, 325 |
| [dashboard/src/components/CaptionCueControls.jsx](../dashboard/src/components/CaptionCueControls.jsx#L92) | 92, 94, 97, 99 |
| [dashboard/src/components/CaptionSpeakerTools.jsx](../dashboard/src/components/CaptionSpeakerTools.jsx#L89) | 89, 93, 97 |
| [dashboard/src/components/ClipEditor.jsx](../dashboard/src/components/ClipEditor.jsx#L1283) | 1283, 1300, 1359, 1657, 1658, 1678, 1688, 1694, 1696, 1697, 1698, 1699 |
| [dashboard/src/components/ClipTutorial.jsx](../dashboard/src/components/ClipTutorial.jsx#L185) | 185 |
| [dashboard/src/components/ContentCalendar.jsx](../dashboard/src/components/ContentCalendar.jsx#L193) | 193, 198 |
| [dashboard/src/components/ContextualBroll.jsx](../dashboard/src/components/ContextualBroll.jsx#L213) | 213 |
| [dashboard/src/components/ContextualGraphics.jsx](../dashboard/src/components/ContextualGraphics.jsx#L152) | 152, 187 |
| [dashboard/src/components/CookieBanner.jsx](../dashboard/src/components/CookieBanner.jsx#L57) | 57, 58 |
| [dashboard/src/components/CreatorMarketplacePortal.jsx](../dashboard/src/components/CreatorMarketplacePortal.jsx#L24) | 24, 33, 43, 76, 153, 170, 213 |
| [dashboard/src/components/CreatorNativeCampaign.jsx](../dashboard/src/components/CreatorNativeCampaign.jsx#L68) | 68 |
| [dashboard/src/components/CueEffectsEditor.jsx](../dashboard/src/components/CueEffectsEditor.jsx#L142) | 142, 164, 185, 225, 228 |
| [dashboard/src/components/DiscoveryPreview.jsx](../dashboard/src/components/DiscoveryPreview.jsx#L67) | 67 |
| [dashboard/src/components/EndCardEditor.jsx](../dashboard/src/components/EndCardEditor.jsx#L47) | 47, 72, 79 |
| [dashboard/src/components/GeneratedAutomationPanel.jsx](../dashboard/src/components/GeneratedAutomationPanel.jsx#L86) | 86, 88, 107, 357 |
| [dashboard/src/components/GenerationEndCardEditor.jsx](../dashboard/src/components/GenerationEndCardEditor.jsx#L81) | 81 |
| [dashboard/src/components/HighlightTimeline.jsx](../dashboard/src/components/HighlightTimeline.jsx#L18) | 18, 41, 55 |
| [dashboard/src/components/HistoryTab.jsx](../dashboard/src/components/HistoryTab.jsx#L200) | 200 |
| [dashboard/src/components/HookDesignControls.jsx](../dashboard/src/components/HookDesignControls.jsx#L6) | 6 |
| [dashboard/src/components/HookModal.jsx](../dashboard/src/components/HookModal.jsx#L270) | 270, 279 |
| [dashboard/src/components/LayoutPresetEditor.jsx](../dashboard/src/components/LayoutPresetEditor.jsx#L228) | 228, 232, 259, 267, 279 |
| [dashboard/src/components/LiveReplaysTab.jsx](../dashboard/src/components/LiveReplaysTab.jsx#L111) | 111, 127 |
| [dashboard/src/components/LocalCaptionVocabulary.jsx](../dashboard/src/components/LocalCaptionVocabulary.jsx#L75) | 75, 96 |
| [dashboard/src/components/LocalMarketplaceTab.jsx](../dashboard/src/components/LocalMarketplaceTab.jsx#L133) | 133, 248, 302 |
| [dashboard/src/components/LocalProviderSetup.jsx](../dashboard/src/components/LocalProviderSetup.jsx#L96) | 96 |
| [dashboard/src/components/LocalRetentionSettings.jsx](../dashboard/src/components/LocalRetentionSettings.jsx#L49) | 49 |
| [dashboard/src/components/MarketplaceBatchTransfers.jsx](../dashboard/src/components/MarketplaceBatchTransfers.jsx#L23) | 23, 42 |
| [dashboard/src/components/MarketplaceFundingPanel.jsx](../dashboard/src/components/MarketplaceFundingPanel.jsx#L28) | 28 |
| [dashboard/src/components/MarketplaceNativeReview.jsx](../dashboard/src/components/MarketplaceNativeReview.jsx#L131) | 131 |
| [dashboard/src/components/MarketplaceOwnerSetup.jsx](../dashboard/src/components/MarketplaceOwnerSetup.jsx#L19) | 19 |
| [dashboard/src/components/McpConnectCard.jsx](../dashboard/src/components/McpConnectCard.jsx#L108) | 108, 133 |
| [dashboard/src/components/MediaInput.jsx](../dashboard/src/components/MediaInput.jsx#L393) | 393, 431, 439, 467, 504, 524, 579, 770, 800 |
| [dashboard/src/components/MediaLibraryPicker.jsx](../dashboard/src/components/MediaLibraryPicker.jsx#L56) | 56, 59 |
| [dashboard/src/components/MontageBuilder.jsx](../dashboard/src/components/MontageBuilder.jsx#L147) | 147, 159, 168, 170 |
| [dashboard/src/components/MontageExports.jsx](../dashboard/src/components/MontageExports.jsx#L59) | 59, 77, 90, 100 |
| [dashboard/src/components/MusicEditor.jsx](../dashboard/src/components/MusicEditor.jsx#L34) | 34, 40, 45, 66 |
| [dashboard/src/components/ObsChatMarkers.jsx](../dashboard/src/components/ObsChatMarkers.jsx#L34) | 34 |
| [dashboard/src/components/ObsGameplayMarkers.jsx](../dashboard/src/components/ObsGameplayMarkers.jsx#L38) | 38 |
| [dashboard/src/components/ObsVoiceMarker.jsx](../dashboard/src/components/ObsVoiceMarker.jsx#L112) | 112 |
| [dashboard/src/components/ProfileMenu.jsx](../dashboard/src/components/ProfileMenu.jsx#L28) | 28 |
| [dashboard/src/components/ReframeEditor.jsx](../dashboard/src/components/ReframeEditor.jsx#L184) | 184 |
| [dashboard/src/components/ResultCard.jsx](../dashboard/src/components/ResultCard.jsx#L93) | 93, 472, 485, 897, 1000, 1046, 1060, 1227, 1243, 1258 |
| [dashboard/src/components/ReviewMomentSearch.jsx](../dashboard/src/components/ReviewMomentSearch.jsx#L75) | 75, 77, 81 |
| [dashboard/src/components/SelfHostedAutomationTab.jsx](../dashboard/src/components/SelfHostedAutomationTab.jsx#L20) | 20, 153, 168 |
| [dashboard/src/components/SpeechCleanup.jsx](../dashboard/src/components/SpeechCleanup.jsx#L116) | 116, 151, 178 |
| [dashboard/src/components/StockVideoSearch.jsx](../dashboard/src/components/StockVideoSearch.jsx#L63) | 63 |
| [dashboard/src/components/SubtitleModal.jsx](../dashboard/src/components/SubtitleModal.jsx#L389) | 389, 460, 563 |
| [dashboard/src/components/ui/Modal.jsx](../dashboard/src/components/ui/Modal.jsx#L18) | 18, 32, 33, 34, 35, 49 |
| [dashboard/src/components/ui/StepIndicator.jsx](../dashboard/src/components/ui/StepIndicator.jsx#L14) | 14 |

</details>

<details>
<summary>CSS override and previously tracked visual markers</summary>

| File | Lines |
| --- | --- |
| [dashboard/seo/render.js](../dashboard/seo/render.js#L191) | 191 |
| [dashboard/src/index.css](../dashboard/src/index.css#L57) | 57, 262, 263, 264 |
| [dashboard/src/landing.css](../dashboard/src/landing.css#L6) | 6, 7, 8 |

</details>

<details>
<summary>Deployment traffic boundaries and health configuration</summary>

| File | Lines |
| --- | --- |
| [Dockerfile](../Dockerfile#L197) | 197 |
| [Dockerfile.local-images](../Dockerfile.local-images#L10) | 10 |
| [Dockerfile.marketplace](../Dockerfile.marketplace#L18) | 18 |
| [app.py](../app.py#L6210) | 6210, 7279 |
| [cloud/evidence.py](../cloud/evidence.py#L41) | 41 |
| [docker-compose.cloud.yml](../docker-compose.cloud.yml#L18) | 18 |
| [docker-compose.worker.yml](../docker-compose.worker.yml#L56) | 56 |
| [front_proxy.py](../front_proxy.py#L139) | 139, 145, 146 |
| [rate_limit.py](../rate_limit.py#L17) | 17, 18, 19, 71, 78, 79, 83 |
| [scripts/regex_audit_rules.py](../scripts/regex_audit_rules.py#L221) | 221, 222, 224 |
| [serve.py](../serve.py#L50) | 50, 78, 82, 83 |
| [tests/conftest.py](../tests/conftest.py#L14) | 14 |
| [tests/test_audit_repairs.py](../tests/test_audit_repairs.py#L201) | 201, 202, 203, 210, 214 |
| [tests/test_deploy_drain.py](../tests/test_deploy_drain.py#L204) | 204 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L346) | 346, 352, 361, 363, 364 |

</details>

<details>
<summary>Docker shell-form startup or disabled health check</summary>

| File | Lines |
| --- | --- |
| [Dockerfile](../Dockerfile#L198) | 198 |
| [Dockerfile.local-images](../Dockerfile.local-images#L11) | 11 |
| [Dockerfile.marketplace](../Dockerfile.marketplace#L19) | 19 |

</details>

<details>
<summary>Workflow, Compose, or Cargo concurrency and failure settings</summary>

| File | Lines |
| --- | --- |
| [docker-compose.cloud.yml](../docker-compose.cloud.yml#L23) | 23 |
| [docker-compose.worker.yml](../docker-compose.worker.yml#L15) | 15, 55 |
| [docker-compose.yml](../docker-compose.yml#L11) | 11, 23, 40 |
| [osrender/Cargo.toml](../osrender/Cargo.toml#L17) | 17 |

</details>

<details>
<summary>Markup embeds resource references or inline handlers</summary>

| File | Lines |
| --- | --- |
| [dashboard/index.html](../dashboard/index.html#L6) | 6, 18, 30, 60, 319, 348, 360 |

</details>

<details>
<summary>Definitions or exports with one runtime word hit</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L5330) | 5330, 5346, 5450, 6209, 6276, 6290, 6306, 6321, 6336, 6383, 6405, 6425, 6480, 6489, 6540, 6570, 6820, 6851, 6929, 6954, 7013, 7919, 8053, 8067, 8142, 8178, 8184, 8190, 8196, 8206, 8226, 8303, 8386, 8430, 8475, 8620, 8679, 8689, 8711, 8870, 8905, 8961, 9049, 9371, 9683, 9710, 9740, 9810, 9846, 10067, 10110, 10128, 10164, 10209, 10269, 10279, 10328, 10504, 10995, 11032, 11093, 11109, 11148, 11187, 11230, 11262, 11280, 11321, 11390, 11639, 11827, 11878, 12212, 12250, 12293, 12661, 12735, 12825, 12950, 12955, 13097, 13103, 13394, 13485, 13600, 13610, 13625, 13669, 13681, 13822, 13831, 13851, 14010, 14274, 14354, 14464, 14501, 14642, 14752, 14793, 14842, 14864, 14974, 15075, 15193, 15258, 15407, 15422 |
| [camera_inset.py](../camera_inset.py#L293) | 293 |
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
| [dashboard/src/lib/consent.js](../dashboard/src/lib/consent.js#L136) | 136 |
| [dashboard/vite-plugin-seo.js](../dashboard/vite-plugin-seo.js#L250) | 250 |
| [free_tools.py](../free_tools.py#L436) | 436, 889 |
| [mcp_server.py](../mcp_server.py#L876) | 876, 908 |
| [s3_uploader.py](../s3_uploader.py#L87) | 87 |

</details>

<details>
<summary>Frontend or renderer modules without a relative runtime importer</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/main.jsx](../dashboard/src/main.jsx#L1) | 1 |
| [remotion/src/index.ts](../remotion/src/index.ts#L1) | 1 |

</details>

<details>
<summary>Python fallback from an exception is returned or written into state</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L6271) | 6271, 14491 |
| [ffmpeg_utils.py](../ffmpeg_utils.py#L454) | 454 |
| [subtitles.py](../subtitles.py#L480) | 480 |
| [tests/test_proxy_ledger.py](../tests/test_proxy_ledger.py#L113) | 113 |

</details>

<details>
<summary>Python applies a process timeout after a blocking pipe read</summary>

| File | Lines |
| --- | --- |
| [hype_engine.py](../hype_engine.py#L203) | 203 |

</details>

<details>
<summary>Python async wait, join, or drain has no local deadline</summary>

| File | Lines |
| --- | --- |
| [app.py](../app.py#L14143) | 14143, 14478 |
| [montage.py](../montage.py#L165) | 165 |
| [tests/test_edit_save_concurrency.py](../tests/test_edit_save_concurrency.py#L38) | 38 |
| [tests/test_multiprocess_api.py](../tests/test_multiprocess_api.py#L444) | 444, 446, 452 |
| [tests/test_public_marketplace.py](../tests/test_public_marketplace.py#L63) | 63, 275, 306 |
| [tests/test_source_archive.py](../tests/test_source_archive.py#L478) | 478 |
| [tests/test_spend_limits.py](../tests/test_spend_limits.py#L125) | 125 |

</details>

<details>
<summary>Python fancy indexing materializes an overlapping NumPy window</summary>

| File | Lines |
| --- | --- |
| [hype_engine.py](../hype_engine.py#L247) | 247 |

</details>

<details>
<summary>Python reads an entire network response with no byte count</summary>

| File | Lines |
| --- | --- |
| [free_tools.py](../free_tools.py#L397) | 397, 662 |

</details>

<details>
<summary>Python API polling loop has an unconditional sleep</summary>

| File | Lines |
| --- | --- |
| [cli/openshorts_cli.py](../cli/openshorts_cli.py#L189) | 189 |

</details>

<details>
<summary>Rust discards the status from a native FFmpeg operation</summary>

| File | Lines |
| --- | --- |
| [osrender/src/burn.rs](../osrender/src/burn.rs#L209) | 209, 494, 539, 571, 692 |
| [osrender/src/main.rs](../osrender/src/main.rs#L431) | 431, 481, 552, 555 |

</details>

<details>
<summary>Rust demux loop combines read errors with end of input</summary>

| File | Lines |
| --- | --- |
| [osrender/src/burn.rs](../osrender/src/burn.rs#L201) | 201, 569 |
| [osrender/src/main.rs](../osrender/src/main.rs#L479) | 479 |

</details>

<details>
<summary>Web async interval can overlap an unfinished callback</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/components/AccountPage.jsx](../dashboard/src/components/AccountPage.jsx#L47) | 47 |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L164) | 164 |

</details>

<details>
<summary>Web reads a response body again after JSON parsing fails</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L240) | 240, 394 |

</details>

<details>
<summary>Web file creates an object URL without a local revoke call</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/lib/renderInBrowser.js](../dashboard/src/lib/renderInBrowser.js#L69) | 69 |
| [dashboard/tools/vertical.js](../dashboard/tools/vertical.js#L182) | 182 |

</details>

<details>
<summary>Web error handler resets authentication state</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/contexts/AuthContext.jsx](../dashboard/src/contexts/AuthContext.jsx#L54) | 54 |

</details>

<details>
<summary>Web rejected request is displayed as empty state</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/components/ApiKeysCard.jsx](../dashboard/src/components/ApiKeysCard.jsx#L16) | 16 |
| [dashboard/src/components/PlanChoiceModal.jsx](../dashboard/src/components/PlanChoiceModal.jsx#L26) | 26 |
| [dashboard/src/components/PricingSection.jsx](../dashboard/src/components/PricingSection.jsx#L48) | 48 |

</details>

<details>
<summary>Web failed HTTP response becomes empty data</summary>

| File | Lines |
| --- | --- |
| [dashboard/src/components/SaaShortsTab.jsx](../dashboard/src/components/SaaShortsTab.jsx#L127) | 127 |

</details>

<details>
<summary>Lua discards the OBS JSON write result</summary>

| File | Lines |
| --- | --- |
| [integrations/obs/openshorts-replay.lua](../integrations/obs/openshorts-replay.lua#L33) | 33 |

</details>

<details>
<summary>Workflow JSON continues after an operation fails</summary>

| File | Lines |
| --- | --- |
| [examples/n8n/openshorts-content-machine.json](../examples/n8n/openshorts-content-machine.json#L102) | 102, 279, 464 |

</details>
