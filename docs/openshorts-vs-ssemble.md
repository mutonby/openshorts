# OpenShorts vs Ssemble feature comparison

**Checked December 1, 2026.** This compares the current OpenShorts worktree based on `5ad1c26`, the loopback installation running the audit update, and OpenShorts Cloud where the feature is explicitly hosted. It covers Ssemble's current clipping editor, publication tools, templates, developer APIs, account and billing settings, and Clip Rewards. Public vendor help and API documentation take precedence over generic marketing copy where their scope differs. The earlier project reference preserves the historical comparison. [Earlier reference](ssemble-reference.md) · [Installed improvements](regex-code-audit.md) · [S01] · [S31] · [S40] · [O03]

A **Better** or **Worse** verdict applies to the specific capability in that row, using the documented competing workflow as the baseline. **Same** means functional parity at that level, and can include shared limitations. **Trade-off** means an edition, provider, workflow, or documentation difference prevents a single winner. **Unverified** means live behavior or comparative quality was insufficiently established. Each row counts once, so the totals measure functional coverage.

## Core clipping update on December 2, 2026

The December 1 inventory below remains a point-in-time feature comparison. This pass follows the linked project's review workflow across correctness, security, performance, and regression coverage. [wshobson/agents review workflow](https://github.com/wshobson/agents/blob/main/plugins/comprehensive-review/commands/full-review.md) · [Review and security guidance](https://github.com/wshobson/agents/blob/main/docs/plugins.md)

| Core workflow | Ssemble | OpenShorts after this pass | Standing |
| --- | --- | --- | --- |
| Long recordings and time to first preview | Accepts eligible links up to 48 hours with up to 5 hours per selected part. Its help gives a general 3–30 minute generation estimate. | The audio-first Twitch and supported YouTube review paths fetch preview and export ranges separately. When three clips are requested, focused transcription now budgets up to 10 windows instead of the usual 20, keeping alternatives for weak candidates. Completed ASR ranges survive a worker interruption. | Throughput needs paired runs. [Ssemble long videos](https://www.ssemble.com/blog/ai-clipping-tool-for-3-hour-videos-2026) · [Ssemble completion times](https://help.ssemble.com/docs/make-clips/completion-notification) · [Discovery pipeline](../livestream.py) · [Transcription recovery](../transcribe_backends.py) |
| YouTube replay signals | Documents using replay activity, chat, captions, and comments to choose a window in automated streams longer than five hours. | Uses available replay peaks for candidate ranking and exposes them on the timeline. Standard and audio-first review can use these signals. Automatic best-two-hour selection and comment mining remain open. | Closed the replay-signal gap for manual review. [Ssemble livestream automation](https://www.ssemble.com/blog/clip-youtube-live-streams-into-shorts-2026) · [Replay signals](../highlight_signals.py) · [Ranking](../hype_engine.py) |
| Twitch chat and viewer activity | Its help describes completed Twitch VODs. The documented long-stream audience-signal example is YouTube automation. | Supports recorded or imported Twitch chat, estimates chat reaction delay, and weights available Twitch viewer clips and streamer audio. Arbitrary historical chat replay and automatic clipping during an active broadcast remain open. | OpenShorts offers more inspectable Twitch evidence in self-hosted review. [Ssemble source support](https://help.ssemble.com/docs/make-clips/how-to-submit-your-video) · [Chat and audio signals](../hype_engine.py) · [Viewer clips](../twitch_signals.py) |
| Ranked review and editing | The results list can sort chronologically or by score. | Candidate Review can now sort by ranking or source time while keeping the same selection, and exposes the underlying evidence before final render. | Closed the sort-control gap. [Ssemble results](https://help.ssemble.com/docs/make-clips/completion-notification) · [Candidate Review](../dashboard/src/components/CandidateReview.jsx) |
| Export image quality and motion | Documents a 1080p output cap. Its Game mode describes face-cam placement, including cutout camera footage. | A real Twitch range produced a **1080×1920 portrait export at about 60 fps** with audio and square pixels. Candidate export checks now catch substantial frame-rate loss on uncapped approved high-frame-rate sources and avoid a second validation pass. | OpenShorts verified one 60 fps export. Comparative crop, captions and visual quality still need matched footage. [Ssemble output quality](https://help.ssemble.com/docs/make-clips/how-to-submit-your-video) · [Ssemble Game mode](https://help.ssemble.com/docs/make-clips/game-mode-split-screen-clips-for-gaming-streams) · [Export validation](../export_quality.py) |
| Viral selection and publishing | Ranks by virality score and offers threshold-based channel publishing. | Signals now include YouTube replay peaks where available. The test suite checks that a marked event near the end of a three-hour input reaches the shortlist and that a long reaction does not cut its own peak out. | Independent ranking accuracy and real posting outcomes need matched data. [Ssemble virality scoring](https://help.ssemble.com/docs/automations/what-is-channel-automation) · [Selection regressions](../tests/test_hype_engine.py) |

On one 3h 10m Twitch VOD, OpenShorts fetched a 480p preview range in **2.16 seconds**, fetched the original 1080p60 range in **3.21 seconds**, and rendered and validated the seven-second portrait clip in **27.51 seconds**. Retrieval timings exclude metadata lookup and apply to a known range. A separate public YouTube check read 100 replay samples and produced five ranked peaks. Time from source submission to a reviewed result depends on signal coverage, hardware, network, and the judge provider.

The review fixed the Twitch range transport so upstream requests use the network guard and transfer budgets, and fixed a crash when a completed render wrote layout metadata using a path object. Updated `ws` and Terser in the renderer locks. Production npm scans returned zero known advisories for the dashboard, renderer, and standalone Remotion app after the updates. The installed protobuf backport matches its verified hash. The Python scan still reports two distinct setuptools advisories against the installed version, which Torch constrains below 82. [Media retrieval](../range_media.py) · [Layout regression](../tests/test_layout_ranges.py) · [ws advisory](https://github.com/websockets/ws/security/advisories/GHSA-37g9-w4hg-h9qr) · [Terser advisory](https://github.com/advisories/GHSA-6jpm-p5cq-9q44) · [Dependency constraints](creator-workflow-audit.md)

## Where OpenShorts is better

| Advantage | What it gives you | Availability and evidence |
| --- | --- | --- |
| Your own deployment and media | Run the MIT stack on your machine, choose the model, keep projects and source files under your retention policy, and avoid a clipping subscription. | Works in self-host mode. CPU/GPU, storage, and optional providers still have costs. [O01] · [O02] · [O59] · [S03] |
| More control over source and finished cuts | 2 GiB uploaded via the app, fractional source windows, exact-range output, up to 60 requested clips on self-host, and multi-range reorder in the editor. | The 2 GiB advantage applies to browser uploads. Ssemble's API has a separate, larger direct-URL pathway, and a high requested clip count is not a quality guarantee. [O04] · [O09] · [O21] · [S02] · [S06] · [S38] |
| Stream highlights you can inspect before rendering | Preview candidates, see why a moment was chosen, and approve selected ranges. Optional audio-first discovery adds chat, audio reactions and Twitch viewer markers. | Candidate Review was available in the running installation. Advanced highlight discovery was off when checked. Compatible transport and authorized source access matter for staged discovery. [O06] · [O24] · [O48] · [O58] · [S08] · [S56] |
| Framing controls for difficult footage | Dedicated screencast, two-speaker, gameplay, motion/detail, fit, scene overrides and native landscape delivery. | These are control advantages. A matched framing-quality benchmark is still open, especially for green-screen game footage and sports. [O08] · [O21] · [O26] · [S08] · [S09] |
| More places to publish an edited clip | Nine platform choices, including Facebook Reels, LinkedIn, Threads, Bluesky and Pinterest alongside TikTok, Instagram, YouTube and X. | The five additional destinations are wired through Upload-Post. Pinterest requires an eligible board. Provider permissions and real delivery depend on the connected accounts. [O13] · [O33] · [S22] · [S33] |
| More sources for self-hosted channel automation | Watch authorized YouTube, Twitch and Kick workflows, with local batching and explicit review/publish choices. | OpenShorts Cloud Autopilot has a single connected YouTube channel per user. Ssemble has the stronger managed multi-channel and calendar-slot offering. [O02] · [O11] · [O35] · [S25] · [S51] |
| A fuller YouTube production workflow | Generate or refine titles, extract face/reference frames, generate thumbnails and descriptions, publish the source to YouTube, and hand it to the clip generator. | Studio route and code were present. AI generation and publishing use configured services. Ssemble's published workflow covers clip production and distribution. [O16] · [O43] · [O58] · [S03] · [S22] · [S54] |
| More control for developers and agents | Standalone CLI, source uploads through the API, MCP editing and posting actions, and an OAuth connection flow in Cloud. | The live instance listed 11 MCP tools. The Ssemble MCP page lists 9, including important catalog and deletion tools that OpenShorts MCP lacks. [O18] · [O20] · [O51] · [O55] · [O58] · [S36] · [S68] |
| An original-media route independent of a hosted template catalog | On-device narrated templates, user-supplied or local models, edit the storyboard and retain an editable project. Separate UGC workflow can research a product URL and choose an actor and voice. | Five local recipes were confirmed, and the deployed image rendered one offline with speech. Ssemble has more ready-made hosted formats and richer unattended template automation. [O02] · [O15] · [O43] · [O58] · [S29] · [S30] · [S64] |
| An owner-run creator economy | Host a separate storefront, choose fixed or per-view policies, take manual external submissions, and retain evidence and payout records. | Local ledger and mocked provider workflows are implemented. Ssemble leads on live campaign supply and easier automated qualification/payout operation. [O02] · [O19] · [O44] · [O53] · [S47] · [S48] · [S49] |

## How far we are

| Area | Better | Same | Worse | Trade-off | Unverified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deployment, ownership, and daily use | 5 | 2 | 1 | 4 | 0 |
| Source input, selection ranges, and limits | 5 | 6 | 3 | 6 | 0 |
| Highlight discovery, review, and delivery | 9 | 7 | 1 | 1 | 1 |
| Framing, aspect ratios, and visual processing | 6 | 4 | 2 | 2 | 1 |
| Editing, captions, hooks, and artwork | 3 | 15 | 4 | 1 | 1 |
| B-roll, music, transitions, and hooks as assets | 2 | 4 | 3 | 2 | 0 |
| Social publishing, calendar, and measurement | 4 | 6 | 4 | 7 | 0 |
| Channel automation and original video generation | 5 | 6 | 5 | 4 | 1 |
| REST, MCP, integrations and operating controls | 8 | 5 | 1 | 2 | 1 |
| Account, plans, quota and commercial terms | 5 | 5 | 3 | 3 | 0 |
| Creator rewards, native campaigns, and operations | 4 | 2 | 3 | 5 | 0 |
| Standalone tools and product surfaces | 3 | 0 | 0 | 2 | 1 |
| **Total** | **59** | **62** | **30** | **39** | **6** |

The core workflow is comparable from source import through automatic clipping, caption editing, MP4 export and social scheduling. OpenShorts has broader operator control and delivery integrations. Ssemble's advantage is most visible when a creator needs recurring publishing with minimal administration, specialized hosted assets, or access to an existing rewards network. [O01] · [O02] · [S01] · [S20] · [S27] · [S49]

### Highest-impact gaps

| Priority for parity | Concrete gap | Why it matters |
| --- | --- | --- |
| 1. Publication control | Edit pending title/caption, YouTube description/privacy, and scheduled media. Add recurring slots and overflow behavior to match the published Ssemble workflow. [O14] · [O20] · [S23] · [S27] | A scheduling mistake or late clip edit currently means more work after the first submission. |
| 2. Less setup from source to usable clips | One-click full-video fan-out on the standard source form, explicit uploaded-file language and translation choice before render, and posting suggestions. [O04] · [O23] · [S04] · [S05] · [S24] · [S42] | These are high-frequency actions a creator can complete without rediscovering workarounds. |
| 3. Editorial convenience | Solid/letterbox-style canvas controls, logo or sticker overlays, blended captions, and richer B-roll search/recommendations. Green-screen Game mode deserves a paired output check. [O08] · [O32] · [S08] · [S09] · [S14] · [S51] | This closes recognizable editor actions and keeps routine branding and polish inside the app. |
| 4. Hosted team operations and generation | More than one watched channel per Cloud user, flexible account routing, broader product-photo templates, and recurring generation without approving each item. [O15] · [O35] · [S30] · [S51] | This is the gap for an agency or scheduled content operation. Full shared team workspaces are a separate issue for both. |
| 5. Developer and signup polish | Add MCP catalog/deletion operations, and improve optional second factor and granular notification preferences where the account model needs them. [O37] · [O51] · [S36] · [S52] · [S53] | These improve operator/agent workflows and hosted account controls. |
| 6. Rewards network and eligibility | Campaign supply and partner distribution require real participants. The current local pipeline also needs reviewed organic evidence beyond provider totals. [O02] · [O53] · [S47] · [S48] · [S49] | The option to self-operate a marketplace solves a different job from joining a functioning marketplace. |

## Price and quota comparison

These are posted USD prices and allowances. Annual figures are paid annually, with monthly equivalents shown for readability. Treat included-capacity comparisons as planning examples. Checkout, provider, and hardware costs can change the actual total. [O03] · [S40] · [S41]

| Product and plan | Monthly billing | Annual billing | Included source capacity or credits |
| --- | ---: | ---: | --- |
| OpenShorts self-hosted | $0 license | $0 license | Operator capacity and per-operation limits. Optional provider costs apply. [O01] · [O03] |
| OpenShorts Cloud Free | $0 | — | First eligible source up to 60 minutes, then 20 minutes per month. Watermarked limits apply. [O03] |
| OpenShorts Cloud Starter | $12 | $120 ($10/month) | 100 source minutes per month. [O03] |
| OpenShorts Cloud Creator | $29 | $290 ($24.17/month) | 300 source minutes per month. [O03] |
| OpenShorts Cloud Pro | $59 | $590 ($49.17/month) | 750 source minutes per month. [O03] |
| Ssemble Pro | $15 | $72 ($6/month) | Advertised 30 credits per month or 360 a year. One social connection and one channel automation. [S40] · [S41] · [S51] |
| Ssemble Expert | $30 | $144 ($12/month) | Advertised 70 credits per month or 840 a year. Three social connections and three channel automations. [S40] · [S41] · [S51] |
| Ssemble Business | $60 | $288 ($24/month) | Advertised 150 credits per month or 1,800 a year. Unlimited social connections and up to 10 channel automations. [S40] · [S41] · [S51] |
| Ssemble Custom (shown offer) | $100 | $480 ($40/month) | The annual offer shows 2,600 credits and unlimited social connections. Confirm Custom capacity in checkout. [S40] |

- **Many full-length inputs.** Thirty 20-minute windows use 30 Ssemble credits and fit its monthly Pro allowance. That is 600 source minutes on OpenShorts Cloud, so its 750-minute Pro plan covers it as a single monthly allowance. This example demonstrates Ssemble's efficient window pricing when credits are filled. [O03] · [S40] · [S41]
- **Short inputs.** Thirty eligible two-minute sources use 30 credits on Ssemble, the same clip credit count as 30 full windows. On OpenShorts Cloud they use 60 source minutes before any plan-specific handling, which fits the paid Starter allowance. The user can also elect local processing. [O03] · [S41] · [S42]
- **Overages and publishing.** OpenShorts Cloud advertises 60-minute/$9 and 200-minute/$25 top-ups. Ssemble documents Custom plan top-ups and billing for X posts in credits. Self-hosted Upload-Post service fees, limits and permissions are separate from the clipping software. [O02] · [O03] · [S25] · [S42] · [S43]

## What ran on this installation

- Reached the local dashboard and backend. The live configuration returned self-hosted mode, Candidate Review enabled and advanced highlight discovery disabled. OpenAPI exposed 137 route paths. Checked installed paths for job submission and estimate, caption exports, clip rerenders, Thumbnail Studio, SaaSShorts, dubbing, publishing and renderer submission. Route existence establishes wiring. [O04] · [O20] · [O24] · [O50]
- Read the local History response with `videos`, `projects` and `next_cursor`, plus the Automation response. The templates catalog returned 5 recipes and the offline media catalog returned 9 assets. Discovered 11 tools through the live MCP protocol. These were read-only inventory checks. [O11] · [O15] · [O28] · [O32] · [O51]
- The installed Docker renderer passed a real synthetic audio/video clip check with the expected hook and caption pixels. The earlier audit also tested browser focus, autosave, History paging, clip restoration, and edited-publish handoff with fixture responses. [O50]
- Ran 25 selected OpenShorts regression modules in isolated fixture storage with external network access disabled. **338 passed and 1 was skipped.** The run covered source tracks and ranges, candidate review, crop modes, caption and media renders, local generation, automation, marketplace workflows, social mapping, MCP, and recovery. [O21] · [O22] · [O33] · [O44] · [O51]
- The host skipped the narrated-render test because it lacked a voice binary. A separate network-isolated smoke test in the deployed backend image produced speech and video, retained the editable transcript and clean source, and reused the completed render on retry. [Local render regression](../tests/test_local_generation.py#L27)
- Ssemble behavior comes from primary product, help and API material. Comparative output quality, live social delivery, payouts and throughput still require paired or live verification. See the paired-footage evaluation plan in the existing reference for the remaining quality checks. [S03] · [S31] · [S48] · [Paired-run plan](ssemble-reference.md)

### Evidence distinctions that change the result

- **Web and API source support differ.** Ssemble's web help lists YouTube, Vimeo, Kick, Twitch and local files. Its Create Short API documents YouTube URL or a direct video file URL. For square output, the web guide describes a square insert inside a portrait canvas, while the API describes a square crop. Actual API output dimensions remain an open verification item. [S03] · [S09] · [S32]
- **Upload and duration caps apply at different entry points.** OpenShorts' actual browser/upload-slot cap is 2,048 MiB despite broader copy about unlimited self-host usage. Ssemble's 1 GB browser limit and 10 GB API direct-link limit are separate paths. Use the cap for the workflow being compared. [O01] · [O04] · [S02] · [S38]
- **Hosted and self-hosted are different products in operational terms.** Cloud rates, one-channel Cloud Autopilot and managed entitlements cannot be applied to the local stack. The provider-backed paths are implemented with their own account approvals and authorization requirements. [O02] · [O03] · [O35] · [O37]

## Detailed feature matrix

### Deployment, ownership, and daily use

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Software license and self-hosting | MIT source, Docker Compose, CLI, and an operator-owned installation. Hosted OpenShorts is available separately. [O01] · [O02] | Managed web application. The installable MCP adapter connects to the hosted service. [S03] · [S36] | **Better** |
| Managed onboarding and maintenance | OpenShorts Cloud covers the core clip workflow. A local stack requires a machine, updates, storage, and any provider configuration. [O01] · [O02] | The core editor, publishing, automations, and Clip Rewards are delivered under one managed account. [S01] · [S03] · [S49] | **Worse** |
| Local core processing | Local FFmpeg and Whisper, with an OpenAI-compatible local model for moment selection. Cloud inference, external media sources, and external publishing are separate choices. [O01] · [O03] | Media processing is provided as a hosted service. [S03] · [S31] | **Better** |
| Local media and configuration ownership | Operator controls project volumes, private SQLite state, and the model endpoint. Hosted mode has its own storage policy. [O02] · [O36] | Project management is within the hosted account. [S16] · [S45] | **Better** |
| Bring your own providers | Local setup exposes storage and optional text, speech, image, dubbing, and publishing providers. Cloud supplies managed credentials for its core workflow. [O02] · [O17] · [O49] | Core processing and social connections are packaged with Ssemble. This reduces setup and ties the workflow to its service. [S02] · [S20] | **Trade-off** |
| Offline clip generation from a local file | Local source, installed ASR and configured local text model can run on the operator's machine. Automatic external publishing still requires internet access. [O01] · [O03] | Hosted ingestion and processing require access to Ssemble. [S03] · [S31] | **Better** |
| Mobile and browser clients | Responsive browser dashboard and a terminal CLI. No native mobile client was identified in this checkout. [O01] · [O18] | Responsive web app. The calendar guide explicitly describes browser access instead of a native mobile app. [S20] | **Same** |
| Project retention under operator control | Self-host defaults to keeping projects and retained sources until deletion and exposes a retention setting. [O02] · [O28] | The project retention guide describes expiry after two months without edits. [S16] | **Better** |
| Hosted retention comparison | Cloud free clips have a seven-day policy. Paid clips follow the active subscription plus grace, and separately archived paid source footage has a default 30-day window. [O36] · [O37] | Editing any clip resets the two-month project inactivity clock. The editor warns ahead of expiry. [S16] | **Trade-off** |
| Shared workspaces, seats, and roles | The owner dashboard and separate creator storefront serve different audiences. A shared editor workspace with seats and organization roles was not identified. [O02] · [O19] | Ssemble explicitly excludes team seats and shared client workspaces from its agency offering. [S51] | **Same** |
| Saved brand controls | Reusable caption and hook styling, intros, reusable end-card art, and project/workflow settings. A full shared brand kit was not identified. [O02] · [O41] | Logo/image overlays and customizable styling are documented. Ssemble says it has no saved brand kits. [S14] · [S51] | **Trade-off** |
| Support and maintenance choice | Operators can maintain the MIT stack themselves. OpenShorts also offers a managed service. [O01] · [O03] | Hosted Help Center and a provider support channel cover troubleshooting and billing. [S13] · [S44] | **Trade-off** |

### Source input, selection ranges, and limits

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Browser file upload | Uploads an owned local video through the dashboard and preserves a project ID. [O04] · [O05] | Browser drag-and-drop/select from disk. [S02] · [S03] | **Same** |
| Browser upload size | The active FastAPI ingress has a 2,048 MiB upload cap. Local disk and codecs still limit jobs. [O04] | The web upload guide lists 1 GB, 30 minutes, and 1080p for local files. [S02] · [S03] | **Better** |
| Direct URL file size policy | There is a standalone URL intake path and a separate 2 GiB file-upload path. A single cross-edition direct-download limit was not established. [O04] · [O05] | The REST direct-file input documents a 10 GB cap plus processing-window and worker constraints. [S32] · [S38] | **Trade-off** |
| Browser upload formats and resolution | FFmpeg/FFprobe determine whether the supplied video is usable. Output formats and uploaded input formats are separate. [O04] · [O45] | MP4, MOV, WEBM and up to 1080p are documented for the browser upload path. [S02] · [S03] | **Trade-off** |
| YouTube long-form videos | Public/authorized YouTube URLs and local uploads use the same job pipeline. [O01] · [O05] | Web and API both document YouTube video ingestion. [S03] · [S31] | **Same** |
| YouTube Shorts URLs | Provider links can be normalized for the job, including YouTube Shorts links. Live provider availability varies. [O05] · [O20] | The clipping source guide excludes YouTube Shorts. [S03] | **Better** |
| Vimeo, Twitch, and Kick recordings | URL ingestion is extractor-dependent. Twitch and Kick recordings have explicit local workflows. Vimeo does not have the same source-specific support coverage as the two named streaming integrations. [O05] · [O06] · [O11] | Explicit support guides for public/unlisted Vimeo and supported Twitch/Kick recordings. [S03] | **Trade-off** |
| In-progress YouTube live URLs | Dedicated live YouTube workflows, including connection handling and completed-window selection. Actual availability depends on stream access and the transport. [O06] · [O46] | The source guide says to wait for the broadcast recording. [S03] | **Better** |
| In-progress Twitch/Kick recordings | Local live-watch and chat-capture components exist. Staged export requires usable recorded media. No promise of identical live clipping across networks. [O06] · [O11] | Twitch/Kick clipping accepts recordings after the broadcast. [S03] | **Trade-off** |
| Signed file URLs from object storage | Public/direct file URLs can be passed to the API or agent. Expiry, host permissions, and media type must permit retrieval. [O05] · [O20] | API accepts accessible direct video URLs, including signed links from documented storage providers. [S31] · [S32] | **Same** |
| Agent uploads from disk | Create a time-limited upload slot, PUT a file, then submit its ID. Meant for a client's local file. [O05] · [O20] | The documented REST create route expects a source URL or externally hosted file URL. Browser file upload is separate. [S31] · [S32] | **Better** |
| Precise selected source interval | Fractional-second bounds through supported request surfaces. Trim, metering, and saved timestamps follow the chosen interval. [O05] · [O21] | Timeline or source-window selection on the web, and numeric start/end on the API. [S02] · [S04] · [S32] | **Same** |
| Exact range or original-caption-only export | Exact-range bypasses automatic moment picking and can apply the selected styling. API/CLI/MCP expose the mode. [O05] · [O18] · [O21] | Original preset can caption the selected full interval without auto-clipping. [S04] · [S32] | **Same** |
| One-click full long-source batch in the standard form | Can process long self-hosted jobs and split channel workflows into configurable batches. The normal form lacks an equivalent one-toggle fan-out into 20-minute projects. [O02] · [O06] | Clip Entire Video automatically splits a longer selection into billable 20-minute project windows. [S04] · [S42] | **Worse** |
| Per-request source time on API | Supports explicitly bounded extraction. Self-host can process beyond a fixed 20-minute vendor window and its workloads are constrained by hardware, runtime, and source. Cloud minutes introduce separate limits. [O04] · [O05] · [O21] | Create Short documents a maximum 1,200-second processing window per request. [S32] | **Better** |
| Declared maximum link length and selectable span | Installed local processing supports long media with batching and checkpoints. A universal provider-wide maximum was not established. [O06] · [O11] | Published limit of up to 48 hours for supported long links, with up to five hours selected for work. [S40] | **Trade-off** |
| Selecting an alternate YouTube audio track | Source track probing and selection carry through download, cached source, REST, CLI, and MCP. [O18] · [O20] · [O22] | Web language selector lists tracks available on the YouTube video. [S05] | **Same** |
| Forcing spoken language for an uploaded file | ASR language detection and deployment/model configuration. The upload wizard has no comparable per-file forced speech-language switch. [O02] · [O22] | Users can explicitly choose the spoken language for uploads. [S05] | **Worse** |
| Choosing translated captions before first render | Translates saved/editable caption drafts after a job. [O23] | Caption Translation is available as part of initial configuration. [S05] · [S32] | **Worse** |
| Source rights in request workflow | Rights confirmation is required for agent job submission and stored for automations. Native campaign policies can bind source rights and disclaimers. [O05] · [O20] · [O53] | Source-rights guidance plus campaign-specific permissions are documented. The hosted flow is not assessed as a rights-clearing service. [S60] · [S47] | **Trade-off** |

### Highlight discovery, review, and delivery

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Automatic clip selection | Detects moments from transcript, scene boundaries, visual/silent fallback, and source-specific signals. [O01] · [O07] | Automatic ranking and captioned clip generation for supported sources. [S01] · [S02] | **Same** |
| Clip count control | Self-host requests can target up to 60 clips. The Cloud plans advertise up to 15 for paid jobs. Output count still depends on the source and quality rules. [O02] · [O03] · [O04] · [O07] | Cap of 1–12 per approximately 20-minute part, with fewer if there are not enough strong moments. More parts can produce more total clips. [S06] | **Better** |
| Clip duration controls | Numeric generation bounds and edit/export up to 600 seconds within supported paths. [O04] · [O21] | Preset length bands from short clips through under 10 minutes. [S04] · [S32] | **Better** |
| Automatic score beside results | Shows predicted scores and selection evidence. Local learning can use authorized posting outcomes. [O07] · [O47] | Shows virality ratings and uses a threshold for auto-posting. Public score values are product-specific. [S06] · [S10] · [S26] | **Same** |
| Review and approve candidates before final render | Candidate cards show reasons, previews, editorial choices, and accept/reject actions before final work. Available in the installed local mode. [O06] · [O24] | The help describes reviewing and editing generated clips before posting. A comparable pre-render approval stage was not found. [S10] · [S13] | **Better** |
| Clip source boundary and candidate timeline | Displays source offsets and preview context so users can inspect and revise the actual selected range. [O06] · [O24] | Source times and a video player support range selection and post-generation review. [S02] · [S10] | **Same** |
| Chat replay and reaction peaks | Optional self-host discovery uses aligned chat import, distinct chatters and reaction types, noise filtering, and an estimated delay. Disabled on the inspected installation. [O06] · [O48] | Stream VOD clipping and Game mode are documented. Chat replay as a selectable discovery signal was not documented. [S03] · [S08] · [S56] | **Better** |
| Audio reactions and Twitch community markers | Optional discovery can add audio reaction peaks and Twitch viewer-clip cues, where relevant API access exists. [O06] · [O48] | Documents automatic highlight detection from source media and gaming presets. These extra operator-visible signals were not documented. [S03] · [S08] · [S56] | **Better** |
| Audio-first processing with selective full-quality fetch | Optional compatible YouTube/Twitch recordings can analyze audio first and fetch approved portions. Broader recuts may need the full-source mode. [O06] · [O48] | User can select a VOD window. Staged audio-first approval and fetch behavior was not documented. [S03] · [S04] · [S56] | **Better** |
| Pause, reclaim, and retry jobs | Checkpoints, resumable work, and cancellation, with pause/resume in supported discovery modes. [O06] · [O25] | Status polling and processing failure/refund support. Internal recovery semantics are not publicly described. [S13] · [S34] | **Better** |
| Silent or speech-light footage | Vision/motion and sports/gameplay strategies extend beyond a transcript. Source and configured models still determine output. [O07] · [O08] | Sports and Game modes are documented. Failure guidance emphasizes sources with speech and flags limitations for some non-speaking material. [S08] · [S13] · [S56] | **Trade-off** |
| Automated technical export checks | Candidate export checks include dimensions, aspect, A/V timing and decode samples. Additional editor/other export checks are opt-in. [O06] | The troubleshooting guide covers unusable and failed outputs. Comparable operator-visible technical gates were not documented. [S13] | **Better** |
| Clip result metadata | Titles, platform descriptions, source times, scores, thumbnails/previews and media URLs are available by feature and edition. [O04] · [O05] | API includes clip metadata, social post associations and download links. [S34] | **Same** |
| Job completion email | Available in the hosted path. Local mode shows progress and can use API callbacks rather than relying on mail configuration. [O25] · [O37] | Sends a completion email linking to clip results. [S10] | **Same** |
| Clip favorites in the results library | Selection review and local learning feedback serve different tasks. A persistent favorite control in the project/result library was not identified. [O24] · [O28] · [O47] | Supports liking clips as a shortlist in completed results. [S10] | **Worse** |
| Bulk MP4 delivery | Native individual downloads plus an all-clips ZIP endpoint and dashboard action. [O04] · [O28] | Public download guide documents MP4 from a clip's result card. An equivalent in-app ZIP action was not verified. [S15] | **Better** |
| Per-project removal | Owner can delete a project together with media and saved state, with recovery checks for concurrent work. [O28] · [O36] | Deleting a project removes its clips. [S17] | **Same** |
| Deleting one clip from its project | Project deletion and individual editor-asset deletion exist. A single delivered-clip delete action was not identified. [O04] · [O28] | Help explicitly says single-clip deletion is unavailable. [S17] | **Same** |
| Selection quality, score calibration, and speed | Local models and editor work end to end. No matched comparison measures precision, clip quality, speed, or resulting views. [O07] · [O50] | Examples and score fields describe the product. They do not provide matched labels with OpenShorts. [S01] · [S34] | **Unverified** |

### Framing, aspect ratios, and visual processing

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Portrait export with automatic speaker crop | Vertical export and automatic speaker tracking with additional mode choices. [O08] · [O21] | Portrait clipping with Auto speaker tracking. [S01] · [S08] · [S09] | **Same** |
| Native landscape export | A separate horizontal delivery format is implemented. [O04] · [O08] · [O21] | The clipping workflow documents vertical output and styles. A native landscape export option was not identified there. [S09] · [S32] | **Better** |
| Native square export | A separate square output format is implemented. [O04] · [O08] · [O21] | The web editor's 1:1 choice is square-in-portrait. The REST docs also describe a square crop, so the API export dimensions need verifying before scoring this as absent. [S09] · [S32] | **Trade-off** |
| Centered fill and full-frame fit | Fill/center and fit/blur behaviors plus cropping correction. [O08] | Auto, Fill, Fit, and Square cropping options. [S09] | **Same** |
| Solid canvas backgrounds and square-in-portrait | Fit/blur and true square export are available. No equivalent standard controls for fit background color, portrait framing or square-in-portrait styling were identified. [O08] · [O41] | Fit and Square modes support solid background color. Templates such as Letterbox add a distinct layout. [S09] · [S14] · [S32] | **Worse** |
| Per-scene reframe overrides | Select a scene and apply crop choices to that scene, with preview and rerender. [O08] · [O26] | Auto layout offers horizontal Position X, with Fit or Split for common issues. A per-scene override workflow was not documented. [S09] | **Better** |
| Preserve both speakers in a two-person clip | Dedicated speaker split stacks two speakers and can preserve the whole picture when needed. [O08] · [O26] | Speaker tracking plus Fit for both people. Comparable automatic two-speaker stacking is not documented in the reviewed clipping guide. [S09] | **Better** |
| Screenshare and slides | Dedicated screencast layout can place presenter and screen in separate regions, with full-screen/fit options. [O08] · [O26] | Reframe guide recommends Fit for screen recordings and slides. [S09] | **Better** |
| Gameplay and boxed facecam split | Gameplay priority and adaptive gameplay/facecam composition, with fallbacks for missing or weak camera evidence. [O08] · [O26] | Game mode explicitly detects and stacks the facecam and gameplay. [S01] · [S08] | **Same** |
| Green-screen caster cutout | Normal gameplay/facecam geometry and separate talking-head segmentation are shipped. Equal camera cutout compositing in Game mode is unverified. [O08] · [O10] | Official demos explicitly show lifting a green-screen caster out of the game frame. [S01] · [S08] | **Worse** |
| Sports auto framing | Sports crop modes with optional local weights, ball/person tracking and conservative fallbacks. [O02] · [O26] | Dedicated Sports video type is documented. Comparable tracking controls and paired output quality were not established. [S08] · [S56] | **Trade-off** |
| Motion/detail vs following the active speaker | Explicit motion, detail, source-fit and scene controls offer more ways to preserve on-screen content. [O05] · [O08] | Automatic and manual framing plus Normal, Game and Sports presets. [S08] · [S09] | **Better** |
| Image color filters | Original, vivid, warm, cool, cinematic and monochrome look choices on supported paths. [O02] · [O27] | Documented color filters include black-and-white, warm, cool, vintage and vivid. [S12] | **Same** |
| Talking-head re-edit and switching back | Pro Mode can cut silence, punch in, grade, dim the background and add keyword titles while retaining a normal version. Higher compute cost and single-speaker scope. [O10] | Individual edits and zoom are documented. A directly comparable one-step, reversible talking-head pass was not found. [S14] · [S54] | **Better** |
| Framing accuracy and visual output at equal settings | Regression fixtures establish behavior for particular cases. Labelled matched footage is needed to score target retention, duplicates, crop drift and caption obstruction. [O26] · [O50] | Public examples show capabilities. No equivalent labelled test outputs were compared. [S08] · [S56] | **Unverified** |

### Editing, captions, hooks, and artwork

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Word-based trim and visual timeline | Clip Editor can cut at words, inspect the source/program view, trim, and save. [O09] · [O29] | Text and timeline editors can change the clip boundaries. [S11] | **Same** |
| Compose several source segments in a new order | Explicit segment addition, reorder, recut and undo/redo on the source clock. [O09] · [O29] | Cut guide documents trim and removing portions. A directly comparable multi-range reorder control was not verified. [S11] | **Better** |
| Reopen a project with edited playback | Restores saved layer state, keeps unsaved edits until acknowledged, and regenerates browser edits via local or fallback render. [O28] · [O41] · [O50] | The clip editor can reopen, edit, preview, and recompile saved clips. Draft recovery behavior was not independently measured. [S10] · [S11] · [S16] | **Same** |
| Restore a prior clean body for rerender | Clean and derived versions support removing/regenerating layers without burning them twice. Later edits follow saved source timestamps while assets remain available. [O08] · [O09] · [O41] | Recompile/edit existing clips is documented. Clean intermediate handling is not externally described. [S11] · [S14] | **Better** |
| Automatic captions | Word-aligned ASR plus styled burned captions. [O01] · [O23] | Automatic styled captions from speech. [S05] · [S18] | **Same** |
| Caption presets and rendering styles | Reusable styles including karaoke, pop, and multiple typography choices. [O23] · [O41] | Vendor-managed caption templates and styles are selectable. The API lists the available templates. [S04] · [S18] · [S58] | **Same** |
| Size, position, color, grouping and punctuation | Adjustable styles, grouping, punctuation, placement and color. [O23] · [O41] | Controls for size, position, color, words per block and punctuation. [S18] | **Same** |
| Correct words and individual cue timings | Edit word text, in/out timing, and caption overrides in the saved timeline. [O23] · [O29] | Edit individual words and caption cues in the editor. [S18] | **Same** |
| Hide or reposition a single caption group | Hide groups or change vertical placement and retain overrides through rerendering. [O23] · [O29] | Hide or individually move captions, with separate highlight-effect controls. [S14] · [S18] | **Same** |
| Hide all captions | Toggle captions at generation, remove burned captions and recreate the clean working clip. [O04] · [O23] | Can disable burned captions for new jobs, individual existing clips, and channel automation. [S19] | **Same** |
| Caption highlight blend and richer emphasis | Pop, word highlight, karaoke and per-group positioning. An equivalent background-blended caption emphasis tool was not identified. [O23] · [O41] | Highlight Caption tools include previewable effects and blending with the source video. [S14] | **Worse** |
| Caption style saving and reapplication | Save named caption styles and apply across clips, subject to account/project scoping. [O23] · [O41] | Template selection and editor style controls are documented. Exact saved-style portability across projects was not fully verified. [S18] · [S58] | **Trade-off** |
| Caption export and transcript copy | SRT and plain text, including corrected words and timing mapped to recuts and bumpers. [O23] · [O29] | Download/copy complete captions from the clip editor. [S28] | **Same** |
| Caption translation after generation | Translate an editable draft while preserving the source audio, then apply/render. [O23] | Caption Translation changes captions without replacing the source voice. [S05] | **Same** |
| Published language list and RTL guarantees | ASR/model-dependent. RTL caption rendering paths exist. There is no directly comparable, tested end-to-end 53-language guarantee here. [O23] · [O45] | Lists 53 supported input languages and documents right-to-left rendering for Arabic, Hebrew and Urdu. [S05] | **Worse** |
| Full voice dubbing with a replacement audio track | ElevenLabs-backed language switching/voice recreation with a user-supplied provider key. Captions can be regenerated on the dubbed audio. [O01] · [O05] · [O30] | The clipping language guide describes translating captions while keeping the voice. Template narration is a separate function. [S05] · [S29] | **Better** |
| Automatically generated opening hooks | Can generate and burn a hook derived from each selected moment, or disable it. [O04] · [O07] | Automatic hook titles are configurable. [S04] · [S14] | **Same** |
| Manual hook style, placement, and appearance | Font, text, background, outline, corners, case, duration, and placement. [O31] · [O41] | Custom hook design, preset/position/timing controls and supported fonts. [S14] · [S55] | **Same** |
| Hook and closing text call to action | Opening hook and separately timed closing text over the body, with shared design. [O05] · [O31] | Hook/CTA overlay controls and time-on-screen settings. [S14] · [S32] · [S55] | **Same** |
| End-screen text, handle, chime and duration | Editable short end card separate from the body, with sound and handle controls. [O02] · [O31] | End-card wording, handle, animation, duration and optional sound. [S21] | **Same** |
| Reusable end-screen image or animation | Static and animated uploads, owner asset library, and reusable art in generation and workflows. Saved renders keep a copied asset. [O02] · [O31] | Custom image/GIF for the end screen, also in automation settings. [S21] | **Same** |
| Automatic locale, platform and account on the end card | Users enter copy and handles. The default copy is fixed. [O02] · [O31] | Automatic text by language/platform and channel handle prefill in automations. [S21] | **Worse** |
| General image and logo sticker overlay | End-card artwork and media inserts are available. A persistent, positionable logo/sticker overlay over the clip was not identified in the standard editor. [O09] · [O31] | Explicit image overlay for a logo or sticker. [S51] | **Worse** |
| Caption accuracy, timing error, and dubbing naturalness | Recording, ASR model, language, configured dubbing service, and timeline all affect outcomes. [O23] · [O30] | Supported languages and controls are documented. No matched, transcribed files or listener scores were compared. [S05] | **Unverified** |

### B-roll, music, transitions, and hooks as assets

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Upload and place B-roll | Upload/import original media, with source anchor, in-point and duration. Rerender preserves the source clock. [O09] · [O32] | Attach B-roll at a caption, configure duration, and upload your own footage. [S14] | **Same** |
| Automatic B-roll discovery for a clipping job | Pexels/CC0 search and manual clip-editor insertion. AI visuals exist in generated template and UGC workflows, separate from automatic B-roll on repurposed clips. [O02] · [O32] · [O43] | Ssemble markets AI B-roll for clipping and documents word-driven suggestions and search in the editor. [S14] · [S73] | **Worse** |
| Movie and actor search for B-roll | No comparable integrated movie/actor/scene search was identified. [O32] | Editor supports searching the video catalog by movie, actor or scene. [S14] | **Worse** |
| Keyless CC0 import and provenance | Wikimedia Commons CC0 search/import and asset provenance, plus optional Pexels. [O02] · [O32] | Has its own B-roll search and uploads. Comparable CC0 provenance controls were not documented. [S14] | **Better** |
| Timed effects and transitions | Cue effects anchored to a source position include shipped transitions and visual effects, with custom timing. [O05] · [O32] | Caption-anchored effects and transitions with previews. [S14] | **Same** |
| Sound effects on the timeline | Library cues or uploaded sounds with playhead/word anchors, levels and reuse protection. [O05] · [O32] | Previewable caption-anchored sound effects. Upload/custom cue controls were not verified. [S14] | **Better** |
| Music import, loop, in-point, levels and ducking | Mix an original or uploaded track with the source and control in-point and ducking. [O32] | Upload music and control levels, with catalog selection and a Random mode. Public docs describe volume independently of the OpenShorts ducking behavior. [S14] · [S32] | **Trade-off** |
| Catalog breadth and random soundtrack presets | Nine original offline items across music, loops and intros, with additional user uploads. Selection is explicit. [O02] · [O32] | Separate browsable music, gameplay and meme catalogs plus account-default/Random behaviors where described. [S14] · [S31] · [S58] | **Worse** |
| Secondary looping bottom video | An uploaded/imported lower panel can loop muted while source audio continues. [O02] · [O32] | Video Overlay can loop gameplay or imported footage under the clip. [S14] | **Same** |
| Opening video/meme intros | Original intros can be inserted, with preserved body timestamps and reusable asset references. [O02] · [O32] | Meme hook library, social examples and configurable opening selection. [S14] · [S58] | **Trade-off** |
| Clip-effect generation | AI video effects can be generated for a clip. Browser/server rendering shares a composition for supported layers. [O01] · [O41] | Automatic effects are marketed and advanced editor provides selectable effects. Exact automated choices are not directly comparable. [S01] · [S14] | **Same** |

### Social publishing, calendar, and measurement

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Supported social networks | Nine clip-publishing choices through Upload-Post, with Facebook, LinkedIn, Threads, Bluesky and Pinterest beyond the four shown by Ssemble. Availability, approval and limits depend on each account/provider. [O13] · [O20] | Dashboard documents TikTok, YouTube, Instagram and X. The published posts API enumerates TikTok, YouTube and Instagram. [S22] · [S33] · [S40] | **Better** |
| Facebook Reels and LinkedIn | Provider mappings for Facebook Reels and video posts on LinkedIn, with titles or captions as supported. [O13] | These two destinations are outside the public Dashboard publishing list. [S22] | **Better** |
| Threads and Bluesky | Provider mappings for Threads and Bluesky, with provider-specific caption limits. [O13] | These two destinations are outside the public Dashboard publishing list. [S22] | **Better** |
| Pinterest and board selection | Pick a supported destination board in the UI, REST and MCP. The app validates ownership and availability. [O13] · [O20] · [O33] | Pinterest and pin board selection are outside the public publishing list. [S22] · [S33] | **Better** |
| Immediate, scheduled, and multi-destination posts | Immediate/scheduled posting and multi-platform selections through the provider. [O13] · [O14] · [O20] | Post now or schedule to supported connected accounts. [S20] · [S22] | **Same** |
| Batch scheduling for a week | Distribute multiple clips across days via Schedule Week, with chosen times and platform/profile context. [O14] · [O54] | Calendar supports scheduling multiple clips with selected destinations and times. [S20] | **Same** |
| Calendar with lifecycle states | Provider-backed pending list, result status and a calendar. The app retries transient status errors and distinguishes an unconfirmed outcome. [O14] · [O50] | Calendar covers pending, processing, completed and failed. REST adds status, date and platform filters and published URLs. [S20] · [S33] | **Same** |
| Reschedule or cancel a pending post | Change scheduled time or cancel after the provider profile ownership check. [O14] · [O20] | Calendar changes time or cancels pending posts. [S20] · [S23] | **Same** |
| Edit scheduled title, caption, description or privacy | The documented PATCH accepts the new scheduled time. Content changes require a different submission workflow. [O14] · [O20] | Can edit caption/title, YouTube description and privacy, and scheduled time before publication. [S23] | **Worse** |
| Replace media already scheduled without rescheduling | New browser edits are rendered and attached on submit. A provider upload already scheduled is not automatically replaced by a later project edit. [O20] · [O50] | Saved/recompiled clips can update the video used by future scheduled posts within the documented flow. [S23] | **Worse** |
| Best posting time suggestions | Users pick the time and time zone. The calendar has no equivalent ranked suggestions. [O14] | Calendar/share flow suggests times and displays ranked posting slots as documented. No causal uplift was measured. [S22] · [S24] | **Worse** |
| Publishing after the device closes | Once submitted to Upload-Post, scheduled posts are provider-backed. Local clipping or pre-scheduling work still needs the owner host. [O02] · [O14] · [O20] | Managed scheduling and automations continue on the vendor service after the browser closes. [S20] | **Trade-off** |
| Managed account/profile limits | Local edition can use the operator's profiles and service limits. Cloud uses a managed profile per user, with vendor/plan constraints. [O02] · [O20] | Public tiers describe connections of 1, 3, or unlimited, depending on plan. [S40] · [S51] | **Trade-off** |
| Reconnect and stale connection status | Provider-based stale account handling and explicit failures. Actual reconnect flow depends on the provider and platform. [O04] · [O14] | Reconnect warnings and disabling invalid selections are documented for TikTok, including automation behavior. [S61] · [S62] | **Same** |
| TikTok drafts versus public posting | Explicit draft/inbox handling where the provider requires it. Native campaign rewards exclude drafts and inbox fallbacks. [O13] · [O52] · [O53] | Platform limits apply, and native campaigns track qualifying published posts. Equivalent internal handling of inbox outcomes is undocumented. [S22] · [S48] · [S59] | **Trade-off** |
| Post failure reasons and automatic retry policy | Immediate status polling with terminal failures and bounded retries for reads. Uncertain external writes are held for review rather than blindly sent again. [O02] · [O14] · [O50] | Post API documents typed reasons and retryability. The calendar can reschedule failed posts. [S23] · [S33] | **Trade-off** |
| Analytics after publishing | In-app engagement and post analytics via provider routes, subject to platform metrics and permissions. [O13] · [O34] | Posts endpoint exposes delivery state, time, URLs and errors. Campaign views and earnings are documented separately. Comparable general engagement analytics depth was not established. [S33] · [S48] | **Trade-off** |
| Source credit on posts | Optional project/Autopilot source credit, with per-network formatting and provider limitations. [O13] · [O20] | Attribution can be applied to later posts through editor and API settings. [S26] · [S32] | **Same** |
| Posting cadence safety and quotas | Per-account/API rate controls, with stricter external platform or provider limits still possible. [O20] · [O42] | Per-account sliding 24-hour limits, a burst limit, and tool-specific feedback. [S59] | **Trade-off** |
| Posting credits for X | No separate Ssemble-style clip-credit model in self-host. Upload-Post terms, network-specific options and Cloud entitlements still apply. [O02] · [O13] · [O20] | Ssemble charges a credit for X posting and documents refunds when failed or eligible canceled posts do not publish. [S25] · [S42] | **Trade-off** |
| API delivery filtering and failure metadata | Social endpoints expose status, scheduled posts, ownership checks and analytics. Status uses the provider request ID. [O14] · [O20] | Dedicated posts list supports status, platform, automation/manual source, clip/request ID and date filters with typed failures. [S33] | **Worse** |

### Channel automation and original video generation

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Watched source networks | Local automation supports authorized YouTube, Twitch and Kick channels. Cloud Autopilot watches the connected YouTube channel. [O02] · [O11] · [O35] | Public Channel Automation setup describes YouTube channel URLs. Kick and Twitch are supported as manual VOD sources. [S03] · [S25] | **Better** |
| Monitor and process a new upload | Watches eligible new material, creates clips and can schedule publishing when configured. [O02] · [O11] · [O35] | Monitors a YouTube channel, clips new material, then optionally posts via configured thresholds/slots. [S25] · [S26] | **Same** |
| Managed multi-channel capacity | One watched YouTube channel per Cloud user setting. Multiple local workflows are available on operator hardware. [O11] · [O35] | Public managed tiers advertise 1, 3, and 10 monitored channels, with further capacity on Custom. [S41] · [S51] | **Worse** |
| Check an existing video or channel without waiting for next upload | Local manual check and a hosted Autopilot run action let an operator choose a source now, alongside protections against automatic backfill. [O11] · [O20] · [O35] | Automation picks material after setup. Users can clip older uploads manually. [S25] · [S51] | **Better** |
| Clip settings, virality gate and held review | Configurable clip bounds, captions, style, source attribution and optional minimum score. Under-threshold clips are held for manual decisions. [O02] · [O11] · [O35] | Clip settings, per-window count, retention of non-posted clips, and an explicit virality threshold. [S26] | **Same** |
| Regular hourly/weekly slots and spillover queue | Local workflows use a chosen daily publishing hour/time zone and day offsets. Schedule Week is a separate manual action. [O11] · [O14] | Multi-slot weekly/daily configuration, automatic filling and overflow up to 60 days. [S27] | **Worse** |
| Automation lifecycle and safe recovery | Pause/edit/delete, deduplication, durable leases and claims, plus recovery of interrupted local work. Publishing ambiguity goes to reconciliation. [O02] · [O11] | Pause, resume, edit and delete automations. Hosted activity/status is available. Internal claim guarantees are not published. [S25] · [S57] | **Same** |
| Automation account credit pauses | Local/Cloud options track configuration and quota. Cloud caps and provider errors are surfaced, and local operation can continue using other authorized providers. [O11] · [O35] · [O37] | Automation pauses at credit exhaustion and can notify the account by email. X posting has a separate credit charge. [S25] · [S42] | **Trade-off** |
| Automation with user consent and publish opt-in | Source-rights acknowledgement, enable/publish toggles, and rechecking active settings before submissions. [O02] · [O11] · [O35] | Setup chooses source, destinations and posting schedule, and shows confirmation settings. [S25] · [S27] | **Same** |
| Text-to-original narrated video | Five local recipe types for narrated story, product showcase, facts, quote and photo story. Includes script, visuals and speech workflow. [O02] · [O15] | AI Templates create original script, voice, imagery and video. [S29] · [S63] | **Same** |
| Template catalog and novelty variety | Five shipped local recipes, plus a separate provider-backed UGC builder. [O15] · [O43] | Broader hosted gallery, including creator formats, business products and more specialized generation formats. [S29] · [S63] · [S64] | **Worse** |
| Uploaded photos as inputs to automated templates | Local photo story generates images from prompts. External UGC accepts actor photos through another workflow. Same-purpose photo/product upload on local automated templates was not identified. [O02] · [O15] · [O43] | Template workflows include product-reference photos for formats such as UGC Ads and Photo to TV Ad. [S30] · [S64] | **Worse** |
| Local script, neural speech and image choices | Operator chooses a local OpenAI-compatible model, installed Piper or fallback speech, and a separately configured local image model. No subscription charge from OpenShorts for local rendering. [O02] · [O15] · [O17] | Script, narration and imagery are generated by the managed template service. [S29] · [S30] | **Better** |
| Storyboard, queue and prompt editing | Preview, edit script and visual prompts, approve, reorder and cancel. A rendered item can open in the regular clip editor. [O02] · [O15] | Preview, reorder or remove queued videos and configure publishing. Equivalent scene-prompt editing and project recovery were not verified. [S30] | **Trade-off** |
| Duplicate ideas and exclusion | Local generation can exclude previous titles and uses transactional duplicate prevention. Ssemble exposes broader configurable exclusions in its automated template workflow. [O02] · [O15] | Exclusion rules avoid repeated and similar ideas in generation. [S30] | **Trade-off** |
| Ongoing unattended generation and posting | Queue supports approved/scheduled items and may post approved outputs through configured workflows. A hosted, recurring pipeline that generates novel ideas without individual approval was not identified in the local path. [O02] · [O11] · [O15] | Continuing scheduled template generation and auto-posting after configuration. [S30] | **Worse** |
| Original-video publishing | Rendered generated projects can reopen in the editor and publish/schedule through configured destinations. [O02] · [O15] | Generated template videos can be posted immediately or scheduled from the hosted flow. [S30] · [S66] | **Same** |
| Product URL research and script variants | Website/manual business research, more than one script choice, editing and product-oriented hooks in SaaSShorts. Uses optional external services. [O01] · [O43] | Product and ad templates accept business/product input. A matching end-to-end product URL research and original-script selection flow was not established. [S29] · [S30] | **Better** |
| Choosing the actor and voice for UGC | Actor gallery, generated or uploaded actor image, configurable voice and lip-sync, plus alternate generation modes. Provider-dependent. [O01] · [O43] | UGC Ads and character/media templates exist. A feature-by-feature comparison of paid avatar, voice and lip-sync editor controls requires access. [S29] · [S30] · [S64] | **Trade-off** |
| Thumbnail Studio and long-form YouTube workflow | Titles and refinement, transcript-based description/chapters, frames and face reference, thumbnail generation, YouTube upload and Create Clips handoff. [O16] · [O43] | Public tools focus on clips and short-form publishing. An equivalent long-form thumbnail studio was not identified. [S03] · [S22] · [S67] | **Better** |
| Local template preview/actual visual output quality | Speech/image models and infrastructure are configurable. Real local fixtures validated the workflow and render contracts. [O15] · [O50] | Public examples and catalog previews show formats, without matched input/audio or output-quality evidence. [S29] · [S63] | **Unverified** |

### REST, MCP, integrations and operating controls

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| REST end-to-end core | Submit, estimate, status, clips/media, and project lifecycle endpoints. Local and Cloud security/quotas differ. [O05] · [O20] | Documented clipping API with create, poll, get clips, list requests, deletion and asset endpoints. [S31] · [S32] · [S34] | **Same** |
| Request list filters and developer documentation | Local list and cursor-paged library, plus individual status, project summaries and download paths. Fields/routes vary across local and Cloud. [O20] · [O28] | A dedicated documented request list supports filtering, sorting and pagination with examples. [S31] · [S34] | **Trade-off** |
| Preflight cost and source estimates | Source estimation and partial-processing flow in the API and dashboard, with Cloud minute/entitlement information. [O05] · [O20] · [O37] | Window/credit cost is documented and shown in the flow. A matching public source-cost estimate endpoint was not identified. [S31] · [S41] · [S42] | **Better** |
| Advanced edit and rendering API | Subtitle corrections/export, recuts, reframe, effects, hooks/CTA, media, dubbing and asynchronous render. [O05] · [O20] · [O30] | Create Short exposes broad generation options. The public API overview does not list the same post-generation editing controls. [S31] · [S32] | **Better** |
| Signed job webhooks | Completion and failure callbacks support optional HMAC signing and durable delivery metadata. No-code workflows can use the same callbacks. [O20] · [O25] | Completion/failure callbacks, retries, and no-code integration documented. Compare the callback schemes before switching integrations. [S35] | **Same** |
| Developer quotas and rate-limit contract | Per-IP/auth/group controls and managed quota ledger. Defaults and response behavior are locally configurable. [O20] · [O37] · [O42] | Per-key counters, distinct endpoint quotas and a documented response-header contract. [S39] | **Trade-off** |
| API access keys | Cloud uses account-issued, revocable keys and has separate safeguards for session-only account/billing endpoints. Local HTTP can be kept on a trusted private host. [O20] · [O55] | Account-issued developer keys for the hosted API. [S31] · [S37] | **Same** |
| MCP transports | Local/hosted Streamable HTTP and local stdio for the same app capabilities. [O20] · [O51] | Hosted HTTP plus installable stdio adapter. [S36] · [S68] | **Same** |
| Cloud OAuth for agent connection | Discovery, consent and PKCE allow a compatible Cloud client to connect with an OAuth flow. [O20] · [O55] | Hosted MCP requires a Ssemble API key according to the authentication guide. [S36] · [S68] | **Better** |
| MCP clip editing and publishing actions | Live inventory lists 11 tools including staged uploads, audio track listing, subtitles, recut, Pinterest boards and publishing. [O51] · [O58] | Vendor lists 9 tools focused on clipping requests/status/results and asset discovery. [S36] | **Better** |
| MCP asset discovery and project deletion | Some corresponding REST routes exist, but the live MCP tool list has no caption/music/meme catalog tools or solution-wide project deletion tool. [O20] · [O51] · [O58] | Catalog discovery for templates, music, overlays and meme hooks plus request management in the advertised tools. [S36] | **Worse** |
| Native command-line clipping workflow | Standalone CLI controls processing, uploads, status, downloads and publishing, with Cloud or local API base. [O01] · [O18] | Public guides document REST examples and the npx MCP adapter. An equivalent standalone clip-management CLI was not identified. [S31] · [S36] | **Better** |
| Workflow integration recipes | n8n examples and portable REST/MCP/webhook integration. [O01] · [O20] | n8n, Zapier and Make examples with REST and webhooks. [S31] · [S35] · [S36] | **Same** |
| Hosted media authorization and storage controls | Cloud path/token checks, signed URLs, account scoping, and optional R2-backed archives. Self-host depends on its deployment access controls. [O20] · [O36] · [O37] | API returns clip URLs. Public material does not establish equivalent expiry, internals, or customer storage policies. [S16] · [S34] | **Unverified** |
| Remote workers, CPU/GPU and own compute | Operator can choose CPU/GPU execution, remote worker capacity and selected fallback behavior. Some asset-heavy jobs deliberately stay local. [O02] · [O25] · [O39] | Compute is service-managed. Operator-level worker and GPU placement controls were not documented. [S01] · [S31] | **Better** |
| Private traffic and ops configuration | Locally configurable rate limits, HSTS and trusted proxy settings, plus encrypted PostgreSQL backup tooling when operating Cloud infrastructure. [O38] · [O42] · [O57] | Ssemble manages the rate limits and documents support paths. It operates its own infrastructure controls. [S39] · [S44] | **Better** |
| Recoverable media and learn from post outcomes | Local learning can associate multiple authorized posts to one clip example and retrains on bounded data. Media lifecycle has explicit resume/archive handling. [O25] · [O47] · [O50] | Viral scores and marketplace metrics are documented. Operator-configurable local training is not documented. Production quality impact remains unmeasured. [S26] · [S48] | **Better** |

### Account, plans, quota and commercial terms

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| No-subscription self-host option | MIT software with no OpenShorts subscription. Operator pays for hardware/hosting and optional services. [O01] · [O03] · [O59] | No hosted free plan or free trial for processing one's own ordinary clip projects. [S40] · [S65] | **Better** |
| Free hosted core tryout | Public offer lists a first eligible source up to 60 minutes, then 20 monthly free minutes, with watermarked output and no card required. [O03] · [O37] | The public demo shows example projects. Clipping your own material generally requires a paid plan. Campaign-specific free clip requests are a separate benefit. [S40] · [S48] · [S65] | **Better** |
| Watermarks on paid or local output | Local and paid Cloud exports are watermark-free by default. The hosted free tier adds branding. [O03] · [O37] | Paid plans are advertised without a Ssemble watermark. [S40] · [S41] | **Same** |
| Hosted entry cost | Monthly Starter at $12, annual effective $10. Costs and output allowances are described by source minutes. [O03] | Pro at $15 monthly, or $6 per month equivalent on the current annual offer. Costs are in video windows. [S40] · [S41] | **Trade-off** |
| Long inputs at volume on comparable hosted tiers | Source-minute plans. Self-hosting removes the subscription minute quota but adds own-compute costs. [O02] · [O03] | A generally favorable included amount on filled 20-minute windows, independent of the number of clips returned. [S40] · [S41] | **Worse** |
| Short or selected intervals on hosted plans | Selected and processed source minutes drive permitted usage and metering. [O03] · [O21] · [O37] | A qualifying source or segment up to 20 minutes still takes a whole credit. [S41] · [S42] | **Better** |
| Monthly allowance and rollover | Plan minutes reset with plan usage. Paid top-up minutes are separate and the public plans page says they survive the month boundary. [O03] · [O37] | Plan credits expire at billing boundaries. Top-up and referral credits are described separately and do not follow the subscription rollover rule. [S41] · [S43] | **Same** |
| Top-ups and consumption order | Public Cloud plans offer separate top-up packs, used after included minutes. [O03] · [O37] | Credit top-ups are documented for eligible Custom plans, separate from ordinary plan credits. [S43] | **Better** |
| Failed-job cost handling | Managed reservation settlement releases failed work as applicable. The audit validated render-rejection handling and durable lifecycle paths. [O25] · [O37] · [O50] | Support states service failures automatically refund deducted clipping credits. [S13] · [S42] | **Same** |
| Subscription, invoices, upgrades and cancellation | Cloud has invoices, plan changes and cancellation in its billing portal. Local clipping runs independently of Cloud billing. [O03] · [O37] | Stripe-backed subscription, payments, invoices, plan changes, and cancellation settings. [S44] · [S72] | **Same** |
| Refund policy for an unused charge | The published policy offers a refund on the most recent charge within 14 days when the service has been unused since that charge. [O63] | The published general policy treats purchases as final and preserves applicable consumer rights. [S74] | **Better** |
| Sign-in alternatives | Self-host owner access relies on a trusted local deployment. Cloud uses passwordless email and Google options. Optional storefront has separate creator credentials. [O02] · [O37] · [O61] | Email/password and documented Google or Apple options. [S45] · [S52] | **Trade-off** |
| Optional two-step email verification for password sign-in | Passwordless Cloud email login and external Google identity do not provide the same configurable second step for marketplace password users. [O37] · [O61] | Optional email security code on new devices for password accounts. [S52] | **Worse** |
| Account and project deletion | Cloud erase flow, project-level removal, and independent local operator-controlled data removal. [O28] · [O36] · [O37] | In-product account deletion and project removal are documented. [S17] · [S46] | **Same** |
| Profile information and email change | Product identity/profile details depend on Cloud or the separate creator account. A directly comparable change-email workflow was not established. [O37] · [O61] | Profile changes are documented. Ssemble says the billing email is not changeable by customers. [S45] · [S71] | **Trade-off** |
| Notification customization | Hosted completion/lifecycle mail and compliance preferences. A matching granular campaign/country and project expiry email preference panel was not identified. [O37] · [O61] | Account preference controls include notification types and campaign targeting options described in help. [S53] | **Worse** |

### Creator rewards, native campaigns, and operations

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Existing public campaign inventory and creator distribution | Optional storefront software ships and can host operator-created campaigns. No comparable live network of campaigns/participants was verified for this installation. [O02] · [O19] · [O60] | Live Clip Rewards board lists funded campaigns with creator/agency-facing service and eligible partner campaigns. [S47] · [S49] · [S69] · [S70] | **Worse** |
| Operator-owned storefront and private campaign administration | Separate public portal, private owner app and SQLite policy controls on the operator's domain and data. Publishing/payment providers are optional for other workflows. [O02] · [O19] · [O60] | Marketplace and payout policies are managed by Ssemble. A self-operated storefront is not part of the published product. [S47] · [S49] · [S70] | **Better** |
| Campaign briefs, selected platforms, budget and end conditions | Create private or native campaigns with brief, platform restrictions, configurable caps, end and inactivity policies. [O02] · [O53] · [O60] | Campaign owners set budget and optionally an end date. Budget completion changes visibility and eligibility. [S47] · [S69] · [S70] | **Same** |
| Fixed awards plus per-thousand view policies | Offers operator-defined fixed rewards and native per-thousand policies with caps, minimums, and observation windows. [O02] · [O53] | Native public offering pays per thousand eligible views at a campaign-defined rate. [S47] · [S48] · [S49] | **Better** |
| Native source-bound campaign clipping and posting | Optional native path binds permissions and authorized video to the brief, caps creators' clip requests and supports YouTube, Instagram and TikTok. [O02] · [O52] · [O53] | Make and post a qualifying clip through the campaign flow. Trackability depends on staying inside the native submission workflow. [S47] · [S48] | **Same** |
| Manually submitted external post links | Local owner ledger accepts authenticated external links, records evidence manually and supports moderation and receipts. Separate from native automated tracking. [O02] · [O60] · [O61] | Ssemble's native rewards do not track posts made outside the campaign workflow. Partner campaigns may accept them on the partner platform. [S48] · [S69] | **Better** |
| Built-in partner campaign discovery | Standalone owner controls and optional hosted portal. No equivalent published federation of partner campaigns was identified. [O19] · [O60] | Clip Rewards surfaces its direct and partner campaigns, including Content Rewards, with distinct submission and payout destinations. [S47] · [S48] · [S69] | **Worse** |
| Campaign allowances for creators | Operator controls included clips and global/per-creator limits. Optional policies require authorized funding or local ledger rules. [O02] · [O53] | Public help describes one free clip request on each live campaign for users without enough credits. [S48] | **Trade-off** |
| View evidence, eligibility and approval | Provider totals are separate from organic evidence. Eligible views are recorded through an explicit owner review workflow. [O02] · [O52] · [O53] | Automatically tracks eligible campaign posts and says only organic views earn. The private classification method was not verified. [S48] | **Worse** |
| Earning windows, holds and minimum payout | Campaign operators can set minimum qualified views, tracking and hold windows, and payout minima. Holds can cover deleted, private or paid-view cases. [O02] · [O53] | Published rules include reaching 1,000 views, a 30-day tracking window, five days before payable and automatic payout at a $10 balance. [S48] | **Trade-off** |
| Stripe onboarding and verified campaign funding | Optional Checkout funding, captured charge verification, currency/account binding and Connect onboarding. Independent payment charges and provider approval remain necessary. [O02] · [O44] · [O60] | Stripe onboarding, managed campaign funding and advertised payout coverage in more than 50 countries. [S48] · [S70] | **Trade-off** |
| Automatic and manual transfers | Owner can choose receipt-only settlement, approve a batch, or opt in to automated provider transfers. Live funds/bank settlement were not exercised. [O02] · [O44] · [O53] | Ssemble pays qualifying native rewards automatically after thresholds are met. Partners handle their own payouts. [S47] · [S48] | **Trade-off** |
| Payment auditability for the campaign operator | Immutable earning changes, exact quoted allocations, reconciliation, uncertainty holds, refunds and charge/dispute state handling. [O02] · [O44] · [O53] | Balance, campaign earning views and support are documented. Operator-level access to the comparable internal records was not verified. [S47] · [S48] · [S70] | **Better** |
| Public creator accounts and workflow separation | Separate creator registration/payout setup and publish requests, with owner APIs/media excluded from the storefront. [O02] · [O19] · [O61] | Clipper accounts browse campaigns, join and view earnings using the managed Clip Rewards service. [S47] · [S48] · [S49] | **Trade-off** |

### Standalone tools and product surfaces

| Feature | OpenShorts | Ssemble | OpenShorts verdict |
| --- | --- | --- | --- |
| Browser-only 9:16 conversion | Includes a public converter that can resize video locally in a compatible browser without uploading a file. [O03] · [O40] | Vertical video/cropper tools are listed. Comparable browser-only conversion without uploading was not established. [S54] · [S67] | **Better** |
| YouTube and TikTok caption extraction | Dedicated tools for retrieving existing platform captions, distinct from generating transcripts for arbitrary recordings. [O03] · [O40] | AI caption/caption export tools are documented. Dedicated extract-existing-caption tools for both platforms were not established. [S18] · [S28] · [S54] | **Better** |
| YouTube metadata-only tool | Dedicated public tags/title/description endpoint with configured service access and usage caps. [O03] · [O40] | Metadata for generated clips and publishing is supported. A matching metadata-only public tool was not identified. [S14] · [S34] · [S54] | **Better** |
| Optional public AI actor/video gallery | Separate opted-in sharing path and actor/gallery tools. The user's local owner stack is private. [O01] · [O04] · [O43] | Public examples, template previews and a marketplace are available. A comparable operator-controlled actor/video gallery was not established. [S01] · [S49] · [S63] | **Trade-off** |
| UGC, thumbnail, original generation and clips in one toolset | The local/hosted toolset spans clipping, model-backed original templates, provider UGC and long-form YouTube studio workflows. The setup varies by feature. [O01] · [O02] · [O16] · [O43] | Clipping, creator video templates, UGC formats, publishing, and Clip Rewards in one hosted service. [S01] · [S29] · [S49] | **Trade-off** |
| Editorial verdict on equivalent test videos | Current verification covers feature behavior and synthetic media. Comparative uptime and audience outcomes require comparable measurements across both services. [O50] · [O58] | Vendor documentation and examples establish feature availability. No paid matched exports or actual provider payouts were measured in this review. [S01] · [S34] · [S48] | **Unverified** |

## Source index

### Ssemble primary sources

- [S01] Ssemble product and capabilities
- [S02] Submit a video
- [S03] Supported sources
- [S04] Clip options
- [S05] Languages and caption translation
- [S06] Clip counts
- [S08] Game Mode
- [S09] Reframing and backgrounds
- [S10] Results, likes and completion email
- [S11] Cut and trim
- [S12] Color filters
- [S13] Failure handling
- [S14] Advanced editor and media
- [S15] MP4 downloads
- [S16] Project retention
- [S17] Project and clip deletion
- [S18] Caption editing
- [S19] Disable captions
- [S20] Calendar and batch scheduling
- [S21] End screen and custom artwork
- [S22] Social connections and immediate/scheduled posting
- [S23] Edit or cancel scheduled posts
- [S24] Suggested publication times
- [S25] Channel Automation setup
- [S26] Channel Automation clip settings and thresholds
- [S27] Weekly slots and overflow
- [S28] SRT and caption copy
- [S29] AI Templates categories
- [S30] AI Templates Automation
- [S31] REST API endpoint inventory
- [S32] REST Create Short
- [S33] REST social post listing
- [S34] REST clip results
- [S35] Job webhooks
- [S36] MCP public tools and transports
- [S37] REST authentication
- [S38] API source limits and failures
- [S39] REST rate limits and headers
- [S40] Official pricing and plans
- [S41] Credit economics and plan allowances
- [S42] Credit processing windows
- [S43] Custom plan top-ups
- [S44] Subscription, invoices and payment methods
- [S45] Account and email changes
- [S46] Account deletion
- [S47] Clip Rewards ownership and campaign rules
- [S48] Clip Rewards tracking, eligibility and payout
- [S49] Live Clip Rewards board
- [S51] Agency, account, logo and workspace limits
- [S52] Optional email two-step verification
- [S53] Email preferences
- [S54] Public clip and editing tools
- [S55] Custom hook title style
- [S56] Livestream and sports workflow
- [S57] Managing Channel Automations
- [S58] API caption catalog
- [S59] Daily social posting limits
- [S60] Copyright guidance for clips
- [S61] TikTok reconnect and account targeting
- [S62] Failed social post troubleshooting
- [S63] AI Templates gallery and previews
- [S64] AI video template families and credits
- [S65] Subscription required for owned-video projects
- [S66] Publish generated AI videos
- [S67] Hosted AI editor capabilities
- [S68] Hosted MCP authentication
- [S69] Active and partner campaign availability
- [S70] Creator campaign funding and agency-facing service
- [S71] Edit profile
- [S72] Cancel a plan
- [S73] Ssemble AI B-roll feature page
- [S74] Ssemble published refund policy

### OpenShorts source and verification

- [O01] OpenShorts product and local/provider setup
- [O02] Self-hosted creator workflows
- [O03] Official OpenShorts Cloud pricing and edition comparison
- [O04] FastAPI limits, clip/edit/media/publishing handlers
- [O05] Source, job and media API contracts
- [O06] Livestream discovery and staged source handling
- [O07] Clip selection, score and fallbacks
- [O08] Layouts and reframing
- [O09] Standard clip editor
- [O10] Talking-head Pro Mode
- [O11] Local automation runner and controls
- [O13] Supported publishing destinations and field contracts
- [O14] Content Calendar
- [O15] Local generation recipes and render pipeline
- [O16] Thumbnail Studio architecture
- [O17] Local provider configuration
- [O18] OpenShorts CLI
- [O19] Isolated creator storefront service
- [O20] Developer tools, OAuth, media, and webhook contracts
- [O21] Generation controls and output-range regressions
- [O22] Alternate source audio tests
- [O23] Caption controls, timeline translation and exports
- [O24] Candidate review UI and source controls
- [O25] Job lifecycle, recovery and deploys
- [O26] Reframe Editor and per-scene overrides
- [O27] Color-look regressions
- [O28] Local projects, scoped history and saved edit state
- [O29] Caption export clock regressions
- [O30] Dubbing workflow
- [O31] End-card attachment/render tests
- [O32] Media library, browsing and import endpoints
- [O33] Pinterest publishing tests
- [O34] Social engagement analytics
- [O35] OpenShorts Cloud Autopilot
- [O36] Workspace and Cloud retention policy
- [O37] Cloud billing, entitlements and accounts
- [O38] Private split API and deployment trust
- [O39] Optional remote worker pipeline
- [O40] Free standalone tools
- [O41] Clip result, edit playback, rendering and publish UI
- [O42] Configurable traffic policy
- [O43] SaaSShorts actor, scripts and UGC workflow
- [O44] Marketplace funding, ownership and payment tests
- [O45] Whisper and Parakeet transcription
- [O46] YouTube live processing tests
- [O47] Optional local clip learning
- [O48] Chat, audio and viewer-clip discovery signals
- [O49] Optional and managed provider routes
- [O50] Current audit, verification, and installed renderer test
- [O51] MCP tool declarations and API routing
- [O52] Creator native campaign publish flow
- [O53] Native campaign qualification and reward ledger
- [O54] Schedule Week UI
- [O55] Cloud MCP OAuth
- [O57] Encrypted PostgreSQL backup implementation
- [O58] This comparison's installed evidence
- [O59] OpenShorts license
- [O60] Private campaign owner dashboard
- [O61] Creator storefront account UI
- [O63] Official OpenShorts refund policy

[O01]: ../README.md
[O02]: self-hosted-creator-workflows.md
[O03]: https://www.openshorts.app/pricing
[O04]: ../app.py
[O05]: architecture/agent-access.md
[O06]: architecture/livestream-discovery.md
[O07]: architecture/clip-selection.md
[O08]: architecture/layouts-and-reframing.md
[O09]: ../dashboard/src/components/ClipEditor.jsx
[O10]: architecture/pro-mode.md
[O11]: ../local_automation.py
[O13]: ../social_platforms.py
[O14]: ../dashboard/src/components/ContentCalendar.jsx
[O15]: ../local_generation.py
[O16]: architecture/thumbnails.md
[O17]: ../local_settings.py
[O18]: ../cli/README.md
[O19]: ../marketplace_public_service.py
[O20]: architecture/agent-access.md
[O21]: ../tests/test_generation_controls.py
[O22]: ../tests/test_source_audio.py
[O23]: self-hosted-creator-workflows.md#media-publishing-and-campaigns
[O24]: ../dashboard/src/components/CandidateReview.jsx
[O25]: architecture/jobs-and-deploys.md
[O26]: ../dashboard/src/components/ReframeEditor.jsx
[O27]: ../tests/test_generation_looks.py
[O28]: ../local_projects.py
[O29]: ../tests/test_caption_export.py
[O30]: ../dashboard/src/components/TranslateModal.jsx
[O31]: ../tests/test_endcard.py
[O32]: ../media_library_routes.py
[O33]: ../tests/test_pinterest_publishing.py
[O34]: ../dashboard/src/components/SocialAnalyticsCard.jsx
[O35]: architecture/autopilot.md
[O36]: compliance/retencion.md
[O37]: architecture/billing-and-account.md
[O38]: architecture/multiprocess-api.md
[O39]: architecture/remote-worker.md
[O40]: architecture/seo-and-tools.md
[O41]: ../dashboard/src/components/ResultCard.jsx
[O42]: ../rate_limit.py
[O43]: ../dashboard/src/components/SaaShortsTab.jsx
[O44]: ../tests/test_public_marketplace.py
[O45]: ../transcribe_backends.py
[O46]: ../tests/test_live_stream_billing.py
[O47]: ../learning.py
[O48]: architecture/hype-engine.md
[O49]: ../local_settings.py
[O50]: regex-code-audit.md
[O51]: ../mcp_server.py
[O52]: ../dashboard/src/components/CreatorNativeCampaign.jsx
[O53]: ../local_campaign_rewards.py
[O54]: ../dashboard/src/components/ScheduleWeekModal.jsx
[O55]: ../cloud/mcp_oauth.py
[O57]: ../ops/pg_backup.sh
[O58]: #what-ran-on-this-installation
[O59]: ../LICENSE
[O60]: ../dashboard/src/components/LocalMarketplaceTab.jsx
[O61]: ../dashboard/src/components/CreatorMarketplacePortal.jsx
[O63]: https://www.openshorts.app/refunds
[S01]: https://www.ssemble.com/
[S02]: https://help.ssemble.com/docs/make-clips/how-to-submit-your-video
[S03]: https://help.ssemble.com/docs/make-clips/supported-video-sources-for-ai-clipping
[S04]: https://help.ssemble.com/docs/make-clips/custom-options
[S05]: https://help.ssemble.com/docs/make-clips/supported-languages
[S06]: https://help.ssemble.com/docs/make-clips/how-many-clips-can-i-get
[S08]: https://help.ssemble.com/docs/getting-started/game-mode-split-screen-clips-for-gaming-streams
[S09]: https://help.ssemble.com/docs/make-clips/how-to-reframe-a-clip-show-the-whole-video-or-move-the-crop
[S10]: https://help.ssemble.com/docs/make-clips/completion-notification
[S11]: https://help.ssemble.com/docs/make-clips/how-to-cut-or-trim-clips
[S12]: https://help.ssemble.com/docs/make-clips/color-filters
[S13]: https://help.ssemble.com/docs/make-clips/clips-generation-failed
[S14]: https://help.ssemble.com/docs/make-clips/advanced-editing-features
[S15]: https://help.ssemble.com/docs/make-clips/download-clips
[S16]: https://help.ssemble.com/docs/make-clips/project-retention-policy
[S17]: https://help.ssemble.com/docs/make-clips/how-to-delete-clips
[S18]: https://help.ssemble.com/docs/make-clips/how-to-edit-caption
[S19]: https://help.ssemble.com/docs/make-clips/how-to-turn-off-captions
[S20]: https://help.ssemble.com/docs/publish-clips/calendar
[S21]: https://help.ssemble.com/docs/make-clips/end-screen-outro-please-subscribe-card
[S22]: https://help.ssemble.com/docs/publish-clips/publish-clips-to-social-media
[S23]: https://help.ssemble.com/docs/publish-clips/how-to-edit-or-cancel-scheduled-posts
[S24]: https://help.ssemble.com/docs/publish-clips/the-best-times-to-post-on-social-media-with-ssemble
[S25]: https://help.ssemble.com/docs/automations/how-to-set-up-channel-automation
[S26]: https://help.ssemble.com/docs/automations/choosing-the-right-clip-settings
[S27]: https://help.ssemble.com/docs/automations/setting-up-your-posting-schedule
[S28]: https://help.ssemble.com/docs/make-clips/how-to-download-or-copy-entire-captions
[S29]: https://help.ssemble.com/docs/ai-templates/what-are-ai-templates-in-ssemble
[S30]: https://help.ssemble.com/docs/ai-templates/ai-templates-automation
[S31]: https://www.ssemble.com/docs
[S32]: https://www.ssemble.com/docs/endpoints/create-short
[S33]: https://www.ssemble.com/docs/endpoints/list-posts
[S34]: https://www.ssemble.com/docs/endpoints/get-shorts
[S35]: https://www.ssemble.com/docs/webhooks
[S36]: https://www.ssemble.com/mcp
[S37]: https://www.ssemble.com/docs/authentication
[S38]: https://help.ssemble.com/docs/developers/ai-clipping-api-source-file-limits-and-no-space-left-on-device-errors
[S39]: https://www.ssemble.com/docs/rate-limits
[S40]: https://www.ssemble.com/pricing
[S41]: https://www.ssemble.com/answers/ssemble-pricing-credits-explained
[S42]: https://help.ssemble.com/docs/billing/how-credits-work
[S43]: https://help.ssemble.com/docs/billing/buying-extra-credits-with-top-ups-custom-plans-only
[S44]: https://help.ssemble.com/docs/billing/manage-subscription-payment-method-invoices
[S45]: https://help.ssemble.com/docs/account/manage-account
[S46]: https://help.ssemble.com/docs/account/delete-account
[S47]: https://help.ssemble.com/docs/monetization/how-clip-rewards-campaigns-work
[S48]: https://help.ssemble.com/docs/monetization/how-clip-rewards-campaigns-track-and-pay-clips
[S49]: https://www.ssemble.com/clip-rewards
[S51]: https://www.ssemble.com/blog/ai-clipping-tool-for-agencies-2026
[S52]: https://help.ssemble.com/docs/account/two-step-verification
[S53]: https://help.ssemble.com/docs/account/how-to-manage-email-notifications
[S54]: https://www.ssemble.com/tools
[S55]: https://help.ssemble.com/docs/make-clips/custom-hook-title-style
[S56]: https://www.ssemble.com/blog/livestream-to-vertical-clips-ai-2026
[S57]: https://help.ssemble.com/docs/automations/managing-your-channel-automations
[S58]: https://www.ssemble.com/docs/endpoints/templates
[S59]: https://help.ssemble.com/docs/publish-clips/daily-posting-limits-for-social-accounts
[S60]: https://help.ssemble.com/docs/publish-clips/how-to-avoid-copyright-strikes-for-clips
[S61]: https://help.ssemble.com/docs/publish-clips/tiktok-connection-expired-how-to-reconnect-your-account
[S62]: https://help.ssemble.com/docs/publish-clips/why-are-my-clips-not-posting-to-social-media
[S63]: https://help.ssemble.com/docs/ai-templates/how-to-access-ai-templates
[S64]: https://help.ssemble.com/docs/ai-templates/understanding-ai-credits-and-pricing
[S65]: https://help.ssemble.com/docs/billing/how-to-subscribe-after-generating-preview-clips
[S66]: https://help.ssemble.com/docs/ai-templates/how-to-share-ai-videos-to-social-accounts
[S67]: https://www.ssemble.com/tools/ai-video-editor
[S68]: https://help.ssemble.com/docs/developers/mcp-server-authentication
[S69]: https://help.ssemble.com/docs/monetization/why-are-only-a-few-clip-rewards-campaigns-showing
[S70]: https://www.ssemble.com/clip-rewards/creator
[S71]: https://help.ssemble.com/docs/account/how-to-update-your-profile-information
[S72]: https://help.ssemble.com/docs/billing/cancel-subscription
[S73]: https://www.ssemble.com/tools/ai-b-roll-generator
[S74]: https://help.ssemble.com/docs/billing/no-refund-policy
