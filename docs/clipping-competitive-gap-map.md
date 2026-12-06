# OpenShorts clipping gap map

This map covers the public clipping workflows of OpusClip, Eklipse, StreamLadder, and Vizard and the current OpenShorts worktree. The OpenShorts baseline includes the installed December 2, 2026 desktop update. Ssemble findings remain in the existing comparison and inform shared gaps such as channel automation and calendar editing. [OpenShorts baseline](openshorts-vs-ssemble.md#core-clipping-update-on-december-2-2026) · [Full Ssemble comparison](openshorts-vs-ssemble.md)

**Start with clip selection, live capture, time to first usable clip, and export quality.** OpenShorts already combines chat, streamer reactions, Twitch viewer clips, and YouTube replay peaks. It can explain a pick, preview it before rendering, and preserve the source timeline through approval. The largest difference is that those pieces do not yet form a searchable, continuously updated record of everything that happened in the video. [Current discovery workflow](architecture/livestream-discovery.md) · [Hype engine](architecture/hype-engine.md) · [Candidate Review](../dashboard/src/components/CandidateReview.jsx)

The labels describe the work. **Build** means a new workflow, **Extend** means an existing feature needs broader coverage or fewer steps, and **Measure** means a quality or speed difference needs a matched run. The competitor column names the public reference for each gap. Published limits depend on plan, input and workflow.

The [native feature plan](native-clipping-feature-plan.md) adds a Camoufox walkthrough for each competitor, an implementation sequence and tests for the first milestone.

## What each competitor sets the bar for

| Tool | Strongest documented workflow | Export and scope |
| --- | --- | --- |
| **OpusClip** | Prompt-driven visual, audio and sentiment search, broad genre coverage, reusable editing recipes, automatic B-roll and motion graphics, team editing, and Premiere/DaVinci handoff. [ClipAnything][opus-search] · [OpusClip 4.0][opus-edit] · [Plans][opus-plans] | Eligible workflows advertise 4K. The separate talking-head AI Producer documents up to 1080p at 30 fps. [Plans][opus-plans] · [AI Producer][opus-producer] |
| **Eklipse** | Game-specific detection from on-screen cues and audio, voice markers, live Twitch clipping for selected games, and gaming-focused editing and mobile review. [Highlight detection][ek-detect] · [Voice markers][ek-voice] · [Live Twitch][ek-live] | Premium export is documented at 1080p60. Higher-tier offerings advertise up to 2K/1440p for eligible workflows. [Export guide][ek-export] · [Quality Max][ek-quality] |
| **StreamLadder** | ClipGPT prompt and exact transcript search, fast manual editing of existing stream clips, reusable gameplay layouts, emotes, montages, and a streamer/editor workspace. [ClipGPT][sl-search] · [Transcript search][sl-transcript] · [Clip Editor][sl-edit] · [Montage Maker][sl-montage] | The plan matrix lists 1080p60 and 4K60 on eligible paid tiers. [Export and plans][sl-plans] |
| **Vizard** | Prompt-directed clipping for speech and visual material, transcript editing, talking-head auto edits, team projects, automated posting, and an asynchronous API with completion webhooks. [Spark][vz-search] · [Editor][vz-editor] · [Workspace][vz-team] · [API][vz-api] | Eligible exports reach 4K. Enhancement is a separate option for improving lower-resolution footage. [Export and enhancement][vz-quality] |
| **OpenShorts** | Self-hosted media and model control, evidence-led review, exact cut approval, editable tracks, and documented local channel workflows. [OpenShorts][os-readme] · [Local workflows][os-local] | A tested Twitch range produced 1080×1920 at about 60 fps with audio. The existing validator checks frame rate, timing, audio alignment and frame samples. [Test evidence][os-benchmark] · [Export validation][os-quality] |

## 1. Source import and ingestion

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 1. Large browser uploads | The app supports uploads up to 2 GiB and provides an API upload slot. The slot accepts one upload body. | **Extend.** Add resumable chunks, a persisted upload offset, checksums and clear limits before transfer. Verify interruption recovery on a multi-gigabyte file. | OpusClip advertises up to 30 GB for eligible uploads. StreamLadder documents different limits across its regular editor and ClipGPT. [OpusClip][opus-plans] · [StreamLadder editor][sl-plans] · [ClipGPT overview][sl-overview] · [OpenShorts upload routes][os-app] |
| 2. Connector-based import | URL and local-file entry points exist. Connected cloud-drive and meeting libraries are separate integration work. | **Build.** Support an authorized file picker and browseable recordings from the most used sources, starting with Drive or Zoom. Remember source provenance and permission errors. | [OpusClip import sources][opus-plans] |
| 3. Recent stream library | Channel automation can watch configured sources and the generator can accept a VOD link. | **Extend.** Put recent Twitch, Kick and YouTube recordings in the manual import flow, with duration, availability, previously processed status, and a selectable time range. | [StreamLadder Twitch import][sl-import] · [Eklipse account setup][ek-start] · [OpenShorts local workflows][os-local] |
| 4. Supported-source preflight | Estimate, URL validation, YouTube audio-track selection, and some actionable errors exist. | **Extend.** Show up-front whether an input supports staged review, partial seeks, chat, high quality, and the selected language. Surface useful guidance for expired, subscriber-only, muted or low-quality sources. | [StreamLadder VOD troubleshooting][sl-private] · [Vizard source help][vz-upload] · [OpenShorts processing routes][os-app] |
| 5. Long-input coverage and range selection | Local automation handles batch windows, exact source sections exist, and staged discovery can fetch candidate ranges from supported VODs. The vision fallback has its own coverage limit. | **Extend.** Make full recording coverage, ranges, scan mode and skipped segments explicit in the normal job form and result. Confirm the final hour competes fairly with the first hour. | [StreamLadder long-stream clipping][sl-clip] · [OpenShorts clip selection][os-selection] · [OpenShorts local workflows][os-local] |
| 6. Language and audio before processing | YouTube audio tracks and post-generation translated captions exist. The upload workflow has less up-front language control. | **Extend.** Separate spoken language, source track and caption language at import for supported sources. Show selected track and language after a restart or rerender. | [OpusClip language controls][opus-plans] · [Vizard supported languages][vz-languages] · [OpenShorts audio and translation routes][os-app] |

## 2. Highlight detection, search and ranking

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 7. Search by description | The picker automatically ranks moments. Exact cuts and agent commands can operate on known ranges. | **Build first.** Search a processed source for an event, action, emotion, person-in-scene, or topic. Return timestamped previews and why each result matched. | [OpusClip][opus-search] · [StreamLadder][sl-transcript] · [Vizard][vz-search] |
| 8. Exact words and searchable source transcripts | Candidate review searches timed words and phrases, labels partial coverage, and can finish transcription using retained staged audio. Source SRT and text downloads and optional semantic speech search are available. | **Measure and extend.** Measure accuracy on long recordings and across languages, then improve fuzzy matches and direct transcript editing. | [StreamLadder transcript search][sl-transcript] · [Vizard source-transcript clipping][vz-extend] · [OpenShorts source transcript](native-clipping-feature-plan.md#clip-boundaries-and-source-transcript) |
| 9. Visual detection before the shortlist | Staged discovery uses picture changes in dense provider thumbnails. GTA VI Twitch jobs can also inspect a few low-resolution ranges outside the initial shortlist when audio or aligned chat provides leads. | **Extend and measure.** Add visual leads for silent sources and other types of footage. Check recall and false picks against independent labels. | [OpusClip][opus-search] · [Vizard][vz-search] · [OpenShorts extra gameplay search](long-vod-benchmark.md#extra-gameplay-search) |
| 10. Game-specific events | OpenShorts recognizes GTA VI pursuit impacts and the defeat screen. In the tested Twitch recording it recovered a defeat outside the original shortlist and kept the earlier helicopter pick. | **Extend and measure.** Add other game profiles and verify precision against menus, overlays and ordinary gameplay on new recordings. | [Eklipse game detection][ek-detect] · [OpenShorts gameplay benchmark](long-vod-benchmark.md#extra-gameplay-search) |
| 11. Topic and genre preferences | Clip count, duration, source range, and framing settings exist. | **Extend.** Add must-include topics or event types, preferences such as funny moments or teaching takeaways, and exclusions such as sponsor reads, repeated alerts and menus. Preserve preferences across reruns. | [OpusClip API preferences][opus-api] · [Vizard clip preferences][vz-prefs] · [OpenShorts processing options][os-app] |
| 12. Audience evidence availability | Recorded or imported Twitch chat, supported YouTube chat and replay peaks, and Twitch viewer clip offsets are already signals. | **Extend.** Show signal coverage and timestamp alignment in the UI. Improve authorized historical replay import, and use time-coded audience cues when present. A past VOD with no audience data should still produce useful visual and audio candidates. | [OpenShorts livestream discovery][os-discovery] · [Eklipse audio and chat cues][ek-how] |
| 13. Virality score and confidence | Scores, helper signals, and manual review for uncertain moments already exist. A predictor can use authorized post outcomes. | **Extend and measure.** Show hook, clarity, payoff, novelty and evidence confidence separately. Calibrate score bands by category and label manual-review candidates clearly. Track unsupported claims and repeat picks. | [OpusClip scoring][opus-score] · [StreamLadder scoring][sl-score] · [OpenShorts judge][os-judge] |
| 14. Coverage, variety and clip boundaries | Timed English source captions can seed a setup and payoff. Publisher chapters can seed quiet and late moments. Overlapping cues compete for one shortlist position. On the matched gameplay recording, the two supplied OpusClip reference moments ranked first and second. | **Extend and measure.** Check recall, false picks, repeated incidents, and clip boundaries across more games, spoken languages and video types. | [StreamLadder ClipGPT][sl-clip] · [OpenShorts matched timing and selection](long-vod-benchmark.md#story-selection-and-faster-previews) |
| 15. Reuse discovery across queries and jobs | Source caches, checkpoints and per-job candidate plans exist. | **Extend.** Keep one searchable evidence timeline per source and media version. Re-run a ranking or search query without repeating ingest or transcription. Verify cache invalidation when the recording or audio track changes. | [StreamLadder searchable transcript][sl-transcript] · [OpenShorts source cache][os-cache] |
| 16. Editable clip from an evidence point | Transcript hits and saved markers can create review clips. Both edges can be edited before approval. Staged preview fetches only an extended range and fills missing captions from saved audio during render. | **Measure and extend.** Test edge correction and caption accuracy across real sources, then add longer transcript selections and faster keyboard editing. | [StreamLadder make a clip from a match][sl-transcript] · [OpenShorts range editing](native-clipping-feature-plan.md#clip-boundaries-and-source-transcript) |

## 3. Live capture and job speed

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 17. Video capture during an active stream | The local OBS Replay Buffer integration saves a marked replay with pre-roll and post-roll. Live Replays opens it as a source-clock draft for editing and export. | **Measure and extend.** Verify A/V alignment across buffer restarts and longer streams. Measure capture and render latency under streaming load. | [Eklipse live Twitch workflow][ek-live] · [OpenShorts OBS workflow](native-clipping-feature-plan.md#mark-a-live-replay-in-obs) |
| 18. Creator live markers | The OpenShorts hotkey and the offline English voice command “OpenShorts, save replay” save an OBS replay for review. Voice markers require explicit microphone arming in Live Replays. | **Measure.** The detector accepted three of four synthesized voices with zero marks in one hour of recorded Twitch audio. Measure recall and false marks per hour with real microphones, accents and competing audio. | [Eklipse voice commands][ek-voice] · [OpenShorts voice markers](native-clipping-feature-plan.md#arm-an-offline-voice-marker) |
| 19. Automatic live trigger and review | An authorized live Twitch chat can trigger a replay from distinct viewer reactions. The GTA VI profile also detects defeat screens and game-audio-confirmed pursuit impacts while OBS is running. Live Replays shows the reason and supports review, dismissal and restoration. | **Extend and measure.** Test different channels, gameplay layouts and audio mixes for missed moments, false marks, alignment and duplicates. Add game profiles after validating their cues. | [Eklipse live event preferences and approval][ek-live] · [OpenShorts live gameplay](native-clipping-feature-plan.md#mark-gta-vi-events-during-obs-capture) |
| 20. Time to first candidate | Staged discovery can use source captions for review and copy browser-compatible video and audio into preview MP4s. First playable preview took 59s on the matched 13-minute YouTube run with retained audio. | **Measure.** Repeat with a fresh input cache and record source transfer, review and queue times on long YouTube and Twitch recordings. | [Preview benchmark](long-vod-benchmark.md#story-selection-and-faster-previews) · [StreamLadder ClipGPT workflow][sl-clip] |
| 21. Time to first finished clip | The first playable VOD preview can be approved for export while discovery continues. A repaired gameplay export completed its framing, effects and captions at 1080p60 in about two minutes from a saved range. The six-hour YouTube baseline reached a verified export in 8m 23s from worker start. | **Measure.** Track first and final export times, queue delay, transferred bytes and provider wait across CPU and GPU hosts. Include idle and busy queues. | [OpenShorts gameplay export benchmark](long-vod-benchmark.md#stable-gameplay-effects-export) · [Vizard asynchronous result retrieval][vz-api] |
| 22. Restart, failure recovery and duplicate work | Download progress, reconnecting status polls, partial HLS continuation, and focused ASR checkpoints are implemented. | **Extend.** Resume every long stage at its saved checkpoint, and surface paused, limited, failed and recovered stages in normal project history. Test terminating a worker midway through ingest, shortlist, and render. | [OpenShorts job recovery][os-jobs] · [OpenShorts prior test evidence][os-benchmark] |
| 23. Provider failures and predictable speed | The judge has a fallback model and the cloud queue has dispatch controls. | **Extend.** Track stage p50/p95, retry budgets, provider timeouts, cancellation, and GPU contention. Make degraded evidence and manual-review results visible to the creator. | [OpenShorts judge][os-judge] · [OpenShorts jobs][os-jobs] · [Vizard API limits][vz-rate] |

## 4. Reframing and delivered media quality

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 24. Consistent 1080p60 | Captioned Twitch exports held 60 fps at 1080p and 720p. Uploads and the editing renderer held 59.94 fps. Approval and selected exports check for cadence loss. | **Measure across sources.** Use independent sources and compare frame cadence, color and audio sync through batch and finishing workflows. | [Eklipse export][ek-export] · [StreamLadder export][sl-plans] · [OpenShorts measurements](native-clipping-feature-plan.md#source-aware-export-resolution) |
| 25. Selectable high-resolution presets | The local Clip Generator offers Source size, 720p, 1080p, 1440p and 4K for portrait, square and landscape. Link selection can request a larger rendition. The app validates the output canvas and reports when the source needed enlargement. | **Measure.** Benchmark long 4K clips on additional hardware and verify published delivery and HDR handling. | [StreamLadder 4K60][sl-plans] · [OpusClip 4K workflows][opus-plans] · [Vizard quality controls][vz-quality] · [OpenShorts measurements](native-clipping-feature-plan.md#1440p-and-4k-export) |
| 26. Automatic reframing under pressure | Active speakers, two-person stacks, screencast layouts, dynamic crop and manual per-scene overrides are already available. | **Measure and extend.** Compare crop stability on fast pans, occlusions, speaker switches, picture-in-picture, and overlapping faces. Add confidence-based fallback with easy per-scene corrections. | [OpusClip framing features][opus-plans] · [OpenShorts framing][os-layouts] |
| 27. Game layout, facecam, HUD, and cutout cameras | Gameplay priority and streamer stack support common layouts. The reusable game preset can cover the selected camera region in the gameplay panel and reserve margins for the HUD. | **Measure and extend.** Test animated overlays, cutout cameras, HUD legibility, and automated recovery when the webcam moves during a cut. | [Eklipse gaming editor][ek-edit] · [StreamLadder facecam][sl-facecam] · [OpenShorts framing][os-layouts] |
| 28. Sports and general object tracking | Sports framing supports installed ball and athlete detection with safe fallbacks. General moving-object scenarios have fewer dedicated controls. | **Measure and extend.** Benchmark ball, paired athlete, moving object and pet footage. Make subject pinning, loss-of-track handling and wide fallback predictable. | [OpusClip moving-object tracking][opus-plans] · [OpenShorts sports framing][os-sports] |
| 29. Reusable multi-panel layout | The local editor saves named game and two-speaker layouts with independent regions, panel heights, padding and background. Source-relative settings carry between projects. | **Extend.** Add layout choices at clip creation, more compositions, and scene-level changes within a reusable layout. | [StreamLadder custom layouts][sl-layout] · [OpenShorts layouts](native-clipping-feature-plan.md#reusable-game-and-podcast-layouts) |
| 30. Audio, color, subtitles, and platform delivery checks | The validator checks aspect, rotation, alignment, black frames and approved FPS. The two-panel editor shares its portrait guide with the export and previews the caption position. | **Extend and measure.** Add platform-specific coverage checks, audio clipping and loudness checks, and SDR/HDR handling. Verify caption size and placement on published devices. | [StreamLadder output quality guide][sl-quality] · [Vizard output quality][vz-quality] · [OpenShorts export validation][os-quality] |
| 31. Optional enhancement of poor footage | OpenShorts has grading and render controls. An explicit restore/upscale workflow with a comparison preview is the gap. | **Build later.** Add an optional enhancement pass with before/after preview and visible processing cost. Rank clean source preservation ahead of enhancement in the default workflow. | [Vizard AI Enhance][vz-quality] |

## 5. Editing, captions, and creative polish

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 32. Complete auto-edit recipes | Local Clip Generator has versioned recipes for clip selection, framing, export and gameplay edits. Starter recipes cover gameplay, podcasts and screen recordings. Brand kits save captions, opening titles, intros, end cards, and video looks. | **Extend.** Add editable cleanup, contextual B-roll, and finish operations to presets. Verify application to existing projects and save project overrides. | [OpusClip recipes][opus-edit] · [Eklipse AI Edit][ek-edit] · [Vizard AI Edit][vz-edit] · [OpenShorts recipes and brand kits](native-clipping-feature-plan.md#versioned-clip-recipes-and-brand-kits) |
| 33. Contextual B-roll and graphics | The local editor matches imported video descriptions or filenames to timed speech and suggests short cutaways. It also suggests animated scores, countdowns, stats, and milestones from timed English speech. Creators can compare playback, adjust placement and timing, apply an edit, and restore the previous export. Stock attribution remains visible when supplied. | **Extend and measure.** Test suggestion quality on independent recordings. Add video-based scene matching, more graphic types and languages, and an explicit opt-in for generated assets. | [OpusClip auto-edit and graphics][opus-edit] · [Vizard AI Edit][vz-edit] · [OpenShorts contextual B-roll](native-clipping-feature-plan.md#contextual-b-roll) · [OpenShorts contextual graphics](native-clipping-feature-plan.md#contextual-graphics) |
| 34. Speech cleanup and filler workflow | The local clip editor checks real audio for quiet pauses and offers individual English filler suggestions. Preview plays the selected cuts before rendering, and saved cleanup can restore the previous export. Music mixing and ducking are also available. | **Extend and measure.** Add previewable speech leveling and noise reduction. Measure pause and filler suggestions on independent recordings with cross-talk, different languages and quiet gameplay. | [OpusClip AI Producer editing skills][opus-producer] · [StreamLadder silence removal][sl-edit] · [OpenShorts speech cleanup](native-clipping-feature-plan.md#reversible-speech-cleanup) |
| 35. Caption authoring and consistency | Creators can split and merge caption lines, review saved spelling corrections, and assign named speaker colors. A local scan suggests assignments on steady two-person shots. Captions carry through video and SRT export, with style, visibility and position controls in the video editor. | **Extend and measure.** Add a custom-font workflow and evaluate speaker recognition for off-screen voices and changing camera angles. Compare word errors and timing on game audio, accents and cross-talk. | [OpusClip caption options][opus-plans] · [Vizard subtitle lines][vz-lines] · [StreamLadder captions][sl-edit] · [OpenShorts line editing](native-clipping-feature-plan.md#caption-line-editing) · [OpenShorts vocabulary](native-clipping-feature-plan.md#reusable-caption-vocabulary) · [OpenShorts speaker colors](native-clipping-feature-plan.md#speaker-colors) |
| 36. Localization and clean language | Caption translation and a provider-backed dubbing path exist. | **Extend.** Add a multi-language variant job with reviewer previews, named voices, translated titles/captions, and per-word bleep or mute controls. Keep source and export audio tracks explicit. | [OpusClip dubbing and censoring][opus-plans] · [StreamLadder auto-censor][sl-edit] · [OpenShorts translation routes][os-app] |
| 37. Streamer assets and brand overlays | Versioned brand kits save an opening title design, a bundled intro and an end card with optional reusable local artwork. Individual clips can also use cue sounds, music, and stock or uploaded media. | **Extend.** Add reusable logos, lower thirds, watermarks, animated stickers, social callouts and emotes, with layer ordering and safe positioning. Keep optional catalogs rights-aware. | [StreamLadder editor assets][sl-edit] · [Eklipse gaming effects][ek-edit] · [OpenShorts media and artwork][os-local] |
| 38. Cross-project montage | History can combine two to twelve saved clips across recordings, with reorderable cuts, range previews, hard cuts or dips, and matched volume. The local 720p or 1080p MP4 uses a vertical or landscape canvas and embeds chapters. A source credit file records projects, saved dates and cut times. | **Extend and measure.** Evaluate real gameplay and podcast montages, higher-resolution exports, transition choices, and publishing from the finished reel. | [StreamLadder Montage Maker][sl-montage] · [OpenShorts montages](native-clipping-feature-plan.md#multi-project-montages) |
| 39. Edit by brief and revise in place | REST, CLI, MCP, and different edit endpoints already exist. The ordinary clipping workflow lacks a single reversible brief-to-edit experience. | **Extend.** Turn a brief into a previewable edit plan using existing operations, allow focused revisions, save an edit revision, and retain one-click undo. | [OpusClip AI Producer][opus-producer] · [Vizard Agent][vz-agent] · [OpenShorts agent access][os-agent] |
| 40. Professional timeline handoff | An internal edit-decision endpoint already represents the OpenShorts timeline. | **Extend.** Export linked media and an interoperable timeline for Premiere and DaVinci, with source timecode, cuts, audio tracks and captions. Test actual import into both editors. | [OpusClip timeline handoff][opus-plans] · [OpenShorts internal EDL route][os-app] |

## 6. Review, publishing, collaboration, and platform access

| Difference | OpenShorts today | Build or measure | Reference |
| --- | --- | --- | --- |
| 41. Team roles and shared review | Projects and owner-controlled local administration exist. That deployment boundary is separate from creator/editor/reviewer roles. | **Build.** Add role-scoped workspaces, invitations, review links, comments at timestamps, and approval history. Test that an editor cannot publish or access unrelated media without permission. | [OpusClip teams][opus-team] · [StreamLadder editor roles][sl-team] · [Vizard collaboration][vz-team] · [OpenShorts local boundaries][os-local] |
| 42. Shared brand and project organization | History, project retention, saved caption and hook styles, and local templates already exist. | **Extend.** Add folders, tags, named brand kits, versioned project presets, and bulk actions across selected clips. Keep ownership and retention visible. | [Vizard workspace storage][vz-storage] · [OpusClip brand options][opus-plans] · [OpenShorts project workflows][os-local] |
| 43. Calendar and edits to scheduled posts | The calendar can list, reschedule and cancel jobs. Scheduling submits an existing rendition to the provider. | **Extend.** Update queued copy and media with explicit provider state. Add recurring slots, per-platform variants, conflict handling and safe retries when a response is ambiguous. | [Eklipse scheduled edits][ek-schedule] · [OpusClip calendar][opus-calendar] · [Vizard automation][vz-schedule] · [OpenShorts publishing routes][os-app] |
| 44. Automation depth and hosted parity | Self-host can watch configured YouTube, Twitch and Kick channels and gate publishing by score. The hosted edition has separate scope and quotas. | **Extend.** Bring multiple sources, editable routing and score policies into one managed workflow. Add a live review-to-publish path with per-channel controls and clear delivery state. | [Eklipse Content Agent][ek-agent] · [Vizard auto scheduling][vz-schedule] · [OpenShorts automation][os-autopilot] |
| 45. Post feedback and learning | Provider analytics and feedback learning already exist. Access and available metrics depend on the connected publisher. | **Extend and measure.** Link output versions and edits to post outcomes, retain the creator’s selections and dismissals, and show retention and reach by clip style when the platform exposes the data. Compare against the channel’s baseline. | [OpusClip team analytics][opus-team] · [OpenShorts learning][os-learning] |
| 46. Mobile finishing and export | OpenShorts has a responsive web interface. A dedicated phone workflow needs product and device testing. | **Extend.** Optimize preview, trim, caption fix, approve and share on mobile first. Add native share-sheet and saved-draft support if those actions cannot be delivered reliably in the browser. | [Eklipse mobile editor][ek-mobile] · [StreamLadder mobile app][sl-mobile] |
| 47. API and agent parity | REST, MCP, CLI, and webhooks are in place. Existing internal operations already cover processing, recut and publish. | **Extend.** Expose moment search, transcript/source evidence, edit plans, timeline export, and project collections consistently through documented interfaces. Cover callbacks, cancellation and idempotent retries. | [OpusClip MCP][opus-mcp] · [Vizard result webhooks][vz-api] · [OpenShorts agent access][os-agent] |
| 48. Plan and provider visibility | Local hardware and account limits differ from hosted entitlements. Publishing requires connected provider accounts. | **Extend.** Show expected usage, queue and retention limits, connected-source coverage, unavailable actions, and costs before starting. Preserve a recoverable draft if a paid or provider-only stage cannot run. | [OpusClip plans][opus-plans] · [StreamLadder plans][sl-plans] · [Vizard plans][vz-plans] · [OpenShorts billing][os-billing] |
| 49. Creator programs and optional applications | OpenShorts can run owner-funded campaigns and has separate generation and YouTube Studio tools. | **Later product decision.** A public reward network, dedicated emote maker, licensed catalogs and extensive native apps are broader product investments. Review them after core clip quality and time to first result are measured. | [Eklipse Content Agent][ek-agent] · [StreamLadder tool catalog][sl-overview] · [OpenShorts creator workflows][os-local] |

## OpusClip trial review and first OpenShorts update

The supplied trial screenshots show a 13:23 input, a precise source range, an optional prompt for desired moments, editable recipes and brand kits, and a single Create action beside the summary. In the results, search, rank, preview, edit and download are accessible from the same view. That sequence makes it easy to describe the job, see the output at portrait size and act on the best candidates.

| Supplied OpusClip export | Duration | Video | Audio |
| --- | ---: | --- | --- |
| Biscuit the Unstoppable Dog Has Game-Ending God Mode? | 60.00 s | 1080×1920, 60 fps, H.264, 10.43 Mb/s | AAC stereo, 48 kHz, 283 kb/s |
| Chasing the Fastest Dog in Town—Can We Catch Him? | 28.78 s | 1080×1920, 60 fps, H.264, 10.52 Mb/s | AAC stereo, 48 kHz, 288 kb/s |

Both clips keep the facecam in roughly the top third, gameplay below and the opening headline near the seam. Captions stay legible against the gameplay. The shorter chase builds and pays off quickly. The longer clip spends more time on traversal, even though it is ranked higher in the trial. Treat those ranks as editorial suggestions. The source has a 4K badge in the screenshots and the downloaded files measured 1080p60.

| Gap | First OpenShorts update | Remaining |
| --- | --- | --- |
| 7–8, 11 and 16. Search and guide discovery | Describe an event before processing. Search the saved transcript and candidate descriptions in review, preview the result, and add it to the render shortlist. For staged discovery, coverage is limited to saved transcript windows and candidate descriptions. | Semantic search and visual search across the entire retained source after processing. |
| 9. Visual events | Turn on **Look for on-screen action** to use Gemini to find on-screen events even when there is dialogue. The vision pass uses 360p video at one frame per second, with a maximum of eight 40-minute stretches by default. Longer recordings get sampled across their duration. Existing captions continue to use the transcript. | Early visual cues for multi-hour recordings, along with independent measurements of which events the model misses. |
| 24, 26–27 and 30. Framing and export | **Preserve more detail** reduces compression on FFmpeg clip exports. It is a per-job choice and is kept when approved candidates are rendered. | Match the split and crop throughout difficult gameplay, strengthen preview/export consistency across editors and measure on the same original footage. |

On a three-second sample from each supplied file, the standard and higher-detail CPU encodes both kept 1080×1920, 60 fps and all 180 frames. Similarity to those files improved from 0.99303 to 0.99408 on Biscuit and from 0.99352 to 0.99442 on Chasing using SSIM. The video-only files were 24% and 21% larger, respectively.

The supplied files are finished exports. A comparison of discovery speed, ranking, crop accuracy or best-moment coverage needs the same uncut source run through both products.

## First playable preview

With audio-first review, the dashboard offers **Play early preview** as soon as one checked candidate has playable footage. The full ranking still uses every usable candidate. The first preview stays playable if the ranking finishes while it is open or if discovery is paused. Transcript-first staged review prepares up to two ranges at once, and a failed range no longer blocks the rest. The finished review reports first-preview and total discovery times.

In a local test with three hours of generated footage, four fixed candidate ranges and an artificial 2.5-second delay on the first range, the serial baseline exposed its first preview at 3.79 s. The new path exposed one at 0.31 s and completed the shortlist at 2.87 s. Both runs kept the same four candidates. FFmpeg fetched, encoded and decoded real local media in this test. Import, transcription and AI selection were stubbed. These timings exercise preview scheduling and do not measure upload-to-preview speed on a real VOD.

## Build order

1. **Measure the starting point.** Use the same source files, clip count, length band, and output target across products. Instrument OpenShorts so each run records time spent importing, scanning, judging, previewing, and exporting.
2. **Build one source timeline for search and detection.** Add exact transcript search, then natural-language retrieval and early visual cues. Persist evidence with timestamps so review, prompts, ranking and APIs reuse it.
3. **Ship a faster long-video review loop.** Produce playable early candidates, preserve full-source coverage, keep finished work on interruptions, and make the first approved export independently available.
4. **Build live Twitch and game-aware discovery.** Start with reliable manual timestamps and a draft queue. Add chat and one validated game profile, then widen supported games and platforms after measuring misses and false alarms.
5. **Make delivery quality consistent, then expand presets.** Verify 1080p60 across editing paths, improve difficult reframing and audio, then expose 1440p/4K once preview and export agree.
6. **Improve finish and distribution.** Recipes, contextual edits and multi-project montages are available locally. The remaining work covers scheduling, team review, larger connectors, mobile finishing and professional handoff.

## How to judge quality and parity

Use matched footage with human-marked moments across a podcast or interview, a silent or low-dialogue source, an FPS stream, a non-FPS stream, a screencast, and sports footage. Include multi-hour runs, empty or noisy chat, weak audio, and highlights near the end. Record plan, source rights, hardware, provider, queue delay, and test date for each result.

| What to measure | How to compare |
| --- | --- |
| Best moments found | Independent reviewers mark events, setup and payoff. Measure how many of the human-picked moments appear in the top five and ten, how many high-ranked clips are false positives, and how often the same event is repeated. |
| Prompt and keyword search | Use known quotes, actions and topics, including spoken and visual queries. Measure correct first match, correct results in the top three, timestamp error and whether a user can preview a match quickly. |
| Live quality | Measure event-to-draft p50/p95, missed creator markers, false triggers per hour, pre/post-roll coverage and reconnect recovery. Keep game and format results visible separately. |
| Speed and reliability | Measure submission-to-first-preview, submission-to-first-approved export, full completion time, CPU/GPU load, bytes transferred and provider cost. Retest with cold caches, then warm caches and an interruption mid-job. |
| Framing and fidelity | Inspect the delivered files for FPS, dimensions, A/V sync, motion consistency, caption word/timing errors, foreground crop, HUD readability and visual quality at matched output settings. |
| Finished editorial quality | Blind-rate hook, context, payoff, unwanted edits and whether the clip is ready to post. Confirm the creator can correct crops, captions and cuts without redoing the source analysis. |
| Real-world audience response | For rights-cleared clips and authorized publishing, compare comparable placements using early hold, completion, retention and post outcomes. Treat the ranking score as a candidate signal and the channel’s results as the outcome. |

The real Twitch test establishes that one OpenShorts range and portrait render worked at the reported settings. The live YouTube test establishes that replay metadata reached the picker. Results across the four rivals still need the matched tests above. [Installed test evidence][os-benchmark]

[opus-search]: https://www.opus.pro/clipanything
[opus-edit]: https://www.opus.pro/blog/opusclip-4-0
[opus-plans]: https://www.opus.pro/pricing
[opus-producer]: https://producer.opus.pro/docs/getting-started
[opus-api]: https://www.opus.pro/api
[opus-score]: https://www.opus.pro/blog/video-clipping-techniques
[opus-team]: https://www.opus.pro/team-workspace
[opus-calendar]: https://www.opus.pro/calendar
[opus-mcp]: https://www.opus.pro/mcp
[ek-detect]: https://eklipse.gg/help/how-does-eklipse-ai-choose-highlights/
[ek-voice]: https://eklipse.gg/features/voice-command/
[ek-live]: https://eklipse.gg/live-clipping/
[ek-export]: https://eklipse.gg/help/is-downloading-a-premium-feature/
[ek-quality]: https://eklipse.gg/features/quality-max/
[ek-start]: https://eklipse.gg/help/getting-started-with-eklipse/
[ek-how]: https://eklipse.gg/help/how-does-eklipse-automatically-create-clips/
[ek-edit]: https://eklipse.gg/features/ai-edit/
[ek-schedule]: https://eklipse.gg/help/can-i-edit-captions-hashtags-or-scheduled-time/
[ek-agent]: https://eklipse.gg/features/content-agent/
[ek-mobile]: https://eklipse.gg/mobile-app/
[sl-search]: https://www.streamladder.com/clipgpt
[sl-clip]: https://www.streamladder.com/clipgpt/ai-clipping
[sl-transcript]: https://www.streamladder.com/clipgpt/transcript-search
[sl-edit]: https://www.streamladder.com/clip-editor
[sl-montage]: https://www.streamladder.com/montage-maker
[sl-plans]: https://www.streamladder.com/pricing
[sl-overview]: https://www.streamladder.com/compare
[sl-import]: https://www.streamladder.com/clipgpt/import-from-twitch
[sl-private]: https://guides.streamladder.com/en/articles/25-how-to-turn-off-subscriber-only-twitch-vods-for-clipgpt
[sl-score]: https://www.streamladder.com/clipgpt/virality-score
[sl-facecam]: https://www.streamladder.com/clipgpt/facecam-detection
[sl-layout]: https://www.streamladder.com/clip-editor/custom-layouts
[sl-quality]: https://guides.streamladder.com/en/articles/6-how-to-make-sure-you-get-the-highest-video-quality
[sl-team]: https://www.streamladder.com/workspaces
[sl-mobile]: https://www.streamladder.com/mobile-app
[vz-search]: https://help.vizard.ai/en/articles/9905409-what-is-spark-1-0
[vz-editor]: https://help.vizard.ai/en/collections/8474224-editor
[vz-edit]: https://help.vizard.ai/en/articles/16658532-what-is-ai-edit
[vz-team]: https://help.vizard.ai/en/collections/9976719-workspace-collaboration
[vz-api]: https://docs.vizard.ai/docs/retrieve-video-clips
[vz-quality]: https://help.vizard.ai/en/articles/16317508-how-to-enhance-video-quality-with-ai-enhance
[vz-upload]: https://help.vizard.ai/en/articles/8768841-why-does-my-local-file-fail-to-upload
[vz-languages]: https://help.vizard.ai/en/articles/8767561-what-languages-are-supported
[vz-extend]: https://help.vizard.ai/en/articles/8984381-how-to-extend-and-add-more-content-to-ai-generated-clips
[vz-prefs]: https://help.vizard.ai/en/articles/9188600-what-are-clip-preferences
[vz-rate]: https://docs.vizard.ai/docs/rate-limit
[vz-lines]: https://help.vizard.ai/en/articles/15587012-how-to-manage-subtitle-lines-merge-split-and-add
[vz-agent]: https://agent.vizard.ai/
[vz-storage]: https://help.vizard.ai/en/articles/15966025-how-to-manage-storage-in-the-vizard-workspace
[vz-schedule]: https://help.vizard.ai/en/articles/10848181-auto-schedule-post-ai-clips
[vz-plans]: https://vizard.ai/pricing
[os-readme]: ../README.md#key-features
[os-benchmark]: openshorts-vs-ssemble.md#core-clipping-update-on-december-2-2026
[os-local]: self-hosted-creator-workflows.md
[os-app]: ../app.py
[os-selection]: architecture/clip-selection.md
[os-layouts]: architecture/layouts-and-reframing.md
[os-discovery]: architecture/livestream-discovery.md
[os-judge]: ../hype_judge.py
[os-cache]: ../source_cache.py
[os-review]: ../dashboard/src/components/CandidateReview.jsx
[os-chat]: ../chat_recorder.py
[os-hype]: architecture/hype-engine.md
[os-jobs]: architecture/jobs-and-deploys.md
[os-quality]: ../export_quality.py
[os-sports]: ../sports_framing.py
[os-pro]: architecture/pro-mode.md
[os-caption]: ../dashboard/src/components/CaptionCueControls.jsx
[os-agent]: architecture/agent-access.md
[os-autopilot]: architecture/autopilot.md
[os-learning]: ../learning.py
[os-billing]: architecture/billing-and-account.md
