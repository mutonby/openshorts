# OpenShorts native clipping feature plan

Reviewed December 2, 2026. Camoufox opened 37 public product, demo, pricing and help pages across OpusClip, Eklipse, StreamLadder, Vizard and Ssemble. For each tool, the review followed the same route from import to discovery, editing, and delivery. Public screens were inspected, and help pages were used to check steps that require an account. The supplied OpusClip trial screenshots and two downloads are the only vendor exports inspected directly. Vendor processing speed, highlight quality, paid dashboards and account-specific limits still need matched tests.

Here, **native** means the feature runs through OpenShorts' own UI, job and project storage, and media pipeline. A camera, source platform, social account, or model can be supplied through a supported connection. The features below can be built without a competitor's editor or clipping API. The earlier maps retain the complete broader inventories, including publishing and creator workflows. [49-gap comparison](clipping-competitive-gap-map.md) · [Ssemble function inventory](ssemble-reference.md)

## 1. OpusClip

| Workflow step | What the public demo, documentation or supplied trial showed | What to build in OpenShorts |
| --- | --- | --- |
| 1. Import and configure | URL and upload, source preview and range, speech/language controls, desired-moment prompt, caption preview, recipe, brand kit and job summary. | Build a single preflight summary for coverage, date, language, range, available signals and export target. Save processing choices as recipes and artwork/style choices as brand kits. |
| 2. Find and recover moments | Public ClipAnything examples cover actions, scenes, people and spoken topics. The supplied result screen puts moment search alongside ranked, playable clips. | Keep OpenShorts' prompt and exact search. Add cached re-query, fuzzy and semantic speech retrieval, then timestamped visual evidence for action searches. Show what data and source range each search covered. |
| 3. Review and edit | Rank, preview, filter, selected-clip actions, hook titles near the focal area, animated captions, B-roll, motion graphics, edit recipes and a brief-driven AI Producer. Trial settings show speech cleanup, audio/SFX, visual effects, dubbing and translation. | Make a native preview/edit/export sequence. Prioritize readable hook placement, caption safe areas, and reversible cleanup. Add opt-in B-roll and graphics suggestions with editable timing, then recipe-driven finish operations and a previewable edit brief. |
| 4. Export and reuse | Both supplied exports were 1080×1920 at 60 fps with a stable facecam/gameplay split. Public plans list team/brand features and Premiere/DaVinci handoff. | Match the portrait result on the same original footage, including motion and HUD. Add genuinely source-aware resolution choices after validation. Put team approvals and interoperable editor timelines behind core quality work. |

[OpusClip public demo](https://www.opus.pro/clipanything) · [Editing and recipes](https://www.opus.pro/blog/opusclip-4-0) · [AI Producer](https://producer.opus.pro/docs/getting-started) · [Plans](https://www.opus.pro/pricing) · [Trial export measurements](clipping-competitive-gap-map.md#opusclip-trial-review-and-first-openshorts-update)

## 2. Eklipse

| Workflow step | Public evidence | What to build in OpenShorts |
| --- | --- | --- |
| 1. Connect or import | Connected channels can surface completed broadcasts. The guide also shows manually fetching eligible recent VODs, asking for clips and finding them in the library. | Add a recent-broadcast picker backed by authorized Twitch, YouTube and Kick connections. Show per-recording chat, seek and quality availability before submission. |
| 2. Detect VOD moments | The public guide describes gameplay events, audio reactions and chat. Content Agent claims a game/type-aware ranking with a reason for its selection. | Extend existing hype logic with timestamped score, kill-feed and HUD cues for one game first. Distinguish chat, voice, game evidence and model judgment. Make every saved signal actionable. |
| 3. Mark or capture live | Public pages describe specific spoken clip markers, selected event types for supported live Twitch games, vertical conversion and optional approval. | Start with a local hotkey and authorized OBS replay buffer, save pre-roll/post-roll and deduplicate markers. Add creator-mic voice markers and real-time chat triggers after measuring false activations. |
| 4. Finish and deliver | The editor documents animated captions, effects, gameplay-aware framing, manual trims, and 1080p60 or 2K depending on the workflow. Content Agent adds a mobile approval flow and posting. | Improve native framing around HUD, action and facecam. Add reusable game layouts and approve/export from mobile-sized review. Keep higher resolutions subject to source quality and render validation. |

[First clip guide](https://eklipse.gg/help/make-your-first-clip-eklipse/) · [Detection guide](https://eklipse.gg/help/how-does-eklipse-automatically-create-clips/) · [Live clipping](https://eklipse.gg/live-clipping/) · [Voice marks](https://eklipse.gg/features/voice-command/) · [Gaming editor](https://eklipse.gg/features/ai-edit/) · [Approval workflow](https://eklipse.gg/features/content-agent/)

## 3. StreamLadder

| Workflow step | Public evidence | What to build in OpenShorts |
| --- | --- | --- |
| 1. Import | ClipGPT promotes importing Twitch VODs or clips and mentions Kick, YouTube and uploads. A separate clip editor starts from an existing short. | Keep a distinct path for an existing clip. Add recent streams and an input-aware choice between long-source discovery and immediate editing. |
| 2. Find a missed moment | Public walkthrough shows a full transcript with searchable words mapped to source time, search by description and creating a clip from a match. It also documents transcript download. | OpenShorts supports exact search over available transcript coverage. The first implementation below makes saved timeline markers actionable too. Next add full-source indexing, clipped transcript selections, source SRT/text and semantic retrieval. |
| 3. Compose the picture | The editor shows independent crops, position and sizes for gameplay and facecam, including stacked, side-by-side and picture-in-picture layouts. It advertises saving layouts, captions, censoring, silence removal and overlays. | Save portable panel geometry and output safe areas, preview them on a second source, and reuse existing caption and asset controls. Add per-word silence/censor decisions with undo. |
| 4. Export and assemble | The plan matrix lists 1080p60 and up to 4K60. Montage Maker combines clips from different dates and platforms with mixed-aspect handling and optional YouTube upload. | Establish 1080p60 parity across native finishing paths first. Build a cross-project montage from existing clips with ordered cuts, consistent audio and aspect handling. Add a 4K preset when supported end to end. |

[ClipGPT walkthrough](https://www.streamladder.com/clipgpt) · [Transcript-to-clip](https://www.streamladder.com/clipgpt/transcript-search) · [Twitch import](https://www.streamladder.com/clipgpt/import-from-twitch) · [Custom layouts](https://www.streamladder.com/clip-editor/custom-layouts) · [Clip Editor](https://www.streamladder.com/clip-editor) · [Montage](https://www.streamladder.com/montage-maker) · [Plan matrix](https://www.streamladder.com/pricing)

## 4. Vizard

| Workflow step | Public evidence | What to build in OpenShorts |
| --- | --- | --- |
| 1. Import and query | Public upload and URL entry. Spark describes audio and picture analysis and changing the prompt after initial results from the same project. | Keep one source-level evidence index. Re-query and re-rank without an extra download or a repeated transcript. Expose coverage and results from the new query. |
| 2. Recover or edit a clip | The original editor can turn a selected transcript passage into a clip. Its guide shows restoring removed text or extending a result into surrounding material. Subtitle lines can be split, merged and added. | Select source transcript rows directly, include context, and preview or undo exact cut adjustments. Reuse the cue-to-clip pipeline for the underlying range. |
| 3. Finish | AI Edit can start from a source or an already generated clip with reframe, transcript and scene data. The help center documents output enhancement as a separate step. | Apply native editing recipes to existing project assets and retain editable steps. Keep improvement of source detail a separate optional export operation with a before/after preview. |
| 4. Deliver and collaborate | Public site describes teams. The help and API pages show auto-scheduling, polling for results, and completion webhooks. | Reuse OpenShorts' current publishing and webhook plumbing. Add editable pending posts, reusable workspace organization and approvals when there is a clear multi-user use case. |

[Vizard homepage](https://vizard.ai/) · [Spark](https://help.vizard.ai/en/articles/9905409-what-is-spark-1-0) · [Recover or extend clips](https://help.vizard.ai/en/articles/8984381-how-to-extend-and-add-more-content-to-ai-generated-clips) · [Subtitle editing](https://help.vizard.ai/en/articles/15587012-how-to-manage-subtitle-lines-merge-split-and-add) · [AI Edit](https://help.vizard.ai/en/articles/16658532-what-is-ai-edit) · [Enhance](https://help.vizard.ai/en/articles/16317508-how-to-enhance-video-quality-with-ai-enhance) · [Delivery API](https://docs.vizard.ai/docs/retrieve-video-clips)

## 5. Ssemble

| Workflow step | Public evidence | What to build in OpenShorts |
| --- | --- | --- |
| 1. Submit and configure | Link or upload, selected timeframe or whole source, default/game/sports modes and choices for captions, hook, music, logo and CTA. Vendor materials describe long-source handling in batches. | Bring the controls OpenShorts already has into simple named recipes and give long jobs visible per-range coverage, retry and progress. Show where selected source ranges begin and end. |
| 2. Rank and reframe | Results are ranked; Game Mode stacks gameplay and facecam, while other modes focus on the speaker or action. The results showcase shows posted examples. | Keep the native evidence trail and gameplay layouts. Add diverse result groups, label repeat incidents, and measure whether gameplay, camera and HUD stay visible in fast scenes. Use user-approved post metrics to validate rankings. |
| 3. Edit | Help documents adjustment of captions and crop, manual B-roll, bottom video, sound or motion edits, and effects. OpenShorts already has many of these building blocks. | Make corrective controls quicker to find. Prioritize per-scene focus, portable layout/brand presets, accurate captions and reversible edits. Use local assets and existing licensed connectors for media. |
| 4. Deliver and repeat | Public guides show a publishing calendar, batches, status, manual or automated posting options, and a separate creator rewards service. | Extend the existing local calendar to support editable pending copy and multi-day per-channel slots with provider reconciliation. Keep the campaign marketplace and reward network outside the core clipping milestones. |

[Ssemble homepage](https://www.ssemble.com/) · [Submission guide](https://help.ssemble.com/docs/make-clips/how-to-submit-your-video) · [Game Mode](https://help.ssemble.com/docs/getting-started/game-mode-split-screen-clips-for-gaming-streams) · [Editing](https://help.ssemble.com/docs/make-clips/advanced-editing-features) · [Automation settings](https://help.ssemble.com/docs/automations/choosing-the-right-clip-settings) · [Calendar](https://help.ssemble.com/docs/publish-clips/calendar) · [Long-stream workflow](https://www.ssemble.com/blog/best-ai-tool-to-clip-streamers-for-clipping-campaigns-2026)

## Build sequence and acceptance tests

| Order | Native work | Acceptance |
| --- | --- | --- |
| 1 · Implemented | Create a clip from a chat, streamer reaction, audio, viewer clip or replay marker in review. Use the source timestamp, derive bounds on the server, save the marker, and prepare a playable range for staged VODs. Leave five manual slots when the automatic shortlist fills all 15. | A marker in the final minute of a three-hour source clips to the correct boundary; repeat requests return the same draft; an unavailable marker fails clearly; the draft can be approved through the normal render queue. Twitch viewer clips can appear in staged review when the source exposes them. |
| 2 · Implemented | Edit either clip edge before approval, fill missing captions for a staged selection, and index the source transcript with coverage, keyword search, SRT and text downloads. A configured embedding model enables source-scoped search by meaning after full transcription. | Play and correct both clip edges, recover speech outside the first shortlist, and keep captions synchronized to the edited range. Re-query without a new ingest. |
| 3 · Faster VOD review and story cues implemented | Use timed source captions and publisher chapters alongside chat, replay, audio and picture cues. Copy compatible preview packets and keep the approved range on the source clock. GTA VI Twitch jobs can also search outside the initial shortlist. | Early export can start before full review. The matched gameplay run recovered both reference moments near the top of the shortlist. Measure false picks, duplicates, and latency across more recordings and different CPU and GPU loads. [Long-recording benchmark](long-vod-benchmark.md#story-selection-and-faster-previews) |
| 4 · OBS hotkey, voice, Twitch chat and GTA VI markers implemented | Use OBS Replay Buffer to save a clip from a hotkey, an armed creator microphone, a qualifying live Twitch chat burst, or a GTA VI pursuit impact or defeat screen. Live Replays opens the timed draft and supports dismissing and restoring automatic captures. | Verify the saved pre/post-roll, event-to-draft time and recovery after a restart. Measure misses, false marks per hour and overlapping triggers on independent live streams. |
| 5 · Export sizing and reusable layouts implemented | The local export presets reach 1440p and 4K. The two-panel editor saves gameplay and podcast layouts across projects, previews caption placement, and can fit both panels inside a portrait safe area. | Compare matched originals for A/V sync, frame rate, color, facecam duplication, caption overlap and HUD readability. Test the same preset on distinct inputs and verify platform delivery. |
| 6 · Versioned presets, reversible edits, caption authoring, and multi-project montages implemented | Clip Generator saves versioned processing and branding settings. The local clip editor previews speech cuts, transcript-matched B-roll and animated graphics with undo. The subtitle editor supports line editing, reusable corrections, and named speaker colors. History can combine finished clips from different projects and save the montage with chapters and source credits. | Verify that edited captions and audio stay synchronized, mixed-aspect montages keep the full picture, and render progress and finished exports survive reopening the app. Evaluate graphic suggestions and speaker assignments on independent recordings with varied content, framing and cross-talk. |
| 7 | Expand import libraries, editor handoff, mobile/team approvals, scheduled-post editing and provider integrations. | Use authorized provider accounts and validate mismatched permissions, retry and delivery state. Test a real editor import before claiming interchange support. |

## First implementation details

In candidate review, select a marker in **Stream timeline** and choose **Create clip from marker**. The candidate card shows its evidence type and timestamp, and the existing render approval stays explicit. A viewer clip keeps its recorded bounds when they fit the 5–45 second manual clip range. Other markers use a window of up to 30 seconds with room before and after the signal. Existing jobs can use the markers they already saved.

Installed in the local desktop app. The 201 focused backend tests and three dashboard tests passed. In a Camoufox smoke test of the installed app, a synthetic replay marker at 2:59:59 produced a playable review clip and submitted the usual render approval. Source-platform transport and the final render were supplied by test fixtures for this browser check.

[Candidate review UI](../dashboard/src/components/CandidateReview.jsx) · [Source bounds and viewer markers](../highlight_signals.py) · [API and approval regression tests](../tests/test_moment_search.py)

## Clip boundaries and source transcript

- **Apply boundaries** updates a candidate in place. Type a start and end in source seconds or use the source preview's playhead. A trim inside the current preview reuses it. An extension fetches only the revised staged range. The original bounds can be loaded again, and a failed fetch leaves the current playable range available.
- When captions are enabled, render approval fills missing speech ranges from retained discovery audio. Completed ranges and silence are recorded on the source clock, so approving the same range again reuses its transcript. If audio or speech recognition becomes unavailable, the job logs a caption gap and uses the saved words.
- **Transcribe full recording** queues the missing audio in checkpointed chunks and reopens the review when finished. Keyword and quoted-phrase search then use all transcribed speech. **Download SRT** and **Download text** use original source timestamps for the speech transcribed so far.
- **Search by meaning** appears with full coverage and an embedding model configured through `LLM_BASE_URL` and `LLM_EMBEDDING_MODEL`. It ranks speech passages from this project using model vectors saved with the source. The first search builds that index on the configured endpoint, and later queries reuse its source vectors.

On generated speech, CPU Whisper recovered a search hit at 22.60 seconds on the source clock. The first recovered caption appeared at 1.680 seconds in the edited ten-second clip. FFmpeg produced the captioned file with picture and sound. Transcribing the remaining silent ranges marked the source complete and kept the recovered words. [Whisper test model](https://huggingface.co/Systran/faster-whisper-tiny.en)

The installed build passed 218 focused backend tests and three dashboard tests. Camoufox verified source-relative controls, playback of the saved range, the transition from indexing back to review, download links and semantic-query submission. The browser verification and embedding ranking test used fixtures for the model endpoint.

[Candidate bounds UI](../dashboard/src/components/CandidateBoundsEditor.jsx) · [Coverage, downloads and timing tests](../tests/test_review_transcript.py)

## Long-recording baseline

The staged worker produced playable previews from three public recordings in 1m 25s, 3m 35s and 4m 11s on the local CPU. Verified exports used 1080×1920 with audio, including 60 fps for the Twitch range. The local picker missed six publisher chapter anchors across the two YouTube recordings. To close that gap, measure coverage on human-labeled gameplay and source audio with and without chat, then add visual and game-event cues for important moments with little speech. [Measured results and reproduction](long-vod-benchmark.md)

## Picture changes during staged ingest

OpenShorts reads a provider’s dense seek thumbnails in parallel with audio ingest. Significant picture changes that persist across frames can boost a coincident audio, chat or replay peak. A strong picture lead can also earn one review slot when those signals are quiet. A lead without a confirming model verdict stays in manual review and never replaces a supported result. The **Picture change** lane shows approximate source timestamps and can create normal review clips from selected markers.

The six-hour YouTube recording supplied 2,299 thumbnails in 1.56 MB. The Twitch example supplied one thumbnail about every 57 seconds, beyond the 15-second limit used to locate an event. The cue changed two of the top three results on the 57-minute review and one of the top three first-stage picks on the six-hour recording. Both configurations missed the same reference timestamps. The synthetic silent-event test recovered a late picture change, while a brief flash and a gap between thumbnail sheets produced no marker. Game-specific recognition still needs ground truth and a more precise video signal on Twitch. [Picture-scan measurements](long-vod-benchmark.md#picture-cue-follow-up) · [Thumbnail extraction in yt-dlp](https://github.com/yt-dlp/yt-dlp/blob/master/yt_dlp/extractor/twitch.py)

The installed desktop services were healthy and served the updated timeline. The staged marker-to-preview and approval workflow passed the API regression test with a picture change in the final minute. The focused discovery suite passed 109 tests, and the dashboard passed its production build and three JavaScript tests.

## Story cues and faster staged previews

Completed YouTube reviews can rank English setup-and-payoff cues from the selected audio language's original caption track. Publisher chapters can seed candidate windows even when cheers or voice spikes are weak. These cues join chat, replay activity, voice, and picture evidence. The local picker shows the reason on the candidate card. A configured video judge can assess the footage separately.

A sufficiently complete source caption track can handle discovery and search. Approval still recovers word timings over the approved range from saved audio for captions. Compatible H.264 and AAC ranges can go straight into playable MP4 previews. The player uses the range's original timestamps, and other formats use the existing preview encoder. [Benchmark and controls](long-vod-benchmark.md#story-selection-and-faster-previews)

## GTA VI pursuit highlights

For staged GTA VI jobs in the Gameplay or Streamer layout, OpenShorts checks up to ten prepared previews after the first playable preview is ready. It looks for the pursuit minimap and a localized bright impact, then checks for a matching audio onset or a lag-corrected burst from at least three distinct viewers. Repeated clip requests from one viewer count at most once every eight seconds. The **Gameplay** lane shows the resulting source timestamp and opens the same clip creation workflow as other markers.

The profile raised a manually identified helicopter crash at 1:13:43 from outside the top three to first on the 3h 10m Twitch recording. The app exported the recovered range at 1080×1920 and about 60 fps with audio. The benchmark compared the same retained media without a model judge or chat replay. Controlled replay tests covered lag and duplicate chatters. The next discovery work is to find events outside the audio shortlist and measure precision on additional gameplay recordings. [Gameplay benchmark](long-vod-benchmark.md#gta-vi-pursuit-follow-up)

The updated dashboard and API are installed locally. The gameplay marker passed the preview and render approval test. The final run passed 190 focused backend tests and three dashboard tests, and the dashboard production build succeeded.

## Gameplay events outside the shortlist

Eligible GTA VI Twitch jobs scan the retained audio and aligned chat for leads outside the prepared ranges. OpenShorts inspects up to five 12-second samples and looks back up to nine seconds before each cue. A candidate must show a pursuit impact or the game's defeat screen. The extra search can offer one new playable candidate, preserves model-supported results, and fills missing captions when the clip is approved. Each sample has an 8 MiB media cap, and the one additional preview has a 16 MiB cap. Set `HIGHLIGHT_GAMEPLAY_SCOUT=0` to skip the extra search.

On the 3h 10m test VOD, the search recovered the boat-pursuit defeat at 1:12:28 as the third result and kept the helicopter clip at rank two. Five inspections and one new preview transferred about 31 MB. The extra range search took 16.8 seconds after the initial checks, and the enabled run took longer to finish overall. The current GTA VI profile uses the supported HUD and English defeat text. Broader game coverage and matched speed measurements remain part of the plan. [Gameplay search benchmark](long-vod-benchmark.md#extra-gameplay-search)

The installed dashboard shows when extra ranges are being checked and how many clips they produced. The recovered candidate passed the normal approval and export checks with 1080×1920 video, 60 fps, audio and captions. The backend regression suite passed 196 tests, and the dashboard lint, tests and production build passed.

## Render a clip before discovery finishes

On a staged YouTube or Twitch job, select **Play early preview** and **Approve and render this clip**. The saved cut can start as soon as a render slot is free. It keeps the previewed source times and uses the pinned source format, saved transcript and project render settings. The original job continues to rank candidates, and the early clip appears alongside it for playback and download. The exported clip also has its own History entry.

A repeat approval points to the same export. Reloading the dashboard reconnects to its progress, and the finished file stays linked when the full review opens. A failed export can be retried while the parent is still in discovery or review. [Early approval regression tests](../tests/test_livestream_discovery.py) · [Timing and export checks](long-vod-benchmark.md#first-approved-export)

Staged discovery now prioritizes an eligible transcript window and starts its preview while the remaining windows are transcribed. The quick pass uses the same alert filter and clip judge, and final review reuses that result when it makes the shortlist. On the matched OpusClip reference recording, the updated worker published a playable preview with an export plan at 1m 58s, before focused transcription finished at 3m 16s. [Matched benchmark](long-vod-benchmark.md#matched-opusclip-reference-and-early-preview)

In the cached-transcript Twitch run, rendering began 71 seconds before full review. The 30-second, captioned 1080×1920 export at 60 fps was ready 2m 35s after approval. A fresh API process recovered the approved export and the parent review from disk. Camoufox verified early playback, approval, reload and download using the real media and controlled job statuses. The focused backend suite passed 135 tests, and the dashboard lint, three JavaScript tests and production build passed. [First export benchmark](long-vod-benchmark.md#first-approved-export)

The gameplay renderer now uses a fixed-size punch-in. If the zoom fails, it retries with steady framing and keeps the selected cut and the rest of the effects. A retained YouTube range produced a validated 32.1-second captioned export at 1080p60, with about two minutes in the local framing, effects and caption passes. [Gameplay effects benchmark](long-vod-benchmark.md#stable-gameplay-effects-export)

## Mark a live replay in OBS

Open **Live Replays** in the self-hosted dashboard and copy its replay folder into **Settings → Output → Recording Path** in OBS Studio 29 or later. Enable Replay Buffer and set its length to about 35 seconds for the default 20 seconds before the mark and 5 seconds after it. Download the script from Live Replays, load it under **Tools → Scripts**, and bind **OpenShorts: Mark replay** in OBS Hotkeys. Use distinct names for saved replays and start Replay Buffer before marking the stream. [OBS scripting guide](https://docs.obsproject.com/scripting) · [OBS recording settings](https://obsproject.com/kb/standard-recording-output-guide/)

The script delays saving until the post-roll has elapsed and writes the marker beside OBS’s saved replay. The inbox lists marked files, and **Review replay** opens the source-clock marker and an editable draft. The supported inputs are MKV, MP4, MOV, FLV and MPEG-TS. Drafts use the vertical Gameplay layout and render from the saved original, with captions on approval when the source contains speech. OpenShorts keeps its own copy, so the draft can reopen after the original moves or the app restarts.

Set `OPENSHORTS_OBS_REPLAY_DIR` to use a different inbox. On Docker installations, set OBS to the corresponding host-side directory mounted at that path. Leave enough replay buffer duration to cover both halves of the requested cut. If the running buffer has only part of the requested pre-roll, the review shows the amount available.

The isolated OBS 32.2.2 test saved one MKV for two quick hotkey presses. OBS wrote the marker in 3.625 seconds with a 3-second post-roll. OpenShorts copied the original and opened the draft in 0.60 seconds. The approved cut kept 7 seconds before and 3 seconds after the marker. The saved source clock differed from the visible test event by 0.008 seconds.

The CPU run produced a 10-second 1080×1920, 60 fps clip with audio and burned captions. Export took 3m 35s after approval, with the initial transcription accounting for about 2m 36s. The headless OBS instance used software graphics and reported rendering stalls. This test used a local replay buffer and synthetic scene. The completed clip reopened from disk, and repeated review requests kept the same project.

Camoufox opened the recorded replay through the installed dashboard, played the source, saved a trim, recovered the trim after reload and submitted render approval against the isolated API. Unique keys for the player, trim form and layout preview fixed duplicate trim controls when source playback started. The focused backend suite passed 151 tests. Dashboard lint, three JavaScript tests and the production build passed.

## Arm an offline voice marker

Load the updated OBS script from **Live Replays**, using **Reload Scripts** in OBS if you replaced the file it already loads. Start **Replay Buffer** in OBS. In OpenShorts on localhost or HTTPS, choose **Start voice markers**, grant microphone access and say **“OpenShorts, save replay”**. Keep Live Replays open while listening. Choose **Stop voice markers** or leave Live Replays to release the microphone. Only one tab can listen for a given replay folder, even if separate API processes receive the requests.

The English recognizer runs on the local OpenShorts server. Microphone samples stay in memory and are discarded after recognition. The app checks the completed phrase and suppresses repeat commands within eight seconds. It subtracts recognition delay from the remaining OBS post-roll and labels the saved replay **Voice marker**. Open that replay to review and approve the cut. [Vosk recognition grammar](https://github.com/alphacep/vosk-api/blob/master/python/example/test_words.py) · [OBS frontend recording API](https://docs.obsproject.com/reference-frontend-api#c.obs_frontend_get_current_record_output_path)

The desktop installation includes the model. For a separate installation, install `requirements-obs-voice.txt` in the backend environment or build the backend with `docker compose build --build-arg OBS_VOICE=1 backend`. Unpack `vosk-model-small-en-us-0.15` to `.obs-voice-model` inside the backend output directory or set `OPENSHORTS_OBS_VOICE_MODEL` to the extracted directory. The directory must contain `am/final.mdl`. [Vosk model download](https://alphacephei.com/vosk/models)

The detector accepted three of four synthesized voices saying the command. It accepted zero of 112 other utterances and emitted zero marks over one hour of recorded Twitch audio. Recognition took 0.81–0.93 seconds after the phrase ended for the three accepted voices. In Chromium with a simulated microphone and a running OBS 32.2.2 instance, three similar phrases followed by two valid commands produced one replay per run. With a three-second post-roll, OBS measured 3.00 and 3.15 seconds from the mark to its save request. OpenShorts opened the recording as a playable draft, blocked a second tab from arming, and reconnected after disarming. Test real microphones, accents and background audio across streams.

The focused backend suite passed 125 tests. Dashboard lint, three JavaScript tests and the production build passed.

## Mark live Twitch chat spikes

Reload the current OBS script, start the Twitch broadcast, and start OBS Replay Buffer. In **Live Replays**, enter a Twitch user access token for the broadcaster and choose **Start chat markers**. The token needs `user:read:chat`. If the Twitch CLI is configured, run `twitch token -u -s user:read:chat` and copy the user access token into Live Replays. For a self-hosted installation, `TWITCH_CHAT_USER_TOKEN` can supply the token to the server. Keep Live Replays open while armed. [Twitch CLI setup](https://dev.twitch.tv/docs/cli/token-command/) · [Read-only chat events](https://dev.twitch.tv/docs/eventsub/reference/chat#channel-chat-message)

**Chat delay** estimates the time between the event in OBS and viewers reacting. It defaults to eight seconds and supports zero to twenty seconds. Use a replay buffer long enough to retain that delay plus the configured pre-roll and the reaction window. A 50-second buffer covers the default 20 seconds of pre-roll with up to 20 seconds of delay and a short burst. Voice and the OBS hotkey can stay available while chat is armed.

OpenShorts observes 30 seconds of chat before arming the first mark. A normal reaction burst must exceed recent activity and include at least five distinct people reacting within three seconds. At least three distinct viewers explicitly requesting a clip can trigger against a quiet request baseline. Repeat messages from one account count once per window. The detector ignores stale messages, common bot accounts, commands, and messages mirrored from another broadcaster's shared chat. OBS suppresses nearby duplicates and chat captures have a 45-second cooldown. Saved replays keep the viewer count, typical activity and clip request count. The pasted token and chat text stay in memory during the session. Twitch access is validated when arming and during long sessions. An unexpected provider disconnect reconnects and recalibrates against fresh chat. [EventSub reconnect behavior](https://dev.twitch.tv/docs/eventsub/handling-websocket-events/) · [Twitch token validation](https://dev.twitch.tv/docs/authentication/validate-tokens/)

**Review replay** opens the timed cut and the same export approval as a hotkey or voice capture. **Dismiss** hides an unreviewed chat capture while preserving its OBS recording. **Undo** restores it to the inbox.

A one-hour simulated feed of 41,823 messages produced five marks for five labeled events and zero extra marks after tightening the burst check. Four anchors matched their labeled second and one landed two seconds early. The fixture included repeat spam, commands, delayed messages, giveaway text and changing chat volume. Compare precision and alignment on real broadcasts with different audience sizes and Twitch delays before tuning thresholds further.

Chromium drove the dashboard with a simulated Twitch provider and a real OBS 32.2.2 replay buffer. Repeated, stale and mirrored messages produced no capture. Three independent clip requests saved one replay in 1.21–2.46 seconds after chat arrived across two runs. The measured marker was 0.08 seconds from a visible event after applying an eight-second delay. The browser dismissed and restored the replay, opened it for playback, blocked a second chat listener, and connected the voice bridge while chat was armed. The approved ten-second cut exported in 1m 56s at 1080×1920 and 30 fps with audio and burned captions. The source fixture was recorded at 30 fps.

The local desktop update includes the dashboard, API and downloadable OBS script. The focused backend suite passed 142 tests. Dashboard lint, three JavaScript tests and the production build passed. Real Twitch authorization and live-audience precision remain to be measured.

## Mark GTA VI events during OBS capture

Load the updated OpenShorts script, start **Replay Buffer**, and enable the OBS server under **Tools → WebSocket Server Settings**. In **Live Replays → GTA VI gameplay markers**, enter the OBS port and password. Leave the game video source empty to use the current Program scene, or enter the exact name of the 16:9 gameplay source in OBS. Enter a game audio input from the Audio Mixer to detect pursuit impacts. Select **Start gameplay markers** and keep Live Replays open while armed. The desktop integration connects to OBS on the same computer. [OBS WebSocket settings](https://github.com/obsproject/obs-websocket#using-obs-websocket) · [OBS source frame API](https://github.com/obsproject/obs-websocket/blob/master/docs/generated/protocol.md#getsourcescreenshot)

The detector reads up to four lossless 384×216 samples per second. It looks for GTA VI's default pursuit minimap and a bright patch that persists inside the gameplay area, then checks for a rise of at least 6 dB on the selected game audio meter. A sustained English defeat screen can trigger from the picture alone. Named sources are sampled while active in OBS Program. A scene change or a gap in frames resets the visual history, and a defeat screen already visible when a source appears waits for a new occurrence. If OBS reports dropped render frames, OpenShorts lowers the sampling rate and shows the change in Live Replays. The password, sampled frames and audio levels stay in memory. The capture uses OBS's own recording quality and the existing pre-roll and post-roll settings.

Saved replays show **Pursuit impact** or **Defeat screen** and open through **Review replay**. Automatic marks near a recent OBS mark are suppressed. Gameplay captures have a 25-second cooldown. Voice, the hotkey and Twitch chat can share the replay buffer.

Chromium and OBS 32.2.2 replayed two retained GTA VI moments. The tuned detector saved the helicopter impact 4.32 seconds after the reference event and the boat-pursuit defeat 4.74 seconds after its reference event, with three seconds of post-roll configured. The source markers were 0.04 and 0.35 seconds from their reference frames. The browser opened both drafts, restored a dismissed capture, rejected the wrong OBS password, waited for the selected source to enter Program, and blocked a second gameplay listener. The first OBS run exposed a reflection strong enough to qualify and the frame trace exposed a missed impact after one delayed frame. The live profile now checks for persistent interior light and tolerates that short timing gap. VOD thresholds retain their prior values.

The final adaptive run saved the two replays in 5.83 and 5.44 seconds and placed the marks 0.07 and 0.34 seconds from their reference frames. The software-rendered test instance skipped 29.4% of render frames during this run even when sampling slowed. Smaller 320×180 samples missed the pursuit during testing. Measure performance and recall on a GPU-backed OBS session with the creator's real stream settings.

The approved defeat replay exported in 80.3 seconds on the local CPU. The ten-second output passed validation at 1080×1920 and 30 fps, with audio and burned captions. The defeat title was readable in the export. The source OBS fixture used 30 fps.

The desktop build includes the game controls, backend and downloadable OBS script. The focused backend suite passed 158 tests, and the dashboard lint, three JavaScript tests and production build passed. The next milestone covers portable layouts and source-aware export settings.

## Source-aware export resolution

Use **Export resolution** under **Output format** in Clip Generator. **Source size** matches the shorter source edge up to 1080 px, rounded to a dimension the encoder supports. Choose **720p** or **1080p** for a fixed canvas. Portrait output is 720×1280 or 1080×1920, landscape is 1280×720 or 1920×1080, and square uses the selected edge on both sides. The fixed landscape presets fit the full picture into 16:9. **App default** uses the existing framing and sizing rules.

The selected canvas follows file uploads, link jobs, and early or standard candidate approval. Deferred jobs calculate it from the retained original range. Exports report the measured dimensions and cadence, and the result shows the source resolution when the requested canvas exceeds its shorter edge. The finished file is checked after captions and other delivery layers. Reframing and recutting an existing project retain its chosen canvas. Effects previews and server renders use the measured canvas and cadence within the editing renderer's limits.

| Verified path | File dimensions and frame rate | Measurement |
| --- | --- | --- |
| Approved Twitch Gameplay clip with captions, 1080p | 1080×1920 at 60 fps | About 130 seconds after approval on this CPU, for a six-second cut. |
| Same Twitch cut and captions, 720p | 720×1280 at 60 fps | About 62 seconds after approval on the same CPU. |
| File upload, Source size, square | 480×480 at 59.94 fps | The 640×480 test source retained its shorter edge. |
| File upload, 720p, landscape | 1280×720 at 59.94 fps | A 4:3 source fit within the landscape frame and triggered the source resolution notice. |
| Reframed Twitch cut with captions and an end card | 720×1280 at 60 fps | The source re-render kept the selected canvas over the 6.6-second edited timeline. |
| Installed editing renderer with captions | 720×1280 at 59.94 fps | 90 decoded frames from a 1.5-second test. |

The two initial Twitch files kept square pixels, audio and BT.709 metadata. Their middle frames agreed with their layout previews within one level of mean absolute luminance difference on an 8-bit scale after downsampling. A four-second decode sample checked the motion cadence on each native output. Both supplied OpusClip references were also 1080×1920 at 60 fps with BT.709 metadata. The comparison covers delivery format and uses different source footage for OpenShorts and OpusClip. The Twitch timings measure rendering an approved excerpt on the desktop CPU.

The desktop app was started and verified in Chromium. The backend suite passed 393 focused tests. Dashboard lint, three JavaScript tests, the production build, and the editor composition type check passed. Next in this milestone are portable game and podcast layouts, visual checks for caption and HUD safe areas, and tests for 1440p and 4K presets. [Competitive gap map](clipping-competitive-gap-map.md)

## Reusable game and podcast layouts

Open **Reframing → Layout presets** on a finished portrait or square clip. **Game + facecam** places the camera region above the gameplay. **Two speakers** stacks the left and right source regions. Adjust each region on the source frame, choose a panel height, add a gap or padding, and set the background. **Save preset** makes those choices available to other projects on the local installation. **Apply layout** renders the current clip from the retained source. Removing a saved preset from the library leaves the copies already applied to clips available in their projects.

The game preset covers the selected camera region in the gameplay panel, preserving the rest of the game frame. Both panels use the same FFmpeg composition for preview and export. The portrait guide uses OpenShorts' working margins of 6% left, 14% right, 8% top and 20% bottom. **Keep panels inside safe area** applies that inset to the export as well. The dashed preview lines show the guide and the automatic caption position at the panel gap. Platform-specific publishing checks remain part of the plan.

Presets store percentages of the source frame and can move between projects with different source dimensions. Review the source regions when a stream changes camera placement or aspect. Applying a preset takes a copy for that clip. Trimming the clip retains the layout, and the same panel proportions work at Source size, 720p and 1080p. These layouts apply to the whole clip. The scene crop controls remain available for shots that change composition.

Chromium drove the installed dashboard with isolated projects. A tuned game preset kept the GTA VI minimap and upper-right pursuit HUD visible and covered the original webcam area inside the game panel. The same saved preset then rendered a separate synthetic 4:3 source. The selected layout reopened with the project, and the library recovered a saved preset after an API restart.

| Verified path | File | Measured after selecting **Apply layout** |
| --- | --- | --- |
| Retained 16:9 Twitch footage | 720×1280 at 60 fps, BT.709, audio and burned captions | 11.8 seconds for the four-second cut on the local CPU. |
| Synthetic 4:3 footage with the same saved preset | 720×1280 at 59.94 fps, audio and burned captions | 9.2 seconds for the four-second cut on the local CPU. |

Decoded frames matched their preview geometry, with mean color-channel differences of 2.71 and 2.59 levels on an 8-bit scale after downsampling. The sampled frames outside the guide were entirely matte. Captions appeared in the reserved gap. Audio and video track ends differed by 100 ms and 4 ms respectively. Trimming the 4:3 project to 3.2 seconds kept the applied layout, 720×1280 canvas and 59.94 fps. The focused suite passed 166 backend tests, dashboard lint, three JavaScript tests, and the production build. [Layout and safe-area regression tests](../tests/test_portable_layout.py)

## 1440p and 4K export

Choose **1440p** or **4K** under **Clip Generator → Export resolution** in the local app. The form shows the exact canvas and warns when a readable upload has a shorter edge below the selected size. The result gives the measured dimensions, frame rate and source dimensions if the retained footage needed enlargement.

| Preset | Portrait | Landscape | Square |
| --- | --- | --- | --- |
| 1440p | 1440×2560 | 2560×1440 | 1440×1440 |
| 4K | 2160×3840 | 3840×2160 | 2160×2160 |

Link jobs request a higher source rendition by its shorter edge, which works for both portrait and landscape footage. Ordinary download-cache entries use the standard rendition policy, so a high-resolution request selects its rendition independently. Staged review continues using a small preview where one is available. Approval retains the selected source variant and can read seekable WebM video with separate audio. The installed downloader's ordering, staged selection, and local MP4 and VP9 WebM byte ranges were checked with fixtures. [yt-dlp format sorting](https://github.com/yt-dlp/yt-dlp#sorting-formats)

The same high-resolution canvas carries through captions and layout edits. The effects service uses the full canvas for preview, download, and publishing. It limits large effects renders to one at a time and displays the current progress. A full-resolution preview continues waiting while progress advances.

| Controlled CPU check | Verified output | Wall time |
| --- | --- | --- |
| Same three-second native 4K SDR source and cut | 3840×2160 and 1920×1080, both at 59.94 fps | 25.1 s at 4K and 17.1 s at 1080p, including upload and validation. |
| Portrait with captions and end card, then a two-panel reframe | 1440×2560 at 59.94 fps with audio | 36.4 s from approval and 19.1 s for the reframe. |
| Portrait with burned captions | 2160×3840 at 59.94 fps with audio | 30.3 s from approval for a 2.5-second cut. |
| Portrait zoom and color effects | 2160×3840 at 59.94 fps, 60 frames, BT.709 and audio | 58.3 s for a one-second effects edit. |

Each native output yielded 78 distinct frames in a 1.3-second decode sample and preserved BT.709. On a deliberately fine checkerboard in the landscape fixture, the 4K output's mean luma error against the source was 3.14 levels on an 8-bit scale. The 1080p output measured 74.34 levels when resized back to the same coordinates. The numbers describe this test patch. Platform-specific delivery and HDR verification remain part of the plan.

The native checks used a saved caption transcript. Both portrait exports finished when the optional source-caption detector returned a provider 503. The effects check verified that the local renderer refused a second large edit while the first was active. Chromium verified preset selection, the upload warning, the submitted preset and playback at 2160×3840 in the installed desktop app. The focused Python suite passed 391 checks, the updated staged-download suite passed 44, and the renderer's four tests, dashboard lint, three JavaScript tests, and production build passed.

## Versioned clip recipes and brand kits

In the local **Clip Generator**, choose a **Recipe** and **Brand kit** independently. **Gameplay highlights**, **Podcast moments**, and **Screen recording** are starter recipes. A recipe saves output format and resolution, framing, speaker layout, clip count and duration, the moment brief, on-screen discovery, and gameplay edit and sound choices. Each project's range, track, and chat settings belong to that recording.

A brand kit saves captions and their style, the active-word color, the opening title design, a bundled intro, the end card with optional local artwork, and a video look. Use **Manage recipes** or **Manage brand kits** to name the current settings, save a revision explicitly, or load an earlier version. Loading a version fills the normal controls so the project can be customized before submission. For a finished clip, the existing subtitle editor can override its caption style.

The library keeps earlier versions in the local SQLite store. Each submission records the selected rendering settings and copies its end-card artwork into the project. Queued and resumed renders use those project settings. A kit using reusable artwork needs the artwork in the local library when starting another project. The existing exact-range mode applies the chosen captions, look, intro and end card. Opening titles are generated during highlight clipping.

Two approved excerpts used the same recipe and brand kit, with a saved transcript on each. The brand kit was revised before approval, and both queued projects retained the original active-word color. Each 6.4-second portrait export included a 3.9-second source excerpt, a 1.5-second intro, and a one-second end card. The ASS file used to burn the captions included the accent color and separate highlights for each spoken word. A caption edit on a recovered project retained the title, grade, intro and end card, and the other clip's file hash stayed the same.

| Local CPU check | Output | Wall time from approval |
| --- | --- | --- |
| Retained 16:9 Twitch footage | 720×1280, about 60 fps, audio and video track lengths about 14 ms apart | 56.7 seconds |
| Synthetic 4:3 video | 720×1280, about 60 fps, audio and video track lengths about 14 ms apart | 34.6 seconds |

The installed dashboard was checked in Chromium using an isolated local API for writes. A recipe survived a page reload, both libraries loaded earlier versions, and the upload sent the chosen export resolution, caption colors, grade, intro and end card. The preset controls fit a 390 px viewport. The backend regression suite, dashboard lint, JavaScript tests and production build passed.

[Preset settings and starter recipes](../creation_presets.py) · [Local versioning endpoints](../local_creation_presets.py) · [Versioning and worker regression tests](../tests/test_creation_presets.py)

## Reversible speech cleanup

On a finished local clip, open **Edit clip → Speech cleanup → Review pauses and fillers**. OpenShorts looks for gaps between timed words and measures the saved audio before suggesting a quiet pause. Pause suggestions leave room on both sides. Isolated English fillers such as “um” and “uh” are listed for individual review. Pauses start selected and fillers start unselected. Use **Play original**, **Preview selected cuts**, or a row's play button before applying the selected cuts.

Preview plays the saved export and skips the selected ranges. The final render uses the saved clip body and preserves its framing and audio levels. It retimes captions, caption placement and layout ranges, then puts back the opening title, intro and end card where present. Cleanup uses the clip's existing timed transcript. It can work on a saved clip after its source video has expired if the editable render is still available.

**Undo saved cleanup** restores the previous rendered file and metadata, including the original caption text and timing. It works after reopening the project and applies to the current cleanup version. Repeated cleanups can be undone in reverse order. A later edit that changes the delivered file ends that version's cleanup undo so its newer changes are preserved.

In the controlled speech fixture, the selected pause and “um” reduced the clip body from 11.10 to 8.23 seconds. The 720×1280 export ran at about 60 fps and took 23.3 seconds to render on the local CPU with captions, title, intro and an image end card. Audio and video track lengths differed by 19 ms. A loud cue inside a speech gap stayed in the clip, with its measured audio level within 0.01 dB of the original. An edited caption and its placement survived retiming. After the project was recovered from disk, undo returned the original file with the same SHA-256 hash.

Chromium verified that the installed editor skipped the chosen pause during preview, applied two selected cuts, and undid them after reopening the project. The dialog fit a 390 px viewport. The focused backend suite passed 107 tests. Dashboard lint, three JavaScript tests and the production build passed.

[Speech cleanup planning](../speech_cleanup.py) · [Editor controls](../dashboard/src/components/SpeechCleanup.jsx) · [Cleanup and undo regression tests](../tests/test_speech_cleanup.py)

## Contextual B-roll

On a finished local clip, open **Edit clip → B-roll**. Upload a video or import an asset through the existing stock browser. **Describe this video** saves a short description with the asset. **Find B-roll suggestions** matches those descriptions or descriptive filenames to timed words in the current cut. Each suggestion shows the matched phrase, video and proposed timestamp. An open time range must leave room around the opening, ending, recorded highlight peaks and saved cutaways. The same source range playing twice can still receive a single cutaway.

Choose a suggestion, adjust its start and length, and use **Preview cutaway** to see it over the saved clip with the original audio. **Apply cutaway** renders the selected picture and puts back the opening title, captions, intro and end card where present. The ordinary B-roll controls can still edit the saved placement. **Undo suggested B-roll** restores the earlier file and placement metadata after reopening, while the suggested cutaway is the current edit.

The matching uses the spoken transcript and local asset descriptions. Asset choice, timing and placement are explicit. Scene understanding from video remains in the plan.

In a controlled speech fixture, matching selected the described shuttle video and skipped an unrelated asset. It suggested a cutaway at 3.6 seconds in an 11.1-second clip body. Analysis took 5 ms with two assets. The 2.2-second cutaway rendered at 720×1280 and about 60 fps with the title, captions, intro and image end card in 64.1 seconds on the local CPU. The decoded clip-body audio hash matched the original, and final audio and video track lengths differed by 16 ms. Two frames sampled outside the cutaway differed from the previous export by about 2.5 levels per color channel on an 8-bit scale. Undo after recovery restored the original export's SHA-256 hash.

Chromium verified the installed workflow from saving a description through synchronized preview, adjusted timing, export and undo after reopening. The dialog fit a 390 px viewport. The focused backend suite passed 123 checks, and the seven B-roll and cleanup checks passed again after the final asset-handling change. Dashboard lint, three JavaScript tests and the production build passed.

[Matching and edit ranges](../broll_context.py) · [Preview controls](../dashboard/src/components/ContextualBroll.jsx) · [Matching and undo regression tests](../tests/test_broll_context.py)

## Caption line editing

On a finished clip, open **Subtitles → Individual captions**. Select a caption and the word that should start the second line, then choose **Split line**. **Merge with next** uses the selected caption's visibility and vertical position. **Preview cue** jumps to the chosen line, and the video stays visible while the settings scroll. **Reset grouping** restores automatic line breaks for that caption. Use the undo and redo buttons or the keyboard shortcuts while drafting.

**Edit text** keeps the word timestamps when correcting a spelling. Insertions use available space between words and share a nearby word's interval when needed. After **Apply to this clip**, line breaks and corrected text are saved with the project. **Edit clip → Download SRT** includes the saved lines and accounts for any intro in the export. A long authored line can wrap on screen to fit the selected font and frame.

The controlled local render kept an existing opening title, B-roll, intro and image end card. The 720×1280 export ran at about 60 fps and took 64.5 seconds on the local CPU. The decoded clip-body audio matched the original, audio and video track lengths differed by 16 ms, and the saved SRT reproduced the authored groups at the expected timestamps.

Chromium verified the installed workflow through text correction, split, undo and redo, merge, rendering, reopening and downloading the saved SRT. The video remained visible while editing at 1440 px and 390 px. The focused backend suite passed 154 tests. Dashboard lint, four JavaScript test files and the production build passed.

[Caption line controls](../dashboard/src/components/CaptionCueControls.jsx) · [Timed text editing](../dashboard/src/lib/captionLines.js) · [Render and recovery regression tests](../tests/test_caption_lines.py)

## Reusable caption vocabulary

In **Settings → Caption vocabulary**, enter the phrase the transcript usually gets wrong and the spelling you want to see. Save up to 100 corrections for names, handles, game terms, and other recurring phrases. Each phrase can contain up to eight words. **Apply automatically to new clips** uses the library saved when a project is submitted or opened from the OBS replay inbox. Queued jobs and approved candidates keep their original vocabulary through retries.

For an existing clip, open **Subtitles → Saved vocabulary → Check for corrections**. Review the matched phrases and occurrence counts, then use the corrections in the draft. You can undo the draft changes before applying the clip. The saved result appears in the rendered captions and SRT export.

Matching uses whole words and phrases, ignores case, and prefers the longest match. Sentence punctuation and surrounding word timings are preserved. A replacement with a different word count fits within the matched speech interval. The preview respects manually authored caption boundaries. Automatic corrections run on the delivery transcript after discovery and preserve the shared speech-recognition cache.

The controlled export used the vocabulary saved at submission after the library was changed and automatic corrections were switched off. Two corrections appeared in the burned captions and SRT at the expected times. The 11.1-second 720×1280 clip ran at 60 fps and took 37.1 seconds to render on the local CPU. A separate pass over 9,000 timed words and 100 rules took 95 ms. The focused backend suite passed 185 tests. Dashboard lint, four JavaScript test files and the production build passed.

Chromium verified settings at phone width, including that the saved rules and automatic toggle persisted through a reload. On an existing clip, Chromium verified the correction preview, draft undo, render, reopening, and the SRT download with its original caption groups and intro offset.

[Matching and timing](../caption_vocabulary.py) · [Local vocabulary storage](../local_caption_vocabulary.py) · [Submission and preview tests](../tests/test_caption_vocabulary.py)

## Speaker colors

On a finished clip, open **Subtitles → Individual captions → Speaker colors**. Add up to eight named speakers and choose their colors. Set a caption's **Speaker** and use **Preview cue** to see its color at the spoken moment. Classic captions use that speaker's text color. Karaoke captions use it for the active word or its accent, depending on the preset. The editor supports undo and redo while drafting. **Apply to this clip** saves the profiles and assignments with the rendered video. SRT downloads carry the caption text and timing.

On a steady side-by-side shot between 3 and 75 seconds long, **Suggest speakers** compares mouth movement with the clip audio. Review its left and right assignments, then map them to existing names or create speaker profiles. Existing assignments take priority. Use manual assignment for uncertain lines, off-screen voices, and edits with multiple camera angles. Splitting a line keeps its speaker on both parts. Merging uses the first line's speaker. Trimming or reordering the current cut moves assignments with the retained captions.

On a controlled 12-second fixture with two animated speakers and synthesized dialogue, the installed detector attributed six cues and left one transition unassigned in 1.86 seconds. Decoded frames confirmed both colors in the 600×338, 30 fps export. Its decoded audio matched the source, and the saved assignments reopened with their timing intact. The focused backend suite passed 204 tests. Dashboard lint, four JavaScript test files and the production build passed.

Chromium verified the installed workflow from suggestions and named colors through manual assignment, undo, redo, rendering, reopening, and SRT download. The caption preview and controls fit a 390 px viewport.

[Speaker settings and validation](../caption_controls.py) · [Suggestion logic](../speaker_captions.py) · [Speaker and retiming tests](../tests/test_speaker_captions.py)

## Contextual graphics

On a finished clip, open **Edit clip → Contextual graphics → Find graphic suggestions**. The local scan finds scores, countdowns, numeric stats, and milestones in timed English speech. Each suggestion shows the phrase that supports it. Select a suggestion, adjust its timing and position, and compare **Preview graphic** with **Play saved clip**. **Apply graphic** adds the selected overlay. **Undo saved graphic** restores the exact prior export while that graphics edit remains the latest saved edit, including after reopening the project.

The same artwork and timing are used in preview and export. The matcher avoids speculative wording and checks edit boundaries, the opening title, the closing overlay, and saved B-roll and graphics before offering a placement. Trims, reorders and speech cuts move saved overlays with the retained footage when the display time still fits. Framing and subtitle edits carry the overlay forward.

On a controlled 12-second clip with a score and countdown, the scan took 0.402 seconds. The CPU render took 58.23 seconds with B-roll, colored captions, an opening title, an intro, and an end card. The 720×1280 export kept its 60 fps cadence. Decoded frames confirmed that the score appeared only in its selected window and the cutaway still played. The decoded audio of the clip body and the stored caption data matched the prior export. Undo restored the prior file by hash. The focused Python suite passed 140 tests. Dashboard lint, four JavaScript test files, and the production build passed.

Chromium verified the installed workflow from suggestion selection and synchronized preview through rendering, reopening, and undo. The video and timing controls fit a 390 px viewport, and scrolling the controls kept the video in place.

[Matching and rendering](../contextual_graphics.py) · [Editor preview](../dashboard/src/components/ContextualGraphics.jsx) · [Graphics and retiming tests](../tests/test_contextual_graphics.py)

## Multi-project montages

In **History**, mark two to twelve saved clips **For montage**, then open **Build montage**. Reorder the clips, set each cut's start and end, and preview the selected range. The finished reel can run up to ten minutes. Export 720p or 1080p on a vertical or landscape canvas at 30 or 60 fps. Auto uses 60 fps when any selected source is at least 48 fps and 30 fps otherwise.

The renderer fits each saved picture inside the chosen canvas to preserve the full frame, including its existing captions and overlays. Choose hard cuts or a short dip to black. **Match volume across clips** levels the cuts separately and uses a continuous stereo track, with silence wherever a source has no audio. The MP4 embeds a chapter for each cut. **Source credits** downloads the original clip and project names, saved dates, source ranges, and montage timestamps.

The export runs locally in the background with one montage active at a time. The reviewed file versions are held while the export runs so source edits or deletion can proceed independently. History shows progress, supports cancellation, and keeps finished montages available after reopening. If the API restarts during an export, the worker starts that export again from its saved inputs. The worker checks the encoded video before making it available for download.

Chromium verified selection from three projects, reordering, bounded previews, progress across a page reload, playback, and both downloads. The builder fit a 390 px viewport. A controlled 4.5-second montage produced 270 frames at 1080×1920 and 60 fps in 20.79 seconds from submission to ready in the installed editor. Decoded frames verified order, preserved landscape framing, and the dip transition. Audio checks verified silence in the clip without a track and that the two audible clips played within 0.2 dB RMS after volume matching. A separate 1280×720, 30 fps landscape render passed playback range requests and frame checks. The focused Python suite passed 163 tests, and dashboard lint, JavaScript tests, and the production build passed.

[Montage renderer](../montage.py) · [Local library and worker](../local_montages.py) · [Montage tests](../tests/test_montage.py)
