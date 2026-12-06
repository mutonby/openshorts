# Long-recording clipping benchmark

December 2, 2026. OpenShorts ran its staged worker against completed public recordings spanning approximately one, three and six hours. The benchmark used the local desktop container, an eight-logical-CPU Intel i7-10610U, CPU Whisper tiny.en with three threads, and libx264. Each case requested three candidates and approved the first ranked candidate as soon as review completed. The baseline used audio and any available YouTube replay peaks. Provider judging and fetching platform chat replays were disabled to establish a reproducible local baseline. Some runs shared the workstation while failures were diagnosed. [Benchmark runner](../scripts/benchmark_clipping.py) · [Speech model](https://huggingface.co/Systran/faster-whisper-tiny.en)

| Case | Public input | Length | Evidence for selection checks |
| --- | --- | ---: | --- |
| YouTube about 1 hour | [NASA Artemis II postlaunch news conference](https://www.youtube.com/watch?v=BrhH05U_Zds) | 56m 50s | Publisher chapter anchors at 05:52 for the launch recap and 13:43 for the news conference. |
| Twitch about 3 hours | [Streaming GTA 6 (gone wrong)](https://www.twitch.tv/videos/2945981026) | 3h 10m 02s | Real gameplay timing and video quality. The VOD had no independently labeled highlights in this pass. |
| YouTube about 6 hours | [NASA Artemis II launch broadcast](https://www.youtube.com/watch?v=Tf_UjBMIzNo) | 6h 22m 51s | Publisher chapter anchors for crew walkout at 50:55, launch go-ahead at 5:21:49, liftoff at 5:36:51, and engine cutoff and stage separation at 5:45:24. |

## What the benchmark measures

First preview runs from starting the worker to the first playable media announcement, and the runner separately decodes the published preview. First export runs from approving the clip to its `CLIP_READY` announcement, followed by a separate decode probe. Submission queue, browser polling and human approval time are outside those clocks. A chapter anchor counts as recovered only if its timestamp is inside a final candidate. The anchor check is a selection probe and audience response needs separate evaluation. Percentiles require repeated runs on each comparable input.

## Measured results

| Source and run | First playable preview | Review ready | Approval to first export | Export checks | Chapter anchors recovered |
| --- | ---: | ---: | ---: | --- | ---: |
| YouTube 56m, fresh audio after track fix | 1m 25s | 3m 01s | Hit 2m 30s test limit during captions | — | 0/2 |
| YouTube 56m, cached audio | 2m 12s | 3m 55s | 2m 10s | 1080×1920, 29.97 fps, audio, 30s | 0/2 |
| Twitch 3h 10m, fresh audio | 3m 35s | 4m 27s | Original hit 3m limit. Final retained-range retry finished in 2m 02s with the plain gameplay fallback. | 1080×1920, 60 fps, audio, 30s | No labels |
| YouTube 6h 23m, fresh audio | 4m 11s | 5m 49s | 2m 31s | 1080×1920, 29.97 fps, audio, 30s | 0/4 |

The full six-hour run reached its first verified export in 8m 23s. The Twitch retries kept captions and used the retained candidate range with the x264 `veryfast` preset at CRF 18. The first retry exported in 2m 09s and the final retry in 2m 02s. The optional effects still returned FFmpeg exit `-11` with the explicit frame rate, so both retries used the native gameplay fallback and burned captions. All three delivered files passed the OpenShorts export validator.

Audio transfer took 14.72s for 55.1 MB on the fresh 56-minute run. Cache access took 0.25s on the repeat and transferred no source audio. The warm job had a slower overall preview on the shared CPU. The 3-hour Twitch and 6-hour YouTube jobs spent 109.64s and 75.21s acquiring audio, respectively.

The local shortlist missed all six publisher timestamps. On the launch stream its closest candidate began 2m 20s after liftoff. The local Twitch candidates were driven by streamer reactions, and without independent labels or chat evidence this run measured delivery only. These single-run timings do not establish high-percentile latency, viewer response, or parity with a clipping service.

## Repairs made during the benchmark

- The shorter YouTube recording failed after metadata lookup. yt-dlp renamed the already selected audio track from `140` to `140-19` during download setup. OpenShorts now follows the same source track through that normalization and preserves the selected language for later exports.
- A second staged job can reuse the first job's duration-checked audio. OpenShorts still resolves the public recording with its provider before accessing the cache. Cache identity includes the platform, recording, duration, format, codec and language. The local cache defaults to 24 hours and 6 GiB. Set `STAGED_AUDIO_CACHE_HOURS=0` to disable it.
- The first Twitch export reached FFmpeg but produced no frame output before the 180-second benchmark timeout. Its late teaser shared a decoded input with the earlier setup and queued raw frames while waiting for the teaser. The diagnostic reproduced the stall and saw FFmpeg use over 3 GiB of resident memory. Out-of-order edit segments now use independent seeks with bounded input ranges. The edited timeline also sets its frame rate explicitly after concatenation so the encoder never derives it from the microsecond edit clock.
- Staged landscape footage using Fit now frames the approved range directly. The worker avoids an intermediate full-frame encode before drawing captions. A direct test on the retained 56-minute YouTube range produced a playable 30-second 1080×1920 file at 29.97 fps with audio. The worker retries with the usual cut-and-frame path if the direct encode fails.

## Reproducing the measurement

Run `python scripts/benchmark_clipping.py CASES.json --output NEW_DIRECTORY` in an environment with the OpenShorts Python and FFmpeg dependencies. A case requires `name` and a public YouTube or Twitch `url`. Set `framing` if the default gameplay layout does not suit the input. A case can include `marks` with `seconds` and `label` fields. Choose the same `WHISPER_MODEL`, `WHISPER_DEVICE`, `WHISPER_CPU_THREADS` and `FFMPEG_ENCODER` across comparisons. For a cold and warm pair, give the same URL two different case names in the same matrix. Each run writes its phase logs and a structured `benchmark.json` in the output directory.

For an additional product comparison, use the same source and manual event labels, select similar clip lengths and output formats, and record model, hardware, queue time, coverage, and retries. Measure one class at a time on a quiet machine. Use separate runs to assess the configured visual judge and recovered chat signals.

## Picture-cue follow-up

| 57-minute YouTube review | First playable preview | Review ready | Reference timestamps in the top 3 |
| --- | ---: | ---: | ---: |
| Storyboard cue off | 1m 03s | 2m 32s | 0/2 |
| Storyboard cue on | 1m 16s | 2m 37s | 0/2 |

Both runs fetched audio and decoded a playable preview. The storyboard run read 343 thumbnails in 1.26s and transferred 204,682 bytes while audio was downloading. Two of the three returned candidates changed. The first ranked result was at 14:01–14:31, near the manually checked 13:43 chapter anchor. The paired run was about 12 seconds slower to the first preview, including about 5 seconds of extra audio transfer time. Repeated fixed-load trials are needed to isolate the timing difference or establish a selection gain.

Two fetch probes on the six-hour YouTube source each read 2,299 thumbnails and transferred 1,564,230 bytes. They took about 5.8s and 9.0s. A paired first-stage ranking check reused the same decoded audio features in both passes. The cue changed one of the top three windows and both passes covered 0/4 reference timestamps, including liftoff. This was a shortlist check before focused transcription and the visual judge. The three-hour Twitch source exposed thumbnails about 57 seconds apart, too coarse for this detector’s 15-second cutoff. Existing audio, chat and viewer cues remain available when supplied.

Use `HIGHLIGHT_VISUAL_STORYBOARDS=0` and `HIGHLIGHT_VISUAL_STORYBOARDS=1` with the same cases and `--review-only` to compare staged discovery without timing unrelated export code.

## GTA VI pursuit follow-up

December 3, 2026. I checked a 3h 10m GTA VI Twitch recording and marked the helicopter explosion at source second 4423.13 (1:13:43). Both worker runs used the same retained audio, video ranges and focused transcripts. They used CPU scoring with the provider judge, chat replay, storyboard cues and personal ranking disabled. The measured times are warm-job times. [Twitch recording](https://www.twitch.tv/videos/2945981026)

| Gameplay scan | First playable preview | Review ready | Helicopter clip in top three |
| --- | ---: | ---: | --- |
| Off | 40.0s | 64.7s | Missed |
| On, final checks | 33.8s | 73.0s | Rank 1, 1:13:20–1:13:50 |

The game check took 11.6s across eight existing previews and transferred zero additional media bytes. It starts after the first playable preview, so compare its effect on completed review time in repeated runs. The first pass also flagged sunlight and a passing car. Checking for a persistent localized bright core and rejecting full-screen flashes left one marker in the final run. Its estimated onset was 1:13:42.75, 0.38s before the reference frame. This was the recording used to develop the profile. Other recordings and game titles need separate tests.

Approving the recovered range produced a 30.1s H.264/AAC export at 1080×1920 and about 60 fps in 1m 35s at x264 CRF 18 with the optional effects off. The export validator passed, and inspection at the impact showed the streamer and gameplay together. Real chat was unavailable for this VOD. The timed chat tests used controlled replay messages to verify the reaction delay and reject repeated messages from a single viewer.

For a new comparison, run the same GTA VI case with `HIGHLIGHT_GAMEPLAY_EVIDENCE=0` and `HIGHLIGHT_GAMEPLAY_EVIDENCE=1`, keeping input, framing, judge and chat settings fixed. The profile checks the previews that reached review. Events outside that set require an earlier search over the recording.

## Extra gameplay search

December 3, 2026. The extra search looked for the boat-pursuit defeat visible at 1:12:28 on the same 3h 10m Twitch recording. That event fell outside the eight ordinary previews. The paired worker runs reused the same audio, ordinary video ranges and transcript checkpoints. Both used the GTA VI detector with provider judging, personal ranking and chat replay disabled. [Twitch recording](https://www.twitch.tv/videos/2945981026)

| Extra search | First playable preview | Review ready | Boat-pursuit defeat | Helicopter crash |
| --- | ---: | ---: | ---: | ---: |
| Off | 39.7s | 1m 18.8s | Outside top 3 | Rank 2 |
| On | 51.1s | 2m 21.0s | Rank 3 | Rank 2 |

The enabled run checked five ranges and recovered a 30-second clip from 1:12:10.45 to 1:12:40.45. It detected the defeat screen at source second 4348.45, about a quarter second before the reference frame. Samples transferred 23.45 MB. The additional review preview transferred 7.96 MB. Inspection and preview creation took 16.8s after the ordinary checks. This pair used cached media and shared the workstation with other verification. The reported one-minute system load was 8.3 with the search off and 19.5 with it on, so the overall difference includes contention.

Approving the recovered clip produced a captioned 1080×1920, 60 fps export with audio in 2m 07s. The worker fetched the original quality range and transcribed three segments from retained audio. The output passed the export validator, and the defeat title remained in frame. The export used x264 CRF 18 with the optional effects off.

Use `HIGHLIGHT_GAMEPLAY_SCOUT=0` or `HIGHLIGHT_GAMEPLAY_SCOUT=1` with `--review-only` to compare this stage. The feature uses audio or aligned chat to locate a few ranges and verifies their contents before offering a clip. This recording served to develop the feature. Recall on other streams and on events with neither audio nor audience evidence remains unmeasured.

## First approved export

December 3, 2026. On the same 3h 10m Twitch recording, the test approved the playable 13:52–14:22 range while OpenShorts was still discovering moments. It used the local queue, source range downloader and full-quality renderer in an isolated project directory. The recording audio and low-resolution ranges were already on disk. CPU Whisper small ran with three threads. Provider judging, chat replay and optional gameplay effects were disabled. Captions were enabled. [Twitch recording](https://www.twitch.tv/videos/2945981026)

The first run transcribed the candidate windows, accepted approval at 4m 06s, and opened full review at 5m 17s. Rendering started 70 seconds before full review. The test's 7m 20s limit interrupted the subtitle encode. The repeat used the saved transcription and a longer test window.

| Repeat with saved transcription | Time from queue submission |
| --- | ---: |
| Early candidate approved | 1m 00s |
| Export worker started | 1m 01s |
| Full candidate review available | 2m 12s |
| Approved export ready | 3m 35s |

The export started about 71 seconds before full review and finished 2m 35s after approval. It preserved the approved 30-second source range and passed the export validator with 1080×1920 video at 60 fps, audio and burned captions. The final range transferred 34.7 MB and used libx264 medium at CRF 18. Repeat approval returned the same job, and full review returned three candidates while the export continued. Timing with a full queue and on GPU hosts remains unmeasured.

The repeat detected the defeat at 1:12:28.45 and kept it as a marker after preview creation failed. The extra draft now has a 30-second encode limit and a 16 MiB transfer budget. A targeted retest with a competing 1080×1920 x264 encode confirmed the same event and produced a playable 30-second preview in 23.6 seconds from inspection start.

## Matched OpusClip reference and early preview

December 4, 2026. The two supplied OpusClip exports use the same 13m 24s FoltynGaming recording. Audio alignment used normalized correlation over short mono windows and required a clear peak above other source positions. There were 17 matching audio windows in the 60-second Biscuit export and eight in the 28.78-second chase. Both files are 1080×1920 at 60 fps with H.264 video around 10.5 Mb/s and stereo AAC. [Original video](https://www.youtube.com/watch?v=_6Rml9PNbFA)

| OpusClip reference | Source time verified by audio | OpenShorts automatic top five |
| --- | --- | --- |
| Biscuit the Unstoppable Dog | Matching windows span approximately 3:32–4:39 at three offsets, consistent with internal edits. | No proposed range overlaps those anchors. |
| Chasing the Fastest Dog in Town | Approximately 10:43.14–11:11.92, with a consistent offset across the measured windows. | Rank 5 covers 10:34–11:07. It overlaps 23.86 seconds of the 28.78-second reference, about 83%. |

The OpenShorts runs used the same staged workflow, five target clips, CPU Whisper tiny.en with three threads, and the local evidence ranking. Chat replay and the external clip judge were off. The workstation and download times varied, so this pair measures usable preview timing on this recording. The same eight windows were transcribed in both runs.

| Worker event | Original path | Priority transcript and preview |
| --- | ---: | ---: |
| Start of focused transcription | 1m 16s | 33s |
| First playable preview with a saved export plan | 4m 48s | 1m 58s |
| Focused transcription finished | 4m 31s | 3m 16s |
| Full candidate review available | 5m 50s | 5m 55s |

The worker now keeps its normal language detection, transcribes an eligible high-ranked window early, and sends it through the same alert filter and review pipeline while speech recognition continues. The creator can approve the resulting source range while the rest of the shortlist is processed. Final review reuses the early media and judge result when that candidate is selected. Both runs returned the same five ranges in the same rank order. The updated run exhausted the optional gameplay scan's budget under load. A rescan after load dropped checked all five retained candidates, including the early slot. To run a repeat with batching first, set `HIGHLIGHT_EARLY_PREVIEW=0`. Fresh OpusClip and Ssemble processing clocks and measured audience response remain open.

The original automatic export fell back to the plain gameplay layout after its optional effects encoder exited unexpectedly. A captioned file was written, and the worker reached the six-minute benchmark deadline before publishing a finished result. This run measured the first playable preview and full review. It leaves finished export latency under load as a separate gap.

For the chase quality comparison, OpenShorts rendered the same 10:43.139–11:11.922 source range using its Streamer layout. The standalone retry of the caption pass on the saved framed video took 56.44 seconds including validation. The final MP4 passed three sample decodes at 1080×1920, 60 fps, with audio. Four audio checks at matching times agreed within 26 ms. OpusClip used a larger facecam and an opening headline. OpenShorts used multiword captions with a dark outline, which read more clearly over bright gameplay in the sampled frames. Both copies showed the original camera along the gameplay pane's edge in one sampled shot. The duplicate was more visible in the OpenShorts frame. This is a framing and presentation comparison on one shared cut. The focused regression suite passed 162 tests, and 55 discovery and transcript tests passed after the last change.

## Stable gameplay effects export

December 4, 2026. The retained 9:22–9:52 range from the same YouTube recording reproduced the optional effects crash in the desktop FFmpeg build. The 1080p60 encoder exited after 16.84 seconds and left an empty file. Seven-second diagnostic runs still failed with the old zoom after omitting sound effects, omitting emojis, or changing the audio clock. Steady framing completed the diagnostic with the cold open and all three sounds.

OpenShorts now applies the zoom on a fixed-size frame and writes audio with a continuous 48 kHz clock. A failed zoom gets one retry with steady framing and the same cut, layout and other effects. The renderer stages the video until the encode succeeds, so a failed attempt cannot replace an existing export.

| Retained YouTube range | Measured result |
| --- | --- |
| Framing and effects | 69.99s including video validation. The 32.1-second result kept the 2.1-second cold open, timed zoom and three sound effects. |
| Caption pass | 51.98s using the regular caption renderer and the edited transcript. Sampled frames confirmed visible captions. |
| Finished MP4 | 1080×1920 at 60 fps. Three decoded validation samples passed, all 1,506 AAC packet timestamps increased in order, and decoded audio matched the video before captioning. |

The two measured passes total about 2m 02s from the saved source range on the local x264 CPU path. Provider fetch, queue time and full-recording discovery have separate clocks.

The retained 13:52–14:22 range from the three-hour Twitch VOD also completed. The 27.86-second effects render passed 1080p60 frame and audio validation in 65.89 seconds after layout analysis. It kept the cold open, the planned pause cut, four timed emojis, and three sound effects. The focused gameplay, framing, captions, discovery, and export suite passed 246 tests. [Twitch recording](https://www.twitch.tv/videos/2945981026) · [Gameplay regression tests](../tests/test_viral_edit.py)

## Story selection and faster previews

December 4, 2026. OpenShorts now looks for setup, risk, reaction and payoff in timed English source captions. Source chapters give a quiet event a chance to enter the shortlist. Chat, replay, voice and picture cues still contribute when available. A complete enough original caption track can replace focused speech recognition during discovery. Approving a cut recovers local word timings over that range for export captions.

| FoltynGaming reference | Earlier automatic review | Review with story cues |
| --- | --- | --- |
| Biscuit traffic payoff | Missed | Rank 1, 3:34.319–4:21.759. The cut includes the survival and its immediate reaction. |
| Fastest dog chase | Rank 5, 10:34–11:07, around 83% overlap with the supplied export | Rank 2, 10:40.560–11:16.240. This covers the full 28.78-second matched reference. |
| First playable preview | 1m 58s | 59s |
| Full review ready | 5m 55s | 1m 55s |

The updated worker reused retained audio, used 459 source captions for discovery and ran without the provider clip judge. The earlier Gameplay run acquired audio and transcribed eight windows. The updated run selected the Streamer layout. Download conditions and workstation load varied between runs. The two supplied exports provided timing labels for one gameplay recording. [Original recording](https://www.youtube.com/watch?v=_6Rml9PNbFA)

| Retained video ranges | Encode to preview | Copy tracks to preview |
| --- | ---: | ---: |
| 13-minute YouTube gameplay | 4.83s | 0.26s |
| 3h 10m Twitch gameplay | 7.64s | 0.35s |
| 6h 23m YouTube broadcast | 3.96s | 0.33s |

Each row is the median of three real 480p ranges. The two preview routes used the same local inputs. All 18 sampled source frames matched the decoded frames at the corresponding source times in the packet-copy previews. The copies retain their keyframe lead-in, so candidate playback seeks to the approved start. The worker can re-encode when the tracks or timestamps are unsuitable.

With retained audio, the six-hour broadcast reached a playable preview in 1m 06s and finished review in 2m 02s. A fresh Twitch trial using eight concurrent audio fragments took 3m 50s to the first preview and 5m 35s to the full review. It spent 175 seconds transferring and preparing audio. The earlier cold Twitch run took 3m 35s to the first preview and 4m 27s to full review, with 110 seconds in audio acquisition. The fresh trial found the helicopter highlight at rank two and kept the boat defeat as a marker when the provider range for its candidate preview failed. [YouTube broadcast](https://www.youtube.com/watch?v=Tf_UjBMIzNo) · [Twitch gameplay](https://www.twitch.tv/videos/2945981026)

The six-hour baseline missed all four publisher anchors. A follow-up with the final chapter weights and the retained audio, transcripts and video ranked liftoff first (5:36:44–5:37:14) and stage separation second (5:45:17–5:45:47). Both preview ranges were verified with their native video and audio tracks.

The first-ranked Biscuit cut rendered through normal approval. Local speech recognition recovered word timings over its 47.44-second source range. The 49.54-second export included the short cold open and passed three decode checks at 1080×1920, 60 fps, with audio and burned captions. The full CPU render took 5m 28s on this run, including source retrieval and the caption encode.

Use `HIGHLIGHT_SOURCE_CONTEXT=0` to compare ranking and transcription without source captions and chapters. Use `HIGHLIGHT_COPY_PREVIEWS=0` to compare preview preparation with an encode. The benchmark runner accepts a fresh results directory containing a retained `.staged-audio-cache` directory for a warm comparison.
