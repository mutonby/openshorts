# Job concurrency, failure handling and deploy handover

## Concurrency model

The API itself can run as one engine plus several front processes so it uses
more than one core: see `multiprocess-api.md`.


Async job queue with semaphore-based concurrency control, sized by
`MAX_CONCURRENT_JOBS` (default 5). Jobs auto-clean after 1 hour.

The real limit on a GPU host is VRAM, not CPU: each `main.py` job holds Parakeet
(onnxruntime CUDA), TransNetV2 (torch, ~2 GB at peak) and an NVENC session. When
the card is full a cut fails as "Generic error in an external library" / exit
187 with 0 bytes, TransNetV2 as CUDA OOM, and the reframe writer as a broken
pipe. The retry in `ffmpeg_utils.cut_clip` waits for a **busy** GPU; it cannot
help with a **full** one. Size `MAX_CONCURRENT_JOBS` against free VRAM first,
then check the CPU.

Guards that keep the card from filling:

- **Release the ASR model after transcribing.** `main.transcribe_video` calls
  `transcribe_backends.release_models()`; so do the in-process transcriptions in
  the API (thumbnail studio, `/api/subtitle` on a dubbed clip), otherwise the
  ASR singletons live in uvicorn for good. TransNetV2 `empty_cache()`s after each
  pass.
- **Parakeet runs lean** (`transcribe_backends.parakeet_providers`,
  `PARAKEET_VAD_BATCH`=4): 4 VAD segments per encoder batch, CUDA arena
  `kSameAsRequested`, no max cuDNN workspace. Same words, lower peak. Batch 2
  dropped a sentence and int8 was much slower with many words different: both
  rejected.
- **Parakeet must load the GPU build of onnxruntime.** `onnxruntime` and
  `onnxruntime-gpu` share one import package and the last wheel unpacked wins;
  with the CPU one on top, the CUDA request is only a UserWarning and every
  transcription runs on the CPU, holding its ASR slot many times longer. The
  GPU Dockerfile writes `onnxruntime-gpu` again after the lock and fails the
  build without `CUDAExecutionProvider` (`tests/test_dockerfile_onnxruntime.py`);
  `[job-cpu]` reports `asr_device` (`cuda` / `cpu`) per job.
- **Host-wide transcription slots** (`transcribe_backends.host_asr_slot`,
  `ASR_HOST_SLOTS`, default 2): flock files `output/.asr-gpu-N.lock`, shared by
  every job process and by both containers of a deploy. A source of at least
  `ASR_LONG_SECONDS` (1800) never takes the last slot, so short ones never
  wait behind long ones only. Whisper keeps the slot when it falls to the
  CPU: the process holds its CUDA context until it exits, and handing the
  slot back let the next process in to hit the same OOM.
- **A full card is waited for.** A transcription that gets "out of memory"
  from the card drops its model, waits for room (`ASR_CARD_WAIT`, 120 s;
  `WHISPER_CARD_MB`, `PARAKEET_CARD_MB`) and tries the card once more, Parakeet
  and whisper alike; only then does whisper go to the CPU. Without the wait a
  card filled for a few seconds by the other slots sent a whole long source
  to CPU whisper, on several cores for as long as the video lasts. A
  `require_gpu` process (prepare-only) never waits: its worker transcribes.
- **The spoken language is asked first** (`ASR_LANGUAGE_PROBE=1`, off by
  default; `transcribe_backends.language_outside_parakeet`). A small whisper
  (`ASR_LANGUAGE_PROBE_MODEL`, `tiny`) listens to three 30 s windows on the
  CPU, and a source every window places outside Parakeet's languages
  (`ASR_LANGUAGE_PROBE_MIN`, 0.7) goes straight to whisper: no Parakeet pass
  to throw away, and no noise that reads as English accepted as a transcript.
  It only ever skips Parakeet; unsure or broken, the order is as before. It
  costs a few CPU seconds on every source, so it is a trade of CPU for room
  on the card and for the right words.
- **Parakeet leaves the card before the whisper fallback**
  (`transcribe_backends._drop_parakeet`): its arena (~7 GB on a long video)
  made whisper hit CUDA OOM and the whole transcription ran on the CPU. A
  rejected Parakeet result skips the script-drift repair, and CPU whisper
  runs on `WHISPER_CPU_THREADS` (default min(8, cores)), not on the job's
  `OMP_NUM_THREADS=1`. Measured on 18-nov-2026: two such videos held both
  slots for an hour and eight jobs slept behind them with the GPU at ~18%.
- **Queue admission** (`app._wait_for_shared_gpu`): a job starts only when
  running-here + running-on-the-draining-instance < `MAX_CONCURRENT_JOBS` and
  `nvidia-smi` reports at least `GPU_MIN_FREE_MB` (4500) free; an idle card
  always starts, and the wait is bounded by the drain timeout.

CPU savings that must not be undone (output verified identical by decoded-frame
MD5 + audio):

- `parakeet_session_options()` turns onnxruntime thread spinning off for the ASR
  session only; the VAD must keep `load_vad`'s defaults (see its docstring).
- `frame_sampler.read_at` reads forward once instead of seeking per sampled
  frame in `analyze_scenes_strategy` and `split_layout` (each seek re-decoded the
  GOP).

Speed at equal quality:

- **A full card is not "no NVENC"** (`ffmpeg_utils.nvenc_available`): the
  probe's CUDA out-of-memory or timeout is retried (`NVENC_PROBE_ATTEMPTS`,
  `NVENC_PROBE_BACKOFF`), and if the card stays full the libx264 verdict
  lasts `NVENC_REPROBE_SECONDS` (60), not the whole job. Only a host without
  the encoder is libx264 for good. On 18-nov-2026 one probe in five hit a VRAM
  peak and the cached "no" sent 6 of 14 jobs entirely to libx264: 100% CPU,
  full swap, and the OOM killer took the API.
- **Cut on the card** (`ffmpeg_utils.cut_clip`, NVDEC → NVENC with
  `-hwaccel_output_format cuda`) for 8-bit 4:2:0 sources; byte-identical to the
  CPU cut. Other sources and a failed GPU cut decode on the CPU.
- **Silero VAD on one CPU thread** (`vad_load_kwargs`): on CUDA it ran one 32 ms
  chunk per launch.
- **Blur at quarter size** (`ffmpeg_utils.blurred_backdrop`).
- **Watermark as a served copy** (`main.mark_delivery`, see `watermark.md`):
  after captions. It must not ride the reframe encode, which would make it
  permanent. The `wm_` copy is one more output of the ffmpeg that burns the
  captions (`add_hook_to_video(mark=)` with a hook, `burn_subtitles(mark=)`
  without); only a clip with no captions gets its own `mark_delivery` pass.
  Those multi-output passes can segfault on exit after every file is written
  (`ffmpeg_utils.finished_before_crash` keeps the files then).
- **hooked_ + subtitled_ from one ffmpeg** (`hooks.add_hook_to_video(also=)`):
  the editor still needs both files (re-caption walks back to hooked_, hook
  replace to the canonical), so nothing is skipped, only one decode.
- **Cheap cut** (`ffmpeg_utils.INTERMEDIATE`): the cut is decoded again by the
  reframe at once, so on NVENC it uses p1 at a lower `-cq` (`CUT_NVENC_PRESET`,
  `CUT_NVENC_CQ`) instead of p4 + hq + AQ. libx264 keeps its old settings.
- **Cheap samples** (`CUT_GOP`, default 30; `OPENCV_FFMPEG_THREADS`, default 4,
  set by `main.py` before it imports cv2): the layout checks that are not on
  `frame_sampler` yet read a few frames per scene from the cut with a seek +
  read, and OpenCV decodes on the CPU from the keyframe before each one, on a
  pool the size of the machine. At the encoders' 250-frame spacing that was the
  largest share of a job's CPU on a host whose render is on the card: ~100
  samples of a 60 s 1080p cut cost 155 CPU-s, 25 with a keyframe a second and
  four threads (and less time on the clock), for a cut 1-7% larger. Only the
  cut is spaced that way; `CUT_GOP=0` gives the encoder's own back. The same
  samples in one forward pass on the card (`frame_sampler.read_at_path`) cost
  4 CPU-s: a check moved there must ask for all its frames at once, not once
  per scene, or every call decodes the clip from its first frame.
- **One sampling of the source** (`layout_picker.sample_frames` keeps its last
  answer): the layout choice and the burned-subtitle check ask for the same 12
  frames of the same file.
- **Thread cap** (`bin/ffmpeg`, first on the image's `PATH`): every ffmpeg gets
  `-threads FFMPEG_THREADS` per input and the same for its filter graphs.
  Uncapped, each one sized its pools to the whole machine, so a few jobs kept
  more runnable threads than cores. Decoding and filtering are deterministic:
  the clips are byte-identical. Unset or 0 = uncapped.
- **Jobs run niced** (`JOB_NICE`, default 10, `app._lower_priority`): under CPU
  pressure the API and the editor endpoints, which run in the API process, go
  first. Containers compete by their CPU weight, not by nice, so this only
  orders work inside the instance.
- **NVENC encode slots** (`JOB_NVENC_SLOTS`, default 4, `app._job_encode_env`
  → `bin/ffmpeg`): at most that many job ffmpegs encode with NVENC at once,
  host-wide (flock files `output/.nvenc-N.lock`, shared by both containers of
  a deploy). A few encodes already keep the card's NVENC engines busy; with
  5 jobs × `CLIP_WORKERS` uncapped, dozens of sessions split the same engines
  and starved any other encoder on the card without finishing jobs sooner.
  Exempt: the nvenc probe (`NVENC_SLOTS=0` in its env), pipe-fed encoders,
  and the API process (editor renders). A queued encode runs anyway after
  `NVENC_SLOT_WAIT` (600 s). 0 turns it off.
- **NVENC on p3** (QUALITY, QUALITY_FAST, DELIVERY; was p5, then p4, oct-2026):
  same hq tune and AQs. p3 against p4 on real clips: ~25% less engine time,
  files ~13% larger, SSIM to the source within 0.001; p2 bought little more
  speed for ~21% larger files and p1 is no faster than p2.
- **`CLIP_WORKERS=6`** by default with NVENC; without it `cpus // 3` (1 to 6,
  `main.default_clip_workers`): each libx264 encode already uses several
  cores, and six on an eight-core host were no faster than three.
- **Decode on the card, keep the CPU's pixels** (`gpu_decode`): the scene
  pass, the sampled frames of the classifiers (`frame_sampler.read_at_path`),
  the trajectory, every reframe segment and the hook/caption/watermark burns
  decode with NVDEC. Frames come down as nv12 and are repacked to yuv420p
  before any other filter (`gpu_decode.DOWNLOAD`): nv12 converted straight to
  BGR differs from the CPU decode, the repacked frame does not. Only 8-bit
  4:2:0 H.264/HEVC without rotation, and only with `GPU_DECODE_MIN_FREE_MB`
  free on the card; any ffmpeg that fails on the card runs again on the CPU.
  Kill switches: `GPU_DECODE=0` (all), `GPU_DECODE_RENDER=0` (encodes only).
- **One-pass GPU render** (`gpu_render` + `osrender/`, GPU image only): the
  reframe render (`reframe_v2.encode_scenes`) runs as a single process that
  keeps the frames on the card (NVDEC -> CUDA kernels -> NVENC) instead of one
  ffmpeg per scene downloading every frame for crop/scale/blur on the CPU and
  a concat. The layers come from the scenes' own filtergraphs
  (`gpu_render.layers_from_graph`, which mirrors ffmpeg's even-coordinate
  overlay/pad/crop and sendcmd's frame timing); output matches the ffmpeg path
  at SSIM >= 0.97 per layout (`tests/test_gpu_render_equivalence.py`). It takes
  an NVENC slot like `bin/ffmpeg`. Unreadable graph, unsupported source, no
  binary or any failure: the scene-by-scene ffmpeg render, unchanged.
  `GPU_RENDER=0` turns it off. Punch-in only renders whole here: ffmpeg's crop
  ends the stream at the first size change a sendcmd makes.
- **Hooked-only picture on demand** (`hooks.materialize`, `HOOK_LAZY`): the
  job's hook + captions pass encodes only what is served (captioned, plus the
  free plan's `wm_` copy). The hooked-only `hooked_<ts>_<clean>` is needed
  only when the editor re-captions or removes the captions, so the pass keeps
  a recipe (`.hookrecipe_<name>.json` + `.png`: overlay image, position,
  window) and `app._strip_burned_captions` encodes it the first time it is
  asked for, off the event loop; `/api/hook` strips past it without encoding.
  Same filter and encoder as before, so the file is the same. No recipe or a
  failed encode: the walk-back stops as it always did. `HOOK_LAZY=0` encodes
  it in the pass again. Remote workers that send recipes skip it too
  (`remote_worker.adopt_recipe`, see remote-worker.md).
- **Burn on the card** (`gpu_burn.py` + `osrender burn`): the hook + captions
  (+ `wm_`) pass decodes on NVDEC, repeats `overlay`'s and `ass`'s 8-bit blend
  arithmetic in CUDA (same libass, set up as vf_subtitles does; the static
  images converted to yuva420p by ffmpeg itself) and encodes every output
  from device memory with the same NVENC settings, the audio copied. Its
  pictures are the ffmpeg pass's byte for byte
  (`tests/test_gpu_burn_equivalence.py`). Only for an `ass=filename=..:
  fontsdir=..` caption filter and `main.watermark_filter`'s mark; anything else
  or any failure burns with ffmpeg. `GPU_BURN=0` turns it off. Also used by
  `subtitles.burn_subtitles` and `hooks.materialize`.
- **Sparse trajectory** (`reframe_v2._sparse_trajectory`, `SPARSE_TRAJECTORY`):
  the detectors look at one frame in `DETECT_STRIDE` plus scene starts, and only
  in TRACK scenes, so only those are scaled and piped (ffmpeg `select`). It
  needs the clip's frame count from the scene pass, kept only when that
  rawvideo pipe repeated or dropped no frame (`dup=`/`drop=` in its report):
  the trajectory counts the frames of a constant-frame-rate pipe, `select`
  counts decoded frames, and the two agree only then. Any mismatch restores the
  camera and runs the full pass.
- **Per-job CPU** (`JOB_CPU` marker at main.py exit, logged by the API as
  `[job-cpu]`): CPU-seconds of the job process plus every ffmpeg it waited for,
  wall time and the GPU decode counters, to compare pipeline versions per job.
  It also carries the seconds the job waited for the host-wide slots:
  `asr_wait_s` (`ASR_HOST_SLOTS`) and `nvenc_wait_s` / `nvenc_waits`
  (`JOB_NVENC_SLOTS`; each waiting encode of `bin/ffmpeg` or `gpu_render`
  appends its wait to the job's `NVENC_WAIT_LOG` file), to size those slots
  from data.
- **Delivery outside the GPU slot** (`app._deliver_job`): once `main.py` exits,
  the slot goes to the next job and the delivery (settle the minutes, R2
  archive, unmark if the owner paid, autopilot, webhook, alerts, clips-ready
  email) runs after it, at most `DELIVERY_CONCURRENCY` (4) at a time. The job
  reads `processing` to the user until the archive and the unmark are done
  (`_presented_status`), so it is never "completed" with its delivery half
  done; webhook and email come after that. The manifest stays on disk,
  stamped `stage: delivering` with the outcome, the announced files and every
  step done, heartbeated, and is dropped after the last step. A delivering
  job holds no GPU slot for the admission of the other instance
  (`_jobs_busy_elsewhere`), and its manifest is not reprioritized.
- **No yt-dlp progress lines** (`noprogress`): one line per progress update of
  every download filled the API log and rotated it away within minutes. The
  start, `Download completed`, errors and retries still print.

Tried and dropped: `scale_cuda`/`scale_npp` for the analysis frames (their
pixels differ from swscale's, so the detectors would see other frames); yt-dlp chunking/concurrent fragments (no
gain). Method for such changes: record Gemini decisions once and replay them,
run old and new code side by side, compare clips by decoded-frame MD5 / SSIM.

## Parakeet writes some English in Cyrillic

`transcribe_backends._repair_script_drift`. Parakeet v3 picks the language per
VAD segment, so on short segments it can spell English phonetically in
Ukrainian/Russian ("Тудей Марк із гана такі сторі") while the file still reads
`en` and the whisper fallback never fires. Segments whose script cannot belong to the file's language are
re-transcribed with whisper forced to that language; any failure keeps the
parakeet text.

## Cancelling, timeouts and resumes

- `POST /api/jobs/{job_id}/cancel` (owner only): a queued job is marked
  cancelled and delivered (reservation released) without running; a running
  local job is killed by the run loop and ends `cancelled`. A remote worker's
  job answers 409. A cancelled or timed-out job is never auto-retried, and a
  job whose process exited with a real code, timed out or was cancelled is a
  failure, never taken for a shutdown.
- A resume manifest's command is resumed only if it is one this server writes
  (`_resumable_command`: this interpreter or a bare `python`, `main.py`, known
  options, inputs inside the output/upload directories, `-o` the job's own
  directory, `-u` http(s)); any other is renamed `.resume.json.refused` and
  logged.
- Self-host: a job submitted with a browser Gemini key keeps that key, for its
  resume only, in `<state>/resume-keys/<job_id>` (0600, never in the manifest),
  deleted with the manifest; stale ones are swept at start.
- Delivery (settle, archive, webhook) retries a failed settle at 0/2/10 s; if
  it still fails the manifest is kept and delivery is tried again every
  `DELIVERY_RETRY_SECONDS` (300) up to `DELIVERY_RETRY_LIMIT` (12), then an
  urgent admin alert. These retries are not part of the drain.

## Failures the user should never see (`app.run_job_wrapper`)

- **Auto-retry**: a failed job whose error text is transient (CUDA/OOM, NVENC
  "Generic error in an external library", cublas, Gemini 5xx, "No clips could be
  rendered") is re-queued once after `AUTO_RETRY_DELAY_SECONDS` (30), keeping its
  reservation and transcript checkpoint (`AUTO_RETRY_LIMIT`=1). Content failures
  (no audio, private video, no clips found, policy block) are final. Inside a
  job, `main.py` retries each failed clip once, alone, after a pause, and renders
  clips best-score first.
- **Shutdown is not failure**: when the drain timeout cancels a running job, the
  child is killed and the manifest + reservation are kept, so the next instance
  resumes it. A manifest next to a metadata file means "stopped mid-render" and
  is resumed, not recovered as completed. The drain also waits for the
  deliveries in flight; one cut anyway (drain timeout, killed container) has a
  `stage: delivering` manifest, and the next instance finishes that delivery
  from its first step not done, without running `main.py` again (result
  rebuilt from the dir, reservation kept until settled, never dropped as a
  poison job). Settling and the archive are idempotent.
- `/api/status` returns `queue: {position, ahead, eta_seconds}` while queued; the
  dashboard shows it with a "paid plans skip the line" upsell (paid plans do
  dispatch first: `PLAN_PRIORITY`).
- **Paying moves a waiting video up** (`app.reprioritize_user_jobs`, called by
  the subscription webhook through `billing.register_local_reprioritize` on
  every live upsert). The user's queued heap entries take the plan's priority
  and keep their seq (arrival order inside the new priority); their resume
  manifests are rewritten too, except the ones running here or heartbeated
  elsewhere. A webhook that lands on the other instance of a deploy can only
  rewrite the manifests: the resume scan (`_follow_manifest_priorities`) raises
  queued entries whose manifest says better, reading them only when the shared
  stamp `output/.priority_gen` (bumped by every rewrite) changed. Priorities
  only move up. Running jobs, and the cut of a partial job, are left as they
  are. Top-ups do not move anything: a pack does not change a new job's
  priority either. A paid `invoice.paid` after a lapse (past_due/unpaid ->
  active) moves jobs up and unmarks the library too.
- **Manifest scans run off the event loop.** With thousands of job dirs,
  reading every manifest is seconds of open + json.load, and the API, its
  health check and the queue share the loop: the rewrites, the follow and the
  sweeper's live set read the disk in `asyncio.to_thread` (with a copy of
  `_running_jobs`); only the heap is touched on the loop thread. Scans list
  job dirs with a manifest (`_manifest_names`), never the loose files of
  `output/`. `tests/test_queue_loop_blocking.py` holds the loop to a bound.
- **Re-enqueued from a manifest = the owner's plan now.** A job resumed at
  startup or by the resume scan, or re-queued by auto-retry, takes the better
  of its manifest's priority and its owner's current plan
  (`app._raise_to_owner_plans`, one `metering.live_plans` lookup for all the
  owners, in chunks). That covers a job that was running when its owner paid
  and was cut by a drain, and makes every deploy move up the waiting videos of
  owners who paid before the webhook path existed. A failed lookup keeps the
  manifest's priority. At startup the worker starts only after that lookup,
  so the first job it takes is already ranked by the current plan.

## Admin alerts and the daily digest (`cloud/alerts.py`, `cloud/digest.py`)

`alerts.send_admin_alert(subject, body, urgent=...)` and `alerts.notify(text,
urgent=...)` are the only ways to the admin chat. Only `urgent=True` goes out at
once (Telegram, plus `ADMIN_EMAIL` with SMTP): a dead or per-GB download route
and its recovery, expired YouTube cookies, the paid proxy's daily budget hit,
a job failure rate that is not the users' own videos (at most every 3 h), paid
videos waiting late and their recovery, transcription on the CPU. Everything
else (payments, plans, cancellations, account deletions, free backlog, brake,
output rate, paid proxy use) is held: one JSON line in
`output/.alerts_held.jsonl` (flock), counted by kind in the next daily digest
with the day's figures and the queue's last measurement. The digest goes out
at `DIGEST_HOUR_UTC` (7) from the active instance only. `TELEGRAM_ALERTS=all`
sends every alert on its own again.

## Queue watch (`cloud/queue_watch.py`, Cloud only)

A saturated queue fails nothing, it only starts jobs hours late, so the
failure-rate alert stays silent. Every `QUEUE_ALERT_INTERVAL_SECONDS` (180) the
API measures its queue (`app._queue_watch_snapshot`: waiting jobs paid/free,
oldest wait of each, running vs `MAX_CONCURRENT_JOBS`, jobs finished in the last
hour, the `queue_estimate` wait for a new job) and alerts through
`alerts.send_admin_alert` (the admin Telegram chat, plus `ADMIN_EMAIL` with SMTP)
when (only paid jobs waiting late page at once, the rest goes to the daily
digest):

- a paid job waits more than `QUEUE_ALERT_PAID_WAIT_MINUTES` (10), or
- the oldest free job waits more than `QUEUE_ALERT_FREE_WAIT_MINUTES` (30), or
- more than `QUEUE_ALERT_MAX_QUEUED` (200) jobs wait.

One message on entering, a reminder with the trend at most every
`QUEUE_ALERT_REMIND_MINUTES` (60), one "recovered" once every figure is under
half its threshold for two measurements in a row. `QUEUE_ALERTS_DISABLED=1` is
the kill switch; without `BILLING_ENABLED` or an alert channel it never starts.

With deploys:

- Only the instance that owns `output/.instance` and is not draining measures.
  The incident lives in `output/.queue_watch.json` (non-blocking flock on
  `.queue_watch.lock`), so the new container neither repeats the alert nor
  loses the recovery.
- A wait is read from disk (`app._queue_wait_started`): the `.owner` mtime
  (submission) or the manifest heartbeat, whichever is later, so a job resumed
  after a deploy or auto-retried waits from its last run, not its submission.
  A job raised to a paid priority (its owner paid) is paid from then on, told
  apart by its queue priority, and its paid wait starts at the raise
  (`raised_at` in the manifest and the record; the wait cache is keyed on
  id, attempt and paid-ness).
- While another instance still runs jobs, and for one paid threshold after
  that or after boot, nothing opens or closes: reminders only.
- If the state file cannot be written or read (disk full, read-only), the tick
  goes on from the last state kept in memory, so the incident does not re-open
  and re-alert on every tick.

Two capacity faults ride the same loop, channel and state file (keys `asr`,
`rate`, `rate_samples`), each with alert, hourly reminder and resolved:

- **Transcription on the CPU.** `app._note_job_asr` reads `asr_device` from
  each job's `JOB_CPU` line (last 12 jobs that loaded Parakeet). When the last
  `QUEUE_ALERT_ASR_CPU_JOBS` (3; 0 = off) said `cpu` on a host where
  nvidia-smi answers, it alerts at once (no deploy hold: those jobs are the
  new image's). Never with `PARAKEET_DEVICE=cpu` set or without a GPU.
  Resolved after two jobs in a row on `cuda`; reminders only while jobs keep
  reporting `cpu`.
- **Output rate drop.** Only a queue full (every slot busy, jobs waiting, no
  other instance running jobs, no deploy hold) for a whole hour is judged,
  since the jobs-finished count looks back one hour and is per instance. The
  usual rate is learnt per slot: one sample per such hour, mean of the last 24
  healthy ones (hours under the threshold or during an incident are never
  learnt), nothing judged before `QUEUE_ALERT_THROUGHPUT_MIN_HOURS` (3)
  samples. Alert when the rate stays under `QUEUE_ALERT_THROUGHPUT_DROP_PERCENT`
  (50; 0 = off) of the usual for `QUEUE_ALERT_THROUGHPUT_WINDOW_MINUTES` (30);
  resolved when it is back over halfway to the usual, or the queue is no
  longer full, for two ticks.

## Saturation mode of the free queue (`cloud/queue_mode.py`, Cloud only)

When more free videos arrive than the card renders, one FIFO makes everyone
wait the same hours, the person who signed up a minute ago included. Inert
unless configured: with no slow-lane country and no newest-first threshold the
queue is the plain priority FIFO. `QUEUE_SATURATION_DISABLED=1` turns all of it
off.

- **Lanes.** Order: pro (0) → paid plans (1) → free normal lane (2) → free
  slow lane (3). A job goes to the slow lane only when, at submit, the account
  is on the free plan with no top-up credit and the client's country is in
  `FREE_SLOW_LANE_COUNTRIES` (ISO codes, comma-separated, empty by default;
  the real list lives only in the deployment's env, never in this repo).
  Paid jobs never go to the slow lane; paying moves a slow-lane job up like
  any free one (`_raise_users_jobs`); `_raise_to_owner_plans` only raises to
  paid priorities.
- **Top-up buyers queue as paid.** With the mode on, a free-plan account with
  top-up credit gets priority 1 at submit (`topup` in the record and the
  manifest), and jobs enqueued again from a manifest are raised the same way
  with the plan lookup (`metering.topup_owners`, one batch): it paid, and newest-first and the expiry below only exist under
  the paid priorities, so its video can neither lose its turn nor expire.
- **Country: a local database** (`cloud/geoip.py`). The client address
  (`request.client.host`, from the reverse proxy we run) is looked up in an
  in-memory MMDB: microseconds, no call per request. Default data: the
  `user-country` database of the ip-location-db project (PDDL 1.0, public
  domain: no attribution, no account, no licence key; rebuilt daily, ~8 MB,
  IPv4 + IPv6), downloaded from `GEOIP_COUNTRY_DB_URL` to
  `GEOIP_COUNTRY_DB_PATH` (default `output/.geoip/country.mmdb`, shared by both
  containers, so a deploy does not download it again), checked against the
  published SHA-256 (`GEOIP_COUNTRY_DB_SHA256_URL`) and opened before an
  atomic replace, by one container at a time (flock). Refreshed when older than
  `GEOIP_REFRESH_HOURS` (72), and only while a slow-lane country is set; each
  instance reloads the file when it changes; one without a database looks
  again every minute. The download is bounded in total time.
  `GEOIP_DISABLED=1` stops the loop. Dot entries of `output/` (this
  database, the shared state files, locks) are never swept, capped or purged. No file, a corrupt one, no `maxminddb`, a private / loopback /
  reserved address or no match: unknown country = normal lane, never an
  error. `QUEUE_COUNTRY_HEADER` (empty = off, the default) makes a
  geolocation header win over the database; set it only behind a proxy or
  CDN that sets that header and strips any copy a client sends, or anyone can
  choose their lane.
- **The backlog follows the list.** A lane is decided at submit, so a job
  enqueued again from its manifest (submitted to an earlier instance, maybe
  before the slow lane existed or under another list) would stay in the normal
  lane whatever its owner's country. Once per job and per boot the resume scan
  (`app._move_backlog_to_slow_lane`) looks up the country of each such free
  owner's last recorded request (`evidence.last_ips`, one batch, then the
  local database) and moves the listed ones to the slow lane, heap and
  manifest. Unknown country or a failed lookup = it stays; paid and top-up
  jobs are never looked at, and paying moves a moved job up as usual.
- **Off = folded back.** With the kill switch or an empty country list, a job
  at priority 3 queues at 2 by its submission time: at enqueue, at resume and
  live (`app._fold_slow_lane`, every resume scan).
- **Queue key = submission time.** Heap entries are `(priority, key, job_id)`
  with `key` the job's `submitted_at` (FIFO) or minus it (newest first).
  `submitted_at` and `lane` travel in the resume manifest, so a job enqueued
  again after a deploy keeps its place whatever order `os.listdir` gives. A
  manifest from before these fields takes its `.owner` mtime (written at
  submit) and the normal lane, and is stamped with it on its first resume.
- **Newest first under a jam.** Each free lane's wait is what a job joining its
  back would wait in FIFO (`queue_estimate` over the paid + normal jobs for the
  normal lane, over every waiting job for the slow one). At
  `QUEUE_RECENT_FIRST_MINUTES` (0 = off) that lane serves its newest job first;
  under `QUEUE_RECENT_FIRST_RELEASE_MINUTES` (default half) it is FIFO again,
  so the backlog's oldest go first as soon as it shrinks (at night). Switching
  re-keys that lane in place (`app._rekey_lanes`, one heapify).
- **Brake.** While the slow lane's wait is at least `SLOW_LANE_BRAKE_HOURS`
  (12; 0 = never) it brakes until it falls under
  `SLOW_LANE_BRAKE_RELEASE_HOURS` (default half): a slow-lane job dispatched
  meanwhile renders at most `SLOW_LANE_BRAKE_CLIPS` (3) clips (through
  `CLIP_TARGET_MIN/MAX`, so the ranking stays global and the floor is the
  cap; decided at dispatch, so a job resumed after the release gets every
  clip), and a new slow-lane submission is refused with a 402
  `free_queue_full` before the probe, the reservation and the first-video
  grant (see `billing-and-account.md`).
- **Starved jobs end cleanly.** With the mode on, a free job still queued
  `ACTIVE_JOB_MAX_SECONDS` (24 h) after the latest of its submission, the
  mode's activation (`enabled_since` in the shared state, stamped by the
  first decision and dropped by a boot with the mode off: the jobs already
  waiting at activation get the whole window) and its last run (a drain-cut
  or auto-retried video waits from there, and counts as recent under newest
  first) is ended by the resume scan (`app._expire_starved_jobs`). Nothing
  expires until the activation time is known. It is first claimed on the
  shared disk: a job whose manifest is gone is not claimed (dropped here if
  it finished elsewhere), the `.queue_expired` marker is created exclusively,
  the manifest is read again (a run that started meanwhile hands it back; a
  marker that cannot be removed keeps the job out of the queue until a later
  pass removes it), and only the claimer releases and tells, so the two
  containers of a deploy never both end it; a worker that finds the marker
  at dispatch does not run it. Then: off the heap, `failed` with a line saying why,
  manifest dropped, reservation released (the first-video grant survives a
  released reservation), webhook `job.failed`, no clips-ready email, not a
  pipeline failure, not counted as output by the queue watch. The marker
  makes `/api/status` on the other instance, or after a restart, answer
  `failed` with the reason (never 404) until the dir ages out, and the
  startup recovery never reads that dir as completed. A draining instance leaves its queue to the next
  one. Until then a waiting job is never dropped: resumes that did not run
  count no attempt, the disk sweeps and size caps skip queued jobs (dir and
  upload), and its reservation is live (`now`) for the sweeper.
  The owners of the normal lane's expired jobs get one email per account
  (`app._notify_queue_expired`, a job notice like clips-ready: no API-key
  jobs, spaced `QUEUE_EXPIRED_EMAIL_GAP` seconds apart); the slow lane's are
  not written to, the brake would refuse them again.
- **`/api/status`** ranks the real dispatch order (cached per heap change, not
  per poll) and adds `eta_is_minimum`: true for a job that later arrivals can
  still pass (slow lane, or a lane serving newest first); the dashboard says
  "at least N min" then.
- **Decided by the queue watch.** The modes are decided on the queue watch's
  tick from its snapshot (no loop of their own; it runs for them even with the
  alerts off), shared with the other container through `output/.queue_mode.json`
  under `.queue_watch.lock` (read without it: it is replaced atomically), and
  adopted at boot before the first tick. The brake's alerts go out from the
  decision itself, whatever happens to the incident lock. The
  non-measuring instance follows the file and hands over the refusals it
  made. Every queue alert carries one line per lane (order, estimated wait,
  brake, refusals); the brake switching on or off is an alert of its own. An
  hour with braked jobs in it (and the hour after the release) is never
  learnt as the usual output rate.
- The periodic resume scan reads and rewrites manifests in a worker thread
  (`_resume_candidates`), and GPU admission counts the other instance's jobs
  in one too; only records and the heap are touched on the loop.

## Deploys and running jobs (handover + drain)

Every push to `main` redeploys the API container as a rolling update: the NEW
container starts before the old one stops and both share `output/`, so `app.py`
coordinates them:

- Each instance writes its id to `output/.instance` at startup. An instance that
  sees another id there is the old one and **drains**: it finishes the jobs it is
  running, starts none, and leaves queued manifests on disk.
- The marker line is `<id> <generation>`, the generation being the deploy's
  (`DEPLOY_GENERATION`, else the timestamp at the end of Coolify's container
  name). Only an instance of a newer (or unknown) deploy in the marker makes
  another drain: the old container of a deploy that the kernel killed while it
  drained (host out of memory) and Docker restarted no longer takes the queue
  from the new one. It boots drained, adopts no manifest, keeps every
  reservation on disk out of the orphan refund, and a new instance that finds
  an older deploy's line in the marker writes its own back.
- A running job heartbeats its `.resume.json` every 10 s. The resume scan
  (startup + every 30 s) re-enqueues only manifests nobody heartbeated for 60 s,
  so no job runs twice and none is lost. Max 2 resume attempts, and only a run
  that had started since the last resume counts (`run_started`/heartbeat after
  `resumed_at`): a video that only waited in the queue survives any number of
  deploys. Counting every resume dropped long-queued videos that never ran.
- SIGTERM drains too, up to `DRAIN_TIMEOUT_SECONDS` (840), then hands the signal
  to uvicorn. **Keep it below the deployment platform's stop grace period.**
  `--timeout-graceful-shutdown 15` (Dockerfile) caps the wait for in-flight
  connections; uvicorn's default is unbounded and one open range download can
  keep a drained container alive for the whole grace period.
- `/health/ready` + the Dockerfile `HEALTHCHECK` keep the reverse proxy off a
  dying container (it only routes to `healthy` containers). An instance answers
  503 from the moment it gets SIGTERM, and a booting one gets no traffic until it
  answers. Only SIGTERM flips it, not the marker drain (at that point the new
  container is still booting). The platform health check replaces the
  Dockerfile one with a curl/wget command, so **the image must ship `curl`** or
  every deploy rolls back as unhealthy. The drain keeps serving for
  `PROXY_DRAIN_SECONDS` (20) after the jobs are done so the proxy notices the 503
  before the socket closes, and `HARD_EXIT_SECONDS` (30) after that the process
  is ended outright (an executor thread hung in a network probe would otherwise
  keep the interpreter alive). `/health` stays a plain liveness probe.
- `/api/status` answers from disk for a job this instance never held, so a poll
  landing on either container during the handover is fine.
- **Reservations of live jobs are never swept.** The metering sweeper
  (`metering._sweep_once`, every 15 min) releases `reserved` rows older than
  `STUCK_RESERVATION_HOURS` (3) only when `app._live_reservation_ids` does not
  name them: queued/running here, or any resume manifest on the shared disk
  (the other instance's running jobs, jobs left for the next instance). A
  drain-cancelled job's manifest keeps its reservation whatever the old
  instance's record says. Each live reservation carries when its job last
  moved: now for a job queued here (a long queue never counts), the start of
  the run (`run_started`, stamped at dispatch; not the heartbeat, which a hung
  child keeps beating) for a running one, the last write or heartbeat for a
  manifest nobody holds. One that has not moved for
  `LIVE_RESERVATION_MAX_HOURS` (24) is released as hung. A draining instance
  does not sweep (from there the new one's queue looks like manifests nobody
  took). If the live set cannot be read the pass is skipped. Every manifest
  write is atomic, since a half-written manifest reads as no manifest.
- `main.py` leaves `.transcript_checkpoint.json` in the job dir so a re-run job
  skips the paid transcription (download and Gemini repeat).

Every deploy is a full build plus a handover, so batch small commits (tests,
docs) with the next real change.

## API under CPU pressure

The API is one process (event loop, yt-dlp probes in threads) in the same
container as the jobs. When the host runs out of CPU the loop slows, DB
connections stay checked out longer and the pool fills. Two guards: the
Postgres pool is `DB_POOL_SIZE` 15 + `DB_MAX_OVERFLOW` 15 with a
`DB_POOL_TIMEOUT` of 10 s (the default 5 + 10 with 30 s turned a slow minute
into minutes of 500s), and the owner check of a GET (every status poll)
goes through `cloud/owner_cache.py`: the caller is remembered per credential
for `OWNER_ID_TTL` (600 s) instead of loading the full user each time, and at
most `OWNER_LOOKUP_CONCURRENCY` (8) of those lookups hold a pool connection at
once, so polls can never take the connections login, checkout or the Stripe
webhook need. With the gate full for `OWNER_LOOKUP_WAIT` (3 s) a caller seen in
the last `OWNER_ID_STALE` (1 h) gets its last answer and an unknown one a 503
with `Retry-After`. A ban, a revoked key (dashboard or OAuth revoke) and an
erased account call `owner_cache.forget_user`, so they apply at once.

The duration probe (yt-dlp, pure Python, about a second of CPU under the GIL)
runs in a pool of `PROBE_PROCESSES` (12) spawned processes, not in a thread of
the API process: at 30-50 probes a minute the threads took the GIL from the
event loop and the pool filled even with CPU to spare. What a probe leaves in
`cloud/metering` (quality facts, the static-pool verdict, paid proxy events)
travels back with its result; `PROBE_PROCESSES=0` runs it in a thread. The
pool is sized for waiting: a probe mostly sleeps on the YouTube account's
turn, and 4 processes asleep queued the rest (estimate p50 45 s). The cost
line (`/api/process/estimate`) gives up after `ESTIMATE_PROBE_TIMEOUT` (20 s).


## Clips of a free job

A job's render time grows with its clips (the cut, the reframe and the caption
pass are per clip; only the download, the transcript and the selection are per
job), so the number of clips a free job renders is what sizes the free queue's
output to the hardware. `FREE_MAX_CLIPS` (unset or 0: no cap) caps it at
dispatch (`app._cap_clips_at_dispatch`), through `CLIP_TARGET_MIN/MAX` like the
slow lane's brake and like the user's own `target_clips`: the scoring pass
still ranks every window and the best ones are kept. Only a job that carries
the free-plan mark, was not bought with a top-up and is still at a free
priority when it is dispatched: a job whose owner paid while it waited was
raised and gets every clip. Decided at dispatch, so the jobs already waiting
get the setting of the moment, here and on the remote worker. The job's log
says it (`FREE_CLIPS_LOG`, kept by `log_view`). With the brake on, the lower
of the two caps applies.

The cap is for when people are waiting. With `FREE_QUIET_MAX_CLIPS` set (and
larger), a free job gets that many while the whole free queue is short
(`queue_mode.queue_quiet`): every lane's estimated wait, as the queue watch
last measured it, under `FREE_QUIET_MINUTES` (default 10). No hysteresis on
purpose: it is decided per job, and more clips per job lengthen the queue,
which brings the lower cap back by itself. The measurement has to be recent
(`QUIET_FIGURES_MAX_AGE`); with the saturation mode off or killed nobody
measures and the lower cap stays.

## Frame rate of free jobs

Every pass after the cut (tracking, scene detection, the reframe render,
captions, hook, the watermarked copy) reads the cut, so its frame rate sets
the decoder and encoder work of the whole job. A free-plan job is cut at up to
`FREE_MAX_FPS` (default 30, `0` keeps the source rate): the API puts
`CUT_MAX_FPS` in the job's environment next to `WATERMARK` (and it travels to
the remote worker as a job option), and `ffmpeg_utils.cut_rate_filter` adds
`-vf fps=` to both the GPU and CPU cut. The new rate is the source's divided by
a whole number (60 -> 30, 59.94 -> 29.97, 50 -> 25), so the kept frames are
evenly spaced; a source under 1.5x the cap is left alone. Paid plans keep the
source rate.

Skipping the source's non-reference frames while decoding (`-skip_frame
noref`) was measured and rejected: it saves part of the first read, but the
frames it keeps are unevenly spaced and a quarter of the 30 fps output came
out as repeats (visible judder).

## Self-hosted resource guards

- **Process group.** Every `main.py` job starts in its own session
  (`start_new_session`), and a stop, a timeout (`LOCAL_MAX_SECONDS`) or a
  cancelled run kills the whole group (`app._kill_job_group`), so ffmpeg,
  renderers and range downloads never outlive their job. The remote worker
  does the same before removing its job directory.
- **Free disk.** Without billing, `/api/process` answers 507 while the
  projects disk has less than `MIN_FREE_DISK_GB` (default 5, `0` turns it
  off) free: projects are kept until deleted, so no sweep frees space.
- **Logs.** A finished job keeps its last 1,500 log lines in memory
  (`app._compact_finished_log`).
- **Editor pool.** Editor renders, recuts, reframes, burns, dubbing, zips and
  Thumbnail Studio downloads run on their own thread pool
  (`EDITOR_RENDER_WORKERS`, default half the cores, at least 2), never the
  event loop's default pool that short request tasks wait on.
