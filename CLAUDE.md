# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenShorts is an AI-powered vertical video generator that turns long YouTube videos or local uploads into short 9:16 clips for TikTok, Instagram Reels and YouTube Shorts. Google Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`, overridable with `GEMINI_MODEL`) picks the viral moments and writes the titles. It ships as self-host (BYOK) and as a Cloud edition (`BILLING_ENABLED`, code under `cloud/`).

## Development Commands

```bash
docker compose up --build        # full stack: backend :8000 (FastAPI), frontend :5175 (Vite proxies the API)

cd dashboard && bun install       # Bun 1.5
bun run dev                      # dev server with HMR (:5173)
bun run build                    # production build (CI runs this)
bun run lint                     # bun lint, reads eslint.config.js, --max-warnings 0
bun run smoke                    # after build: opens #/app, #/login, #/ in headless Chrome (CI runs it; CHROME=... locally)

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
pytest tests/test_foo.py -q      # fast targeted test while iterating
pytest tests/ -q                 # full suite without the heavy ML stack (CI runs pytest tests/ -v)
```

## Pipeline

Ingest (yt-dlp or upload) → transcription (word timestamps) → scene detection → Gemini picks moments (15-60 s) → FFmpeg cut → vertical reframing → effects/subtitles → hook overlay → optional ElevenLabs dubbing → S3/R2 backup → optional social posting via Upload-Post.

## Key Files

- `main.py`: core processing (transcription, scene detection, clip extraction, reframing). Runs as a child process per job.
- `app.py`: FastAPI server, job queue, REST endpoints, deploy handover/drain.
- `clip_selection.py`, `layout_picker.py`, `reframe_v2.py`, `split_layout.py`, `screencast_layout.py`, `camera_inset.py`: moment picking and layouts.
- `editor.py` (Gemini FFmpeg effects), `pro_mode.py` (talking-head re-edit), `hooks.py` (hook overlays), `subtitles.py` (SRT/ASS, burning), `translate.py` (ElevenLabs dubbing), `thumbnail.py`.
- `mcp_server.py`, `mcp_stdio.py`: MCP over HTTP and stdio.
- `cloud/`: auth, API keys, metering, billing, lifecycle emails, account erasure, autopilot, proxy ledger, alerts, queue watch.
- `dashboard/src/App.jsx`: main React component. `dashboard/vite-plugin-seo.js` + `dashboard/seo/`: build-time SEO pages, sitemap, llms.txt. `dashboard/seo/data.js`: single source of truth for pricing/pipeline/competitor facts.

## Subsystem reference (read before touching)

- SEO pages, free tools, attribution → `docs/architecture/seo-and-tools.md`
- Layout picker, reframing modes, hook grounding → `docs/architecture/layouts-and-reframing.md`
- Clip count, silent-footage fallback, local LLM, xAI routing with Gemini fallback and its spending guard → `docs/architecture/clip-selection.md`
- Thumbnail Studio → `docs/architecture/thumbnails.md`
- Pro mode (talking-head re-edit, per-clip switch) → `docs/architecture/pro-mode.md`
- API endpoints, API keys, MCP, OAuth, webhooks → `docs/architecture/agent-access.md`
- Autopilot → `docs/architecture/autopilot.md`
- Free-plan watermark (served `wm_` copy, unmark on upgrade) → `docs/architecture/watermark.md`
- Quota wall, free overflow, lifecycle emails, cancel flow, survey, GDPR erasure, paid-source archive, support-ops API → `docs/architecture/billing-and-account.md`
- Concurrency/VRAM, auto-retry, deploy handover and drain → `docs/architecture/jobs-and-deploys.md`
- Download routing, yt-dlp clients, paid proxy ledger → `docs/architecture/proxy-routing.md`
- Remote CPU worker (second host renders free jobs) → `docs/architecture/remote-worker.md`
- Multiprocess API (engine + front processes, status snapshots, shared cache epoch) → `docs/architecture/multiprocess-api.md`

## Hard rules

**SEO / site**
- Keep `seo/landing-fallback.js` in sync with `Landing.jsx`. Never add a static `public/sitemap.xml` back: `vite-plugin-seo.js` generates it.
- Standalone pages are emitted as flat `.html` files (directories make nginx 301 and break canonicals).
- When editing pricing anywhere, edit `seo/data.js` too. Never say "OpenShorts is free" without the Cloud price next to it.
- `/gta-5-clips`, `/gta-6-clips` and `/platforms/twitch` state the silent-footage thresholds and stretch sizes: change their copy if that behaviour changes.

**Free tools**
- The youtube-transcript tool uses `STATIC_PROXY_URLS` (or direct) only, **never** `PROXY_URL`. A static route returning zero formats and zero captions is degraded, not "no captions".

**Layouts and rendering**
- `layout_picker` sends 12 frames at 1024px and asks for a closed choice, never the video and never a measurement.
- `layout_picker.apply()` only adds options: an explicit user choice is never turned off by the model.
- A source that is already vertical skips the picker and classifier and renders TRACK.
- SPLIT captions need ASS with `{\an5}` per word event on the seam; SRT cannot do per-stretch alignment. Preserve `layout_ranges` through recut (`layout_ranges.remap`).
- Mouth activity is normalised per speaker before comparing (`normalise_activity`).
- The reframe render runs in one GPU pass (`gpu_render` + `osrender/`) built from the scenes' own filtergraphs: a layout graph that `gpu_render.layers_from_graph` cannot read silently renders through ffmpeg, so keep new layouts to crop/scale/gblur/overlay/vstack/pad and run `tests/test_gpu_render_equivalence.py` on a GPU. After editing `osrender/src/kernels.cu`, regenerate `kernels.ptx` (see `osrender/README.md`).
- The hook + captions (+ `wm_`) burn runs on the card (`gpu_burn` + `osrender burn`) and its pictures must stay byte-identical to the ffmpeg graph it replaces: a change to the hook overlay, the `ass` caption filter, `main.watermark_filter` or the burn kernels runs `tests/test_gpu_burn_equivalence.py` on a GPU. A filter `gpu_burn` cannot read burns with ffmpeg.
- Pro mode (`pro_mode.py`) renders frame by frame on the CPU: always through `pro_mode.run` (own process, host slot), never inside the API or a job thread, and `PRO_MODE=auto` stays opt-in. The pro file is a `recut_` with its `recipe`; never a new filename prefix.
- Canonical files are always clean; the free-plan mark exists only on the served `wm_` copy (`main.mark_delivery` / `app._deliver`). While a job has `.marked`, `/videos` refuses its clean deliverables. On this host's free jobs the clean captioned twin may be only a recipe (`clean_twin.py`): code that opens a free clip's clean twin calls `clean_twin.materialize` first.
- The R2 bucket is public: a job's files other than the served `wm_` copy are written under its private folder (`cloud/storage.job_key`, never a hand-built `users/<uid>/<job>/<name>`), read with `find_job_file` and deleted with `job_file_keys`. Nothing the dashboard sends (project state, `/api/render`'s `videoUrl`) may point a marked clip at an unmarked file.

**Clip selection**
- The scoring pass ranks every window (global top N), never "choose up to K per batch". The `min_clips` floor is enforced in code.
- `get_visual_clips` is the only stage that sends Gemini the video; past `VISION_SEGMENT_SECONDS` it watches near-equal stretches (`vision_segments`), never one upload of the whole source.
- A text call routed to xAI (`llm_route`) always has its Gemini call as the fallback in the same call, with the same prompt and schema; nothing with frames, images, video or search grounding is routed. `LLM_ROUTE_*` default to `gemini`.

**Jobs, GPU, deploys**
- Call `transcribe_backends.release_models()` after any ASR (job processes and in-API transcriptions alike). Size `MAX_CONCURRENT_JOBS` by free VRAM first.
- `DRAIN_TIMEOUT_SECONDS` must stay below the deployment's (Coolify) stop grace period. The image must ship `curl` for the platform health check.
- With `API_FRONT_WORKERS` > 0 the API is one engine (`app.py`, the only process with jobs/queue in memory) plus N front processes (`front.py`). A front serves only `front_proxy.serves_locally` routes, which must reach none of `app.py`'s module-level state (a test walks them); everything else is proxied to the engine. A per-process cache that a forget must clear calls `owner_cache.bump` (shared `CACHE_EPOCH_FILE`). Boot-time schema steps never take a table lock when the change is already there.
- Admin alerts go through `alerts.send_admin_alert` / `alerts.notify`, never `send_telegram` directly: `urgent=True` only for what needs someone now (route down, cookies, bulk failures, paid jobs late, the AI provider refusing the account: `alerts._looks_like_ai_account_error`); the rest is held for the daily digest. Never an email address or video title in an alert (`alerts.user_ref`).
- Work a request does on a finished clip runs through `app._run_edit`, and a request's wait for an outside service through `app._run_for(owner, ..., remote=True)` (threads of their own, turns per account), never on the event loop's default threads, which start the jobs.
- The image takes nothing unpinned: base images by digest, packages from the locks, any other download by version and sum (`tests/test_image_pins.py`). yt-dlp is raised in `requirements-ytdlp.lock`.
- A drain-cancelled job keeps its manifest and reservation and is resumed, never marked failed or completed.
- The disk sweeps and size caps delete only what `_job_is_active` / `_upload_is_live` call dead: a submission counts as live from its `_begin_job_dir` (source still streaming in) and an agent upload slot until it expires.
- The remote worker gets job options, the source and the transcript and scene probabilities this host prepared for it (`PREPARE_TRANSCRIPT`, `PREPARE_SCENES`), never a credential, and writes only plain non-dot output files into its job's directory (`remote_worker.job_options`, `safe_relpath`); a hook recipe travels under a plain name and the API writes the dotfiles itself after reading it as numbers (`remote_worker.adopt_recipe`). A remote job holds no GPU slot (`_local_running`); new per-job state it needs lives as files in the job dir, not in memory.
- A worker that says it downloads (`WORKER_DOWNLOADS`, its operator's own `YOUTUBE_COOKIES`..) is given the link instead of the source, only for a site of `remote_worker.safe_link`, and sends what it fetched back with the clips; a link it cannot fetch comes back as `no_source` and runs here, never counted by the breaker. It offers to fetch per claim, for `WORKER_DOWNLOAD_SLOTS` jobs at a time, never one per slot. An account is configured on one host only.
- Whatever is read back from a job directory (recipes, metadata, sidecars, subtitles, log lines) is data from possibly another machine: numbers as numbers, text as text, never pasted into an ffmpeg filter graph, a path or markup. A filter string that is not a plain chain of `editor._ALLOWED_FILTERS` is not run.
- A path with an apostrophe never goes into a filter graph (`ffmpeg_utils.escape_filter_value` raises): names made from an upload or a title lose it at the door, and a file whose name came from outside is burned through a copy named here (`clean_twin.materialize`).

**Download proxies**
- Route order is direct → static → paid (per-GB `PROXY_URL`). Never use the paid proxy for non-YouTube URLs, nor for failures another IP cannot fix (`static_failure_warrants_paid`).
- A non-YouTube link stops at the first static that reaches the site; only a static that refuses the tunnel (`main.exit_refused`) passes it to the next one, and that refusal is never a credits alert.
- The probe also carries `YOUTUBE_COOKIES`, like the download does; first attempt with cookies, second anonymous, on probe and download alike.
- Keep the explicit `yt_clients.py` client list; never put `player_skip: webpage` back. `noplaylist` always; non-video URLs refused by an allowlist.
- Every yt-dlp extraction that sends `YOUTUBE_COOKIES` takes its cookie file from a `yt_account.Session` (one of the configured accounts, `YOUTUBE_COOKIES_2`.. add more) and runs inside its `request()`, and none is sent while `yt_account.cooling_down()`: each account's budget is shared by every probe and download. A failure that is only the account limit is retried after the cooldown (`YT_ACCOUNT_LIMITED`), never reported as a broken video. An age-restricted refusal moves the video to another account (`Session.age_gated`), never to the paid proxy; so does "DRM protected" said to an account (`Session.drm_refused`), which also counts against it. An account whose session YouTube ended (`LOGIN_INFO` gone from the jar a request wrote back, `Session.signed_out`) is set aside for every process until its cookies change, and the video moves on (`Session.move_on`).
- An account's requests start on its own exit (`yt_account.home_exit`), never a random one, and with every account resting a job's download waits (`wait_for_awake`, `YT_ACCOUNT_REST_WAIT`) instead of asking a resting one; a download inside the API never waits.
- A probe's extraction is kept until its media links expire and the download starts from it (`source_cache.info_put`, `main._stored_extraction`): only through the same exit (`route_key`, never the proxy URL on disk) and client list, never the per-GB proxy, and a failed one falls back to the usual attempts.
- A ranged fetch (source far longer than the paid minutes) is never resumed (`-reconnect`) and always runs under `main.RangedFetchGuard` (time and speed limit, ffmpeg interrupted, the part kept and billed as such): one that crawls holds a slot here and the worker waiting for its source.
- A YouTube video is fetched once per `SOURCE_CACHE_HOURS` (`source_cache.py`: source, transcript and probe by video id). Only whole sources over a free route go in (never ranged, never the per-GB proxy's 720p); a new dot entry of `output/` that holds data stays out of `app._output_jobs_size`.
- A light-source job (`light_source.py`) renders every clip from a full-quality window, never from the light copy: the layout choice and the burned-subtitle check sample the windows, the editor cuts from them (`app._light_edit_source`, 409 outside), and anything that fails falls back to the whole download. The light copy stays the job's `source_video` (billing, transcript, preview); a light entry of the download cache is never taken for a whole source. Never for an upload (`-i` with `LIGHT_SOURCE` means a worker's light job); a worker gets a light copy only if its claim said `light_windows`. A partial job's light copy is cut exactly when its stretch starts past 0, and its windows are read at the copy's times plus that start (`offset`). A video with no DASH stream gets its windows from the HLS segments that cover them (`fetch_window_hls`).
- `DOWNLOAD_SKIP_STATICS` only when the probe saw every static bot-checked. `PAID_PROXY_DAILY_MB` is the hard daily ceiling. Never keep `PROXY_URL` in a local `.env`.

**Agent access**
- MCP stdio: swap `sys.stdout` for stderr **before importing `app`**, and enter the app lifespan.
- Webhook URLs go through `security_utils.assert_public_url` at submit AND at delivery.
- Self-host has no login: `local_origin.LocalOrigin` answers the dashboard, programs and local pages, not the page of another web site (`SELF_HOST_ORIGINS` lets one in).
- A webhook is sent only by `app._post_webhook` (inside `ssrf_guard.guarded()`, no redirects). A URL handed to ffprobe/ffmpeg is first resolved by `ssrf_guard.final_public_url` and probed with `-max_redirects 0` and a format whitelist: those binaries resolve on their own, out of the guard's reach.
- `/api/source/{job_id}` and the on-disk owner check answer only for a uuid job id with an owner: a pending upload (`pending_<slot>_`) or an ownerless directory is a 404, never a fallback to "no owner, so open".
- A new secret env var joins `app.CHILD_ENV_DENYLIST` (a test lists the ones `cloud/` reads): job processes parse user media and get none of them. It joins the list in `bin/confined` too (a test keeps both equal); a new program that opens user media starts through `confine.confined()`, and code that runs inside the API never opens a user's video with OpenCV or PyAV (`frame_sampler.read_apart`, `upload_media.picture_seconds`, `transcribe_backends._whisper_audio`).
- A page or picture read from a user's link stops at a size (`ssrf_guard.fetch_capped`).
- A new route that takes a file joins `body_limit.UPLOAD_PATHS`; every other body stops at `REQUEST_BODY_MAX_MB`. yt-dlp is given `source_cache.canonical_url(url)`, never the submitted link, wherever its answer is kept.
- API-key auth can never manage keys, consent to OAuth, touch billing or delete the account (`get_session_user_required`). OAuth tokens are ordinary `osk_` keys that carry their scope (`cloud/scopes.py`): a new MCP tool endpoint joins `_MCP_ROUTES`.
- Cloud `/videos` and `/thumbnails` answer only to a signature, the owner's media token or the owner's credentials (`app._authorize_media`). A `/videos` request is sent to storage (`cloud/media_redirect.py`) only for the owner's own browser and only for a file a `user_videos` row names: never a free job's clean twin, never in exchange for a signed link alone; an edit that rewrites a file calls `hold` before and `forget` after its archive. Any media URL handed outside the dashboard (MCP, webhook, API) goes through `_signed_media_url` / `media_auth.sign_absolute_url`; a new job-like directory writes `.owner`.
- The Google callback redirects with a single-use code bound to the dashboard's `cc` challenge, never the session JWT (`/api/auth/exchange`).
- Agent feedback (`send_feedback`, `cloud/agent_feedback.py`) is stored scrubbed and with no user on the row; its text is untrusted and never goes into an alert, an analytics event or a prompt. The MCP suggests reporting only on a 5xx or a tool that raised, never as a command.
- yt-dlp and server-side scrapes run inside `ssrf_guard.guarded()`: redirects and DNS answers are checked at connect time, not only the submitted URL. A link that is not YouTube is never fetched by ffmpeg or another program (`ssrf_guard.native_fetch_only`, never ranged: a capped one stops at `generic_source`'s byte budget) and is opened only as a plain media file (`assert_plain_media_file`); ffprobe reads a link only through `ssrf_guard.local_relay`. The guard's allowlist is (host, port) pairs.

**Billing, account, privacy**
- GDPR erasure order is fixed: Stripe cancel (abort on failure) → R2 purge → one DB transaction over `USER_OWNED_TABLES`. Never via API key. Every new table referencing `users.id` joins `USER_OWNED_TABLES` (a test enforces it).
- A paid job's source goes to R2 only under `users/<uid>/<job>/source/` with a random name (`cloud/source_archive.py`): never restored with the project, deleted after `SOURCE_ARCHIVE_DAYS` by the daily sweep, and read back only through `_archived_source` / `_locate_or_fetch_source` after the owner check. A change to its retention changes `docs/compliance/retencion.md` and the privacy policy in the same commit.
- Coupon ids and promotion codes live only in env / Stripe, never in this repo.
- An uploaded video is read only as the copy `upload_media.normalize` wrote (single-file container, `-protocol_whitelist file`, `UPLOAD_MAX_PIXELS`), and a local file is billed and cut by `upload_media.media_seconds` (its packets), never by its header alone. Uploads carry `SOURCE_CAP_MINUTES` like URL jobs.
- Cancel and churn alerts carry the reason and rating, never the user's free text. Deletion reasons are a closed list.
- `reserve_process_minutes` never reserves more than the balance, whatever the client asks; the source cut travels in the resume manifest.
- Posting to socials is part of the paid plans, and so is connecting them: `/api/social/connect` answers a free account with a 402 `connect_requires_plan` (`social_profiles.require_paid_plan_to_connect`; bought minutes count as paid), and a free account that connected before that gets `FREE_SOCIAL_POSTS` posts in total (`app._claim_free_post`, ledger rows that survive restarts), then a 402 `post_requires_plan`. Both open the plans modal. Every endpoint that posts through the managed Upload-Post account claims a post, and every one that opens its connect page checks the plan.
- Lifecycle/commercial emails go through `emails.send_commercial_email` (opt-out + unsubscribe headers), once per account per kind.
- The support-ops API (`cloud/support_ops.py`, `/api/support-ops/v1`) is 404 unless its keys are set, never emails the customer, never calls Stripe and writes only the account in the path; every write is a dry run unless `dry_run: false` + ticket, and returns a `before` that `restore` can write back. A banned account (`users.ban_reason`) authenticates as nobody.

**Public repo**
- This repository is public: no hosts, IPs, server paths, production metrics, business figures or customer data in code, comments, docs or commit messages.
- The free slow lane's countries (`FREE_SLOW_LANE_COUNTRIES`) live only in the deployment env: tests and docs use user-assigned codes (`XA`, `XB`), and no user-facing text names a country or region (`cloud/queue_mode.py`).

## Comments stay true (every feature, every fix)
- When you change behaviour, reread the comments, docstrings and docs that describe it (same file, callers, and a search for the old name or number). Fix or delete the stale ones in the same commit.
- If a comment and the code disagree, find out which one is wrong before you edit either.
- Comment only what the code cannot show: a platform limit, an odd case, why the obvious way fails. Do not restate the next line or tell change history (git has it).

## CI: a green pipeline closes the task, not the push

- Before pushing, run locally what CI runs: `pytest tests/ -v` and `bun run build` (+ `bun run lint`) in `dashboard/`.
- After every `git push`, wait for the commit's workflow and confirm it is green: `ci-wait` if available, or `gh run watch $(gh run list -c $(git rev-parse HEAD) -L1 --json databaseId -q ".[0].databaseId") --exit-status`.
- If it is red: fix, push, check again. Never report the task as done with a red CI.
- Every push to `main` redeploys the API; the dashboard app redeploys only when the push changes `dashboard/`. Batch small commits (tests, docs) with the next real change when possible.
