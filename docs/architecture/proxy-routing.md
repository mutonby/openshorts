# Download routing and paid proxy accounting (`cloud/proxy_ledger.py`)

## Route order

Downloads go **direct → static ISP proxies (`STATIC_PROXY_URLS`, flat rate) →
per-GB proxy (`PROXY_URL`)**. The duration probe
(`cloud/metering.probe_url_minutes`) follows the same order, with one extra free
step before any per-GB attempt: the fallback clients through a static
(`fallback-static`).

## yt-dlp clients

yt-dlp, its JS solver and the PO token plugin are installed at the exact
versions and sums of `requirements-ytdlp.lock`, and the token provider at the
commit of `BGUTIL_COMMIT` (Dockerfile). Nothing moves on a rebuild: when YouTube
breaks the installed build, raise the version there.

**The client list is explicit and shared** (`yt_clients.py`: `default,mweb` +
the bgutil PO token provider). With account cookies yt-dlp's own defaults are
`tv_downgraded` + `web`, and on a share of videos both come back UNPLAYABLE /
SABR-only, which yt-dlp reports as "Video unavailable" and looks like an IP ban.
`mweb` needs the PO token and the token needs the webpage: **never put
`player_skip: webpage` back.** Every attempt asks for the 1080p format spec (the
old `best[ext=mp4]` spec was itself the 360p progressive file).

## Cookies: first attempt with, second without

The probe carries `YOUTUBE_COOKIES`, like the download does: an anonymous probe
from datacenter IPs gets "Sign in to confirm you're not a bot" in bursts, while
the authenticated request goes through the same IPs. But the **first** attempt
on a route carries the cookies and the second drops them, on the probe as on the
download: with cookies YouTube answers UNPLAYABLE for every client on a share of
videos, while the same video anonymously on the same IP returns 1080p. Without
the anonymous second attempt the probe reads a cookie problem as an IP problem
and escalates to the per-GB proxy, which carries the same cookies and fails
identically.

## When the per-GB proxy is allowed

- The probe reaches it **only** when a static route failed for a reason another
  IP can fix (`static_failure_warrants_paid`: bot-check, 403/429, proxy/network
  errors). Never for a private/removed/members-only video, an uploader's country
  block, or a live stream with no duration (those fail the same on every IP).
- **Never for a non-YouTube URL** (Twitch, Kick, Rumble, product pages...).
  Such a link goes from the server's own address (a connection that never
  came up is tried once more) and then through the statics, stopping at the
  first one that reaches the site. A static whose provider does not carry the
  site answers the CONNECT itself with a 403 (`main.exit_refused`): the next
  static is asked, and that refusal is never read as a proxy without credits
  (`alerts._looks_like_proxy_error`).
- Both probe and download pass `noplaylist`: a `watch?v=X&list=...` or mix link
  is the one video the user was watching; otherwise yt-dlp walks the whole list
  and dies on an entry nobody pasted.
- The probe keeps **every** attempt's error per static route, not the last one:
  the anonymous retry ends in a bot-check by design, and an age-gate from the
  cookie attempt is the real verdict, so it must not be overwritten into an
  escalation.
- A URL that is not one video is refused by path before any request
  (`yt_clients.youtube_non_video_reason`): `noplaylist` does nothing for those.
  That check is an **allowlist** of the paths that carry a video id, not a
  denylist of known bad pages (hashtag pages and legacy `/<vanity>` channel URLs
  slipped through a denylist).
- YouTube can bot-check anonymous requests from every non-residential IP
  **per video** (the same video fails on all of them whatever the client; only
  an authenticated session or a residential IP gets through). So when the probe
  saw every static bot-checked and the paid proxy answer, the job carries
  `DOWNLOAD_SKIP_STATICS=1` (`metering.pop_statics_bot_checked`, also in the
  resume manifest) and `plan_download_attempts` goes straight to the paid
  attempts instead of repeating anonymous hits for the same verdict.
- `PAID_PROXY_DAILY_MB` (default 500) is the hard ceiling: past it the paid
  proxy is dropped from the probe and from every new job's env until UTC
  midnight (`reserve_process_minutes` sets `request.state.paid_allowed`;
  `run_job` checks again when a queued job starts). Thumbnail Studio downloads
  run in the API process and take `allow_paid` / `route_out` from
  `download_youtube_video` instead of the env.
- Do not keep `PROXY_URL` in a local `.env`: every local `main.py` run would then
  bill the per-GB proxy.

## Ledger and alerts

`main.py` prints `PROXY_ROUTE=<json>` after every download (winner, paid bytes
across all attempts including failed paid ones, each free attempt's error);
`app.py` persists it as a `proxy_usage` row at job end and alerts when the paid
proxy carried bytes, folding a burst into one message per 5 min. The table, not
the in-memory monthly counter or the rotating container log, is what answers
"what did this day cost".

The watcher probes the static pool against a real YouTube watch page (playable
markers), not a generic connectivity endpoint: YouTube can refuse the static IPs
while other hosts keep answering. With cookies configured it probes with an
account that is signed in and checks the ytcfg `LOGGED_IN` marker, moving to the
next account when that session is gone; it alerts only when no account is left
signed in (`cloud/alerts.py`).

## Static proxies' fair-usage cap (`cloud/static_proxy_budget.py`)

The static ISP plan is "unlimited" with a fair-usage threshold per subscription
period: past it the plan drops to one connection per IP and every CONNECT gets
`429 Too Many Requests` until the subscription is renewed. That is not a
balance problem and not one site: `alerts._looks_like_static_cap` tells it
apart from the credit/auth signatures, the job alert says to renew, and the
watcher pages on the first probe that sees it (no second strike).

The provider has no usage API for this product, so the count is ours: every
download attempt that went out through a static exit carries `"static": true`
in its `proxy_usage` detail, and the watcher sums those bytes since the period
started. `STATIC_PROXY_PERIOD_GB` (0 = off) is the figure of *that count* at
which the urgent warning goes out, with a non-urgent heads-up at 80 %. The
count misses what never reaches the ledger (early audio track, extraction
requests, free tools), so it reads lower than the provider's dashboard: keep
the setting well below the provider's threshold.

The period start lives in `output/.static-proxy-period.json`
(`STATIC_PROXY_PERIOD_START` seeds a host without one). The watcher restarts it
when the statics answer again after a cap its probe saw (a renewal is what
lifts it). After renewing before the cap was hit, restart it by hand:
`python -m cloud.static_proxy_budget reset` in the API container (without
arguments it prints the current state).

## The account's request budget (`yt_account.py`)

Every probe and every download that sends `YOUTUBE_COOKIES` spends the same
account's budget, and YouTube limits a busy account ("Your account has been
rate-limited by YouTube for up to an hour"). While it is limited every request
with the cookies fails on every route and counts against it again, and the
anonymous attempts are bot-checked on non-residential IPs, so downloads failed
outright.

- **Paced.** `yt_account.request()` wraps each authenticated extraction (the
  metering probe, the quality probe, the download): at most `YT_ACCOUNT_SLOTS`
  (2) at a time on the host, started `YT_ACCOUNT_MIN_INTERVAL` (2 s) apart.
  State is files in `output/`, shared by job processes and both containers of
  a deploy. Fail-open: a slot that never frees is skipped after
  `YT_ACCOUNT_MAX_WAIT`.
- **Per video.** After two "rate-limited" answers
  (`YT_ACCOUNT_ANSWERS_PER_VIDEO`) a probe or a download stops sending the
  cookies for that video: the remaining routes would get the same answer, and
  each one counts against the account. Not after one: the limit is often on a
  single exit IP and the next static route gets the video. The anonymous
  attempts still run.
- **Cooldown.** YouTube limits by degrees: stray "rate-limited" answers among
  requests that work are routine (hours of them on 12-nov-2026 with every
  download succeeding). `YT_ACCOUNT_STRIKES` (6) in a row within
  `YT_ACCOUNT_STRIKE_WINDOW` (180 s), with no authenticated success in
  between, start `YT_ACCOUNT_COOLDOWN_SECONDS` during which nobody sends the
  cookies at all. **Off by default (0)**: it only helps where a download can
  succeed without the account, and in production the anonymous attempts are
  bot-checked on every IP, so a cooldown stopped every download (12-nov-2026:
  a half-limited account went to one success in a hundred). Turn it on only
  with a route that works anonymously.
- **One account, one exit.** A probe and a download start on their
  account's own static route (`yt_account.home_exit`: the account's index
  over the routes as configured), not on a random one. A signed-in session
  that shows up from every address of the pool within seconds does not look
  like a person, and the accounts were being limited far below the request
  rate YouTube lets one through. With more accounts than routes they share,
  as people behind one address do. The other routes are still tried when the
  first fails. Keep `STATIC_PROXY_URLS` in the same order across deploys.
- **Every account resting.** A job's download waits for the first one to
  wake, up to `YT_ACCOUNT_REST_WAIT` (600 s, 0 for none), instead of asking
  the one closest to waking: that one answered "rate-limited" again, and a
  queue of downloads doing it kept every account limited for as long as
  there were downloads to try. Never a download that runs inside the API
  (`may_wait`), and the retry of a limited video is scheduled for when an
  account wakes (`yt_account.all_resting`).
- **Pace for a busy host.** The defaults (2 slots, 2 s apart per account)
  suit one account and a few jobs. With a queue behind several accounts,
  `YT_ACCOUNT_SLOTS=1` and `YT_ACCOUNT_MIN_INTERVAL` of 6 to 8 keep each
  account at a steady request every few seconds instead of bursts when many
  jobs start together; it still leaves room for hundreds of extractions an
  hour per account.
- **Several accounts.** `YOUTUBE_COOKIES_2` .. `YOUTUBE_COOKIES_9` add
  accounts next to `YOUTUBE_COOKIES`. Each video takes the next one in turn
  (`yt_account.Session`, one private cookie file per probe or download), and
  every account has its own slots and pacing. When YouTube answers
  "rate-limited" the video moves to another account that is not resting
  before it counts the answer against `YT_ACCOUNT_ANSWERS_PER_VIDEO`. An
  account with `YT_ACCOUNT_REST_STRIKES` (3) such answers in a row rests
  `YT_ACCOUNT_REST_SECONDS` (900) while the others carry the load; with every
  account resting, the one closest to waking is used, never none.
- **An account YouTube signed out.** When Google rotates a session, yt-dlp
  only warns ("cookies are no longer valid") and every request with those
  cookies goes out anonymous: the statics answer "Sign in to confirm you're
  not a bot" and the video failed on every route while the other accounts
  worked. yt-dlp writes the jar back to the cookie file when it closes, and
  YouTube clears `LOGIN_INFO` from it (the same test yt-dlp's warning uses):
  `Session.signed_out()` sees that after a request, sets the account aside for
  every process until its cookies change (`.yt-account-signed-out-N` holds a
  fingerprint of the cookies it was judged on, so a redeploy with a fresh
  export brings it back), and `Session.move_on()` gives the video to an
  account it has not tried. The probe and the download both do it. While
  another account works the watcher only logs it, no alert; with every
  account signed out, downloads run without cookies and it pages at once,
  then every 2 h.
- **Age-restricted videos.** YouTube opens them only to an age-verified
  account ("Sorry, this content is age-restricted ... provide more info so we
  can be sure you're an adult"; anonymous: "Sign in to confirm your age").
  `yt_account.is_age_gate` + `Session.age_gated()` move the video to an
  account it has not tried (awake first), with no strike against the one
  that refused: it is fine for every other video. The probe and the download
  both do it. With every account tried, the download stops there, before the
  per-GB proxy, and prints `main.AGE_RESTRICTED_MESSAGE` (download it and
  upload the file); unless an account was only rate-limited, in which case
  the job waits for the cooldown like any limited download.
- **An account served protected formats only.** YouTube answers some
  signed-in accounts "This video is DRM protected" for every video, for hours.
  Every job that drew that account then failed on each route, and the
  anonymous fallback only met the bot check. `yt_account.is_drm` +
  `Session.drm_refused()` move the video to an account it has not tried
  (awake first) and count the answer against the one that gave it, like a
  limit: enough of them in a row rest it, a request that works clears them.
  A video protected for everybody ends once every account said so. The probe
  and the download both do it.
- **One probe per submission.** The quality gate reuses what the metering
  probe just learned (`metering.probe_facts`) instead of asking again.
- **The download starts from the probe's answer.** The probe and the
  download asked YouTube the same thing minutes apart (the formats and their
  media links), each with the account's cookies. With the download cache on,
  the probe keeps yt-dlp's sanitized result per video id
  (`source_cache.info_put`, `<id>.info.json`) until 15 minutes before the
  first of its media links expires (they carry their own `expire`, about six
  hours), and `main._stored_extraction` hands it to the download, which then
  asks nothing of the account: for a whole download and for a ranged one
  alike, and for another user's job on the same video too. Media links are
  bound to the address that asked for them, so it is used only through the
  same exit (`source_cache.route_key`: a digest, the proxy URL with its
  credentials is never written) with the same client list, and never from
  or on the per-GB proxy, whose exit changes. A kept extraction that does
  not download is dropped and the usual attempts run as if it had never been
  there; that failure is a media request, not one of the account's.
  `SOURCE_CACHE_INFO=0` turns it off.
- **No probe for a submission that cannot be queued.** The cost line
  (`/api/process/estimate`) runs when a link is pasted, before any submit. An
  account the slow lane's brake refuses on submit (`app._slow_lane_of` and
  `queue_mode.brake_active`) gets no estimate and no probe: those probes were
  a large share of the accounts' requests while the brake was on, for jobs
  that were then refused. A length the account already has cached is still
  shown.
- **Wait, not fail.** A download that failed only because of the limit prints
  `YT_ACCOUNT_LIMITED`; `app._schedule_auto_retry` puts the job back in line
  for when the cooldown ends, up to `YT_LIMIT_RETRIES` (3) times, on a counter
  of its own. The user sees "YouTube is limiting downloads right now".


## Ranged downloads cut short (`main.ranged_cut_short`)

A ranged fetch (source far longer than the paid minutes) is ffmpeg reading
each stream in one long HTTP request. A connection dropped mid-stream ends
the input ("Error during demuxing: Input/output error") while ffmpeg still
exits 0, so the attempt used to "succeed" with the first minutes only.
- With the source's duration known, the file is checked against the range
  (`ranged_cut_short`, more than `RANGED_SHORTFALL_SECONDS` short):
  `RangedDownloadCutShort` retries once on the same route; cut short twice (a
  reused extraction counts as the first), the part that came in is kept and
  no other route, nor the per-GB proxy, is tried. The job is then billed for
  that part (`app._trim_to_downloaded_source`), and the attempt is recorded
  with `short` in the route line.
- ffmpeg is not told to reconnect (`-reconnect`..). A stream the site keeps
  ending is resumed a few MB at a time, far below playback speed: the fetch
  then lasts the best part of an hour, and every such job holds its
  preparation here and the slot of the worker waiting for its source. A
  dropped stream ends the fetch and the check above deals with it.
- A ranged fetch has a time and a speed limit (`main.RangedFetchGuard`):
  past `RANGED_FETCH_MAX_SECONDS` (300), or once it brings in less than
  `RANGED_FETCH_MIN_KBPS` (100) over a minute, ffmpeg is interrupted (SIGINT,
  so it closes the file it was writing) and the part that came in is kept at
  once, as `short` and `slow` in the route line. It is not fetched again: a
  slow route is slow again. Some exits pace those long reads far below
  playback speed for stretches of the day; without the limit the slow fetches
  pile up, every slot waits on one, and paid jobs queue behind them. `0`
  turns a limit off. An ffmpeg that ignores the interrupt is killed and the
  attempt fails like any other.


## Links of other sites (`generic_source.py`)

A link that is not YouTube (a direct file, a page the generic extractor
reads, Vimeo, Twitch..) is fetched by yt-dlp's own downloaders only
(`ssrf_guard.native_fetch_only`, `external_downloader: native`): a download
handed to ffmpeg resolves names, follows redirects and reads playlists where
the connect-time guard cannot see. So it is never ranged; a stream only
ffmpeg could read (a live HLS, rtmp) is refused, and the user is told to
upload the file.
- With a cap on the minutes (`SOURCE_CAP_MINUTES`, `MAX_SOURCE_MINUTES`, an
  in-API `cap_minutes`) the fetch stops at a byte budget,
  `GENERIC_SOURCE_MBPS` (40) times those seconds (`generic_byte_budget`), or,
  for a muxed stream in fragments of known length, once it holds those
  seconds. The part that came in is remuxed locally and cut to the cap
  (`keep_capped_part`); one that does not play on its own (an mp4 whose index
  comes at the end) is refused.
- Whatever such a link brought in is opened only as a plain media container
  (`ssrf_guard.assert_plain_media_file`, no network) before anything else
  reads it: a playlist or manifest dressed as a video is refused unread.
- Of the infrastructure the guard lets through, such a fetch reaches only its
  own route's proxy (`ssrf_guard.exempt_only`), never the PO-token provider.
  Everywhere, a configured host is let through on its own port only.


## Download cache (`source_cache.py`)

Many users clip the same popular YouTube videos within hours of each other,
and every repeat used to spend a request of a YouTube account at submit (the
metering probe) and again at download. With `SOURCE_CACHE_DIR` set (off when
empty; Cloud points it at `output/.source_cache`) a video is asked for once:

- **Keyed by the YouTube id** (`source_cache.video_id`: watch, youtu.be,
  shorts, live, embed; never `/clip/`, never another host). The rest of the
  URL (`t=`, `si=`, `list=`) does not matter: the probe and the download give
  yt-dlp the plain watch link of that id (`source_cache.canonical_url`).
- **The source.** `main.download_youtube_video` takes a fresh entry before
  any network call: hard-linked into the job dir (one inode, a copy only
  across filesystems), and the job prints `PROXY_ROUTE` with winner `cache`,
  so `proxy_usage` counts the hits. A miss holds the id's lock
  (`source_cache.claim`) while it downloads, so jobs on the same video wait
  for that one download (`SOURCE_CACHE_WAIT_SECONDS`, 900, then they download
  anyway). Only a whole source over a free route is kept
  (`is_whole_free_download`): never a ranged fetch (just the paid minutes)
  nor one won on the per-GB proxy (720p). Only a job's download
  (`use_cache=True`) uses it: the API's in-process downloads (Thumbnail
  Studio) run on a shared executor that must not wait on another job's lock. The job's own cut (`cap_source_duration`)
  replaces its file with `os.replace`, so the cached copy stays whole.
- **The transcript.** Stored next to the source after a job transcribes that
  very file (same inode or same size, so never a cut one) and reused for the
  same length (±0.5 s) and the same `TRANSCRIBE_BACKEND`.
- **The probe.** `metering.probe_url_minutes` answers from `<id>.probe.json`
  (length and best height, which also feeds `probe_facts` for the quality
  gate) and records every YouTube probe there. A video's length does not
  change; a video made private meanwhile fails at the download as before.
- **Bounded.** An entry lives `SOURCE_CACHE_HOURS` (48) from when it was
  stored; past `SOURCE_CACHE_MAX_GB` (150) the least recently used go first
  (`prune`, on every store). A source over `SOURCE_CACHE_MAX_ENTRY_GB` (4; 0
  for no limit) is not kept: a handful of many-hour streams of tens of GB
  each filled the cache and pushed the ordinary sources out within the hour. It is a dot entry of `output/`: never served by
  `/videos` (dot segments are refused), never swept, and not counted by the
  output size cap (`app._output_jobs_size`), which could only purge finished
  jobs for room it is not allowed to free.
- Public video files keyed by id, no user or job attached. What is read back
  is data: the title becomes a file name only through `source_cache.sanitize`
  and a basename. Fail-open: any error is a miss and the job downloads.

## Light source for free jobs (`light_source.py`, `FREE_LIGHT_SOURCE=1`)

Free jobs are nearly all of the download traffic, and each fetched its whole
source at up to 1080p to deliver a few clips of under a minute. With
`FREE_LIGHT_SOURCE=1` the API sets `LIGHT_SOURCE=1` on a free YouTube job
(never an upload) and main.py:

1. downloads a light copy (`LIGHT_SOURCE_HEIGHT`, 360p, plus the usual m4a
   audio) through the usual routes. It is the job's `source_video`: the
   transcript, Gemini's pick, the vision pass, scene probabilities, billing
   and the editor's preview all read it as they read the whole file;
2. once the clips are picked, fetches a window around each
   (`LIGHT_WINDOW_PAD` seconds each side, near windows merged) in full
   quality: byte ranges of the DASH video stream located with its own segment
   index (`sidx`), through the same exit and from the same extraction as the
   light copy (or the probe's kept extraction for a cached light copy), so no
   account request is spent. A video answered with no DASH stream over plain
   HTTP (only the 360p progressive one and HLS) gets its windows from the HLS
   media playlist instead: the whole MPEG-TS segments covering each window,
   placed on the source timeline by the playlist's durations and checked for
   length and frame count (`parse_m3u8`, `fetch_window_hls`). The per-GB
   proxy stays at 720p;
3. muxes each window with its stretch of the light copy's audio and cuts every
   clip from its window. The layout choice and the burned-subtitle check
   sample their frames from the windows (12 at 1024px), not from the light
   copy.

The windows' bytes are a `light-windows` attempt in `PROXY_ROUTE` (with
`static`, so the statics' budget counts them). Whatever fails (no index, a
dead link, a short read) falls back to the whole download: a job never fails
because of this. A whole copy already in the download cache wins over a light
one; a cached light copy is taken only while the probe's extraction is there
to fetch its windows with (else a fresh light copy is cheaper than the whole
download the windows would fall back to). Light copies live in their own subdirectory of the cache
(`source_cache.fetch_light`/`store_light`, a quarter of the size cap) and are
never taken for a whole source.

A partial job (the first minutes the balance covers, or a stretch picked in
the dashboard) runs light too, while the video is at most
`LIGHT_PARTIAL_MAX_RATIO` (5) times the minutes read up to the stretch's
end: past that, the ranged fetch of the whole-quality stretch is cheaper than
a light copy of the whole video. The light copy is fetched whole (never
ranged) and cut like any source; a stretch that starts past 0 is cut by
re-encoding (`cap_source_duration(exact=True)`) so that the copy's 0 is that
source second exactly. Clips, windows and the plan stay in the copy's times;
the stream is read at those times plus the start (`fetch_light_windows`
`offset`, kept in `.light-handle.json` for a worker's job). A window may start
a few seconds before 0 (its segment began before the stretch): that lead is
silent. The fallback download is cut the same way, exactly.

The editor cuts a light job's edits from the window holding them
(`app._light_edit_source`); an edit that leaves the windows gets a 409.
Remote workers: see docs/architecture/remote-worker.md ("Light-source jobs").
