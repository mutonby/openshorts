# Clip selection

## Review candidate moments before rendering

On a self-hosted installation, send `review_candidates: true` to
`POST /api/process`. The dashboard has this option on by default. The first
stage picks candidates and examines source stills and the words spoken inside
each candidate. It rates the hook, action, reaction, clarity and payoff and can
return fewer clips or an empty review. A weak moment is dropped. An uncertain
moment keeps a neutral title and is flagged for manual review. When the visual
check is unavailable, the dashboard can still preview transcript suggestions.
The same event description goes to TikTok and Instagram, and the title and
opening overlay describe that event.

Poll `GET /api/status/{job_id}` for `status: "review"`. Its result includes
candidate IDs and time ranges on the retained source. If an explicit section
was selected, `source_offset` gives its start on the original timeline. Review
does not occupy a worker slot. The review survives a restart while its source
and job directory are retained.

Send `{"candidate_ids":[2,4]}` to
`POST /api/jobs/{job_id}/render-candidates` to render those moments. The second
stage reads the previously saved timestamps and transcript and uses the same
local source file. It skips download, speech recognition and moment picking.

## How many clips a job returns (`clip_selection.py`, `main.get_viral_clips`)

The count is not a setting, it is derived. `get_viral_clips` builds ~90 s scoring
windows over the transcript, scores them in batches, shortlists the best
`shortlist_target` and asks the detail pass for `clip_count_targets` clips per
group of the shortlist (`detail_plan`). The floor matters: jobs that return
only 1-3 clips retain far worse than jobs that return 4-9.

**Up to half an hour** the shortlist is `min(10, duration//90 + 2)` (floor 3),
one detail call, 6 to 12 clips from 12 minutes on.

**Past half an hour the count follows the length** (`length_floor`): at least
one clip for every `CLIP_LONG_SECONDS_PER_CLIP` (300 s; 0 turns it off), at
most `CLIP_MAX_PER_JOB` (60, also what a worker's metadata may carry). The
shortlist grows to five windows for every three clips of that floor and is
read in groups of ten in video order (`detail_groups`), one detail call per
group, each asked for its own 6-12: an hour gives 12-24, two hours 24-48,
five hours 60. Until 20-nov-2026 the shortlist stopped at 10 whatever the
length, so a five-hour source came back with the 6-12 clips of a quarter of an
hour while it was charged for every minute. On a five-hour transcript the
count went from 6 clips to 58, from every hour of it, with ten detail calls
instead of one. A pinned count (`CLIP_TARGET_MIN`/`MAX`: the user's
own number, the free plan's cap) is never added to. An editorial job (a
candidate review, gameplay or streamer framing) keeps at most
`candidate_review.MAX_CANDIDATES` (15) moments, so its shortlist stops at twice
that (30 windows, three detail calls) whatever the length. Scoring sends 24
windows per Gemini call (`score_batch_size`, `LLM_SCORE_BATCH`): 8 made a
five-hour source about 38 serial calls. A Gemini quota error that is the
day's quota (`hype_judge._quota` -> `QuotaExhausted`) is not retried; a
per-minute one waits the delay the error names. The public pages that
state the count (`dashboard/seo/clip-tools.js`, the landing FAQ, the game and
stream pages) say the same: change them with it.

Two invariants keep that chain from leaking:

- **The scoring pass ranks, it does not select.** The prompt scores **every**
  window and the shortlist is the global top N. A prompt that says "choose up to
  3 windows from this batch" caps the shortlist at `3 * n_batches` instead of the
  target and starves every source under ~30 min. Batches are near-equal
  (`score_batches`): a trailing batch of one window would return that window
  whatever its score.
- **The clip floor is enforced in code, not just in the prompt.** When the detail
  pass comes back under `min_clips`, the shortlist windows that produced nothing
  get one more call for the difference. An empty answer is accepted: padding is
  worse than a short list.

`target_clips` on `/api/process` (dashboard: advanced options) pins both ends via
`CLIP_TARGET_MIN` / `CLIP_TARGET_MAX` when the user wants an exact number.

## Video type (`content_types.py`)

What a complete clip is depends on the genre: a lesson needs the claim and the
example, a comedy bit its punchline, an opinion its reasoning, a review its
verdict and the why. `content_type` on `/api/process` (dashboard: "Video type";
saved in recipe presets) is one of a closed list (podcast, education, howto,
business, commentary, comedy, talk, review) and adds that genre's paragraph to
both passes of `get_viral_clips` and to the vision pass, as
`CLIP_CONTENT_TYPE`. Empty or "auto" leaves the prompts exactly as before. The
remote worker accepts only the canonical names, so free text never reaches a
prompt through this option. Not used with an exact range.

## Collections (`clip_collections.py`)

After a job, `POST /api/jobs/{id}/collections` asks the model once to group
the clips into themed collections (a series to post together, or a montage):
title, one-line description, clips in viewing order. The answer is checked
in code: only real clip ids, a clip in at most one collection, at least two per
collection, at most six. Gemini (BYOK header or managed key, editor rate limit
on the Cloud) or, self-hosted with `LLM_BASE_URL`, the local model. Saved as
`.collections.json` in the job directory and re-checked against the clips on
`GET` (a removed clip drops out). Self-hosted, a collection opens the montage
builder with its clips.

## Sponsor reads and plugs: SponsorBlock (`sponsor_segments.py`)

A sponsor read or a "like and subscribe" reminder is well spoken and on topic,
so a transcript ranks it high, and it is the worst short a channel can post.
For a YouTube link the job asks SponsorBlock (the community database yt-dlp's
`--sponsorblock-*` options read) which stretches viewers marked, through
yt-dlp's own networking inside `ssrf_guard`, before the download (URL only, so
the early pick gets it too). The request names a 4-character prefix of the
SHA-256 of the video id; the match happens here.

- A scoring window at least 60 % marked is not shown to the model.
- The windows it sees carry their marked stretches as `avoid`, and the prompt
  says never to place a clip on them.
- A returned clip still on one is trimmed at the edge it crosses, or dropped
  when that leaves it under the shortest clip allowed or the stretch sits in
  its middle; up to 2 s of overlap is let through. This runs **before** the
  `min_clips` floor, so a dropped clip is replaced from the unused windows, and
  the floor's own clips go through it too.
- A community highlight (`poi_highlight`) puts its window on the shortlist.

Marks measured on another cut of the video are ignored when the probe's
stored extraction gives the real length; a partial job shifts them onto its
own clock (`SOURCE_START_SECONDS`). Best effort: no YouTube id, the API down
or a bad answer, and the job runs as before. `SPONSORBLOCK=0` turns it off;
`SPONSORBLOCK_CATEGORIES` picks the marks (default sponsor, selfpromo,
interaction, intro, outro, preview: not filler, hook or music_offtopic).
An exact range, an upload and the vision fallback are not affected.

## Silent footage: the vision fallback (`main.get_visual_clips`)

`transcribe_video` raising `NoAudioError`, **or** `speech_is_sparse()` returning
true, both set `transcript = None` and route to `get_visual_clips`. Sparse means
under `MIN_SPEECH_WORDS` (8) in total or under `MIN_SPEECH_WORDS_PER_MIN` (5).
Music-only footage and mic-muted recordings transcribe to a handful of stray
words; without the second test the picker scores those words and cuts around
them.

The vision pass uploads the video, Gemini returns the same `{"shorts"}` shape
(`gemini_worker.VisualResponse`) in the same 15-60 s band, so every later stage
is identical. `CLIP_TARGET_MIN`/`MAX` apply directly (there are no scoring
windows); without them it is the classic 3-15, and past half an hour the same
`length_floor` as the transcript path, spread over the stretches the model
watches (`clip_selection.vision_targets`). The transcript is stored as `{"language": "none", "segments": []}`, so
the clips have no subtitles, which is correct.

**This is the one stage that sends Gemini the video instead of frames, on
purpose**: frames can say what kind of video it is, not which 40 seconds to cut.
Gemini counts video at ~300 tokens/second, so an hour is ~1.08M tokens, past a 1M
window. A source longer than `VISION_SEGMENT_SECONDS` (2400) is therefore split by
`clip_selection.vision_segments` into near-equal stretches (no one-minute tail),
each re-encoded to a 360p / 1 fps proxy (`_vision_proxy`: re-encoded, not
stream-copied, or every timestamp would be off by up to a GOP), watched on its
own, offset back to source time, then merged with `dedupe_overlapping` +
`trim_to_best` to `CLIP_TARGET_MAX`. One failed stretch is logged and skipped.
`VISION_MAX_SEGMENTS` (8, ~5 h 20) bounds the spend of one job; past it only the
first stretches are watched. A source that fits one stretch is one stretch: it
goes through the same proxy, never as the raw file (a broken capture, such as an
HLS VOD whose audio will not decode, made Gemini answer 400 INVALID_ARGUMENT).
When the proxy's audio cannot be encoded it is retried without audio. Do not
port the frame trick here. Gemini-only: a
text-only `LLM_BASE_URL` server cannot see footage, and without `GEMINI_API_KEY`
the function logs one line and returns None, which fails the job.

The public `/gta-5-clips`, `/gta-6-clips`, `/wow-forever-clips` and `/platforms/twitch` pages state
these thresholds and the stretch sizes; if the behaviour changes, change
`dashboard/seo/pages.js` and `dashboard/seo/clip-tools.js` too.

## Local LLM for the moment picker (`llm_backend.py`)

`LLM_BASE_URL` (+ `LLM_MODEL`, `LLM_API_KEY`) routes the two transcript passes of
`get_viral_clips` to any OpenAI-compatible `/chat/completions` instead of Gemini;
the response is validated with the same pydantic schemas Gemini enforces
server-side, so `main.py` sees one shape. `main.score_batch_size` drops to 3
windows per call there (local contexts are 4-8k; a truncated prompt scores garbage
silently). Self-host `/api/process` then accepts a request without
`X-Gemini-Key` and `/api/config.localLlm` tells the dashboard not to demand one.
Frame-based stages (`layout_picker`, `screencast_layout`, `get_visual_clips`)
stay on Gemini. Never wired in cloud mode: `BILLING_ENABLED` ignores it.

## xAI for the text passes, Gemini as fallback (`llm_route.py`)

A second, opt-in provider for the text-only calls, chosen per stage. Unlike the
local backend above it never replaces Gemini: it is tried first and Gemini
answers whatever it does not. Without these variables nothing changes.

- **Stages**: `LLM_ROUTE_CLIPS` (score, detail and detail-floor passes of
  `get_viral_clips`), `LLM_ROUTE_TITLES` (pro-mode keyword titles,
  `pro_mode._ask_model`), `LLM_ROUTE_TEXT` (other text-only JSON calls:
  SaaS-shorts analysis, free-tool metadata, the thumbnail title/critic/concept
  passes, the editor's filter repair). Each is `gemini` (default) or `xai`, and
  needs `XAI_API_KEY`. Calls that carry frames, images or video, and calls that
  use Google Search grounding, are never routed.
- **Call**: OpenAI-compatible `POST {XAI_BASE_URL}/chat/completions`, model
  `XAI_MODEL` (default `grok-4.20-0309-non-reasoning`: keep a dated id, an alias
  can move to another release and price), the stage's pydantic schema as
  `json_schema` (a schemaless call asks for `json_object`), temperature 0.2,
  `XAI_TIMEOUT` (60 s). `x-grok-conv-id` is set per stage so calls sharing a
  prompt prefix hit xAI's prompt cache. The score batch is the Gemini one (24
  windows; `score_batch_size` only shrinks it for the local backend).
- **Fallback**: an HTTP error, a timeout, a connection error, a credit or rate
  refusal (402/429), a body that is not a JSON object, JSON that fails the
  schema or a truncated answer sends the same prompt to the existing Gemini
  code (with its retries and policy-block handling) in the same call. Auth,
  credit, rate, timeout, connection and 5xx failures also open a short breaker
  (2-15 min) so the next calls skip xAI instead of failing one by one; an
  auth or credit refusal queues one admin alert.
- **Cost**: xAI returns the billed cost of each call (`usage.cost_in_usd_ticks`,
  1e-10 USD) and its cached prompt tokens; the call's cost record carries them
  with `provider: "xai"`, or `provider: "gemini"` plus `fallback_reason` /
  `gated_reason`. A clip job's `cost_analysis` adds `by_provider`
  (calls, tokens, cached tokens, USD, models) and `gemini_because`, and the job
  log prints one `[llm_route] clips job=xai|mixed|gemini` line.
- **Spending guard** (before every xAI call; any "no" means Gemini):
  - `XAI_BALANCE_FLOOR_USD`: keep the team's prepaid credit above this. The
    balance comes from the Management API (`XAI_MANAGEMENT_KEY`, billing
    read-only is enough), under `management-api.x.ai/v1/billing/teams/{XAI_TEAM_ID}`:
    `postpaid/invoice/preview` gives `prepaidCredits` (credit at the start of
    the month) minus `prepaidCreditsUsed` (this month's use so far), which is
    the console's figure. `prepaid/balance` (`total.val`) only books spend once
    a month is settled, so it runs high; it is read too and only ever lowers
    the result (the lower of the two wins). All amounts are cents and credit is
    negative. The API
    process refreshes it every `LLM_ROUTE_WATCH_SECONDS` (120 s, at most once per
    `XAI_BALANCE_REFRESH_SECONDS`, 300 s) into the shared state; a job process
    refreshes it inline only if it is older than that, API threads never do. At
    or under the floor everything pauses; it resumes once the balance is
    `XAI_BALANCE_RESUME_MARGIN_USD` (default 10 % of the floor) above it. A
    balance older than `XAI_BALANCE_MAX_AGE_SECONDS` (1800 s) is unknown, and
    unknown means Gemini.
  - `XAI_MONTHLY_BUDGET_USD` / `XAI_DAILY_BUDGET_USD`: cap on this deployment's
    own xAI spend per UTC month / day, summed from the billed costs in the
    ledger. Without a management key these are the only bound: a floor with no
    balance source and no budget routes everything to Gemini. The budget cannot
    see what other users of the same xAI team spend.
  - A file `off` in the state dir switches every stage to Gemini at once,
    without a deploy (`touch output/.llm_route/off`; delete it to switch back).
- **State**: `LLM_ROUTE_STATE_DIR` (default `output/.llm_route`, a dot entry no
  sweep touches). `state.json` holds the cached balance, the pause and breaker,
  and pending alerts; `ledger.json` holds per-day, per-stage xAI calls, tokens,
  cached tokens, USD and seconds, Gemini answers by reason (`fallbacks`,
  `gated`) and clip jobs by `jobs_xai` / `jobs_mixed` / `jobs_gemini` (70 days).
  Both are small JSON files updated under `flock`, shared by the API and job
  processes of one host. A remote worker without the variables stays on Gemini.
- **Alerts**: the API's `_llm_route_watch` sends the pause, resume and
  account-refusal messages through `alerts.notify` (daily digest unless
  per-event alerts are on).

## Gemini spending limits (`ai_usage.py`, self-host)

Every Gemini call is booked before it is made: `ai_usage.reserve` checks the
daily and per-job limits and, in the same SQLite write transaction, books the
call as `pending` at an estimate (the dearest of the last 50 calls, else
`GEMINI_RESERVE_USD`, default 0.05). The call's real estimated cost replaces
the booking afterwards (`record`); a booking never settled stops counting after
15 minutes. Concurrent calls near a limit are therefore refused instead of all
passing. A job stopped by a limit ends with "Gemini spending limit for today
reached" or "Gemini call limit for this job reached", which is never retried
(`app._PERMANENT_MARKERS`).
