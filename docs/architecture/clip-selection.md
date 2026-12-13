# Clip selection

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
most `CLIP_MAX_PER_JOB` (15; a remote worker's metadata may still carry up to
60, `remote_worker.MAX_CLIPS`, since the worker runs its own settings). Every
path to a count stops at it: the detail bands, `length_floor`, the vision pass
and a pinned `CLIP_TARGET_MAX` (`clip_count_targets` clamps it). The
shortlist grows to five windows for every three clips of that floor (25 at
most) and is read in groups of ten in video order (`detail_groups`), one
detail call per group, each asked for its own 6-12: an hour gives 12-15, two
hours and more 15. Until 13-dec-2026 the cap was 60 (two hours 24-48, five
hours 60). Until 20-nov-2026 the shortlist stopped at 10 whatever the
length, so a five-hour source came back with the 6-12 clips of a quarter of an
hour while it was charged for every minute. On a five-hour transcript the
count went from 6 clips to 58, from every hour of it, with ten detail calls
instead of one. A pinned count (`CLIP_TARGET_MIN`/`MAX`: the user's
own number, the free plan's cap) is never added to. The public pages that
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
  prompt prefix hit xAI's prompt cache. The score batch stays at 8 windows
  (`score_batch_size` only shrinks it for the local backend).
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

## OpenRouter for the clip passes, picked per job (`llm_route.py`)

A second routed provider beside xAI, with the same contract: tried first for a
text-only call, and Gemini answers the same call, same prompt and schema,
whenever it does not.

- **Route**: `LLM_ROUTE_<STAGE>=openrouter` with `OPENROUTER_API_KEY`; model
  `OPENROUTER_MODEL` (default `meta/muse-ember-1.1:free`), base
  `OPENROUTER_BASE_URL` (`https://openrouter.ai/api/v1`). Calls go to
  `/chat/completions` asking for `json_schema`; a 400 about `response_format`
  is retried with `json_object`, then with none (the prompt asks for JSON and
  the answer is validated against the schema either way). An error OpenRouter
  returns inside a 200 body counts as a failure.
- **Per job, from the dashboard** (self-host only; `BILLING_ENABLED` ignores
  it): Settings, "Clip-picking model". `/api/process` takes `llm_provider`
  (`gemini` | `openrouter`), `llm_model` and the `X-OpenRouter-Key` header
  (else the server's `OPENROUTER_API_KEY`); `app.llm_job_env` turns them into
  `LLM_ROUTE_CLIPS`, `OPENROUTER_API_KEY` and `OPENROUTER_MODEL` for that job's
  process only, and refuses (400) before anything is written when the key or a
  plain model id is missing. `gemini` or nothing leaves the server's own
  routing alone. A resumed job rebuilds its env from the server's, so it runs
  on whatever the server is configured for; a remote worker never gets the key
  (`remote_worker._OPTION_NAMES`). `/api/config` reports `serverKeys.openRouter`
  (yes/no) and `openRouterModel`.
- **Without a Gemini key** (the request carries none and the server has none)
  there is no Gemini to fall back on, so `llm_job_env(..., gemini=False)` runs
  the job as an OpenAI-compatible server job instead (`llm_backend`, the local
  LLM mode): `LLM_PROVIDER=openai`, `LLM_BASE_URL` = OpenRouter, `LLM_MODEL`,
  `LLM_API_KEY`, `LLM_SCORE_BATCH=8` (a hosted model's context, and fewer calls
  against a free model's daily cap), `LLM_TIMEOUT=180`. `/api/process` accepts
  it without a Gemini key; the frame-based stages degrade as in that mode
  (layout picker and screen detector say "none", a silent video fails with a
  message), and a refusal from OpenRouter fails the job after the usual
  retries. The dashboard counts a set OpenRouter key as enough to run.
- **No spending guard**: the xAI balance and budgets do not apply. OpenRouter
  has its own breaker in the shared state (`openrouter_breaker_*`, xAI's keys
  untouched): `daily_limit` (a free model's daily request cap, 429) and `gone`
  (404, a model id no longer served, such as a `:free` offer that ended) rest it
  for an hour; the other reasons are xAI's. The ledger counts
  `openrouter_calls`/tokens/usd and jobs as `jobs_openrouter`; the cost is
  OpenRouter's own `usage.cost`.
- **Batch**: 8 windows per scoring call, as for Gemini (`score_batch_size`).

