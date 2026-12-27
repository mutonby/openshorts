# Free-plan watermark: a served copy that paying removes (`watermarked.py`)

Every file the pipeline and the clip editor write is clean. On the free plan the
file that is *served* is `wm_<final>`, a copy of the final file with the mark
burned in (`main.mark_delivery`, the last step after captions; in the job the copy
is one more output of the ffmpeg that burns the captions, `auto_hook_clip(mark=)` /
`auto_caption_clip(mark=)`, and `mark_delivery` only finds it made; the editor endpoints get it from `app._deliver`, decided from the
caller's plan right now, not from the job's flag, which a restart loses). Both
twins live on disk and in R2 (`cloud.videos._twins_to_archive`), except that
this host's free jobs keep the clean captioned twin as a recipe (below). The mark must
never be burned into the canonical reframe: every derivative would inherit it
and "upgrade to remove the watermark" would be false for clips already made.

- **Upgrade**: `cloud/billing._upsert_subscription` fires
  `videos.unmark_user_library` on the free→live transition (`became_live`), and
  so does a paid `invoice.paid` after a lapse (past_due/unpaid → active). Per
  clip it checks the clean twin exists in R2, moves the history row and the
  project state to it, deletes the marked object and calls back into
  `app._unmark_local_job` so an open dashboard polls the clean URL. No source
  video; a render only for twins kept as a recipe (below). The dashboard chases the job result after the plan flips
  (`App.jsx`, the `wm_` regex) and refreshes the durable map.
- **Paid while it waited**: a job submitted on the free plan that finishes
  after its owner paid (queued for hours, or running when the webhook came)
  still renders the `wm_` copy, but at delivery `app._unmark_if_owner_paid`
  asks for the owner's live plan and runs the same re-pointing for that job
  only (`unmark_user_library(user_id, job_id=)`), after the archive and before
  the caller's webhook and the clips-ready email. A failed lookup or a twin
  missing from R2 leaves the job marked.
- **Clean twin on demand** (`clean_twin.py`, `CLEAN_LAZY=1`): the job's
  hook + captions pass on a free job encodes only the `wm_` copy. The clean
  captioned twin was one NVENC encode per free clip watched only after a
  payment or an edit (balrog's encoder at 95-100 %, 87 % of the burns free,
  25-nov-2026), so the pass keeps a recipe instead:
  `.cleanrecipe_<twin>.json` (the picture the captions go on: a file, or a
  hooked picture kept as a hook recipe) + `.cleanrecipe_<twin>.ass`.
  `clean_twin.materialize` repeats the pass's graph (hook overlay, captions)
  from the same source with the same encoder, so the twin is the file the
  pass used to write (`tests/test_clean_twin.py`). The recipe files ride to
  R2 instead of the twin (`videos._archived_twins`). At the upgrade
  `videos._clean_size` asks app.py (`_render_clean_twin`, two at a time) to
  encode a twin R2 does not hold, restoring the project first when its
  working files are gone, and uploads it; then the re-pointing goes on as
  before, newest project first. The upgrade is no longer instant: a few
  seconds per clip, which the dashboard's chase waits for. Only this host
  sets `CLEAN_LAZY` (not a job option): a remote worker encodes the twin.
- **Walk-backs**: `wm_` is the outermost layer; `_strip_burned_captions` /
  `_strip_burned_hook` drop it first (a twin kept as a recipe counts as
  there; `_strip_burned_captions` encodes it only when the walk stops on it),
  `_canonical_clip_file` globs `wm_*{clean}`.
- What else leaves a free job is the served copy too: `download-all` zips only
  what the guard below lets through, and dubbing sends the copy already served
  (`_served_clip_file` when the caller names no file), never a new one.
- **`/videos` guard** (`app._media_guard`): a job rendered for the free plan
  carries a `.marked` dotfile (`watermarked.MARKER_FILE`, written by `main.py`,
  restored with the project, removed on unmark; `_deliver` marks only jobs that
  carry it, so a legacy job whose canonical already has the mark never gets a
  second one). While it exists the clean deliverables of that job are refused,
  so the twin cannot be fetched by stripping the prefix off a URL. The editor's
  `temp_*` scratch files and the caption sidecars stay servable.
- **In storage** (`cloud/storage.job_key`): the bucket is served on a public
  domain, so a key is a link. Only the served `wm_` copy sits at
  `users/<uid>/<job>/<name>`; every other file of a job (the clean twin, the
  raw cut, the transcript and metadata, recipes) goes one folder down, in
  `p-<40 hex>`: an HMAC of the job id with `R2_PRIVATE_SECRET` (the JWT secret
  when unset), so knowing a `wm_` link gives no path to the rest. Readers find
  a file in either place (`find_job_file`, `newest_layout_first`), so objects
  archived before the change keep working until their purge; deletes cover
  both (`job_file_keys`).
- **The dashboard cannot un-mark**: `PUT /api/projects/{id}/state` ignores a
  `server_file` that would point a marked clip at a file without the mark
  (`videos._drops_the_mark`), and `/api/render` takes its `videoUrl` only
  from files `/videos` would serve for that job (`_check_render_body`).
- **Notice**: `WatermarkModal` shows once per job when the clips land on a free
  account (`source=results`, 2.5 s after the grid) and, if skipped, before the
  first download; tracked as `WatermarkNoticeSeen` / `WatermarkNoticeUpgrade`
  with `source`. Its Upgrade button carries the Starter price ("from $12/mo")
  and opens the upsell `TopUpModal` with starter put forward; checkouts from it
  carry `CheckoutStarted` `source=watermark`. From a download it downloads the
  clip first. Going straight to the Starter checkout instead (5-7 Oct 2026)
  left far more of those checkouts unpaid.
