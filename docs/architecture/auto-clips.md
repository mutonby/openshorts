# Automatic clips, campaigns and checks

## The form

`CreateClips.jsx` is the way in on a self-hosted install whose API reports `autoClips` in `/api/config`. Quick and Campaign ask for a source, a count, a length, a kind of content, a shape and a quality; `lib/autoClips.js` turns that into the same `/api/process` fields the full form sends. Advanced is the full form (`MediaInput.jsx`). Reviewing candidates first is a choice there and off by default. All three use one pipeline.

## Gaming moments

The transcript picker reads words. In a game the moment is on the screen, often in silence. For the types in `content_types.GAMING`:

1. `gaming_moments.stretches` splits the source into overlapping stretches of about eight minutes.
2. Gemini watches a small copy of each, with its sound (`GAMEPLAY_PROMPT_TEMPLATE`). Timed speech and sudden loud moments measured here go along as leads. It returns start, payoff and end as clock times, and ratings.
3. `clip_score` adds the ratings up by fixed weights, plus a few points for a loud moment measured at the payoff. The parts are kept and shown. The score ranks moments inside one video. It does not predict views.
4. `moment_bounds` finds the cuts around a proposal (TransNetV2 at 15 fps, picture correlation without torch, plus fades through black) and fits the clip between them and to the requested length. The cuts left inside the clip are kept in `clip["cuts"]`. A moment shorter than the minimum is lengthened by at most `pad_limit` (3 s, or a fifth of the minimum); past that it is `too_short`, not padded with the footage around it. A moment longer than the maximum keeps its setup and its payoff with one jump cut between them (`moment_bounds.condense`, `clip["skip"]`), when trimming would lose at least a quarter of the clip's length; a smaller overflow is trimmed from the start.
   A moment whose total is under `CLIP_MIN_SCORE` (default 50), or whose payoff or clarity was rated under 5 or 4, is `weak` and never fills the count.
5. `candidate_review.assess(limit=N)` checks proposals best first until N hold up. The one Gemini call per proposal (`GAMEPLAY_CHECK_PROMPT`) gets a still from every part between the inside cuts plus three around the payoff, labelled by part, and answers whether all parts show one incident (same player, name tag, place, vehicle, time of day) and which parts show the described event.
6. `candidate_review.continuity` acts on that answer. One incident: kept. Two: the clip is cut to the run of parts that shows the event, the payoff moves there if the watching model put it in the other incident, and the result must still fit the requested length. If it cannot, or there is no cut to trim at, the proposal is dropped as `mixed` and the next one is checked. `clip["continuity"]` keeps the verdict. A model unsure about a clip of several parts gives `review` (`uncertain`): it is replaced by the next proposal unless candidates are reviewed by hand. A clip nobody could check (no key, the call failed) is delivered as `review` with `checked: false`, never as `supported`.

Colour alone cannot decide this: on the test compilation a camera change inside one incident moved the colour histogram more (0.56) than the cut between two streamers' drawbridge clips (0.50). Cuts and fades are found locally; whether two parts are the same incident is asked of the model.

`selection` in the metadata and the API result says how many were asked for, considered, delivered and dropped, and why. Without a Gemini key, or when no stretch could be watched, the transcript picker runs instead.

`tests/test_semantic_qa.py` pins what each kind of answer leads to on the cases footage throws up (replays, flashbacks, similar places and vehicles, slow dissolves, overlays, a payoff timed in the wrong part). How often the model answers each correctly needs labelled footage and paid calls; the tests do not measure it.

`viral_edit.STYLES` decides the edit per type. Games get no cold open (it shows the outcome first) and no dead-air cuts (nobody speaks during the crash). Every edit stays inside the requested length.

Each watched moment also carries a `kind` (`gaming_moments.KINDS`: action, funny, reaction, unexpected, skill, cinematic; a closed list, anything else is `""`). It is shown on the clip, and `viral_edit.KIND_STYLES` narrows the edit for one moment inside its job's style: a cinematic shot gets no punch-in, sound effect or sticker unless the job set that part itself. Only when the video type asks for cinematic footage does the prompt count an uninterrupted shot with a visual peak as a moment; for such a shot `weak` reads the visual action in place of an outcome.

## Replacing a clip (`regenerate.py`)

The proposals that were fitted but never checked are kept as the job's `reserve` (best first, at most `RESERVE_MAX`). A clip is replaced from it, never with filler:

- when its render fails twice, at most `AUTO_REPLACE_MAX` per job (not for a light copy, whose full-quality windows are the delivered clips' own);
- when the user asks (`POST /api/clip/{job}/{index}/replace`, self-host, gameplay framings): the job runs again as `main.py --replace-clip N`, with the settings it was made with (`.generation.json`, written at submission and filtered like any job option) and renders that clip only.

Every candidate is checked like the others (`candidate_review.holds`), at most `CHECKS_PER_REPLACE` per replacement, and one that does not hold up leaves the reserve. A reserve entry is read back as data (`regenerate.clean`). The old clip's files are moved to `.replaced/` in the job, never deleted; the stash stays pending until the metadata names the new clip, and an uncommitted one is put back by the next replacement or by the API when the run fails. A replacement run never fails the finished job, never auto-retries (its clean-up would delete the clips) and never goes to the remote worker. `replacement` in the result says what the last one did.

## Campaigns

A campaign (`campaigns.CampaignSettings`, saved by `local_campaigns.py`) holds the length, shape, watermark, ending, required words, hashtags, disclosure, and a list of things only a person can check. Its files are uploaded by the user and stay in the private state directory. `AutoFeed × GTA 6` is a template without files, so it cannot run until they are added.

A job gets its own copy of the files and rules (`CLIP_CAMPAIGN_JSON`). One encode puts the mark over the clip and joins the whole ending (`campaigns.compose` builds that graph; `append` and the single pass both use it). The ending is scaled to the canvas, with bars if its shape differs. The clip body is kept, so every edit can put the layer on again.

Test files cannot reach a real export. A file uploaded as a test, one named sample/test/placeholder/dummy/mock, or one of the known sample files (`KNOWN_TEST_DIGESTS`) is a test file (`campaigns.is_test_asset`). `snapshot` refuses a campaign that uses one unless the campaign is a test run (`test_run`), and the export of a test run carries a failing `test_assets` row: not for posting. A caption naming GTA 6 adds a warning to the footage row, which stays `manual`: software cannot tell GTA V or a modded game from GTA 6.

With `require_audio`, the finished file must have a sound track that is silent for less than half of the footage (`campaign_audio` row). Posting goes through `campaigns.for_posting` in `/api/social/post` and `/api/postiz/post`: a test run or an export with a test file is refused (409), so is a platform the campaign does not list (`platforms`; Postiz channels are not named by platform, so only the first rule applies there), and the caption gets back any required text, disclosure or hashtag the user removed. Nothing is posted without the user pressing post.

## Checks

`clip_qa.check` decodes the delivered file once: integrity, length, size, shape, frame rate, sound, sync, silence, black and frozen stretches. For a campaign, `campaigns.verify` also compares pixels under the watermark once a second with what the mark should have changed, compares the ending with the uploaded original four times a second and by its waveform, and reads the caption. Rows are `pass`, `warn`, `fail` or `manual`.

For a watched moment, `clip_qa.continuity_row` reads the finished file for scene changes and maps the clip's source cuts, edit joins and punch zooms (`viral_edit.segments`, `peak_out`) onto it. A scene change that none of those explain was never shown to the check: `warn`. A `mixed` verdict is `fail`; an unchecked clip with several parts is `warn`.

`POST /api/clip/{job}/{index}/qa` runs them again after an edit, or with a new caption. A pass means the file is sound. It is not a campaign's approval.

`clip_qa.tiers` keeps five answers apart, and `ClipReport` shows them: technical (the file), semantic (one incident: `verified`, `uncertain`, `unverified` when no model looked, `failed`), entertainment (the score, a ranking within the video), campaign (its own rows only) and what only a person can check. A one-part clip that was not checked is `warn`, not `pass`.

## The single pass

For a gameplay clip the hook, the burned captions and the campaign layer ride the edit's own ffmpeg (`single_pass.Plan`, given to `viral_edit.render(layers=)`): one decode of the source, the graph split into the canonical clip and each derived file, every file one encode away from the source instead of two or three. The file names, the lazy hook recipe and the campaign export are those of the chain it replaces. It is skipped (the chain runs) with a colour look, an intro, the free-plan mark, a usable `gpu_burn`, a hook that needs grounding, a non-campaign end card, or `SINGLE_PASS_RENDER=0`; a failed pass renders again without it. `tests/test_single_pass.py` encodes both ways losslessly and compares every frame.

It is not a CPU saving: each file is still encoded once, and the decodes it saves are cheap next to x264. It holds several encoders at once, so its peak memory is about 2.5 times the chain's (see `scripts/bench/render_bench.py` to measure on a given host).
