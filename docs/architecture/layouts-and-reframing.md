# Layout selection and vertical reframing

## Face-model-free framing

`POST /api/process` accepts `framing_method` for vertical and square outputs.
The dashboard starts with `auto`. The API uses the deployment's
`FRAMING_METHOD` setting when omitted and defaults to `legacy`. The direct
pipeline CLI accepts `--framing-method`.

| Method | Behavior |
| --- | --- |
| `auto` | Follows a distinct area of motion or visual detail. Shows the whole scene when a narrow crop would discard too much of the visual signal. |
| `motion` | Follows local changes within each scene. Centers a scene with no reliable motion. |
| `sports` | Uses a local detector for ball and athlete tracking. Fits a shot when two reliably observed athletes cannot share the crop or their track is interrupted. |
| `detail` | Follows a region of concentrated contrast or texture. Centers a scene with no reliable detail. |
| `center` | Uses a fixed crop centered on the source. |
| `fit` | Keeps the full source width with a blurred background. |
| `gameplay` | The game zoomed past the full-width strip with its embedded facecam kept whole, over a strong blur; a reaction moment gets the facecam stack (see composition below). |
| `streamer` | The facecam stack: the webcam in its own band, sized by `composition.py`, the game below. |
| `legacy` | Uses the face and speaker detection and layout options described below. |

The visual modes analyze small grayscale samples at about four frames per
second. They reset at scene cuts and limit how fast the crop can move. The
static methods skip the scene pass unless the editor has per-scene overrides.
Gameplay Priority cuts and frames each selected range in one FFmpeg encode.
It keeps source subtitles in the picture. If they are detected it skips
automatic captions, otherwise it applies a smaller bottom caption style.
Recuts keep the project's method. Hook placement uses the layout and caption
bands, and face-dependent Pro conversion is available with legacy framing.

Sports uses the host's existing `SPORTS_MODEL_PATH`, `YOLO_MODEL_PATH`, or
local `yolov8n.pt`, in that order. It samples the shot with the installed
Ultralytics runtime and uses ball and person classes from those weights.
The model stays on the host. Missing weights or detections use motion or fit.

## Stream and game composition (`composition.py`)

How large the streamer is, how much of the game stays visible, and where
captions go, for `gameplay` and `streamer` framing and for stream scenes in
`legacy`. Pure geometry, unit tested (`tests/test_composition.py`).

Measured problems it replaces (22-nov-2026): the stack's fixed 40% facecam
band cropped *inside* the webcam and enlarged it ~2.8x (a face filling the top
of the clip, soft); Gameplay Priority showed the whole game as a 32% strip in
68% blur with a ~280 px webcam; the game band always kept 46% of the width,
centred, wherever the action was.

- **Facecam band** (`cam_band`): a search over band height x scale. The
  face's share of the output height is held inside the focus profile's
  `face_min..face_max` and drawn to `face_target`; the scale never passes
  `FACECAM_MAX_UPSCALE` (2.5, x1.12 when that fills the width). A webcam
  narrower than the band at an honest scale is a **card** over a blurred copy
  of itself; a band taller than its picture shrinks to it. A webcam too small
  to reach a readable face at that scale is **not stacked** (`why_not`): the
  single gameplay picture is the better clip.
- **Game band** (`game_band`): full source height, at least `game_keep` of the
  width (the rest of the band is a blurred fill under the picture, kept out
  from under the platforms' bottom UI), positioned on the clip's motion
  (`action_centre`, the webcam's columns masked) and never overlapping the
  webcam's `avoid` region. Only a still-region rectangle is trusted as the
  webcam's edge; any other box gets a generous margin to the nearest frame edges.
- **Focus profiles** (`FRAMING_FOCUS` / `framing_focus` per job, dashboard
  "Streamer size"): `streamer`, `balanced`, `gameplay`, or `auto`, which picks
  `streamer` when the clip judge rated the reaction strong and the action not,
  or the hype signals say the streamer laughed or peaked (excitement >= 3),
  `gameplay` when the action is strong and the reaction weak, else `balanced`.
  Env overrides for campaigns: `FACECAM_MIN_SHARE`, `FACECAM_MAX_SHARE`,
  `FACECAM_TARGET_SHARE`, `FACE_MIN_SHARE`, `FACE_MAX_SHARE`, `GAME_KEEP_MIN`,
  `FACECAM_MAX_UPSCALE`. `cam_position="bottom"` swaps the bands.
- **Gameplay Priority** (`gameplay_zoom`): the game zoomed past the strip
  (`GAMEPLAY_ZOOM`, default 1.25, `1.0` restores the whole width), the
  embedded webcam kept whole inside the crop, the crop leaning toward the
  action. When `auto` resolves to `streamer` (the moment is the reaction) the
  clip gets the balanced stack instead.
- **The streamer appears once.** The stack needs a *confident* overlay
  (`facecam.detect`: at least 30% of the frame around the webcam changes, or
  12% with a border or a frame edge). In `legacy` framing,
  `reframe_v2.stream_scenes` turns the scenes where a confident overlay sits
  in place into the stack, and presenter layouts (SCREENCAST, SPLIT,
  ALTERNATE) in scenes without it into the whole picture; an uncertain
  overlay changes nothing. The retired INSET layout (whole screen over an
  enlarged crop of its own webcam) was the original duplicate.
- **Captions and hook**: the stack's sidecar range records `seam` and
  `caption_y`. Captions sit in the blurred fill when at least 8% of the
  height of it is above the platform UI, else on the seam (`\an2` with a
  per-event MarginV, `subtitles.generate_ass`); the hook goes on the seam, or
  just under the captions when they are there (`hooks.seam_hook_y`), never on
  the face.
- **The check** (`composition_check.py`): the planned numbers (facecam too
  small or large, upscaled, game cropped hard, excess blur, stretched, low
  resolution source) plus the delivered file (FFprobe size, square pixels,
  sync, blank) and seven frames from start to end searched for the same face
  twice (two faces whose pictures match at the same instant). Review flags
  set `needs_review` with reasons on the clip (shown on the result card); the
  clip is still delivered. `COMPOSITION_CHECK=0` disables it.
- **Preview = export**: the candidate review shows a still of each candidate
  composed by `viral_edit.layout_still` (the same `choose_layout` and
  filtergraph), `/api/jobs/{id}/candidate-layout/{n}`. Result cards play the
  delivered file itself.

### The streamer's camera as the whole picture (`facecam.camera_shot`)

A stretch where the camera is the picture (just chatting, a full-screen
reaction) has no overlay to stack and no game to show: the full-picture layout
letterboxed a face between two bands of blur. `viral_edit.choose_layout` asks
`camera_shot` when no confident overlay was found, and crops the source to the
output's shape around the people instead (`gameplay_filtergraph` with a
full-height crop: no blur band). `camera_crop` is pure: every sample must show
a face at least `CAMERA_MIN_FACE` of the width (a clip that cuts to the game
keeps the full picture), the crop is centred on the median or the middle of
the people's range, and must show three quarters of their width in three
quarters of the samples; a centre in a corner is an overlay, not a camera
shot. The enlargement obeys `FACECAM_MAX_UPSCALE`. On 14 local fixtures
(camera shots, webcam overlays over gameplay, a cutscene with a large face,
synthetic insets, a stage with several people) every decision matched the
stills.

## Choosing the layout (`layout_picker.py`, `app.py:layout_env`)

`POST /api/process` accepts `layouts`: a JSON list or comma-separated string of
`auto`, `split`, `screencast`, `speaker_cut`, `punch_in` and `none`. Each name
turns on its env variable for **that** job (`app.py:layout_env`); `none` turns
the picker off even when the deployment runs with `AUTO_LAYOUT=1` (plain crop
and nothing else). Without `layouts` the deployment env decides. The dashboard
exposes it under advanced options ("vertical layout": auto / split / screencast
/ none, `MediaInput.jsx`, remembered in `localStorage.os_layout`).

`auto` enables `layout_picker.py`: **one** Gemini call per source video (not per
clip) choosing between `none` / `screencast` / `split`. On a hand-labelled
48-clip corpus it scores 92-96% across passes with 0-1 false positives on the
clips that must not be touched.

**It sends 12 frames at 1024px, not the video.** Gemini bills video at ~300
tokens per second: an hour of source is ~1.08M tokens (past a 1M window) and a
1-2 GB upload to get one word back. Twelve frames cost ~3k tokens **whatever the
source length**. Resolution matters and frame count does not: at 640px a
spreadsheet is illegible, 1024px is clearly better, and 24 frames is worse. At
1024px the gap to sending the whole video is within the video mode's own
variance, at ~2 s per clip instead of ~15 s.

What makes it work, and should not be undone: the model is asked for a
**decision between closed options**, not a measurement. Earlier attempts (Canny,
MSER, temporal coverage, width) asked for a number and none separated a
spreadsheet from a corner ticker.

`layout_picker.apply()` only **adds**: an explicit user choice is never turned
off because the model said `none`.

With the picker on, **the SPLIT check runs on every video**, whatever the model
answers (`PER_SCENE_FLAGS`: `split_layout` + `active_speaker`). The video-level
`split` answer was the wrong gate: an edited podcast cuts between close-ups and
a wide two-shot, the 12 stills are mostly close-ups, the model rightly says
`none`, and every two-shot rendered GENERAL (two small people in a blurred
strip). `split_layout`'s own per-scene guards (below) decide each scene.

## Subtitles already burned into the source (`burned_subtitles.py`)

A re-uploaded TV show often carries its own subtitles in the picture; burning
ours on top gave two text layers, theirs cut off at the sides by the 9:16 crop.
When the job captions (`AUTO_CAPTIONS` not `0`) and the source is not vertical,
one Gemini call on the picker's 12 stills asks, per frame, for the top of the
subtitle text or null (logos, tickers, lower-thirds and scene text excluded).
Present in at least 40% of the frames and starting below 75% of the height →
`source_subtitle_band` in the job metadata, and `main.render_clip` trims that
band off the bottom of the cut clip before reframing (one extra fast encode;
cropping from the bottom keeps every face coordinate). The recut and the
editor's re-render pass the same band, but only when captions go back on.
`SUBTITLE_BAND_CHECK=0` disables it; any failure renders as before.

## Hook grounding for on-screen clips (`hook_grounding.py`)

The hook and title come from the detail pass, which only reads the transcript, so
on a clip whose meaning is on screen they summarise the video's topic instead of
naming what is shown. After the render, if the `<clip>.layout.json` sidecar says
at least 25% of the clip is `screencast` / `wide` / `gameplay` (plus `general` when
the layout picker called the video a screencast), three frames from those
stretches at 1024px plus the clip's own words go to Gemini (`GroundedHook`) and
the hook, title and both social descriptions are refreshed together before
`auto_hook_clip` burns them; the originals stay under `hook_grounding.before`.
Gemini-only (frames): with just a local LLM it logs one line and keeps the
transcript hook. `HOOK_GROUNDING=0` disables it. The detail prompt also carries
the rule "about this moment, not the video".

## Where the hook is drawn (`hook_placement.py`)

The hook used to sit at a fixed 20% of the height, which is where a TRACK
speaker's eyes are and where the top SPLIT speaker's face is. `position="auto"`
(the job pipeline's auto-hook, `/api/hook` without a position, and the editor's
default) samples 6 frames of the hook's window, detects faces with MediaPipe
(boxes grown to the whole head), and picks the height that covers the least
face, inside the platform-safe area (6%-80%) and never on a caption band: the
seam on SPLIT stretches, the bottom elsewhere (`layout_ranges`). A WIDE
stretch records its picture's band in the sidecar (`content`), and the hook
stays in the blur above or below it when it fits (`content_bands`), else the
caption-only rule applies. Ties go to
the old 20% spot, so a clip with no face renders as before; the text shrinks
(0.85, 0.72) only when every height still covers a face. No frames or no
MediaPipe means the old spot. An explicit top / center / bottom is drawn
exactly there. The browser preview cannot see faces and draws auto at the top.

## Reframing modes

**A source already shot vertical is passed through untouched.**
`reframe_v2.source_already_fits()` gates it: every layout below reorganises the
frame to buy back width the crop threw away, and on a 9:16 upload there is none.
GENERAL's 0.42 height ratio would shrink a portrait source to a sliver over a
blurred copy of itself. So the picker and the scene classifier are skipped and
every scene renders TRACK, whose crop is the whole frame. `general_filtergraph`
also floors the foreground at the height where the source fills the output
width, so an explicit GENERAL override on a portrait clip cannot shrink it.

- **TRACK** (single subject): MediaPipe face detection + YOLOv8 fallback with
  "Heavy Tripod" stabilization.
- **GENERAL** (groups/landscapes): blurred-background layout preserving full width.
- **SPLIT** (two-shot conversation, `split_layout.py`, `SPLIT_LAYOUT=1`): both
  speakers stacked in half-frames. v2 engine only; a fallback to the v1 loop
  silently renders GENERAL. It upgrades scenes the classifier already sent to
  GENERAL, never TRACK ones, and needs both faces visible **in the same frame**
  for at least half the sampled frames (that separates a real two-shot from
  shot/reverse-shot, where stacking would show the same person twice).
  `SPLIT_TIGHTNESS` (default 0.8) trades a little upscale for keeping the other
  speaker out of each half. Captions on a SPLIT stretch sit on the seam between
  the halves (`{\an5}` per word event in `subtitles.generate_ass`); the render
  records stacked stretches in a `<clip>.layout.json` sidecar (`layout_ranges.py`)
  and every metadata writer copies it into the clip's `layout_ranges`, so
  `/api/subtitle` finds it after a restyle too. The fast rerender (cut without
  reframe) carries the ranges through the new cut (`layout_ranges.remap`, in
  `recut.perform_recut`). Only the ASS path can do this; SRT burns keep one
  alignment for the whole file.
- **SCREENCAST / WIDE** (`screencast_layout.py`, `SCREENCAST_LAYOUT=1`): for
  scenes whose meaning lives outside the centre. **Until 6-oct-2026 nothing
  asked which scenes those were**: the flag was set (by `layouts=["screencast"]`
  or the picker) but `reframe_v2.render` never got any content ranges, so every
  screen tutorial rendered GENERAL/TRACK, even when forced. Now each clip asks
  (`reframe_v2.screen_ranges` → `screencast_layout.detect_content_ranges`): one
  1024px still per shot, one Gemini call per clip, a closed choice per shot
  (`screen` / `beside` / `camera` / `gameplay`, `gemini_worker.SHOT_CONTENT_PROMPT`) plus the
  horizontal **reading area** of a screen. `camera` shots keep the face
  classifier's verdict. `beside` (width 0.7) stacks **only the content
  columns** (the side away from the presenter's body, `content_side`) over the
  face-framed presenter as SCREENCAST; stacking the whole frame showed the
  presenter twice, and a presenter who leaves less than 30% of the width
  beside them is not stacked. A `screen` or `beside` scene with a person
  standing in it at full size (YOLO body at least 60% of the frame height,
  `_filmed_person`) is a filmed room, a whiteboard or TV behind the presenter,
  and keeps the face classifier's verdict: Gemini answers `beside` or
  `screen` for that shot whatever the prompt says (measured 17-oct-2026), while
  a presenter laid over a screen measures 22-40% of the height. `screen` (width 1.0: the presenter, if any, is
  composited on top of it, and stacking would show it twice) gets WIDE, cropped
  to the reading area when that is narrower than 90% of the frame
  (`focus_crop`, never past 60% of the output height, full source height kept);
  otherwise a moderate zoom (`wide_crop`): the whole width of a 16:9 screen
  was a 608 px strip, 32% of the frame, illegible on a phone (gameplay chases
  and pileups land here). The picture now fills the window between the hook's
  default spot and the bottom captions (`WIDE_CONTENT_HEIGHT_RATIO` 0.41: x1.3,
  77% of the width kept, at most ~11% off each side; capped at x1.4 for
  ultrawide, untouched for 4:3), and the crop slides toward the shot's motion
  (`wide_action_centre`: frame differences per column, so a still HUD or a
  pillarbox never pulls it; it moves only when that gains 10% of the motion,
  so a pan or a third-person chase stays centred). The editor's explicit
  "full frame" framing (`force_strategy='WIDE'`) still keeps the whole width.
  `WIDE_CONTENT_HEIGHT_RATIO=0.32` restores the old full-width WIDE. If the check cannot answer (no key, API error) the
  scenes the classifier sent to GENERAL are taken as the screen
  (`fallback_ranges`). If a shot is gameplay, the model reports an embedded
  webcam, or the inset detector finds one in that shot, the renderer preserves
  the full source in one foreground. A separate presenter panel is used for a
  beside layout, where the screen columns exclude the presenter. Older results
  may have an `inset` sidecar entry.
- **ALTERNATE** (`active_speaker.py`, `SPEAKER_SIGNAL=1` + `SPEAKER_CUT=1`):
  hard cuts to whoever is talking, rendered through the TRACK path as a
  trajectory with jumps. `SPEAKER_SIGNAL=1` alone just gates SPLIT on both people
  actually speaking. Mouth activity **must** be normalised per speaker before
  comparing (`normalise_activity`): raw frame-difference magnitude scales with
  local contrast and lighting.
- **Punch-in** (`punch_in.py`, `PUNCH_IN=1`): not a layout. A ~12% push on the
  clip's beats, riding the TRACK path by widening its per-frame crop command from
  x-only to w/h/x/y. Beats come from the audio envelope; `emphasis_times` is a
  plain list of seconds so transcript hook words can replace it.

## Key classes

- `SmoothedCameraman`: stabilized camera movement with safe-zone logic (prevents jitter).
- `SpeakerTracker`: prevents rapid speaker switching, handles temporary occlusions.
