# OpenShorts on Kaggle GPU (Headless + Hermes Agent Automation)

Run OpenShorts headlessly on Kaggle's free **GPU T4 x2** (30 hrs/week, ~30 GB RAM, up to 12 hours per background run, no browser idle timeout) with **all dashboard features** exposed as a plain JSON config — no web UI navigation required.

## One-time Kaggle setup

1. **Kaggle Secrets** (*Notebook → Add-ons → Secrets*, attach to your kernel):
   - `GEMINI_API_KEY` (**required**) — free at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
   - `YOUTUBE_COOKIES` *(optional)* — Netscape `cookies.txt` text if YouTube asks for sign-in
   - `UPLOAD_POST_API_KEY` *(optional)* — for auto-publishing clips to YouTube / TikTok / Reels
2. **Kaggle API credentials** (for Hermes Agent / CLI automation):
   - Download `kaggle.json` from Kaggle *Settings → API → Create New Token* and save to `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`), then `pip install kaggle`.
3. **Accelerator:** Pick **GPU T4 x2** (T4 has Tensor Cores for FP16 Whisper/Parakeet + NVENC) and enable **Internet**.

## Option A · Automate with Hermes Agent (`hermes_trigger.py`)

`kaggle/hermes_trigger.py` is stdlib-only and supports `--json` output so Hermes Agent can submit, poll, and fetch clips in one tool call:

```bash
# Submit a Twitch/YouTube VOD to Kaggle GPU, wait until done, and download clips + manifest.json:
python kaggle/hermes_trigger.py submit \
  --kernel <kaggle-username>/openshorts-worker \
  --source "https://www.twitch.tv/videos/2952188930" \
  --format vertical \
  --target-clips 5 \
  --clip-min-seconds 20 \
  --clip-max-seconds 60 \
  --layouts auto \
  --caption-preset hormozi \
  --auto-hook \
  --auto-hook-style pill \
  --export-srt \
  --create-zip \
  --wait \
  --output ./clips \
  --json
```

Async flow (submit now, check later):

```bash
python kaggle/hermes_trigger.py submit --kernel <user>/openshorts-worker --source "<url>" --json
python kaggle/hermes_trigger.py status --kernel <user>/openshorts-worker --json
python kaggle/hermes_trigger.py fetch  --kernel <user>/openshorts-worker --output ./clips --json
```

## Option B · Run `OpenShorts_Kaggle.ipynb` directly on Kaggle

Import `kaggle/OpenShorts_Kaggle.ipynb` into Kaggle, edit `JOB_CONFIG` in Cell 1 (or attach a `job_config.json` dataset), and click **Save & Run All (Commit)**.

## Supported `JOB_CONFIG` options (all dashboard features)

| Key | Values | Default |
|---|---|---|
| `source` | Video URL (Twitch/YouTube/etc.) or file path | *(required)* |
| `format` | `auto`, `vertical`, `horizontal`, `square` | `"auto"` |
| `target_clips` | `1`–`15` | `None` (auto) |
| `clip_min_seconds` | `5`–`175` | `None` |
| `clip_max_seconds` | `10`–`180` | `None` |
| `layouts` | list of `auto`, `none`, `split`, `screencast`, `speaker_cut`, `punch_in` | `["auto"]` |
| `captions` | `true` / `false` | `true` |
| `caption_preset` | `default`, `hormozi`, `pill`, `lime`, `oneword`, `cine`, `clean` | `"default"` |
| `auto_hook` | `true` / `false` | `false` |
| `auto_hook_style` | `pill`, `classic`, `dark`, `yellow`, `red`, `outline`, `outline_yellow` | `"pill"` |
| `auto_hook_seconds` | hook display duration in seconds | `5` |
| `export_srt` | export per-clip `.srt` files | `false` |
| `create_zip` | create `clips.zip` bundle | `false` |
| `keep_original` | keep downloaded source in `/kaggle/working` | `false` |
| `publish` | `{"user": "...", "platforms": ["youtube", "tiktok"], "clips": "all"}` | `None` |
| `webhook_url` | URL to POST `manifest.json` on completion | `None` |
| `gemini_model` | override `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) | `None` |

## Output format (`manifest.json`)

Every run writes `/kaggle/working/manifest.json` with each clip's `filename`, `title`, `hook`, `description`, `start`, `end`, `score`, `srt_file`, `published` status, and `cost_analysis`, so Hermes Agent can inspect or upload clips deterministically.
