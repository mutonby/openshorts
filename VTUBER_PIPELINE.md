# $0 Automated Twitch VTuber Clipping Pipeline (Oracle ARM64 + Kaggle T4 x2)

A strict two-part, zero-cost architecture:
- **Oracle Cloud ARM64 control plane (`oracle_control/`)** — 1 core / 6 GB RAM running Hermes Agent connected to Discord. **Never downloads video files or runs FFmpeg.** Polls Twitch Helix, downloads chat replay JSON only, scores 15-second message + emote velocity buckets, picks up to **10 × 5-minute hype windows** (~50 min total), pushes `job_payload/job.json` to a private Kaggle dataset, and triggers the GPU batch.
- **Headless Kaggle T4 x2 GPU worker (`kaggle_worker/`)** — Downloads only the 10 × 5-minute slices via `TwitchDownloaderCLI`, runs FFmpeg `volumedetect` DMCA-mute detection **on every slice before concatenating**, stream-copy concatenates clean slices into one highlight VOD, runs local OpenShorts (`serve.py`, `API_FRONT_WORKERS=0`, `AUTO_LAYOUT=1`, `GEMINI_MODEL=gemini-4-hydrogen`, T4 GPU Parakeet + NVENC), ranks clips by `virality_score` descending to select the **top 10 Shorts** (strictly `< 59s`), and uploads straight to Buffer (`tus` + GraphQL `createPost`) before deleting all temp files.

---

## 1. Lock `~/.hermes/.env` on Oracle ARM64

Create `~/.hermes/.env` containing **only** the four control-plane credentials (never pass Twitch credentials to Kaggle):

```bash
cat <<'EOF' > ~/.hermes/.env
GEMINI_API_KEY=your_gemini_api_key
TWITCH_CLIENT_ID=your_twitch_client_id
TWITCH_CLIENT_SECRET=your_twitch_client_secret
KAGGLE_API_TOKEN=your_kaggle_api_key
KAGGLE_USERNAME=your_kaggle_username
EOF
chmod 600 ~/.hermes/.env
```

Also install the Kaggle CLI and place `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`) with `{"username": "<KAGGLE_USERNAME>", "key": "<KAGGLE_API_TOKEN>"}`:

```bash
pip install --user kaggle
```

---

## 2. Install `TwitchDownloaderCLI` (LinuxArm64) on Oracle

```bash
mkdir -p ~/.local/bin
curl -sSL https://api.github.com/repos/lay295/TwitchDownloader/releases/latest \
  | grep -o 'https://[^"]*LinuxArm64[^"]*CLI[^"]*\.zip' \
  | head -n 1 \
  | xargs curl -sSL -o /tmp/tdcli.zip
unzip -o /tmp/tdcli.zip -d ~/.local/bin
chmod +x ~/.local/bin/TwitchDownloaderCLI
rm -f /tmp/tdcli.zip
~/.local/bin/TwitchDownloaderCLI --version
```

---

## 3. Fetch Buffer Organization & Channel IDs (One-Time)

Run locally (or on Oracle) with your Buffer API token:

```bash
BUFFER_API_KEY=your_buffer_token python3 oracle_control/scripts/fetch_buffer_ids.py
```

Copy the printed `BUFFER_ORG_ID` and comma-separated `BUFFER_CHANNEL_IDS` (YouTube Shorts / TikTok) for Step 5.

---

## 4. Create the Private Kaggle Queue Dataset

Replace `<KAGGLE_USERNAME>` in both [job_payload/dataset-metadata.json](job_payload/dataset-metadata.json) and [kaggle_worker/kernel-metadata.json](kaggle_worker/kernel-metadata.json), then initialize the private dataset once:

```bash
sed -i 's/<KAGGLE_USERNAME>/YOUR_ACTUAL_USERNAME/g' \
  job_payload/dataset-metadata.json \
  kaggle_worker/kernel-metadata.json

kaggle datasets create -p job_payload
```

Verify on Kaggle that `<KAGGLE_USERNAME>/clip-job-queue` exists and is **Private**.

---

## 5. Save the Private Kaggle Worker Once in the Web UI (Attaching Secrets)

> **Important:** Saving the empty private kernel once in the Kaggle web UI with Secrets attached prevents CLI `"Notebook not found"` errors and binds Kaggle User Secrets to the kernel slug.

1. Open Kaggle → **Code → New Notebook** (or import `kaggle_worker/VTuber_Worker.ipynb` for interactive testing).
2. Set the notebook title/slug to **`openshorts-vtuber-worker`** (matching `kaggle_worker/kernel-metadata.json`), set **Sharing → Private**.
3. Under **Settings**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
4. Under **Input → Add Input**, attach your private dataset `<KAGGLE_USERNAME>/clip-job-queue`.
5. Under **Add-ons → Secrets**, add and toggle **ON** for this notebook:
   - `GEMINI_API_KEY`
   - `BUFFER_API_KEY` *(omit for a dry run that saves top-10 MP4s to `/kaggle/working/clips/`)*
   - `BUFFER_ORG_ID`
   - `BUFFER_CHANNEL_IDS` *(comma-separated, e.g. `ch_yt_123,ch_tt_456`)*
6. *(Optional fallback)* If a future CLI `kaggle kernels push` detaches User Secrets, attach a private Kaggle dataset containing a `.env` file with those same 4 keys — `worker.py` falls back to `/kaggle/input/*/.env` automatically.
7. Click **Save Version** (Quick Save) once.

---

## 6. Manual Dry-Run on One Real Twitch VOD (Before Activating Cron)

1. Test hype-window extraction on Oracle **without** pushing to Kaggle:

```bash
python3 oracle_control/scripts/twitch_watcher.py \
  --vod-id 2952188930 \
  --cli ~/.local/bin/TwitchDownloaderCLI \
  --dry-run
cat job_payload/job.json
```

2. Inspect `job_payload/job.json` (confirm 10 × 5-min windows `[start_sec, end_sec]`), then run one real push:

```bash
kaggle datasets version -p job_payload -m "dryrun_vod_2952188930"
sleep 15
kaggle kernels push -p kaggle_worker
kaggle kernels status <KAGGLE_USERNAME>/openshorts-vtuber-worker
```

3. Once status is `complete`, inspect the output summary:

```bash
kaggle kernels output <KAGGLE_USERNAME>/openshorts-vtuber-worker -p /tmp/dryrun_out
cat /tmp/dryrun_out/run_summary.json
```

---

## 7. Register the Hermes Cron Jobs on Oracle

Symlink (or copy) the watcher script into `~/.hermes/scripts/`:

```bash
mkdir -p ~/.hermes/scripts
ln -sf "$(pwd)/oracle_control/scripts/twitch_watcher.py" ~/.hermes/scripts/twitch_watcher.py
ln -sf "$(pwd)/oracle_control/scripts/weekly_vtuber_sync.py" ~/.hermes/scripts/weekly_vtuber_sync.py
chmod +x oracle_control/scripts/twitch_watcher.py oracle_control/scripts/weekly_vtuber_sync.py
```

Register the **15-minute zero-token (`no_agent`)** watcher job in Hermes with delivery routed to `"discord"`:

```json
{
  "name": "vtuber-twitch-watcher",
  "schedule": "*/15 * * * *",
  "no_agent": true,
  "command": "python3 ~/.hermes/scripts/twitch_watcher.py --cli ~/.local/bin/TwitchDownloaderCLI",
  "delivery": "discord"
}
```

- On idle ticks (no new VOD and no finished Kaggle batch), `twitch_watcher.py` prints **nothing** to stdout → Discord stays completely silent.
- When a Kaggle batch completes, it prints a concise summary (channel, clips ranked & queued, top virality scores, skipped DMCA-muted slices, any errors) → Hermes posts it to Discord.

And register the **weekly indie rotation sync** (pipe `last30days` output into `weekly_vtuber_sync.py`):

```bash
last30days --topic "indie vtuber twitch" | python3 ~/.hermes/scripts/weekly_vtuber_sync.py
```
