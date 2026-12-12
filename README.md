# Klipperz

**Paste a long video, pick how many clips you want, get finished shorts.** Klipperz watches gameplay the way a viewer does, finds the crashes, escapes and reactions, and returns captioned vertical clips that have been checked frame by frame. It runs on your own computer.

> Klipperz is a fork of [OpenShorts](https://github.com/mutonby/openshorts) (MIT). OpenShorts provides the base: the job system, transcription, reframing, captions, editor and publishing. The section below lists what this fork adds. The original README is in [README.openshorts.md](README.openshorts.md).

## What this fork adds

| | What it does | Where |
|---|---|---|
| **Automatic clips** | One form: source, number of clips, length, kind of content, shape, quality. No step where you approve moments by hand. | `dashboard/src/components/CreateClips.jsx` |
| **Gameplay picker** | Gemini watches the footage with its sound instead of reading the transcript. A game's best moment is often silent. | `gaming_moments.py` |
| **Incident-aware cuts** | Finds the hard cuts in a compilation and keeps each clip on one incident, within the length you asked for. | `moment_bounds.py` |
| **Explained score** | Every clip shows why it ranked where it did. | `clip_score.py` |
| **Honest counts** | If the video has fewer good moments than you asked for, it says why instead of adding filler. | `candidate_review.py` |
| **Campaigns** | Adds a sponsor's watermark and full ending to every clip, and the words its caption must have. | `campaigns.py` |
| **Checks on the finished file** | Black or frozen frames, silence, sync, length. For campaigns it compares the watermark and ending with the originals, pixel by pixel and by waveform. | `clip_qa.py` |

## How it works

```mermaid
flowchart LR
  A[Link or file] --> B[Transcribe]
  A --> C[Watch each stretch with sound]
  B --> C
  C --> D[Score and rank]
  D --> E[Fit between hard cuts]
  E --> F[Check against frames]
  F --> G[Reframe, title, captions]
  G --> H[Campaign watermark and ending]
  H --> I[Check the finished file]
```

Python and FastAPI run the pipeline, FFmpeg the video work, TransNetV2 and OpenCV the shot and face analysis, faster-whisper the transcription, Gemini the picking. The dashboard is React and Vite.

## Run it

You need Docker, about 8 GB of RAM and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
docker compose up --build
```

Open `http://localhost:5175`, paste a link, and press **Generate clips**. A CPU is enough; a long gameplay video takes a while on a laptop.

## Tests

```bash
pytest tests/ -v
cd dashboard && npm run lint && npm test && npm run build
```

The campaign and file checks are tested on real renders, including ones with a missing watermark, a cut ending and a muted ending.

## Limits

- The score ranks moments within one video. It does not predict views.
- Software cannot tell where footage comes from. You are responsible for the rights to what you clip, and a public link is not permission.
- Passing the checks is not approval by a campaign.

## License

MIT, like OpenShorts (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). The `cloud/` folder is OpenShorts' hosted edition and has [its own commercial license](cloud/LICENSE). Klipperz is not affiliated with OpenShorts.
