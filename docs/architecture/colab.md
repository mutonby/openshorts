# Google Colab

`colab/OpenShorts.ipynb` runs the self-hosted app on a Colab VM; every cell
calls `colab/launcher.py`. The image and docker-compose are untouched: Colab
is a second way to run the same code, not a fork of it.

## What differs from the image, and how it is bridged

| Image | Colab | Bridge |
|---|---|---|
| Python 3.11 | Python 3.13 | Same code; deps derived from the lock (below) |
| mediapipe 0.10.14 (`mp.solutions`) | only 0.10.30+ installs on 3.13, Tasks API only | `mediapipe_compat` |
| torch from the lock | Colab's own CUDA build of torch | not reinstalled |
| Vite dev server on its own port | one proxied URL per port | `DASHBOARD_DIR`: the API serves `dashboard/dist` at `/` |
| Deno, bgutil, fonts, YOLO weights baked in | nothing | `osc.setup()` installs/caches them |
| persistent volume | VM wiped at session end | `osc.save_to_drive()` |

### Dependencies

`launcher.colab_requirements` reads `requirements-gpu.lock` and drops what
Colab ships (torch, torchvision, triton, `nvidia-*`, `cuda-*`) and jax (only
mediapipe 0.10.14 wanted it); `OVERRIDES` swaps mediapipe for 0.10.35 and `av`
for 18.1.1 (18.1.0 is yanked); Deno is added. They go into a venv created with
`--system-site-packages` under `/content/openshorts-runtime`: it sees Colab's
torch but shadows everything else with the lock's pins, so the notebook kernel
is never changed. GPU runtimes write `onnxruntime-gpu` last (one import package,
two distributions, as in the Dockerfile), and the server's `LD_LIBRARY_PATH`
gets every `site-packages/nvidia/*/lib` (CTranslate2 and onnxruntime load
cuBLAS/cuDNN by name). `YTDLP_FLOOR` and `BGUTIL_TAG` are checked against the
Dockerfile and the lock by `tests/test_colab_launcher.py`.

### MediaPipe

No mediapipe built for Python 3.13 has `mp.solutions`. Callers never touch it:
they call `mediapipe_compat.face_detection()` / `selfie_segmentation()`, which
return the legacy objects where they exist (the image: unchanged behaviour) and
otherwise the same interface over the Tasks API. Full range (what every caller
asks for) runs `face_detection_full_range_sparse.tflite`, the very file the
legacy API ran; Google's newer Tasks full-range model found 3 of 9 faces the
legacy one found on the same frames, the sparse file all 9 (mean IoU 0.87).
Short range and the selfie segmenter use the Tasks models (IoU 0.98, identical
person masks). Models are pinned by URL and sha256 and cached in
`MEDIAPIPE_MODEL_DIR`; `osc.setup()` fetches them before any job runs. The
Tasks runtime needs `libgles2`/`libegl1` (Colab has them; setup installs them
where missing).

### The dashboard on one port

Colab exposes a VM port as one `https://…` URL (`google.colab.kernel.proxyPort`),
reachable only by the signed-in user. With `DASHBOARD_DIR` set the API mounts
the built dashboard at `/` after every route (never in the Cloud edition), so
the app and `/api` share that origin. `/api/config` reports `serverGeminiKey`
(a yes/no, never the key) so the dashboard does not ask again for a key the
server already has from Colab Secrets.

## Known limits

* YouTube often bot-checks Google datacenter IPs: a `YOUTUBE_COOKIES` secret
  (or `osc.configure(youtube_cookies_file=...)`), or upload the video.
* No `osrender`: the GPU reframe and burn passes fall back to ffmpeg, as on any
  host without the binary.
* The free Colab tier disconnects idle sessions and caps GPU time; long jobs
  can be cut short. Save to Drive as you go.
