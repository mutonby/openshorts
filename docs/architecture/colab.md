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
for 18.1.1 (18.1.0 is yanked); Deno is added. They go into a venv under
`/content/openshorts-runtime` that sees exactly what the notebook kernel sees
and shadows it with the lock's pins, so the kernel is never changed. Colab's
Python 3.13 (deadsnakes) has no `ensurepip` (`python3.13-venv` is not
installed), and its kernel loads packages from folders a
`--system-site-packages` venv does not inherit: that venv had neither pip nor
torch. So the venv is made `--without-pip`, and `_openshorts_kernel.pth` adds
the kernel's own package folders after the venv's (`site.addsitedir`, so their
`.pth` files run). Colab's torch, CUDA wheels and pip come from there, and pip
puts a different pinned version into the venv without touching the kernel's.
The venv counts as built only once `.openshorts-venv-ok` is written; one a
failed run left behind is rebuilt. GPU runtimes write `onnxruntime-gpu` last (one import package,
two distributions, as in the Dockerfile), and the server's `LD_LIBRARY_PATH`
gets every `nvidia/*/lib` in any of those folders (CTranslate2 and onnxruntime load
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

`osc.setup()` rebuilds `dashboard/dist` whenever the dashboard's git tree
differs from the one the build on disk came from (`dashboard.built` in the
runtime folder): on a VM that ran before, cell 1 moving to newer code must
not leave the old build served. A running API is reused by `osc.start()`; when
it started from another commit (`server.code`) it says so, and `osc.stop()`
plus the cell again loads the new code.

With `DASHBOARD_DIR` set the API mounts the built dashboard at `/` after every
route (never in the Cloud edition), so the app and `/api` share one origin and
one port. `osc.start()` shows it inside the cell's output with
`google.colab.output.serve_kernel_port_as_iframe` (height from the notebook's
slider). Colab's new-tab proxy (`serve_kernel_port_as_window` / `proxyPort`)
is deprecated, because browser storage partitioning breaks it, so the tab link
is only `osc.start(view="tab")`. Inside the iframe the dashboard's
localStorage is partitioned but works, and the server sets no `X-Frame-Options`.

`/api/config` reports `serverGeminiKey` (a yes/no, never the key) so the
dashboard does not ask again for a key the server already has from Colab
Secrets, and `uploadPostOptional` (`UPLOAD_POST_OPTIONAL=1`, set by the
launcher, never in the Cloud edition) so it makes clips without an Upload-Post
key. Posting to socials still needs one. A Docker self-host can set the same
variable.

The other Colab Secrets work the same way: `serverKeys` says yes/no for
`UPLOAD_POST_API_KEY`, `ELEVENLABS_API_KEY` and `FAL_KEY`, the dashboard
treats each feature as configured with either a typed key or the server's, and
the API falls back to the server's key when a request sends none
(`app.self_host_key`, `resolve_upload_post`). A key typed in Settings wins.
Never in the Cloud edition, and never passed to job processes
(`CHILD_ENV_DENYLIST`).

## Known limits

* YouTube often bot-checks Google datacenter IPs: a `YOUTUBE_COOKIES` secret
  (or `osc.configure(youtube_cookies_file=...)`), or upload the video.
* No `osrender`: the GPU reframe and burn passes fall back to ffmpeg, as on any
  host without the binary.
* The free Colab tier disconnects idle sessions and caps GPU time; long jobs
  can be cut short. Save to Drive as you go.
