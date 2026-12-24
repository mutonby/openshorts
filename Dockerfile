# syntax=docker/dockerfile:1.7
# Base images are pinned by digest (@sha256): the tag is only a label.
# To update one: docker buildx imagetools inspect <tag> and paste the new digest.
# Multi-stage build for smaller final image
FROM python:3.11-slim@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79 AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt requirements-billing.txt requirements-cpu.lock requirements-gpu.lock ./
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir pip==26.3
# torch from PyPI bundles ~16 CUDA/triton wheels (several GB) even when nothing
# will ever use a GPU. CPU builds take the same versions from PyTorch's CPU
# index first (keep the two pins in step with requirements.txt).
ARG GPU=0
RUN if [ "$GPU" != "1" ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchvision==0.26.0; \
    fi
# Every other Python package comes from a full lock (direct and transitive
# deps at exact versions) installed with --no-deps, so nothing unpinned gets
# in. requirements-gpu.lock adds the user-space CUDA libs (cuBLAS 12 + cuDNN 9
# for CTranslate2, onnx-asr + onnxruntime-gpu for Parakeet; the NVIDIA runtime
# injects the driver). pip check fails the build if a lock misses a dependency;
# the --no-index pass fails it if requirements*.txt lists something the lock
# does not have. The billing deps are installed always so one image serves
# both modes; they are only imported when BILLING_ENABLED is set.
#
# onnxruntime and onnxruntime-gpu are two distributions of ONE import package:
# both write onnxruntime/capi/, and whichever pip unpacks last is the one that
# runs. The GPU lock needs both names (faster-whisper requires "onnxruntime",
# so pip check fails without it), and inside one pip install the CPU wheel
# landed last: Parakeet got only the CPU provider and every transcription ran
# on the CPU. So the GPU build writes onnxruntime-gpu again on top (same
# version, from the lock) and fails unless the CUDA provider is compiled in.
# get_available_providers() lists what the build has, no GPU needed at build time.
#
# mediapipe 0.10.14 is gone from PyPI; the 0.10.15 wheel declares numpy<2 but
# runs on the lock's numpy 2 (face detection and segmentation give the same
# results as 0.10.14 did). That one line of pip check is let through; any
# other broken requirement still fails the build.
RUN if [ "$GPU" = "1" ]; then LOCK=requirements-gpu.lock; else LOCK=requirements-cpu.lock; fi \
 && pip install --no-cache-dir --no-deps -r "$LOCK" \
 && if [ "$GPU" = "1" ]; then \
      pip install --no-cache-dir --no-deps --force-reinstall \
        "$(grep -E '^onnxruntime-gpu==' requirements-gpu.lock)" \
      && python -c "import onnxruntime as o, sys; p = o.get_available_providers(); print('onnxruntime providers:', p); sys.exit('CUDAExecutionProvider' not in p)"; \
    fi \
 && { pip check > /tmp/pipcheck.txt; \
      grep -vE '^(No broken requirements found\.|mediapipe 0\.10\.15 has requirement numpy<2, but you have numpy 2\.)' /tmp/pipcheck.txt \
      && { echo "pip check failed:"; cat /tmp/pipcheck.txt; exit 1; } || true; rm -f /tmp/pipcheck.txt; } \
 && pip install --no-index --no-deps -q -r requirements.txt -r requirements-billing.txt

# osrender (osrender/, Rust): renders a reframed clip in one pass on the GPU
# (gpu_render.py). Only GPU builds compile it; the CPU image ships without it
# and renders through ffmpeg. It links the same Debian FFmpeg libraries the
# final stage installs, so both stages must stay on the same Debian release.
FROM rust:1-slim-trixie@sha256:7eab7ce19273ce785e0ca7578bdf7bc1fcbae621775a8197379a04c9f6e03cd5 AS osrender
ARG GPU=0
# Install build deps BEFORE copying source so edits under osrender/ never re-run apt-get.
RUN if [ "$GPU" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends \
        pkg-config clang libclang-dev libavcodec-dev libavformat-dev libavutil-dev \
        libavfilter-dev libavdevice-dev libswscale-dev libswresample-dev libass-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi
COPY osrender /src/osrender
RUN --mount=type=cache,id=openshorts-cargo-reg,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,id=openshorts-osrender-target,target=/src/osrender/target,sharing=locked \
    mkdir -p /out && if [ "$GPU" = "1" ]; then \
      cd /src/osrender && cargo build --release --locked \
      && cp target/release/osrender /out/; \
    fi

# Final stage
FROM python:3.11-slim@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79

WORKDIR /app

# Install FFmpeg, OpenCV deps, Node.js + npm + git (for yt-dlp JS + bgutil build).
# fontconfig + fonts-liberation back the subtitle font choices: without real
# fonts libass falls back to DejaVu for every UI option (issue #57).
# fonts-noto-core (~42 MB) is the glyph fallback for every other script:
# Arabic, Hebrew, Devanagari, Bengali, Thai... burned as tofu boxes without it
# (issue #89). libass shapes and orders RTL text itself once a font has the glyphs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    fontconfig \
    fonts-liberation \
    fonts-noto-core \
    fonts-noto-color-emoji \
    && rm -rf /var/lib/apt/lists/*

# Node.js 22 from NodeSource: Debian's nodejs package is Node 20, which no
# longer gets security fixes. The bgutil token provider below runs on it.
# One exact package, checked against its sum (to update: the new version and
# the SHA256 of each architecture's Packages file in the same repository).
ARG NODE_VERSION=22.24.0-1nodesource1
ARG NODE_SHA256_AMD64=384f24b2dc3cf55adcfc940e4859589bf620e2f301bd41211d80a9ea2b3a3a2d
ARG NODE_SHA256_ARM64=e04ee5cb025493fbf766af7d52429250b335831dcbb1de404e28897f05abe8ea
RUN arch="$(dpkg --print-architecture)" \
    && case "$arch" in \
         amd64) sum="$NODE_SHA256_AMD64" ;; \
         arm64) sum="$NODE_SHA256_ARM64" ;; \
         *) echo "no Node.js package pinned for $arch"; exit 1 ;; \
       esac \
    && curl -fsSL --retry 3 -o /tmp/nodejs.deb \
         "https://deb.nodesource.com/node_22.x/pool/main/n/nodejs/nodejs_${NODE_VERSION}_${arch}.deb" \
    && echo "$sum  /tmp/nodejs.deb" | sha256sum -c - \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/nodejs.deb \
    && rm -rf /tmp/nodejs.deb /var/lib/apt/lists/*

# Deno JS runtime — required by yt-dlp for some extractor challenges.
COPY --from=denoland/deno:bin@sha256:b507583d3c68ba69f3ed2ce5969ae5b8b70f43421c781279c7aea06435263543 /deno /usr/local/bin/deno

# Helper token provider, baked in as a local Node script (no separate service).
# By commit (2.0.2), and its dependencies from its own lock file. Its plugin in
# requirements-ytdlp.lock is the same version: raise both together.
ARG BGUTIL_COMMIT=26475e9d3665b972c4aeb83b4dbaafcf64b88438
RUN git init -q /opt/bgutil-provider && cd /opt/bgutil-provider \
    && git fetch -q --depth 1 https://github.com/Brainicism/bgutil-ytdlp-pot-provider "$BGUTIL_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && cd server \
    && npm ci --no-audit --no-fund \
    && npx tsc \
    && npm cache clean --force
ENV BGUTIL_SCRIPT_PATH=/opt/bgutil-provider/server/build/generate_once.js

# Copy virtual env from builder
COPY --from=builder /opt/venv /opt/venv
# Empty on CPU builds.
COPY --from=osrender /out/ /usr/local/bin/
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# GPU runtime wiring — harmless no-ops on CPU builds / hosts without the
# NVIDIA runtime. LD_LIBRARY_PATH points at the pip-installed CUDA libs
# (paths simply don't exist in CPU images); DRIVER_CAPABILITIES asks the
# runtime for compute (CUDA) + video (NVENC) driver libs.
ENV LD_LIBRARY_PATH=/opt/venv/lib/python3.11/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cu13/lib
ENV NVIDIA_DRIVER_CAPABILITIES=compute,video,utility

# yt-dlp (a nightly: it updates frequently) plus its helper plugin, at exact
# versions and sums, over the older ones of the lock above. In a layer of its
# own because it moves on its own: raise it whenever YouTube ships a player the
# installed build cannot read (the JS challenges fail and every format goes
# missing).
RUN --mount=type=bind,source=requirements-ytdlp.lock,target=/tmp/ytdlp.lock \
    pip install --no-cache-dir --no-deps --require-hashes -r /tmp/ytdlp.lock

# The app runs as this user; the code below stays root's, so the process that
# serves it (and every program it starts) can read it and not rewrite it.
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

COPY . .

# Every ffmpeg the app starts goes through bin/ffmpeg, which caps its decoder
# and filter threads (docs/architecture/jobs-and-deploys.md). Uncapped, each
# one sized its pools to the whole machine; at 2 the same encode used less
# than half the CPU and finished sooner on a busy host, byte-identical.
ENV PATH="/app/bin:$PATH" FFMPEG_THREADS=2

# Register the bundled fonts (Anton for Impact) and the UI-name -> real-font
# aliases with fontconfig so libass resolves what the subtitle modal offers.
RUN mkdir -p /usr/local/share/fonts/openshorts \
    && cp fonts/*.ttf /usr/local/share/fonts/openshorts/ \
    && cp fonts/openshorts-fontmap.conf /etc/fonts/conf.d/60-openshorts.conf \
    && fc-cache -f

# The bytecode the app would otherwise write next to its code on first import,
# and the YOLO model (checked before anything loads it).
RUN python -m compileall -q /app/*.py /app/cloud \
    && curl -fsSL --retry 3 -o yolov8n.pt \
         https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt \
    && echo "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36  yolov8n.pt" | sha256sum -c - \
    && HOME=/app python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# What the app writes: its data, and the caches libraries keep under its home
# (/app). /app/.cache/huggingface exists in-image so a persistent volume
# mounted there inherits writable ownership for the ASR model downloads.
RUN mkdir -p /app/uploads /app/output /app/.cache/huggingface /app/.nv \
        /app/.config/Ultralytics /app/.config/matplotlib /tmp/Ultralytics \
    && chown -R appuser:appuser /app/uploads /app/output /app/.cache /app/.nv \
        /app/.config/Ultralytics /app/.config/matplotlib /tmp/Ultralytics

# Switch to non-root user
USER appuser

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI app. --proxy-headers + --forwarded-allow-ips trust the reverse
# proxy's X-Forwarded-Proto so generated URLs (e.g. the OAuth redirect_uri) use
# https in production instead of the internal http scheme.
# --timeout-graceful-shutdown bounds how long uvicorn waits for in-flight
# connections once app.py's drain has handed it the SIGTERM. Without it the
# default is "forever": an open range download of /api/source kept the old
# container alive for the whole 900 s stop grace period on 2026-08-25, with
# its listening socket already closed, so Traefik sent half of all requests
# to a dead port (alternating 502/200) for 15 minutes.
# Readiness for the reverse proxy: Traefik (docker provider) only routes to
# containers whose health is "healthy", so a new instance gets no traffic until
# it answers and an instance that received SIGTERM (503 from /health/ready)
# is dropped within interval*retries, while its socket is still open. Coolify's
# rolling update also waits on this before stopping the old container. The
# app is up in ~3 s; start-period covers slow disks. curl is installed above
# for this: when the Coolify health check is enabled it replaces this
# HEALTHCHECK with its own curl/wget command, and an image without either
# reports unhealthy forever and every deploy rolls back (2026-08-25).
HEALTHCHECK --interval=3s --timeout=3s --start-period=5s --retries=10 \
  CMD curl -sf http://127.0.0.1:8000/health/ready > /dev/null || exit 1

# serve.py starts uvicorn with exactly those flags: one process by default,
# or (API_FRONT_WORKERS=N) an engine on a local socket plus N front processes
# on port 8000, so the API uses more than one core
# (docs/architecture/multiprocess-api.md). uvloop and httptools (in the
# locks) are picked up by uvicorn on their own.
CMD ["python", "serve.py"]
