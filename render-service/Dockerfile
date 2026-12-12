# Base images are pinned by digest (@sha256): the tag is only a label.
# To update one: docker buildx imagetools inspect <tag> and paste the new digest.
FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee

# Install Chromium and FFmpeg for Remotion rendering
RUN apt-get update && \
    apt-get install -y --no-install-recommends chromium ffmpeg && \
    rm -rf /var/lib/apt/lists/*

ENV PUPPETEER_EXECUTABLE_PATH=/usr/bin/chromium
ENV REMOTION_BUNDLE_PATH=/app/remotion
ENV OUTPUT_DIR=/output
ENV HOST=0.0.0.0

WORKDIR /app

# Copy render service source
COPY render-service/package.json render-service/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY render-service/tsconfig.json ./
COPY render-service/src/ ./src/

# Copy remotion source for bundling
COPY remotion/package.json remotion/package-lock.json /app/remotion/
COPY remotion/tsconfig.json /app/remotion/tsconfig.json
COPY remotion/src/ /app/remotion/src/
COPY dashboard/src/remotion/ /app/dashboard/src/remotion/
COPY dashboard/public/fonts/ /app/dashboard/public/fonts/

# Install remotion deps
RUN cd /app/remotion && npm ci --no-audit --no-fund

# Build TypeScript
RUN npm run build

# Not root: Chromium and ffmpeg render user-supplied content here, and the
# container mounts the output directory read-write. The image's own `node`
# user (uid 1000, the usual owner of a self-host's output/) runs it; only
# webpack's bundle cache needs to be writable inside /app.
RUN mkdir -p /app/remotion/node_modules/.cache \
    && chown -R node:node /app/remotion/node_modules/.cache
USER node

EXPOSE 3100
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3100)+'/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "dist/server.js"]
