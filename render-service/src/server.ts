import express, { type RequestHandler } from "express";
import { randomUUID, timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";
import path from "node:path";
import { getBundleLocation, initBundle } from "./bundle.js";
import { executeRender } from "./render-worker.js";
import { isLargeCanvas, localVideoUrl, renderRequestSchema } from "./render-input.js";

// --- Render status types ---

export type RenderStatus = "queued" | "rendering" | "done" | "error";

export interface RenderJob {
  renderId: string;
  jobId: string;
  clipIndex: number;
  largeCanvas: boolean;
  status: RenderStatus;
  progress: number;
  outputUrl?: string;
  error?: string;
}

// In-memory render job map
export const renderJobs = new Map<string, RenderJob>();

// --- Request validation schema ---

// --- Express app ---

const app = express();

const PORT = parseInt(process.env.PORT || "3100", 10);
const OUTPUT_DIR = process.env.OUTPUT_DIR || "/output";
const HOST = process.env.HOST || "127.0.0.1";
const COMPOSITION_PATH = "/_composition";

const allowLoopback: RequestHandler = (req, res, next) => {
  const peer = req.socket.remoteAddress;
  if (peer === "127.0.0.1" || peer === "::1" || peer === "::ffff:127.0.0.1") next();
  else res.sendStatus(404);
};

const requireRenderToken: RequestHandler = (req, res, next) => {
  let token = process.env.RENDER_SERVICE_TOKEN?.trim();
  if (!token) {
    try {
      token = readFileSync(path.join(OUTPUT_DIR, ".render-service-token"), "utf8").trim();
    } catch {
      res.sendStatus(503);
      return;
    }
  }
  if (!token || /[^!-~]/.test(token)) {
    res.sendStatus(503);
    return;
  }
  const supplied = Buffer.from(req.get("Authorization") ?? "");
  const expected = Buffer.from(`Bearer ${token}`);
  if (supplied.length === expected.length && timingSafeEqual(supplied, expected)) next();
  else res.sendStatus(401);
};

// Serve video files from the shared output volume so Remotion can access them via HTTP
app.use("/output", allowLoopback, express.static(OUTPUT_DIR, { dotfiles: "deny" }));
app.use("/render", requireRenderToken, express.json({ limit: "10mb" }));

// Health check
app.get("/health", (_req, res) => {
  res.json({ ok: true });
});

// Submit a render job
app.post("/render", (req, res) => {
  const parsed = renderRequestSchema.safeParse(req.body);

  if (!parsed.success) {
    res.status(400).json({
      error: "Invalid request body",
      details: parsed.error.issues,
    });
    return;
  }

  const { jobId, clipIndex, props } = parsed.data;
  const largeCanvas = isLargeCanvas(props.width, props.height);
  const active = [...renderJobs.values()].filter((job) => ["queued", "rendering"].includes(job.status));
  if (active.length >= 2 || active.some((job) => job.largeCanvas) || (largeCanvas && active.length > 0)) {
    res.status(429).json({ error: "The renderer is busy. Retry after a current render finishes." });
    return;
  }
  let resolvedVideoUrl: string;
  try {
    resolvedVideoUrl = localVideoUrl(props.videoUrl, jobId, OUTPUT_DIR, PORT);
  } catch {
    res.status(400).json({ error: "Use an available video belonging to this project." });
    return;
  }
  // Status history is bounded independently from project files on disk.
  for (const [id, existing] of renderJobs) {
    if (renderJobs.size < 100) break;
    if (["done", "error"].includes(existing.status)) renderJobs.delete(id);
  }
  const renderId = randomUUID();

  const job: RenderJob = {
    renderId,
    jobId,
    clipIndex,
    largeCanvas,
    status: "queued",
    progress: 0,
  };

  renderJobs.set(renderId, job);

  console.log(
    `[render] Queued render ${renderId} for job=${jobId} clip=${clipIndex}`
  );

  // Resolve video URL: convert frontend/backend URLs to renderer's own static server
  // The renderer serves /output/* from the shared Docker volume
  // Fire and forget - render runs in background
  executeRender({
    renderId,
    jobId,
    clipIndex,
    serveUrl: `http://127.0.0.1:${PORT}${COMPOSITION_PATH}/`,
    props: {
      videoUrl: resolvedVideoUrl,
      durationInFrames: props.durationInFrames,
      fps: props.fps,
      width: props.width,
      height: props.height,
      subtitles: props.subtitles ?? null,
      hook: props.hook ?? null,
      effects: props.effects ?? null,
    },
  }).catch((err) => {
    console.error(`[render] Unhandled error for ${renderId}:`, err);
    const existingJob = renderJobs.get(renderId);
    if (existingJob) {
      existingJob.status = "error";
      existingJob.error =
        err instanceof Error ? err.message : "Unknown error";
    }
  });

  res.status(202).json({ renderId, status: "queued" });
});

// Get render status
app.get("/render/:renderId", (req, res) => {
  const { renderId } = req.params;
  const job = renderJobs.get(renderId);

  if (!job) {
    res.status(404).json({ error: "Render not found" });
    return;
  }

  const response: Record<string, unknown> = {
    renderId: job.renderId,
    status: job.status,
  };

  if (job.progress !== undefined) {
    response.progress = job.progress;
  }
  if (job.outputUrl) {
    response.outputUrl = job.outputUrl;
  }
  if (job.error) {
    response.error = job.error;
  }

  res.json(response);
});

// --- Start server ---

async function main() {
  console.log("[render-service] Initializing Remotion bundle...");
  await initBundle();
  // Chromium loads the composition and source video from the same origin.
  app.use(COMPOSITION_PATH, allowLoopback, express.static(getBundleLocation()));
  console.log("[render-service] Bundle ready.");

  app.listen(PORT, HOST, () => {
    console.log(`[render-service] Listening on port ${PORT}`);
  });
}

main().catch((err) => {
  console.error("[render-service] Fatal error during startup:", err);
  process.exit(1);
});
