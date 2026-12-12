import fs from "node:fs";
import path from "node:path";
import { z } from "zod";

export const isLargeCanvas = (width: number, height: number) => width * height > 1920 * 1080;

export const renderRequestSchema = z.object({
  jobId: z.string().regex(/^[A-Za-z0-9-]{1,64}$/),
  clipIndex: z.number().int().min(0).max(10000),
  props: z.object({
    videoUrl: z.string().min(1).max(8192),
    durationInFrames: z.number().int().positive().max(36000),
    fps: z.number().positive().max(60),
    width: z.number().int().min(2).max(3840),
    height: z.number().int().min(2).max(3840),
    subtitles: z.unknown().nullable().optional(),
    hook: z.unknown().nullable().optional(),
    effects: z.unknown().nullable().optional(),
  }).refine((props) => props.durationInFrames / props.fps <= 600 &&
    props.width * props.height <= 3840 * 2160,
  "The render must fit a ten-minute clip and a 4K frame"),
});

/** Chromium renders only an existing video belonging to this local project. */
export function localVideoUrl(videoUrl: string, jobId: string, outputDir: string, port: number): string {
  const url = new URL(videoUrl, "http://localhost");
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) {
    throw new Error("Use a project video URL");
  }
  const pathname = decodeURIComponent(url.pathname);
  const match = pathname.match(/^\/(?:videos|output)\/([^/]+)\/([^/]+)$/);
  if (!match || match[1] !== jobId || !match[2].endsWith(".mp4") ||
      match[2].startsWith(".") || match[2].includes("\\") || match[2].includes("\0")) {
    throw new Error("Use a video belonging to the requested project");
  }
  const root = fs.realpathSync(outputDir);
  const directory = path.join(root, jobId);
  const file = path.join(directory, match[2]);
  if (fs.lstatSync(directory).isSymbolicLink() || fs.lstatSync(file).isSymbolicLink() ||
      path.dirname(fs.realpathSync(file)) !== directory || !fs.statSync(file).isFile()) {
    throw new Error("The project video is unavailable");
  }
  return `http://127.0.0.1:${port}/output/${encodeURIComponent(jobId)}/${encodeURIComponent(match[2])}`;
}
