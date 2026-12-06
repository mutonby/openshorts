import fs from "node:fs";
import path from "node:path";
import { selectComposition, renderMedia } from "@remotion/renderer";
import { renderJobs } from "./server.js";

export interface RenderParams {
  renderId: string;
  jobId: string;
  clipIndex: number;
  serveUrl: string;
  props: {
    videoUrl: string;
    durationInFrames: number;
    fps: number;
    width: number;
    height: number;
    subtitles: unknown;
    hook: unknown;
    effects: unknown;
  };
}

/**
 * Executes a Remotion render in the background.
 * Updates the in-memory render job map with progress and final status.
 */
export async function executeRender(params: RenderParams): Promise<void> {
  const { renderId, jobId, clipIndex, serveUrl, props } = params;
  const job = renderJobs.get(renderId);

  if (!job) {
    console.error(`[render-worker] Job ${renderId} not found in map`);
    return;
  }

  let workingFile: string | undefined;
  try {
    job.status = "rendering";
    job.progress = 0;

    console.log(
      `[render-worker] Starting render ${renderId} (job=${jobId}, clip=${clipIndex})`
    );

    // Select the composition with the provided input props
    const composition = await selectComposition({
      serveUrl,
      id: "ShortVideo",
      inputProps: props,
      browserExecutable: process.env.PUPPETEER_EXECUTABLE_PATH,
    });

    // Determine output directory and file path
    const outputDir = process.env.OUTPUT_DIR
      ? path.resolve(process.env.OUTPUT_DIR)
      : path.resolve(import.meta.dirname, "../../output");

    const jobOutputDir = path.join(outputDir, jobId);
    const marked = path.basename(new URL(props.videoUrl).pathname).startsWith("wm_");
    const outputFileName = `${marked ? "wm_" : ""}remotion_${renderId}.mp4`;
    const outputLocation = path.join(jobOutputDir, outputFileName);
    workingFile = path.join(jobOutputDir, `.${outputFileName}`);

    console.log(`[render-worker] Output: ${outputLocation}`);

    // Render the video
    await renderMedia({
      composition,
      serveUrl,
      codec: "h264",
      crf: job.largeCanvas ? 18 : 22,
      colorSpace: Math.min(props.width, props.height) >= 1440 ? "bt709" : undefined,
      ...(job.largeCanvas ? {
        concurrency: 2,
        disallowParallelEncoding: true,
        mediaCacheSizeInBytes: 256 * 1024 ** 2,
        offthreadVideoCacheSizeInBytes: 256 * 1024 ** 2,
        offthreadVideoThreads: 2,
        x264Preset: "veryfast" as const,
      } : {}),
      inputProps: props,
      browserExecutable: process.env.PUPPETEER_EXECUTABLE_PATH,
      outputLocation: workingFile,
      onProgress: ({ progress }) => {
        const percent = Math.round(progress * 100);
        job.progress = percent;

        if (percent % 10 === 0) {
          console.log(`[render-worker] ${renderId} progress: ${percent}%`);
        }
      },
    });

    fs.renameSync(workingFile, outputLocation);
    workingFile = undefined;
    job.status = "done";
    job.progress = 100;
    job.outputUrl = `/videos/${jobId}/${outputFileName}`;

    console.log(`[render-worker] Render ${renderId} completed: ${outputLocation}`);
  } catch (err) {
    job.status = "error";
    job.error = err instanceof Error ? err.message : String(err);

    console.error(`[render-worker] Render ${renderId} failed:`, err);
  } finally {
    if (workingFile) {
      try {
        fs.rmSync(workingFile, { force: true });
      } catch (error) {
        console.warn(`[render-worker] Could not remove partial output for ${renderId}`, error);
      }
    }
  }
}
