// How far a running job is, read from its own log: the pipeline says how many
// clips it found, then names each one as it finishes. Both lines read the same
// in the curated cloud log and in the raw self-hosted one.
const FOUND = /Found (\d+) (?:viral )?clips/;
const READY = /Clip (\d+) ready/;
const DOWNLOADING = /Downloading (?:video|source|audio)|Download attempt|\[download\]\s+\d/i;
const DOWNLOAD_PROGRESS = /^(?:📥 )?Downloading (?:source|audio)… ([0-9.,% A-Za-z·]+ received)$/;
const TRANSCRIBING = /Audio ready ahead|focused transcription|Transcribing(?:…| audio| video| selected| remaining source)/i;
const SELECTING = /Finding the best moments|finding moments in the picture|Analyzing with (?:Gemini|local LLM)|Silent video.*analyzing/i;
const VIDEO_DOWNLOADED = /Video downloaded|Audio downloaded for discovery|Download succeeded|\[download\] Download completed|\[FixupM3u8\]/i;

// What each plan gets out of one video (the server enforces it; this is copy).
// The free plan: its best clips, fewer while the free queue is busy.
export const FREE_CLIPS_PER_VIDEO = 2;
export const FREE_CLIPS_QUIET = 4;
export const MAX_CLIPS_PER_VIDEO = 15;

// Works with raw self-hosted logs and the curated Cloud progress lines.
export function clipProgress(logs) {
  let total = 0;
  let stage = 'Starting job';
  let transfer = null;
  const ready = new Set();
  for (const line of logs || []) {
    const text = String(line);
    const found = FOUND.exec(text);
    if (found) {
      total = Number(found[1]);
      continue;
    }
    const done = READY.exec(text);
    if (done) ready.add(done[1]);
    const update = DOWNLOAD_PROGRESS.exec(text);
    if (update) transfer = update[1];
    else if (VIDEO_DOWNLOADED.test(text) || /Download attempt/.test(text)) transfer = null;
    if (/Scanning stream audio|^Hype scan:/i.test(text)) stage = 'Scanning stream for highlights';
    else if (/Checking \d+ extra gameplay ranges/i.test(text)) stage = 'Checking extra gameplay ranges';
    else if (/Checking source evidence|Preparing candidate previews/i.test(text)) stage = 'Checking candidate moments';
    else if (SELECTING.test(text)) stage = 'Finding clip moments';
    else if (TRANSCRIBING.test(text) && stage !== 'Finding clip moments') stage = 'Transcribing audio';
    else if (DOWNLOADING.test(text) && stage === 'Starting job') stage = 'Downloading source';
    else if (VIDEO_DOWNLOADED.test(text) && stage === 'Downloading source') stage = 'Preparing source';
  }
  const rendered = total ? Math.min(ready.size, total) : 0;
  if (total) stage = rendered === total ? 'Finalizing clips' : 'Rendering clips';
  return { total, ready: rendered, stage, transfer };
}

export function lastJobError(logs = []) {
  const latest = [...logs].reverse();
  return latest.find((line) => /❌/.test(line))
    || latest.find((line) => /(?:^|\s)(?:\w*Error|Exception|FATAL):/i.test(line))
    || 'See the processing log for details.';
}
