import type { CaptionOverride, CaptionWord } from "./types";

export interface CaptionBlock {
  words: CaptionWord[];
  startMs: number;
  endMs: number;
  text: string;
  override?: CaptionOverride;
}

/**
 * Groups word-level captions into display blocks.
 * Same logic as OpenShorts' generate_srt: max chars per block, max duration per block.
 */
export function groupCaptionsIntoBlocks(
  captions: CaptionWord[],
  maxChars = 20,
  maxDurationMs = 2000,
  maxWords?: number,
  overrides: CaptionOverride[] = []
): CaptionBlock[] {
  const blocks: CaptionBlock[] = [];
  let currentWords: CaptionWord[] = [];
  let currentOverride: CaptionOverride | undefined;

  const finish = () => {
    if (!currentWords.length) return;
    blocks.push({
      words: currentWords,
      startMs: currentWords[0].startMs,
      endMs: Math.max(...currentWords.map((word) => word.endMs)),
      text: currentWords.map((word) => word.text).join(" "),
      override: currentOverride,
    });
    currentWords = [];
  };

  for (const word of captions) {
    const selected = overrides.find((cue) => cue.startMs <= word.startMs && word.startMs < cue.endMs);
    const currentTextLen = currentWords.reduce(
      (sum, w) => sum + w.text.length + 1,
      0
    );
    if (
      currentWords.length > 0 && (
      currentOverride !== selected ||
      currentTextLen + word.text.length > maxChars ||
      word.endMs - currentWords[0].startMs > maxDurationMs ||
      (maxWords != null && currentWords.length >= maxWords))
    ) {
      finish();
    }
    currentOverride = selected;
    currentWords.push(word);
  }

  finish();

  return blocks;
}

/**
 * Find the active word at a given time in milliseconds.
 */
export function getActiveWordIndex(
  words: CaptionWord[],
  timeMs: number
): number {
  for (let i = 0; i < words.length; i++) {
    if (timeMs >= words[i].startMs && timeMs < words[i].endMs) {
      return i;
    }
  }
  return -1;
}
