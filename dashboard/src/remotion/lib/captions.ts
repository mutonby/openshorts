import type { CaptionOverride, CaptionWord, SubtitleStyle } from "./types";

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
  const cues = [...overrides].sort((a, b) => a.startMs - b.startMs);
  const pinnedStarts = cues.filter((cue) => cue.group || cue.speaker).map((cue) => cue.startMs);
  let cueIndex = 0;
  let pinnedIndex = 0;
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

  for (const item of [...captions].sort((a, b) => a.startMs - b.startMs)) {
    while (cueIndex < cues.length && cues[cueIndex].endMs <= item.startMs) cueIndex++;
    while (pinnedIndex < pinnedStarts.length && pinnedStarts[pinnedIndex] <= item.startMs) pinnedIndex++;
    const cue = cues[cueIndex];
    const selected = cue && cue.startMs <= item.startMs ? cue : undefined;
    const endMs = Math.min(item.endMs, selected?.group || selected?.speaker ? selected.endMs : Infinity, pinnedStarts[pinnedIndex] ?? Infinity);
    if (endMs <= item.startMs) continue;
    const word = endMs === item.endMs ? item : { ...item, endMs };
    const currentTextLen = currentWords.reduce((sum, w) => sum + w.text.length + 1, 0);
    if (currentWords.length > 0) {
      const exceedsBudget = currentTextLen + word.text.length > maxChars
        || word.endMs - currentWords[0].startMs > maxDurationMs
        || (maxWords != null && currentWords.length >= maxWords);
      if (currentOverride !== selected || (!selected?.group && exceedsBudget)) finish();
    }
    currentOverride = selected;
    currentWords.push(word);
  }

  finish();

  return blocks;
}

// Same Rec. 601 calculation the native ASS renderer uses for box legibility.
export function captionLuminance(hex: string): number {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!match) return 1;
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(match[1].slice(i, i + 2), 16));
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

export function speakerCaptionStyle(style: SubtitleStyle, color?: string): SubtitleStyle {
  if (!color) return style;
  if (style.mode === "classic") return { ...style, fontColor: color };
  return { ...style, highlightColor: color, highlightTextColor: captionLuminance(color) > 0.6 ? "#000000" : "#FFFFFF" };
}

/**
 * Find the active word at a given time in milliseconds.
 */
export function getActiveWordIndex(
  words: CaptionWord[],
  timeMs: number,
  holdThroughGap = false
): number {
  if (holdThroughGap) {
    for (let i = words.length - 1; i >= 0; i--) {
      if (timeMs >= words[i].startMs) return i;
    }
    return -1;
  }
  for (let i = 0; i < words.length; i++) {
    if (timeMs >= words[i].startMs && timeMs < words[i].endMs) {
      return i;
    }
  }
  return -1;
}
