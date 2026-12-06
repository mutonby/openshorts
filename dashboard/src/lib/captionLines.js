export function captionLineBounds(blocks, index, durationMs) {
    const block = blocks[index];
    return { startMs: block.startMs, endMs: Math.min(block.endMs, blocks[index + 1]?.startMs ?? durationMs, durationMs) };
}

function replaceRange(overrides, { startMs, endMs }, replacement) {
    const remaining = [];
    for (const cue of overrides) {
        if (cue.endMs <= startMs || cue.startMs >= endMs) {
            remaining.push(cue);
        } else {
            if (cue.startMs < startMs) remaining.push({ ...cue, endMs: startMs });
            if (cue.endMs > endMs) remaining.push({ ...cue, startMs: endMs });
        }
    }
    return [...remaining, ...replacement].sort((a, b) => a.startMs - b.startMs);
}

function appearance(block) {
    const speaker = block.override?.speaker;
    return { hidden: Boolean(block.override?.hidden), y: block.override?.y ?? null, ...(speaker ? { speaker } : {}) };
}

const hasCueSettings = cue => cue.group || cue.hidden || cue.y != null || cue.speaker;

export function clearRemovedCaptionSpeakers(overrides, speakers) {
    if (overrides.every(cue => !cue.speaker || speakers[cue.speaker])) return overrides;
    return overrides.map(cue => {
        if (!cue.speaker || speakers[cue.speaker]) return cue;
        const next = { ...cue };
        delete next.speaker;
        return next;
    }).filter(hasCueSettings);
}

export function changeCaptionCue(overrides, blocks, index, durationMs, updates) {
    const block = blocks[index];
    const range = block.override?.group ? { startMs: block.override.startMs, endMs: block.override.endMs }
        : captionLineBounds(blocks, index, durationMs);
    if (range.endMs <= range.startMs) return overrides;
    const edited = { ...appearance(block), group: !!block.override?.group, ...updates, ...range };
    if (!edited.group) delete edited.group;
    if (!edited.speaker) delete edited.speaker;
    return replaceRange(overrides, range, hasCueSettings(edited) ? [edited] : []);
}

export function splitCaptionLine(overrides, blocks, index, boundary, durationMs) {
    const range = captionLineBounds(blocks, index, durationMs);
    if (boundary <= range.startMs || boundary >= range.endMs) return overrides;
    const style = { ...appearance(blocks[index]), group: true };
    return replaceRange(overrides, range, [
        { ...style, startMs: range.startMs, endMs: boundary },
        { ...style, startMs: boundary, endMs: range.endMs },
    ]);
}

export function mergeCaptionLines(overrides, blocks, index, durationMs) {
    if (!blocks[index + 1]) return overrides;
    const range = { startMs: blocks[index].startMs, endMs: captionLineBounds(blocks, index + 1, durationMs).endMs };
    if (range.endMs <= range.startMs) return overrides;
    return replaceRange(overrides, range, [{ ...appearance(blocks[index]), ...range, group: true }]);
}

export function editCaptionText(words, text, durationMs) {
    const revised = text.trim().split(/\s+/).filter(Boolean);
    if (!revised.length) return [];
    if (revised.length === words.length) return words.map((word, i) => ({ ...word, text: revised[i] }));

    let first = 0;
    let beforeEnd = words.length;
    let afterEnd = revised.length;
    while (first < Math.min(beforeEnd, afterEnd) && words[first].text === revised[first]) first++;
    while (beforeEnd > first && afterEnd > first && words[beforeEnd - 1].text === revised[afterEnd - 1]) {
        beforeEnd--;
        afterEnd--;
    }
    if (first === afterEnd) return [...words.slice(0, first), ...words.slice(beforeEnd)];

    // An insertion normally uses the gap between unchanged neighbors. If
    // they touch, share one neighbor's window to make room for the new words.
    if (first === beforeEnd && (words[first]?.startMs ?? durationMs) - (words[first - 1]?.endMs ?? 0) < afterEnd - first) {
        if (beforeEnd < words.length) {
            beforeEnd++;
            afterEnd++;
        } else if (first > 0) {
            first--;
        }
    }
    const replacing = first < beforeEnd;
    const startMs = replacing ? words[first].startMs : words[first - 1]?.endMs ?? 0;
    const endMs = replacing ? words[beforeEnd - 1].endMs : words[beforeEnd]?.startMs ?? durationMs;
    const count = afterEnd - first;
    const newWords = revised.slice(first, afterEnd).map((word, i) => ({
        text: word,
        startMs: Math.round(startMs + (endMs - startMs) * i / count),
        endMs: Math.round(startMs + (endMs - startMs) * (i + 1) / count),
    }));
    return [...words.slice(0, first), ...newWords, ...words.slice(beforeEnd)];
}
