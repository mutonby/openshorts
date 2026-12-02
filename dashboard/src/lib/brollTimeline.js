export const MIN_BROLL_DURATION = 0.1;
export const roundBrollTime = (value) => Math.round(value * 1000) / 1000;

export function brollCaptionStart(segments, sourceTime) {
    let position = 0;
    for (const segment of segments) {
        if (sourceTime >= segment.start && sourceTime < segment.end) return roundBrollTime(position + sourceTime - segment.start);
        position += segment.end - segment.start;
    }
    return null;
}

export function brollSpans(layers, segments, total) {
    return layers.flatMap((layer, index) => {
        if (layer.source_time == null) {
            const start = layer.start;
            const duration = roundBrollTime(Math.min(layer.duration, total - start));
            return duration >= MIN_BROLL_DURATION ? [{ ...layer, index, start, duration }] : [];
        }
        let position = 0;
        const occurrences = [];
        for (const segment of segments) {
            if (layer.source_time >= segment.start && layer.source_time < segment.end) {
                const start = roundBrollTime(position + layer.source_time - segment.start);
                const duration = roundBrollTime(Math.min(layer.duration, segment.end - layer.source_time, total - start));
                if (duration >= MIN_BROLL_DURATION) occurrences.push({ ...layer, index, start, duration });
            }
            position += segment.end - segment.start;
        }
        return occurrences;
    });
}
