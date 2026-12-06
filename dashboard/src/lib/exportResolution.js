export const BASIC_RESOLUTION_PRESETS = ['source', '720p', '1080p'];

export const RESOLUTION_LABELS = {
    source: 'Source size (up to 1080p)',
    '720p': '720p',
    '1080p': '1080p',
    '1440p': '1440p',
    '2160p': '4K',
};

export const isHighResolution = (preset) => preset === '1440p' || preset === '2160p';

export function fixedCanvas(preset, outputFormat) {
    if (preset === 'source' || !Object.hasOwn(RESOLUTION_LABELS, preset)) return null;
    const edge = Number.parseInt(preset, 10);
    const long = Math.round(edge * 8 / 9) * 2;
    if (outputFormat === 'square') return [edge, edge];
    return outputFormat === 'horizontal' ? [long, edge] : [edge, long];
}
