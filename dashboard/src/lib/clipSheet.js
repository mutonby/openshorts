// The results list as a sheet: titles, captions and checks of every clip, and
// the orders the list can be shown in. Pure, so it is tested without a browser.

const COLUMNS = [
    ['clip', (clip, index) => index + 1],
    ['start_s', (clip) => num(clip.start)],
    ['end_s', (clip) => num(clip.end)],
    ['seconds', (clip) => seconds(clip)],
    ['score', (clip) => (Number.isFinite(clip.predicted_score) ? Math.round(clip.predicted_score) : '')],
    ['one_incident', (clip) => clip.tiers?.semantic?.status || (clip.assessment?.checked === false ? 'unverified' : '')],
    ['campaign', (clip) => (clip.campaign ? (clip.tiers?.campaign?.status || 'not checked') : '')],
    ['title', (clip) => clip.video_title_for_youtube_short],
    ['hook', (clip) => clip.viral_hook_text],
    ['caption_tiktok', (clip) => clip.video_description_for_tiktok],
    ['caption_instagram', (clip) => clip.video_description_for_instagram],
    ['file', (clip) => String(clip.video_url || '').split('?')[0].split('/').pop()],
];

function num(value) {
    return Number.isFinite(value) ? Number(value.toFixed(2)) : '';
}

export function seconds(clip) {
    if (!Number.isFinite(clip?.start) || !Number.isFinite(clip?.end)) return null;
    const skipped = (Array.isArray(clip.skip) ? clip.skip : [])
        .reduce((sum, [a, b]) => sum + (Number.isFinite(a) && Number.isFinite(b) ? Math.max(0, b - a) : 0), 0);
    return Number((clip.end - clip.start - skipped).toFixed(2));
}

// RFC 4180: quote every field that needs it, double the quotes inside. A
// leading = + - @ is prefixed so a spreadsheet does not run it as a formula.
function cell(value) {
    let text = value == null ? '' : String(value);
    if (/^[=+\-@\t\r]/.test(text) && typeof value !== 'number') text = `'${text}`;
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

// entries: [{ clip, index }] in the order shown.
export function clipsCsv(entries) {
    const lines = [COLUMNS.map(([name]) => name).join(',')];
    for (const { clip, index } of entries) {
        lines.push(COLUMNS.map(([, read]) => cell(read(clip || {}, index))).join(','));
    }
    return `${lines.join('\r\n')}\r\n`;
}

export function clipsText(entries) {
    return entries.map(({ clip, index }) => {
        const parts = [`#${index + 1} ${clip.video_title_for_youtube_short || ''}`.trim()];
        if (clip.viral_hook_text) parts.push(`Hook: ${clip.viral_hook_text}`);
        if (clip.video_description_for_tiktok) parts.push(clip.video_description_for_tiktok);
        if (clip.video_description_for_instagram && clip.video_description_for_instagram !== clip.video_description_for_tiktok) {
            parts.push(clip.video_description_for_instagram);
        }
        return parts.join('\n');
    }).join('\n\n---\n\n');
}

export const ORDERS = [
    { id: 'best', label: 'Best first' },
    { id: 'video', label: 'Video order' },
];

// 'best': the ranking the job came with (scored clips by score; a reviewed
// list is already ranked by the server). 'video': where each starts.
export function ordered(entries, order) {
    if (order !== 'video') return entries;
    return [...entries].sort((a, b) => {
        const sa = Number.isFinite(a.clip?.start) ? a.clip.start : Infinity;
        const sb = Number.isFinite(b.clip?.start) ? b.clip.start : Infinity;
        return sa - sb || a.index - b.index;
    });
}

// Clips a person should look at before posting: failed or unsure checks,
// a weak score, or nothing that checked them.
export function needsAttention(clip) {
    const tiers = clip?.tiers;
    if (!tiers) return false;
    return ['failed', 'uncertain', 'unverified'].includes(tiers.semantic?.status)
        || tiers.entertainment?.status === 'weak' || tiers.technical?.status === 'fail'
        || ['fail', 'warn'].includes(tiers.campaign?.status);
}

// A campaign run with test files: its exports are not for posting.
export function isTestCampaign(campaign) {
    if (!campaign) return false;
    return Boolean(campaign.settings?.test_run) || Object.values(campaign.files || {}).some((f) => f?.test);
}
