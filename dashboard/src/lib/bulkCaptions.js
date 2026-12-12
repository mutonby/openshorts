// "Apply subtitles to all clips" (App.handleBulkSubtitles): which server file
// each clip is captioned from. A card that burned a hook, dubbed or
// auto-edited its clip holds a newer file than the job's results list, and
// captioning the results' file would silently drop those edits (G-04).

const plainName = (value) => {
    if (typeof value !== 'string') return '';
    const name = value.trim();
    return name && !name.includes('/') && !name.includes('\\') && name !== '.' && name !== '..' ? name : '';
};

// Same reading as ResultCard's serverVideoFile: the last path segment as is.
const basename = (url) => (typeof url === 'string' ? plainName(url.split('?')[0].split('/').pop() || '') : '');

/**
 * The file to caption clip `index` from, newest first: the file its card
 * reported this session, the one the project state saved for it, then the
 * results' own video_url.
 */
export function bulkCaptionInput(clip, index, { reportedFiles = {}, projectClips = [] } = {}) {
    const reported = plainName(reportedFiles?.[index]);
    if (reported) return reported;
    const saved = Array.isArray(projectClips)
        ? projectClips.find((entry) => entry && entry.index === index)
        : null;
    const savedName = plainName(saved?.server_file);
    if (savedName) return savedName;
    return basename(clip?.video_url);
}
