import { renderMediaOnWeb } from '@remotion/web-renderer';
import { ShortVideo } from '../remotion/compositions/ShortVideo';
import { apiJson } from './api';
import { waitForPoll } from './jobPoll';
import { getApiUrl } from '../config';

function renderSettings(media, durationInSeconds, preserveCanvas = false) {
    const fps = media?.fps > 0 ? Math.min(60, media.fps) : 30;
    const { width = 1080, height = 1920 } = media || {};
    const scale = preserveCanvas ? 1 : Math.min(1, 2160 / Math.max(width, height));
    const even = (edge) => Math.max(2, Math.round(edge * scale / 2) * 2);
    return { fps, width: even(width), height: even(height),
        durationInFrames: Math.max(1, Math.round(durationInSeconds * fps)) };
}

/**
 * Renders a Remotion composition directly in the browser using WebCodecs.
 * Returns a blob URL to the rendered MP4.
 *
 * @param {object} params
 * @param {string} params.videoUrl - Source video URL
 * @param {number} params.durationInSeconds - Video duration
 * @param {object|null} params.media - Measured width, height and frame rate
 * @param {object|null} params.subtitles - SubtitleConfig
 * @param {object|null} params.hook - HookConfig
 * @param {object|null} params.effects - EffectsConfig
 * @param {function} [params.onProgress] - Progress callback (0-1)
 * @param {AbortSignal} [params.signal] - Abort signal for cancellation
 * @returns {Promise<string>} Blob URL of the rendered MP4
 */
export async function renderInBrowser({
    videoUrl,
    durationInSeconds = 30,
    media = null,
    subtitles = null,
    hook = null,
    effects = null,
    onProgress,
    signal,
}) {
    const settings = renderSettings(media, durationInSeconds);

    const { getBlob } = await renderMediaOnWeb({
        composition: {
            component: ShortVideo,
            ...settings,
            id: 'ShortVideo',
            calculateMetadata: null,
        },
        inputProps: {
            videoUrl,
            ...settings,
            subtitles,
            hook,
            effects,
        },
        container: 'mp4',
        videoCodec: 'h264',
        videoBitrate: 'high',
        audioCodec: 'aac',
        onProgress: onProgress
            ? ({ progress }) => onProgress(progress)
            : undefined,
        signal,
    });

    const blob = await getBlob();
    signal?.throwIfAborted();
    return URL.createObjectURL(blob);
}

export async function renderOnServer({
    jobId, clipIndex, videoUrl, durationInSeconds, media, preserveCanvas, layers, signal, onProgress,
}) {
    const { subtitles, hook, effects } = layers;
    const { renderId } = await apiJson('/api/render', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            jobId, clipIndex, props: {
                videoUrl, ...renderSettings(media, durationInSeconds, preserveCanvas), subtitles, hook, effects,
            },
        }),
        signal,
    });
    if (!renderId) throw new Error('The render service returned no render ID.');
    const idleTimeout = 10 * 60 * 1000;
    let deadline = Date.now() + idleTimeout;
    let lastProgress = -1;
    while (Date.now() < deadline) {
        let status;
        try {
            status = await apiJson(`/api/render/${encodeURIComponent(renderId)}`, { signal });
        } catch (error) {
            if (signal?.aborted || ![429, 502, 503].includes(error.status)) throw error;
        }
        if (status?.status === 'done' && status.outputUrl) return { renderId, url: getApiUrl(status.outputUrl) };
        if (status?.status === 'error') throw new Error(status.error || 'The server could not render the edited clip.');
        if (Number.isFinite(status?.progress) && status.progress > lastProgress) {
            lastProgress = status.progress;
            onProgress?.(lastProgress);
            if (preserveCanvas) deadline = Date.now() + idleTimeout;
        }
        await waitForPoll(1800, signal);
    }
    throw new Error(preserveCanvas ? 'The full-resolution render stopped reporting progress.' : 'The edited video took too long to render.');
}

export async function renderPreview(options) {
    // These presets use the server rendition for preview, download and posting.
    // A browser fallback at a smaller size would silently change all three.
    if (options.preserveCanvas) return renderOnServer(options);
    const { videoUrl, durationInSeconds, media, layers, signal } = options;
    try {
        const url = await renderInBrowser({ videoUrl, durationInSeconds, media, ...layers, signal });
        return { url };
    } catch {
        signal?.throwIfAborted();
        return renderOnServer(options);
    }
}
