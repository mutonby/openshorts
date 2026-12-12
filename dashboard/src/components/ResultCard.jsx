import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Download, Share2, AlertCircle, Loader2, Copy, Check, Wand2, Type, Calendar, Languages, FileText, Link2, Scissors, Crosshair, TrendingUp, Sparkles, RefreshCw } from 'lucide-react';
import { getApiUrl, withParam } from '../config';
import { apiFetch, apiJson, QuotaError, openQuotaWall } from '../lib/api';
import { plainError, responseError } from '../lib/errors';
import { platformOptions as buildPlatformOptions, defaultPlatformFlags, flagsFromList } from '../lib/socialPlatforms';
import { track } from '../lib/analytics';
import SubtitleModal from './SubtitleModal';
import CampaignChecklist from './CampaignChecklist';
import ClipReport from './ClipReport';
import HookModal from './HookModal';
import TranslateModal from './TranslateModal';
import Modal from './ui/Modal';
import SegmentedControl from './ui/SegmentedControl';
import WatermarkModal, { watermarkNoticeDismissed } from './WatermarkModal';
import TikTokDraftNotice from './TikTokDraftNotice';
import { useAuth } from '../contexts/AuthContext';
// The in-browser renderer (Remotion's WebCodecs pipeline and the composition)
// is loaded on the first render, not with every dashboard visit.
const loadRenderer = () => import('../lib/renderInBrowser');
import { isHighResolution } from '../lib/exportResolution';
import { captionStylePayload } from '../lib/captionStyle';
import SourceCredit from './SourceCredit';
import PinterestBoardSelect from './PinterestBoardSelect';
import PostizChannels from './PostizChannels';

const QUIET_BTN = 'group flex flex-col items-center justify-center gap-1 py-2.5 sm:py-2 px-1 rounded-input border border-rule hover:bg-paper3 text-[11px] lowercase text-ink2 whitespace-nowrap transition-colors disabled:opacity-45 disabled:cursor-not-allowed';

// Follow an async post (request_id from /api/social/post) for about a minute.
// Returns {done, failed}: done once every platform finished, failed lists
// "platform: reason" for the ones that did not. Unknown or slow = neither.
const POST_TERMINAL = new Set(['completed', 'failed', 'not_found']);
async function followPost(requestId, byokKey, tries = 12, everyMs = 5000) {
    for (let i = 0; i < tries; i++) {
        await new Promise((r) => setTimeout(r, everyMs));
        let d;
        try {
            const headers = byokKey ? { 'X-Upload-Post-Key': byokKey } : {};
            const r = await apiFetch(`/api/social/post-status/${encodeURIComponent(requestId)}`, { headers });
            if (!r.ok) continue;
            d = await r.json();
        } catch (error) {
            // Retried on the next round; a post that never settles says so.
            console.error('Post status check failed', error);
            continue;
        }
        if (!POST_TERMINAL.has(d.status)) continue;
        const failed = (d.results || [])
            .filter((x) => x.success === false)
            .map((x) => `${x.platform}${x.message ? `: ${x.message}` : ''}`);
        if (d.status !== 'completed' && !failed.length) failed.push('every platform');
        return { done: d.status === 'completed', failed };
    }
    return { done: false, failed: [] };
}

const PLATFORM_OPTIONS = buildPlatformOptions({ lower: true });

const EMPTY_LAYERS = { subtitles: null, hook: null, effects: null };
const hasLayers = (layers) => Boolean(layers?.subtitles || layers?.hook || layers?.effects);
const previewFilename = (url) => decodeURIComponent(new URL(url, window.location.origin).pathname.split('/').pop() || '');
const BUMPER_PREFIX = /^(?:intro|endcard)_[a-f0-9]{8}_/;

function hasBumperFile(filename) {
    return BUMPER_PREFIX.test((filename || '').replace(/^wm_/, ''));
}

function clipBodyDurationSeconds(clip) {
    // A recut clip's start/end are the covering source range (segments may be
    // non-contiguous or reordered); its real duration is the segment sum.
    const segments = clip.recipe?.segments;
    if (segments?.length) {
        return segments.reduce((acc, s) => acc + (s.end - s.start), 0);
    }
    return Number.isFinite(clip.end) && Number.isFinite(clip.start) ? clip.end - clip.start : NaN;
}

function formatDuration(duration) {
    const secs = Math.floor(duration);
    if (!Number.isFinite(secs) || secs < 0) return null;
    return `${String(Math.floor(secs / 60)).padStart(2, '0')}:${String(secs % 60).padStart(2, '0')}`;
}

// composition_check.py's review reasons, in words.
const REVIEW_REASONS = {
    duplicate_face: 'The same face may appear twice.',
    facecam_too_small: 'The streamer is small.',
    facecam_too_large: 'The streamer covers a lot of the frame.',
    facecam_upscaled: 'The webcam is enlarged past its resolution and may look soft.',
    distorted: 'The picture may be stretched.',
    wrong_size: 'The video size is not 9:16.',
    non_square_pixels: 'The video has non-square pixels.',
    av_desync: 'Audio and video may be out of sync.',
    blank: 'Parts of the clip look blank.',
    game_too_small: 'The game is small in the frame.',
};
const reviewReasons = (reasons) => (reasons || []).map((r) => REVIEW_REASONS[r] || r).join(' ');

export default function ResultCard({ clip, index, jobId, durable, uploadPostKey, uploadUserId, providerConfigured, geminiApiKey, elevenLabsKey, elevenLabsServerKey = false, isManaged, onPlay, onPause, onBulkSubtitle, clipCount = 1, bulkProgress, initialState = null, onStateChange, connectedPlatforms = null, onConnectSocials, onEditClip = null, onReframeClip = null, onReplaceClip = null, onModeChanged = null, onUpgrade = null, postizConfigured = false, registerBulkCaption = null }) {
    const [showModal, setShowModal] = useState(false);
    const [sourceCredit, setSourceCredit] = useState(undefined);
    const [pinterestBoardId, setPinterestBoardId] = useState('');
    // The "why" line is clamped to two lines so cards in a row stay level;
    // when it overflows, a hover (desktop) or tap (touch) shows the whole
    // sentence in a popover that floats over the card instead of growing it.
    const whyRef = useRef(null);
    const [whyOpen, setWhyOpen] = useState(false);
    const [whyClamped, setWhyClamped] = useState(false);
    useEffect(() => {
        const el = whyRef.current;
        if (!el) return;
        const check = () => setWhyClamped(el.scrollHeight > el.clientHeight + 1);
        check();
        window.addEventListener('resize', check);
        return () => window.removeEventListener('resize', check);
    }, [clip.why]);
    const [showDescModal, setShowDescModal] = useState(false);
    const [showSubtitleModal, setShowSubtitleModal] = useState(false);
    const [captionStyle, setCaptionStyle] = useState(clip.caption_style);
    const [showWatermarkModal, setShowWatermarkModal] = useState(false);
    const { plan } = useAuth();
    const videoRef = React.useRef(null);
    const syncAfterIntro = React.useRef(false);
    // Pristine clip body, stable regardless of how
    // clip.video_url mutates after server edits. Used as the compositing base
    // for the Remotion preview so it never stacks subtitles over an already-
    // subtitled file (double-subtitle bug).
    const stripBurns = (filename) => {
        let f = filename || '', prev;
        do {
            prev = f;
            f = f.replace(BUMPER_PREFIX, '').replace(/^subtitled_\d+_/, '')
                .replace(/^hooked_\d+_/, '').replace(/^hook_/, '');
        } while (f !== prev);
        return f;
    };
    const originalVideoUrl = getApiUrl((clip.video_url || '').replace(/[^/]+$/, stripBurns((clip.video_url || '').split('/').pop())));
    const [currentVideoUrl, setCurrentVideoUrl] = useState(getApiUrl(clip.video_url));
    const [preview, setPreview] = useState(null);
    const [previewRestoring, setPreviewRestoring] = useState(false);
    const [fullResolutionProgress, setFullResolutionProgress] = useState(null);
    const previewRequest = useRef(null);
    useEffect(() => () => previewRequest.current?.abort(), []);
    useEffect(() => {
        const url = preview?.url;
        return url?.startsWith('blob:') ? () => URL.revokeObjectURL(url) : undefined;
    }, [preview?.url]);
    // Where the <video> element pulls its bytes from. The clips are archived to
    // R2 anyway, and R2 egress is free and edge-served, while /videos is served
    // by the same single-worker API process that is running the renders. So play
    // from R2 when possible.
    //
    // ONLY when R2 holds exactly the file the server considers current for this
    // clip (durable.filename === serverVideoFile). Every server-side edit sends
    // input_filename: serverVideoFile and rewrites clip.video_url, but the R2
    // re-archive behind it is fire-and-forget, so for a few seconds the durable
    // copy is the PRE-edit clip. Preferring it blindly would silently show the
    // clip without the subtitles/hook the user just burned.
    //
    // The player and download can use this copy once it matches the current
    // edit. Server-side edits still use serverVideoFile to identify their input.
    const [durableSrc, setDurableSrc] = useState(null);
    const [durableFailed, setDurableFailed] = useState(false);
    // Switching src reloads the element and restarts playback, so the durable copy
    // is only ever adopted before the user has touched this player. After an edit
    // the chase in App.jsx can land while they are watching the result, and losing
    // their position to save a few seconds of buffering is a bad trade.
    const [hasPlayed, setHasPlayed] = useState(false);

    const [downloading, setDownloading] = useState(false);
    const downloadClip = async () => {
        if (hasLayers(activeLayers) && !preview) {
            setEditError('Wait for the edited preview before downloading.');
            return;
        }
        setDownloading(true);
        try {
            let url = preview?.url;
            let requestAttachment = Boolean(preview?.renderId);
            if (!url) {
                const src = getApiUrl(`/videos/${jobId}/${encodeURIComponent(serverVideoFile)}`);
                url = src;
                requestAttachment = true;
                if (isManaged) {
                    try {
                        const query = new URLSearchParams({ job_id: jobId, filename: serverVideoFile, download: '1' });
                        const archived = await apiJson(`/api/media-url?${query}`);
                        if (archived.url) {
                            url = archived.url;
                            requestAttachment = false;
                        }
                    } catch {
                        // The authorized file route also serves the working copy.
                    }
                }
            }
            const link = document.createElement('a');
            link.href = requestAttachment ? withParam(url, 'download', '1') : url;
            link.download = `clip-${index + 1}.mp4`;
            document.body.appendChild(link);
            link.click();
            link.remove();
            track('ClipDownloaded', { props: {
                surface: 'results', clip_index: index, clips: clipCount,
                score: Number.isFinite(clip.predicted_score) ? clip.predicted_score : undefined } });
        } catch (error) {
            console.error(`Clip ${index + 1}: download failed`, error);
            setEditError(plainError(error, 'Could not start the clip download.'));
        } finally {
            setDownloading(false);
        }
    };

    const startDownload = () => {
        if (plan === 'free' && !watermarkNoticeDismissed(jobId)) {
            setShowWatermarkModal(true);
            return;
        }
        downloadClip();
    };
    // Latest file that exists ON THE SERVER (blob: previews don't count).
    // All server-side operations must chain from this, so burned-in edits
    // (subtitles, hooks, effects) never get silently dropped.
    // A reopened project seeds it from the persisted project state.
    const [serverVideoFile, setServerVideoFile] = useState(initialState?.server_file || (clip.video_url || '').split('/').pop());
    const [videoErrored, setVideoErrored] = useState(false);
    const [mediaInfo, setMediaInfo] = useState(null);
    const verifiedVideo = clip.quality?.video;
    const exportResolution = clip.export_resolution;
    const preserveCanvas = isHighResolution(exportResolution?.preset);
    const renderMedia = verifiedVideo || (preserveCanvas ? exportResolution : null);
    const dimensions = mediaInfo || verifiedVideo;
    const resolution = dimensions?.width ? `${dimensions.width}×${dimensions.height}` : null;

    // Adopt the durable copy only while it matches the current server file, and
    // pin the first signed URL seen for that file: /api/history mints a fresh
    // signature on every call, and swapping src mid-playback restarts the video.
    useEffect(() => {
        if (durable?.url && durable.filename && durable.filename === serverVideoFile && !hasPlayed) {
            setDurableSrc((prev) => prev?.file === serverVideoFile ? prev : {
                file: serverVideoFile, url: durable.url,
            });
        } else {
            setDurableSrc(null);
        }
    }, [durable?.url, durable?.filename, serverVideoFile, hasPlayed]);

    // If the local video failed and a durable R2 URL is (now) available, use it.
    // Handles the race where the video errors before the durable URL has loaded.
    // A saved file must match the current edit for preview and export.
    useEffect(() => {
        if (videoErrored && durable?.url && durable.filename === serverVideoFile
                && currentVideoUrl !== durable.url) {
            setCurrentVideoUrl(durable.url);
            setVideoErrored(false);
        }
    }, [videoErrored, durable, currentVideoUrl, serverVideoFile]);

    // When an external refresh changes this clip's server file (e.g. bulk
    // subtitles applied from another card), adopt it so the card shows the
    // freshly subtitled video instead of a stale one.
    useEffect(() => {
        const serverUrl = getApiUrl(clip.video_url);
        const serverName = (clip.video_url || '').split('/').pop();
        if (serverName && serverName !== serverVideoFile) {
            previewRequest.current?.abort();
            setPreview(null);
            setActiveLayers(EMPTY_LAYERS);
            setServerVideoFile(serverName);
            setCurrentVideoUrl(serverUrl);
            setDurableFailed(false);
            setHasPlayed(false);
            if (videoRef.current) videoRef.current.load();
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [clip.video_url]);

    const [platforms, setPlatforms] = useState(defaultPlatformFlags);
    const [postTitle, setPostTitle] = useState("");
    const [postDescription, setPostDescription] = useState("");
    const [isScheduling, setIsScheduling] = useState(false);
    const [scheduleDate, setScheduleDate] = useState("");
    // Self-hosted: post through the server's own Postiz instead of Upload-Post.
    const [sendVia, setSendVia] = useState('upload_post');
    const [postizSelected, setPostizSelected] = useState([]);
    const [postizDraft, setPostizDraft] = useState(false);
    const [postizPrivate, setPostizPrivate] = useState(false);
    const viaPostiz = postizConfigured && sendVia === 'postiz';

    const [posting, setPosting] = useState(false);
    const [postResult, setPostResult] = useState(null);
    const [copied, setCopied] = useState(null);

    const handleCopy = async (field, text) => {
        try {
            await navigator.clipboard.writeText(text || '');
            setCopied(field);
            setTimeout(() => setCopied(null), 2000);
        } catch (error) {
            // The clipboard is blocked (plain-HTTP LAN page, permissions).
            console.error('Copy to clipboard failed', error);
            setEditError('Could not copy: this browser blocked the clipboard. Select the text and copy it instead.');
            setTimeout(() => setEditError(null), 5000);
        }
    };

    const [isEditing, setIsEditing] = useState(false);
    const [isSubtitling, setIsSubtitling] = useState(false);
    const [isHooking, setIsHooking] = useState(false);
    const [isTranslating, setIsTranslating] = useState(false);
    const [showHookModal, setShowHookModal] = useState(false);
    const [showTranslateModal, setShowTranslateModal] = useState(false);
    const [editError, setEditError] = useState(null);
    // A failed edit, in plain words (lib/errors). An out-of-minutes answer
    // opens the quota wall where there is one (Cloud), never "quota_exceeded".
    const showEditFailure = (e, source, fallback, clearAfterMs = 5000) => {
        if (e instanceof QuotaError) {
            openQuotaWall(e, source);
            if (isManaged) return;
        }
        console.error(`Clip ${index + 1}: ${source} failed`, e);
        setEditError(plainError(e, fallback));
        if (clearAfterMs) setTimeout(() => setEditError(null), clearAfterMs);
    };

    // Pro mode: the talking-head re-edit (tighter frame on the face, dead air
    // cut, graded picture). The server renders a new file both ways, so the
    // card remounts from it exactly like after a recut.
    const isPro = clip.mode === 'pro';
    const [isSwitchingMode, setIsSwitchingMode] = useState(false);
    // Pro mode frames a face in a vertical clip: on a horizontal or square
    // one the server refuses, so the switch is not offered there. Unknown
    // until the video's metadata loads, and offered meanwhile.
    const [isUpright, setIsUpright] = useState(true);
    const canSwitchMode = Boolean(onModeChanged)
        && (isPro || (isUpright && (!clip.framing_method || clip.framing_method === 'legacy')
            && !['gameplay', 'sports'].includes(clip.recipe?.framing)
            && !clip.layout_ranges?.some((range) => range.layout === 'gameplay')));
    const handleMode = async () => {
        setIsSwitchingMode(true);
        setEditError(null);
        try {
            const res = await apiFetch('/api/clip/mode', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    job_id: jobId,
                    clip_index: index,
                    mode: isPro ? 'normal' : 'pro',
                    input_filename: serverVideoFile,
                }),
            });
            if (!res.ok) throw await responseError(res, 'Could not switch the clip mode.');
            const data = await res.json();
            track('ClipModeSwitched', { props: { mode: data.mode } });
            if (onModeChanged && data.new_video_url) onModeChanged(index, data);
        } catch (e) {
            showEditFailure(e, 'clip_mode', 'Could not switch the clip mode.', 6000);
        } finally {
            setIsSwitchingMode(false);
        }
    };

    const [transcriptDuration, setTranscriptDuration] = useState(null);
    const bodyDuration = transcriptDuration ?? clipBodyDurationSeconds(clip);
    const editDuration = Number.isFinite(bodyDuration) && bodyDuration > 0 ? bodyDuration : 30;
    const hasBumper = hasBumperFile(serverVideoFile);
    const introOffset = hasBumper ? (clip.intro_duration || 0) : 0;

    // Accumulate Remotion layers across operations. A reopened project restores
    // the layers persisted in its project state, so the next edit composes over
    // them instead of silently dropping previous browser-side work.
    const [activeLayers, setActiveLayers] = useState(() =>
        hasBumper ? EMPTY_LAYERS : (initialState?.active_layers || EMPTY_LAYERS));

    // Report edit state upward (debounced sync to the project record). Skip the
    // mount run: only user-driven changes are worth persisting.
    const stateReported = React.useRef(false);
    useEffect(() => {
        if (!stateReported.current) { stateReported.current = true; return; }
        onStateChange?.(index, { activeLayers, serverVideoFile });
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [activeLayers, serverVideoFile]);

    // Chain text and effects edits via FFmpeg to preserve the committed layers
    // and rebuild any opening or closing card around the edited body.
    const hasServerLayers = hasBumper || /(^|_)(subtitled|hook|hooked)_/.test(serverVideoFile || '');

    // The hook currently burned into the server file (auto-hook or a manual
    // one). /api/hook REPLACES it; tracked locally so the modal stays honest
    // after edits without refetching the job.
    const [burnedHook, setBurnedHook] = useState(clip.auto_hook || null);
    const serverTextRender = preserveCanvas || hasServerLayers || Boolean(dimensions && dimensions.width * 16 !== dimensions.height * 9);
    const savedHook = activeLayers.hook || (burnedHook && {
        ...burnedHook,
        displayDurationSec: burnedHook.duration_seconds ?? null,
        cta: burnedHook.cta && {
            ...burnedHook.cta, displayDurationSec: burnedHook.cta.duration_seconds,
        },
    });

    // The transcript timeline covers the editable body, including recut segments.
    // Fetched only when an exact length is needed (a layered preview or an open
    // editor): every card asked on mount, a burst of full-transcript requests on
    // each results page, and the local segment sum is the same for most clips.
    const needsExactDuration = hasLayers(activeLayers) || showHookModal || showSubtitleModal;
    useEffect(() => {
        if (!jobId || index === undefined || !needsExactDuration || transcriptDuration !== null) return;
        const controller = new AbortController();
        apiFetch(`/api/clip/${jobId}/${index}/transcript`, { signal: controller.signal })
            .then(res => res.ok ? res.json() : null)
            .then(data => {
                if (!controller.signal.aborted && Number.isFinite(data?.durationSec) && data.durationSec > 0) {
                    setTranscriptDuration(data.durationSec);
                }
            })
            .catch((error) => {
                // Background read: the local segment sum stands in for it.
                if (!controller.signal.aborted) console.error(`Clip ${index + 1}: transcript length read failed`, error);
            });
        return () => controller.abort();
    }, [jobId, index, needsExactDuration, transcriptDuration]);

    const renderComposition = useCallback(async (videoUrl, duration, layers, signal) => {
        if (preserveCanvas) setFullResolutionProgress(0);
        try {
            const { renderPreview } = await loadRenderer();
            const result = await renderPreview({ jobId, clipIndex: index, videoUrl, durationInSeconds: duration,
                media: renderMedia, preserveCanvas, layers, signal,
                onProgress: preserveCanvas ? setFullResolutionProgress : undefined });
            if (signal.aborted) {
                if (result.url.startsWith('blob:')) URL.revokeObjectURL(result.url);
                signal.throwIfAborted();
            }
            return result;
        } finally {
            if (preserveCanvas && !signal.aborted) setFullResolutionProgress(null);
        }
    }, [jobId, index, renderMedia, preserveCanvas]);

    const initialPreview = useRef(hasLayers(activeLayers) ? {
        layers: activeLayers,
        source: getApiUrl(`/videos/${jobId}/${encodeURIComponent(activeLayers.sourceFile || serverVideoFile)}`),
        duration: editDuration,
    } : null);
    useEffect(() => {
        const restored = initialPreview.current;
        if (!restored) return undefined;
        const controller = new AbortController();
        previewRequest.current = controller;
        setPreviewRestoring(true);
        renderComposition(restored.source, restored.duration, restored.layers, controller.signal)
            .then((result) => {
                if (!controller.signal.aborted) setPreview(result);
                else if (result.url.startsWith('blob:')) URL.revokeObjectURL(result.url);
            })
            .catch((error) => {
                if (!controller.signal.aborted) {
                    console.error('Restoring the edited clip preview failed', error);
                    setEditError(plainError(error, 'Could not restore the edited preview. The saved layers are still available.'));
                }
            })
            .finally(() => {
                if (!controller.signal.aborted) setPreviewRestoring(false);
            });
        return () => controller.abort();
    }, [renderComposition]);

    const updatePreview = async (videoUrl, layers, filename = serverVideoFile) => {
        previewRequest.current?.abort();
        const controller = new AbortController();
        previewRequest.current = controller;
        setPreviewRestoring(false);
        setFullResolutionProgress(null);
        const previewLayers = !hasBumperFile(filename) && hasLayers(layers)
            ? { ...layers, sourceFile: previewFilename(videoUrl) } : EMPTY_LAYERS;
        const result = hasLayers(previewLayers)
            ? await renderComposition(videoUrl, editDuration, previewLayers, controller.signal) : null;
        if (controller.signal.aborted) {
            if (result?.url.startsWith('blob:')) URL.revokeObjectURL(result.url);
            return;
        }
        setActiveLayers(previewLayers);
        setPreview(result);
        setCurrentVideoUrl(videoUrl);
    };

    // Which platforms the selected profile actually has linked. `null` means
    // unknown (profile list not loaded) — in that case nothing is gated.
    const knownConnections = Array.isArray(connectedPlatforms);
    const noAccountsConnected = knownConnections && connectedPlatforms.length === 0;
    const platformOptions = knownConnections
        ? PLATFORM_OPTIONS.map((o) => (connectedPlatforms.includes(o.value) ? o : { ...o, disabled: true, hint: 'not connected' }))
        : PLATFORM_OPTIONS;

    const handleConnectAccounts = () => {
        setShowModal(false);
        if (onConnectSocials) onConnectSocials();
        else window.open('https://app.upload-post.com', '_blank', 'noopener');
    };

    // Initialize/Reset form when modal opens
    useEffect(() => {
        if (showModal) {
            setPostTitle(clip.video_title_for_youtube_short || "Viral Short");
            setPostDescription(clip.video_description_for_instagram || clip.video_description_for_tiktok || "");
            setIsScheduling(false);
            setScheduleDate("");
            setPostizDraft(false);
            setPostResult(null);
            if (knownConnections) {
                setPlatforms(flagsFromList(connectedPlatforms.filter((platform) => !['x', 'pinterest'].includes(platform))));
            }
        }
        // Reset only when the modal opens for a clip; connection changes while
        // it is open must not wipe the user's selection. Keyed on the clip's
        // file, not the object: while a job is still processing the status
        // poll hands in a fresh clip object every 2 s, which reset the form as
        // the user typed.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [showModal, clip.video_url]);

    const handleAutoEdit = async () => {
        setIsEditing(true);
        setEditError(null);
        try {
            const apiKey = geminiApiKey || localStorage.getItem('gemini_key');

            // Managed (paid) users get the Gemini key resolved server-side;
            // only BYOK/self-host needs a local key.
            if (!apiKey && !isManaged) {
                throw new Error("Gemini API Key is missing. Please set it in Settings.");
            }
            const geminiHeaders = apiKey ? { 'X-Gemini-Key': apiKey } : {};

            // Try Remotion effects endpoint first
            const effectsRes = hasServerLayers ? null : await apiFetch('/api/effects/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    ...geminiHeaders
                },
                body: JSON.stringify({
                    job_id: jobId,
                    clip_index: index,
                    input_filename: serverVideoFile
                })
            });

            if (effectsRes && effectsRes.ok) {
                const data = await effectsRes.json();
                if (data.effects && data.effects.segments) {
                    await updatePreview(originalVideoUrl, { ...activeLayers, effects: data.effects });
                    return;
                }
            }

            // Fallback: legacy FFmpeg edit endpoint
            const data = await apiJson('/api/edit', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    ...geminiHeaders
                },
                body: JSON.stringify({
                    job_id: jobId,
                    clip_index: index,
                    input_filename: serverVideoFile
                })
            });

            if (data.new_video_url) {
                const responseFile = data.new_video_url.split('/').pop();
                setServerVideoFile(responseFile);
                await updatePreview(getApiUrl(data.new_video_url), activeLayers, responseFile);
            }

        } catch (e) {
            showEditFailure(e, 'auto_edit', 'Could not auto-edit this clip.');
        } finally {
            setIsEditing(false);
        }
    };

    // Clips are captioned by default, so "no captions" has to be reachable.
    // Nothing is re-encoded: the server still holds the clean file next to the
    // captioned one and just points this clip back at it.
    const handleRemoveSubtitles = async () => {
        setIsSubtitling(true);
        setEditError(null);
        try {
            const res = await apiFetch('/api/subtitle/remove', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    job_id: jobId, clip_index: index, input_filename: serverVideoFile,
                }),
            });
            if (!res.ok) throw await responseError(res, 'Could not remove the captions.');
            const data = await res.json();
            if (data.new_video_url) {
                const serverUrl = getApiUrl(data.new_video_url);
                const filename = data.new_video_url.split('/').pop();
                setServerVideoFile(filename);
                await updatePreview(serverUrl, { ...activeLayers, subtitles: null }, filename);
                setShowSubtitleModal(false);
            }
        } catch (e) {
            showEditFailure(e, 'remove_captions', 'Could not remove the captions.');
        } finally {
            setIsSubtitling(false);
        }
    };

    // Burns captions on the server from this card's current file, so a hook,
    // dub or auto-edit already in it stays, and keeps the browser layers on
    // top, exactly like the per-card action. styleOnly: the "apply to all"
    // run, which sends one style and never this clip's edited words to others.
    const captionOnServer = async (options, { styleOnly = false } = {}) => {
        const res = await apiFetch('/api/subtitle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                job_id: jobId,
                clip_index: index,
                ...captionStylePayload(options),
                input_filename: serverVideoFile,
                ...(styleOnly ? {} : {
                    // Edited caption text (clip-relative ms); null = server
                    // regenerates from the transcript as before.
                    words: options.captions || null,
                    caption_overrides: options.captionOverrides,
                    caption_speakers: options.captionSpeakers,
                    caption_language: options.captionLanguage,
                }),
            })
        });
        if (!res.ok) throw await responseError(res, 'Could not add the captions.');
        const data = await res.json();
        if (data.new_video_url) {
            const serverUrl = getApiUrl(data.new_video_url);
            const filename = data.new_video_url.split('/').pop();
            setServerVideoFile(filename);
            setCaptionStyle(data.caption_style || captionStylePayload(options));
            await updatePreview(serverUrl, { ...activeLayers, subtitles: null }, filename);
        }
        return data;
    };
    // "Apply to all" (App.handleBulkSubtitles) captions through each mounted
    // card, so every clip chains from its own latest file and layers.
    const bulkCaptionRef = useRef(null);
    bulkCaptionRef.current = (options) => captionOnServer(options, { styleOnly: true });
    useEffect(() => {
        if (!registerBulkCaption) return undefined;
        const caption = (options) => bulkCaptionRef.current(options);
        registerBulkCaption(index, caption);
        return () => registerBulkCaption(index, null, caption);
    }, [registerBulkCaption, index]);

    const handleSubtitle = async (options) => {
        setIsSubtitling(true);
        setEditError(null);
        try {
            // Karaoke styles are burned server-side (ASS word-highlight render);
            // the in-browser Remotion path only handles classic styles, and only
            // when the server file has no burned-in content to preserve.
            if (options.remotion && options.style !== 'karaoke' && !serverTextRender && !options.forceServer) {
                await updatePreview(originalVideoUrl, { ...activeLayers, subtitles: options.remotion });
                setShowSubtitleModal(false);
                return;
            }

            // Fallback: legacy FFmpeg
            const data = await captionOnServer(options);
            if (data.new_video_url) setShowSubtitleModal(false);
        } catch (e) {
            showEditFailure(e, 'captions', 'Could not add the captions.');
        } finally {
            setIsSubtitling(false);
        }
    };

    const handleHook = async (hook) => {
        setIsHooking(true);
        setEditError(null);
        try {
            if (hook ? !hook.cta && !hook.design && !serverTextRender : !burnedHook) {
                await updatePreview(
                    getApiUrl(`/videos/${jobId}/${serverVideoFile}`), { ...activeLayers, hook });
                setShowHookModal(false);
                return;
            }

            const data = await apiJson('/api/hook', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    job_id: jobId,
                    clip_index: index,
                    input_filename: serverVideoFile,
                    ...(hook ? {
                        text: hook.text,
                        position: hook.position,
                        size: hook.size,
                        style: hook.style,
                        font: hook.font,
                        duration_seconds: hook.displayDurationSec,
                        design: hook.design,
                        cta: hook.cta ? {
                            text: hook.cta.text, position: hook.cta.position, size: hook.cta.size,
                            duration_seconds: hook.cta.displayDurationSec,
                        } : null,
                    } : { remove: true }),
                }),
            });
            const serverUrl = getApiUrl(data.new_video_url);
            const filename = data.new_video_url.split('/').pop();
            setServerVideoFile(filename);
            setBurnedHook(data.burned_hook);
            setCurrentVideoUrl(serverUrl);
            await updatePreview(serverUrl, { ...activeLayers, hook: null }, filename);
            setShowHookModal(false);
        } catch (e) {
            if (e instanceof QuotaError) openQuotaWall(e, 'clip_text');
            if (!(e instanceof QuotaError) || !isManaged) {
                console.error(`Clip ${index + 1}: clip text failed`, e);
                setEditError(plainError(e, 'Could not save the clip text.'));
            }
        } finally {
            setIsHooking(false);
        }
    };

    const handleTranslate = async (options) => {
        setIsTranslating(true);
        setEditError(null);
        try {
            // The browser's own key, else the one saved under Settings →
            // Server providers (self-host): the server uses it when no header
            // comes with the request.
            const apiKey = elevenLabsKey;
            if (!apiKey && !elevenLabsServerKey) {
                throw new Error("ElevenLabs API Key is missing. Please set it in Settings.");
            }

            const res = await apiFetch('/api/translate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    ...(apiKey ? { 'X-ElevenLabs-Key': apiKey } : {}),
                },
                body: JSON.stringify({
                    job_id: jobId,
                    clip_index: index,
                    target_language: options.targetLanguage,
                    input_filename: serverVideoFile
                })
            });
            if (!res.ok) throw await responseError(res, 'Could not dub this clip.');

            const data = await res.json();
            if (data.new_video_url) {
                const responseFile = data.new_video_url.split('/').pop();
                setServerVideoFile(responseFile);
                await updatePreview(getApiUrl(data.new_video_url), activeLayers, responseFile);
                setShowTranslateModal(false);
            }

        } catch (e) {
            showEditFailure(e, 'dub', 'Could not dub this clip.');
        } finally {
            setIsTranslating(false);
        }
    };

    // Managed (cloud plan/trial) users post with the server-side key — no BYOK needed
    const canPost = isManaged || ((uploadPostKey || providerConfigured) && uploadUserId);

    // The edited clip as posted: its finished render (made now if needed), or
    // null when the clip has no edit layers and the file itself is posted.
    const finishedRenderId = async () => {
        if (!hasLayers(activeLayers)) return null;
        setPostResult({ success: true, msg: 'Rendering edited clip…' });
        let renderId = preview?.renderId;
        if (renderId) {
            try {
                const previous = await apiJson(`/api/render/${encodeURIComponent(renderId)}`);
                if (previous.status !== 'done') renderId = null;
            } catch (error) {
                if (error.status !== 404) throw error;
                renderId = null;
            }
        }
        if (!renderId) {
            const filename = activeLayers.sourceFile || serverVideoFile;
            const { renderOnServer } = await loadRenderer();
            const rendered = await renderOnServer({ jobId, clipIndex: index,
                videoUrl: getApiUrl(`/videos/${jobId}/${encodeURIComponent(filename)}`),
                durationInSeconds: editDuration, media: renderMedia, preserveCanvas, layers: activeLayers,
                onProgress: preserveCanvas ? (progress) => setPostResult({
                    success: true, msg: `Rendering edited clip · ${progress}%`,
                }) : undefined,
            });
            renderId = rendered.renderId;
        }
        return renderId;
    };

    const handlePostiz = async () => {
        if (postizSelected.length === 0) {
            setPostResult({ success: false, msg: 'Choose at least one Postiz channel.' });
            return;
        }
        if (isScheduling && !scheduleDate) {
            setPostResult({ success: false, msg: 'Please select a date and time.' });
            return;
        }
        const mode = postizDraft ? 'draft' : isScheduling ? 'schedule' : 'now';
        setPosting(true);
        setPostResult(null);
        try {
            const payload = {
                job_id: jobId, clip_index: index, channel_ids: postizSelected,
                title: postTitle, text: postDescription, mode, private: postizPrivate,
            };
            if (isScheduling && scheduleDate) payload.scheduled_date = new Date(scheduleDate).toISOString();
            const renderId = await finishedRenderId();
            if (renderId) payload.render_id = renderId;
            setPostResult({ success: true, msg: 'Uploading to Postiz…' });
            const sent = await apiJson('/api/postiz/post', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const where = (sent.channels || []).join(', ');
            setPostResult({ success: true, msg: mode === 'draft' ? `Saved as a draft in Postiz (${where}).`
                : mode === 'schedule' ? `Scheduled in Postiz on ${where}.` : `Sent to Postiz for ${where}.` });
            setTimeout(() => { setShowModal(false); setPostResult(null); }, 3000);
        } catch (e) {
            console.error(`Clip ${index + 1}: Postiz post failed`, e);
            setPostResult({ success: false, msg: `Failed: ${plainError(e, 'Postiz did not take the post.')}` });
        } finally {
            setPosting(false);
        }
    };

    const handlePost = async () => {
        if (!canPost) {
            setPostResult({ success: false, msg: "Missing API Key or User ID." });
            return;
        }

        if (noAccountsConnected) {
            setPostResult({ success: false, msg: "Connect a social account first." });
            return;
        }

        const selectedPlatforms = Object.keys(platforms).filter(k => platforms[k]);
        if (selectedPlatforms.length === 0) {
            setPostResult({ success: false, msg: "Select at least one platform." });
            return;
        }

        if (platforms.pinterest && !pinterestBoardId) {
            setPostResult({ success: false, msg: "Choose a Pinterest board." });
            return;
        }

        if (isScheduling && !scheduleDate) {
            setPostResult({ success: false, msg: "Please select a date and time." });
            return;
        }

        setPosting(true);
        setPostResult(null);

        try {
            const payload = {
                job_id: jobId,
                clip_index: index,
                api_key: uploadPostKey,
                user_id: uploadUserId,
                platforms: selectedPlatforms,
                title: postTitle,
                description: postDescription
            };
            if (sourceCredit !== undefined) payload.source_credit_url = sourceCredit.trim() || null;
            if (platforms.pinterest) payload.pinterest_board_id = pinterestBoardId;

            if (isScheduling && scheduleDate) {
                // Convert to ISO-8601
                payload.scheduled_date = new Date(scheduleDate).toISOString();
                // Optional: pass timezone if needed, backend defaults to UTC or we can send user's timezone
                payload.timezone = Intl.DateTimeFormat().resolvedOptions().timeZone;
            }

            const renderId = await finishedRenderId();
            if (renderId) payload.render_id = renderId;

            const res = await apiFetch('/api/social/post', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!res.ok) throw await responseError(res, 'The post was not accepted.');

            const sent = await res.json().catch(() => ({}));
            // Free plan: posting is a paid feature it can try a few times.
            const freeLeft = typeof sent?.free_posts_left === 'number'
                ? ` ${sent.free_posts_left} free post${sent.free_posts_left === 1 ? '' : 's'} left; posting is part of the paid plans.`
                : '';
            if (isScheduling || !sent?.request_id) {
                setPostResult({ success: true, msg: (isScheduling ? "Scheduled successfully!" : "Sent for publishing.") + freeLeft });
                setTimeout(() => {
                    setShowModal(false);
                    setPostResult(null);
                }, 3000);
                return;
            }
            // A 200 only means Upload-Post took the file: follow the post to
            // its real end, so a platform that fails says so here.
            setPostResult({ success: true, msg: "Publishing…" });
            const outcome = sent.status_tracking === false ? { done: false, failed: [] }
                : await followPost(sent.request_id, isManaged ? undefined : uploadPostKey);
            if (outcome.failed.length) {
                setPostResult({ success: false, msg: `Failed on ${outcome.failed.join('; ')}` });
                track('SocialPostFailed', { props: { platforms: selectedPlatforms.join(',') } });
            } else {
                setPostResult({ success: true, msg: (outcome.done ? "Posted successfully!" : "Still publishing: check your accounts in a few minutes.") + freeLeft });
                setTimeout(() => {
                    setShowModal(false);
                    setPostResult(null);
                }, 3000);
            }

        } catch (e) {
            if (e instanceof QuotaError) {
                setShowModal(false);
                openQuotaWall(e, 'social_post');
                return;
            }
            console.error(`Clip ${index + 1}: social post failed`, e);
            setPostResult({ success: false, msg: `Failed: ${plainError(e, 'The post was not accepted.')}` });
        } finally {
            setPosting(false);
        }
    };

    const durablePreview = durableSrc?.file === serverVideoFile && !durableFailed ? durableSrc.url : null;
    const playbackUrl = preview?.url || (!hasLayers(activeLayers) ? durablePreview || currentVideoUrl : undefined);
    const exportMedia = mediaInfo?.url === playbackUrl ? mediaInfo : null;

    const estimatedDeliveryDuration = bodyDuration + (hasBumper ? introOffset + (clip.endcard?.duration || 0) : 0);
    const deliveryDuration = Number.isFinite(exportMedia?.duration) ? exportMedia.duration : estimatedDeliveryDuration;
    const durationReadout = formatDuration(deliveryDuration);

    return (
        <div className="card overflow-hidden flex flex-col md:flex-row group hover:border-rule2 transition-colors animate-fade md:min-h-[420px]" style={{ animationDelay: `${index * 0.1}s` }}>
            {/* Left: Video Preview — 9:16 column matching the fixed card height */}
            {/* A full-width 9:16 preview on a phone is ~640px tall on its own,
                which pushed the title, captions and every action off-screen.
                Capping the height and centring keeps the whole card scannable
                without letterboxing the clip. */}
            <div className="w-full max-w-[calc(64vh*0.5625)] md:max-w-none mx-auto md:mx-0 md:w-[236px] bg-black relative shrink-0 aspect-[9/16] md:aspect-auto group/video">
                {(previewRestoring || fullResolutionProgress !== null) && (
                    <p className="absolute z-10 top-3 left-3 rounded-input bg-paper p-2 text-xs text-muted" role="status">
                        {fullResolutionProgress !== null ? `Rendering full-resolution edit · ${fullResolutionProgress}%` : 'restoring edited preview…'}
                    </p>
                )}
                <video
                    ref={videoRef}
                    src={playbackUrl}
                    aria-label="Final rendered clip"
                    controls
                    className="w-full h-full object-contain"
                    playsInline
                    onLoadedMetadata={(e) => {
                        if (e.target.videoWidth) {
                            setMediaInfo({ url: playbackUrl, width: e.target.videoWidth,
                                height: e.target.videoHeight, duration: e.target.duration });
                            setIsUpright(e.target.videoHeight > e.target.videoWidth);
                        }
                    }}
                    onError={() => {
                        // The durable copy is unreachable (signature expired after an
                        // hour on an idle tab, object purged) → serve from the API for
                        // the rest of this card's life.
                        if (playbackUrl === durablePreview) {
                            setDurableFailed(true);
                            return;
                        }
                        // Local /videos/ file gone (e.g. cleaned up after a reload) →
                        // fall back to the durable R2 copy for managed users. If the
                        // durable URL hasn't loaded yet, the effect above retries.
                        if (durable?.url && durable.filename === serverVideoFile
                                && currentVideoUrl !== durable.url) setCurrentVideoUrl(durable.url);
                        else setVideoErrored(true);
                    }}
                    onPlay={() => {
                        if (!hasPlayed) track('ClipPlayed', { props: { clip_index: index, clips: clipCount } });
                        setHasPlayed(true);
                        const currentTime = videoRef.current ? videoRef.current.currentTime : 0;
                        syncAfterIntro.current = currentTime < introOffset;
                        if (!syncAfterIntro.current) onPlay?.(clip.start + Math.min(editDuration, currentTime - introOffset));
                    }}
                    onTimeUpdate={(event) => {
                        if (!syncAfterIntro.current || event.currentTarget.currentTime < introOffset) return;
                        syncAfterIntro.current = false;
                        onPlay?.(clip.start + event.currentTarget.currentTime - introOffset);
                    }}
                    onPause={() => { syncAfterIntro.current = false; onPause?.(); }}
                    onEnded={() => {
                        if (videoRef.current) {
                            videoRef.current.currentTime = 0;
                            videoRef.current.play();
                        }
                    }}
                />
                <div className="absolute top-3 left-3 flex gap-2">
                    {/* Stays the clip's own number, not its rank: the cards are
                        ordered by score, but this is what the downloaded file
                        is called (clip-N.mp4) and what every api call indexes. */}
                    <span className="bg-black/70 text-ink font-mono text-micro uppercase px-2 py-1 rounded-full">
                        Clip {index + 1}
                    </span>
                    {/* A bare number on a thumbnail reads as a duration, a
                        position, anything — it has to name itself and carry
                        its scale, or it is decoration. */}
                    {(!clip.assessment || clip.score_parts) && Number.isFinite(clip.predicted_score) && (
                        <span
                            className="bg-black/70 font-mono text-micro uppercase px-2 py-1 rounded-full flex items-center gap-1"
                            title="AI ranking within the source based on hook, clarity, and payoff"
                        >
                            <TrendingUp size={11} className="shrink-0 text-muted" />
                            <span className="text-muted">AI rank</span>
                            <b className={
                                clip.predicted_score >= 80 ? 'text-ok'
                                    : clip.predicted_score >= 65 ? 'text-brass'
                                        : 'text-ink2'
                            }>
                                {clip.predicted_score}
                            </b>
                            <span className="text-muted">/100</span>
                        </span>
                    )}
                </div>

                {/* Auto Edit Overlay if Processing */}
                {isEditing && (
                    <div className="absolute inset-0 bg-black/70 flex flex-col items-center justify-center z-10 p-4 text-center">
                        <Loader2 size={28} className="text-brass animate-spin mb-3" />
                        <span className="text-xs text-ink lowercase">ai magic in progress…</span>
                        <span className="readout mt-1.5">APPLYING VIRAL EDITS · ZOOMS</span>
                    </div>
                )}
            </div>

            {/* Right: Content & Details */}
            <div className="flex-1 p-4 md:p-5 flex flex-col overflow-hidden min-w-0">
                <div className="mb-4">
                    <h3 className="text-base font-medium text-ink leading-tight line-clamp-2 mb-2 break-words" title={clip.video_title_for_youtube_short}>
                        {clip.video_title_for_youtube_short || "Viral Clip Generated"}
                    </h3>
                    {/* The score alone says how much, not why. One line from
                        the selection pass on what this moment has going for it. */}
                    {clip.why && (
                        <div
                            className="relative mb-2"
                            onMouseEnter={() => setWhyOpen(true)}
                            onMouseLeave={() => setWhyOpen(false)}
                        >
                            <p
                                ref={whyRef}
                                className={`text-xs text-muted leading-snug line-clamp-2 break-words ${whyClamped ? 'cursor-pointer' : ''}`}
                                onClick={() => whyClamped && setWhyOpen(v => !v)}
                                aria-label="why this moment was picked"
                            >
                                {clip.why}
                            </p>
                            {whyClamped && whyOpen && (
                                <div
                                    role="tooltip"
                                    className="absolute left-0 right-0 top-full mt-1 z-20 bg-paper border border-rule rounded-input px-3 py-2 text-xs text-ink leading-snug shadow-lg"
                                >
                                    {clip.why}
                                </div>
                            )}
                        </div>
                    )}
                    <div className="flex flex-wrap gap-1.5">
                        {durationReadout && <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0">{durationReadout}</span>}
                        {resolution && <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0">{resolution}</span>}
                        {verifiedVideo?.fps > 0 && <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0">
                            {Number(verifiedVideo.fps.toFixed(2))} fps
                        </span>}
                        {isPro && <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0 text-brass">pro mode</span>}
                        {!isPro && clip.pro_suggested && <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0 text-brass">pro recommended</span>}
                        {clip.needs_review && (
                            <span className="readout bg-paper3 px-2 py-0.5 rounded-full shrink-0 text-brass"
                                title={reviewReasons(clip.composition?.review_reasons)}>check before posting</span>
                        )}
                    </div>
                    {exportResolution?.upscaled && (
                        <p className="mt-2 text-xs text-muted">Source footage is {exportResolution.source_width}×{exportResolution.source_height}. Enlarging it can soften fine detail.</p>
                    )}
                    {clip.needs_review && (
                        <p className="text-xs text-muted mt-2 leading-snug">
                            {reviewReasons(clip.composition?.review_reasons)}
                        </p>
                    )}
                </div>

                {/* Descriptions (compact) — full text lives in the modal */}
                <div className="flex-1 min-h-0 space-y-2 mb-4">
                    <div className="bg-paper rounded-input px-3 py-2 border border-rule flex items-center gap-2 min-w-0 overflow-hidden">
                        <span className="eyebrow shrink-0">YOUTUBE</span>
                        <p className="text-xs text-ink2 truncate flex-1 min-w-0">
                            {clip.video_title_for_youtube_short || "Viral Short Video"}
                        </p>
                        <button
                            onClick={() => handleCopy('youtube', clip.video_title_for_youtube_short || "Viral Short Video")}
                            aria-label="copy youtube title"
                            className="p-1 rounded-full text-muted hover:text-brass transition-colors shrink-0"
                        >
                            {copied === 'youtube' ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
                        </button>
                    </div>

                    <div className="bg-paper rounded-input px-3 py-2 border border-rule flex items-center gap-2 min-w-0 overflow-hidden">
                        <span className="eyebrow shrink-0">TIKTOK · IG</span>
                        <p className="text-xs text-ink2 truncate flex-1 min-w-0">
                            {clip.video_description_for_tiktok || clip.video_description_for_instagram}
                        </p>
                        <button
                            onClick={() => handleCopy('caption', clip.video_description_for_tiktok || clip.video_description_for_instagram)}
                            aria-label="copy caption"
                            className="p-1 rounded-full text-muted hover:text-brass transition-colors shrink-0"
                        >
                            {copied === 'caption' ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
                        </button>
                    </div>

                    <button
                        onClick={() => setShowDescModal(true)}
                        className="w-full flex items-center justify-center gap-2 py-2 rounded-input border border-dashed border-rule text-xs lowercase text-muted hover:text-brass hover:border-rule2 transition-colors"
                    >
                        <FileText size={14} /> view descriptions
                    </button>
                </div>

                <ClipReport key={`report-${playbackUrl}`} clip={clip} jobId={jobId} clipIndex={index} />
                {!clip.campaign && <CampaignChecklist
                    key={playbackUrl}
                    description={clip.video_description_for_tiktok || clip.video_description_for_instagram}
                    media={exportMedia}
                    downloading={downloading}
                    onDownload={startDownload}
                />}

                {/* Error Message */}
                {editError && (
                    <div className="mb-3 px-3 py-2 rounded-input text-xs text-danger bg-[color-mix(in_oklab,var(--color-danger)_10%,transparent)] flex items-center gap-2">
                        <AlertCircle size={14} className="shrink-0" />
                        {editError}
                    </div>
                )}

                {canSwitchMode && !isPro && clip.pro_suggested && (
                    <button
                        onClick={handleMode}
                        disabled={isSwitchingMode}
                        className="mb-3 w-full flex items-center gap-3 px-3 py-2.5 rounded-input border border-brass bg-brass/10 hover:bg-brass/20 text-left transition-colors disabled:opacity-70"
                    >
                        {isSwitchingMode
                            ? <Loader2 size={20} className="animate-spin text-brass shrink-0" />
                            : <Sparkles size={20} className="text-brass shrink-0" />}
                        <span className="min-w-0">
                            <span className="block text-sm font-semibold text-ink">
                                {isSwitchingMode ? 'Rendering pro mode…' : 'Try pro mode on this clip'}
                            </span>
                            <span className="block text-[11px] leading-snug text-ink2">
                                One person talking: tighter frame on the face, pauses cut, cinematic look. One click back to normal.
                            </span>
                        </span>
                    </button>
                )}
                {canSwitchMode && (isPro || !clip.pro_suggested) && (
                    <p className="mb-2 text-[11px] leading-snug text-muted">
                        {isPro
                            ? 'Pro mode is on: tighter frame on the face, pauses cut, cinematic look. You can switch back to normal any time.'
                            : 'Pro mode is recommended only for podcasts and talking-head clips, where the picture is one person speaking.'}
                    </p>
                )}

                {/* Actions Footer */}
                <div className="grid grid-cols-[repeat(auto-fill,minmax(104px,1fr))] gap-2 mt-auto pt-4 border-t border-rule">
                    {onEditClip && (
                        <button
                            onClick={() => onEditClip(index)}
                            className={QUIET_BTN}
                        >
                            <Scissors size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />
                            edit clip
                        </button>
                    )}

                    {onReframeClip && (
                        <button
                            onClick={() => onReframeClip(index)}
                            className={QUIET_BTN}
                        >
                            <Crosshair size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />
                            reframing
                        </button>
                    )}

                    {onReplaceClip && (
                        <button
                            onClick={() => onReplaceClip(clip.clip_index ?? index)}
                            title="Swap this clip for the next moment this video already gave. Only this clip is made again, and nothing weaker is used."
                            className={QUIET_BTN}
                        >
                            <RefreshCw size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />
                            another moment
                        </button>
                    )}

                    {canSwitchMode && (
                        <button
                            onClick={handleMode}
                            disabled={isSwitchingMode}
                            title="Pro mode: tighter frame on the face, pauses cut, cinematic look. Recommended for podcasts and talking-head clips."
                            className={!isPro && clip.pro_suggested
                                ? 'btn-primary flex-col gap-1 py-2.5 sm:py-2 px-1 text-[11px] leading-none rounded-input whitespace-nowrap'
                                : QUIET_BTN}
                        >
                            {isSwitchingMode
                                ? <Loader2 size={16} className={`animate-spin shrink-0 ${!isPro && clip.pro_suggested ? '' : 'text-brass'}`} />
                                : <Sparkles size={16} className={!isPro && clip.pro_suggested ? 'shrink-0' : `${isPro ? 'text-brass' : 'text-muted'} group-hover:text-brass transition-colors shrink-0`} />}
                            {isSwitchingMode ? 'rendering…' : isPro ? 'normal mode' : 'pro mode'}
                        </button>
                    )}

                    <button
                        onClick={handleAutoEdit}
                        disabled={isEditing}
                        className={QUIET_BTN}
                    >
                        {isEditing ? <Loader2 size={16} className="animate-spin text-brass shrink-0" /> : <Wand2 size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />}
                        {isEditing ? 'editing…' : 'auto edit'}
                    </button>

                    <button
                        onClick={() => setShowSubtitleModal(true)}
                        disabled={isSubtitling}
                        className={QUIET_BTN}
                    >
                        {isSubtitling ? <Loader2 size={16} className="animate-spin text-brass shrink-0" /> : <Type size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />}
                        {isSubtitling ? 'adding…' : 'subtitles'}
                    </button>

                    <button
                        onClick={() => { setEditError(null); setShowHookModal(true); }}
                        disabled={isHooking}
                        className={QUIET_BTN}
                    >
                        {isHooking ? <Loader2 size={16} className="animate-spin text-brass shrink-0" /> : <Wand2 size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />}
                        {isHooking ? 'saving…' : 'edit hook & CTA'}
                    </button>

                    <button
                        onClick={() => setShowTranslateModal(true)}
                        disabled={isTranslating}
                        className={QUIET_BTN}
                    >
                        {isTranslating ? <Loader2 size={16} className="animate-spin text-brass shrink-0" /> : <Languages size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />}
                        {isTranslating ? 'translating…' : 'dub voice'}
                    </button>

                    <button
                        onClick={() => {
                            setSourceCredit(undefined);
                            setPinterestBoardId('');
                            setShowModal(true);
                        }}
                        className="btn-primary flex-col gap-1 py-2.5 sm:py-2 px-1 text-[11px] leading-none rounded-input whitespace-nowrap"
                    >
                        <Share2 size={16} className="shrink-0" /> post
                    </button>
                    <button
                        type="button"
                        onClick={startDownload}
                        className={`${QUIET_BTN}${onEditClip ? ' col-span-2' : ''}`}
                    >
                        <Download size={16} className="text-muted group-hover:text-brass transition-colors shrink-0" />
                        {downloading ? 'starting download…' : 'download'}
                    </button>
                </div>
            </div>

            {/* Descriptions Modal */}
            <Modal
                isOpen={showDescModal}
                onClose={() => setShowDescModal(false)}
                eyebrow="GENERATED COPY"
                title="descriptions"
                size="md"
            >
                <div className="space-y-4">
                    <div>
                        <div className="flex items-center justify-between gap-2 mb-1.5">
                            <label className="eyebrow">YOUTUBE TITLE</label>
                            <button
                                onClick={() => handleCopy('youtube', clip.video_title_for_youtube_short || "Viral Short Video")}
                                aria-label="copy youtube title"
                                className="p-1 rounded-full text-muted hover:text-brass transition-colors shrink-0"
                            >
                                {copied === 'youtube' ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
                            </button>
                        </div>
                        <p className="text-sm text-ink2 select-all break-words bg-paper rounded-input p-3 border border-rule">
                            {clip.video_title_for_youtube_short || "Viral Short Video"}
                        </p>
                    </div>

                    <div>
                        <div className="flex items-center justify-between gap-2 mb-1.5">
                            <label className="eyebrow">TIKTOK · IG CAPTION</label>
                            <button
                                onClick={() => handleCopy('caption', clip.video_description_for_tiktok || clip.video_description_for_instagram)}
                                aria-label="copy caption"
                                className="p-1 rounded-full text-muted hover:text-brass transition-colors shrink-0"
                            >
                                {copied === 'caption' ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
                            </button>
                        </div>
                        <p className="text-sm text-ink2 select-all break-words bg-paper rounded-input p-3 border border-rule whitespace-pre-wrap">
                            {clip.video_description_for_tiktok || clip.video_description_for_instagram}
                        </p>
                    </div>
                </div>
            </Modal>

            {/* Post Modal */}
            <Modal
                isOpen={showModal}
                onClose={() => setShowModal(false)}
                eyebrow="PUBLISH"
                title="post clip"
                size="md"
                footer={
                    viaPostiz ? (
                        <button onClick={handlePostiz} disabled={posting || postizSelected.length === 0} className="btn-primary w-full">
                            {posting ? <><Loader2 size={16} className="animate-spin" /> sending…</>
                                : <><Share2 size={16} /> {postizDraft ? 'save draft in postiz' : isScheduling ? 'schedule in postiz' : 'publish via postiz'}</>}
                        </button>
                    ) : noAccountsConnected ? (
                        <button onClick={handleConnectAccounts} className="btn-primary w-full">
                            <Link2 size={16} /> connect accounts
                        </button>
                    ) : (
                        <button
                            onClick={handlePost}
                            disabled={posting || !canPost || (platforms.pinterest && !pinterestBoardId)}
                            className="btn-primary w-full"
                        >
                            {posting ? <><Loader2 size={16} className="animate-spin" /> {isScheduling ? 'scheduling…' : 'publishing…'}</> : <><Share2 size={16} /> {isScheduling ? 'schedule post' : 'publish now'}</>}
                        </button>
                    )
                }
            >
                {postizConfigured && (
                    <div className="mb-4">
                        <label className="eyebrow block mb-2">SEND VIA</label>
                        <SegmentedControl columns={2} value={sendVia} onChange={setSendVia}
                            options={[{ value: 'upload_post', label: 'Upload-Post' }, { value: 'postiz', label: 'Postiz' }]} />
                    </div>
                )}

                {!viaPostiz && !canPost && (
                    <div className="mb-4 px-3 py-2 rounded-input text-xs text-warn bg-[color-mix(in_oklab,var(--color-warn)_10%,transparent)] flex items-start gap-2">
                        <AlertCircle size={14} className="mt-0.5 shrink-0" />
                        <div className="lowercase">configure api key in settings first.</div>
                    </div>
                )}

                {!viaPostiz && noAccountsConnected && (
                    <div className="mb-4 px-3 py-2 rounded-input text-xs text-warn bg-[color-mix(in_oklab,var(--color-warn)_10%,transparent)] flex items-start gap-2">
                        <AlertCircle size={14} className="mt-0.5 shrink-0" />
                        <div className="lowercase">no social accounts connected yet — link tiktok, instagram, youtube, facebook, linkedin, threads or bluesky to publish this clip.</div>
                    </div>
                )}

                {/* Both the title/description fields below and the schedule
                    button are downstream of this: on a tiktok draft neither
                    travels. See TikTokDraftNotice. */}
                {!viaPostiz && platforms.tiktok && <TikTokDraftNotice />}

                <div className="space-y-4">
                    {/* Title & Description */}
                    <div>
                        <label className="eyebrow block mb-1.5">TITLE</label>
                        <input
                            type="text"
                            value={postTitle}
                            onChange={(e) => setPostTitle(e.target.value)}
                            className="input-field"
                            placeholder="enter a catchy title…"
                        />
                    </div>

                    <div>
                        <label className="eyebrow block mb-1.5">CAPTION</label>
                        <textarea
                            value={postDescription}
                            onChange={(e) => setPostDescription(e.target.value)}
                            rows={4}
                            className="input-field resize-none"
                            placeholder="write a caption for your post…"
                        />
                    </div>

                    {/* Scheduling */}
                    <div className="p-3 bg-paper rounded-input border border-rule">
                        <label className="flex items-center justify-between cursor-pointer">
                            <span className="flex items-center gap-2 text-sm text-ink2 lowercase">
                                <Calendar size={16} className={isScheduling ? 'text-brass' : 'text-muted'} /> schedule post
                            </span>
                            <input
                                type="checkbox"
                                checked={isScheduling}
                                onChange={(e) => setIsScheduling(e.target.checked)}
                                className="w-4 h-4 accent-brass cursor-pointer"
                            />
                        </label>

                        {isScheduling && (
                            <div className="mt-3 animate-fade">
                                <label className="eyebrow block mb-1.5">DATE · TIME</label>
                                <input
                                    type="datetime-local"
                                    value={scheduleDate}
                                    onChange={(e) => setScheduleDate(e.target.value)}
                                    className="input-field [color-scheme:dark]"
                                />
                            </div>
                        )}
                    </div>

                    {viaPostiz && (
                        <div className="p-3 bg-paper rounded-input border border-rule space-y-2">
                            <label className="flex items-center justify-between cursor-pointer text-sm text-ink2 lowercase">
                                save as a draft in postiz (finish it there)
                                <input type="checkbox" checked={postizDraft} onChange={(e) => setPostizDraft(e.target.checked)}
                                    className="w-4 h-4 accent-brass cursor-pointer" />
                            </label>
                            <label className="flex items-center justify-between cursor-pointer text-sm text-ink2 lowercase">
                                private on youtube and tiktok
                                <input type="checkbox" checked={postizPrivate} onChange={(e) => setPostizPrivate(e.target.checked)}
                                    className="w-4 h-4 accent-brass cursor-pointer" />
                            </label>
                        </div>
                    )}

                    {viaPostiz && <PostizChannels selected={postizSelected} onChange={setPostizSelected}
                        draft={postizDraft} disabled={posting} />}

                    {!viaPostiz && <SourceCredit jobId={jobId} value={sourceCredit} onChange={setSourceCredit} includesX={platforms.x} />}

                    {/* Platforms */}
                    {!viaPostiz && <div>
                        <label className="eyebrow block mb-2">PLATFORMS</label>
                        <SegmentedControl
                            multi
                            columns={4}
                            options={platformOptions}
                            value={Object.keys(platforms).filter(k => platforms[k])}
                            onChange={(arr) => setPlatforms(flagsFromList(arr))}
                        />
                    </div>}
                    {!viaPostiz && platforms.pinterest && (
                        <PinterestBoardSelect value={pinterestBoardId} onChange={setPinterestBoardId}
                            isManaged={isManaged} uploadPostKey={uploadPostKey} uploadUserId={uploadUserId}
                            providerConfigured={providerConfigured} disabled={posting} />
                    )}

                    {postResult && (
                        <div className={postResult.success ? 'badge-ok' : 'badge-danger'}>
                            {postResult.success ? <Check size={12} className="shrink-0" /> : <AlertCircle size={12} className="shrink-0" />}
                            {postResult.msg}
                        </div>
                    )}
                </div>
            </Modal>

            {showSubtitleModal && <SubtitleModal
                isOpen
                onClose={() => setShowSubtitleModal(false)}
                onGenerate={handleSubtitle}
                onApplyAll={onBulkSubtitle ? async (options) => {
                    await onBulkSubtitle(options);
                    setShowSubtitleModal(false);
                } : undefined}
                onRemove={handleRemoveSubtitles}
                bulkCount={clipCount}
                bulkProgress={bulkProgress}
                isProcessing={isSubtitling || (bulkProgress?.running ?? false)}
                videoUrl={originalVideoUrl}
                jobId={jobId}
                clipIndex={index}
                mediaInfo={mediaInfo}
                existingHook={activeLayers.hook}
                existingStyle={captionStyle}
            />}

            {showHookModal && <HookModal
                isOpen
                onClose={() => setShowHookModal(false)}
                onGenerate={handleHook}
                error={editError}
                isProcessing={isHooking}
                videoUrl={originalVideoUrl}
                initialText={clip.viral_hook_text}
                initialHook={savedHook}
                durationInSeconds={editDuration}
                mediaInfo={mediaInfo}
                existingSubtitles={activeLayers.subtitles}
                hasCaptions={!!activeLayers.subtitles || /(^|_)subtitled_/.test(serverVideoFile || '')}
                serverRender={serverTextRender}
                onRemove={savedHook ? () => handleHook(null) : null}
            />}

            <TranslateModal
                isOpen={showTranslateModal}
                onClose={() => setShowTranslateModal(false)}
                onTranslate={handleTranslate}
                isProcessing={isTranslating}
                videoUrl={playbackUrl}
                hasApiKey={!!elevenLabsKey || elevenLabsServerKey}
            />

            {showWatermarkModal && (
                <WatermarkModal
                    source="download"
                    jobId={jobId}
                    onUpgrade={onUpgrade}
                    onClose={() => setShowWatermarkModal(false)}
                    onContinue={downloadClip}
                />
            )}

        </div>
    );
}
