import React, { useState, useEffect, useId, useRef } from 'react';
import { Link2, Upload, FileVideo, X, Info, Loader2, ChevronDown } from 'lucide-react';
import { track } from '../lib/analytics';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import SourceCost from './SourceCost';
import GenerationHookEditor from './GenerationHookEditor';
import IntroLibraryEditor from './IntroLibraryEditor';
import GenerationEndCardEditor from './GenerationEndCardEditor';
import CreationPresetPicker from './CreationPresetPicker';
import { useAuth } from '../contexts/AuthContext';
import { readGenerationHookDesign, storeGenerationHookDesign } from '../lib/hookDesigns';
import { FREE_CLIPS_PER_VIDEO, FREE_CLIPS_QUIET, MAX_CLIPS_PER_VIDEO } from '../lib/clipProgress';

// Kept in step with content_types.TYPES (tests/test_content_types.py checks it).
const CONTENT_TYPES = [
    ['', 'Auto'],
    ['podcast', 'Podcast / interview'],
    ['education', 'Education / lesson'],
    ['howto', 'How-to / tips'],
    ['business', 'Business / finance'],
    ['commentary', 'Opinion / commentary'],
    ['comedy', 'Comedy / entertainment'],
    ['talk', 'Talk / speech / sermon'],
    ['review', 'Review / reaction'],
    ['gaming', 'Gaming highlights'],
    ['gamingfunny', 'Funny gaming moments'],
    ['streamer', 'Streamer reactions'],
    ['cinematic', 'Cinematic gaming'],
];
import { BASIC_RESOLUTION_PRESETS, RESOLUTION_LABELS, fixedCanvas, isHighResolution } from '../lib/exportResolution';

const SUPPORTED_PLATFORMS = [
    'YouTube', 'Vimeo', 'TikTok', 'X / Twitter', 'Twitch', 'Kick',
    'Facebook', 'Instagram', 'Dailymotion', 'Reddit', 'Streamable',
];

const FRAMING_OPTIONS = [
    { value: 'auto', label: 'Smart framing', hint: 'Uses motion and visual detail, and keeps the whole picture when the focus is unclear.' },
    { value: 'gameplay', label: 'Gameplay priority', hint: 'The game large, with its original facecam kept whole inside it. When the moment is the streamer\'s reaction, the facecam gets its own band. Auto captions use a smaller style.' },
    { value: 'streamer', label: 'Streamer stack', hint: 'Facecam on top, gameplay below, the classic stream-clip format. The facecam is sized from its own resolution and the streamer appears once. Falls back to Gameplay priority when no webcam overlay is found.' },
    { value: 'motion', label: 'Follow motion', hint: 'Frames the action in moving footage, such as gameplay and sports.' },
    { value: 'sports', label: 'Sports action', hint: 'Follows the ball and keeps both athletes in frame when a reliable track fits the crop. Wide play stays in view.' },
    { value: 'detail', label: 'Follow detail', hint: 'Frames the strongest visual detail in steadier shots.' },
    { value: 'center', label: 'Center crop', hint: 'Fills the output frame with a fixed crop from the center.' },
    { value: 'fit', label: 'Keep full picture', hint: 'Keeps the entire source visible, with a blurred background around it.' },
    { value: 'legacy', label: 'Speaker and screen layouts', hint: 'Uses face detection for speaker tracking, stacked speakers, and presenter layouts.' },
];
// How large the streamer is in a game framing (composition.py). 'auto' follows
// the moment: the streamer's reaction gets a larger facecam, a play the game.
const FOCUS_OPTIONS = [
    { value: 'auto', label: 'Auto (follows the moment)' },
    { value: 'streamer', label: 'Large streamer' },
    { value: 'balanced', label: 'Balanced' },
    { value: 'gameplay', label: 'Small streamer, more game' },
];
const configuredFraming = import.meta.env.VITE_DEFAULT_FRAMING_METHOD;
const defaultFraming = FRAMING_OPTIONS.some(({ value }) => value === configuredFraming)
    ? configuredFraming : 'auto';

// Mirrors the server's MIN_SOURCE_SECONDS: shorter sources are rejected with a
// 400 after the whole file was uploaded. Checking the duration in the browser
// says so the moment the file is picked (a 27 s upload used to end in a bare
// "That run failed").
const MIN_SOURCE_SECONDS = 45;

const CAPTION_LOOKS = [
    ['default', 'Bold', '#FFE500'],
    ['hormozi', 'Word build', '#FFE500'],
    ['pill', 'Box highlight', '#7C3AED'],
    ['lime', 'Lime box', '#A3FF12'],
    ['oneword', 'One word', '#FFFFFF'],
    ['cine', 'Cinematic', '#FF5A1F'],
    ['clean', 'Clean', '#FFFFFF'],
];
const VIDEO_LOOKS = ['Original', 'Vivid', 'Warm', 'Cool', 'Cinematic', 'Monochrome'];

const youtubeLink = /^https?:\/\/(?:(?:www\.|m\.|music\.)?youtube\.com|youtu\.be|(?:www\.)?youtube-nocookie\.com)\//i;
const twitchVodLink = /^https?:\/\/(?:www\.|m\.)?twitch\.tv\/videos\/\d+\/?(?:[?#]|$)/i;

function audioLanguageLabel(code) {
    const descriptive = code.endsWith('-desc');
    const tag = descriptive ? code.slice(0, -5) : code;
    let name = tag;
    try { name = new Intl.DisplayNames(undefined, { type: 'language' }).of(tag) || tag; } catch { /* show the code */ }
    return descriptive ? `${name} (audio description)` : name;
}

// Duration of a local video file in seconds, or null when the browser cannot
// read it (unsupported codec): then the server stays the judge.
const readVideoMetadata = (file) => new Promise((resolve) => {
    try {
        const url = URL.createObjectURL(file);
        const v = document.createElement('video');
        v.preload = 'metadata';
        const timer = setTimeout(() => done(null), 8000);
        const done = (d) => {
            clearTimeout(timer);
            v.onloadedmetadata = null;
            v.onerror = null;
            URL.revokeObjectURL(url);
            resolve(d);
        };
        v.onloadedmetadata = () => done({
            duration: Number.isFinite(v.duration) ? v.duration : null,
            width: v.videoWidth,
            height: v.videoHeight,
        });
        v.onerror = () => done(null);
        v.src = url;
    } catch { resolve(null); }
});

// automatic: the quick form's API picks and checks the clips itself, so
// reviewing candidates first is a choice, not the way in.
export default function MediaInput({ onProcess, isProcessing, automatic = false }) {
    const { plan, user, billingEnabled, loading: authLoading } = useAuth();
    const showCreationPresets = !authLoading && !billingEnabled;
    const accountId = user?.id;
    const [youtubeUrlEnabled, setYoutubeUrlEnabled] = useState(true);
    const [reviewAvailable, setReviewAvailable] = useState(false);
    const [reviewCandidates, setReviewCandidates] = useState(!automatic);
    const [discoveryAvailable, setDiscoveryAvailable] = useState(false);
    const [discoveryChoice, setDiscoveryChoice] = useState(null);
    const [audioFirstChoice, setAudioFirstChoice] = useState(null);
    const [chatReplay, setChatReplay] = useState(null);
    const [chatOffset, setChatOffset] = useState('');
    // File upload is the primary path; the link is secondary.
    const [mode, setMode] = useState('file'); // 'file' | 'url'
    const [url, setUrl] = useState('');
    const [audioLookup, setAudioLookup] = useState(null);
    const [sourceAudio, setSourceAudio] = useState(null);
    const [file, setFile] = useState(null);
    const [fileInfo, setFileInfo] = useState(null);
    const fileSeconds = fileInfo?.duration;
    const [exactRange, setExactRange] = useState(false);
    const fileTooShort = !exactRange && fileSeconds != null && fileSeconds < MIN_SOURCE_SECONDS;
    const [acknowledged, setAcknowledged] = useState(false);
    // {start, end} in seconds when the user picked a stretch under the cost line.
    const [range, setRange] = useState(null);
    const [outputFormat, setOutputFormat] = useState('vertical'); // vertical | horizontal | square
    const [framingMethod, setFramingMethod] = useState(() => {
        try {
            const saved = localStorage.getItem('os_framing_method');
            if (FRAMING_OPTIONS.some(({ value }) => value === saved)) return saved;
            // Existing explicit speaker layouts belong to the face-based renderer.
            return ['split', 'screencast', 'none'].includes(localStorage.getItem('os_layout')) ? 'legacy' : defaultFraming;
        } catch { return defaultFraming; }
    });
    const [captions, setCaptions] = useState(true);
    const [captionPreset, setCaptionPreset] = useState('');
    const [captionAccent, setCaptionAccent] = useState('');
    const [colorFilter, setColorFilter] = useState('original');
    const presetAccent = CAPTION_LOOKS.find(([value]) => value === captionPreset)?.[2];
    const [introId, setIntroId] = useState(null);
    const [endcard, setEndcard] = useState(null);
    // The viral edit for game framings (viral_edit.py), remembered per browser.
    const [viralEdit, setViralEdit] = useState(() => {
        try { return localStorage.getItem('os_viral_edit') !== '0'; } catch (e) { return true; }
    });
    const [framingFocus, setFramingFocus] = useState(() => {
        try {
            const saved = localStorage.getItem('os_framing_focus');
            return FOCUS_OPTIONS.some(({ value }) => value === saved) ? saved : 'auto';
        } catch (e) { return 'auto'; }
    });
    const [soundEffects, setSoundEffects] = useState(() => {
        try { return localStorage.getItem('os_sound_effects') !== '0'; } catch (e) { return true; }
    });
    const [showInfo, setShowInfo] = useState(false);
    // Advanced generation controls — empty string means "let the AI decide",
    // which keeps the default pipeline behavior untouched.
    const [showAdvanced, setShowAdvanced] = useState(false);
    const [targetClips, setTargetClips] = useState('');
    const [clipMinSeconds, setClipMinSeconds] = useState('');
    const [clipMaxSeconds, setClipMaxSeconds] = useState('');
    const [momentBrief, setMomentBrief] = useState('');
    const [contentType, setContentType] = useState('');
    const [visualDiscovery, setVisualDiscovery] = useState(false);
    const [exportDetail, setExportDetail] = useState(false);
    const [exportResolution, setExportResolution] = useState('');
    const [exportPresets, setExportPresets] = useState(BASIC_RESOLUTION_PRESETS);
    const exportCanvas = fixedCanvas(exportResolution, outputFormat);
    const uploadNeedsUpscaling = mode === 'file' && fileInfo?.width > 0 && fileInfo?.height > 0
        && exportCanvas && Math.min(...exportCanvas) > Math.min(fileInfo.width, fileInfo.height);
    // Auto-hook: burn the AI hook text into every clip. On by default; the
    // choice persists so turning it off sticks across sessions.
    const [autoHook, setAutoHook] = useState(() => {
        try { return localStorage.getItem('os_auto_hook') !== '0'; } catch { return true; }
    });
    const [autoHookStyle, setAutoHookStyle] = useState(() => {
        // v2 key: the default became 'pill'; an old saved 'classic' was just the old default.
        try { return localStorage.getItem('os_auto_hook_style_v2') || 'pill'; } catch { return 'pill'; }
    });
    const [hookDesign, setHookDesign] = useState(() => readGenerationHookDesign(accountId));
    useEffect(() => setHookDesign(readGenerationHookDesign(accountId)), [accountId]);
    // Layout: 'auto' lets the AI pick per video (server default); the others
    // force one on so a podcast host who knows what they uploaded doesn't
    // depend on the detector, and 'none' keeps the plain single crop.
    const [layout, setLayout] = useState(() => {
        try { return localStorage.getItem('os_layout') || 'auto'; } catch { return 'auto'; }
    });
    const infoRef = useRef(null);
    const controlsId = useId();
    const invalidLength = !exactRange && clipMinSeconds !== '' && clipMaxSeconds !== ''
        && Number(clipMaxSeconds) < Number(clipMinSeconds) + 5;
    const sourceUrl = url.trim();
    const twitchVod = mode === 'url' && twitchVodLink.test(sourceUrl);
    const discovery = discoveryChoice ?? twitchVod;
    const audioFirst = audioFirstChoice ?? twitchVod;
    const reviewDiscovery = !exactRange && discoveryAvailable && reviewAvailable && reviewCandidates && discovery;
    const canChooseAudio = mode === 'url' && youtubeLink.test(sourceUrl);
    const audioTracks = audioLookup?.url === sourceUrl ? audioLookup : null;
    const audioLanguage = sourceAudio?.url === sourceUrl ? sourceAudio.language : '';
    const canDeferVideo = mode === 'url' && !range && (canChooseAudio || twitchVod);
    const showFraming = outputFormat !== 'horizontal';
    const showLegacyLayout = showFraming && framingMethod === 'legacy';
    const gameplayLike = showFraming && (framingMethod === 'gameplay' || framingMethod === 'streamer');
    const framing = FRAMING_OPTIONS.find(({ value }) => value === framingMethod);

    // Close the compatibility popover on any outside click.
    useEffect(() => {
        if (!showInfo) return;
        const onClick = (e) => {
            if (infoRef.current && !infoRef.current.contains(e.target)) setShowInfo(false);
        };
        document.addEventListener('mousedown', onClick);
        return () => document.removeEventListener('mousedown', onClick);
    }, [showInfo]);

    useEffect(() => {
        let cancelled = false;
        setFileInfo(null);
        if (!file) return undefined;
        readVideoMetadata(file).then((metadata) => {
            if (cancelled) return;
            setFileInfo(metadata);
            const d = metadata?.duration;
            if (d != null && d < MIN_SOURCE_SECONDS) {
                track('SourceTooShort', { props: { seconds: String(Math.round(d)) } });
            }
        });
        return () => { cancelled = true; };
    }, [file]);

    useEffect(() => {
        fetch(getApiUrl('/api/config'))
            .then((r) => r.ok ? r.json() : null)
            .then((cfg) => {
                if (cfg?.candidateReview === true) setReviewAvailable(true);
                if (cfg?.highlightDiscovery === true) setDiscoveryAvailable(true);
                if (Array.isArray(cfg?.exportResolutions)) {
                    setExportPresets(cfg.exportResolutions.filter((preset) => Object.hasOwn(RESOLUTION_LABELS, preset)));
                }
                if (cfg && cfg.youtubeUrlEnabled === false) {
                    setYoutubeUrlEnabled(false);
                    setMode('file');
                }
            })
            .catch(() => {});
    }, []);

    // A link pasted in the landing hero: preload it here so the user picks up
    // where they left off. Not auto-submitted — the rights attestation below
    // has to be ticked by the user.
    useEffect(() => {
        let pending = null;
        try {
            pending = localStorage.getItem('os_pending_url');
            if (pending) localStorage.removeItem('os_pending_url');
        } catch { /* ignore */ }
        if (pending) {
            setMode('url');
            setUrl(pending);
        }
    }, []);

    const checkAudioTracks = async () => {
        const request = { url: sourceUrl, loading: true };
        setAudioLookup(request);
        try {
            const data = await apiJson('/api/process/audio-tracks', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url: sourceUrl }),
            });
            setAudioLookup((current) => current === request
                ? { url: sourceUrl, languages: data.audio_languages } : current);
        } catch (err) {
            setAudioLookup((current) => current === request
                ? { url: sourceUrl, error: err.detail || 'Could not check the source audio tracks.' } : current);
        }
    };

    const recipeSettings = {
        output_format: outputFormat,
        export_resolution: exportResolution || null,
        export_detail: exportDetail,
        framing_method: framingMethod,
        framing_focus: framingFocus,
        speaker_layout: layout,
        target_clips: targetClips || null,
        clip_min_seconds: clipMinSeconds || null,
        clip_max_seconds: clipMaxSeconds || null,
        moment_brief: momentBrief,
        content_type: contentType,
        visual_discovery: visualDiscovery,
        viral_edit: viralEdit,
        sound_effects: soundEffects,
    };
    const brandSettings = {
        captions,
        caption_preset: captionPreset || null,
        caption_accent: captionAccent || null,
        auto_hook: autoHook,
        hook_style: autoHookStyle,
        hook_design: autoHookStyle === 'custom' ? hookDesign : null,
        intro_id: introId,
        end_card: endcard,
        color_filter: colorFilter,
    };

    // A saved entry may lack a field (older presets, hand-edited data): that
    // field keeps its current value instead of becoming undefined, which hid
    // the form's controls. Fields with an explicit default reset to it.
    function applyRecipe(settings) {
        if (!settings || typeof settings !== 'object') return;
        if (settings.output_format !== undefined) setOutputFormat(settings.output_format);
        setExportResolution(settings.export_resolution ?? '');
        if (settings.export_detail !== undefined) setExportDetail(settings.export_detail);
        if (settings.framing_method !== undefined) setFramingMethod(settings.framing_method);
        if (settings.framing_focus !== undefined) setFramingFocus(settings.framing_focus);
        if (settings.speaker_layout !== undefined) setLayout(settings.speaker_layout);
        setTargetClips(settings.target_clips?.toString() ?? '');
        setClipMinSeconds(settings.clip_min_seconds?.toString() ?? '');
        setClipMaxSeconds(settings.clip_max_seconds?.toString() ?? '');
        if (settings.moment_brief !== undefined) setMomentBrief(settings.moment_brief);
        setContentType(settings.content_type ?? '');
        if (settings.visual_discovery !== undefined) setVisualDiscovery(settings.visual_discovery);
        if (settings.viral_edit !== undefined) setViralEdit(settings.viral_edit);
        if (settings.sound_effects !== undefined) setSoundEffects(settings.sound_effects);
    }

    function applyBrand(settings) {
        if (!settings || typeof settings !== 'object') return;
        if (settings.captions !== undefined) setCaptions(settings.captions);
        setCaptionPreset(settings.caption_preset ?? '');
        setCaptionAccent(settings.caption_accent ?? '');
        if (settings.auto_hook !== undefined) setAutoHook(settings.auto_hook);
        if (settings.hook_style !== undefined) setAutoHookStyle(settings.hook_style);
        if (settings.hook_design) setHookDesign(settings.hook_design);
        if (settings.intro_id !== undefined) setIntroId(settings.intro_id);
        if (settings.end_card !== undefined) setEndcard(settings.end_card);
        if (settings.color_filter !== undefined) setColorFilter(settings.color_filter);
        setShowAdvanced(true);
    }

    const handleSubmit = (e) => {
        e.preventDefault();
        if (!acknowledged || invalidLength || isProcessing) return;
        const advanced = {
            exactRange,
            targetClips: exactRange ? null : targetClips || null,
            clipMinSeconds: exactRange ? null : clipMinSeconds || null,
            clipMaxSeconds: exactRange ? null : clipMaxSeconds || null,
            momentBrief: exactRange ? null : momentBrief.trim() || null,
            contentType: exactRange ? null : contentType || null,
            visualDiscovery: !exactRange && visualDiscovery,
            exportDetail,
            exportResolution,
            autoHook: !exactRange && autoHook,
            autoHookStyle: autoHookStyle === 'custom' ? hookDesign.style : autoHookStyle,
            autoHookDesign: autoHookStyle === 'custom' && autoHook && !exactRange ? hookDesign : null,
            framingMethod: showFraming ? framingMethod : null,
            sourceAudioLanguage: canChooseAudio ? audioLanguage || null : null,
            layout: showLegacyLayout ? layout : null,
            captions,
            captionPreset: captions ? captionPreset || null : null,
            captionAccent: captions ? captionAccent || null : null,
            colorFilter: colorFilter === 'original' ? null : colorFilter,
            introId,
            endcard,
            viralEdit: gameplayLike ? viralEdit : null,
            framingFocus: gameplayLike && framingFocus !== 'auto' ? framingFocus : null,
            soundEffects: gameplayLike && viralEdit ? soundEffects : null,
            reviewCandidates: !exactRange && reviewAvailable && reviewCandidates,
            highlightDiscovery: reviewDiscovery,
            audioFirst: reviewDiscovery && canDeferVideo && audioFirst && !visualDiscovery,
            chatReplay: reviewDiscovery ? chatReplay : null,
            chatOffset: reviewDiscovery && chatReplay && chatOffset ? Number(chatOffset) : null,
            sourceStart: range ? Number(range.start) : null,
            sourceEnd: range ? Number(range.end) : null,
        };
        try {
            localStorage.setItem('os_auto_hook', autoHook ? '1' : '0');
            localStorage.setItem('os_viral_edit', viralEdit ? '1' : '0');
            localStorage.setItem('os_sound_effects', soundEffects ? '1' : '0');
            localStorage.setItem('os_auto_hook_style_v2', autoHookStyle);
            localStorage.setItem('os_layout', layout);
            localStorage.setItem('os_framing_method', framingMethod);
            localStorage.setItem('os_framing_focus', framingFocus);
        } catch { /* ignore */ }
        if (autoHookStyle === 'custom') storeGenerationHookDesign(accountId, hookDesign);
        if (mode === 'url' && url.trim()) {
            onProcess({ type: 'url', payload: url.trim(), acknowledged: true, outputFormat, ...advanced });
        } else if (mode === 'file' && file && !fileTooShort) {
            onProcess({ type: 'file', payload: file, acknowledged: true, outputFormat, ...advanced });
        }
    };

    const handleDrop = (e) => {
        e.preventDefault();
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            setFile(e.dataTransfer.files[0]);
            setMode('file');
        }
    };

    return (
        <div className="card p-4 sm:p-6 animate-fade text-left">
            <div className="grid grid-cols-2 gap-1 rounded-input border border-rule bg-paper p-1 mb-4" role="group" aria-label="Video source" data-tutorial="source-tabs">
                <button
                    type="button"
                    aria-pressed={mode === 'file'}
                    onClick={() => setMode('file')}
                    className={`flex items-center justify-center gap-2 rounded-input border px-2 py-2.5 text-sm lowercase transition-colors ${mode === 'file'
                        ? 'text-ink border-rule2 bg-paper3'
                        : 'text-muted border-transparent hover:text-ink2'
                        }`}
                >
                    <Upload size={16} className={`hidden sm:block ${mode === 'file' ? 'text-brass' : ''}`} />
                    Upload File
                </button>
                {youtubeUrlEnabled && (
                    <button
                        type="button"
                        aria-pressed={mode === 'url'}
                        onClick={() => setMode('url')}
                        className={`flex items-center justify-center gap-2 rounded-input border px-2 py-2.5 text-sm lowercase transition-colors ${mode === 'url'
                            ? 'text-ink border-rule2 bg-paper3'
                            : 'text-muted border-transparent hover:text-ink2'
                            }`}
                    >
                        <Link2 size={16} className={`hidden sm:block ${mode === 'url' ? 'text-brass' : ''}`} />
                        Video URL
                    </button>
                )}
            </div>

            <form onSubmit={handleSubmit}>
                {mode === 'url' ? (
                    <div className="space-y-4" data-tutorial="drop-zone">
                        <div className="relative">
                            <input
                                type="url"
                                value={url}
                                onChange={(e) => setUrl(e.target.value)}
                                placeholder="https://... paste a video link"
                                aria-label="Video URL"
                                className="input-field pr-11"
                                required
                            />
                            <div className="absolute inset-y-0 right-2 flex items-center" ref={infoRef}>
                                <button
                                    type="button"
                                    onClick={() => setShowInfo((v) => !v)}
                                    aria-label="Supported platforms"
                                    aria-expanded={showInfo}
                                    className="p-1.5 text-muted hover:text-brass transition-colors"
                                >
                                    <Info size={16} />
                                </button>
                                {showInfo && (
                                    <div className="absolute right-0 top-full mt-2 w-64 z-20 card p-4 text-left animate-fade">
                                        <p className="eyebrow mb-2">Paste a link from</p>
                                        <div className="flex flex-wrap gap-1.5">
                                            {SUPPORTED_PLATFORMS.map((p) => (
                                                <span key={p} className="text-xs px-2 py-0.5 rounded-full bg-paper3 text-ink2">
                                                    {p}
                                                </span>
                                            ))}
                                        </div>
                                        <p className="text-xs text-muted mt-2.5 leading-relaxed">
                                            …and 1,000+ more sites. If a link has a public video, we can usually fetch it.
                                        </p>
                                    </div>
                                )}
                            </div>
                        </div>
                        {canChooseAudio && (
                            <div className="space-y-1.5">
                                {audioTracks?.languages?.length ? (
                                    <label className="block">
                                        <span className="eyebrow mb-1.5 block">Source audio</span>
                                        <select aria-label="Source audio" className="input-field" value={audioLanguage}
                                            onChange={(e) => setSourceAudio({ url: sourceUrl, language: e.target.value })}>
                                            <option value="">Default audio</option>
                                            {audioTracks.languages.map((code) => (
                                                <option key={code} value={code}>{audioLanguageLabel(code)}</option>
                                            ))}
                                        </select>
                                    </label>
                                ) : (
                                    <button type="button" onClick={checkAudioTracks} disabled={audioTracks?.loading}
                                        className="flex items-center gap-2 text-xs text-brass hover:underline disabled:opacity-70">
                                        {audioTracks?.loading && <Loader2 size={12} className="animate-spin" />}
                                        {audioTracks?.loading ? 'Checking source audio…' : 'Check source audio tracks'}
                                    </button>
                                )}
                                {audioTracks?.error && <p className="text-xs text-danger" role="alert">{audioTracks.error}</p>}
                                {audioTracks?.languages?.length === 0 && (
                                    <p className="text-xs text-muted" role="status">This source will use its default audio.</p>
                                )}
                            </div>
                        )}
                    </div>
                ) : (
                    <div
                        data-tutorial="drop-zone"
                        className={`border-2 border-dashed rounded-card px-4 py-4 sm:p-8 text-center transition-colors ${file ? 'border-brass' : 'border-rule2 hover:border-brass'
                            }`}
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={handleDrop}
                    >
                        {file ? (
                            <div className="flex items-center justify-center gap-3 text-ok min-w-0">
                                <FileVideo size={18} className="shrink-0" />
                                <span className="font-medium truncate">{file.name}</span>
                                <button
                                    type="button"
                                    onClick={() => setFile(null)}
                                    aria-label="Remove video"
                                    className="p-1 text-muted hover:text-ink hover:bg-paper3 rounded-full transition-colors"
                                >
                                    <X size={16} />
                                </button>
                            </div>
                        ) : null}
                        {file && fileTooShort ? (
                            <p className="text-danger text-sm mt-3" role="alert">
                                This video is {Math.round(fileSeconds)}s long. Clip generation needs at least {MIN_SOURCE_SECONDS}s
                                of footage to cut from: it already is a short. Pick a longer video.
                            </p>
                        ) : null}
                        {!file && (
                            <label className="cursor-pointer block rounded-input focus-within:ring-2 focus-within:ring-brass">
                                <input
                                    type="file"
                                    accept="video/*"
                                    onChange={(e) => setFile(e.target.files?.[0] || null)}
                                    className="sr-only"
                                    aria-label="Choose a video file"
                                />
                                <Upload className="mx-auto mb-2.5 text-muted" size={18} />
                                <p className="text-ink2 lowercase">Choose a video or drop it here</p>
                                <p className="readout mt-2">{exactRange ? 'MP4, MOV or WebM' : `${MIN_SOURCE_SECONDS}s minimum`}</p>
                            </label>
                        )}
                    </div>
                )}

                <label className="flex items-start gap-2.5 mt-4 text-sm text-ink2">
                    <input type="checkbox" checked={exactRange} className="mt-0.5 w-4 h-4 accent-brass"
                        onChange={(e) => { setExactRange(e.target.checked); setRange(null); }} />
                    <span>Export one clip
                        <span className="block text-xs text-muted mt-1">Keep the full source or select a section to export with your chosen framing and captions.</span>
                    </span>
                </label>
                <SourceCost
                    key={exactRange ? 'exact' : 'highlights'}
                    mode={mode}
                    url={url}
                    file={file}
                    fileSeconds={fileSeconds}
                    range={range}
                    onRangeChange={setRange}
                    localRanges={exactRange || reviewAvailable}
                    exactRange={exactRange}
                />

                {!exactRange && (
                    <div className="mt-4 grid gap-3 rounded-input border border-rule bg-paper px-3 py-3 sm:px-4">
                        <label className="block text-sm text-ink">
                            Moments to find <span className="text-xs text-muted">(optional)</span>
                            <input className="input-field mt-1.5" value={momentBrief} maxLength={240}
                                onChange={event => setMomentBrief(event.target.value)}
                                placeholder="e.g. when Biscuit dodges traffic" />
                        </label>
                        <label className="block text-sm text-ink">
                            Video type <span className="text-xs text-muted">(tunes what counts as a complete clip)</span>
                            <select className="input-field mt-1.5" value={contentType}
                                onChange={event => setContentType(event.target.value)}>
                                {CONTENT_TYPES.map(([id, label]) => <option key={id || 'auto'} value={id}>{label}</option>)}
                            </select>
                        </label>
                        <label className="flex items-start gap-2.5 text-sm text-ink2">
                            <input type="checkbox" className="mt-0.5 w-4 h-4 accent-brass" checked={visualDiscovery}
                                onChange={event => setVisualDiscovery(event.target.checked)} />
                            <span>Look for on-screen action
                                <span className="block text-xs text-muted mt-1">Watches the footage for visual events. Uses Gemini and can take longer on long recordings.</span>
                            </span>
                        </label>
                    </div>
                )}

                {showCreationPresets && <div className="mt-4 grid gap-2 sm:grid-cols-2">
                    <CreationPresetPicker kind="recipes" label="Recipe" settings={recipeSettings} onApply={applyRecipe} />
                    <CreationPresetPicker kind="brand-kits" label="Brand kit" settings={brandSettings} onApply={applyBrand} />
                </div>}

                {/* Output format selector */}
                <div className="mt-4 sm:mt-5" data-tutorial="output-format">
                    <p className="eyebrow mb-2">Output format</p>
                    <div className="grid grid-cols-3 gap-2" role="group" aria-label="Output format">
                        {[
                            { value: 'vertical', label: '9:16', hint: 'Vertical', w: 15, h: 26 },
                            { value: 'square', label: '1:1', hint: 'Square', w: 22, h: 22 },
                            { value: 'horizontal', label: '16:9', hint: 'Landscape', w: 30, h: 17 },
                        ].map((f) => {
                            const active = outputFormat === f.value;
                            return (
                                <button
                                    key={f.value}
                                    type="button"
                                    aria-pressed={active}
                                    onClick={() => setOutputFormat(f.value)}
                                    className={`py-2 sm:py-3 px-2 rounded-input border flex flex-col items-center gap-1.5 transition-colors
                                        ${active ? 'border-brass bg-paper3 text-ink' : 'border-rule2 bg-paper text-muted hover:border-brass'}`}
                                >
                                    {/* Aspect-ratio glyph */}
                                    <span className="flex h-7 items-center" aria-hidden="true">
                                        <span
                                            className={`block rounded-[3px] border-2 transition-colors ${active ? 'border-brass bg-brass/10' : 'border-rule2'}`}
                                            style={{ width: f.w, height: f.h }}
                                        />
                                    </span>
                                    <span className="block font-mono text-sm leading-none">{f.label}</span>
                                    <span className="block text-[11px] sm:text-[10px] leading-tight text-center text-muted">{f.hint}</span>
                                </button>
                            );
                        })}
                    </div>
                    <label className="mt-3 grid gap-2 sm:grid-cols-[1fr_1fr] sm:items-center">
                        <span className="eyebrow">Export resolution</span>
                        <select className="input-field text-sm" value={exportResolution}
                            aria-describedby={exportResolution ? `${controlsId}-resolution-help` : undefined}
                            onChange={event => setExportResolution(event.target.value)}>
                            <option value="">App default</option>
                            {exportPresets.map((preset) => <option key={preset} value={preset}>{RESOLUTION_LABELS[preset]}</option>)}
                        </select>
                    </label>
                    {exportResolution && (
                        <p id={`${controlsId}-resolution-help`} className="text-xs text-muted mt-2">
                            {exportCanvas ? `${exportCanvas.join(' × ')} px. ` : 'Matches the source’s shorter edge up to 1080 px.'}
                            {uploadNeedsUpscaling
                                ? `Your source is ${fileInfo.width} × ${fileInfo.height} px. Enlarging it can soften fine detail.`
                                : isHighResolution(exportResolution) ? 'Larger exports take longer to render.' : null}
                        </p>
                    )}
                    <label className="flex items-start gap-2.5 mt-3 text-sm text-ink2">
                        <input type="checkbox" className="mt-0.5 w-4 h-4 accent-brass" checked={exportDetail}
                            onChange={event => setExportDetail(event.target.checked)} />
                        <span>Preserve more detail
                            <span className="block text-xs text-muted mt-1">Uses lighter compression for the export. The file may be larger.</span>
                        </span>
                    </label>
                </div>

                {showFraming && (
                    <div className="mt-4 rounded-input border border-rule bg-paper px-3 py-3 sm:px-4">
                        <div className="grid gap-2 sm:grid-cols-[1fr_1fr] sm:items-center">
                            <label htmlFor={`${controlsId}-framing`} className="eyebrow block">Framing</label>
                            <select
                                id={`${controlsId}-framing`}
                                aria-describedby={`${controlsId}-framing-help`}
                                className="input-field text-sm"
                                value={framingMethod}
                                onChange={(e) => setFramingMethod(e.target.value)}
                            >
                                {FRAMING_OPTIONS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
                            </select>
                        </div>
                        <p id={`${controlsId}-framing-help`} className="text-xs text-muted mt-2">
                            {framingMethod !== 'legacy' && framingMethod !== 'streamer' && <span className="text-ink2">No face detection. </span>}{framing.hint}
                        </p>
                        {gameplayLike && (
                            <label className="mt-3 grid gap-2 sm:grid-cols-[1fr_1fr] sm:items-center">
                                <span className="eyebrow">Streamer size</span>
                                <select value={framingFocus} onChange={(e) => setFramingFocus(e.target.value)}
                                    className="input-field text-sm" aria-describedby={`${controlsId}-focus-hint`}>
                                    {FOCUS_OPTIONS.map(({ value, label }) => <option key={value} value={value}>{label}</option>)}
                                </select>
                                <span id={`${controlsId}-focus-hint`} className="text-xs text-muted sm:col-span-2">
                                    Sized from the webcam's own resolution, never blown up past it. The streamer is shown once.
                                </span>
                            </label>
                        )}
                        {gameplayLike && !exactRange && (
                            <div className="mt-3 space-y-2 text-sm text-ink2">
                                <label className="flex items-start gap-2">
                                    <input type="checkbox" checked={viralEdit} className="mt-0.5 w-4 h-4 accent-brass"
                                        onChange={(e) => setViralEdit(e.target.checked)} />
                                    <span>Viral edit
                                        <span className="block text-xs text-muted mt-0.5">Opens on the reaction, then the lead-up. Zooms in on the streamer, adds emoji and bold captions, tightens dead air.</span>
                                    </span>
                                </label>
                                {viralEdit && (
                                    <label className="flex items-center gap-2 pl-6">
                                        <input type="checkbox" checked={soundEffects} className="w-4 h-4 accent-brass"
                                            onChange={(e) => setSoundEffects(e.target.checked)} />
                                        Sound effects
                                    </label>
                                )}
                            </div>
                        )}
                        {showLegacyLayout && (
                            <label className="mt-3 grid gap-2 sm:grid-cols-[1fr_1fr] sm:items-center">
                                <span className="eyebrow">Speaker layout</span>
                                <select value={layout} onChange={(e) => setLayout(e.target.value)} className="input-field text-sm">
                                    <option value="auto">Automatic layout</option>
                                    <option value="split">Two speakers stacked</option>
                                    <option value="screencast">Screen over separate presenter</option>
                                    <option value="none">Single crop only</option>
                                </select>
                            </label>
                        )}
                    </div>
                )}

                {/* Advanced generation controls — collapsed by default; blank = AI decides */}
                <div className="mt-4 border-y border-rule">
                    <button
                        type="button"
                        onClick={() => setShowAdvanced((v) => !v)}
                        aria-expanded={showAdvanced}
                        aria-controls={`${controlsId}-options`}
                        className="flex w-full items-center justify-between gap-2 py-3 text-sm text-ink2 hover:text-brass lowercase transition-colors"
                    >
                        <span>Clip settings</span>
                        <ChevronDown size={14} className={`transition-transform ${showAdvanced ? 'rotate-180' : ''}`} />
                    </button>
                    <div id={`${controlsId}-options`} hidden={!showAdvanced}>
                        <div className="pb-3 grid grid-cols-1 sm:grid-cols-3 gap-3 sm:gap-2">
                            {!exactRange && <>
                            <label>
                                <span className="eyebrow mb-1.5 block">Clip target</span>
                                <input
                                    type="number" min="1" max={billingEnabled ? MAX_CLIPS_PER_VIDEO : 60} step="1"
                                    value={targetClips}
                                    onChange={(e) => setTargetClips(e.target.value)}
                                    placeholder="auto"
                                    className="input-field"
                                />
                            </label>
                            <label>
                                <span className="eyebrow mb-1.5 block">Min length (s)</span>
                                <input
                                    type="number" min="5" max="595" step="1"
                                    value={clipMinSeconds}
                                    onChange={(e) => setClipMinSeconds(e.target.value)}
                                    placeholder="15"
                                    className="input-field"
                                />
                            </label>
                            <label>
                                <span className="eyebrow mb-1.5 block">Max length (s)</span>
                                <input
                                    type="number" min="10" max="600" step="1"
                                    value={clipMaxSeconds}
                                    onChange={(e) => setClipMaxSeconds(e.target.value)}
                                    placeholder="60"
                                    className="input-field"
                                    aria-invalid={invalidLength}
                                    aria-describedby={invalidLength ? `${controlsId}-length-error` : undefined}
                                />
                            </label>
                            {plan === 'free' && (
                                <p className="sm:col-span-3 text-xs leading-relaxed text-muted">
                                    Free runs can generate up to {FREE_CLIPS_PER_VIDEO}–{FREE_CLIPS_QUIET} clips depending on the queue. Paid runs can generate up to {MAX_CLIPS_PER_VIDEO}.
                                </p>
                            )}
                            </>}
                            <label className="sm:col-span-3 flex items-center gap-2 text-sm text-ink2 pt-2 border-t border-rule">
                                <input type="checkbox" checked={captions} onChange={(e) => setCaptions(e.target.checked)} className="w-4 h-4 accent-brass" />
                                Add captions
                            </label>
                            {showCreationPresets && <>
                                {captions && <div className="sm:col-span-3 flex flex-wrap items-end gap-3">
                                    <label className="block text-sm text-ink2">
                                        Caption style
                                        <select className="input-field mt-1" value={captionPreset} onChange={event => {
                                            setCaptionPreset(event.target.value);
                                            if (!event.target.value) setCaptionAccent('');
                                        }}>
                                            <option value="">Automatic</option>
                                            {CAPTION_LOOKS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                                        </select>
                                    </label>
                                    {presetAccent && <div className="flex flex-wrap items-center gap-2 pb-1">
                                        <label className="flex items-center gap-2 text-sm text-ink2">
                                            <input type="checkbox" className="w-4 h-4 accent-brass" checked={Boolean(captionAccent)}
                                                onChange={event => setCaptionAccent(event.target.checked ? presetAccent : '')} />
                                            Custom highlight color
                                        </label>
                                        {captionAccent && <input type="color" aria-label="Caption highlight color"
                                            className="h-8 w-9 cursor-pointer rounded-input border border-rule bg-paper"
                                            value={captionAccent.toLowerCase()} onChange={event => setCaptionAccent(event.target.value)} />}
                                    </div>}
                                </div>}
                                <label className="block text-sm text-ink2 sm:col-span-3">
                                    Video look
                                    <select className="input-field mt-1 !w-auto" value={colorFilter}
                                        onChange={event => setColorFilter(event.target.value)}>
                                        {VIDEO_LOOKS.map(label => <option key={label} value={label.toLowerCase()}>{label}</option>)}
                                    </select>
                                </label>
                            </>}
                            <div className="sm:col-span-3"><IntroLibraryEditor value={introId} onChange={setIntroId} /></div>
                            <div className="sm:col-span-3"><GenerationEndCardEditor value={endcard} onChange={setEndcard} allowArtwork={!billingEnabled} /></div>
                            {!exactRange && <div className="col-span-1 sm:col-span-3 flex flex-wrap items-center justify-between gap-3 pt-3 sm:pt-1 border-t border-rule">
                                <label className="flex items-center gap-2 text-xs text-ink2 cursor-pointer select-none">
                                    <input
                                        type="checkbox"
                                        checked={autoHook}
                                        onChange={(e) => setAutoHook(e.target.checked)}
                                        className="w-4 h-4 shrink-0 accent-[var(--color-accent)] cursor-pointer"
                                    />
                                    Add opening title
                                </label>
                                {autoHook && (
                                    <select
                                        value={autoHookStyle}
                                        onChange={(e) => setAutoHookStyle(e.target.value)}
                                        className="input-field !w-auto text-xs py-1.5"
                                        aria-label="Opening title style"
                                    >
                                        <option value="pill">Pills</option>
                                        <option value="classic">Classic</option>
                                        <option value="dark">Dark</option>
                                        <option value="yellow">Yellow</option>
                                        <option value="red">Red</option>
                                        <option value="outline">Outline</option>
                                        <option value="outline_yellow">Outline+</option>
                                        <option value="custom">Custom design</option>
                                    </select>
                                )}
                                {autoHook && autoHookStyle === 'custom' && (
                                    <GenerationHookEditor accountId={accountId} profile={hookDesign} onChange={setHookDesign} />
                                )}
                            </div>}
                        </div>
                    </div>
                </div>
                {invalidLength && (
                    <p id={`${controlsId}-length-error`} className="mt-2 text-xs text-danger" role="alert">
                        Set the maximum length at least 5 seconds above the minimum.
                    </p>
                )}

                {reviewAvailable && !exactRange && (
                    <label className="flex items-start gap-2.5 mt-4 text-sm text-ink2">
                        <input type="checkbox" className="mt-0.5 w-4 h-4 accent-brass"
                            checked={reviewCandidates} onChange={(e) => setReviewCandidates(e.target.checked)} />
                        <span>
                            Review moments before rendering
                            <span className="block text-xs text-muted mt-1">Preview source ranges and render only the ones you choose.</span>
                        </span>
                    </label>
                )}
                {discoveryAvailable && reviewCandidates && !exactRange && (
                    <fieldset className="mt-4 p-3 rounded-input border border-rule space-y-3 text-sm">
                        <label className="flex items-center gap-2 text-ink2">
                            <input type="checkbox" checked={discovery} className="w-4 h-4 accent-brass"
                                onChange={(e) => setDiscoveryChoice(e.target.checked)} />
                            Livestream highlights
                        </label>
                        {discovery && (
                            <>
                                {canDeferVideo && !visualDiscovery && (
                                    <label className="flex items-start gap-2 text-ink2">
                                        <input type="checkbox" checked={audioFirst} className="mt-0.5 w-4 h-4 accent-brass"
                                            onChange={(e) => setAudioFirstChoice(e.target.checked)} />
                                        <span>Find moments before downloading full-quality footage
                                            <span className="block text-xs text-muted mt-1">For completed YouTube recordings and Twitch VODs: scans the audio and chat, then fetches only the approved moments in full quality.</span>
                                        </span>
                                    </label>
                                )}
                                <label className="block text-xs text-muted">
                                    Chat replay for this recording (for Twitch, a TwitchDownloader chat JSON)
                                    <input type="file" accept=".csv,.json,.jsonl" className="input-field mt-1 w-full"
                                        onChange={(e) => setChatReplay(e.target.files?.[0] || null)} />
                                </label>
                                {chatReplay && (
                                    <label className="block text-xs text-muted">
                                        Seconds to add to chat timestamps
                                        <input type="number" step="0.1" value={chatOffset}
                                            className="input-field mt-1 w-full" placeholder="0"
                                            onChange={(e) => setChatOffset(e.target.value)} />
                                    </label>
                                )}
                            </>
                        )}
                    </fieldset>
                )}
                <label className="flex items-start gap-2.5 mt-5 text-left text-[13px] sm:text-xs leading-relaxed text-muted cursor-pointer select-none">
                    <input
                        type="checkbox"
                        checked={acknowledged}
                        onChange={(e) => setAcknowledged(e.target.checked)}
                        className="mt-0.5 w-4 h-4 shrink-0 accent-[var(--color-accent)] cursor-pointer"
                    />
                    <span>
                        I confirm I own this content or have the rights to process it. I am responsible for any content I submit. See our <a href="/terms" target="_blank" rel="noopener noreferrer" className="text-ink2 underline underline-offset-2 hover:text-brass transition-colors" onClick={(e) => e.stopPropagation()}>Terms</a> and <a href="/privacy" target="_blank" rel="noopener noreferrer" className="text-ink2 underline underline-offset-2 hover:text-brass transition-colors" onClick={(e) => e.stopPropagation()}>Privacy Policy</a>.
                    </span>
                </label>

                <button
                    type="submit"
                    data-tutorial="generate"
                    disabled={isProcessing || !acknowledged || invalidLength || (mode === 'url' && !url.trim()) || (mode === 'file' && (!file || fileTooShort))}
                    className="w-full btn-primary mt-4"
                >
                    {isProcessing ? (
                        <>
                            <Loader2 size={16} className="animate-spin" />
                            Processing Video...
                        </>
                    ) : (
                        <>
                            {exactRange ? 'Export clip' : reviewAvailable && reviewCandidates ? 'Find candidate moments' : 'Generate clips'}
                        </>
                    )}
                </button>
            </form>
        </div>
    );
}
