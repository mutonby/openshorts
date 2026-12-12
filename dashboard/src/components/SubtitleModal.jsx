import React, { useState, useEffect, useRef } from 'react';
import { Loader2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import { getApiUrl } from '../config';
import CaptionCueControls from './CaptionCueControls';
import CaptionVocabularyPreview from './CaptionVocabularyPreview';
import RemotionPreview from './RemotionPreview';
import Modal from './ui/Modal';
import SegmentedControl from './ui/SegmentedControl';
import { useAuth } from '../contexts/AuthContext';
import { captionStyleOptions, captionStylePayload } from '../lib/captionStyle';
import { editCaptionText } from '../lib/captionLines';
import { captionLuminance } from '../remotion/lib/captions';
import { plainError } from '../lib/errors';

const FONT_OPTIONS = [
    { value: 'Anton', label: 'Anton' },
    { value: 'Montserrat ExtraBold', label: 'Montserrat' },
    { value: 'Verdana', label: 'Verdana' },
    { value: 'Arial', label: 'Arial' },
    { value: 'Impact', label: 'Impact' },
    { value: 'Helvetica', label: 'Helvetica' },
    { value: 'Georgia', label: 'Georgia' },
    { value: 'Courier New', label: 'Courier New' },
];

const COLOR_PRESETS = [
    { color: '#FFFFFF', label: 'White' },
    { color: '#FFFF00', label: 'Yellow' },
    { color: '#00FFFF', label: 'Cyan' },
    { color: '#00FF00', label: 'Green' },
    { color: '#FF0000', label: 'Red' },
    { color: '#FF69B4', label: 'Pink' },
];

const HIGHLIGHT_PRESETS = [
    { color: '#FFE500', label: 'Yellow' },
    { color: '#FFDD00', label: 'Gold' },
    { color: '#A3FF12', label: 'Lime' },
    { color: '#7C3AED', label: 'Purple' },
    { color: '#FF4444', label: 'Red' },
    { color: '#00FF88', label: 'Green' },
    { color: '#00BBFF', label: 'Blue' },
    { color: '#FF69B4', label: 'Pink' },
];

const ANIMATION_OPTIONS = [
    { value: 'pop', label: 'Pop' },
    { value: 'word-highlight', label: 'Glow' },
    { value: 'karaoke', label: 'Box' },
    { value: 'none', label: 'None' },
];

// Preview animation -> the effect burned server-side, so what the modal
// plays is what the clip gets. 'karaoke' in the preview is a box behind the
// active word, which is the 'highlight' effect.
const ANIMATION_TO_EFFECT = { pop: 'pop', 'word-highlight': 'glow', karaoke: 'highlight', none: 'none' };
const EFFECT_TO_ANIMATION = { pop: 'pop', glow: 'word-highlight', highlight: 'karaoke', box: 'karaoke', none: 'none' };

// Font size in the units /api/subtitle takes. S is what every clip ships
// with (subtitles.AUTO_CAPTION_STYLE font_size 40), so opening the modal and
// applying never resizes the captions.
const SIZE_OPTIONS = [
    { value: 40, label: 'S' },
    { value: 44, label: 'M' },
    { value: 56, label: 'L' },
    { value: 70, label: 'XL' },
];

// Characters per line at size 44 (M), per font: Anton is condensed, Montserrat
// wide. Bigger text gets proportionally fewer. The server also measures the
// real width (subtitles.line_fitter), so a block is always one line.
const LINE_CHARS = { Anton: 16, 'Montserrat ExtraBold': 9, Impact: 16 };
const lineBudget = (fontName, fontSize, oneWord) =>
    oneWord ? 1 : Math.max(6, Math.round((LINE_CHARS[fontName] || 14) * 44 / fontSize));

// libass sizes text against PlayResY 288 (subtitles.generate_ass): one unit
// there is ~3.85 CSS px in the 1080x1920 preview, measured on burned frames.
const PREVIEW_PX_PER_UNIT = 3.85;

const POSITION_OPTIONS = [
    { value: 'top', label: 'top' },
    { value: 'middle', label: 'middle' },
    { value: 'bottom', label: 'bottom' },
];

// Ready-made caption looks burned server-side as karaoke ASS (word highlight):
// dimmed base text + strong active word, optional glow/pop/box effect.
const CAPTION_PRESETS = [
    // What every clip ships with (subtitles.AUTO_CAPTION_STYLE).
    { id: 'default', label: 'Default',  style: 'karaoke', effect: 'pop',       highlightColor: '#FFE500', baseOpacity: 1.0, uppercase: true,  fontName: 'Anton', borderWidth: 2, fontSize: 40 },
    // Trending short-form looks (2026): word-by-word build-up, a box behind
    // the active word, one big word at a time, and the clean shadow-only look.
    { id: 'hormozi', label: 'Hormozi',  style: 'karaoke', effect: 'pop',       highlightColor: '#FFE500', baseOpacity: 1.0, uppercase: true,  fontName: 'Montserrat ExtraBold', borderWidth: 4, shadow: 2, reveal: true, fontSize: 44 },
    { id: 'pill',    label: 'Pill',     style: 'karaoke', effect: 'highlight', highlightColor: '#7C3AED', baseOpacity: 1.0, uppercase: true,  fontName: 'Montserrat ExtraBold', borderWidth: 3, fontSize: 44 },
    { id: 'oneword', label: 'One word', style: 'karaoke', effect: 'pop',       highlightColor: '#FFFFFF', baseOpacity: 1.0, uppercase: true,  fontName: 'Anton', borderWidth: 5, oneWord: true, fontSize: 70 },
    { id: 'clean',   label: 'Clean',    style: 'karaoke', effect: 'none',      highlightColor: '#FFFFFF', baseOpacity: 0.7, uppercase: false, fontName: 'Montserrat ExtraBold', borderWidth: 0, shadow: 2, fontSize: 34 },
    { id: 'cine',    label: 'Cine',     style: 'karaoke', effect: 'none',      highlightColor: '#FF5A1F', baseOpacity: 0.8, uppercase: false, fontName: 'Montserrat ExtraBold', borderWidth: 0, shadow: 2, fontSize: 36 },
    { id: 'lime',    label: 'Lime box', style: 'karaoke', effect: 'highlight', highlightColor: '#A3FF12', baseOpacity: 1.0, uppercase: true,  fontName: 'Montserrat ExtraBold', borderWidth: 3, fontSize: 44 },
    { id: 'tiktok',  label: 'TikTok',     style: 'karaoke', effect: 'none', highlightColor: '#FE2C55', baseOpacity: 0.75, uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'reels',   label: 'Reels',      style: 'karaoke', effect: 'none', highlightColor: '#E1306C', baseOpacity: 0.7,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'shorts',  label: 'Shorts Pop', style: 'karaoke', effect: 'pop',  highlightColor: '#FF0000', baseOpacity: 0.7,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'gold',    label: 'Gold Glow',  style: 'karaoke', effect: 'glow', highlightColor: '#FFD700', baseOpacity: 0.6,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'neon',    label: 'Neon',       style: 'karaoke', effect: 'glow', highlightColor: '#00FF88', baseOpacity: 0.55, uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'cyber',   label: 'Cyber',      style: 'karaoke', effect: 'glow', highlightColor: '#00FFFF', baseOpacity: 0.5,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'karaoke', label: 'Karaoke',    style: 'karaoke', effect: 'none', highlightColor: '#FF6B6B', baseOpacity: 0.6,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'minimal', label: 'Minimal',    style: 'karaoke', effect: 'none', highlightColor: '#FFFFFF', baseOpacity: 0.65, uppercase: false, fontName: 'Verdana', borderWidth: 1 },
    { id: 'beast',   label: 'Beast',      style: 'karaoke', effect: 'pop',  highlightColor: '#FFD700', baseOpacity: 1.0,  uppercase: true,  fontName: 'Impact',  borderWidth: 3 },
    { id: 'boxed',   label: 'Boxed',      style: 'karaoke', effect: 'box',  highlightColor: '#7C3AED', baseOpacity: 0.85, uppercase: false, fontName: 'Verdana', borderWidth: 2 },
    { id: 'classic', label: 'Classic',    style: 'classic', effect: 'none', highlightColor: '#FFD700', baseOpacity: 1.0,  uppercase: false, fontName: 'Verdana', borderWidth: 2 },
];

const swatchClass = (selected) =>
    `w-6 h-6 rounded-full transition-all ${selected
        ? 'ring-2 ring-[color:var(--color-accent)] ring-offset-2 ring-offset-[color:var(--color-paper-2)]'
        : 'ring-1 ring-[color:var(--color-rule-2)] hover:ring-[color:var(--color-accent)]'}`;

function readSavedStyles(storageKey) {
    try {
        const saved = JSON.parse(localStorage.getItem(storageKey) || '[]');
        return Array.isArray(saved) ? saved.filter((item) => typeof item?.name === 'string' && item.style) : [];
    } catch { return []; }
}

export default function SubtitleModal({ isOpen, onClose, onGenerate, onApplyAll, onRemove, isProcessing, videoUrl, mediaInfo, jobId, clipIndex, existingHook, existingStyle, bulkCount = 0, bulkProgress }) {
    const { user, billingEnabled, loading: authLoading } = useAuth();
    const storageKey = `os_caption_styles:${user?.id || 'local'}`;
    const [styleLibrary, setStyleLibrary] = useState(() => ({ key: storageKey, styles: readSavedStyles(storageKey) }));
    const savedStyles = styleLibrary.key === storageKey ? styleLibrary.styles : readSavedStyles(storageKey);
    const [styleName, setStyleName] = useState('');
    const [styleError, setStyleError] = useState('');
    const current = { ...CAPTION_PRESETS[0], ...captionStyleOptions(existingStyle) };
    const [position, setPosition] = useState(current.position || 'bottom');
    const [fontSize, setFontSize] = useState(current.fontSize);
    const [fontName, setFontName] = useState(current.fontName);
    const [fontColor, setFontColor] = useState(current.fontColor || '#FFFFFF');
    const [highlightColor, setHighlightColor] = useState(current.highlightColor);
    const [borderColor, setBorderColor] = useState(current.borderColor || '#000000');
    const [borderWidth, setBorderWidth] = useState(current.borderWidth);
    const [bgColor, setBgColor] = useState(current.bgColor || '#000000');
    const [bgOpacity, setBgOpacity] = useState(current.bgOpacity ?? 0);
    const [animation, setAnimationState] = useState(current.style === 'karaoke' ? EFFECT_TO_ANIMATION[current.effect] || 'none' : 'none');
    const [showTextEditor, setShowTextEditor] = useState(false);

    // Karaoke (server-side ASS burn) state
    const [style, setStyle] = useState(current.style);
    const [effect, setEffect] = useState(current.effect);
    const [baseOpacity, setBaseOpacity] = useState(current.baseOpacity);
    const [uppercase, setUppercase] = useState(current.uppercase);
    const [reveal, setReveal] = useState(!!current.reveal);
    const [shadow, setShadow] = useState(current.shadow || 0);
    const [oneWord, setOneWord] = useState(current.maxChars === 1);
    const [activePreset, setActivePreset] = useState(existingStyle ? '' : 'default');
    const [maxDuration, setMaxDuration] = useState(current.maxDuration ?? 1.4);
    const [lineLimit, setLineLimit] = useState(current.maxChars ?? null);
    const [maxWords, setMaxWords] = useState(current.maxWords ?? null);

    const setAnimation = (value) => {
        setAnimationState(value);
        if (style === 'karaoke') setEffect(ANIMATION_TO_EFFECT[value] || 'none');
    };

    const applyPreset = (options, id) => {
        const p = { ...CAPTION_PRESETS[0], ...options };
        setActivePreset(id);
        setStyle(p.style);
        setEffect(p.effect);
        setHighlightColor(p.highlightColor);
        setBaseOpacity(p.baseOpacity);
        setUppercase(p.uppercase);
        setFontName(p.fontName);
        setBorderWidth(p.borderWidth);
        setFontColor(p.fontColor || '#FFFFFF');
        setPosition(p.position || 'bottom');
        setBorderColor(p.borderColor || '#000000');
        setBgColor(p.bgColor || '#000000');
        setBgOpacity(p.bgOpacity ?? 0);
        setReveal(!!p.reveal);
        setShadow(p.shadow || 0);
        setOneWord(!!p.oneWord || p.maxChars === 1);
        setFontSize(p.fontSize);
        setMaxDuration(p.maxDuration ?? 1.4);
        setLineLimit(p.maxChars ?? null);
        setMaxWords(p.maxWords ?? null);
        setAnimationState(p.style === 'karaoke' ? (EFFECT_TO_ANIMATION[p.effect] || 'none') : 'none');
    };

    const maxChars = lineLimit ?? lineBudget(fontName, fontSize, oneWord);
    const look = {
        position, fontSize, fontName, fontColor, borderColor, borderWidth, bgColor, bgOpacity,
        style, effect, baseOpacity, uppercase, highlightColor, reveal: !oneWord && reveal,
        shadow, maxChars, maxDuration, maxWords,
    };
    const writeStyles = (next) => {
        try {
            localStorage.setItem(storageKey, JSON.stringify(next));
            setStyleLibrary({ key: storageKey, styles: next });
            setStyleError('');
            return true;
        } catch {
            setStyleError('Could not save styles in this browser.');
            return false;
        }
    };
    const saveStyle = () => {
        const name = styleName.trim();
        if (!name) return;
        if (savedStyles.some((item) => item.name.toLowerCase() === name.toLowerCase())) {
            setStyleError('A style with that name already exists.');
            return;
        }
        if (writeStyles([...savedStyles, { name, style: captionStylePayload(look) }])) {
            setStyleName('');
            setActivePreset(`saved:${name}`);
        }
    };

    // Remotion preview state
    const [captions, setCaptions] = useState([]);
    const [originalCaptions, setOriginalCaptions] = useState([]);
    const [editableText, setEditableText] = useState('');
    const [durationSec, setDurationSec] = useState(30);
    const [captionsLoading, setCaptionsLoading] = useState(false);
    const [useRemotionPreview, setUseRemotionPreview] = useState(false);
    const [captionOverrides, setCaptionOverrides] = useState([]);
    const [captionSpeakers, setCaptionSpeakers] = useState({});
    const [speakersEdited, setSpeakersEdited] = useState(false);
    const [controlsEdited, setControlsEdited] = useState(false);
    const [captionLanguage, setCaptionLanguage] = useState(null);
    const [originalLanguage, setOriginalLanguage] = useState(null);
    const [languageChoices, setLanguageChoices] = useState({});
    const [targetLanguage, setTargetLanguage] = useState('es');
    const [translationBusy, setTranslationBusy] = useState(false);
    const [translationError, setTranslationError] = useState('');
    const [captionPreviewUrl, setCaptionPreviewUrl] = useState(null);
    const [captionPreviewHasHook, setCaptionPreviewHasHook] = useState(false);
    const playerRef = useRef(null);
    const translationRequest = useRef(null);

    // Fetch word-level captions when modal opens
    useEffect(() => {
        if (!isOpen || !jobId || clipIndex === undefined) return;
        const controller = new AbortController();
        translationRequest.current?.abort();
        setTranslationBusy(false);
        setTranslationError('');
        setCaptionsLoading(true);
        apiJson(`/api/clip/${jobId}/${clipIndex}/transcript?preview=1`, { signal: controller.signal })
            .then((data) => {
                if (controller.signal.aborted) return;
                if (data.captions?.length > 0) {
                    setCaptions(data.captions);
                    setOriginalCaptions(data.captions);
                    setEditableText(data.captions.map(c => c.text).join(' '));
                    setDurationSec(data.durationSec || 30);
                    setCaptionOverrides(data.captionOverrides || []);
                    setCaptionSpeakers(data.captionSpeakers || {});
                    setSpeakersEdited(false);
                    setControlsEdited(false);
                    setCaptionLanguage(data.captionLanguage || null);
                    setOriginalLanguage(data.captionLanguage || null);
                    setCaptionPreviewUrl(data.previewUrl ? getApiUrl(data.previewUrl) : null);
                    setCaptionPreviewHasHook(Boolean(data.previewHasHook));
                    setUseRemotionPreview(true);
                } else {
                    setUseRemotionPreview(false);
                }
            })
            .catch(() => { if (!controller.signal.aborted) setUseRemotionPreview(false); })
            .finally(() => { if (!controller.signal.aborted) setCaptionsLoading(false); });
        apiJson('/api/translate/languages', { signal: controller.signal })
            .then((data) => { if (!controller.signal.aborted) setLanguageChoices(data.languages || {}); })
            .catch(() => {});
        return () => {
            controller.abort();
            translationRequest.current?.abort();
        };
    }, [isOpen, jobId, clipIndex]);

    const captionTranslation = async (original = false) => {
        translationRequest.current?.abort();
        const controller = new AbortController();
        translationRequest.current = controller;
        setTranslationBusy(true);
        setTranslationError('');
        try {
            const path = `/api/clip/${jobId}/${clipIndex}`;
            const data = original
                ? await apiJson(`${path}/transcript?original=1`, { signal: controller.signal })
                : await apiJson(`${path}/translate-captions`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    signal: controller.signal,
                    body: JSON.stringify({ target_lang: targetLanguage, format: 'json',
                        words: captionLanguage ? undefined : captions }),
                });
            if (controller.signal.aborted) return;
            if (!data.captions?.length) throw new Error('No caption words were returned.');
            setCaptions(data.captions);
            setEditableText(data.captions.map((word) => word.text).join(' '));
            setCaptionLanguage(original ? null : data.language);
        } catch (error) {
            if (!controller.signal.aborted) {
                setTranslationError(plainError(error, 'Could not translate these captions.'));
            }
        } finally {
            if (!controller.signal.aborted) setTranslationBusy(false);
        }
    };

    const handleTextEdit = (newText) => {
        setEditableText(newText);
        setCaptions((previous) => editCaptionText(previous.length ? previous : originalCaptions, newText, Math.round(durationSec * 1000)));
    };

    const editWord = (index, fields) => {
        const updated = captions.map((caption, i) => i === index ? { ...caption, ...fields } : caption);
        setCaptions(updated);
        setEditableText(updated.map((caption) => caption.text).join(' '));
    };
    const invalidWords = useRemotionPreview && (!captions.length || captions.some((caption) =>
        !caption.text.trim() || caption.startMs < 0 || caption.endMs <= caption.startMs
        || caption.endMs > Math.ceil(durationSec * 1000)));
    const invalidSpeakers = Object.values(captionSpeakers).some(speaker => !speaker.name.trim());

    if (!isOpen) return null;

    // Build subtitle config for Remotion
    const subtitleConfig = {
        captions,
        overrides: captionOverrides,
        speakers: captionSpeakers,
        position,
        maxChars,
        maxWords: maxWords ?? undefined,
        maxDurationMs: maxDuration * 1000,
        style: {
            fontFamily: fontName,
            fontSize: Math.round(fontSize * 0.85 * PREVIEW_PX_PER_UNIT),
            fontColor,
            highlightColor,
            borderColor,
            borderWidth: borderWidth * 1.5,
            bgColor,
            bgOpacity,
            animation,
            mode: style,
            // Karaoke look reflected live in the playable preview.
            baseOpacity: style === 'karaoke' ? baseOpacity : 1,
            uppercase: style === 'karaoke' ? uppercase : false,
            reveal: style === 'karaoke' && reveal,
            shadow: style === 'karaoke' ? shadow : 0,
            // Text on the active-word box: black on a light box, as burned.
            highlightTextColor: captionLuminance(highlightColor) > 0.6 ? '#000000' : fontColor,
        },
    };

    // Fallback: static CSS preview (same as original)
    const bw = Math.max(borderWidth, 0);
    const bc = borderColor;
    const outlineShadow = bw > 0 ? [
        `-${bw}px -${bw}px 0 ${bc}`, `${bw}px -${bw}px 0 ${bc}`,
        `-${bw}px ${bw}px 0 ${bc}`, `${bw}px ${bw}px 0 ${bc}`,
        `0 -${bw}px 0 ${bc}`, `0 ${bw}px 0 ${bc}`,
        `-${bw}px 0 0 ${bc}`, `${bw}px 0 0 ${bc}`,
    ].join(', ') : 'none';

    const fallbackPreviewStyle = {
        fontFamily: fontName,
        color: fontColor,
        fontSize: '20px',
        fontWeight: 'bold',
        maxWidth: '85%',
        padding: '6px 12px',
        borderRadius: '4px',
        textAlign: 'center',
        lineHeight: '1.3',
        ...(bgOpacity > 0
            ? {
                backgroundColor: `${bgColor}${Math.round(bgOpacity * 255).toString(16).padStart(2, '0')}`,
                textShadow: 'none',
            }
            : { textShadow: outlineShadow }
        ),
    };

    return (
        <Modal isOpen={isOpen} onClose={onClose} size="xl" eyebrow="EDITOR · SUBTITLES" title="subtitles" fillHeight>
            <div className="flex min-h-0 flex-1 flex-col gap-4 md:flex-row md:gap-6">
                {/* Left: Preview */}
                <div role="region" aria-label="Caption preview"
                    className="relative flex h-[min(32dvh,18rem)] max-h-[42%] shrink-0 items-center justify-center overflow-hidden rounded-card border border-rule bg-black md:h-full md:max-h-[600px] md:min-w-0 md:flex-1">
                    {captionsLoading ? (
                        <div className="flex items-center gap-2 text-muted">
                            <Loader2 size={16} className="animate-spin" />
                            <span className="text-sm lowercase">Loading preview...</span>
                        </div>
                    ) : useRemotionPreview ? (
                        <RemotionPreview
                            videoUrl={captionPreviewUrl || videoUrl}
                            durationInSeconds={durationSec}
                            width={mediaInfo?.width || 1080}
                            height={mediaInfo?.height || 1920}
                            subtitles={subtitleConfig}
                            hook={captionPreviewHasHook ? null : existingHook || null}
                            playerRef={playerRef}
                        />
                    ) : (
                        <>
                            <video src={videoUrl} className="w-full h-full object-contain opacity-50" muted playsInline />
                            <div className={`absolute w-full px-8 text-center transition-all duration-300 pointer-events-none flex flex-col items-center justify-center
                                ${position === 'top' ? 'top-20' : ''}
                                ${position === 'middle' ? 'top-0 bottom-0' : ''}
                                ${position === 'bottom' ? 'bottom-20' : ''}
                            `}>
                                <span style={fallbackPreviewStyle}>
                                    This is how your subtitles<br/>will appear on the video
                                </span>
                            </div>
                        </>
                    )}
                </div>

                {/* Right: Controls */}
                <div className="flex min-h-0 w-full flex-1 flex-col md:w-80 md:flex-none">
                    <div className="min-h-0 flex-1 space-y-5 overflow-y-auto overscroll-contain custom-scrollbar pr-1">
                        {/* Caption presets (server-side karaoke burn) */}
                        <div>
                            <p className="eyebrow mb-2">Preset</p>
                            <div className="grid grid-cols-3 gap-1.5">
                                {CAPTION_PRESETS.map((p) => (
                                    <button
                                        key={p.id}
                                        onClick={() => applyPreset(p, p.id)}
                                        className={`px-2 py-1.5 rounded-input border text-xs transition-colors flex items-center gap-1.5 justify-center
                                            ${activePreset === p.id
                                                ? 'border-[color:var(--color-accent)] text-ink'
                                                : 'border-rule2 text-muted hover:border-[color:var(--color-accent)]'}`}
                                        title={p.label}
                                    >
                                        <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: p.highlightColor }} />
                                        {p.label}
                                    </button>
                                ))}
                            </div>
                            <div className="mt-3 space-y-2 border-t border-rule pt-3">
                                <label className="eyebrow block" htmlFor={`caption-style-${clipIndex}`}>Save a caption style</label>
                                <div className="flex gap-2">
                                    <input id={`caption-style-${clipIndex}`} className="input-field min-w-0 flex-1 text-sm"
                                        value={styleName} onChange={(e) => { setStyleName(e.target.value); setStyleError(''); }}
                                        placeholder="Style name" maxLength={60} />
                                    <button type="button" className="btn-ghost" onClick={saveStyle} disabled={!styleName.trim()}>Save</button>
                                </div>
                                {styleError && <p className="text-xs text-danger" role="alert">{styleError}</p>}
                                {savedStyles.map(({ name, style: savedStyle }) => (
                                    <div key={name} className="flex items-center gap-2">
                                        <button type="button" className={`btn-ghost min-w-0 flex-1 justify-start ${activePreset === `saved:${name}` ? 'text-brass' : ''}`}
                                            aria-pressed={activePreset === `saved:${name}`}
                                            onClick={() => applyPreset(captionStyleOptions(savedStyle), `saved:${name}`)}>
                                            <span className="truncate">{name}</span>
                                        </button>
                                        <button type="button" className="text-xs text-muted hover:text-danger" aria-label={`Delete ${name}`}
                                            onClick={() => {
                                                if (writeStyles(savedStyles.filter((item) => item.name !== name)) && activePreset === `saved:${name}`) setActivePreset('');
                                            }}>Delete</button>
                                    </div>
                                ))}
                            </div>
                            {style === 'karaoke' && (
                                <div className="mt-3 space-y-3 animate-fade">
                                    <div className="flex items-center justify-between">
                                        <span className="readout">UPPERCASE</span>
                                        <label className="relative inline-flex items-center cursor-pointer">
                                            <input type="checkbox" checked={uppercase} onChange={(e) => setUppercase(e.target.checked)} className="sr-only peer" />
                                            <div className="w-8 h-4 rounded-full bg-paper3 peer-checked:bg-brass transition-colors after:content-[''] after:absolute after:top-0 after:left-0 after:h-4 after:w-4 after:rounded-full after:bg-ink after:transition-all peer-checked:after:translate-x-full"></div>
                                        </label>
                                    </div>
                                    <div>
                                        <div className="flex justify-between mb-1">
                                            <span className="readout">Dim inactive words</span>
                                            <span className="readout">{Math.round(baseOpacity * 100)}%</span>
                                        </div>
                                        <input
                                            type="range"
                                            min="30"
                                            max="100"
                                            value={Math.round(baseOpacity * 100)}
                                            onChange={(e) => setBaseOpacity(parseInt(e.target.value) / 100)}
                                            className="w-full accent-[var(--color-accent)]"
                                        />
                                    </div>
                                </div>
                            )}
                        </div>

                        {/* Position Selector */}
                        <div>
                            <p className="eyebrow mb-2">Position</p>
                            <SegmentedControl
                                options={POSITION_OPTIONS}
                                value={position}
                                onChange={setPosition}
                                size="sm"
                            />
                        </div>

                        {/* Size */}
                        <div>
                            <p className="eyebrow mb-2">Size</p>
                            <SegmentedControl
                                options={SIZE_OPTIONS}
                                value={fontSize}
                                onChange={(size) => { setFontSize(size); setLineLimit(null); }}
                                size="sm"
                            />
                        </div>

                        {style === 'karaoke' && (
                            <div className="space-y-3">
                                <div className="flex items-center justify-between">
                                    <span className="readout">One word at a time</span>
                                    <label className="relative inline-flex items-center cursor-pointer">
                                        <input type="checkbox" checked={oneWord} onChange={(e) => { setOneWord(e.target.checked); setLineLimit(null); }} className="sr-only peer" />
                                        <div className="w-8 h-4 rounded-full bg-paper3 peer-checked:bg-brass transition-colors after:content-[''] after:absolute after:top-0 after:left-0 after:h-4 after:w-4 after:rounded-full after:bg-ink after:transition-all peer-checked:after:translate-x-full"></div>
                                    </label>
                                </div>
                                {!oneWord && (
                                    <div className="flex items-center justify-between">
                                        <span className="readout">Reveal word by word</span>
                                        <label className="relative inline-flex items-center cursor-pointer">
                                            <input type="checkbox" checked={reveal} onChange={(e) => setReveal(e.target.checked)} className="sr-only peer" />
                                            <div className="w-8 h-4 rounded-full bg-paper3 peer-checked:bg-brass transition-colors after:content-[''] after:absolute after:top-0 after:left-0 after:h-4 after:w-4 after:rounded-full after:bg-ink after:transition-all peer-checked:after:translate-x-full"></div>
                                        </label>
                                    </div>
                                )}
                            </div>
                        )}

                        {/* Animation Style (new) */}
                        <div>
                            <p className="eyebrow mb-2">Animation</p>
                            <SegmentedControl
                                options={ANIMATION_OPTIONS}
                                value={animation}
                                onChange={setAnimation}
                                columns={2}
                                size="sm"
                            />
                        </div>

                        {/* Editable Transcript (collapsible) */}
                        {useRemotionPreview && (
                            <div>
                                <button
                                    type="button"
                                    onClick={() => setShowTextEditor(!showTextEditor)}
                                    className="w-full flex items-center justify-between mb-2"
                                >
                                    <span className="eyebrow">Edit text ({captions.length} words)</span>
                                    <span className={`text-muted transition-transform ${showTextEditor ? 'rotate-180' : ''}`}>▾</span>
                                </button>
                                {showTextEditor && (
                                    <div className="space-y-2">
                                    <textarea
                                        aria-label="Caption text"
                                        value={editableText}
                                        onChange={(e) => handleTextEdit(e.target.value)}
                                        rows={5}
                                        dir="auto"
                                        className="input-field resize-none leading-relaxed animate-fade"
                                        placeholder="Edit subtitle text..."
                                    />
                                    <div className="max-h-64 overflow-y-auto space-y-2">
                                        {captions.map((caption, index) => (
                                            <div key={index} className="rounded-input border border-rule p-2 space-y-1">
                                                <label className="block text-xs text-muted">Word {index + 1}
                                                    <input className="input-field mt-1" value={caption.text} dir="auto"
                                                        onChange={(e) => editWord(index, { text: e.target.value })} />
                                                </label>
                                                <div className="grid grid-cols-2 gap-2">
                                                    <label className="text-xs text-muted">Start (s)
                                                        <input type="number" step="0.001" min="0" className="input-field"
                                                            value={caption.startMs / 1000}
                                                            onChange={(e) => editWord(index, { startMs: Math.round(Number(e.target.value) * 1000) })} />
                                                    </label>
                                                    <label className="text-xs text-muted">End (s)
                                                        <input type="number" step="0.001" min="0" max={durationSec} className="input-field"
                                                            value={caption.endMs / 1000}
                                                            onChange={(e) => editWord(index, { endMs: Math.round(Number(e.target.value) * 1000) })} />
                                                    </label>
                                                </div>
                                                <button type="button" className="text-xs text-muted hover:text-danger"
                                                    disabled={captions.length <= 1} onClick={() => {
                                                        const updated = captions.filter((_, i) => i !== index);
                                                        setCaptions(updated);
                                                        setEditableText(updated.map((word) => word.text).join(' '));
                                                    }}>Remove word</button>
                                            </div>
                                        ))}
                                    </div>
                                    </div>
                                )}
                                {invalidWords && <p role="alert" className="text-xs text-danger mt-2">Give each word text and a valid start and end within the clip.</p>}
                            </div>
                        )}

                        {useRemotionPreview && (
                            <CaptionCueControls captions={captions} overrides={captionOverrides} speakers={captionSpeakers}
                                speakerScan={!authLoading && !billingEnabled ? `/api/clip/${jobId}/${clipIndex}/caption-speakers/suggest` : null}
                                maxChars={maxChars} maxWords={maxWords ?? undefined} maxDuration={maxDuration} duration={durationSec}
                                disabled={invalidWords || isProcessing || translationBusy}
                                onChange={(next, speakers) => {
                                    setCaptionOverrides(next);
                                    if (captionSpeakers !== speakers) { setCaptionSpeakers(speakers); setSpeakersEdited(true); }
                                    setControlsEdited(true);
                                }}
                                onPreview={(time) => {
                                    playerRef.current?.seekTo(Math.ceil(time * 30 / 1000));
                                    playerRef.current?.pause();
                                }} />
                        )}
                        {useRemotionPreview && !authLoading && !billingEnabled && !captionLanguage && (
                            <CaptionVocabularyPreview jobId={jobId} clipIndex={clipIndex} captions={captions} overrides={captionOverrides}
                                disabled={invalidWords || isProcessing || translationBusy}
                                onUse={words => { setCaptions(words); setEditableText(words.map(word => word.text).join(' ')); }} />
                        )}
                        {useRemotionPreview && Object.keys(languageChoices).length > 0 && (
                            <details className="rounded-input border border-rule px-3 py-2">
                                <summary className="cursor-pointer text-sm font-medium">Translate captions</summary>
                                <div className="mt-3 space-y-2">
                                    <label className="block text-xs">Caption language
                                        <select className="input-field mt-1" value={targetLanguage} disabled={translationBusy}
                                            onChange={(event) => setTargetLanguage(event.target.value)}>
                                            {Object.entries(languageChoices).map(([code, label]) => <option key={code} value={code}>{label}</option>)}
                                        </select>
                                    </label>
                                    <div className="flex flex-wrap gap-2">
                                        <button type="button" className="btn-ghost text-xs" disabled={translationBusy || invalidWords}
                                            onClick={() => captionTranslation()}>{translationBusy ? 'Translating…' : 'Preview translation'}</button>
                                        {captionLanguage && <button type="button" className="btn-ghost text-xs" disabled={translationBusy}
                                            onClick={() => captionTranslation(true)}>Restore source text</button>}
                                    </div>
                                    {captionLanguage && <p className="text-xs text-muted">{languageChoices[captionLanguage] || captionLanguage} captions. Original audio.</p>}
                                    {translationError && <p className="text-xs text-danger" role="alert">{translationError}</p>}
                                </div>
                            </details>
                        )}

                        <label className="block">
                            <span className="eyebrow block mb-2">Maximum words per caption</span>
                            <select className="input-field" value={maxWords ?? ''}
                                onChange={(e) => setMaxWords(e.target.value ? Number(e.target.value) : null)}>
                                <option value="">Automatic</option>
                                {Array.from({ length: 12 }, (_, i) => i + 1).map((count) => <option key={count} value={count}>{count}</option>)}
                            </select>
                        </label>

                        {/* Font Family */}
                        <div>
                            <p className="eyebrow mb-2">Font</p>
                            <select
                                value={fontName}
                                onChange={(e) => { setFontName(e.target.value); setLineLimit(null); }}
                                className="input-field"
                            >
                                {FONT_OPTIONS.map((f) => (
                                    <option key={f.value} value={f.value} style={{ fontFamily: f.value }}>{f.label}</option>
                                ))}
                            </select>
                        </div>

                        {/* Text Color */}
                        <div>
                            <p className="eyebrow mb-2">Text color</p>
                            <div className="flex flex-wrap items-center gap-2.5">
                                {COLOR_PRESETS.map((c) => (
                                    <button
                                        key={c.color}
                                        onClick={() => setFontColor(c.color)}
                                        className={swatchClass(fontColor === c.color)}
                                        style={{ backgroundColor: c.color }}
                                        title={c.label}
                                    />
                                ))}
                                <label className="w-6 h-6 rounded-full border border-dashed border-rule2 cursor-pointer flex items-center justify-center hover:border-brass transition-colors overflow-hidden relative" title="Custom color">
                                    <span className="text-xs text-muted leading-none">+</span>
                                    <input type="color" value={fontColor} onChange={(e) => setFontColor(e.target.value)} className="absolute inset-0 opacity-0 cursor-pointer" />
                                </label>
                            </div>
                        </div>

                        {/* Highlight Color (new) */}
                        <div>
                            <p className="eyebrow mb-2">Highlight</p>
                            <div className="flex flex-wrap items-center gap-2.5">
                                {HIGHLIGHT_PRESETS.map((c) => (
                                    <button
                                        key={c.color}
                                        onClick={() => setHighlightColor(c.color)}
                                        className={swatchClass(highlightColor === c.color)}
                                        style={{ backgroundColor: c.color }}
                                        title={c.label}
                                    />
                                ))}
                            </div>
                        </div>

                        {/* Border / Outline */}
                        <div>
                            <p className="eyebrow mb-2">Border</p>
                            <div className="flex items-center gap-3">
                                <label className="relative w-8 h-8 rounded-input border border-rule2 cursor-pointer overflow-hidden shrink-0" title="Border color">
                                    <div className="w-full h-full" style={{ backgroundColor: borderColor }} />
                                    <input type="color" value={borderColor} onChange={(e) => setBorderColor(e.target.value)} className="absolute inset-0 opacity-0 cursor-pointer" />
                                </label>
                                <div className="flex-1">
                                    <input
                                        type="range"
                                        min="0"
                                        max="5"
                                        value={borderWidth}
                                        onChange={(e) => setBorderWidth(parseInt(e.target.value))}
                                        className="w-full accent-[var(--color-accent)]"
                                    />
                                    <div className="flex justify-between">
                                        <span className="readout">None</span>
                                        <span className="readout">Thick</span>
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* Background Box */}
                        <div>
                            <div className="flex items-center justify-between mb-2">
                                <p className="eyebrow">Background</p>
                                <label className="relative inline-flex items-center cursor-pointer">
                                    <input type="checkbox" checked={bgOpacity > 0} onChange={(e) => setBgOpacity(e.target.checked ? 0.5 : 0)} className="sr-only peer" />
                                    <div className="w-8 h-4 rounded-full bg-paper3 peer-checked:bg-brass transition-colors after:content-[''] after:absolute after:top-0 after:left-0 after:h-4 after:w-4 after:rounded-full after:bg-ink after:transition-all peer-checked:after:translate-x-full"></div>
                                </label>
                            </div>
                            {bgOpacity > 0 && (
                                <div className="space-y-3 animate-fade">
                                    <div className="flex items-center gap-3">
                                        <label className="relative w-8 h-8 rounded-input border border-rule2 cursor-pointer overflow-hidden shrink-0" title="Background color">
                                            <div className="w-full h-full" style={{ backgroundColor: bgColor }} />
                                            <input type="color" value={bgColor} onChange={(e) => setBgColor(e.target.value)} className="absolute inset-0 opacity-0 cursor-pointer" />
                                        </label>
                                        <div className="flex-1">
                                            <input
                                                type="range"
                                                min="10"
                                                max="100"
                                                value={Math.round(bgOpacity * 100)}
                                                onChange={(e) => setBgOpacity(parseInt(e.target.value) / 100)}
                                                className="w-full accent-[var(--color-accent)]"
                                            />
                                            <div className="flex justify-between">
                                                <span className="readout">Transparent</span>
                                                <span className="readout">{Math.round(bgOpacity * 100)}%</span>
                                            </div>
                                        </div>
                                    </div>
                                </div>
                            )}
                        </div>
                    </div>

                    <div className="mt-5 shrink-0 space-y-2">
                        {(() => {
                            // Text edits must survive the server render path too
                            // (issue #69): send the edited words whenever the text
                            // differs from what the transcript produced.
                            const textEdited = originalCaptions.length > 0
                                && JSON.stringify(captions) !== JSON.stringify(originalCaptions);
                            const languageChanged = captionLanguage !== originalLanguage;
                            const forceServer = controlsEdited || captionOverrides.length > 0 || Object.keys(captionSpeakers).length > 0
                                || textEdited || languageChanged || Boolean(captionLanguage);
                            const styleOptions = {
                                ...look,
                                // Remotion data
                                remotion: useRemotionPreview && !activePreset.startsWith('saved:') ? subtitleConfig : null,
                                captions: textEdited || languageChanged ? captions : null,
                                captionOverrides: controlsEdited ? captionOverrides : undefined,
                                captionSpeakers: speakersEdited ? captionSpeakers : undefined,
                                captionLanguage: languageChanged ? captionLanguage : undefined,
                                forceServer,
                            };
                            const bulkRunning = bulkProgress?.running;
                            return (
                                <>
                                    <div className="flex gap-2">
                                        <button onClick={onClose} className="btn-ghost">
                                            cancel
                                        </button>
                                        <button
                                            onClick={() => onGenerate(styleOptions)}
                                            disabled={isProcessing || invalidWords || invalidSpeakers || translationBusy}
                                            className="btn-primary flex-1"
                                        >
                                            {(isProcessing && !bulkRunning) && <Loader2 size={16} className="animate-spin text-brassink" />}
                                            {(isProcessing && !bulkRunning) ? 'generating...' : 'apply to this clip'}
                                        </button>
                                    </div>
                                    {invalidSpeakers && <p role="alert" className="text-xs text-danger">Enter a name for each caption speaker.</p>}
                                    {onApplyAll && bulkCount > 1 && (
                                        <button
                                            onClick={() => onApplyAll({ ...styleOptions, captions: null })}
                                            disabled={isProcessing}
                                            className="btn-ghost w-full flex items-center justify-center gap-2"
                                        >
                                            {bulkRunning
                                                ? <><Loader2 size={16} className="animate-spin" />applying to all… {bulkProgress.current}/{bulkProgress.total}</>
                                                : `apply this style to all ${bulkCount} clips`}
                                        </button>
                                    )}
                                    {/* Clips ship captioned by default, so the way
                                        out has to be here — otherwise a user who
                                        doesn't want captions is stuck with them. */}
                                    {onRemove && (
                                        <button
                                            onClick={onRemove}
                                            disabled={isProcessing}
                                            className="text-xs text-muted underline underline-offset-2 lowercase hover:text-ink2 disabled:opacity-50"
                                        >
                                            remove captions from this clip
                                        </button>
                                    )}
                                </>
                            );
                        })()}
                    </div>
                </div>
            </div>
        </Modal>
    );
}
