import { useCallback, useEffect, useRef, useState } from 'react';
import { Play, Plus, Trash2, Upload } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import { roundBrollTime as milliseconds } from '../lib/brollTimeline';
import { plainError } from '../lib/errors';

const DEFAULT_VOLUME = 0.35;
const CUSTOM_SOUND = 'custom_sound';
const MIN_SOUND_SECONDS = 0.2;
const PREVIEW_FILTERS = {
    color_pop: 'contrast(1.08) saturate(1.3)',
    bw_moment: 'grayscale(1)',
};

function sourceAtPlayhead(segments, playhead) {
    let elapsed = 0;
    for (const segment of segments) {
        const length = segment.end - segment.start;
        if (playhead < elapsed + length) return milliseconds(segment.start + Math.max(0, playhead - elapsed));
        elapsed += length;
    }
    return null;
}

function cuePosition(segments, time, minimum) {
    if (time == null) return null;
    let elapsed = 0;
    for (const { start, end } of segments) {
        if (time >= start && milliseconds(end - time) >= minimum) return milliseconds(elapsed + time - start);
        elapsed += end - start;
    }
    return null;
}

export default function CueEffectsEditor({
    jobId, clipIndex, cues = [], setCues, catalog = [], maxCues = 12, audioAssets = [], setAudioAssets, segments, playhead, selectedWord,
    videoUrl, getPreviewTime, seek, disabled,
}) {
    const [selectedKind, setSelectedKind] = useState('');
    const [visual, setVisual] = useState(null);
    const [error, setError] = useState('');
    const [uploading, setUploading] = useState(false);
    const uploadInput = useRef(null);
    const previewAudio = useRef(null);
    const previewTimer = useRef(null);
    const previewId = useRef(0);
    const vignetteRef = useRef(null);
    const wipeRef = useRef(null);
    const effects = [...catalog.map((effect) => ({ ...effect, key: effect.kind })),
        ...audioAssets.filter((asset) => asset.duration >= MIN_SOUND_SECONDS).map((asset) => ({
            key: `${CUSTOM_SOUND}:${asset.id}`, kind: CUSTOM_SOUND, label: asset.name, category: 'Sound effect',
            asset_id: asset.id, url: asset.url, duration: Math.min(0.8, asset.duration),
            min_duration: MIN_SOUND_SECONDS, max_duration: Math.min(2, asset.duration),
        }))];
    const selected = effects.find((effect) => effect.key === selectedKind) || effects[0];
    const atPlayhead = sourceAtPlayhead(segments, playhead);
    const atWord = selectedWord?.s ?? null;
    const canAdd = !disabled && cues.length < maxCues;

    const stopAudio = useCallback(() => {
        clearTimeout(previewTimer.current);
        previewAudio.current?.pause();
        previewAudio.current = null;
    }, []);

    useEffect(() => stopAudio, [stopAudio]);

    if (!selected) return null;

    const change = (index, patch) => setCues(cues.map((cue, i) => i === index ? { ...cue, ...patch } : cue));
    async function upload(event) {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (!file || uploading) return;
        if (file.size > 40 * 1024 * 1024) { setError('Choose audio up to 40 MB.'); return; }
        setUploading(true);
        setError('');
        stopAudio();
        try {
            const data = new FormData();
            data.set('file', file);
            const asset = await apiJson(`/api/clip/${jobId}/${clipIndex}/music/assets`, { method: 'POST', body: data });
            setAudioAssets((previous) => [...previous, asset]);
            if (asset.duration >= MIN_SOUND_SECONDS) setSelectedKind(`${CUSTOM_SOUND}:${asset.id}`);
            else setError('Choose a sound at least 0.2 seconds long.');
        } catch (failure) {
            setError(plainError(failure, 'Could not upload the sound.'));
        } finally {
            setUploading(false);
        }
    }

    const add = (time) => {
        if (!canAdd || cuePosition(segments, time, selected.min_duration) == null) return;
        setCues([...cues, {
            kind: selected.kind, source_time: milliseconds(time), duration: selected.duration, volume: DEFAULT_VOLUME,
            ...(selected.asset_id ? { asset_id: selected.asset_id } : {}),
        }]);
    };

    const preview = async (cue, effect, clipTime = playhead) => {
        stopAudio();
        setError('');
        setVisual(null);
        if (effect.category === 'Sound effect') {
            const audio = new Audio(getApiUrl(effect.url || `/api/clip-cues/sounds/${effect.kind}`));
            previewAudio.current = audio;
            audio.volume = cue.volume;
            try {
                await audio.play();
                if (previewAudio.current === audio) previewTimer.current = setTimeout(stopAudio, cue.duration * 1000);
            } catch {
                if (previewAudio.current === audio) setError('Could not play this sound effect.');
            }
        } else if (videoUrl) {
            previewId.current += 1;
            setVisual({
                kind: effect.kind, duration: cue.duration, id: previewId.current,
                time: getPreviewTime(clipTime) ?? getPreviewTime(playhead) ?? 0,
            });
        }
    };

    const animatePreview = (event) => {
        const video = event.currentTarget;
        const duration = visual.duration * 1000;
        if (visual.kind === 'dip_to_black') {
            video.animate([{ filter: 'brightness(1)' }, { filter: 'brightness(0)' }, { filter: 'brightness(1)' }], duration);
        } else if (visual.kind === 'dip_to_white') {
            wipeRef.current?.animate([{ opacity: 0 }, { opacity: 1 }, { opacity: 0 }], duration);
        } else if (visual.kind === 'wipe_left') {
            wipeRef.current?.animate([{ transform: 'translateX(100%)' }, { transform: 'translateX(-100%)' }], duration);
        } else if (visual.kind === 'vignette') {
            vignetteRef.current?.animate([{ opacity: 1 }, { opacity: 1 }], duration);
        } else {
            const filter = PREVIEW_FILTERS[visual.kind];
            if (filter) video.animate([{ filter }, { filter }], duration);
        }
    };

    return (
        <section aria-label="Timed effects" className="space-y-2 border-t border-rule pt-3">
            <div className="flex items-center justify-between gap-2">
                <p className="eyebrow">Timed effects</p>
                <span className="readout">{cues.length}/{maxCues}</span>
            </div>
            <label className="block">
                <span className="sr-only">Choose an effect</span>
                <select value={selected.key} disabled={disabled} className="input-field py-1.5"
                    onChange={(event) => { setSelectedKind(event.target.value); stopAudio(); setVisual(null); }}>
                    {['Sound effect', 'Transition', 'Video effect'].map((category) => (
                        <optgroup key={category} label={category}>
                            {effects.filter((effect) => effect.category === category).map((effect) => (
                                <option key={effect.key} value={effect.key}>{effect.label}</option>
                            ))}
                        </optgroup>
                    ))}
                </select>
            </label>
            {setAudioAssets && <>
                <button type="button" className="btn-ghost py-1 text-xs" disabled={disabled || uploading}
                    onClick={() => uploadInput.current?.click()}><Upload size={13} /> {uploading ? 'Uploading…' : 'Upload cue audio'}</button>
                <input type="file" ref={uploadInput} className="hidden" accept=".mp3,.wav,.m4a,.ogg,.flac"
                    aria-label="Upload cue audio" onChange={upload} />
                {selected.kind === CUSTOM_SOUND && <p className="text-xs text-muted">Use up to the first two seconds of this track.</p>}
            </>}
            <div className="flex flex-wrap gap-1.5">
                <button type="button" className="btn-ghost py-1 text-xs" onClick={() => add(atPlayhead)}
                    disabled={!canAdd || cuePosition(segments, atPlayhead, selected.min_duration) == null}>
                    <Plus size={13} /> at playhead
                </button>
                <button type="button" className="btn-ghost py-1 text-xs" onClick={() => add(atWord)}
                    disabled={!canAdd || cuePosition(segments, atWord, selected.min_duration) == null}>
                    <Plus size={13} /> at selected word
                </button>
                <button type="button" className="btn-ghost py-1 text-xs"
                    onClick={() => preview({ volume: DEFAULT_VOLUME, duration: selected.duration }, selected)}
                    disabled={disabled || (!videoUrl && selected.category !== 'Sound effect')}>
                    <Play size={13} /> preview effect
                </button>
            </div>
            {error && <p role="alert" className="text-danger text-xs">{error}</p>}
            {visual && (
                <div className="relative mx-auto max-w-36 overflow-hidden rounded-input bg-black">
                    <video key={visual.id} src={videoUrl} muted playsInline preload="auto" aria-label="Timed video effect preview"
                        className="block h-32 w-full object-contain"
                        onLoadedData={(event) => {
                            const video = event.currentTarget;
                            const when = Math.max(0, Math.min(visual.time, video.duration - 0.01));
                            if (when > 0) video.currentTime = when;
                            else animatePreview(event);
                        }}
                        onSeeked={animatePreview}
                        onError={() => {
                            setVisual(null);
                            setError('Could not preview this frame.');
                        }} />
                    {visual.kind === 'vignette' && (
                        <div ref={vignetteRef} className="pointer-events-none absolute inset-0 opacity-0"
                            style={{ boxShadow: 'inset 0 0 28px 10px black' }} />
                    )}
                    {['dip_to_white', 'wipe_left'].includes(visual.kind) && <div ref={wipeRef}
                        className={`pointer-events-none absolute inset-0 bg-white ${visual.kind === 'dip_to_white' ? 'opacity-0' : 'translate-x-full'}`} />}
                </div>
            )}
            {cues.map((cue, index) => {
                const key = cue.kind === CUSTOM_SOUND ? `${CUSTOM_SOUND}:${cue.asset_id}` : cue.kind;
                const effect = effects.find((item) => item.key === key);
                if (!effect) return <div key={index} className="flex items-center justify-between text-xs text-muted">
                    <span>Unavailable cue</span>
                    <button type="button" className="btn-ghost py-1 text-xs" disabled={disabled}
                        onClick={() => setCues(cues.filter((_item, i) => i !== index))}>Remove</button>
                </div>;
                const time = cuePosition(segments, cue.source_time, effect.min_duration);
                return (
                    <div key={index} className="space-y-2 rounded-input border border-rule px-2.5 py-2">
                        <div className="flex flex-wrap items-center gap-2">
                            <span className="mr-auto text-xs text-ink">{effect.label}</span>
                            {time == null ? <span className="text-xs text-muted">outside this cut</span> : (
                                <button type="button" onClick={() => seek?.(time)} disabled={!seek || disabled}
                                    className="readout px-1.5 py-1">{time.toFixed(2)}s</button>
                            )}
                            <button type="button" onClick={() => preview(cue, effect, time ?? playhead)}
                                disabled={disabled || (!videoUrl && effect.category !== 'Sound effect')}
                                className="p-1 text-muted hover:text-ink" aria-label={`Preview ${effect.label}`}>
                                <Play size={13} />
                            </button>
                            <button type="button" disabled={disabled} aria-label={`Remove ${effect.label}`}
                                className="p-1 text-muted hover:text-danger"
                                onClick={() => setCues(cues.filter((_item, i) => i !== index))}>
                                <Trash2 size={13} />
                            </button>
                        </div>
                        <label className="flex items-center gap-2 text-xs text-muted">
                            <span>Duration · {cue.duration.toFixed(2)}s</span>
                            <input type="range" className="min-w-0 flex-1 accent-brass" disabled={disabled}
                                min={effect.min_duration} max={effect.max_duration} step={0.01} value={cue.duration}
                                onChange={(event) => change(index, { duration: Number(event.target.value) })} />
                        </label>
                        {effect.category === 'Sound effect' && (
                            <label className="flex items-center gap-2 text-xs text-muted">
                                <span>Volume · {Math.round(cue.volume * 100)}%</span>
                                <input type="range" className="min-w-0 flex-1 accent-brass" disabled={disabled}
                                    min={0} max={1} step={0.01} value={cue.volume}
                                    onChange={(event) => change(index, { volume: Number(event.target.value) })} />
                            </label>
                        )}
                    </div>
                );
            })}
        </section>
    );
}
