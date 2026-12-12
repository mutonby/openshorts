// The quick form: what the user picks, and the generation settings it stands for.
// Every advanced setting still exists; this only decides them.

export const CLIP_COUNTS = [1, 3, 5, 10];
export const MAX_CLIPS = 60;
export const LENGTHS = [[10, 15], [15, 30], [30, 45], [45, 60]];

// framing: see FRAMING_OPTIONS in MediaInput.jsx.
export const CONTENT_PRESETS = [
    { id: 'gaming', label: 'Gaming highlights', type: 'gaming', framing: 'gameplay', hint: 'Watches the footage for crashes, escapes, wins and fails.' },
    { id: 'gamingfunny', label: 'Funny gaming moments', type: 'gamingfunny', framing: 'gameplay', hint: 'Glitches, bad luck and things going wrong.' },
    { id: 'streamer', label: 'Streamer reactions', type: 'streamer', framing: 'streamer', hint: 'Facecam on top, the game below, built around the reaction.' },
    { id: 'cinematic', label: 'Cinematic gaming', type: 'cinematic', framing: 'motion', hint: 'Scenery and big shots, left uncut.' },
    { id: 'podcast', label: 'Podcast highlights', type: 'podcast', framing: 'auto', hint: 'Complete answers and stories, chosen from what is said.' },
    { id: 'general', label: 'General viral clips', type: null, framing: 'auto', hint: 'For everything else.' },
    { id: 'custom', label: 'Custom', type: null, framing: 'auto', hint: 'Describe the moments you want.' },
];

export const FORMATS = [
    { value: 'vertical', label: '9:16' },
    { value: 'square', label: '1:1' },
    { value: 'horizontal', label: '16:9' },
];

export const DEFAULTS = {
    count: 5, customCount: '', length: 1, minSeconds: '', maxSeconds: '', content: 'gaming', brief: '',
    format: 'vertical', quality: '1080p', captions: true, titles: true, rights: '', campaignId: '',
};

const whole = (value) => (/^\d+$/.test(String(value)) ? Number(value) : NaN);

export function chosenCount(form) {
    return form.count === 'custom' ? whole(form.customCount) : form.count;
}

export function chosenLength(form) {
    return form.length === 'custom' ? [whole(form.minSeconds), whole(form.maxSeconds)] : LENGTHS[form.length];
}

// The first thing wrong with the form, or ''.
export function problem(form) {
    const count = chosenCount(form);
    if (!(count >= 1 && count <= MAX_CLIPS)) return `Enter a number of clips from 1 to ${MAX_CLIPS}.`;
    const [min, max] = chosenLength(form);
    if (!(min >= 5) || !(max <= 600)) return 'Enter a shortest length of at least 5 seconds and a longest of up to 600.';
    if (max < min + 5) return 'The longest clip must be at least 5 seconds longer than the shortest.';
    if (form.content === 'custom' && !form.brief.trim()) return 'Describe the moments you want.';
    return '';
}

// Settings for App's handleProcess. The source and the attestation are added by the form.
export function generationSettings(form, campaign = null) {
    const preset = CONTENT_PRESETS.find(({ id }) => id === form.content) || CONTENT_PRESETS[0];
    const [min, max] = chosenLength(form);
    const game = ['gameplay', 'streamer', 'motion'].includes(preset.framing);
    return {
        targetClips: chosenCount(form),
        clipMinSeconds: min,
        clipMaxSeconds: max,
        contentType: preset.type,
        momentBrief: preset.id === 'custom' ? form.brief.trim() : null,
        outputFormat: form.format,
        exportResolution: form.quality,
        framingMethod: form.format === 'horizontal' ? null : preset.framing,
        captions: form.captions,
        autoHook: form.titles,
        viralEdit: game ? true : null,
        reviewCandidates: false,
        campaignId: campaign?.id || null,
        sourceRights: form.rights || null,
    };
}

// What a campaign decides for the form. The user can still change it; the
// export is checked against the campaign's own rules.
export function campaignDefaults(campaign) {
    const { settings } = campaign;
    const low = settings.min_seconds ?? 15;
    const high = settings.max_seconds ?? low + 15;
    const length = LENGTHS.findIndex(([min, max]) => min === low && max === high);
    return {
        campaignId: campaign.id,
        content: CONTENT_PRESETS.find(({ type }) => type === (settings.content_type || null))?.id || 'general',
        format: settings.output_format,
        captions: settings.burn_captions,
        ...(length >= 0 ? { length } : { length: 'custom', minSeconds: String(low), maxSeconds: String(high) }),
    };
}

// What carries a gaming moment (gaming_moments.KINDS on the server). Anything
// else, or an older clip without one, shows nothing.
export const MOMENT_KINDS = {
    action: 'Action', funny: 'Funny', reaction: 'Reaction', unexpected: 'Unexpected', skill: 'Skill', cinematic: 'Cinematic',
};

export function momentKind(clip) {
    return MOMENT_KINDS[clip?.moment?.kind] || '';
}

// Whether a finished clip can be swapped for another moment the video already
// gave (regenerate.py): a self-hosted job with moments left in reserve.
export function canReplace(results, localMode) {
    return Boolean(localMode && Number(results?.reserve_left) > 0);
}
