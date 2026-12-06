// Shared hook style, position, and state helpers (mirrors hooks.py).

export const HOOK_STYLES = [
    { value: 'pill', label: 'Pills', box: 'rgba(255,255,255,0.98)', text: '#000', sans: true },
    { value: 'classic', label: 'Classic', box: 'rgba(255,255,255,0.94)', text: '#000' },
    { value: 'dark', label: 'Dark', box: 'rgba(18,18,20,0.92)', text: '#fff' },
    { value: 'yellow', label: 'Yellow', box: 'rgba(255,214,0,0.96)', text: '#000' },
    { value: 'red', label: 'Red', box: 'rgba(220,38,38,0.96)', text: '#fff' },
    { value: 'outline', label: 'Outline', box: 'transparent', text: '#fff', outline: true },
    { value: 'outline_yellow', label: 'Outline+', box: 'transparent', text: '#FFD600', outline: true },
    { value: 'snapbar', label: 'Snap Bar', box: 'rgba(0,0,0,0.72)', text: '#fff', fullWidthBar: true },
];

export const POSITION_OPTIONS = [
    { value: 'top', label: 'top' },
    { value: 'center', label: 'center' },
    { value: 'bottom', label: 'bottom' },
];

export const SNAPBAR_POSITION_OPTIONS = [
    { value: 'top', label: 'top' },
    { value: 'top-middle', label: 'top-middle' },
    { value: 'middle', label: 'middle' },
];

export const styleFont = (st) => (st === 'pill' || st === 'snapbar' ? 'montserrat' : 'serif');

export function normalizePositionForStyle(position, style) {
    if (style === 'snapbar') {
        if (position === 'center') return 'middle';
        if (position === 'top' || position === 'top-middle' || position === 'middle') {
            return position;
        }
        return 'top';
    }
    if (position === 'middle') return 'center';
    if (position === 'top-middle') return 'top';
    if (position === 'top' || position === 'center' || position === 'bottom') {
        return position;
    }
    return 'top';
}

export function getPositionOptionsForStyle(style) {
    return style === 'snapbar' ? SNAPBAR_POSITION_OPTIONS : POSITION_OPTIONS;
}

export function resolveInitialHookState({ initialText, initialHook, prefs }) {
    const style = initialHook?.style || prefs?.style || 'pill';
    const rawPosition = initialHook?.position || prefs?.position || 'top';
    const position = normalizePositionForStyle(rawPosition, style);
    return {
        text: initialHook?.text || initialText || 'POV: You are using the viral hook feature',
        style,
        position,
        font: initialHook?.font ?? prefs?.font ?? null,
        size: initialHook?.size || prefs?.size || 'M',
        entranceAnimation: initialHook?.entranceAnimation || prefs?.entranceAnimation || 'spring',
        displayDuration: initialHook?.duration_seconds || initialHook?.displayDurationSec || 5,
    };
}
