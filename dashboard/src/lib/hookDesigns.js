export const DEFAULT_HOOK_DESIGN = {
    shape: 'pill',
    text_color: '#000000',
    background_color: '#FFFFFF',
    outline_color: '#000000',
    outline_width: 0,
    corner_radius: 24,
    text_case: 'as_written',
};

const storageKey = (userId) => `os_hook_designs:${userId || 'local'}`;
const generationKey = (userId) => `os_generation_hook_design:${userId || 'local'}`;

export const hookProfile = (item) => ({
    design: { ...DEFAULT_HOOK_DESIGN, ...item?.design },
    style: item?.style || 'pill',
    font: item?.font || null,
    size: item?.size || 'M',
    position: item?.position || 'auto',
});

export function readHookDesigns(userId) {
    try {
        const items = JSON.parse(localStorage.getItem(storageKey(userId)) || '[]');
        return Array.isArray(items)
            ? items.filter((item) => typeof item?.name === 'string' && item.design?.shape)
            : [];
    } catch { return []; }
}

export function writeHookDesigns(userId, items) {
    try {
        localStorage.setItem(storageKey(userId), JSON.stringify(items));
        return true;
    } catch { return false; }
}

export function readGenerationHookDesign(userId) {
    try {
        return hookProfile(JSON.parse(localStorage.getItem(generationKey(userId)) || 'null'));
    } catch { return hookProfile(); }
}

export function storeGenerationHookDesign(userId, profile) {
    try { localStorage.setItem(generationKey(userId), JSON.stringify(profile)); } catch { /* private mode */ }
}
