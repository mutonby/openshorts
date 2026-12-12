// The creation-preset library (components/CreationPresetPicker.jsx) after a
// saved entry is deleted: built-in recipes stay, the entry leaves the list.
export function presetsAfterDelete(library, id) {
    const value = library && typeof library === 'object' ? library : {};
    return {
        ...value,
        built_in: Array.isArray(value.built_in) ? value.built_in : [],
        saved: (Array.isArray(value.saved) ? value.saved : []).filter((entry) => entry && entry.id !== id),
    };
}

// Lists are lists, whatever the server answered.
export function normalisePresets(library) {
    return presetsAfterDelete(library, undefined);
}
