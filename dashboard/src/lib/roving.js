// Arrow-key movement in a radio group (components/ui/SegmentedControl.jsx):
// the next option that is not disabled, wrapping around; -1 when none is.
export function nextEnabledIndex(options, from, step) {
    const list = Array.isArray(options) ? options : [];
    const count = list.length;
    if (!count || !step) return -1;
    let at = Number.isInteger(from) && from >= 0 && from < count ? from : (step > 0 ? -1 : count);
    for (let tried = 0; tried < count; tried += 1) {
        at = (at + step + count) % count;
        if (!list[at]?.disabled) return at;
    }
    return -1;
}

// The one option of a radio group reachable with Tab: the chosen one, else
// the first that is not disabled.
export function tabStopIndex(options, isActive) {
    const list = Array.isArray(options) ? options : [];
    const chosen = list.findIndex((option) => !option?.disabled && isActive(option.value));
    if (chosen >= 0) return chosen;
    return list.findIndex((option) => !option?.disabled);
}
