// Keyboard focus for full-screen overlays that are not a native <dialog>
// (the clip editor, the mobile nav drawer): focus moves in when they open,
// Tab and Shift+Tab stay inside, and focus returns where it was on close.
import { useEffect } from 'react';

const FOCUSABLE = [
    'a[href]', 'button:not([disabled])', 'input:not([disabled]):not([type="hidden"])',
    'select:not([disabled])', 'textarea:not([disabled])', 'summary',
    '[tabindex]:not([tabindex="-1"])', 'video[controls]', '[contenteditable="true"]',
].join(',');

/** Where Tab goes among `count` stops from `current` (-1 = focus is outside). */
export function nextFocusIndex(count, current, backwards) {
    if (!(count > 0)) return -1;
    if (current < 0 || current >= count) return backwards ? count - 1 : 0;
    if (backwards) return current === 0 ? count - 1 : current - 1;
    return current === count - 1 ? 0 : current + 1;
}

/** Keys that a focused control handles itself (Space presses a button). */
export function controlOwnsKey(target) {
    if (!target || typeof target.closest !== 'function') return false;
    return Boolean(target.closest(
        'button, a[href], summary, select, textarea, input, video[controls], audio[controls], [contenteditable="true"], '
        + '[role="button"], [role="checkbox"], [role="radio"], [role="switch"], [role="tab"], [role="slider"], [role="menuitem"]',
    ));
}

export function useFocusTrap(ref, active = true) {
    useEffect(() => {
        if (!active || typeof document === 'undefined') return undefined;
        const previous = document.activeElement;
        const stops = () => {
            const root = ref.current;
            if (!root) return [];
            return [...root.querySelectorAll(FOCUSABLE)].filter((el) => el.getClientRects().length > 0);
        };
        const enter = () => {
            const root = ref.current;
            if (!root || root.contains(document.activeElement)) return;
            const first = stops()[0];
            if (first) first.focus({ preventScroll: true });
            else {
                if (!root.hasAttribute('tabindex')) root.setAttribute('tabindex', '-1');
                root.focus({ preventScroll: true });
            }
        };
        // After the overlay's first paint, so its controls exist.
        const timer = setTimeout(enter, 0);
        const onKey = (event) => {
            if (event.key !== 'Tab' || event.defaultPrevented) return;
            // A native modal <dialog> opened on top manages its own focus.
            if (document.querySelector('dialog[open]')) return;
            const list = stops();
            if (!list.length) { event.preventDefault(); return; }
            const at = list.indexOf(document.activeElement);
            const edge = event.shiftKey ? at <= 0 : at === list.length - 1;
            if (at === -1 || edge) {
                event.preventDefault();
                list[nextFocusIndex(list.length, at, event.shiftKey)].focus();
            }
        };
        document.addEventListener('keydown', onKey);
        return () => {
            clearTimeout(timer);
            document.removeEventListener('keydown', onKey);
            if (previous instanceof HTMLElement && previous.isConnected) previous.focus({ preventScroll: true });
        };
    }, [ref, active]);
}
