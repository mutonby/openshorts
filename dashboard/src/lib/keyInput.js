// What the Gemini key box's button does (components/KeyInput.jsx).
//   'set'    a new key was typed;
//   'remove' the field was emptied while a key is saved: forget it (G-11);
//   'ready'  the saved key is shown unchanged;
//   'none'   nothing saved and nothing typed.
export function keyInputAction(typed, saved) {
    const value = typeof typed === 'string' ? typed.trim() : '';
    const current = typeof saved === 'string' ? saved.trim() : '';
    if (!value) return current ? 'remove' : 'none';
    return value === current ? 'ready' : 'set';
}
