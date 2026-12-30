// What the app needs before any other module runs, for browsers that lack it.
// Imported first in main.jsx.

// With site data blocked, reading window.localStorage throws and takes the whole
// screen down. Storage in memory instead: it lasts as long as the tab.
export function memoryStorage() {
  const data = new Map();
  return {
    get length() { return data.size; },
    key: (i) => [...data.keys()][i] ?? null,
    getItem: (k) => data.get(String(k)) ?? null,
    setItem: (k, v) => { data.set(String(k), String(v)); },
    removeItem: (k) => { data.delete(String(k)); },
    clear: () => data.clear(),
  };
}

// The in-browser renderer creates Intl.Segmenter while it loads, so without it the
// app never opens (Chrome before 87, Firefox before 125). Splitting by code point and by
// space is enough for captions.
export class BasicSegmenter {
  constructor(_locale, { granularity = 'grapheme' } = {}) {
    this.granularity = granularity;
  }

  segment(input) {
    const text = String(input);
    const parts = this.granularity === 'grapheme' ? Array.from(text) : text.match(/\s+|\S+/g) || [];
    let index = 0;
    return parts.map((segment) => {
      const part = { segment, index, input: text };
      if (this.granularity === 'word') part.isWordLike = /\S/.test(segment);
      index += segment.length;
      return part;
    });
  }
}

export function installBrowserCompat(target = window) {
  for (const name of ['localStorage', 'sessionStorage']) {
    try {
      target[name].getItem('');
    } catch {
      try {
        Object.defineProperty(target, name, { configurable: true, value: memoryStorage() });
      } catch { /* not replaceable: nothing else to try */ }
    }
  }
  if (typeof Intl !== 'undefined' && !Intl.Segmenter) Intl.Segmenter = BasicSegmenter;
}

if (typeof window !== 'undefined') installBrowserCompat();
