// Browser errors as analytics events (`frontend_critical_error`): what broke the
// render (components/ErrorBoundary.jsx), and what reached the window or a
// promise with nobody catching it. Nothing here may throw.

const MAX_REPORTS = 5; // per page load
const MAX_MESSAGE = 500;
const MAX_STACK = 4000;

// Chrome, Safari and Firefox wording for a code-split chunk that did not load,
// and Vite's for its stylesheet.
const CHUNK_ERROR = /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|Unable to preload CSS/i;
const NETWORK_ERROR = /Failed to fetch|Load failed|NetworkError/;

const seen = new Set();
let send = () => {};

// Query strings and hashes can carry tokens. The :line:column of a stack stays.
const clean = (text) =>
  String(text).replace(/(https?:\/\/[^\s?#)]+)[?#][^\s)]*?(?=(?::\d+){0,2}(?:[\s)]|$))/g, '$1');

function isNoise(name, message, stack) {
  if (name === 'AbortError' || message.includes('ResizeObserver loop')) return true;
  if (/^Script error\.?$/.test(message) && !stack) return true;
  if (NETWORK_ERROR.test(message) && !CHUNK_ERROR.test(message)) return true;
  const schemes = stack.match(/[\w-]+:\/\//g) || [];
  return schemes.length > 0 && schemes.every((s) => /^(chrome|moz)-extension:/.test(s));
}

/** `kind`: 'render' | 'window' | 'promise'. `extra` fills in for a bare error. */
export function reportError(kind, error, extra = {}) {
  try {
    const message = clean(error?.message || extra.message || error || 'Unknown error').slice(0, MAX_MESSAGE);
    const stack = clean(error?.stack || extra.stack || '').slice(0, MAX_STACK);
    if (isNoise(error?.name, message, stack) || seen.has(message) || seen.size >= MAX_REPORTS) return;
    seen.add(message);
    send('frontend_critical_error', {
      error_message: message,
      error_stack: stack,
      ...(kind === 'render' ? { error_component_stack: clean(extra.componentStack || '').slice(0, MAX_STACK) } : {}),
      url: window.location.origin + window.location.pathname,
      user_agent: navigator.userAgent,
      kind,
    });
  } catch (_) {
    /* reporting an error must never cause another */
  }
}

/** Call once, before React mounts. `track(event, props)` is the analytics client. */
export function installErrorTracking(track) {
  send = track;
  window.addEventListener('error', (e) => reportError('window', e.error, {
    message: e.message,
    stack: e.filename ? `at ${e.filename}:${e.lineno}:${e.colno}` : '',
  }));
  window.addEventListener('unhandledrejection', (e) => reportError('promise', e.reason));
}

/**
 * A deploy replaces the hashed chunks, so a tab opened before it asks for files
 * that are gone. Reloads to get the current ones, once per chunk and tab; false
 * when it is another error, or the reload did not help (or cannot be remembered).
 */
export function reloadForChunkError(error) {
  const message = String(error?.message || error);
  if (!CHUNK_ERROR.test(message)) return false;
  const key = `chunk_reload:${message}`;
  try {
    if (sessionStorage.getItem(key)) return false;
    sessionStorage.setItem(key, '1');
  } catch (_) {
    return false;
  }
  window.location.reload();
  return true;
}
