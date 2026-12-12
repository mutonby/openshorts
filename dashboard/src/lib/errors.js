// Failures in plain words. The server answers FastAPI JSON ({"detail": ...}),
// a failed job carries the Python exception text, and a dropped connection is
// a bare TypeError: none of those should reach the screen as-is (raw JSON, a
// traceback line, a server path). No imports, so node --test can load it.

const MAX = 300;

// Absolute server paths ('/home/…/cache/x', 'C:\\…') say nothing to the user
// and leak the host's layout.
const PATH = /(^|[\s'"(=:])((?:\/[^\s'"/)]+){2,}\/?|[A-Za-z]:\\[^\s'")]+)/g;

const KNOWN = [
    [/read-only file system/i, 'The server cannot write to its storage folder (read-only file system).'],
    [/no space left on device/i, "The server's disk is full."],
    [/(cuda|gpu).*out of memory|outofmemoryerror|out of memory/i, 'The server ran out of memory while working on this.'],
    [/permission denied/i, 'The server was not allowed to open one of its files (permission denied).'],
    [/timed? ?out|timeout/i, 'The server took too long to answer. Try again in a moment.'],
];

const NETWORK = /failed to fetch|networkerror|load failed|network request failed/i;

function scrubPaths(text) {
    return text.replace(PATH, (_, lead) => `${lead}[server file]`);
}

function clip(text) {
    const value = text.trim();
    return value.length > MAX ? `${value.slice(0, MAX - 1)}…` : value;
}

// FastAPI's {"detail": "..."} / {"detail": {"message": ...}} out of a body.
function detailOf(text) {
    try {
        const body = JSON.parse(text);
        const d = body?.detail ?? body;
        if (typeof d === 'string') return d;
        if (d && typeof d.message === 'string') return d.message;
        if (Array.isArray(d) && typeof d[0]?.msg === 'string') return d[0].msg;
    } catch { /* not JSON */ }
    return null;
}

/**
 * Server text (a response body, a job's `error`, a log line) as one readable
 * sentence: JSON details unwrapped, "Error: " and "❌" dropped, a Python
 * exception named in plain words, server paths hidden.
 */
export function plainServerText(raw, fallback = 'Something went wrong.') {
    let text = String(raw ?? '').trim().replace(/^\d{3}:\s*(?=[{[])/, '');
    if (!text) return fallback;
    const detail = detailOf(text);
    if (detail !== null) text = detail.trim();
    if (/^[{[]/.test(text)) return fallback;           // JSON with nothing readable
    text = text.replace(/^(?:\d{3}:\s*)/, '').replace(/^\s*❌\s*/u, '').replace(/^Error:\s*/, '');
    // A Python exception line ("OSError: [Errno 30] Read-only file system: '/x'").
    const exception = /^(?:[\w.]+\.)?(\w*(?:Error|Exception|Exit|Interrupt))\s*:\s*(.*)$/s.exec(text);
    if (exception) {
        const [, name, message] = exception;
        const known = KNOWN.find(([pattern]) => pattern.test(message) || pattern.test(name));
        if (known) return known[1];
        const said = clip(scrubPaths(message.replace(/^\[Errno \d+\]\s*/, '')));
        return said ? `The server stopped with an error: ${said}` : `The server stopped with an error (${name}).`;
    }
    if (/^Traceback \(most recent call last\)/.test(text)) return 'The server stopped with an internal error. Its log has the details.';
    return clip(scrubPaths(text)) || fallback;
}

/**
 * What to tell the user about a caught error: the server's own `detail`
 * (ApiError), a plain sentence for an unreachable server or a quota wall, the
 * message of an Error we threw ourselves, else the caller's fallback.
 */
export function plainError(error, fallback = 'Something went wrong. Please try again.') {
    if (!error) return fallback;
    if (error.name === 'AbortError') return 'The request was cancelled.';
    if (error.name === 'QuotaError') {
        if (error.code === 'post_requires_plan' || error.code === 'connect_requires_plan') return 'Posting to socials is part of the paid plans.';
        if (error.code === 'no_plan') return 'This needs an active plan.';
        return 'You are out of minutes for this. Top up or change plan to continue.';
    }
    if (typeof error.detail === 'string' && error.detail.trim()) return plainServerText(error.detail, fallback);
    const message = typeof error === 'string' ? error : error.message;
    if (typeof message !== 'string' || !message.trim()) return fallback;
    if (NETWORK.test(message)) return 'Could not reach the server. Check that it is running and try again.';
    // ApiError keeps "<status>: <raw body>" for old callers: never show that.
    if (error.name === 'ApiError' || /^\d{3}:\s/.test(message)) {
        const body = message.replace(/^\d{3}:\s*/, '');
        const detail = detailOf(body);
        return detail ? plainServerText(detail, fallback) : fallback;
    }
    return plainServerText(message, fallback);
}

/**
 * An Error for a failed fetch Response, carrying the server's `detail` (like
 * api.ApiError) so plainError shows it. Reads the body once.
 */
export async function responseError(res, fallback = 'The server refused the request.') {
    let text = '';
    try { text = await res.text(); } catch { /* body unreadable */ }
    const detail = detailOf(text);
    const error = new Error(detail ? plainServerText(detail, fallback) : fallback);
    error.status = res.status;
    error.detail = detail ?? '';
    return error;
}
