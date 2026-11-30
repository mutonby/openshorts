export async function creatorMarketplaceRequest(path, { method = 'GET', body, csrf, signal } = {}) {
    const headers = new Headers();
    if (body !== undefined) headers.set('Content-Type', 'application/json');
    if (csrf) headers.set('X-Marketplace-CSRF', csrf);
    // The public service never sends creator credentials to the private app's
    // VITE_API_URL, and never attaches its Cloud bearer token.
    const response = await fetch(`/api/marketplace${path}`, {
        method, credentials: 'include', headers, signal,
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        const error = new Error(typeof data.detail === 'string' ? data.detail : 'The creator marketplace request could not be completed.');
        error.status = response.status;
        throw error;
    }
    return data;
}

export function marketplaceMoney(amount, currency = 'usd') {
    try {
        const formatter = new Intl.NumberFormat(undefined, { style: 'currency', currency });
        return formatter.format(Number(amount || 0) / 10 ** formatter.resolvedOptions().maximumFractionDigits);
    } catch (_) {
        return `${(Number(amount || 0) / 100).toFixed(2)} ${String(currency).toUpperCase()}`;
    }
}

export function marketplaceCurrencyScale(currency = 'usd') {
    try {
        return 10 ** new Intl.NumberFormat(undefined, { style: 'currency', currency }).resolvedOptions().maximumFractionDigits;
    } catch (_) { return 100; }
}

export function marketplaceProviderUrl(value) {
    try {
        const url = new URL(value);
        return url.protocol === 'https:' && !url.username && !url.password ? url.href : '';
    } catch (_) { return ''; }
}

export function marketplacePortalUrl(value) {
    try {
        const url = new URL(value);
        const loopback = ['localhost', '127.0.0.1', '[::1]', '::1'].includes(url.hostname);
        if (url.username || url.password || !(url.protocol === 'https:' || (loopback && url.protocol === 'http:'))) return '';
        url.hash = 'marketplace';
        return url.href;
    } catch (_) { return ''; }
}

export function marketplaceRequestId() {
    if (crypto.randomUUID) return crypto.randomUUID();
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    const text = [...bytes].map((value) => value.toString(16).padStart(2, '0')).join('');
    return `${text.slice(0, 8)}-${text.slice(8, 12)}-${text.slice(12, 16)}-${text.slice(16, 20)}-${text.slice(20)}`;
}
