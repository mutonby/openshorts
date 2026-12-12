// What this app is called on screen. Storage keys, package names and the
// container names keep their original "openshorts" spelling: renaming them
// would lose saved projects and settings.
export const BRAND = 'Klipperz';
export const LOGO = '/logo-klipperz.svg';
export const UPSTREAM_URL = 'https://github.com/mutonby/openshorts';

// The hosted product lives on the upstream domain and keeps its name and
// landing page there. Every other host is this fork's own install (localhost,
// a LAN name or IP, the owner's domain): Klipperz on screen. index.html
// carries the same test inline, before any script loads: keep them in step.
export const UPSTREAM_HOST = /(^|\.)openshorts\.app$/i;
export function isUpstreamHost(hostname) {
    return UPSTREAM_HOST.test(String(hostname || '').replace(/\.$/, ''));
}
