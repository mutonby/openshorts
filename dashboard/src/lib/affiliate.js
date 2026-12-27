// Affiliate clicks: `/?ref=CODE` in the address means an affiliate sent this
// visitor. The click is told to the affiliate portal and kept in localStorage
// until the visitor signs up, when the server decides whether it counts
// (cloud/affiliates.py). Last click wins, for COOKIE_DAYS.
//
// - It is not needed to use the site, so nothing is stored nor sent before
//   marketing consent. Until then the code only stays in the address; the
//   static pages, which have no banner, pass it on to the app in their links
//   (AFFILIATE_LINKS in seo/render.js).
// - A click that arrives from a paid ad is reported but never kept: the
//   programme forbids paid search with our own site as the destination. The
//   portal has the last word, it also refuses codes that do not exist.
// - Off unless the build sets VITE_AFFILIATE_PORTAL_URL: a self-hosted copy
//   reports nothing to anybody.
import { allows, onConsentChange } from './consent';

const PORTAL = (import.meta.env.VITE_AFFILIATE_PORTAL_URL || '').replace(/\/+$/, '');
const KEY = 'os_aff';
const COOKIE_DAYS = 60; // AFFILIATES.cookieDays in seo/data.js
const PAID_AD_PARAMS = ['gclid', 'gbraid', 'wbraid', 'gad_source', 'msclkid'];
// Our own links that carry a `ref` which is not an affiliate (the README's).
const NOT_CODES = ['github'];

const read = () => { try { return localStorage.getItem(KEY); } catch (_) { return null; } };
const write = (v) => {
  try {
    if (v === null) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, v);
  } catch (_) { /* private mode */ }
};

const now = () => Math.floor(Date.now() / 1000);

// Taken at import, before the sign-in redirects rewrite the address.
const entry = typeof window === 'undefined'
  ? { href: '', search: '', referrer: '' }
  : { href: window.location.href, search: window.location.search, referrer: document.referrer || '' };
let consumed = false;

async function recordClick() {
  const params = new URLSearchParams(entry.search);
  const code = (params.get('ref') || '').trim();
  if (consumed || !PORTAL || !code || NOT_CODES.includes(code.toLowerCase())) return;
  consumed = true;

  const previous = read();
  const paidAd = PAID_AD_PARAMS.some((k) => params.get(k));
  const click = { code, click_id: '', clicked_at: now() };
  // Kept before the portal answers: if it is down, the code alone still counts.
  const mine = JSON.stringify(click);
  if (!paidAd) write(mine);

  // Out of the address once read, so a shared or bookmarked link is not a click.
  try {
    const url = new URL(window.location.href);
    url.searchParams.delete('ref');
    window.history.replaceState(window.history.state, document.title, url.toString());
  } catch (_) { /* cosmetic */ }

  try {
    const res = await fetch(`${PORTAL}/api/v1/track/click`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      keepalive: true,
      body: JSON.stringify({
        code,
        landing_page: entry.href,
        referer: entry.referrer,
        gclid: params.get('gclid') || '',
        fbclid: params.get('fbclid') || '',
        msclkid: params.get('msclkid') || '',
        ttclid: params.get('ttclid') || '',
        utm: {
          source: params.get('utm_source') || '',
          medium: params.get('utm_medium') || '',
          campaign: params.get('utm_campaign') || '',
          term: params.get('utm_term') || '',
          content: params.get('utm_content') || '',
        },
      }),
    });
    // Signed up, or another click, while the portal answered: not ours to touch.
    if (paidAd || read() !== mine) return;
    if (res.status === 404) { write(previous); return; }
    const data = res.ok ? (await res.json())?.data : null;
    if (read() !== mine || !data) return;
    // Refused: an earlier, legitimate click is still the visitor's.
    if (data.attributed === false) write(previous);
    else if (data.click_id) write(JSON.stringify({ ...click, click_id: data.click_id }));
  } catch (_) { /* the portal is down: the code stays */ }
}

/** Called once at boot, after the address has been snapshotted. */
export function captureAffiliateClick() {
  if (!PORTAL) return;
  if (allows('marketing')) recordClick();
  onConsentChange((consent) => {
    if (consent.marketing) recordClick();
    else write(null); // withdrawn: forget the click
  });
}

/**
 * Tell the server who brought a freshly signed-up user, once. It refuses
 * accounts older than the click; either way the click has done its job.
 */
export async function reportAffiliate(apiJson) {
  const raw = read();
  if (!raw) return;
  try {
    const click = JSON.parse(raw);
    if (!allows('marketing') || now() - click.clicked_at > COOKIE_DAYS * 86400) {
      write(null);
      return;
    }
    await apiJson('/api/auth/affiliate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(click),
    });
    write(null);
  } catch (_) { /* must never affect the sign-in */ }
}
