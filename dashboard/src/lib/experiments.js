import { track } from './analytics';
import { allows } from './consent';

// A/B tests: which of two versions of a text, an order or a default a visitor
// sees. The tests that are on live in a small JSON file (VITE_AB_FLAGS_URL), so
// one is started or stopped without a deploy. No URL (self-host), a slow or
// broken file, or no analytics consent: version A for everybody, not counted.
// The same for a test past its `until`: nobody has looked after it for days.
//
//   if (version('annual-total-1f2a') === 'b') …
//
// `?ab=annual-total-1f2a:b` (before the #) shows a version on purpose, and that
// visit is never counted. `TestSeen` marks who is really in a test.

const FLAGS_URL = import.meta.env.VITE_AB_FLAGS_URL || '';
const VISITOR_KEY = 'os_ab_visitor';
const WAIT_MS = 600;

let tests = {};
let visitor = '';
const counted = new Set();

const forced = (() => {
  try {
    return new Map(new URLSearchParams(window.location.search).getAll('ab').map((v) => v.split(':')));
  } catch (_) {
    return new Map();
  }
})();

/** 0..1, stable per visitor and independent between tests (FNV-1a + murmur3 finaliser). */
export function bucket(salt, id) {
  let h = 0x811c9dc5;
  for (const byte of new TextEncoder().encode(`${salt}:${id}`)) h = Math.imul(h ^ byte, 0x01000193) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

function assign(test, id) {
  if (test.status === 'shipped') {
    return bucket(test.salt, id) < (test.share ?? 1) ? test.arm : (test.arm === 'b' ? 'a' : 'b');
  }
  if (test.status !== 'running' || Date.now() / 1000 > (test.until ?? Infinity) || bucket(`${test.salt}/in`, id) >= (test.allocation ?? 1)) return null;
  return bucket(test.salt, id) < (test.share ?? 0.5) ? 'b' : 'a';
}

function visitorId() {
  try {
    let id = localStorage.getItem(VISITOR_KEY);
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem(VISITOR_KEY, id);
    }
    return id;
  } catch (_) {
    return '';
  }
}

/** Reads the tests that are on. Called once before the first render, and never holds it back long. */
export async function loadExperiments() {
  if (!FLAGS_URL || !allows('analytics')) return;
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), WAIT_MS);
  try {
    const reply = await fetch(FLAGS_URL, { signal: stop.signal, credentials: 'omit' });
    if (reply.ok) {
      tests = (await reply.json())?.experiments || {};
      visitor = visitorId();
    }
  } catch (_) {
    /* no file, no tests */
  } finally {
    clearTimeout(timer);
  }
}

/** 'a' or 'b'. Anything unclear is 'a'. */
export function version(id) {
  const wanted = forced.get(id);
  if (wanted === 'a' || wanted === 'b') return wanted;
  const test = tests[id];
  const arm = test?.salt && visitor ? assign(test, visitor) : null;
  if (arm && test.status === 'running' && !counted.has(id)) {
    counted.add(id);
    track('TestSeen', { props: { test: id, arm } });
  }
  return arm || 'a';
}
