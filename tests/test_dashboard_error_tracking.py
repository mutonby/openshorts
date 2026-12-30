"""Browser errors reported by the dashboard, and the page-translation guard.

Runs dashboard/src/lib/errorTracking.js and domTranslationGuard.js in node with
a fake window. The error screen itself is checked in a real browser by
dashboard/scripts/smoke-app.sh.
"""
import json
import os
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(REPO, "dashboard", "src", "lib")

SETUP = """
const load = (name) => import('file://' + process.argv[1] + '/' + name);
const sent = [];
const send = (event, props) => sent.push([event, props]);
const listeners = {};
const store = {};
let reloads = 0;
globalThis.window = {
  location: { origin: 'https://app.test', pathname: '/x', href: 'https://app.test/x?token=s3cret#ml=s3cret', reload: () => { reloads++; } },
  addEventListener: (type, fn) => { listeners[type] = fn; },
};
globalThis.document = { documentElement: { lang: 'en' } };
globalThis.sessionStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } };
const err = (message, stack = 'Error\\n    at f (https://app.test/a.js:1:2)', name = 'Error') => Object.assign(new Error(message), { stack, name });
"""


def _node(script):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    out = subprocess.run([node, "--input-type=module", "-e", SETUP + script, LIB],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_event_has_the_agreed_fields_and_no_secrets():
    sent = _node("""
const m = await load('errorTracking.js');
m.installErrorTracking(send);
m.reportError('render', err('render broke ' + 'x'.repeat(600), 'at f (https://app.test/?code=s3cret:3:4)\\n' + 'y'.repeat(5000)),
  { componentStack: 'at App' });
listeners.error({ error: err('window broke'), message: 'Uncaught Error: window broke' });
listeners.error({ error: null, message: 'no error object', filename: 'https://app.test/a.js?v=1', lineno: 7, colno: 8 });
listeners.unhandledrejection({ reason: 'just a string' });
listeners.unhandledrejection({ reason: undefined });
console.log(JSON.stringify(sent));
""")
    assert [name for name, _ in sent] == ["frontend_critical_error"] * 5
    render, window, bare, text, nothing = [props for _, props in sent]
    assert set(render) == {"error_message", "error_stack", "error_component_stack", "url", "user_agent", "kind"}
    assert len(render["error_message"]) == 500 and len(render["error_stack"]) == 4000
    assert render["error_stack"].startswith("at f (https://app.test/:3:4)\n")
    assert render["error_component_stack"] == "at App"
    assert render["url"] == "https://app.test/x"
    assert (window["kind"], window["error_message"]) == ("window", "window broke")
    assert "error_component_stack" not in window
    assert bare["error_stack"] == "at https://app.test/a.js:7:8"
    assert (text["kind"], text["error_message"]) == ("promise", "just a string")
    assert nothing["error_message"] == "Unknown error"
    assert "s3cret" not in json.dumps(sent)


def test_noise_is_not_reported():
    sent = _node("""
const m = await load('errorTracking.js');
m.installErrorTracking(send);
listeners.error({ error: null, message: 'ResizeObserver loop completed with undelivered notifications.', filename: 'https://app.test/' });
listeners.error({ error: null, message: 'Script error.', filename: '' });
listeners.error({ error: err('ext', 'Error: ext\\n at a (chrome-extension://abc/x.js:1:1)\\n at b (moz-extension://abc/x.js:1:1)') });
listeners.unhandledrejection({ reason: err('The operation was aborted', undefined, 'AbortError') });
for (const m of ['Failed to fetch', 'Failed to fetch (api.test)', 'Load failed', 'NetworkError when attempting to fetch resource.'])
  listeners.unhandledrejection({ reason: err(m) });
const ignored = sent.length;
listeners.error({ error: err('ours', 'Error: ours\\n at a (chrome-extension://abc/x.js:1:1)\\n at b (https://app.test/a.js:1:1)') });
listeners.unhandledrejection({ reason: err('Failed to fetch dynamically imported module: https://app.test/assets/a.js') });
console.log(JSON.stringify([ignored, sent.map(([, p]) => p.error_message)]));
""")
    assert sent == [0, ["ours", "Failed to fetch dynamically imported module: https://app.test/assets/a.js"]]


def test_five_per_load_and_never_the_same_twice():
    messages = _node("""
const m = await load('errorTracking.js');
m.installErrorTracking(send);
for (const n of [1, 1, 2, 2, 3, 4, 5, 6, 7]) m.reportError('window', err('broke ' + n));
console.log(JSON.stringify(sent.map(([, p]) => p.error_message)));
""")
    assert messages == [f"broke {n}" for n in range(1, 6)]


def test_reporting_never_throws():
    assert _node("""
const m = await load('errorTracking.js');
m.installErrorTracking(() => { throw new Error('analytics down'); });
m.reportError('window', err('a'));
m.reportError('window', { get message() { throw new Error('hostile'); } });
m.reportError('promise', Object.create(null));
console.log('true');
""") is True


def test_a_missing_chunk_reloads_once():
    assert _node("""
const m = await load('errorTracking.js');
const a = err('Failed to fetch dynamically imported module: https://app.test/assets/a.js');
const first = [m.reloadForChunkError(a), m.reloadForChunkError(a), m.reloadForChunkError(err('other'))];
globalThis.sessionStorage = { getItem() { throw new Error('blocked'); } };
const blocked = m.reloadForChunkError(err('Importing a module script failed.'));
console.log(JSON.stringify([first, blocked, reloads]));
""") == [[True, False, False], False, 1]


def test_translated_text_nodes_do_not_break_react():
    """React removes / inserts next to a text node the browser moved into a <font>."""
    result = _node("""
globalThis.Node = class {
  constructor(name) { this.name = name; this.parentNode = null; this.childNodes = []; }
  appendChild(n) { n.parentNode?.removeChild(n); this.childNodes.push(n); n.parentNode = this; return n; }
  removeChild(n) {
    if (n.parentNode !== this) throw new Error('NotFoundError');
    this.childNodes = this.childNodes.filter((c) => c !== n); n.parentNode = null; return n;
  }
  insertBefore(n, ref) {
    if (ref && ref.parentNode !== this) throw new Error('NotFoundError');
    n.parentNode?.removeChild(n);
    this.childNodes.splice(ref ? this.childNodes.indexOf(ref) : this.childNodes.length, 0, n); n.parentNode = this; return n;
  }
};
const { installDomTranslationGuard } = await load('domTranslationGuard.js');
installDomTranslationGuard(send);
installDomTranslationGuard(send);
const p = new Node('p'), font = new Node('font'), text = new Node('text'), a = new Node('a'), b = new Node('b');
p.appendChild(a); p.insertBefore(b, a);
const untouched = [p.childNodes.map((n) => n.name), sent.length];
p.appendChild(font); font.appendChild(text);
p.insertBefore(new Node('new'), text);
p.removeChild(text);
p.removeChild(text);   // already gone
console.log(JSON.stringify([untouched, p.childNodes.map((n) => n.name), font.childNodes.length, sent]));
""")
    untouched, children, left_in_font, sent = result
    assert untouched == [["b", "a"], 0]
    assert children == ["b", "a", "font", "new"]
    assert left_in_font == 0
    assert sent == [["dom_translation_guard_hit", {"method": "insertBefore", "url": "https://app.test/x", "lang": "en"}]]


def test_browser_compat_fills_in_blocked_storage_and_missing_segmenter():
    out = _node("""
delete Intl.Segmenter;
const m = await load('browserCompat.js');
const blocked = {};
for (const name of ['localStorage', 'sessionStorage'])
  Object.defineProperty(blocked, name, { configurable: true, get() { throw new Error('Access is denied'); } });
m.installBrowserCompat(blocked);
blocked.localStorage.setItem('a', 1);
const working = { localStorage: { getItem: () => null }, sessionStorage: { getItem: () => null } };
const before = working.localStorage;
m.installBrowserCompat(working);
const split = (granularity) => [...new Intl.Segmenter('en', { granularity }).segment('hi 👋 yo')].map((s) => [s.segment, s.index]);
console.log(JSON.stringify({
  a: blocked.localStorage.getItem('a'), missing: blocked.localStorage.getItem('b'), other: blocked.sessionStorage.length,
  kept: working.localStorage === before, words: split('word'), graphemes: split('grapheme').length,
}));
""")
    assert out == {
        "a": "1", "missing": None, "other": 0, "kept": True,
        "words": [["hi", 0], [" ", 2], ["👋", 3], [" ", 5], ["yo", 6]], "graphemes": 7,
    }
