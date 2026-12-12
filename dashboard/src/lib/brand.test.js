import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { isUpstreamHost } from './brand.js';

test('a self-host install shows Klipperz on any host, not only loopback (G-08)', () => {
    for (const host of ['localhost', '127.0.0.1', '[::1]', '192.168.1.10', 'nas.local', 'clips.example.com', 'openshorts.app.example.com', 'myopenshorts.app.evil']) {
        assert.equal(isUpstreamHost(host), false, host);
    }
});

test('the hosted product keeps its own name on the upstream domain', () => {
    for (const host of ['openshorts.app', 'www.openshorts.app', 'WWW.OpenShorts.app', 'www.openshorts.app.']) {
        assert.equal(isUpstreamHost(host), true, host);
    }
    assert.equal(isUpstreamHost(undefined), false);
});

test('index.html makes the same choice before any script loads', () => {
    const html = readFileSync(new URL('../../index.html', import.meta.url), 'utf8');
    assert.match(html, /openshorts\\\.app\$\/i\.test\(location\.hostname/);
    assert.doesNotMatch(html, /\^\(localhost\|127/);
});
