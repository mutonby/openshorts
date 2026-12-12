import assert from 'node:assert/strict';
import test from 'node:test';
import { plainError, plainServerText, responseError } from './errors.js';

test('FastAPI details are unwrapped, never shown as raw JSON (G-17)', () => {
    assert.equal(plainServerText('{"detail":"This video is only 30s long"}'), 'This video is only 30s long');
    assert.equal(plainServerText('{"detail":{"message":"Pick a shorter range"}}'), 'Pick a shorter range');
    assert.equal(plainServerText('{"detail":[{"msg":"field required"}]}'), 'field required');
    assert.equal(plainServerText('{"weird":true}', 'fallback'), 'fallback');
    assert.equal(plainServerText('', 'fallback'), 'fallback');
    assert.equal(plainServerText('409: {"detail":"Busy"}'), 'Busy');
    assert.equal(plainServerText(null, 'fallback'), 'fallback');
});

test('a Python exception reads as plain words without server paths (G-17)', () => {
    const raw = "OSError: [Errno 30] Read-only file system: '/home/someone/openshorts/.venv/cache/models'";
    const shown = plainServerText(raw);
    assert.doesNotMatch(shown, /\/home\//);
    assert.doesNotMatch(shown, /OSError/);
    assert.match(shown, /read-only/i);
    const other = plainServerText("ValueError: could not open '/srv/jobs/abc/input.mp4' for reading");
    assert.doesNotMatch(other, /\/srv\//);
    assert.match(other, /could not open/);
    assert.match(plainServerText('❌ RuntimeError: CUDA out of memory'), /memory/);
    assert.match(plainServerText('Traceback (most recent call last):\n  File "x"'), /internal error/);
});

test('ordinary server text and URLs are kept', () => {
    assert.equal(plainServerText('Error: the link is private'), 'the link is private');
    assert.equal(plainServerText('See https://example.com/a/b for help'), 'See https://example.com/a/b for help');
    assert.ok(plainServerText('x'.repeat(1000)).length <= 300);
});

test('plainError prefers the detail and never shows "<status>: <raw body>"', () => {
    const apiError = Object.assign(new Error('409: {"detail":"Clip is being replaced"}'), { name: 'ApiError', status: 409, detail: 'Clip is being replaced' });
    assert.equal(plainError(apiError), 'Clip is being replaced');
    const noDetail = Object.assign(new Error('500: <html>Internal Server Error</html>'), { name: 'ApiError', status: 500, detail: '' });
    assert.equal(plainError(noDetail, 'Could not save.'), 'Could not save.');
    assert.equal(plainError(new Error('404: {"detail":"Not found"}')), 'Not found');
    assert.equal(plainError(new TypeError('Failed to fetch')).startsWith('Could not reach the server'), true);
    assert.equal(plainError(new Error('Gemini API Key is missing. Please set it in Settings.')), 'Gemini API Key is missing. Please set it in Settings.');
    assert.equal(plainError(undefined, 'fb'), 'fb');
    assert.equal(plainError({}, 'fb'), 'fb');
});

test('a quota error is a sentence, not "quota_exceeded" (G-10)', () => {
    const quota = Object.assign(new Error('quota_exceeded'), { name: 'QuotaError', code: 'quota_exceeded' });
    assert.doesNotMatch(plainError(quota), /quota_exceeded/);
    assert.match(plainError(quota), /minutes/);
    assert.match(plainError({ name: 'QuotaError', code: 'post_requires_plan', message: 'quota_exceeded' }), /paid plans/);
});

test('responseError reads the detail of a failed response once', async () => {
    const res = { status: 400, text: async () => '{"detail":"Missing X-ElevenLabs-Key header"}' };
    const error = await responseError(res, 'fallback');
    assert.equal(error.status, 400);
    assert.equal(error.detail, 'Missing X-ElevenLabs-Key header');
    assert.equal(plainError(error), 'Missing X-ElevenLabs-Key header');
    const html = await responseError({ status: 502, text: async () => '<html>bad gateway</html>' }, 'The server did not answer.');
    assert.equal(plainError(html), 'The server did not answer.');
    const broken = await responseError({ status: 500, text: async () => { throw new Error('x'); } }, 'fb');
    assert.equal(plainError(broken), 'fb');
});
