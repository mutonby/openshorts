import assert from 'node:assert/strict';
import test from 'node:test';
import { keyInputAction } from './keyInput.js';

test('a saved Gemini key can be removed by emptying the field (G-11)', () => {
    assert.equal(keyInputAction('', 'AIzaSyOld'), 'remove');
    assert.equal(keyInputAction('   ', 'AIzaSyOld'), 'remove');
});

test('set, ready and nothing to do', () => {
    assert.equal(keyInputAction('AIzaSyNew', 'AIzaSyOld'), 'set');
    assert.equal(keyInputAction('AIzaSyNew', ''), 'set');
    assert.equal(keyInputAction(' AIzaSyOld ', 'AIzaSyOld'), 'ready');
    assert.equal(keyInputAction('', ''), 'none');
    assert.equal(keyInputAction(undefined, undefined), 'none');
});
