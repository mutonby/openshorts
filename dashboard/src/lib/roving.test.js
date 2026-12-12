import assert from 'node:assert/strict';
import test from 'node:test';
import { nextEnabledIndex, tabStopIndex } from './roving.js';

const options = [{ value: 'a' }, { value: 'b', disabled: true }, { value: 'c' }];

test('arrow keys skip disabled options and wrap (G-15)', () => {
    assert.equal(nextEnabledIndex(options, 0, 1), 2);
    assert.equal(nextEnabledIndex(options, 2, 1), 0);
    assert.equal(nextEnabledIndex(options, 0, -1), 2);
    assert.equal(nextEnabledIndex(options, -1, 1), 0);
    assert.equal(nextEnabledIndex([{ disabled: true }], 0, 1), -1);
    assert.equal(nextEnabledIndex([], 0, 1), -1);
});

test('one tab stop: the chosen option, else the first enabled one', () => {
    assert.equal(tabStopIndex(options, (v) => v === 'c'), 2);
    assert.equal(tabStopIndex(options, () => false), 0);
    assert.equal(tabStopIndex(options, (v) => v === 'b'), 0);
    assert.equal(tabStopIndex(null, () => true), -1);
});
