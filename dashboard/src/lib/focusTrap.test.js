import assert from 'node:assert/strict';
import test from 'node:test';
import { controlOwnsKey, nextFocusIndex } from './focusTrap.js';

test('Tab wraps inside the overlay, and enters it from outside (G-15)', () => {
    assert.equal(nextFocusIndex(3, -1, false), 0);
    assert.equal(nextFocusIndex(3, -1, true), 2);
    assert.equal(nextFocusIndex(3, 2, false), 0);
    assert.equal(nextFocusIndex(3, 0, true), 2);
    assert.equal(nextFocusIndex(3, 1, false), 2);
    assert.equal(nextFocusIndex(0, 0, false), -1);
});

test('Space on a focused button presses it instead of playing the clip (G-15)', () => {
    const on = (selector) => ({ closest: (query) => (query.includes(selector) ? {} : null) });
    assert.equal(controlOwnsKey(on('button')), true);
    assert.equal(controlOwnsKey({ closest: () => null }), false);
    assert.equal(controlOwnsKey(null), false);
    assert.equal(controlOwnsKey({}), false);
});
