import assert from 'node:assert/strict';
import test from 'node:test';
import { createSubmissionTracker, plainJobId } from './submissions.js';

test('a submission answered after the user opened another project is stale (G-01)', () => {
    const tracker = createSubmissionTracker();
    const first = tracker.begin();
    assert.equal(tracker.isCurrent(first), true);
    tracker.abandon();            // History → reopen project B while it uploads
    assert.equal(tracker.isCurrent(first), false);
    const second = tracker.begin();
    assert.equal(tracker.isCurrent(second), true);
    assert.equal(tracker.isCurrent(first), false);
});

test('only plain job ids are used', () => {
    assert.equal(plainJobId('23c397ec-4d84-4dea-b123-2294dc24a206'), '23c397ec-4d84-4dea-b123-2294dc24a206');
    assert.equal(plainJobId('../x'), '');
    assert.equal(plainJobId(42), '');
    assert.equal(plainJobId(''), '');
});
