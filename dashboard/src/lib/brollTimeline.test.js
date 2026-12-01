import assert from 'node:assert/strict';
import { test } from 'node:test';
import { brollSpans } from './brollTimeline.js';

test('caption-anchored B-roll replays in repeated source cuts without covering other footage', () => {
    const segments = [{ start: 5, end: 5.8 }, { start: 9, end: 9.4 }, { start: 5.4, end: 6.2 }];
    const layer = { asset_id: 'fixture', start: 0.5, duration: 1, offset: 0.2, source_time: 5.5 };
    assert.deepEqual(brollSpans([layer], segments, 2).map(({ start, duration, offset, index }) => ({ start, duration, offset, index })),
        [{ start: 0.5, duration: 0.3, offset: 0.2, index: 0 }, { start: 1.3, duration: 0.7, offset: 0.2, index: 0 }]);
    assert.deepEqual(brollSpans([layer], [{ start: 9, end: 12 }], 3), []);
});

test('playhead placements remain fixed and only clip at the output end', () => {
    const layer = { asset_id: 'fixture', start: 1.5, duration: 1, offset: 0.2, source_time: null };
    assert.deepEqual(brollSpans([layer], [{ start: 5, end: 7 }], 2), [{ ...layer, duration: 0.5, index: 0 }]);
    assert.deepEqual(brollSpans([{ ...layer, start: 3 }], [{ start: 5, end: 7 }], 2), []);
});
