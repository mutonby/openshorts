import assert from 'node:assert/strict';
import test from 'node:test';
import { normalisePresets, presetsAfterDelete } from './creationPresets.js';

test('a deleted preset leaves the list; built-ins stay (F-23e)', () => {
    const library = { built_in: [{ id: 'b' }], saved: [{ id: 'x' }, { id: 'y' }] };
    assert.deepEqual(presetsAfterDelete(library, 'x'), { built_in: [{ id: 'b' }], saved: [{ id: 'y' }] });
    assert.deepEqual(presetsAfterDelete(null, 'x'), { built_in: [], saved: [] });
});

test('a malformed library reads as empty lists', () => {
    assert.deepEqual(normalisePresets({ saved: 'x' }), { saved: [], built_in: [] });
    assert.deepEqual(normalisePresets({ saved: [null, { id: 'a' }] }).saved, [{ id: 'a' }]);
});
