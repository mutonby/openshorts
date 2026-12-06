import assert from 'node:assert/strict';
import test from 'node:test';
import { createProjectEdits, mergeProjectEdits } from './projectEdits.js';

function fixture(save) {
  const store = new Map();
  const errors = [];
  const storage = {
    getItem: (key) => store.get(key),
    setItem: (key, value) => store.set(key, value),
    removeItem: (key) => store.delete(key),
  };
  const start = () => {
    const edits = createProjectEdits({ storage, storageKey: 'account:', save, onError: (_, error) => errors.push(error) });
    edits.resume();
    return edits;
  };
  return { start, errors };
}

test('failed autosave survives reopening and retry', async () => {
  let calls = 0;
  const { start, errors } = fixture(async () => {
    if (++calls === 1) throw Object.assign(new Error('busy'), { status: 409 });
  });
  const first = start();
  const draft = { index: 0, active_layers: { hook: 'draft' }, server_file: 'clip.mp4' };
  first.queue('project', draft);
  assert.equal(await first.flush('project'), false);
  first.pause();
  const reopened = start();
  assert.deepEqual(mergeProjectEdits(null, reopened.pending('project')).clips, [draft]);
  assert.equal(await reopened.flush('project'), true);
  assert.deepEqual(reopened.pending('project'), []);
  assert.ok(errors.some(Boolean));
  reopened.pause();
});

test('an acknowledgment leaves edits queued while its request was in flight', async () => {
  let release;
  const { start } = fixture(() => new Promise((resolve) => { release = resolve; }));
  const edits = start();
  edits.queue('project', { index: 0, active_layers: { hook: 'old' } });
  const request = edits.flush('project');
  await Promise.resolve();
  edits.queue('project', { index: 0, active_layers: { hook: 'new' } });
  release();
  assert.equal(await request, true);
  assert.equal(edits.pending('project')[0].active_layers.hook, 'new');
  edits.pause();
});
