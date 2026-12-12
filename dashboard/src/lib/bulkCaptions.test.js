import assert from 'node:assert/strict';
import test from 'node:test';
import { bulkCaptionInput } from './bulkCaptions.js';

const clip = { video_url: '/videos/job/clip_1.mp4' };

test('a card-updated file wins over the results list (G-04)', () => {
    assert.equal(bulkCaptionInput(clip, 1, { reportedFiles: { 1: 'hooked_123_clip_1.mp4' } }), 'hooked_123_clip_1.mp4');
});

test('the saved project state is used when the card is not on screen', () => {
    const projectClips = [{ index: 0, server_file: 'x.mp4' }, { index: 1, server_file: 'translated_es_clip_1.mp4' }];
    assert.equal(bulkCaptionInput(clip, 1, { projectClips }), 'translated_es_clip_1.mp4');
});

test('falls back to the results file, and never takes a path', () => {
    assert.equal(bulkCaptionInput(clip, 1), 'clip_1.mp4');
    assert.equal(bulkCaptionInput(clip, 1, { reportedFiles: { 1: '../etc/passwd' }, projectClips: [{ index: 1, server_file: 'a/b.mp4' }] }), 'clip_1.mp4');
    assert.equal(bulkCaptionInput({ video_url: '/videos/job/clip_2.mp4?v=3' }, 0), 'clip_2.mp4');
    assert.equal(bulkCaptionInput({}, 0), '');
    assert.equal(bulkCaptionInput(null, 0, { projectClips: null, reportedFiles: null }), '');
});
