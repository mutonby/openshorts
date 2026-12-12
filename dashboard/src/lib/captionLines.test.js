import test from 'node:test';
import assert from 'node:assert/strict';
import { changeCaptionCue, clearRemovedCaptionSpeakers, editCaptionText, mergeCaptionLines, splitCaptionLine } from './captionLines.js';

const word = (text, startMs, endMs) => ({ text, startMs, endMs });
const cues = [
    { startMs: 100, endMs: 800, words: [word('Red', 100, 360), word('shuttle', 350, 800)] },
    { startMs: 900, endMs: 1300, words: [word('crosses', 900, 1300)] },
];

test('splitting pins both groups at a word boundary and keeps the cue appearance', () => {
    const original = { startMs: 100, endMs: 800, y: .7, hidden: false };
    const edited = splitCaptionLine([original], [{ ...cues[0], override: original }, cues[1]], 0, 350, 2000);
    assert.deepEqual(edited, [
        { startMs: 100, endMs: 350, y: .7, hidden: false, group: true },
        { startMs: 350, endMs: 800, y: .7, hidden: false, group: true },
    ]);
});

test('merging preserves neighboring overrides and reset removes only the grouping', () => {
    const outer = { startMs: 900, endMs: 1520, y: .6, hidden: true };
    const first = { startMs: 100, endMs: 800, y: .3, hidden: false };
    const edited = mergeCaptionLines([first, outer], [
        { ...cues[0], override: first }, { ...cues[1], override: outer },
        { startMs: 1300, endMs: 1520, words: [word('river', 1300, 1520)] },
    ], 0, 2000);
    const grouped = { startMs: 100, endMs: 1300, y: .3, hidden: false, group: true };
    assert.deepEqual(edited, [grouped, { ...outer, startMs: 1300 }]);
    assert.deepEqual(changeCaptionCue(edited, [{ ...grouped, override: grouped }], 0, 2000, { group: false }), [
        { startMs: 100, endMs: 1300, y: .3, hidden: false }, { ...outer, startMs: 1300 },
    ]);
});

test('correcting a word keeps every timestamp and inserting uses the available gap', () => {
    const timed = [word('Red', 100, 310), word('shutle', 350, 800), word('crosses', 1000, 1400)];
    const corrected = editCaptionText(timed, 'Red shuttle crosses', 1500);
    assert.deepEqual(corrected, [timed[0], word('shuttle', 350, 800), timed[2]]);
    assert.deepEqual(editCaptionText(corrected, 'Red shuttle now crosses', 1500), [
        corrected[0], corrected[1], word('now', 800, 1000), corrected[2],
    ]);
    assert.deepEqual(editCaptionText(corrected, 'Red crosses', 1500), [corrected[0], corrected[2]]);
});

test('inserting between touching words only shares the following word window', () => {
    const timed = [word('Red', 100, 350), word('shuttle', 350, 800), word('crosses', 1000, 1400)];
    assert.deepEqual(editCaptionText(timed, 'Red little shuttle crosses', 1500), [
        timed[0], word('little', 350, 575), word('shuttle', 575, 800), timed[2],
    ]);
});

test('speaker assignment follows authored lines and removing a speaker keeps unrelated edits', () => {
    const withSpeaker = { startMs: 100, endMs: 800, y: .6, hidden: false, speaker: '1', group: true };
    const blocks = [{ ...cues[0], override: withSpeaker }, cues[1]];
    const split = splitCaptionLine([withSpeaker], blocks, 0, 350, 2000);
    assert.deepEqual(split.map(cue => cue.speaker), ['1', '1']);
    assert.deepEqual(clearRemovedCaptionSpeakers(split, {}).map(cue => [cue.speaker, cue.group, cue.y]), [
        [undefined, true, .6], [undefined, true, .6],
    ]);
    const plain = changeCaptionCue([], cues, 1, 2000, { speaker: '2' });
    assert.deepEqual(clearRemovedCaptionSpeakers(plain, {}), []);
});
