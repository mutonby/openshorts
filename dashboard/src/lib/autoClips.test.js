import assert from 'node:assert/strict';
import test from 'node:test';
import { CONTENT_PRESETS, DEFAULTS, campaignDefaults, canReplace, generationSettings, momentKind, problem } from './autoClips.js';

test('the default form is ready and asks for finished clips, not candidates', () => {
    assert.equal(problem(DEFAULTS), '');
    const settings = generationSettings(DEFAULTS);
    assert.deepEqual([settings.targetClips, settings.clipMinSeconds, settings.clipMaxSeconds], [5, 15, 30]);
    assert.equal(settings.reviewCandidates, false);
    assert.equal(settings.contentType, 'gaming');
});

test('custom counts and lengths are whole numbers in range', () => {
    const count = (customCount) => problem({ ...DEFAULTS, count: 'custom', customCount });
    for (const bad of ['', '0', '61', '2.5', '-1', 'x']) assert.notEqual(count(bad), '', bad);
    assert.equal(count('7'), '');
    const length = (minSeconds, maxSeconds) => problem({ ...DEFAULTS, length: 'custom', minSeconds, maxSeconds });
    assert.equal(length('12', '20'), '');
    for (const [a, b] of [['', '20'], ['20', '22'], ['30', '20'], ['3', '20'], ['20', '601']]) assert.notEqual(length(a, b), '', `${a}-${b}`);
});

test('a custom brief is required, and only travels with the custom preset', () => {
    assert.notEqual(problem({ ...DEFAULTS, content: 'custom' }), '');
    assert.equal(generationSettings({ ...DEFAULTS, content: 'custom', brief: ' car chases ' }).momentBrief, 'car chases');
    assert.equal(generationSettings({ ...DEFAULTS, brief: 'old text' }).momentBrief, null);
});

test('a campaign fills the form from its rules', () => {
    const campaign = { id: 'c1', settings: { min_seconds: 15, max_seconds: 30, content_type: 'gaming', output_format: 'vertical', burn_captions: true } };
    const form = { ...DEFAULTS, ...campaignDefaults(campaign) };
    assert.equal(form.length, 1);
    assert.equal(generationSettings(form, campaign).campaignId, 'c1');
    const odd = campaignDefaults({ ...campaign, settings: { ...campaign.settings, min_seconds: 12, max_seconds: 40 } });
    assert.deepEqual([odd.length, odd.minSeconds, odd.maxSeconds], ['custom', '12', '40']);
});

test('preset ids are unique', () => {
    assert.equal(new Set(CONTENT_PRESETS.map(({ id }) => id)).size, CONTENT_PRESETS.length);
});

test('a moment kind is shown only for the known kinds', () => {
    assert.equal(momentKind({ moment: { kind: 'funny' } }), 'Funny');
    assert.equal(momentKind({ moment: { kind: 'cinematic' } }), 'Cinematic');
    for (const clip of [{}, { moment: {} }, { moment: { kind: '<b>x</b>' } }, null]) assert.equal(momentKind(clip), '');
});

test('a clip can be replaced only on this computer, with moments left', () => {
    assert.equal(canReplace({ reserve_left: 2 }, true), true);
    assert.equal(canReplace({ reserve_left: 0 }, true), false);
    assert.equal(canReplace({ reserve_left: 2 }, false), false);
    assert.equal(canReplace(null, true), false);
});
