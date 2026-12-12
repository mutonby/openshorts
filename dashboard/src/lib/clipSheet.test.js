import assert from 'node:assert/strict';
import test from 'node:test';
import { clipsCsv, clipsText, isTestCampaign, needsAttention, ordered, seconds } from './clipSheet.js';

const clip = (more) => ({
    start: 10, end: 25.5, predicted_score: 81.4, video_title_for_youtube_short: 'He jumped the bridge',
    viral_hook_text: 'WAIT FOR IT', video_description_for_tiktok: 'no way 😭 #gta', video_url: '/videos/j/clip_1.mp4?sig=x', ...more,
});

test('the sheet has one row per clip, in the order shown, with its played length', () => {
    const csv = clipsCsv([{ clip: clip({ skip: [[12, 15]] }), index: 2 }, { clip: clip({ start: 1, end: 16 }), index: 0 }]);
    const rows = csv.trimEnd().split('\r\n');
    assert.equal(rows.length, 3);
    assert.ok(rows[0].startsWith('clip,start_s,end_s,seconds,score,one_incident,campaign,title'));
    assert.ok(rows[1].startsWith('3,10,25.5,12.5,81,'));
    assert.ok(rows[1].endsWith(',clip_1.mp4'));
    assert.ok(rows[2].startsWith('1,1,16,15,81,'));
});

test('commas, quotes, newlines and formulas cannot break a row or run in a spreadsheet', () => {
    const csv = clipsCsv([{ clip: clip({ video_title_for_youtube_short: 'He said "no", then\nleft', viral_hook_text: '=HYPERLINK("x")' }), index: 0 }]);
    assert.ok(csv.includes('"He said ""no"", then\nleft"'));
    assert.ok(csv.includes(`"'=HYPERLINK(""x"")"`));
});

test('checks are named as they are, never upgraded', () => {
    const unchecked = clipsCsv([{ clip: clip({ assessment: { checked: false } }), index: 0 }]);
    assert.ok(unchecked.split('\r\n')[1].includes(',unverified,'));
    const campaign = clipsCsv([{ clip: clip({ campaign: { name: 'c' } }), index: 0 }]);
    assert.ok(campaign.split('\r\n')[1].includes(',not checked,'));
});

test('the text export lists title, hook and caption per clip', () => {
    const text = clipsText([{ clip: clip(), index: 0 }]);
    assert.equal(text, '#1 He jumped the bridge\nHook: WAIT FOR IT\nno way 😭 #gta');
});

test('video order sorts by start and keeps the ranking otherwise', () => {
    const entries = [{ clip: { start: 50 }, index: 1 }, { clip: { start: 5 }, index: 0 }, { clip: {}, index: 2 }];
    assert.deepEqual(ordered(entries, 'video').map((e) => e.index), [0, 1, 2]);
    assert.equal(ordered(entries, 'best'), entries);
});

test('a clip that was not checked, is unsure, weak or failing its campaign needs a look', () => {
    assert.equal(needsAttention({}), false);
    assert.equal(needsAttention({ tiers: { semantic: { status: 'verified' }, entertainment: { status: 'strong' } } }), false);
    for (const tiers of [{ semantic: { status: 'unverified' } }, { semantic: { status: 'failed' } },
        { entertainment: { status: 'weak' } }, { campaign: { status: 'warn' } }, { technical: { status: 'fail' } }]) {
        assert.equal(needsAttention({ tiers }), true);
    }
    assert.equal(seconds({ start: 'x', end: 2 }), null);
});

test('a test run, or any test file, marks the campaign as a test', () => {
    assert.equal(isTestCampaign(null), false);
    assert.equal(isTestCampaign({ settings: {}, files: { watermark: { test: false } } }), false);
    assert.equal(isTestCampaign({ settings: { test_run: true }, files: {} }), true);
    assert.equal(isTestCampaign({ settings: {}, files: { ending: { test: true } } }), true);
});
