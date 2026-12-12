import assert from 'node:assert/strict';
import test from 'node:test';
import { canAbandonFunding, canReleasePayout, mergeOverview, nextOffset, normaliseOverview, reviewBody, reviewProblem, truncationNotes } from './marketplaceReview.js';

const NOW = Date.parse('2026-12-12T12:00:00Z');
const hoursAgo = (h) => new Date(NOW - h * 3600 * 1000).toISOString();

test('a cut-short collection says how many of how many are shown (F-19)', () => {
    const page = { campaigns: [{ id: 'a' }, { id: 'b' }], payouts: [{ id: 'p' }], totals: { campaigns: 740, payouts: 1 },
        truncated: { campaigns: true, payouts: false }, page: { limit: 2, offset: 0 } };
    assert.deepEqual(truncationNotes(page).map((note) => note.text), ['Showing the newest 2 of 740 campaigns.']);
    assert.equal(nextOffset(page), 2);
    assert.deepEqual(truncationNotes({}), []);
});

test('Load more appends the next page once per record and takes its flags', () => {
    const first = { campaigns: [{ id: 'a' }, { id: 'b' }], totals: { campaigns: 3 }, truncated: { campaigns: true }, page: { limit: 2, offset: 0 } };
    const second = { campaigns: [{ id: 'b' }, { id: 'c' }], totals: { campaigns: 3 }, truncated: { campaigns: false }, page: { limit: 2, offset: 2 } };
    const merged = mergeOverview(first, second);
    assert.deepEqual(merged.campaigns.map((c) => c.id), ['a', 'b', 'c']);
    assert.equal(merged.truncated.campaigns, false);
    assert.equal(nextOffset(merged), 4);
});

test('a malformed overview is read as empty lists, not a crash', () => {
    const value = normaliseOverview({ campaigns: null, totals: { campaigns: 'x' }, page: { limit: -1 } });
    assert.deepEqual(value.campaigns, []);
    assert.equal(value.totals.campaigns, 0);
    assert.equal(value.page.limit, 500);
    assert.deepEqual(normaliseOverview(null).payouts, []);
});

test('release is offered for a refused or day-old pending provider payout only (F-09)', () => {
    const base = { method: 'stripe_connect', created_at: hoursAgo(2) };
    assert.equal(canReleasePayout({ ...base, status: 'unconfirmed' }, NOW), true);
    assert.equal(canReleasePayout({ ...base, status: 'pending' }, NOW), false);
    assert.equal(canReleasePayout({ ...base, status: 'pending', created_at: hoursAgo(25) }, NOW), true);
    assert.equal(canReleasePayout({ ...base, status: 'unconfirmed', provider_reference: 'tr_1' }, NOW), false);
    assert.equal(canReleasePayout({ ...base, status: 'transferred' }, NOW), false);
    assert.equal(canReleasePayout({ method: 'manual', status: 'unconfirmed' }, NOW), false);
    assert.equal(canReleasePayout({ ...base, status: 'pending', created_at: 'nonsense' }, NOW), false);
    assert.equal(canReleasePayout(null, NOW), false);
});

test('abandon is offered for a funding request with no checkout only', () => {
    assert.equal(canAbandonFunding({ status: 'unconfirmed' }, NOW), true);
    assert.equal(canAbandonFunding({ status: 'unconfirmed', session_id: 'cs_1' }, NOW), false);
    assert.equal(canAbandonFunding({ status: 'unconfirmed', charge_id: 'ch_1' }, NOW), false);
    assert.equal(canAbandonFunding({ status: 'creating', created_at: hoursAgo(1) }, NOW), false);
    assert.equal(canAbandonFunding({ status: 'creating', created_at: hoursAgo(30) }, NOW), true);
    assert.equal(canAbandonFunding({ status: 'open' }, NOW), false);
});

test('the review form needs the dashboard check and a 10-2000 character reason', () => {
    assert.match(reviewProblem({ reviewed: false, reason: 'checked, no transfer listed' }), /provider dashboard/);
    assert.match(reviewProblem({ reviewed: true, reason: '  short  ' }), /at least 10/);
    assert.match(reviewProblem({ reviewed: true, reason: 'x'.repeat(2001) }), /under 2000/);
    assert.equal(reviewProblem({ reviewed: true, reason: 'No transfer in the Stripe dashboard.' }), '');
    assert.deepEqual(reviewBody('  No transfer listed  '), { reviewed_provider_dashboard: true, reason: 'No transfer listed' });
});
