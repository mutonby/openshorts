import assert from 'node:assert/strict';
import test from 'node:test';
import { LIMIT_FIELDS, limitsForm, limitsProblem, usd } from './aiUsage.js';

test('amounts are shown as estimates to the cent, tiny ones not as zero', () => {
    assert.equal(usd(0), '$0.00');
    assert.equal(usd(0.004), '<$0.01');
    assert.equal(usd(1.236), '$1.24');
    assert.equal(usd('x'), '$0.00');
});

test('limits must be numbers in range, calls whole', () => {
    const ok = { job_usd: '1', day_usd: '5', month_usd: '25', job_calls: '400' };
    assert.equal(limitsProblem(ok), '');
    assert.equal(limitsProblem({ ...ok, job_usd: '0' }), '');
    assert.match(limitsProblem({ ...ok, day_usd: '' }), /Per day/);
    assert.match(limitsProblem({ ...ok, month_usd: '-1' }), /Per month/);
    assert.match(limitsProblem({ ...ok, job_calls: '2.5' }), /whole/);
    assert.match(limitsProblem({ ...ok, job_usd: '5000' }), /Per job/);
});

test('ordinary amounts such as 1.25 a day can be saved (G-05)', () => {
    const ok = { job_usd: '0.3', day_usd: '1.25', month_usd: '2.25', job_calls: '400' };
    assert.equal(limitsProblem(ok), '');
    for (const { key, step } of LIMIT_FIELDS) {
        if (key === 'job_calls') assert.equal(step, '1');
        else assert.equal(step, 'any', `${key} must not force a step the browser enforces`);
    }
});

test('the limit form starts from the server values, never "undefined"', () => {
    assert.deepEqual(limitsForm({ job_usd: 1, day_usd: 2.25, month_usd: 0, job_calls: 400 }),
        { job_usd: '1', day_usd: '2.25', month_usd: '0', job_calls: '400' });
    assert.deepEqual(limitsForm({ job_usd: null, day_usd: 'x' }), { job_usd: '', day_usd: '', month_usd: '', job_calls: '' });
    assert.deepEqual(limitsForm(undefined), { job_usd: '', day_usd: '', month_usd: '', job_calls: '' });
});
