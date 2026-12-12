// The Gemini usage card's figures and limit form (components/LocalAiUsage.jsx).

// Amounts take any value (1.25, or a 2.25 set from the env): a coarser step
// made the browser refuse the form without a word. Calls stay whole.
export const LIMIT_FIELDS = [
    { key: 'job_usd', label: 'Per job (USD)', step: 'any', max: 1000 },
    { key: 'day_usd', label: 'Per day (USD)', step: 'any', max: 10000 },
    { key: 'month_usd', label: 'Per month (USD)', step: 'any', max: 100000 },
    { key: 'job_calls', label: 'Calls per job', step: '1', max: 100000 },
];

export function usd(value) {
    const amount = Number(value) || 0;
    if (amount > 0 && amount < 0.01) return '<$0.01';
    return `$${amount.toFixed(2)}`;
}

export function limitsProblem(form) {
    for (const { key, label, max } of LIMIT_FIELDS) {
        const raw = String(form[key] ?? '').trim();
        const value = Number(raw);
        if (raw === '' || !Number.isFinite(value) || value < 0 || value > max) return `${label}: a number from 0 to ${max}.`;
        if (key === 'job_calls' && !Number.isInteger(value)) return `${label}: a whole number.`;
    }
    return '';
}

// The form's starting text for each limit; a missing or non-numeric value
// from the server starts empty (and is flagged) rather than as "undefined".
export function limitsForm(limits) {
    const source = limits && typeof limits === 'object' ? limits : {};
    return Object.fromEntries(LIMIT_FIELDS.map(({ key }) => {
        const value = Number(source[key]);
        return [key, source[key] !== null && source[key] !== '' && Number.isFinite(value) ? String(value) : ''];
    }));
}
