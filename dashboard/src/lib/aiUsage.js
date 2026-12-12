// The Gemini usage card's figures and limit form (components/LocalAiUsage.jsx).

export const LIMIT_FIELDS = [
    { key: 'job_usd', label: 'Per job (USD)', step: '0.05', max: 1000 },
    { key: 'day_usd', label: 'Per day (USD)', step: '0.5', max: 10000 },
    { key: 'month_usd', label: 'Per month (USD)', step: '1', max: 100000 },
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
