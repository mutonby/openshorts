// The local marketplace page (components/LocalMarketplaceTab.jsx): paging of
// the overview (local_marketplace.overview: newest first, `totals` and
// `truncated` per collection) and the owner's review actions on refused
// provider operations (local_marketplace_payments.release_payout /
// abandon_funding).

export const COLLECTIONS = ['campaigns', 'submissions', 'earnings', 'payouts', 'funding', 'creators'];
const LABELS = { campaigns: 'campaigns', submissions: 'submissions', earnings: 'earnings', payouts: 'payouts', funding: 'funding requests', creators: 'creators' };
export const DAY_MS = 24 * 3600 * 1000;
export const REASON_MIN = 10;
export const REASON_MAX = 2000;

const list = (value) => (Array.isArray(value) ? value : []);
const count = (value) => (Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : 0);

/** An overview answer with every collection a list and the paging fields read as numbers. */
export function normaliseOverview(answer) {
    const value = answer && typeof answer === 'object' ? answer : {};
    const out = { ...value };
    for (const name of COLLECTIONS) out[name] = list(value[name]);
    const totals = value.totals && typeof value.totals === 'object' ? value.totals : {};
    const truncated = value.truncated && typeof value.truncated === 'object' ? value.truncated : {};
    out.totals = Object.fromEntries(COLLECTIONS.map((name) => [name, count(totals[name] ?? out[name].length)]));
    out.truncated = Object.fromEntries(COLLECTIONS.map((name) => [name, truncated[name] === true]));
    const page = value.page && typeof value.page === 'object' ? value.page : {};
    out.page = { limit: count(page.limit) || 500, offset: count(page.offset), campaign_id: typeof page.campaign_id === 'string' ? page.campaign_id : null };
    out.capabilities = value.capabilities && typeof value.capabilities === 'object' ? value.capabilities : {};
    return out;
}

/** The next page appended to what is shown: records kept once (by id), totals and flags from the newer answer. */
export function mergeOverview(current, next) {
    const older = normaliseOverview(current);
    const newer = normaliseOverview(next);
    const merged = { ...newer };
    for (const name of COLLECTIONS) {
        const seen = new Set(older[name].map((record) => record?.id));
        merged[name] = [...older[name], ...newer[name].filter((record) => !seen.has(record?.id))];
    }
    return merged;
}

/** Where the next page starts. */
export function nextOffset(overview) {
    const { page } = normaliseOverview(overview);
    return page.offset + page.limit;
}

/** "Showing the newest N of T <collection>" for each collection the server cut short. */
export function truncationNotes(overview, names = COLLECTIONS) {
    const value = normaliseOverview(overview);
    return names.filter((name) => value.truncated[name]).map((name) => ({
        name, shown: value[name].length, total: value.totals[name],
        text: `Showing the newest ${value[name].length} of ${value.totals[name]} ${LABELS[name] || name}.`,
    }));
}

function ageMs(record, nowMs) {
    const at = Date.parse(record?.created_at);
    return Number.isFinite(at) ? nowMs - at : null;
}

/** A provider payout the owner may release after review: refused (unconfirmed), or pending for over a day. */
export function canReleasePayout(payout, nowMs = Date.now()) {
    if (!payout || payout.method !== 'stripe_connect' || payout.provider_reference) return false;
    if (payout.status === 'unconfirmed') return true;
    if (payout.status !== 'pending') return false;
    const age = ageMs(payout, nowMs);
    return age !== null && age > DAY_MS;
}

/** A funding request whose checkout was never created: the owner may abandon it. */
export function canAbandonFunding(funding, nowMs = Date.now()) {
    if (!funding || funding.session_id || funding.charge_id) return false;
    if (funding.status === 'unconfirmed') return true;
    if (funding.status !== 'creating') return false;
    const age = ageMs(funding, nowMs);
    return age !== null && age > DAY_MS;
}

/** Why the review form cannot be sent yet, or '' when it can. */
export function reviewProblem({ reviewed, reason }) {
    const text = typeof reason === 'string' ? reason.trim() : '';
    if (!reviewed) return 'Confirm that you checked this in the provider dashboard.';
    if (text.length < REASON_MIN) return `Write why, in at least ${REASON_MIN} characters.`;
    if (text.length > REASON_MAX) return `Keep the reason under ${REASON_MAX} characters.`;
    return '';
}

/** The body both review endpoints take (ReleaseRequest). */
export function reviewBody(reason) {
    return { reviewed_provider_dashboard: true, reason: String(reason || '').trim() };
}
