// What the dashboard does when a /api/status poll fails.
//
// A session restored from localStorage can point at a job the server no longer
// has: the Cloud sweep drops finished jobs after JOB_RETENTION_SECONDS (its
// clips live on in History), and a job the caller does not own answers 404 by
// design. A gone job ends the poll. A network drop or 5xx during a restart
// leaves the job id intact so progress can reconnect to the same job.

// 404 = purged or not yours, 403 = not yours, 410 = gone.
export const JOB_GONE_STATUSES = [403, 404, 410];

export const JOB_POLL_TIMEOUT = 15000;

export class JobPollError extends Error {
  constructor(status) {
    super(`Status check failed (${status})`);
    this.name = 'JobPollError';
    this.status = status;
  }
}

// 'gone'  → stop polling, clear the saved session, point the user at History.
// 'retry' → keep polling.
export function pollFailureAction(error) {
  const status = error && typeof error.status === 'number' ? error.status : null;
  if (status !== null && JOB_GONE_STATUSES.includes(status)) return 'gone';
  return 'retry';
}

export function waitForPoll(delay, signal) {
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
        const cancel = () => {
            clearTimeout(timer);
            reject(signal.reason);
        };
        const timer = setTimeout(() => {
            signal?.removeEventListener('abort', cancel);
            resolve();
        }, delay);
        signal?.addEventListener('abort', cancel, { once: true });
    });
}
