// Which "make clips" submission the screen belongs to (App.handleProcess).
// An upload can take minutes; meanwhile the user may open another project or
// start over. A submission whose answer arrives after that must not take the
// screen over: the job it started keeps running and is offered aside.

export function createSubmissionTracker() {
    let current = 0;
    return {
        // A new submission owns the screen from now on.
        begin() {
            current += 1;
            return current;
        },
        // The screen moved on (another project, a reset): no submission owns it.
        abandon() {
            current += 1;
        },
        isCurrent(token) {
            return token === current;
        },
    };
}

// A job id from the server is used in URLs: only a plain id is accepted.
export function plainJobId(value) {
    const id = typeof value === 'string' ? value.trim() : '';
    return /^[A-Za-z0-9_-]{1,128}$/.test(id) ? id : '';
}
