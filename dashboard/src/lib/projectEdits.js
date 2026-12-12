const RETRY_DELAYS = [1000, 2500, 5000, 10000, 20000, 30000];

export function createProjectEdits({ storage, storageKey, save, onError }) {
  const jobs = new Map();
  let running = false;

  function stateFor(id) {
    if (!jobs.has(id)) jobs.set(id, { entries: new Map(), timer: null, request: null, controller: null, attempts: 0 });
    return jobs.get(id);
  }

  function persist(id, state) {
    try {
      if (state.entries.size) storage.setItem(storageKey + id, JSON.stringify([...state.entries.values()]));
      else storage.removeItem(storageKey + id);
    } catch {
      onError(id, 'Browser storage is unavailable. Keep this tab open until the edits are saved.');
    }
  }

  function schedule(id, state, delay) {
    clearTimeout(state.timer);
    if (running) state.timer = setTimeout(() => { void flush(id); }, delay);
  }

  function flush(id, force = false) {
    const state = jobs.get(id);
    if (!running || !state?.entries.size) return Promise.resolve(true);
    if (force) state.attempts = 0;
    clearTimeout(state.timer);
    if (state.request) return state.request;
    const entries = [...state.entries.values()];
    const controller = new AbortController();
    state.controller = controller;
    state.request = Promise.resolve().then(() => {
      controller.signal.throwIfAborted();
      return save(id, entries, controller.signal);
    }).then(() => {
      if (jobs.get(id) !== state) return true;
      for (const clip of entries) {
        if (state.entries.get(clip.index) === clip) state.entries.delete(clip.index);
      }
      state.attempts = 0;
      persist(id, state);
      onError(id, '');
      if (state.entries.size) schedule(id, state, 0);
      else jobs.delete(id);
      return true;
    }, (error) => {
      if (jobs.get(id) !== state || controller.signal.aborted) return false;
      onError(id, 'Could not save all clip edits. Retry when the connection is available.');
      const status = error?.status;
      if ((!status || [404, 409, 429].includes(status) || status >= 500) && state.attempts < RETRY_DELAYS.length) {
        schedule(id, state, RETRY_DELAYS[state.attempts++]);
      }
      return false;
    }).finally(() => {
      state.request = null;
      state.controller = null;
    });
    return state.request;
  }

  function load(id) {
    if (jobs.has(id)) return;
    try {
      const entries = JSON.parse(storage.getItem(storageKey + id) || '[]');
      if (Array.isArray(entries) && entries.length) {
        const state = stateFor(id);
        for (const clip of entries) if (Number.isInteger(clip?.index)) state.entries.set(clip.index, clip);
      }
    } catch {
      onError(id, 'Saved edits could not be read from browser storage.');
    }
  }

  return {
    resume() { running = true; },
    pause() {
      running = false;
      for (const state of jobs.values()) {
        clearTimeout(state.timer);
        state.controller?.abort();
      }
    },
    load,
    queue(id, clip) {
      load(id);
      const state = stateFor(id);
      state.entries.set(clip.index, clip);
      state.attempts = 0;
      persist(id, state);
      schedule(id, state, 2000);
    },
    pending(id) {
      load(id);
      return [...(jobs.get(id)?.entries.values() || [])];
    },
    flush,
    discard(id) {
      const state = jobs.get(id);
      if (state) {
        clearTimeout(state.timer);
        state.controller?.abort();
      }
      jobs.delete(id);
      try {
        storage.removeItem(storageKey + id);
      } catch {
        onError(id, 'Could not remove saved edits from browser storage.');
      }
    },
  };
}

export function mergeProjectEdits(project, edits) {
  if (!edits.length) return project;
  const clips = new Map((project?.clips || []).map((clip) => [clip.index, clip]));
  for (const edit of edits) clips.set(edit.index, { ...clips.get(edit.index), ...edit });
  return { ...project, v: 1, clips: [...clips.values()] };
}
