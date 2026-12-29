// Browser page translation (Chrome, Edge, Safari) wraps each text node in a
// <font>, so the node React holds is no longer a child of the parent React
// thinks it is. The next removeChild / insertBefore throws NotFoundError in the
// middle of a commit and takes the whole page down. React has no recovery for
// it (https://github.com/facebook/react/issues/11538), so both methods are made
// tolerant: a node that moved is removed from where it really is.

/** Call once, before React mounts. `send(event, props)` gets one event per load at most. */
export function installDomTranslationGuard(send) {
  if (typeof Node !== 'function' || Node.prototype.__domTranslationGuard) return;
  Node.prototype.__domTranslationGuard = true;

  let reported = false;
  const report = (method) => {
    if (reported) return;
    reported = true;
    try {
      send('dom_translation_guard_hit', {
        method,
        // No query or hash: they can carry sign-in tokens.
        url: window.location.origin + window.location.pathname,
        lang: document.documentElement.lang || '',
      });
    } catch (_) {
      /* analytics must never break the guard */
    }
  };

  const { removeChild, insertBefore } = Node.prototype;

  Node.prototype.removeChild = function (child) {
    if (child && child.parentNode !== this) {
      // Already detached: nothing to remove, and no translation involved.
      if (!child.parentNode) return child;
      report('removeChild');
      return removeChild.call(child.parentNode, child);
    }
    return removeChild.call(this, child);
  };

  Node.prototype.insertBefore = function (node, reference) {
    if (reference && reference.parentNode !== this) {
      report('insertBefore');
      // The reference is elsewhere, so its position means nothing here: keep
      // the node in the right parent, at the end.
      return this.appendChild(node);
    }
    return insertBefore.call(this, node, reference);
  };
}
