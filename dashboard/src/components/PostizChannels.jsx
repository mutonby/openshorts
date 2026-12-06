import React, { useEffect, useState } from 'react';
import { Loader2, RefreshCw } from 'lucide-react';
import { apiJson } from '../lib/api';
import SegmentedControl from './ui/SegmentedControl';

// The channels connected in the server's own Postiz (postiz_publish.py).
// A channel OpenShorts cannot fill the settings of (a Pinterest board, a
// subreddit...) is offered only for drafts, finished in Postiz.
export default function PostizChannels({ selected, onChange, draft, disabled }) {
  const [channels, setChannels] = useState(null);
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let live = true;
    setError('');
    apiJson('/api/postiz/channels')
      .then((data) => { if (live) setChannels(Array.isArray(data.channels) ? data.channels : []); })
      .catch((failure) => {
        if (!live) return;
        setChannels([]);
        setError(failure?.detail || 'Could not load the Postiz channels.');
      });
    return () => { live = false; };
  }, [revision]);

  useEffect(() => {
    // A channel that can no longer be posted to leaves the selection.
    if (!channels) return;
    const usable = new Set(channels.filter((c) => !c.disabled && (draft || c.direct)).map((c) => c.id));
    const kept = selected.filter((id) => usable.has(id));
    if (kept.length !== selected.length) onChange(kept);
  }, [channels, draft, selected, onChange]);

  if (channels === null) {
    return <p className="text-xs text-muted flex items-center gap-2"><Loader2 size={14} className="animate-spin" /> loading postiz channels…</p>;
  }

  const options = channels.map((channel) => ({
    value: channel.id,
    label: channel.name,
    hint: channel.disabled ? 'disabled' : !channel.direct && !draft ? 'draft only' : channel.kind,
    disabled: disabled || channel.disabled || (!channel.direct && !draft),
  }));

  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <label className="eyebrow block">POSTIZ CHANNELS</label>
        <button type="button" className="btn-quiet text-[11px] px-2 py-1" onClick={() => setRevision((n) => n + 1)}
          disabled={disabled} aria-label="Reload Postiz channels">
          <RefreshCw size={12} /> reload
        </button>
      </div>
      {error && <p role="alert" className="mb-2 text-xs text-danger">{error}</p>}
      {!error && options.length === 0 && (
        <p className="text-xs text-muted">No channels connected in Postiz yet: connect them there, then reload.</p>
      )}
      {options.length > 0 && (
        <SegmentedControl multi columns={2} options={options} value={selected} onChange={onChange} />
      )}
    </div>
  );
}
