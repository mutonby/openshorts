import React, { useEffect, useMemo, useState } from 'react';
import { Layers, Loader2 } from 'lucide-react';
import { apiFetch, QuotaError, openQuotaWall } from '../lib/api';
import MontageBuilder from './MontageBuilder';

// Montages take up to 12 clips (montage.MAX_CLIPS).
const MAX_MONTAGE_CLIPS = 12;

function clipTitle(clip, index) {
  return clip?.video_title_for_youtube_short || clip?.title || `Clip ${index + 1}`;
}

// A finished job's clips grouped into themed collections (clip_collections.py):
// a series to post together or, self-hosted, a montage to cut from them.
export default function ClipCollections({ jobId, clips, geminiApiKey, localMode }) {
  const [collections, setCollections] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [montage, setMontage] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    setCollections(null);
    setError('');
    apiFetch(`/api/jobs/${jobId}/collections`, { signal: controller.signal })
      .then(response => (response.ok ? response.json() : null))
      .then(data => { if (!controller.signal.aborted && data) setCollections(data.collections); })
      .catch(() => { /* nothing saved yet, or offline: the button still works */ });
    return () => controller.abort();
  }, [jobId]);

  async function group() {
    if (pending) return;
    setPending(true);
    setError('');
    setNotice('');
    try {
      const response = await apiFetch(`/api/jobs/${jobId}/collections`, {
        method: 'POST',
        headers: geminiApiKey ? { 'X-Gemini-Key': geminiApiKey } : {},
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Could not group the clips.');
      setCollections(body.collections);
      if (!body.collections.length) setNotice('No theme links these clips strongly enough to group them.');
    } catch (failure) {
      if (failure instanceof QuotaError) {
        openQuotaWall(failure, 'collections');
      } else {
        setError(failure?.message || 'Could not group the clips.');
      }
    } finally {
      setPending(false);
    }
  }

  const montageClips = useMemo(() => (montage
    ? montage.clip_indexes.slice(0, MAX_MONTAGE_CLIPS).map(index => ({
      id: `${jobId}-${index}`, job_id: jobId, clip_index: index }))
    : []), [montage, jobId]);

  return (
    <section className="mb-4 rounded-card border border-rule bg-paper2 px-3 py-3 sm:px-4" aria-label="Collections">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="eyebrow">Collections</p>
          <p className="text-xs text-muted mt-1">Clips that belong together, to post as a series
            {localMode ? ' or cut into one montage' : ''}.</p>
        </div>
        <button type="button" className="btn-quiet text-xs px-3 py-1.5 disabled:opacity-45"
          onClick={group} disabled={pending}>
          {pending ? <Loader2 size={14} className="animate-spin" /> : <Layers size={14} />}
          {collections?.length ? 'regroup' : 'group into collections'}
        </button>
      </div>
      {error && <p role="alert" className="mt-2 text-xs text-danger">{error}</p>}
      {notice && <p role="status" className="mt-2 text-xs text-muted">{notice}</p>}
      {collections?.length > 0 && (
        <ol className="mt-3 grid gap-2 sm:grid-cols-2">
          {collections.map((collection, position) => (
            <li key={`${position}-${collection.title}`} className="rounded-input border border-rule bg-paper px-3 py-2.5">
              <p className="text-sm text-ink">{collection.title}</p>
              {collection.description && <p className="mt-1 text-xs text-muted">{collection.description}</p>}
              <ul className="mt-2 space-y-1">
                {collection.clip_indexes.map(index => (
                  <li key={index} className="text-xs text-ink2 truncate">
                    <span className="font-mono text-muted mr-1.5">#{index + 1}</span>
                    {clipTitle(clips[index], index)}
                  </li>
                ))}
              </ul>
              {localMode && (
                <button type="button" className="btn-quiet mt-2 text-[11px] px-2 py-1"
                  onClick={() => { setNotice(''); setMontage(collection); }}>
                  build montage
                </button>
              )}
            </li>
          ))}
        </ol>
      )}
      {localMode && montage && (
        <MontageBuilder clips={montageClips} onClose={() => setMontage(null)}
          onSubmitted={() => { setMontage(null); setNotice('Montage started: it appears under History when ready.'); }} />
      )}
    </section>
  );
}
