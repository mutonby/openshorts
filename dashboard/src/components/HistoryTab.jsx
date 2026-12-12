import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import { Loader2, Download, Film, FolderOpen, Layers, Trash2 } from 'lucide-react';
import { apiJson } from '../lib/api';
import { getApiUrl } from '../config';
import { track } from '../lib/analytics';
import DeleteProjectDialog from './DeleteProjectDialog';
import MontageBuilder from './MontageBuilder';
import MontageExports from './MontageExports';

const MAX_MONTAGE_CLIPS = 12;

// The signed-in user's saved video library (stored in R2). Private, signed links.
// Videos are grouped by project (job); re-openable projects get a "reopen"
// action that restores the whole job for further editing in the Clip Generator.
export default function HistoryTab({ local = false, onReopenProject, onProjectDeleted }) {
  const [videos, setVideos] = useState(null);
  const [projects, setProjects] = useState({});
  const [reopening, setReopening] = useState(null);
  const [reopenError, setReopenError] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [cursor, setCursor] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [montageClips, setMontageClips] = useState([]);
  const [buildMontage, setBuildMontage] = useState(false);
  const [exportsUpdate, setExportsUpdate] = useState(0);
  const request = useRef(null);
  const scroll = useRef(null);

  const load = useCallback(async (next = null) => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setLoading(true);
    setError('');
    const params = new URLSearchParams({ limit: '25' });
    if (next) params.set('cursor', next);
    try {
      const page = await apiJson(`/api/history?${params}`, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setVideos((previous) => [...new Map([
        ...(next ? previous || [] : []), ...(page.videos || []),
      ].map((video) => [video.id, video])).values()]);
      setProjects((previous) => ({
        ...(next ? previous : {}),
        ...Object.fromEntries((page.projects || []).map((project) => [project.job_id, project])),
      }));
      setCursor(page.next_cursor || null);
    } catch {
      if (!controller.signal.aborted) setError('Could not load this page of your library.');
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    return () => request.current?.abort();
  }, [load]);

  // Group videos by job, preserving the newest-first order of /api/history.
  const groups = useMemo(() => {
    const byJob = new Map();
    for (const v of videos || []) {
      const key = v.job_id || v.id;
      if (!byJob.has(key)) byJob.set(key, []);
      byJob.get(key).push(v);
    }
    return [...byJob.entries()];
  }, [videos]);

  const handleReopen = async (jobId) => {
    if (!onReopenProject || reopening) return;
    setReopening(jobId);
    setReopenError('');
    try {
      await onReopenProject(jobId);
      track('ProjectReopened');
    } catch (e) {
      setReopenError('Could not reopen this project. Please try again.');
      setReopening(null);
    }
  };

  const fmtDate = (iso) => (iso ? new Date(iso).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }) : '');

  const handleDeleted = (jobId) => {
    setVideos((items) => (items || []).filter((video) => video.job_id !== jobId));
    setMontageClips(items => items.filter(video => video.job_id !== jobId));
    setProjects((items) => {
      const next = { ...items };
      delete next[jobId];
      return next;
    });
    setDeleteTarget(null);
    onProjectDeleted?.(jobId);
  };

  const toggleMontageClip = (video, selected) => {
    setMontageClips(current => selected
      ? current.length < MAX_MONTAGE_CLIPS && !current.some(clip => clip.id === video.id) ? [...current, video] : current
      : current.filter(clip => clip.id !== video.id));
  };

  const montageSubmitted = () => {
    setBuildMontage(false);
    setMontageClips([]);
    setExportsUpdate(count => count + 1);
    scroll.current?.scrollTo({ top: 0, behavior: 'smooth' });
  };

  if (videos === null && loading) {
    return <div className="flex justify-center py-20"><Loader2 className="animate-spin text-brass" /></div>;
  }

  return (
    <div ref={scroll} className="h-full overflow-y-auto p-4 sm:p-8 max-w-5xl mx-auto animate-fade">
      <h1 className="font-display lowercase text-2xl text-ink mb-2">Your library</h1>
      <p className={`text-muted text-sm ${local ? 'mb-4' : 'mb-8'}`}>
        {local ? 'Reopen a project saved on this server to keep editing its clips.'
          : "All the shorts you've generated, saved while your plan is active. Kept for 7 days after your plan ends. Reopen a project to keep editing its clips."}
      </p>
      {local && <>
        {videos?.length > 0 && <div className="mb-6 flex flex-wrap items-center gap-2">
          <button type="button" className="btn-primary px-4 py-2 text-xs" disabled={montageClips.length < 2}
            onClick={() => setBuildMontage(true)}><Layers size={14} /> Build montage ({montageClips.length})</button>
          {!!montageClips.length && <button type="button" className="btn-quiet px-3 py-2 text-xs" onClick={() => setMontageClips([])}>Clear selection</button>}
          <p className="text-xs text-muted">Choose 2 to {MAX_MONTAGE_CLIPS} saved clips.</p>
        </div>}
        <MontageExports update={exportsUpdate} />
      </>}

      {error && <div className="flex items-center gap-3 text-danger text-sm" role="alert">
        <span>{error}</span>
        <button type="button" className="btn-quiet" onClick={() => load(videos ? cursor : null)}>retry</button>
      </div>}
      {reopenError && <p className="text-danger text-sm mb-4">{reopenError}</p>}

      {videos && videos.length === 0 && !cursor && !error && (
        <div className="text-center py-20 text-muted">
          <Film size={40} className="mx-auto mb-4 text-muted" />
          <p className="lowercase">No videos yet. Generate your first short from the Clip Generator.</p>
        </div>
      )}

      <div className="space-y-10">
        {groups.map(([jobId, vids]) => {
          const project = projects[jobId];
          return (
            <section key={jobId}>
              <div className="flex flex-wrap items-center justify-between gap-3 mb-4 pb-2 border-b border-rule">
                <div className="min-w-0">
                  <p className="text-sm text-ink font-medium truncate" title={project?.title || vids[0]?.title}>
                    {project?.title || vids[0]?.title || 'Project'}
                  </p>
                  <p className="readout mt-0.5">
                    {fmtDate(vids[0]?.created_at)} · {vids.length} clip{vids.length === 1 ? '' : 's'}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {project && onReopenProject && (
                    <button
                      onClick={() => handleReopen(jobId)}
                      disabled={!!reopening}
                      className="btn-ghost px-3 py-2 text-xs shrink-0"
                      title="Restore this project in the Clip Generator to keep editing subtitles, hooks, effects and dubbing"
                    >
                      {reopening === jobId
                        ? <><Loader2 size={14} className="animate-spin" /> reopening…</>
                        : <><FolderOpen size={14} /> reopen project</>}
                    </button>
                  )}
                  {vids[0]?.job_id && (
                    <button
                      type="button"
                      onClick={() => setDeleteTarget({ jobId, title: project?.title || vids[0]?.title })}
                      disabled={!!reopening}
                      className="btn-quiet px-3 py-2 text-xs shrink-0"
                    >
                      <Trash2 size={14} /> delete project
                    </button>
                  )}
                </div>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 sm:gap-5">
                {vids.map((v) => (
                  <div key={v.id} className="card card-hover overflow-hidden group">
                    <div className="aspect-[9/16] bg-black">
                      {v.view_url && <video src={getApiUrl(v.view_url)} controls preload="metadata" className="w-full h-full object-contain" />}
                    </div>
                    <div className="p-3">
                      <p className="text-sm text-ink font-medium line-clamp-2 mb-1" title={v.title}>{v.title || 'Short'}</p>
                      <div className="flex items-center justify-between">
                        <span className="readout">{fmtDate(v.created_at)}</span>
                        {v.download_url && <a href={getApiUrl(v.download_url)} className="text-micro font-mono uppercase text-brass hover:text-ink flex items-center gap-1 transition-colors" title="Download">
                          <Download size={14} /> Download
                        </a>}
                      </div>
                      {local && Number.isInteger(v.clip_index) && <label className="mt-3 flex cursor-pointer items-center gap-2 border-t border-rule pt-2 text-xs text-ink2">
                        <input type="checkbox" aria-label={`Select ${v.title || 'short'} for montage`}
                          checked={montageClips.some(clip => clip.id === v.id)}
                          disabled={montageClips.length >= MAX_MONTAGE_CLIPS && !montageClips.some(clip => clip.id === v.id)}
                          onChange={event => toggleMontageClip(v, event.target.checked)} /> For montage
                      </label>}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          );
        })}
      </div>
      {cursor && !error && (
        <button type="button" className="btn-ghost mt-8" disabled={loading} onClick={() => load(cursor)}>
          {loading ? 'loading…' : 'load older clips'}
        </button>
      )}
      {deleteTarget && (
        <DeleteProjectDialog project={deleteTarget} onClose={() => setDeleteTarget(null)} onDeleted={handleDeleted} />
      )}
      {local && buildMontage && <MontageBuilder clips={montageClips} onClose={() => setBuildMontage(false)} onSubmitted={montageSubmitted} />}
    </div>
  );
}
