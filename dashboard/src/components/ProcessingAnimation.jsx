import React, { useEffect, useState, useRef, useMemo } from 'react';
import { Scan, Scissors, Activity, Radio, CheckCircle, Mail, Clock, Check } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiFetch } from '../lib/api';

const STAGES = [
  { id: 'download', label: 'Downloading' },
  { id: 'transcribe', label: 'Transcribing' },
  { id: 'moments', label: 'Picking best moments' },
  { id: 'render', label: 'Rendering Shorts' },
];

function inferStage(logs, progress) {
  if (progress && progress.total > 0) return 3;
  const text = (logs || []).slice(-12).join('\n').toLowerCase();
  if (!text) return 0;
  if (/(render|cutting|export|refram|clip\s*\d|subtitl|burn|ffmpeg|encoding|mux)/.test(text)) return 3;
  if (/(gemini|viral|moment|analyz|pick|select|score|hook|rank)/.test(text)) return 2;
  if (/(transcrib|whisper|diariz|audio|speech|word|vad)/.test(text)) return 1;
  return 0;
}

function formatEta(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 15) return 'Almost ready…';
  if (seconds < 60) return `~${Math.ceil(seconds / 10) * 10}s remaining`;
  const mins = Math.max(1, Math.round(seconds / 60));
  return `~${mins} min remaining`;
}

const ProcessingAnimation = ({
  media,
  isComplete,
  syncedTime,
  isSyncedPlaying,
  syncTrigger,
  logs = [],
  progress = null,
  sourceMinutes = null,
}) => {
  const [videoSrc, setVideoSrc] = useState(null);
  const [isYouTube, setIsYouTube] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const videoRef = useRef(null);
  const iframeRef = useRef(null);

  useEffect(() => {
    if (isComplete) return undefined;
    setElapsedSec(0);
    const t = setInterval(() => setElapsedSec((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [media, isComplete]);

  const activeStage = useMemo(() => {
    if (isComplete) return STAGES.length;
    const fromLogs = inferStage(logs, progress);
    // Gentle time-based floor when logs are sparse so the user never sees a frozen stage.
    const timeFloor = elapsedSec > 45 ? 2 : elapsedSec > 15 ? 1 : 0;
    return Math.max(fromLogs, Math.min(2, timeFloor));
  }, [isComplete, logs, progress, elapsedSec]);

  const progressPct = useMemo(() => {
    if (isComplete) return 100;
    if (activeStage === 3 && progress?.total > 0) {
      const ratio = Math.min(1, (progress.ready || 0) / progress.total);
      return Math.round(72 + ratio * 25);
    }
    const base = [12, 34, 58, 78][activeStage] || 12;
    const nudge = Math.min(14, Math.floor(elapsedSec / 6));
    return Math.min(94, base + nudge);
  }, [isComplete, activeStage, progress, elapsedSec]);

  const etaLabel = useMemo(() => {
    if (isComplete) return null;
    if (progress?.total > 0 && progress.ready > 0 && elapsedSec > 10) {
      const remainingClips = Math.max(0, progress.total - progress.ready);
      const secPerClip = Math.max(8, elapsedSec / Math.max(1, progress.ready + 1));
      return formatEta(remainingClips * secPerClip);
    }
    if (sourceMinutes && sourceMinutes > 0) {
      const estTotalSec = Math.max(40, Math.round(sourceMinutes * 8.5));
      return formatEta(Math.max(15, estTotalSec - elapsedSec));
    }
    const stageEstimates = [95, 70, 45, 25];
    return formatEta(Math.max(15, (stageEstimates[activeStage] || 60) - Math.min(25, Math.floor(elapsedSec / 3))));
  }, [isComplete, progress, elapsedSec, sourceMinutes, activeStage]);

  useEffect(() => {
    if (!media) return;

    if (media.type === 'file') {
      const url = URL.createObjectURL(media.payload);
      setIsYouTube(false);
      setVideoSrc(url);
      return () => URL.revokeObjectURL(url);
    } else if (media.type === 'server') {
      // Uploaded source served from the backend (survives a page reload).
      // The payload is the plain /api/source/<job> path, because that is what
      // gets persisted; the signed URL is minted here, at render, so a stored
      // session never carries a token that has since expired. A <video> tag
      // cannot send the bearer header itself, hence the round trip.
      setIsYouTube(false);
      let cancelled = false;
      const jobId = media.payload.split('/').pop();
      (async () => {
        try {
          const res = await apiFetch(`/api/source-url/${jobId}`);
          const { url } = await res.json();
          if (!cancelled && url) setVideoSrc(getApiUrl(url));
        } catch (e) {
          // Self-host, or a backend without the endpoint: the open path still
          // works there, and losing the preview is worse than an unsigned URL.
          if (!cancelled) setVideoSrc(getApiUrl(media.payload));
        }
      })();
      return () => { cancelled = true; };
    } else if (media.type === 'url') {
      setIsYouTube(true);
      const videoId = getYouTubeId(media.payload);
      setVideoSrc(videoId);
    }
  }, [media]);

  // Handle Sync Playback for Local Video
  useEffect(() => {
    if (!isYouTube && videoRef.current) {
      if (isSyncedPlaying) {
        // Sync Mode: Seek to time and Play. A non-finite time (a clip with no
        // start yet) would throw and take the whole tree down — skip the seek.
        if (Number.isFinite(syncedTime)) videoRef.current.currentTime = syncedTime;
        videoRef.current.play().catch(e => console.log("Auto-play prevented", e));
        videoRef.current.loop = false;
        videoRef.current.muted = true; // Keep muted to avoid double audio with clip
      } else {
        // Stop Sync: Pause. Once analysis is complete, resume the ambient loop.
        videoRef.current.pause();

        if (isComplete) {
             videoRef.current.loop = true;
             videoRef.current.play().catch(e => console.log("Ambient play prevented", e));
        }
      }
    }
  }, [syncedTime, isSyncedPlaying, isYouTube, isComplete, syncTrigger]);

  // Handle Sync Playback for YouTube (Basic Iframe Control via PostMessage)
  useEffect(() => {
    if (isYouTube && iframeRef.current && videoSrc) {
        const iframeWindow = iframeRef.current.contentWindow;
        if (isSyncedPlaying) {
             // Seek and Play
             iframeWindow.postMessage(JSON.stringify({ event: 'command', func: 'seekTo', args: [syncedTime, true] }), '*');
             iframeWindow.postMessage(JSON.stringify({ event: 'command', func: 'playVideo', args: [] }), '*');
        } else {
             // Pause
             iframeWindow.postMessage(JSON.stringify({ event: 'command', func: 'pauseVideo', args: [] }), '*');
        }
    }
  }, [syncedTime, isSyncedPlaying, isYouTube, videoSrc, syncTrigger]);


  const getYouTubeId = (url) => {
    const regExp = /^.*(youtu.be\/|v\/|u\/\w\/|embed\/|watch\?v=|&v=)([^#&?]*).*/;
    const match = url.match(regExp);
    return (match && match[2].length === 11) ? match[2] : null;
  };

  const containerClasses = `relative w-full aspect-[2/1] sm:aspect-video rounded-card overflow-hidden bg-black border border-rule2 group animate-fade transition-all duration-500
    ${isComplete && !isSyncedPlaying ? 'grayscale brightness-50 mb-4 sm:mb-8' : isComplete ? 'mb-4 sm:mb-8' : 'mb-3'}
    ${isSyncedPlaying ? 'ring-2 ring-brass ring-offset-2 ring-offset-black' : ''}`;

  const getVideoOpacityClass = () => {
    if (isSyncedPlaying) return 'opacity-100'; // Playing: Full visibility
    if (isComplete) return 'opacity-30';       // Idle Result: Darker
    return 'opacity-40 grayscale group-hover:grayscale-0'; // Processing: Dark + Grayscale effect
  };

  return (
    <div className="w-full">
      <div className={containerClasses}>
        {/* Video Layer */}
        <div className={`absolute inset-0 transition-all duration-700 ${getVideoOpacityClass()}`}>
          {isYouTube && videoSrc ? (
              <iframe
              ref={iframeRef}
              className={`w-full h-full ${isSyncedPlaying ? '' : 'pointer-events-none scale-110'}`}
              // Add enablejsapi=1 for postMessage control
              src={`https://www.youtube.com/embed/${videoSrc}?autoplay=1&mute=1&controls=0&loop=1&playlist=${videoSrc}&modestbranding=1&showinfo=0&rel=0&enablejsapi=1`}
              title="Processing Video"
              frameBorder="0"
              allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
            />
          ) : videoSrc ? (
            <video
              ref={videoRef}
              src={videoSrc}
              className="w-full h-full object-cover"
              autoPlay
              muted
              loop
              playsInline
            />
          ) : (
            <div className="w-full h-full flex items-center justify-center bg-paper">
               <div className="w-16 h-16 border-4 border-paper3 border-t-muted rounded-full animate-spin"></div>
            </div>
          )}
        </div>

        {/* Overlays - Hide when synced playing so user sees clean video */}
        {!isSyncedPlaying && !isComplete && (
          <>
              <div className="hidden sm:block absolute inset-0 bg-[linear-gradient(var(--rule-blueprint)_1px,transparent_1px),linear-gradient(90deg,var(--rule-blueprint)_1px,transparent_1px)] bg-[size:40px_40px] z-10 pointer-events-none"></div>
              <div className="absolute left-0 w-full h-[2px] bg-brass shadow-[0_0_15px_2px_var(--color-glow)] animate-[scan_2.5s_linear_infinite] z-20 pointer-events-none"></div>
              <div className="absolute left-0 w-full h-[15%] bg-[var(--color-paper-emit)] animate-[scan-overlay_2.5s_linear_infinite] z-10 pointer-events-none"></div>
          </>
        )}

        {/* Top HUD bar */}
        {!isSyncedPlaying && (
            <div className="absolute top-2.5 left-2.5 right-2.5 sm:top-4 sm:left-4 sm:right-4 z-30 flex items-start justify-between gap-2 pointer-events-none">
              <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/70 readout min-w-0 transition-colors duration-500 ${isComplete ? 'text-ok' : 'text-brass animate-pulse'}`}>
                {isComplete
                  ? <CheckCircle size={14} className="shrink-0" />
                  : <Scan size={14} className="shrink-0" />}
                <span className="truncate">{isComplete ? 'Analysis Complete' : `${STAGES[activeStage]?.label || 'Scanning'}…`}</span>
              </div>
              {!isComplete && etaLabel && (
                <div className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 bg-black/70 rounded-full readout text-ink shrink-0">
                  <Clock size={11} className="text-brass shrink-0" />
                  {etaLabel}
                </div>
              )}
            </div>
        )}

        {/* Visual Flair */}
        {!isSyncedPlaying && !isComplete && (
            <div className="hidden sm:block absolute inset-0 pointer-events-none z-20 overflow-hidden">
               <div className="absolute top-0 bottom-0 left-[35%] w-px border-r border-dashed border-brass opacity-40"></div>
               <div className="absolute top-0 bottom-0 right-[35%] w-px border-l border-dashed border-brass opacity-40"></div>
               <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-12 h-12 border border-rule2 rounded-full flex items-center justify-center">
                  <div className="w-1 h-1 bg-brass rounded-full animate-ping"></div>
               </div>
               <div className="absolute bottom-1/3 left-1/2 -translate-x-1/2 flex flex-col items-center justify-center gap-2 opacity-60">
                   <Scissors size={24} className="text-white/20" />
               </div>
            </div>
        )}

         {/* Synced Playing Indicator */}
         {isSyncedPlaying && (
             <div className="absolute top-2.5 right-2.5 sm:top-4 sm:right-4 z-30 badge-brass bg-black/70 animate-pulse">
                 <Activity size={12} /> Live Sync
             </div>
         )}

         {/* Bottom Info Bar */}
        {!isSyncedPlaying && !isComplete && (
            <div className="hidden sm:flex absolute bottom-0 left-0 right-0 p-4 bg-black/70 z-30 justify-between items-end border-t border-rule">
                <div className="readout text-brass space-y-1">
                   <div className="flex items-center gap-2"><Activity size={10} className="animate-pulse" /> {'>'} STAGE {activeStage + 1}/4: {(STAGES[activeStage]?.label || '').toUpperCase()}</div>
                   <div className="flex items-center gap-2"><Radio size={10} /> {'>'} GPU_PIPELINE: ACTIVE</div>
                </div>
                <div className="flex gap-1">
                   <div className="w-1 h-3 bg-brass opacity-40 animate-[pulse_0.5s_infinite]"></div>
                   <div className="w-1 h-5 bg-brass opacity-60 animate-[pulse_0.7s_infinite]"></div>
                   <div className="w-1 h-2 bg-brass opacity-30 animate-[pulse_0.4s_infinite]"></div>
                   <div className="w-1 h-4 bg-brass opacity-80 animate-[pulse_0.6s_infinite]"></div>
                   <div className="w-1 h-3 bg-brass opacity-50 animate-[pulse_0.5s_infinite]"></div>
                </div>
            </div>
        )}
      </div>

      {/* Staged Progress Bar + ETA + Safe-to-close Reassurance */}
      {!isComplete && (
        <div className="mb-4 space-y-3 animate-fade">
          <div className="rounded-card border border-rule bg-paper p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="text-ink font-medium">{STAGES[activeStage]?.label || 'Processing'}…</span>
              {etaLabel && (
                <span className="readout flex items-center gap-1 text-brass">
                  <Clock size={11} /> {etaLabel}
                </span>
              )}
            </div>
            <div className="h-1.5 rounded-full bg-paper3 overflow-hidden" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progressPct}>
              <div
                className="h-full bg-brass transition-all duration-700 ease-out"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 pt-0.5">
              {STAGES.map((stage, i) => {
                const done = i < activeStage;
                const current = i === activeStage;
                return (
                  <div
                    key={stage.id}
                    className={`flex items-center gap-1.5 text-[11px] leading-tight ${
                      done ? 'text-ok' : current ? 'text-ink font-medium' : 'text-muted/60'
                    }`}
                  >
                    <span className={`w-4 h-4 rounded-full flex items-center justify-center shrink-0 border text-[10px] ${
                      done
                        ? 'border-ok/40 bg-ok/10 text-ok'
                        : current
                          ? 'border-brass bg-brass/15 text-brass'
                          : 'border-rule text-muted/60'
                    }`}>
                      {done ? <Check size={10} /> : i + 1}
                    </span>
                    <span className="truncate">{stage.label}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="rounded-card border border-brass/35 bg-brass/5 px-3.5 py-2.5 flex items-start gap-2.5 text-xs text-ink2">
            <Mail size={15} className="text-brass shrink-0 mt-0.5" />
            <p className="leading-relaxed">
              <b className="text-ink font-medium">You can safely close this tab</b> — we&apos;ll email you the moment your clips are ready.
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default ProcessingAnimation;
