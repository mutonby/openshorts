import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { Upload, Sparkles, Youtube, Instagram, Share2, ChevronDown, Check, Activity, LayoutDashboard, Settings, Plus, History, X, Terminal, Shield, LayoutGrid, Image, Globe, RotateCcw, Calendar, AlertTriangle, KeyRound, Bot, Users, Smartphone, ExternalLink, Copy, CheckCircle2, Mail, Loader2, Download, Menu, Lock, Rocket, Trash2, Radio } from 'lucide-react';
import KeyInput from './components/KeyInput';
import CreateClips from './components/CreateClips';
import { BRAND, LOGO, UPSTREAM_URL } from './lib/brand';
import { SelectionNote } from './components/ClipReport';
import { canReplace } from './lib/autoClips';
import { ORDERS, clipsCsv, clipsText, needsAttention, ordered } from './lib/clipSheet';
import CandidateReview from './components/CandidateReview';
import DiscoveryPreview, { EarlyPreviewCard } from './components/DiscoveryPreview';
import McpConnectCard from './components/McpConnectCard';
import ResultCard from './components/ResultCard';
import ClipCollections from './components/ClipCollections';
import ProcessingAnimation from './components/ProcessingAnimation';
import { clipProgress, lastJobError, FREE_CLIPS_PER_VIDEO, FREE_CLIPS_QUIET, MAX_CLIPS_PER_VIDEO } from './lib/clipProgress';
import ThumbnailStudio from './components/ThumbnailStudio';
import SaaShortsTab from './components/SaaShortsTab';
import UGCGallery from './components/UGCGallery';
import ScheduleWeekModal from './components/ScheduleWeekModal';
import ContentCalendar from './components/ContentCalendar';
import DesktopPublishingTab from './components/DesktopPublishingTab';
import LocalProviderSetup from './components/LocalProviderSetup';
import LocalRetentionSettings from './components/LocalRetentionSettings';
import LocalAiUsage from './components/LocalAiUsage';
import LocalCaptionVocabulary from './components/LocalCaptionVocabulary';
import SelfHostedAutomationTab from './components/SelfHostedAutomationTab';
import LocalMarketplaceTab from './components/LocalMarketplaceTab';
import LocalGenerationTab from './components/LocalGenerationTab';
import ClipEditor from './components/ClipEditor';
import ReframeEditor from './components/ReframeEditor';
import UsageMeter from './components/UsageMeter';
import TopUpModal from './components/TopUpModal';
import BillingNotice from './components/BillingNotice';
import WatermarkModal, { watermarkNoticeDismissed } from './components/WatermarkModal';
import { getApiUrl } from './config';
import PlanChoiceModal from './components/PlanChoiceModal';
import ClipTutorial from './components/ClipTutorial';
import OnboardingSurvey from './components/OnboardingSurvey';
import TrialUpgradeModal from './components/TrialUpgradeModal';
import LoginModal from './components/LoginModal';
import TrialGate from './components/TrialGate';
import AdvancedBanner from './components/AdvancedBanner';
import HistoryTab from './components/HistoryTab';
import LiveReplaysTab from './components/LiveReplaysTab';
import DeleteProjectDialog from './components/DeleteProjectDialog';
import AutopilotTab from './components/AutopilotTab';
import ProfileMenu from './components/ProfileMenu';
import Modal from './components/ui/Modal';
import { useAuth } from './contexts/AuthContext';
import { apiFetch, apiJson, QuotaError, QUOTA_WALL_EVENT, openQuotaWall } from './lib/api';
import { SOCIAL_PLATFORMS } from './lib/socialPlatforms';
import { track } from './lib/analytics';
import { readConnectReturn, stripConnectReturn } from './lib/connectReturn';
import { rememberTabAfterLogin } from './lib/tabAfterLogin';
import { JOB_POLL_TIMEOUT, JobPollError, pollFailureAction, waitForPoll } from './lib/jobPoll';
import { captionStylePayload } from './lib/captionStyle';
import { createProjectEdits, mergeProjectEdits } from './lib/projectEdits';
import { plainError, plainServerText } from './lib/errors';
import { createSubmissionTracker, plainJobId } from './lib/submissions';
import { bulkCaptionInput } from './lib/bulkCaptions';
import { useFocusTrap } from './lib/focusTrap';

// Obfuscation, NOT encryption: XOR with a key compiled into the public bundle,
// then Base64. It only keeps the keys from being readable at a glance in
// localStorage; anything that can run script on this origin can reverse it.
const SECRET_KEY = import.meta.env.VITE_ENCRYPTION_KEY || "OpenShorts-Static-Salt-Change-Me";
const ENCRYPTION_PREFIX = "ENC:";

const encrypt = (text) => {
  if (!text) return '';
  try {
    const xor = text.split('').map((c, i) =>
      String.fromCharCode(c.charCodeAt(0) ^ SECRET_KEY.charCodeAt(i % SECRET_KEY.length))
    ).join('');
    return ENCRYPTION_PREFIX + btoa(xor);
  } catch (e) {
    console.error("Encryption failed", e);
    return text;
  }
};

const decrypt = (text) => {
  if (!text) return '';
  if (text.startsWith(ENCRYPTION_PREFIX)) {
    try {
      const raw = text.slice(ENCRYPTION_PREFIX.length);
      // Check if it's plain base64 or our custom XOR (simple try)
      const xor = atob(raw);
      const result = xor.split('').map((c, i) =>
        String.fromCharCode(c.charCodeAt(0) ^ SECRET_KEY.charCodeAt(i % SECRET_KEY.length))
      ).join('');
      return result;
    } catch (e) {
      // Fallback if decryption fails (might be old plain text)
      return '';
    }
  }
  // Backward compatibility: If no prefix, assume old plain text (or return empty if you want to force re-login)
  // For migration: Return text as is, so it populates the field, and next save will encrypt it.
  return text;
};

// Simple TikTok icon sine Lucide might not have it or it varies
const TikTokIcon = ({ size = 16, className = "" }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill="currentColor" className={className}>
    <path d="M19.589 6.686a4.793 4.793 0 0 1-3.77-4.245V2h-3.445v13.672a2.896 2.896 0 0 1-5.201 1.743l-.002-.001.002.001a2.895 2.895 0 0 1 3.183-4.51v-3.5a6.329 6.329 0 0 0-5.394 10.692 6.33 6.33 0 0 0 10.857-4.424V8.687a8.182 8.182 0 0 0 4.773 1.526V6.79a4.831 4.831 0 0 1-1.003-.104z" />
  </svg>
);

// Cloud accounts get an auto-generated opaque id (os_<hash>) as username —
// meaningless to the user, so the selector shows connected networks instead.
const isAutoProfileId = (username) => /^os_[0-9a-f]/i.test(username || "");

/* The job a signed-out visitor started, parked until they come back signed in.
 *
 * Pressing "get free clips" without a session used to open the login modal and
 * drop the work on the floor: the magic link lands on a fresh document, so the
 * pasted URL was gone and the highest-intent step in the funnel ended in an
 * empty form. The same is true of the Google round trip.
 *
 * So the request is written down before the redirect and replayed after it.
 * localStorage rather than sessionStorage because the magic link usually opens
 * in a new tab, and a TTL because a request parked last week is not what the
 * user is doing now. File uploads cannot be serialised (a File is not JSON), so
 * those are only resumed within the same document, via the in-memory fallback. */
const PENDING_JOB_KEY = 'os_pending_job';
const PENDING_JOB_TTL_MS = 60 * 60 * 1000;
let pendingJobInMemory = null;

function stashPendingJob(data) {
  const stamp = Date.now();
  const entry = { stamp, data: { ...data, payload: typeof data?.payload === 'string' ? data.payload : null } };
  pendingJobInMemory = { stamp, data };
  try {
    localStorage.setItem(PENDING_JOB_KEY, JSON.stringify(entry));
  } catch (_) { /* private mode: the in-memory copy still covers same-document flows */ }
  return stamp;
}

function peekPendingJob() {
  try {
    const raw = localStorage.getItem(PENDING_JOB_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed?.data?.payload && Date.now() - (parsed.stamp || 0) < PENDING_JOB_TTL_MS) {
        return parsed;
      }
      localStorage.removeItem(PENDING_JOB_KEY);
    }
  } catch (_) { /* ignore */ }
  // A File cannot survive a reload; this covers a sign-in that did not reload.
  if (pendingJobInMemory && Date.now() - pendingJobInMemory.stamp < PENDING_JOB_TTL_MS) {
    return pendingJobInMemory;
  }
  return null;
}

function clearPendingJob() {
  pendingJobInMemory = null;
  try {
    localStorage.removeItem(PENDING_JOB_KEY);
  } catch (_) { /* ignore */ }
}

const formatRetention = (seconds) => {
  if (seconds >= 86400) return `${Math.round(seconds / 86400)} day${seconds >= 172800 ? 's' : ''}`;
  if (seconds >= 3600) return `${Math.round(seconds / 3600)} hour${seconds >= 7200 ? 's' : ''}`;
  return `${Math.max(1, Math.round(seconds / 60))} min`;
};

// TikTok, Instagram and YouTube have their own icons above; the rest come from the shared list.
const EXTRA_NETWORKS = SOCIAL_PLATFORMS.slice(3);

const ProfileNetworkIcons = ({ profile, size = 12 }) => (
  <span className="flex items-center gap-1.5">
    <span className={profile?.connected?.includes('tiktok') ? 'text-ink' : 'text-muted opacity-40'}>
      <TikTokIcon size={size} />
    </span>
    <span className={profile?.connected?.includes('instagram') ? 'text-ink' : 'text-muted opacity-40'}>
      <Instagram size={size} />
    </span>
    <span className={profile?.connected?.includes('youtube') ? 'text-ink' : 'text-muted opacity-40'}>
      <Youtube size={size} />
    </span>
    {EXTRA_NETWORKS.map((p) => (
      <span key={p.value} className={profile?.connected?.includes(p.value) ? 'text-ink' : 'text-muted opacity-40'}>
        <p.Icon size={size} />
      </span>
    ))}
  </span>
);

const UserProfileSelector = ({ profiles, selectedUserId, onSelect, onConnect }) => {
  const [isOpen, setIsOpen] = useState(false);

  if (!profiles || profiles.length === 0) return null;

  const selectedProfile = profiles.find(p => p.username === selectedUserId) || profiles[0];
  const autoId = isAutoProfileId(selectedProfile?.username);

  return (
    <div className="relative z-50">
      <button
        onClick={() => setIsOpen(!isOpen)}
        aria-label="social profile"
        /* Phone: avatar + chevron only. A 180px pill next to the menu button,
           the section title and the minutes meter overflowed a 360px header. */
        className="flex items-center justify-between gap-1 bg-paper2 border border-rule2 rounded-input px-2 sm:px-3 py-2 text-sm text-ink2 hover:bg-paper3 transition-colors sm:min-w-[180px]"
      >
        <span className="flex items-center gap-2">
          <div className="w-5 h-5 rounded-full bg-paper3 border border-rule flex items-center justify-center font-mono text-micro text-brass shrink-0">
            {autoId ? "S" : (selectedProfile?.username?.substring(0, 1).toUpperCase() || "U")}
          </div>
          {autoId ? (
            <span className="hidden sm:flex"><ProfileNetworkIcons profile={selectedProfile} size={13} /></span>
          ) : (
            <span className="hidden sm:block font-medium text-ink truncate max-w-[100px]">{selectedProfile?.username || "Select User"}</span>
          )}
        </span>
        <ChevronDown size={14} className={`text-muted transition-transform ${isOpen ? 'rotate-180' : ''}`} />
      </button>

      {isOpen && (
        <div className="absolute top-full mt-2 right-0 w-64 card overflow-hidden">
          <div className="max-h-60 overflow-y-auto custom-scrollbar">
            {profiles.map((profile) => (
              <button
                key={profile.username}
                onClick={() => {
                  onSelect(profile.username);
                  setIsOpen(false);
                }}
                className="w-full flex items-center justify-between px-4 py-3 hover:bg-paper3 transition-colors text-left group border-b border-rule last:border-0"
              >
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 rounded-full bg-paper3 flex items-center justify-center font-mono text-micro text-ink border border-rule shrink-0">
                    {isAutoProfileId(profile.username) ? "S" : profile.username.substring(0, 2).toUpperCase()}
                  </div>
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-ink2 group-hover:text-ink transition-colors truncate">
                      {isAutoProfileId(profile.username)
                        ? `Social profile ${profiles.indexOf(profile) + 1}`
                        : profile.username}
                    </div>
                    <div className="flex gap-2 mt-0.5">
                      {/* Status indicators */}
                      <div className={`flex items-center gap-1 ${profile.connected.includes('tiktok') ? 'text-ink2' : 'text-muted opacity-40'}`}>
                        <TikTokIcon size={10} />
                      </div>
                      <div className={`flex items-center gap-1 ${profile.connected.includes('instagram') ? 'text-ink2' : 'text-muted opacity-40'}`}>
                        <Instagram size={10} />
                      </div>
                      <div className={`flex items-center gap-1 ${profile.connected.includes('youtube') ? 'text-ink2' : 'text-muted opacity-40'}`}>
                        <Youtube size={10} />
                      </div>
                      {EXTRA_NETWORKS.map((p) => (
                        <div key={p.value} className={`flex items-center gap-1 ${profile.connected.includes(p.value) ? 'text-ink2' : 'text-muted opacity-40'}`}>
                          <p.Icon size={10} />
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
                {selectedUserId === profile.username && <Check size={14} className="text-brass shrink-0" />}
              </button>
            ))}
          </div>
          {/* For managed users this dropdown otherwise does nothing (one profile,
              nothing to switch) — its real job is being the door to connecting
              the greyed-out networks it displays. */}
          {onConnect && (
            <button
              onClick={() => { setIsOpen(false); onConnect(); }}
              className="w-full flex items-center gap-2 px-4 py-3 text-sm text-brass hover:bg-paper3 transition-colors text-left border-t border-rule"
            >
              <Share2 size={14} /> Connect / manage accounts
            </button>
          )}
        </div>
      )}
    </div>
  );
};

const SESSION_KEY = 'openshorts_session';

// The server's own explanation for a rejected/failed job, readable: FastAPI
// answers {"detail": "..."} or {"detail": {"message": ...}}. Showing the raw
// JSON (or a generic "failed") hid actionable reasons such as "this video is
// only 30s long", and new users in the tutorial saw only "That run failed".
// A failed job's Python exception is put in plain words without server
// paths (lib/errors.plainServerText).
const readableError = (raw) => plainServerText(raw, 'Something went wrong.');
// Matches the self-host JOB_RETENTION_SECONDS default. A restore whose job was
// already purged server-side (Cloud keeps it 1 h) gets a 404 from the status
// poll, which clears the saved session (see lib/jobPoll.js).
const SESSION_MAX_AGE = 86400000; // 24 hours

const pollJob = async (jobId, options = {}) => {
  const timeout = AbortSignal.timeout(JOB_POLL_TIMEOUT);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;
  const res = await apiFetch(`/api/status/${jobId}`, { ...options, signal });
  if (!res.ok) throw new JobPollError(res.status);
  return res.json();
};

function clipIndexAt(clip, position) {
  return Number.isInteger(clip.clip_index) ? clip.clip_index : position;
}

/** A state updater that keeps the current value when ``next`` has the same
 * content, so polling the same job state does not re-render its subtree. */
function keepIfSame(next) {
  return (prev) => {
    if (prev === next || prev == null || next == null) return next;
    try {
      return JSON.stringify(prev) === JSON.stringify(next) ? prev : next;
    } catch {
      return next;
    }
  };
}

function App() {
  // Cloud auth/billing session (inert when billing is disabled).
  const { billingEnabled, isManaged, isSignedIn, me, plan, refreshMe, jobRetentionSeconds, localLlm, loading: authLoading } = useAuth();
  const sessionKey = billingEnabled ? `${SESSION_KEY}:${me?.user?.id || 'signed-out'}` : SESSION_KEY;
  const [showLogin, setShowLogin] = useState(false);
  const [showTopUp, setShowTopUp] = useState(false);
  // Free plan: "want the watermark off?" once per job, when the clips land.
  const [showWmNotice, setShowWmNotice] = useState(false);
  const wmNoticedJobRef = useRef(null);
  const [showPlanChoice, setShowPlanChoice] = useState(false);
  const [tutorialPhase, setTutorialPhase] = useState(null); // null | intro | coach | celebrate
  const [showTrialUpgrade, setShowTrialUpgrade] = useState(false);
  const [topUpInfo, setTopUpInfo] = useState({});
  // {processed_minutes, total_minutes} when the running/finished job clips
  // only the first part of the source (the quota wall's free offer).
  const [partialJob, setPartialJob] = useState(null);
  // The free plan's first video, clipped whole past the 20-minute balance.
  const [firstVideoJob, setFirstVideoJob] = useState(false);
  // {position, ahead, eta_seconds} while the job waits in line, else null.
  const [queueInfo, setQueueInfo] = useState(null);
  const [jobReconnecting, setJobReconnecting] = useState(false);
  // A free video far back in a saturated queue: the server says later
  // arrivals can still pass it (eta_is_minimum) and its minimum wait is long.
  // The first seconds of a new video are never this (it enters at the front
  // of a lane that serves its newest first), so nobody is told "hours" for a
  // video that starts in ten minutes.
  const queueSlow = Boolean(billingEnabled && queueInfo && queueInfo.eta_is_minimum
    && queueInfo.ahead > 0 && queueInfo.eta_seconds >= 20 * 60
    && !['starter', 'creator', 'pro'].includes(plan));
  const queueSlowSeenRef = useRef(false);
  useEffect(() => {
    if (!queueInfo) { queueSlowSeenRef.current = false; return; }
    if (queueSlow && !queueSlowSeenRef.current) {
      queueSlowSeenRef.current = true;
      track('QueueSlowSeen', { props: { position: String(queueInfo.position) } });
    }
  }, [queueSlow, queueInfo]);
  // Why the last job could not start or failed, in plain words (or '').
  const [jobError, setJobError] = useState('');
  // Durable R2 URLs (per clip index) for the current job — used as a fallback when
  // the ephemeral local /videos/ files have been cleaned up (e.g. after a reload).
  const [durableClips, setDurableClips] = useState({});

  const [apiKey, setApiKey] = useState(localStorage.getItem('gemini_key') || '');
  // Social API State - Load encrypted or plain
  const [uploadPostKey, setUploadPostKey] = useState(() => {
    const stored = localStorage.getItem('uploadPostKey_v3');
    if (stored) return decrypt(stored);
    return '';
  });
  // ElevenLabs API State - Load encrypted
  const [elevenLabsKey, setElevenLabsKey] = useState(() => {
    const stored = localStorage.getItem('elevenLabsKey_v1');
    if (stored) return decrypt(stored);
    return '';
  });

  // fal.ai API State - Load encrypted
  const [falKey, setFalKey] = useState(() => {
    const stored = localStorage.getItem('falKey_v1');
    if (stored) return decrypt(stored);
    return '';
  });

  const [uploadPostKeyCommitted, setUploadPostKeyCommitted] = useState(uploadPostKey);
  const [uploadUserId, setUploadUserId] = useState(() => localStorage.getItem('uploadUserId') || '');
  const [localProviders, setLocalProviders] = useState({ items: [], loading: true, error: '' });
  const [localRetention, setLocalRetention] = useState(null);
  const [localGenerationEditor, setLocalGenerationEditor] = useState('local');
  const localMode = !authLoading && !billingEnabled;
  const retentionSeconds = localMode && localRetention
    ? (localRetention.keep_projects ? 0 : localRetention.retention_days * 86400)
    : jobRetentionSeconds;
  const uploadPostProvider = localProviders.items.find((provider) => provider.id === 'upload_post');
  const localUploadPostConfigured = localMode && Boolean(
    uploadPostProvider?.fields?.find((field) => field.name === 'api_key')?.configured,
  );
  const localPostizConfigured = localMode && Boolean(
    localProviders.items.find((provider) => provider.id === 'postiz')?.configured,
  );
  const localUploadProfile = uploadPostProvider?.fields?.find((field) => field.name === 'profile')?.value;
  // An ElevenLabs key saved under Settings → Server providers: /api/translate
  // uses it when the browser sends none (self-host only).
  const localElevenLabsConfigured = localMode && Boolean(
    localProviders.items.find((provider) => provider.id === 'elevenlabs')?.configured,
  );
  const [userProfiles, setUserProfiles] = useState([]); // List of {username, connected: []}
  // Post-generation social nudge: shown at the results peak until the user
  // either connects a network or dismisses it. Only 2.7% of cloud users who
  // reach the social flow ever connect an account — this is the moment (clips
  // just appeared) with the best odds of moving that number.
  const [socialNudgeDismissed, setSocialNudgeDismissed] = useState(() => {
    try { return localStorage.getItem('os_social_nudge_dismissed') === '1'; } catch (_) { return false; }
  });
  // Autopilot nudge, same results peak, ahead of the social one: the sign-up
  // survey's "autopilot" goal pays about twice the "clips" one, and 95% of
  // users never come back a second day; Autopilot is the one feature that
  // works without them coming back. Gone once clicked or dismissed.
  const [autopilotNudgeDismissed, setAutopilotNudgeDismissed] = useState(() => {
    try { return localStorage.getItem('os_autopilot_nudge_dismissed') === '1'; } catch (_) { return false; }
  });
  const [autopilotOn, setAutopilotOn] = useState(false);
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [jobId, setJobId] = useState(null);
  const [status, setStatus] = useState('idle'); // idle, processing, complete, error
  const [results, setResults] = useState(null);
  const [transcriptIndexJob, setTranscriptIndexJob] = useState(null);
  const [firstPreview, setFirstPreview] = useState(null);
  const [openDiscoveryPreview, setOpenDiscoveryPreview] = useState(null);
  const discoveryPreview = firstPreview?.jobId === jobId ? firstPreview : null;
  const [firstExportLink, setFirstExportLink] = useState(null);
  const [firstExportStatus, setFirstExportStatus] = useState(null);
  const exportLink = firstExportLink?.parentId === jobId ? firstExportLink : null;
  const earlyExport = exportLink && (firstExportStatus?.link === exportLink ? firstExportStatus : { status: 'queued' });
  const syncFirstPreview = useCallback((data, id) => {
    setFirstPreview(keepIfSame(data.first_preview ? { ...data.first_preview, jobId: id } : null));
    if (data.first_export_id) {
      setFirstExportLink((link) => link?.parentId === id && link.exportId === data.first_export_id
        ? link : { parentId: id, exportId: data.first_export_id });
    }
  }, []);
  const [canPauseDiscovery, setCanPauseDiscovery] = useState(false);
  const [discoveryAction, setDiscoveryAction] = useState('');
  const [discoveryActionError, setDiscoveryActionError] = useState('');
  const [repairingClip, setRepairingClip] = useState(null);
  const [repairError, setRepairError] = useState('');
  const [replaceError, setReplaceError] = useState('');
  // A submission answered after the user opened another project (or started
  // over): its job runs on, offered here instead of taking the screen over.
  // { jobId } when it started, { error } when it could not.
  const [backgroundJob, setBackgroundJob] = useState(null);
  const submissions = useRef(null);
  if (!submissions.current) submissions.current = createSubmissionTracker();
  // Best clips first. The backend hands them back in transcript order, which
  // buries the strongest one wherever it happens to fall in the video — and
  // the first card is the one people actually watch and publish.
  //
  // The clip_index in project metadata survives missing renders and sorting.
  // Older results use the clip's original array position.
  const rankedClips = useMemo(() => {
    const clips = results?.clips;
    if (!Array.isArray(clips)) return [];
    return clips
      .map((clip, index) => ({ clip, index: clipIndexAt(clip, index) }))
      .sort((a, b) => {
        if (a.clip?.assessment && b.clip?.assessment) return 0;
        const sa = Number.isFinite(a.clip?.predicted_score) ? a.clip.predicted_score : -1;
        const sb = Number.isFinite(b.clip?.predicted_score) ? b.clip.predicted_score : -1;
        // Ties (and clips with no score at all) keep transcript order.
        return sb - sa || a.index - b.index;
      });
  }, [results]);
  const [clipOrder, setClipOrder] = useState('best');
  const [attentionOnly, setAttentionOnly] = useState(false);
  const attentionCount = useMemo(() => rankedClips.filter(({ clip }) => needsAttention(clip)).length, [rankedClips]);
  const shownClips = useMemo(() => {
    const list = ordered(rankedClips, clipOrder);
    return attentionOnly ? list.filter(({ clip }) => needsAttention(clip)) : list;
  }, [rankedClips, clipOrder, attentionOnly]);
  // Bulk subtitles: apply one style to every clip of the job (triggered from
  // within a clip's subtitle modal via "apply to all").
  const [bulkSub, setBulkSub] = useState({ running: false, current: 0, total: 0, errors: 0 });
  const [downloadingAll, setDownloadingAll] = useState(false);
  // Pre-flight quality gate: { info: {max_height, min_height, cookies_invalid}, data }
  const [qualityGate, setQualityGate] = useState(null);
  const [logs, setLogs] = useState([]);
  // When each server log line arrived (epoch s, parallel to logs), from /api/status.
  const [logTimes, setLogTimes] = useState([]);
  // Clips picked and finished so far, read from the running job's log, so the
  // results panel can say "3/5" instead of an open-ended wait.
  const progress = useMemo(() => clipProgress(logs), [logs]);
  const clipsMaking = status === 'processing' && progress.total > 0;
  const indexingTranscript = status === 'processing' && jobId && transcriptIndexJob === jobId;
  // Collapsed on phones: the log tail is the least useful thing on a 360px
  // screen and it was pushing the actual clips a full scroll down.
  const [logsVisible, setLogsVisible] = useState(() => {
    try { return window.innerWidth >= 768; } catch { return true; }
  });
  const [processingMedia, setProcessingMedia] = useState(null);
  const [activeTab, setActiveTab] = useState('dashboard'); // dashboard, settings
  // Mobile only: the full nav lives in a drawer behind the header's menu button.
  const [navOpen, setNavOpen] = useState(false);
  // Reopened-project state (paid mode): per-clip {index, server_file, active_layers}
  // restored from the backend so ResultCards resume editing where they left off.
  const [projectState, setProjectState] = useState(null);
  // True when the current job was reopened from the library: its source video
  // was never persisted, so the session must not fall back to /api/source.
  const [noSource, setNoSource] = useState(false);

  const [sessionRecovered, setSessionRecovered] = useState(false);
  const restoredCompletion = useRef(null);
  // The job a restored session was polling is no longer on the server.
  const [jobGone, setJobGone] = useState(false);
  const [showScheduleWeek, setShowScheduleWeek] = useState(false);
  const [showContentCalendar, setShowContentCalendar] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState(null);
  // Clip editor overlay: index of the clip being edited, or null.
  const [editingClip, setEditingClip] = useState(null);
  const [reframingClip, setReframingClip] = useState(null);
  const editingClipData = results?.clips?.find((clip, position) => clipIndexAt(clip, position) === editingClip);
  const reframingClipData = results?.clips?.find((clip, position) => clipIndexAt(clip, position) === reframingClip);

  // Silent-success "saved" states for the settings key inputs (design.md: no alert popups)
  const [elevenLabsSaved, setElevenLabsSaved] = useState(false);
  const [falSaved, setFalSaved] = useState(false);

  // Sync state for original video playback
  const [syncedTime, setSyncedTime] = useState(0);
  const [isSyncedPlaying, setIsSyncedPlaying] = useState(false);
  const [syncTrigger, setSyncTrigger] = useState(0);

  const handleClipPlay = (startTime) => {
    // Clip times are relative to the processed stretch; the preview plays the
    // whole source, so a picked range shifts them by its start.
    setSyncedTime(startTime + (Number(partialJob?.start_seconds) || 0));
    setIsSyncedPlaying(true);
    setSyncTrigger(prev => prev + 1);
  };

  const handleClipPause = () => {
    setIsSyncedPlaying(false);
  };

  const [projectSaveErrors, setProjectSaveErrors] = useState({});
  const editedFiles = useRef({ jobId: null, files: {} });
  const projectEdits = useMemo(() => createProjectEdits({
    storage: localStorage,
    storageKey: `${sessionKey}:pending-edits:`,
    save: (id, clips, signal) => apiJson(`/api/projects/${encodeURIComponent(id)}/state`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ clips }), signal,
    }),
    onError: (id, error) => setProjectSaveErrors((previous) => {
      if (error) return { ...previous, [id]: error };
      if (!previous[id]) return previous;
      const next = { ...previous };
      delete next[id];
      return next;
    }),
  }), [sessionKey]);
  // Read by in-flight async chases to notice that the user moved on to another job.
  const jobIdRef = useRef(jobId);
  useEffect(() => { jobIdRef.current = jobId; }, [jobId]);
  useEffect(() => {
    if (authLoading || (!localMode && !isManaged)) return undefined;
    projectEdits.resume();
    const retry = () => {
      const current = jobIdRef.current;
      if (current) { projectEdits.load(current); void projectEdits.flush(current, true); }
    };
    retry();
    window.addEventListener('online', retry);
    return () => { window.removeEventListener('online', retry); projectEdits.pause(); };
  }, [authLoading, localMode, isManaged, projectEdits]);

  // One /api/history read, reduced to this job's clips.
  const fetchDurableMap = async () => {
    const d = await apiJson(`/api/history?job_id=${encodeURIComponent(jobId)}`);
    const map = {};
    for (const v of (d.videos || [])) {
      if (v.job_id === jobId && v.clip_index != null) map[v.clip_index] = { url: v.view_url, filename: v.filename };
    }
    return map;
  };

  // A server-side edit rewrites the clip's file while the R2 re-archive behind it
  // is still in flight (_archive_clip_edit_bg is fire-and-forget), so the durable
  // map goes stale and the card falls back to streaming from the API. Re-read the
  // map on a backoff until the archived name matches the clip's new file, then it
  // can play from R2 again. Gives up quietly: staying on /videos is correct, just
  // slower, and is exactly what happens for self-hosted users all the time.
  // opts.source / opts.highlight: which surface opened it (CheckoutStarted
  // source) and which plan the modal puts forward (WatermarkModal: starter).
  // opts.partialJob: the trimmed job on screen, so the modal sells the rest of it.
  const openUpsell = (opts = {}) => {
    setTopUpInfo({ context: 'upsell', source: opts.source, highlight: opts.highlight,
                   partialJob: opts.partialJob || null });
    setShowTopUp(true);
  };

  // Out-of-minutes errors from the thumbnail studio, clip editor and autopilot
  // (lib/api.openQuotaWall) open the same wall as the main clip flow.
  const meStatus = me?.status;
  useEffect(() => {
    if (!isManaged) return undefined;
    const onWall = (ev) => {
      refreshMe();
      if (meStatus === 'trialing') { setShowTrialUpgrade(true); return; }
      const d = ev.detail || {};
      if (d.code === 'connect_requires_plan') {
        // Connecting socials is paid: the plans modal sells posting.
        setTopUpInfo({ context: 'connect_wall', source: d.source || 'connect_wall', highlight: 'starter' });
      } else if (d.code === 'post_requires_plan') {
        // The free posts are used: the plans modal sells posting, not minutes.
        setTopUpInfo({ context: 'post_wall', source: d.source || 'post_wall', highlight: 'starter' });
      } else {
        setTopUpInfo({ context: 'wall', required: d.required, remaining: d.remaining, source: d.source });
      }
      setShowTopUp(true);
    };
    window.addEventListener(QUOTA_WALL_EVENT, onWall);
    return () => window.removeEventListener(QUOTA_WALL_EVENT, onWall);
  }, [isManaged, meStatus, refreshMe]);

  // The clips just landed on a free account: ask once, per job, whether they
  // want the mark off. A beat after the grid renders, so the first thing they
  // see is their clips and not a modal over them.
  useEffect(() => {
    if (status !== 'complete' || plan !== 'free' || !isManaged || !jobId) return;
    if (!(results?.clips?.length > 0)) return;
    // Not on top of the tutorial's celebrate step: it shows once that closes.
    if (tutorialPhase === 'coach' || tutorialPhase === 'celebrate') return;
    if (wmNoticedJobRef.current === jobId || watermarkNoticeDismissed(jobId)) return;
    wmNoticedJobRef.current = jobId;
    const t = setTimeout(() => { if (jobIdRef.current === jobId) setShowWmNotice(true); }, 2500);
    return () => clearTimeout(t);
  }, [status, plan, isManaged, jobId, results?.clips?.length, tutorialPhase]);

  // Paying re-points the clips already on screen at their clean twins (the API
  // does it from the Stripe webhook, a few seconds after the plan flips, plus
  // a few more per clip when the twin is encoded then: clean_twin.py). Chase
  // the job result until no served file carries the wm_ prefix, then refresh
  // the durable map so the players switch to the clean R2 copies too.
  useEffect(() => {
    if (!isManaged || !jobId || !plan || plan === 'free') return;
    const isMarked = (c) => /\/wm_[^/]*$/.test(c?.video_url || '');
    if (!(results?.clips || []).some(isMarked)) return;
    let cancelled = false;
    (async () => {
      for (const delay of [1500, 3000, 6000, 12000, 20000, 30000, 45000]) {
        await new Promise((r) => setTimeout(r, delay));
        if (cancelled || jobIdRef.current !== jobId) return;
        let data;
        try { data = await pollJob(jobId); } catch (e) { console.error('Clean-twin chase: status read failed, retrying', e); continue; }
        if (cancelled || jobIdRef.current !== jobId) return;
        if (data?.result) setResults(data.result);
        if (!(data?.result?.clips || []).some(isMarked)) {
          fetchDurableMap().then((m) => { if (!cancelled) setDurableClips(m); })
            .catch((e) => console.error('Clean-twin chase: archived clip list read failed', e));
          return;
        }
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [plan, isManaged, jobId]);

  const chaseDurableFile = async (index, expectedFile) => {
    const forJob = jobId;
    for (const delay of [2500, 6000, 15000, 30000]) {
      await new Promise((r) => setTimeout(r, delay));
      if (jobIdRef.current !== forJob) return;
      let map;
      try { map = await fetchDurableMap(); } catch (e) { console.error('Archived clip lookup after an edit failed', e); return; }
      // A new job started mid-chase: this map describes the old one, so dropping
      // it here keeps it from overwriting the new job's URLs.
      if (jobIdRef.current !== forJob) return;
      setDurableClips(map);
      if (map[index]?.filename === expectedFile) return;
    }
  };

  // The server file each card holds now (a hook, dub or auto-edit makes a
  // newer one than results' video_url): "apply to all" captions from it.
  const reportedClipFiles = useRef({ jobId: null, files: {} });
  // Mounted cards caption themselves for "apply to all" (ResultCard
  // captionOnServer), keeping their own file and browser layers.
  const bulkCaptioners = useRef(new Map());
  const registerBulkCaption = useCallback((index, caption, previous) => {
    if (caption) bulkCaptioners.current.set(index, caption);
    else if (bulkCaptioners.current.get(index) === previous) bulkCaptioners.current.delete(index);
  }, []);

  const handleClipStateChange = (index, state) => {
    if (jobId && typeof state?.serverVideoFile === 'string' && state.serverVideoFile) {
      if (reportedClipFiles.current.jobId !== jobId) reportedClipFiles.current = { jobId, files: {} };
      reportedClipFiles.current.files[index] = state.serverVideoFile;
    }
    const restored = restoredCompletion.current;
    if (restored?.jobId === jobId) {
      // Cards normalize their saved layers on mount (a baked end card clears
      // them). Compare later reports with that baseline, not the saved objects.
      const mounted = restored.cardStates || (restored.cardStates = Object.create(null));
      const value = JSON.stringify([state.serverVideoFile,
        ...['subtitles', 'hook', 'effects'].map((layer) => state.activeLayers?.[layer] ?? null)]);
      if (!Object.hasOwn(mounted, index)) mounted[index] = value;
      else if (mounted[index] !== value) restoredCompletion.current = null;
    }
    if ((!isManaged && !localMode) || !jobId) return;
    const edit = { index, active_layers: state.activeLayers, server_file: state.serverVideoFile };
    projectEdits.queue(jobId, edit);
    setProjectState((previous) => mergeProjectEdits(previous, [edit]));
    // Cards report on mount too, so only an actual change of server file means an
    // edit just landed. The first report per clip is the mount, never a chase.
    if (editedFiles.current.jobId !== jobId) editedFiles.current = { jobId, files: {} };
    const files = editedFiles.current.files;
    const file = state?.serverVideoFile;
    if (file && files[index] !== file) {
      const isMount = files[index] === undefined;
      files[index] = file;
      if (!isMount && isManaged) chaseDurableFile(index, file);
    }
  };

  // A recut replaced the clip's server file with a fresh render (burned layers
  // reset), so update the results, the reopened-project state and the synced
  // per-clip edit state, and let the ResultCard remount from the new file.
  const handleClipRerendered = (index, data) => {
    // A recut keeps running after its editor closes: if another project is open
    // by the time it answers, its file belongs to that other job, never to the
    // clip with the same index here.
    const forJob = /^\/videos\/([^/]+)\//.exec(data?.new_video_url || '')?.[1];
    if (forJob && decodeURIComponent(forJob) !== jobIdRef.current) return;
    const newFile = (data.new_video_url || '').split('/').pop();
    setResults((prev) => {
      const position = prev?.clips?.findIndex((clip, i) => clipIndexAt(clip, i) === index);
      if (position == null || position < 0) return prev;
      const clips = prev.clips.slice();
      clips[position] = {
        ...clips[position],
        video_url: data.new_video_url,
        start: data.start,
        end: data.end,
        ...(Object.hasOwn(data, 'recipe') ? { recipe: data.recipe } : {}),
        mode: data.mode ?? clips[position].mode,
        ...(Object.hasOwn(data, 'burned_hook') ? { auto_hook: data.burned_hook } : {}),
        ...(Object.hasOwn(data, 'endcard') ? { endcard: data.endcard } : {}),
        ...(Object.hasOwn(data, 'intro_id') ? { intro_id: data.intro_id, intro_duration: data.intro_duration } : {}),
        ...(Object.hasOwn(data, 'export_duration') ? { export_duration: data.export_duration } : {}),
      };
      return { ...prev, clips };
    });
    setProjectState((prev) => {
      if (!prev?.clips) return prev;
      return {
        ...prev,
        clips: prev.clips.map((c) => (c.index === index
          ? { ...c, server_file: newFile, active_layers: null }
          : c)),
      };
    });
    // The old durable R2 object is deleted when the recut is archived, so the
    // stale URL would 404 as a fallback; drop it until the next refresh.
    setDurableClips((prev) => {
      if (!(index in prev)) return prev;
      const next = { ...prev };
      delete next[index];
      return next;
    });
    handleClipStateChange(index, { activeLayers: null, serverVideoFile: newFile });
  };

  // Whether a job's source video can still be played (a paid job's is kept in
  // storage for a while; older ones and the free plan's are gone). Asked of a
  // player of its own: playing it is the only honest test, and a missing
  // source must leave the panel as it was, not a dead player.
  const sourcePlayable = async (id) => {
    try {
      const res = await apiFetch(`/api/source-url/${id}`);
      if (!res.ok) return false;
      const { url } = await res.json();
      if (!url) return false;
      return await new Promise((resolve) => {
        const probe = document.createElement('video');
        let settled = false;
        const done = (ok) => {
          if (settled) return;
          settled = true;
          probe.removeAttribute('src');
          probe.load();
          resolve(ok);
        };
        probe.preload = 'metadata';
        probe.muted = true;
        probe.onloadedmetadata = () => done(true);
        probe.onerror = () => done(false);
        setTimeout(() => done(false), 15000);
        probe.src = getApiUrl(url);
      });
    } catch {
      return false;
    }
  };

  // Reopen an archived project from the History tab: the backend re-downloads
  // its files from R2 into the server's working dir and returns the full state.
  const restoreProject = async (projectJobId) => {
    // A submission still uploading must not take this project's screen over.
    submissions.current.abandon();
    if (jobId && jobId !== projectJobId) void projectEdits.flush(jobId);
    projectEdits.load(projectJobId);
    await projectEdits.flush(projectJobId, true);
    const data = await apiJson(`/api/projects/${projectJobId}/restore`, { method: 'POST' });
    setProjectState(mergeProjectEdits(data.project_state || null, projectEdits.pending(projectJobId)));
    setNoSource(true);
    // Nothing of the job that was on screen before belongs to this one
    // (a range start would shift every clip's source seek).
    resetPerJobState();
    setJobId(data.job_id);
    setResults(data.result || null);
    syncFirstPreview(data, data.job_id);
    setLogs(['♻️ Project restored from your library.']);
    setLogTimes([Date.now() / 1000]);
    setProcessingMedia(null);
    setQualityGate(null);
    setStatus('complete');
    setActiveTab('dashboard');
    // The long video comes back next to the clips when it is still there, so
    // a clip can be checked against it before lengthening or trimming it.
    sourcePlayable(data.job_id).then((ok) => {
      if (!ok || jobIdRef.current !== data.job_id) return;
      setNoSource(false);
      setProcessingMedia({ type: 'server', payload: `/api/source/${data.job_id}` });
    });
  };

  // Apply one subtitle style to every clip of the job, sequentially.
  const handleBulkSubtitles = async (options) => {
    const clips = results?.clips || [];
    const total = clips.length;
    if (!total) return;
    const forJob = jobId;
    setBulkSub({ running: true, current: 0, total, errors: 0 });
    let errors = 0;
    for (let i = 0; i < total; i++) {
      // Another project opened meanwhile: stop, and leave its screen alone.
      if (jobIdRef.current !== forJob) {
        setBulkSub({ running: false, current: i, total, errors });
        return;
      }
      setBulkSub({ running: true, current: i + 1, total, errors });
      const clipIndex = clipIndexAt(clips[i], i);
      try {
        const viaCard = bulkCaptioners.current.get(clipIndex);
        if (viaCard) {
          // The card captions from its own latest file and keeps its layers,
          // exactly like its own subtitle action.
          await viaCard(options);
        } else {
          const reported = reportedClipFiles.current.jobId === forJob ? reportedClipFiles.current.files : {};
          const res = await apiFetch('/api/subtitle', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              job_id: forJob,
              clip_index: clipIndex,
              ...captionStylePayload(options),
              // Chain from the clip's latest server file (hook, dub, auto-edit
              // included), not the one the results list was first given.
              input_filename: bulkCaptionInput(clips[i], clipIndex, { reportedFiles: reported, projectClips: projectState?.clips }),
            }),
          });
          if (!res.ok) {
            errors++;
            console.error(`Apply captions to all: clip ${clipIndex + 1} refused (${res.status})`);
          }
        }
      } catch (e) {
        errors++;
        console.error(`Apply captions to all: clip ${clipIndex + 1} failed`, e);
        if (e instanceof QuotaError) {
          // Out of minutes: the rest would fail the same way.
          openQuotaWall(e, 'bulk_captions');
          errors += total - i - 1;
          break;
        }
      }
    }
    setBulkSub({ running: false, current: total, total, errors });
    refreshMe();
    // Refresh results so each ResultCard picks up its new subtitled video_url.
    try {
      const data = await pollJob(forJob);
      if (data.result && jobIdRef.current === forJob) setResults(data.result);
    } catch (e) {
      // The cards already show their new files; the list catches up on the next read.
      console.error('Apply captions to all: could not refresh the results', e);
    }
  };

  const handleDownloadAll = async () => {
    if (!jobId) return;
    setDownloadingAll(true);
    try {
      const res = await apiFetch(`/api/jobs/${jobId}/download-all`);
      if (!res.ok) throw new Error(readableError(await res.text()));
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `klipperz_clips_${(jobId || '').slice(0, 8)}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (e) {
      console.error('Download all clips failed', e);
      alert(`Download failed: ${plainError(e, 'the server did not send the clips.')}`);
    } finally {
      setDownloadingAll(false);
    }
  };

  // Titles and captions of every clip, in the order shown: a spreadsheet, or
  // plain text to paste. Built here from the results; nothing is uploaded.
  const handleExportText = (kind) => {
    const entries = ordered(rankedClips, clipOrder);
    const body = kind === 'csv' ? clipsCsv(entries) : clipsText(entries);
    const blob = new Blob([kind === 'csv' ? '\uFEFF' + body : body], { type: kind === 'csv' ? 'text/csv;charset=utf-8' : 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `klipperz_captions_${(jobId || '').slice(0, 8)}.${kind}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  // Session Recovery: Restore on mount
  useEffect(() => {
    try {
      // Older cloud sessions have no owner identity. Never restore those
      // into another account on a shared browser.
      if (billingEnabled) localStorage.removeItem(SESSION_KEY);
      const saved = localStorage.getItem(sessionKey);
      if (!saved) return;
      const session = JSON.parse(saved);
      if (Date.now() - session.timestamp > SESSION_MAX_AGE) {
        localStorage.removeItem(sessionKey);
        return;
      }
      if (session.jobId && session.status && session.status !== 'idle') {
        const restoredStatus = ['review', 'paused'].includes(session.status) ? 'processing'
          : session.status === 'completed' ? 'complete' : session.status;
        const restoredResults = session.results || null;
        if (restoredStatus === 'complete') {
          restoredCompletion.current = { jobId: session.jobId, results: restoredResults };
        }
        setJobId(session.jobId);
        setResults(restoredResults);
        // Restore the source preview. Older sessions (or uploads) saved no
        // media, so fall back to the backend-served source for this job —
        // except for reopened projects, whose source was never persisted.
        if (session.processingMedia) setProcessingMedia(session.processingMedia);
        else if (!session.noSource) setProcessingMedia({ type: 'server', payload: `/api/source/${session.jobId}` });
        if (session.noSource) setNoSource(true);
        const pendingEdits = projectEdits.pending(session.jobId);
        setProjectState(mergeProjectEdits(session.projectState || null, pendingEdits));
        if (pendingEdits.length) void projectEdits.flush(session.jobId);
        if (session.activeTab) setActiveTab(session.activeTab);
        setStatus(restoredStatus);
        setSessionRecovered(true);
        setTimeout(() => setSessionRecovered(false), 5000);
      }
    } catch (e) {
      console.error('The saved session could not be restored; it was cleared', e);
      localStorage.removeItem(sessionKey);
    }
    // The parent remounts this component when its authenticated owner changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Show the saved results immediately and check once for newer server edits.
  useEffect(() => {
    const restored = restoredCompletion.current;
    if (!restored || restored.jobId !== jobId || status !== 'complete'
        || authLoading || (billingEnabled && !isSignedIn)) return;
    const controller = new AbortController();
    pollJob(jobId, { signal: controller.signal, cache: 'no-store' }).then((data) => {
      if (controller.signal.aborted || restoredCompletion.current !== restored) return;
      if (data.status === 'completed' && Array.isArray(data.result?.clips)) {
        setResults((current) => current === restored.results ? data.result : current);
        syncFirstPreview(data, jobId);
      }
    }).catch((e) => {
      // An expired server copy may still have playable clips in the library.
      if (!controller.signal.aborted) console.error('Checking the restored job for newer edits failed', e);
    }).finally(() => {
      if (!controller.signal.aborted && restoredCompletion.current === restored) restoredCompletion.current = null;
    });
    return () => controller.abort();
  }, [authLoading, billingEnabled, isSignedIn, jobId, status, syncFirstPreview]);

  // Session Recovery: Save state changes
  useEffect(() => {
    if (status === 'idle') {
      localStorage.removeItem(sessionKey);
      return;
    }
    try {
      // URL (YouTube) media serializes as-is. Uploaded 'file' media is a blob
      // that can't be persisted, so point the recovered preview at the source
      // served by the backend instead of dropping it.
      let persistMedia = null;
      if (processingMedia?.type === 'url') persistMedia = processingMedia;
      else if (processingMedia && jobId) persistMedia = { type: 'server', payload: `/api/source/${jobId}` };
      const sessionData = {
        jobId,
        status,
        results,
        processingMedia: persistMedia,
        activeTab,
        noSource,
        projectState,
        timestamp: Date.now()
      };
      localStorage.setItem(sessionKey, JSON.stringify(sessionData));
    } catch (e) {
      // localStorage full or serialization error: the session is not saved,
      // the screen itself is unaffected.
      console.error('Saving the session for recovery failed', e);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, status, results, activeTab, noSource, projectState, sessionKey]);

  // A key cleared in Settings is removed from storage too: it used to stay
  // there, come back on the next load and keep being sent. The keys are read
  // from storage synchronously on the first render, so an empty value here is
  // always the user's own choice.
  useEffect(() => {
    // Gemini stays plain for compatibility with existing installs.
    if (apiKey) localStorage.setItem('gemini_key', apiKey);
    else localStorage.removeItem('gemini_key');
  }, [apiKey]);

  useEffect(() => {
    if (uploadPostKey) localStorage.setItem('uploadPostKey_v3', encrypt(uploadPostKey));
    else localStorage.removeItem('uploadPostKey_v3');
    if (uploadUserId) {
      localStorage.setItem('uploadUserId', uploadUserId);
    }
  }, [uploadPostKey, uploadUserId]);

  useEffect(() => {
    if (elevenLabsKey) localStorage.setItem('elevenLabsKey_v1', encrypt(elevenLabsKey));
    else localStorage.removeItem('elevenLabsKey_v1');
  }, [elevenLabsKey]);

  useEffect(() => {
    if (falKey) localStorage.setItem('falKey_v1', encrypt(falKey));
    else localStorage.removeItem('falKey_v1');
  }, [falKey]);

  const refreshLocalProviders = useCallback(async (updatedProvider) => {
    try {
      const data = await apiJson('/api/local/providers');
      setLocalProviders({ items: Array.isArray(data.providers) ? data.providers : [], loading: false, error: '' });
      if (updatedProvider === 'upload_post') setUserProfiles([]);
    } catch (error) {
      setLocalProviders((previous) => ({ ...previous, loading: false, error: error.detail || 'Could not load server providers.' }));
    }
  }, []);

  useEffect(() => {
    if (localMode) refreshLocalProviders();
  }, [localMode, refreshLocalProviders]);

  // Looked up with a finished key only (loaded from storage, the field left,
  // or Connect pressed): every keystroke used to send a partial key upstream.
  useEffect(() => {
    if ((uploadPostKeyCommitted || localUploadPostConfigured || isManaged) && userProfiles.length === 0) {
      fetchUserProfiles({ silent: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [uploadPostKeyCommitted, localUploadPostConfigured, isManaged, userProfiles.length]);

  // For managed users, fetch the durable R2 URLs of the current job's clips. The
  // preview player prefers them (free egress, edge-served, and not competing with
  // the renders for the API process), and falls back to /videos when the local
  // file is newer than the archived one or the signed link fails.
  // Kept fresh by chaseDurableFile after each edit and by the completion chase
  // below; until either lands, the card just streams from /videos.
  useEffect(() => {
    if (!isManaged || !jobId || !(results?.clips?.length)) { setDurableClips({}); return; }
    let cancelled = false;
    fetchDurableMap()
      .then((map) => { if (!cancelled) setDurableClips(map); })
      // Background: the cards stream from /videos meanwhile.
      .catch((e) => { if (!cancelled) console.error('Archived clip list read failed', e); });
    return () => { cancelled = true; };
    // Keyed on the clip COUNT, not on results: the status poll hands back a new
    // results object every couple of seconds while the job runs, and this used to
    // re-read the history on every one of them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isManaged, jobId, results?.clips?.length]);

  // A job is marked complete BEFORE _archive_managed_job has finished uploading
  // (app.py:878), so the read above can land while R2 still has nothing for it and
  // every card would stream from the API for the rest of the session. Chase until
  // all clips have a durable copy.
  useEffect(() => {
    const count = results?.clips?.length || 0;
    if (!isManaged || !jobId || status !== 'complete' || !count) return;
    let cancelled = false;
    (async () => {
      for (const delay of [0, 3000, 8000, 20000, 40000]) {
        if (delay) await new Promise((r) => setTimeout(r, delay));
        if (cancelled) return;
        let map;
        try { map = await fetchDurableMap(); } catch (e) { console.error('Archived clip list read failed', e); return; }
        if (cancelled) return;
        setDurableClips(map);
        if (Object.keys(map).length >= count) return;
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isManaged, jobId, status, results?.clips?.length]);

  // Read at failure time: the poll effect must not restart when auth settles.
  const historyAvailableRef = useRef(false);
  historyAvailableRef.current = localMode || (billingEnabled && isSignedIn);
  const handleResetRef = useRef(null);

  useEffect(() => {
    let timer;
    let stopped = false;
    const controller = new AbortController();
    // One poll at a time (the next is scheduled when this one answers, so a
    // slow server never gets a pile of them), and at the pace the job needs:
    // every 2 s while it renders, 5 s while it waits in the queue, 15 s in a
    // tab nobody is looking at.
    let nextDelay = 2000;
    let inFlight = false;
    const stop = () => { stopped = true; clearTimeout(timer); controller.abort(); };
    const schedule = () => {
      if (stopped) return;
      const delay = (typeof document !== 'undefined' && document.hidden) ? 15000 : nextDelay;
      timer = setTimeout(tick, delay);
    };
    const onVisible = () => {
      if (!stopped && !inFlight && typeof document !== 'undefined' && !document.hidden) {
        clearTimeout(timer);
        timer = setTimeout(tick, 0);
      }
    };
    const tick = async () => {
        if (stopped || inFlight) return;
        inFlight = true;
        try {
          const data = await pollJob(jobId, { signal: controller.signal });
          if (stopped) return;
          setJobReconnecting(false);

          // Update results if available (real-time)
          // The same content keeps the same object: a new one every 2 s
          // re-rendered every result card and the log view for nothing.
          if (data.result) {
            setResults(keepIfSame(data.result));
          }

          syncFirstPreview(data, jobId);
          setTranscriptIndexJob(data.operation === 'index_transcript' ? jobId : null);
          setCanPauseDiscovery(data.can_pause === true);
          if (data.partial) setPartialJob(keepIfSame(data.partial));
          setQueueInfo(keepIfSame(data.status === 'queued' && data.queue ? data.queue : null));
          nextDelay = data.status === 'queued' ? 5000 : 2000;
          if (data.logs) {
            setLogs(keepIfSame(data.logs));
            setLogTimes(keepIfSame(data.log_times || []));
          }

          if (data.status === 'completed') {
            setQueueInfo(null);
            setDiscoveryAction('');
            setStatus('complete');
            stop();
            refreshMe();
          } else if (data.status === 'review') {
            setStatus('review');
            stop();
          } else if (data.status === 'paused') {
            setStatus('paused');
            setDiscoveryAction('');
            stop();
          } else if (data.status === 'failed') {
            setDiscoveryAction('');
            setStatus('error');
            setJobError(readableError(data.error || lastJobError(data.logs || [])));
            stop();
            refreshMe();
          }
        } catch (e) {
          if (stopped) return;
          if (pollFailureAction(e) === 'gone') {
            stop();
            // Back to idle (which drops the saved session) and on to History,
            // where a finished job's clips are kept.
            handleResetRef.current();
            setSessionRecovered(false);
            setJobGone(true);
            if (historyAvailableRef.current) setActiveTab('history');
          } else {
            setJobReconnecting(true);
            nextDelay = 5000;
          }
        }
        inFlight = false;
        schedule();
    };
    if (status === 'processing' && jobId) {
      document.addEventListener('visibilitychange', onVisible);
      timer = setTimeout(tick, 2000);
    }
    return () => {
      stop();
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, [status, jobId, refreshMe, syncFirstPreview]);

  // An approved export keeps running after the parent finishes or pauses discovery.
  useEffect(() => {
    if (!exportLink) return;
    const controller = new AbortController();
    const { signal } = controller;
    const observe = async () => {
      while (!signal.aborted) {
        try {
          const data = await pollJob(exportLink.exportId, { signal, cache: 'no-store' });
          if (signal.aborted) return;
          setFirstExportStatus({ link: exportLink, status: data.status, result: data.result });
          if (data.status === 'completed' || data.status === 'failed') return;
        } catch (error) {
          if (signal.aborted) return;
          const gone = pollFailureAction(error) === 'gone';
          setFirstExportStatus({ link: exportLink, status: gone ? 'failed' : 'reconnecting' });
          if (gone) return;
        }
        try { await waitForPoll(document.hidden ? 15000 : 2000, signal); } catch { return; }
      }
    };
    void observe();
    return () => controller.abort();
  }, [exportLink]);


  // silent: background auto-fetch — never alert(), just log. Managed users need
  // no local key (the server resolves its own); BYOK sends the header.
  const fetchUserProfiles = async ({ silent = false } = {}) => {
    if (!uploadPostKey && !localUploadPostConfigured && !isManaged) return;
    try {
      const res = await apiFetch('/api/social/user', {
        headers: uploadPostKey ? { 'X-Upload-Post-Key': uploadPostKey } : {}
      });
      if (!res.ok) throw new Error(`Upload-Post profiles answered ${res.status}`);
      const data = await res.json();
      if (Array.isArray(data?.profiles) && data.profiles.length > 0) {
        setUserProfiles(data.profiles);
        setUploadUserId((selected) => (
          [selected, localUploadProfile].find((id) => data.profiles.some((profile) => profile.username === id))
            || data.profiles[0].username
        ));
      } else if (!silent) {
        alert("No profiles found for this API Key.");
      }
    } catch (e) {
      if (!silent) alert("Error fetching User Profiles. Please check key.");
      console.error('Upload-Post profile lookup failed', e);
    }
  };

  // A self-hosted moment picker can run through Gemini or a local model.
  const localTextConfigured = localMode && localProviders.items.some((provider) =>
    provider.configured && ['gemini', 'local_llm'].includes(provider.id));
  const geminiOk = Boolean(apiKey || localLlm || localTextConfigured);
  const keysMissing = localMode && activeTab === 'dashboard' && !geminiOk;
  const needsPlan = billingEnabled && !isManaged;   // hosted, signed-out or no active plan/trial

  // Fresh sign-up: Clip Generator tutorial (AuthContext set os_show_clip_tutorial
  // after the auth redirect). QA: #app?tutorial=1. Resume coach if they refreshed
  // mid-job. Runs once on mount so a later isSignedIn flip cannot reset intro→coach.
  useEffect(() => {
    let showTutorial = false;
    let resumeCoach = false;
    try {
      const q = new URLSearchParams((window.location.hash.split('?')[1] || ''));
      const qa = q.get('tutorial');
      if (qa === '1') showTutorial = true;
      if (qa === 'coach') resumeCoach = true;
      if (qa === 'celebrate') { setTutorialPhase('celebrate'); return; }
      if (localStorage.getItem('os_show_clip_tutorial') === '1') showTutorial = true;
      if (localStorage.getItem('os_clip_tutorial') === 'coach') resumeCoach = true;
      // A request parked before the sign-in redirect is about to resume on its
      // own: opening the intro ("paste a link and generate") on top of a job
      // that is already starting contradicts itself. Skip it for this signup.
      if (showTutorial && peekPendingJob()) {
        showTutorial = false;
        localStorage.removeItem('os_show_clip_tutorial');
      }
    } catch (_) { /* ignore */ }
    if (showTutorial) {
      setTutorialPhase('intro');
      setActiveTab('dashboard');
    } else if (resumeCoach) {
      setTutorialPhase('coach');
      setActiveTab('dashboard');
    }
  }, []);

  // Legacy: an older build may still have set os_show_plan_choice. Don't open it
  // on top of the tutorial.
  useEffect(() => {
    if (tutorialPhase) return;
    if (!(billingEnabled && isSignedIn)) return;
    let showPlans = false;
    try { showPlans = localStorage.getItem('os_show_plan_choice') === '1'; } catch (_) { /* ignore */ }
    if (showPlans) {
      setShowPlanChoice(true);
      try { localStorage.removeItem('os_show_plan_choice'); } catch (_) { /* ignore */ }
    }
  }, [billingEnabled, isSignedIn, tutorialPhase]);

  const tutorialLock = tutorialPhase === 'intro' || tutorialPhase === 'coach' || tutorialPhase === 'celebrate';

  // Sign-up survey (cloud/onboarding.py): before the tutorial intro, never
  // during the coach phase or the celebration. It may open while a job runs or
  // once it is done: a link pasted on the landing resumes straight into
  // processing after sign-in, and gating on 'idle' left ~half of all sign-ups
  // (the landing-paste flow, 98% of whom never come back) unasked.
  const [surveyDone, setSurveyDone] = useState(false);
  const showSurvey = billingEnabled && !!me?.onboarding_survey_pending && !surveyDone
    && (tutorialPhase === null || tutorialPhase === 'intro') && status !== 'error';

  useEffect(() => {
    if (tutorialLock && activeTab !== 'dashboard') setActiveTab('dashboard');
  }, [tutorialLock, activeTab]);

  // Deep links into a tab: #app?tab=autopilot (Autopilot emails, the social
  // connect page's return URL). Read once per hash change, then the query is
  // dropped so a reload does not keep forcing the tab.
  const [autopilotConnected, setAutopilotConnected] = useState(null); // connect outcome, see lib/connectReturn.js
  useEffect(() => {
    const DEEP_LINK_TABS = ['autopilot', 'history', 'settings', 'thumbnails', 'dashboard', 'saasshorts', 'live-replays'];
    const apply = () => {
      const hash = window.location.hash || '';
      if (!hash.startsWith('#app?')) return;
      const params = new URLSearchParams(hash.slice(5));
      const tab = params.get('tab');
      if (!tab || !DEEP_LINK_TABS.includes(tab)) return;  // e.g. #app?tutorial=1
      if (tab === 'live-replays' && billingEnabled) return;
      setActiveTab(tab);
      // The connect outcome rides in the query string, not in the hash
      // (lib/connectReturn.js): a cancel also comes back with connected=1.
      if (tab === 'autopilot' && params.get('connected') === '1') {
        setAutopilotConnected(readConnectReturn(window.location.search));
      }
      try {
        window.history.replaceState(null, '', `${window.location.pathname}${stripConnectReturn(window.location.search)}#app`);
      } catch (_) { /* ignore */ }
    };
    apply();
    window.addEventListener('hashchange', apply);
    return () => window.removeEventListener('hashchange', apply);
  }, [billingEnabled]);

  // Signed out on a tab that needs a session (the clips-ready email links to
  // #app?tab=history): remember it, so the sign-in comes back here instead of
  // to the Clip Generator (lib/tabAfterLogin, read by AuthContext).
  useEffect(() => {
    if (billingEnabled && !authLoading && !isSignedIn) rememberTabAfterLogin(activeTab);
  }, [billingEnabled, authLoading, isSignedIn, activeTab]);

  // #app?checkout=cancel: back from a Stripe checkout opened inside the app
  // (cancel_url in cloud/billing.py), so the user lands on their clips again.
  useEffect(() => {
    const hash = window.location.hash || '';
    if (!hash.startsWith('#app?') || new URLSearchParams(hash.slice(5)).get('checkout') !== 'cancel') return;
    track('CheckoutCanceled', { props: { back_to: 'app' } });
    try { window.history.replaceState(null, '', '#app'); } catch (_) { /* ignore */ }
  }, []);

  // #app?login=1: the "Log in" link of the site nav (seo/nav.js). Opens the
  // sign-in dialog once the session is known (already signed in: just the
  // app), then drops the query so a reload does not reopen it.
  const wantsLogin = () => {
    const hash = window.location.hash || '';
    return hash.startsWith('#app?') && new URLSearchParams(hash.slice(5)).get('login') === '1';
  };
  const [loginRequested, setLoginRequested] = useState(wantsLogin);
  useEffect(() => {
    const onHash = () => { if (wantsLogin()) setLoginRequested(true); };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  useEffect(() => {
    if (!loginRequested || authLoading) return;
    setLoginRequested(false);
    if (billingEnabled && !isSignedIn) setShowLogin(true);
    try { window.history.replaceState(null, '', '#app'); } catch (_) { /* ignore */ }
  }, [loginRequested, authLoading, billingEnabled, isSignedIn]);

  useEffect(() => {
    if (tutorialPhase === 'coach' && status === 'complete' && (results?.clips?.length > 0)) {
      setTutorialPhase('celebrate');
      track('ClipTutorialCompleted', { props: { clips: results.clips.length } });
    }
  }, [tutorialPhase, status, results]);

  const finishTutorial = () => {
    try { localStorage.setItem('os_clip_tutorial', 'done'); } catch (_) { /* ignore */ }
    try { localStorage.removeItem('os_show_clip_tutorial'); } catch (_) { /* ignore */ }
    setTutorialPhase(null);
  };
  const startTutorial = () => {
    try { localStorage.setItem('os_clip_tutorial', 'coach'); } catch (_) { /* ignore */ }
    try { localStorage.removeItem('os_show_clip_tutorial'); } catch (_) { /* ignore */ }
    track('ClipTutorialStarted');
    setTutorialPhase('coach');
    setActiveTab('dashboard');
  };
  const skipTutorial = () => {
    track('ClipTutorialSkipped', { props: { phase: tutorialPhase } });
    finishTutorial();
  };
  // Included in the plan (fully managed, no keys): Clip Generator + YouTube Studio.
  // Advanced (bring your own fal.ai + ElevenLabs keys): AI Shorts + AI Agent.
  const INCLUDED_TOOL_TABS = ['dashboard', 'thumbnails'];
  const ADVANCED_TOOL_TABS = ['saasshorts', 'ai-agent'];
  const TOOL_NAMES = { dashboard: 'the Clip Generator', thumbnails: 'the YouTube Studio' };
  const gateThisTab = needsPlan && INCLUDED_TOOL_TABS.includes(activeTab);      // included tool, no plan yet
  const advancedThisTab = billingEnabled && ADVANCED_TOOL_TABS.includes(activeTab); // BYOK-notice tools

  // Social nudge visibility: managed users with clips on screen and no network
  // connected yet. userProfiles being empty (not yet fetched / none created)
  // also counts as "not connected" — that is the 97% case.
  const connectedSocials = ((userProfiles.find((p) => p.username === uploadUserId) || userProfiles[0])?.connected) || [];
  const showAutopilotNudge = billingEnabled && isManaged && !autopilotNudgeDismissed && !autopilotOn && !tutorialLock;
  const showSocialNudge = isManaged && !socialNudgeDismissed && connectedSocials.length === 0 && !tutorialLock
    && !showAutopilotNudge;

  // Paid plans may already run Autopilot: ask once, on the first results.
  const autopilotCheckedRef = useRef(false);
  useEffect(() => {
    if (status !== 'complete' || !showAutopilotNudge || plan === 'free' || autopilotCheckedRef.current) return;
    autopilotCheckedRef.current = true;
    apiJson('/api/autopilot')
      .then((d) => { if (d?.settings?.enabled) setAutopilotOn(true); })
      .catch((e) => console.error('Autopilot status read failed; keeping the nudge', e));
  }, [status, showAutopilotNudge, plan]);

  const dismissAutopilotNudge = (event) => {
    track(event);
    setAutopilotNudgeDismissed(true);
    try { localStorage.setItem('os_autopilot_nudge_dismissed', '1'); } catch (_) { /* ignore */ }
  };

  const autopilotNudgeSeenRef = useRef(null);
  useEffect(() => {
    if (status === 'complete' && (results?.clips?.length > 0) && showAutopilotNudge && autopilotNudgeSeenRef.current !== jobId) {
      autopilotNudgeSeenRef.current = jobId;
      track('AutopilotNudgeSeen', { props: { plan: plan || 'free' } });
    }
  }, [status, results, showAutopilotNudge, jobId, plan]);

  // One Seen event per job, only when the banner actually rendered.
  const socialNudgeSeenRef = useRef(null);
  useEffect(() => {
    if (status === 'complete' && (results?.clips?.length > 0) && showSocialNudge && socialNudgeSeenRef.current !== jobId) {
      socialNudgeSeenRef.current = jobId;
      track('SocialNudgeSeen', { props: { clips: results.clips.length } });
    }
  }, [status, results, showSocialNudge, jobId]);

  // Managed users connect their socials via Upload-Post's branded hosted page.
  const handleConnectSocials = async () => {
    try {
      const { access_url } = await apiJson('/api/social/connect', { method: 'POST' });
      // Same tab so the connect page's redirectUrl brings the user back into the app.
      if (access_url) window.location.href = access_url;
    } catch (e) {
      if (e instanceof QuotaError) { openQuotaWall(e, 'social_connect'); return; }
      alert('Could not open the connection page. Please try again.');
    }
  };

  const handleProcess = async (data, forceLowQuality = false) => {
    // Hosted: must be signed in AND on an active plan/trial. Self-host: BYOK keys.
    if (billingEnabled) {
      // The billing gate below is unchanged: signed in, then entitled, then the
      // processing path. The only new thing is the first branch remembering what
      // the visitor asked for before sending them to sign in, so the resume
      // effect can hand the exact same request back to this function and let it
      // fall through the same gates.
      if (!isSignedIn) { stashPendingJob(data); setShowLogin(true); return; }
      if (!isManaged) { window.location.hash = '#/pricing'; return; }
    } else if (!geminiOk && !data.exactRange) {
      setShowKeyModal(true);
      return;
    }
    // Past every gate, so this request is really running: nothing left to resume.
    restoredCompletion.current = null;
    clearPendingJob();
    // This submission owns the screen until the user opens something else.
    const submission = submissions.current.begin();
    const superseded = () => !submissions.current.isCurrent(submission);
    // The previous job's id must go with it: the status poll restarts on
    // 'processing' + jobId, and would otherwise poll the old job (showing its
    // clips again, or resetting the screen on its 404) until this one's id arrives.
    setJobId(null);
    setStatus('processing');
    setJobError('');
    setLogs(["Starting process..."]);
    setLogTimes([Date.now() / 1000]);
    setResults(null);
    // Studio handovers have no local media object; the preview switches to the
    // backend-served source once the job id is known.
    setProcessingMedia(data.type === 'thumbnail_session' ? null : data);
    setQualityGate(null);
    setProjectState(null);
    setNoSource(false);
    resetPerJobState();

    try {
      let body;
      // BYOK sends the Gemini header; managed users rely on the bearer token
      // that apiFetch attaches automatically.
      const headers = apiKey ? { 'X-Gemini-Key': apiKey } : {};

      // Advanced generation controls: only sent when the user set them, so the
      // default request stays byte-identical to the pre-feature one.
      const advanced = {
        exact_range: data.exactRange ? 'true' : null,
        target_clips: data.targetClips || null,
        clip_min_seconds: data.clipMinSeconds || null,
        clip_max_seconds: data.clipMaxSeconds || null,
        moment_brief: data.momentBrief || null,
        content_type: data.contentType || null,
        visual_discovery: data.visualDiscovery ? 'true' : null,
        export_detail: data.exportDetail ? 'true' : null,
        export_resolution: data.exportResolution || null,
        // Sent explicitly both ways: absent means off for raw API callers,
        // but the dashboard always states the user's choice.
        auto_hook: data.autoHook ? '1' : '0',
        auto_hook_style: data.autoHook ? (data.autoHookStyle || 'pill') : null,
        auto_hook_design: data.autoHook ? data.autoHookDesign ?? null : null,
        captions: typeof data.captions === 'boolean' ? String(data.captions) : null,
        caption_preset: data.captionPreset || null,
        caption_accent: data.captionAccent || null,
        color_filter: data.colorFilter || null,
        endcard_settings: JSON.stringify(data.endcard || null),
        intro_id: data.introId || null,
        framing_method: data.framingMethod || null,
        campaign_id: data.campaignId || null,
        source_rights: data.sourceRights || null,
        source_audio_language: data.sourceAudioLanguage || null,
        viral_edit: typeof data.viralEdit === 'boolean' ? (data.viralEdit ? '1' : '0') : null,
        framing_focus: data.framingFocus || null,
        sound_effects: typeof data.soundEffects === 'boolean' ? (data.soundEffects ? '1' : '0') : null,
        review_candidates: data.reviewCandidates ? 'true' : null,
        highlight_discovery: data.highlightDiscovery ? 'true' : null,
        audio_first: data.audioFirst ? 'true' : null,
        chat_offset: data.chatOffset ?? null,
        // 'auto' is the server default, so only a deliberate choice travels.
        layouts: data.layout && data.layout !== 'auto' ? data.layout : null,
        // Set when the user took the quota wall's "clip the first N minutes"
        // offer: the server reserves N minutes and cuts the source to them.
        max_minutes: data.maxMinutes || null,
        // The stretch picked under the cost line (seconds); absent = whole video.
        source_start: data.sourceStart ?? null,
        source_end: data.sourceEnd ?? null,
      };

      if (data.type === 'url' && !data.chatReplay) {
        headers['Content-Type'] = 'application/json';
        body = JSON.stringify({
          url: data.payload,
          acknowledged: !!data.acknowledged,
          output_format: data.outputFormat || 'auto',
          force_low_quality: forceLowQuality,
          ...Object.fromEntries(Object.entries(advanced).filter(([, v]) => v != null)),
        });
      } else if (data.type === 'thumbnail_session') {
        // Handover from Thumbnail Studio (issue #68): the video and transcript
        // already live server-side, keyed by the Studio session.
        headers['Content-Type'] = 'application/json';
        body = JSON.stringify({
          thumbnail_session_id: data.payload,
          acknowledged: !!data.acknowledged,
          output_format: data.outputFormat || 'auto',
          ...Object.fromEntries(Object.entries(advanced).filter(([, v]) => v != null)),
        });
      } else {
        const formData = new FormData();
        if (data.type === 'url') formData.append('url', data.payload);
        else formData.append('file', data.payload);
        if (forceLowQuality) formData.append('force_low_quality', 'true');
        if (data.chatReplay) formData.append('chat_replay', data.chatReplay);
        formData.append('acknowledged', data.acknowledged ? 'true' : 'false');
        formData.append('output_format', data.outputFormat || 'auto');
        for (const [k, v] of Object.entries(advanced)) {
          if (v != null) formData.append(k, typeof v === 'object' ? JSON.stringify(v) : v);
        }
        body = formData;
      }

      const res = await apiFetch('/api/process', { method: 'POST', headers, body });

      if (!res.ok) throw new Error(await res.text());
      const resData = await res.json();

      // The user opened another project or started over while this was
      // uploading: their screen stays theirs, the job runs on aside.
      if (superseded()) {
        const startedId = plainJobId(resData?.job_id);
        if (resData?.needs_confirmation) {
          setBackgroundJob({ error: 'Your earlier video is below the usual quality and was not started. Submit it again to choose.' });
        } else if (startedId) {
          setBackgroundJob({ jobId: startedId });
          refreshMe();
        } else {
          console.error('Earlier submission answered without a job id', resData);
          setBackgroundJob({ error: 'Your earlier video could not start: the server gave no job.' });
        }
        return;
      }
      if (!resData?.needs_confirmation && !plainJobId(resData?.job_id)) {
        throw new Error('The server accepted the video but gave no job to follow.');
      }

      // Quality gate: the source is below the min resolution — ask before burning
      // 20 min on it. On confirm we resend with force_low_quality.
      if (resData.needs_confirmation) {
        setStatus('idle');
        setQualityGate({ info: resData.quality_check, data });
        return;
      }

      setJobId(resData.job_id);
      setPartialJob(resData.partial || null);
      setFirstVideoJob(!!resData.first_video);
      // The server clipped past the balance on its own (no wall): the first
      // video whole, or the first N minutes of a later one.
      if (resData.first_video) track('FirstVideoGrant');
      else if (resData.partial && !resData.partial.chosen && data.maxMinutes == null) {
        track('AutoPartial', { props: { processed: resData.partial.processed_minutes, total: resData.partial.total_minutes } });
      }
      if (data.type === 'thumbnail_session') {
        setProcessingMedia({ type: 'server', payload: `/api/source/${resData.job_id}` });
      }
      // Minutes are reserved at job start, not at complete.
      refreshMe();

    } catch (e) {
      if (superseded()) {
        console.error('An earlier submission failed after the screen moved on', e);
        setBackgroundJob({ error: `Your earlier video could not start: ${e instanceof QuotaError ? plainError(e) : readableError(e.message)}` });
        return;
      }
      if (e instanceof QuotaError && e.code === 'free_queue_full') {
        // The free queue is full: nothing was reserved or spent. Same plan
        // wall, its own copy and source so the funnel is measured apart.
        setStatus('idle');
        setTopUpInfo({ context: 'queue_full', source: 'queue_full', highlight: 'starter' });
        setShowTopUp(true);
        return;
      }
      if (e instanceof QuotaError) {
        setStatus('idle');
        refreshMe();
        // Trial users hit the trial minute cap → prompt them to activate the plan
        // now (unlocks full minutes). Active users → offer a top-up.
        if (me?.status === 'trialing') {
          setShowTrialUpgrade(true);
        } else {
          // The wall can offer the first N minutes of this same submission on
          // the minutes they have: same data, plus max_minutes.
          const partial = e.partialMinutes || 0;
          setTopUpInfo({
            required: e.minutesRequired,
            remaining: e.minutesRemaining,
            partialMinutes: partial,
            onPartial: partial
              ? () => {
                  track('PartialClipChosen', { props: { required: e.minutesRequired, partial } });
                  setShowTopUp(false);
                  handleProcess({ ...data, maxMinutes: partial }, forceLowQuality);
                }
              : null,
          });
          setShowTopUp(true);
        }
        return;
      }
      console.error('Starting the job failed', e);
      const reason = e instanceof TypeError ? plainError(e) : readableError(e.message);
      setJobError(reason);
      setStatus('error');
      setLogs(l => [...l, `Error starting job: ${reason}`]);
    }
  };

  const setDiscoveryRunning = async (running) => {
    if (!jobId || discoveryAction) return;
    setDiscoveryAction(running ? 'resuming' : 'pausing');
    setDiscoveryActionError('');
    try {
      const headers = apiKey ? { 'X-Gemini-Key': apiKey } : {};
      await apiJson(`/api/jobs/${jobId}/${running ? 'resume' : 'pause'}-discovery`, { method: 'POST', headers });
      if (running) {
        setDiscoveryAction('');
        setStatus('processing');
      }
    } catch (error) {
      console.error('Pause/resume discovery failed', error);
      setDiscoveryActionError(plainError(error, 'Could not change discovery status.'));
      setDiscoveryAction('');
    }
  };

  const retryCheckedClip = async (clip) => {
    if (repairingClip != null || !jobId) return;
    setRepairingClip(clip.index);
    setRepairError('');
    try {
      await apiJson('/api/clip/rerender', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          job_id: jobId,
          clip_index: clip.index,
          segments: [{ start: clip.start, end: clip.end }],
          framing: 'gameplay',
          reapply_captions: true,
        }),
      });
      const forJob = jobId;
      const updated = await pollJob(forJob);
      if (jobIdRef.current !== forJob) return;  // another project is open now
      setResults(updated.result);
      setStatus(updated.status === 'completed' ? 'complete' : 'error');
    } catch (error) {
      console.error('Repairing the clip failed', error);
      setRepairError(plainError(error, 'Could not render the repaired clip.'));
    } finally {
      setRepairingClip(null);
    }
  };

  const handleApproveCandidates = async (candidateIds, candidateRevisions) => {
    await apiJson(`/api/jobs/${jobId}/render-candidates`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(apiKey ? { 'X-Gemini-Key': apiKey } : {}) },
      body: JSON.stringify({ candidate_ids: candidateIds, candidate_revisions: candidateRevisions }),
    });
    setProcessingMedia({ type: 'server', payload: `/api/source/${jobId}` });
    setFirstPreview(null);
    setTranscriptIndexJob(null);
    setResults(null);
    setStatus('processing');
  };

  // Swap one finished clip for the next moment the video already gave
  // (regenerate.py): the job runs again for that clip only, its other clips
  // stay on the page.
  const handleReplaceClip = async (clipIndex) => {
    setReplaceError('');
    try {
      await apiJson(`/api/clip/${jobId}/${clipIndex}/replace`, {
        method: 'POST',
        headers: apiKey ? { 'X-Gemini-Key': apiKey } : {},
      });
      setStatus('processing');
    } catch (error) {
      console.error('Replacing the clip failed', error);
      setReplaceError(plainError(error, 'The clip could not be replaced.'));
    }
  };

  const handleApproveEarlyPreview = async () => {
    const data = await apiJson(`/api/jobs/${jobId}/render-first-preview`, {
      method: 'POST',
      headers: apiKey ? { 'X-Gemini-Key': apiKey } : {},
    });
    if (jobIdRef.current !== jobId) return;
    setFirstExportLink({ parentId: jobId, exportId: data.job_id });
    setOpenDiscoveryPreview(null);
  };

  const handleIndexTranscript = async () => {
    const response = await apiJson(`/api/jobs/${jobId}/index-transcript`, { method: 'POST' });
    if (response.status === 'review') {
      const latest = await pollJob(jobId);
      setResults(latest.result);
      return;
    }
    setProcessingMedia(null);
    setTranscriptIndexJob(jobId);
    setLogs(['Queued the remaining source audio for transcription.']);
    setLogTimes([]);
    setStatus('processing');
  };

  // Resume the job the visitor started before signing in. Runs on the render
  // that first sees isSignedIn true — after a magic link or a Google round trip,
  // i.e. a fresh document — and replays the request through handleProcess, so
  // the entitlement gate still decides whether it actually runs: an unentitled
  // account lands on #/pricing with the request still parked, and pays for it
  // later. `resumedStamp` keeps one parked request from being replayed twice in
  // the same document (the pricing redirect would otherwise loop on it).
  const handleProcessRef = useRef(null);
  const resumedStampRef = useRef(0);
  useEffect(() => {
    handleProcessRef.current = handleProcess;
  });
  useEffect(() => {
    if (!billingEnabled || !isSignedIn) return;
    const pending = peekPendingJob();
    if (!pending || pending.stamp === resumedStampRef.current) return;
    resumedStampRef.current = pending.stamp;
    track('JobResumedAfterSignin', { props: { type: pending.data?.type || 'unknown' } });
    handleProcessRef.current(pending.data);
  }, [billingEnabled, isSignedIn]);

  // State that belongs to one job and must never leak into the next one
  // (G-09, G-14): range start, first-video grant, queue place, discovery and
  // repair/replace messages.
  const resetPerJobState = () => {
    setPartialJob(null);
    setFirstVideoJob(false);
    setQueueInfo(null);
    setJobGone(false);
    setJobError('');
    setCanPauseDiscovery(false);
    setDiscoveryAction('');
    setDiscoveryActionError('');
    setRepairError('');
    setReplaceError('');
  };

  const handleReset = () => {
    restoredCompletion.current = null;
    // A submission still uploading no longer owns the screen.
    submissions.current.abandon();
    // Flush any pending edit-state sync before dropping the project: the clips
    // themselves are already archived to R2 as they were edited.
    if (jobId) void projectEdits.flush(jobId);
    setStatus('idle');
    setJobId(null);
    setResults(null);
    setLogs([]);
    setLogTimes([]);
    setProcessingMedia(null);
    setProjectState(null);
    setNoSource(false);
    resetPerJobState();
    localStorage.removeItem(sessionKey);
  };
  useEffect(() => {
    handleResetRef.current = handleReset;
  });

  const handleProjectDeleted = (deletedJobId) => {
    setDeleteTarget(null);
    projectEdits.discard(deletedJobId);
    if (firstExportLink?.exportId === deletedJobId) {
      setFirstExportLink(null);
      setFirstPreview((preview) => preview?.jobId === firstExportLink.parentId ? { ...preview, can_export: false } : preview);
    }
    if (deletedJobId !== jobIdRef.current) return;
    handleReset();
  };

  // Put a job that is not finished on screen, as its own status reads.
  const showJob = async (id) => {
    const data = await pollJob(id);
    if (data.status === 'completed') {
      await restoreProject(id);
      return;
    }
    handleReset();
    setJobId(id);
    setResults(data.result || null);
    setLogs(Array.isArray(data.logs) ? data.logs : []);
    setLogTimes(Array.isArray(data.log_times) ? data.log_times : []);
    setProcessingMedia({ type: 'server', payload: `/api/source/${id}` });
    setQualityGate(null);
    // Anything but review is followed by the status poll, which settles it
    // (paused, failed with its reason, or done).
    setStatus(data.status === 'review' ? 'review' : 'processing');
    setActiveTab('dashboard');
  };

  const handleOpenObsReplay = async (id) => {
    await apiJson(`/api/local/obs-replays/${id}/review`, { method: 'POST' });
    await showJob(id);
  };

  // "Open it" on the notice of a submission that finished uploading after the
  // user had moved on (G-01).
  const openBackgroundJob = async (id) => {
    setBackgroundJob(null);
    try {
      await showJob(id);
    } catch (e) {
      console.error('Opening the earlier submission failed', e);
      setBackgroundJob({ jobId: id, error: plainError(e, 'Could not open it here. Look for it in History.') });
    }
  };

  // --- UI Components ---

  // One nav definition drives all three surfaces: the desktop rail, the mobile
  // drawer, and the bottom tab bar. `short` is the tab-bar label — the full one
  // wraps to two lines in a 5-up bar on a 360px phone.
  const navItems = [
    { id: 'dashboard', ord: '01', icon: LayoutDashboard, label: 'Clip Generator', short: 'clips', primary: true },
    // Cloud only: it runs on the managed pipeline and the Upload-Post connection.
    ...(billingEnabled ? [{ id: 'autopilot', ord: '02', icon: Rocket, label: 'Autopilot', short: 'autopilot', isNew: true }] : []),
    ...(localMode ? [{ id: 'live-replays', icon: Radio, label: 'Live Replays', short: 'live' }] : []),
    ...(localMode ? [{ id: 'automation', icon: Rocket, label: 'Automation', short: 'automation' }] : []),
    { id: 'saasshorts', ord: '03', icon: Sparkles, label: 'AI Shorts', short: 'ai shorts', byok: !localMode, primary: true },
    { id: 'ai-agent', ord: '04', icon: Bot, label: 'AI Agent', short: 'agent', byok: true },
    { id: 'ugc-gallery', ord: '05', icon: LayoutGrid, label: 'UGC Gallery', short: 'gallery', primary: true },
    { id: 'thumbnails', ord: '06', icon: Image, label: 'YouTube Studio', short: 'studio', primary: true },
    ...(localMode || (billingEnabled && isSignedIn) ? [{ id: 'history', ord: '07', icon: History, label: 'History', short: 'history' }] : []),
    ...(localMode ? [{ id: 'publishing', icon: Calendar, label: 'Publishing', short: 'publishing' }] : []),
    ...(localMode ? [{ id: 'marketplace', icon: Users, label: 'Campaigns', short: 'campaigns' }] : []),
    { id: 'settings', ord: '08', icon: Settings, label: 'Settings', short: 'settings' },
  ];
  const activeNav = navItems.find((n) => n.id === activeTab);

  // Escape closes the mobile drawer. The shell itself is overflow-hidden, so
  // there is no body scroll to lock behind it. It is a modal dialog: focus
  // moves into it, Tab stays inside, and returns to the menu button.
  const navDrawerRef = useRef(null);
  useFocusTrap(navDrawerRef, navOpen);
  useEffect(() => {
    if (!navOpen) return;
    const onKey = (e) => { if (e.key === 'Escape') setNavOpen(false); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [navOpen]);

  const goToTab = (id) => {
    if (tutorialLock && id !== 'dashboard') return;
    setActiveTab(id);
    setNavOpen(false);
  };
  const tabLocked = (id) => tutorialLock && id !== 'dashboard';

  // Shared footer links (landing, repo, pricing, contact) — same list in the
  // desktop rail and the mobile drawer, so they can never drift apart.
  const NavFooterLinks = ({ collapsed = false }) => (
    <>
      {billingEnabled && <a
        href="#landing"
        className="flex items-center gap-2 px-3 py-2 text-xs lowercase text-muted hover:text-ink2 transition-colors"
      >
        <Globe size={14} className="shrink-0" />
        <span className={collapsed ? 'hidden lg:block truncate' : 'truncate'}>landing page</span>
      </a>}
      <a
        href={UPSTREAM_URL}
        target="_blank"
        rel="noopener noreferrer"
        className="flex items-center gap-2 px-3 py-2 text-xs lowercase text-muted hover:text-ink2 transition-colors"
      >
        <svg height="14" viewBox="0 0 16 16" version="1.1" width="14" aria-hidden="true" fill="currentColor" className="shrink-0"><path fillRule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path></svg>
        <span className={collapsed ? 'hidden lg:block truncate' : 'truncate'}>built on openshorts</span>
      </a>
      {billingEnabled && (
        <a
          href="#/pricing"
          className="flex items-center gap-2 px-3 py-2 text-xs lowercase text-muted hover:text-ink2 transition-colors"
        >
          <Sparkles size={14} className="shrink-0" />
          <span className={collapsed ? 'hidden lg:block truncate' : 'truncate'}>plans &amp; pricing</span>
        </a>
      )}
      {billingEnabled && <a
        href="mailto:info@openshorts.app"
        className="flex items-center gap-2 px-3 py-2 text-xs lowercase text-muted hover:text-ink2 transition-colors"
      >
        <Mail size={14} className="shrink-0" />
        <span className={collapsed ? 'hidden lg:block truncate' : 'truncate'}>info@openshorts.app</span>
      </a>}
    </>
  );

  // Desktop rail: icon-only from md, labelled from lg. Below md it is gone
  // entirely — an unlabelled 80px rail ate a fifth of a phone screen.
  const Sidebar = () => (
    <div className="hidden md:flex w-20 lg:w-64 bg-paper2 border-r border-rule flex-col h-full shrink-0 transition-all duration-300">
      <a href="#app" onClick={() => goToTab('dashboard')} className="p-6 flex items-center gap-3" title={`${BRAND} home`}>
        <div className="w-8 h-8 bg-paper3 rounded-input flex items-center justify-center shrink-0 overflow-hidden border border-rule">
          <img src={LOGO} alt="Logo" className="w-full h-full object-cover" />
        </div>
        <span className="font-display lowercase text-lg text-ink hidden lg:block">{BRAND}</span>
      </a>

      <nav className="flex-1 overflow-y-auto custom-scrollbar px-4 py-4 space-y-1">
        {navItems.map((item) => {
          const NavIcon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              data-tutorial={item.id === 'dashboard' ? 'nav-clips' : undefined}
              onClick={() => goToTab(item.id)}
              title={tabLocked(item.id) ? 'Finish your first clips to unlock' : item.label}
              disabled={tabLocked(item.id)}
              className={`relative w-full flex items-center gap-3 px-3 py-2.5 rounded-input transition-colors ${isActive ? 'bg-paper3 text-ink' : 'text-muted hover:text-ink2 hover:bg-paper3/50'} ${tabLocked(item.id) ? 'opacity-40 cursor-not-allowed hover:bg-transparent hover:text-muted' : ''}`}
            >
              {isActive && (
                <span className="absolute left-0 top-1.5 bottom-1.5 w-0.5 bg-brass rounded-full" aria-hidden="true" />
              )}
              <NavIcon size={18} className={`shrink-0 ${isActive ? 'text-brass' : ''}`} />
              <span className="text-sm lowercase hidden lg:block flex-1 text-left truncate">{item.label}</span>
              {tabLocked(item.id)
                ? <Lock size={12} className="shrink-0 hidden lg:block" />
                : item.byok ? <span className="readout hidden lg:block">BYOK</span>
                  : item.isNew ? <span className="badge-brass hidden lg:block">new</span> : null}
              <span className="readout hidden lg:block">{item.ord}</span>
            </button>
          );
        })}
      </nav>

      <div className="p-4 border-t border-rule space-y-1">
        <NavFooterLinks collapsed />
      </div>
    </div>
  );

  // Mobile drawer: the complete nav, reachable from the header's menu button.
  // Called as a function, not mounted as <MobileNavDrawer />: a component
  // defined in here is a new type on every render, so the drawer was rebuilt
  // (and lost keyboard focus) each time the job poll re-rendered the app.
  const MobileNavDrawer = () => (
    <div
      ref={navDrawerRef}
      className="md:hidden fixed inset-0 z-[90] flex"
      role="dialog"
      aria-modal="true"
      aria-label="Navigation"
    >
      <div
        className="absolute inset-0 bg-black/60 animate-fade"
        onClick={() => setNavOpen(false)}
        aria-hidden="true"
      />
      <div className="relative w-[17rem] max-w-[82vw] h-full bg-paper2 border-r border-rule flex flex-col animate-slide-in-left">
        <div className="flex items-center justify-between px-5 h-14 border-b border-rule shrink-0">
          <a href="#app" className="flex items-center gap-2.5" onClick={() => goToTab('dashboard')}>
            <div className="w-7 h-7 bg-paper3 rounded-input overflow-hidden border border-rule shrink-0">
              <img src={LOGO} alt="" className="w-full h-full object-cover" />
            </div>
            <span className="font-display lowercase text-lg text-ink">{BRAND}</span>
          </a>
          <button
            onClick={() => setNavOpen(false)}
            aria-label="close navigation"
            className="p-2 -mr-2 text-muted hover:text-ink transition-colors"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto custom-scrollbar px-3 py-3 space-y-1">
          {navItems.map((item) => {
            const NavIcon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => goToTab(item.id)}
                disabled={tabLocked(item.id)}
                aria-current={isActive ? 'page' : undefined}
                title={tabLocked(item.id) ? 'Finish your first clips to unlock' : undefined}
                className={`relative w-full flex items-center gap-3 px-3 py-3 rounded-input transition-colors ${isActive ? 'bg-paper3 text-ink' : 'text-muted active:bg-paper3/60'} ${tabLocked(item.id) ? 'opacity-40 cursor-not-allowed' : ''}`}
              >
                {isActive && (
                  <span className="absolute left-0 top-2 bottom-2 w-0.5 bg-brass rounded-full" aria-hidden="true" />
                )}
                <NavIcon size={18} className={`shrink-0 ${isActive ? 'text-brass' : ''}`} />
                <span className="text-[0.95rem] lowercase flex-1 text-left truncate">{item.label}</span>
                {tabLocked(item.id)
                  ? <Lock size={12} className="shrink-0" />
                  : item.byok ? <span className="readout shrink-0">BYOK</span>
                    : item.isNew ? <span className="badge-brass shrink-0">new</span> : null}
              </button>
            );
          })}
        </nav>

        <div className="px-3 py-3 border-t border-rule space-y-0.5 safe-bottom shrink-0">
          <NavFooterLinks />
        </div>
      </div>
    </div>
  );

  // Bottom tab bar: the four everyday destinations plus "more" for the rest.
  // It is a flex sibling of the scrolling pane rather than `fixed`, so nothing
  // ever hides behind it and no pane needs compensating padding.
  const MobileTabBar = () => {
    const tabs = navItems.filter((n) => n.primary);
    const moreActive = !tabs.some((t) => t.id === activeTab);
    return (
      <nav className="md:hidden shrink-0 border-t border-rule bg-paper2 safe-bottom">
        <div className="flex items-stretch">
          {tabs.map((item) => {
            const NavIcon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                data-tutorial={item.id === 'dashboard' ? 'nav-clips' : undefined}
                onClick={() => goToTab(item.id)}
                disabled={tabLocked(item.id)}
                aria-current={isActive ? 'page' : undefined}
                title={tabLocked(item.id) ? 'Finish your first clips to unlock' : undefined}
                className={`flex-1 min-w-0 flex flex-col items-center justify-center gap-1 py-2 min-h-[56px] transition-colors ${isActive ? 'text-ink' : 'text-muted active:text-ink2'} ${tabLocked(item.id) ? 'opacity-40 cursor-not-allowed' : ''}`}
              >
                <NavIcon size={19} className={isActive ? 'text-brass' : ''} />
                <span className="text-[10.5px] lowercase leading-none truncate max-w-full px-0.5">{item.short}</span>
              </button>
            );
          })}
          <button
            onClick={() => setNavOpen(true)}
            aria-label="more sections"
            aria-expanded={navOpen}
            className={`flex-1 min-w-0 flex flex-col items-center justify-center gap-1 py-2 min-h-[56px] transition-colors ${moreActive ? 'text-ink' : 'text-muted active:text-ink2'}`}
          >
            <Menu size={19} className={moreActive ? 'text-brass' : ''} />
            <span className="text-[10.5px] lowercase leading-none">more</span>
          </button>
        </div>
      </nav>
    );
  };

  const earlyPreviewCard = (discoveryPreview || earlyExport) ? (
    <EarlyPreviewCard preview={discoveryPreview} earlyExport={earlyExport} discovering={canPauseDiscovery}
      onPreview={() => setOpenDiscoveryPreview(discoveryPreview)} />
  ) : null;

  return (
    /* h-dvh where supported: on mobile Safari/Chrome `100vh` is the tallest the
       viewport ever gets, so a h-screen shell hides its own bottom bar behind
       the browser chrome until the user scrolls. */
    <div className="flex h-screen supports-[height:100dvh]:h-[100dvh] bg-paper overflow-hidden">
      <Sidebar />
      {navOpen && MobileNavDrawer()}

      <main className="flex-1 min-w-0 flex flex-col h-full overflow-hidden relative">
        {/* Top Header */}
        <header className="h-14 border-b border-rule bg-paper flex items-center justify-between gap-2 px-3 sm:px-6 shrink-0 z-10">
          <div className="flex items-center gap-2 sm:gap-4 min-w-0">
            {/* Mobile: the drawer handle, and the section name the icon rail
                used to carry. Without it a phone has no "where am I". */}
            <button
              onClick={() => setNavOpen(true)}
              aria-label="open navigation"
              className="md:hidden -ml-1 p-2 rounded-input text-muted active:bg-paper3 transition-colors shrink-0"
            >
              <Menu size={20} />
            </button>
            <span data-tutorial="nav-clips" className="md:hidden font-display lowercase text-base text-ink truncate">
              {activeNav?.label || BRAND}
            </span>
            {status !== 'idle' && (
              <button
                onClick={handleReset}
                className="btn-quiet px-3 py-1.5 text-xs shrink-0"
                aria-label="New Project"
              >
                <Plus size={14} />
                <span className="hidden sm:inline">New Project</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 sm:gap-4 shrink-0">
            {userProfiles.length > 0 && (
              <UserProfileSelector
                profiles={userProfiles}
                selectedUserId={uploadUserId}
                onSelect={setUploadUserId}
                onConnect={isManaged ? handleConnectSocials : undefined}
              />
            )}

            {/* Cloud: minutes meter + account/sign-in. For free users the meter
                opens the upgrade modal — otherwise the only path to a plan is
                failing against the quota wall. */}
            {billingEnabled && isManaged && (
              <UsageMeter onClick={() => {
                if (plan === 'free') openUpsell({ source: 'meter' });
                else { window.location.hash = '#/account'; }
              }} />
            )}
            {billingEnabled && isSignedIn && !isManaged && (
              <button onClick={() => setShowPlanChoice(true)}
                className="btn-primary px-4 py-2 text-xs">
                Choose a plan
              </button>
            )}
            {billingEnabled && !isSignedIn && (
              <button onClick={() => setShowLogin(true)}
                className="btn-ghost px-4 py-2 text-xs">
                Sign in
              </button>
            )}
            {billingEnabled && isSignedIn && <ProfileMenu onUpgrade={isManaged ? openUpsell : null} />}

            {/* Hidden below sm: the standing banner underneath already says the
                same thing, and two warnings in a 360px header is just noise. */}
            {keysMissing && (
              <button
                onClick={() => (billingEnabled && !isSignedIn ? setShowLogin(true) : goToTab('settings'))}
                className="badge-warn hover:brightness-125 transition-all hidden sm:inline-flex"
                title="Configure connected services"
              >
                <AlertTriangle size={12} />
                <span>Set up highlight selection</span>
              </button>
            )}
          </div>
        </header>

        {/* Declined renewal or plan set to end: on every screen, not only the account page. */}
        {billingEnabled && isSignedIn && <BillingNotice />}

        {keysMissing && (
          <div className="mx-3 sm:mx-6 mt-3 px-3.5 sm:px-4 py-3 bg-paper2 border border-rule rounded-card flex flex-wrap items-center justify-between gap-2.5 sm:gap-4 shrink-0 animate-fade">
            <div className="flex items-start sm:items-center gap-2.5 sm:gap-3 text-sm text-ink2 min-w-0 flex-1">
              <KeyRound size={16} className="shrink-0 text-warn mt-0.5 sm:mt-0" />
              <div className="min-w-0">
                <span className="text-muted">
                  Set up a local language model or Gemini for automatic highlight selection. You can still export a chosen range: choose Advanced, then Export one clip.
                </span>
              </div>
            </div>
            <button
              onClick={() => goToTab('settings')}
              className="btn-quiet px-3 py-1.5 text-xs shrink-0 w-full sm:w-auto"
            >
              Go to Settings
            </button>
          </div>
        )}

        {/* Session Recovery Banner */}
        {sessionRecovered && (
          <div className="mx-3 sm:mx-6 mt-2 px-3.5 sm:px-4 py-3 bg-paper2 border border-rule rounded-card flex items-start justify-between gap-3 animate-fade shrink-0">
            <div className="flex items-start sm:items-center gap-2 text-sm text-ink2 flex-wrap min-w-0">
              <RotateCcw size={16} className="text-brass shrink-0 mt-0.5 sm:mt-0" />
              <span className="font-medium">Session recovered</span>
              <span className="text-muted text-xs">Your previous work has been restored.</span>
            </div>
            <button
              onClick={() => setSessionRecovered(false)}
              aria-label="dismiss"
              className="text-muted hover:text-ink transition-colors shrink-0 -m-1 p-1"
            >
              <X size={16} />
            </button>
          </div>
        )}

        {/* The restored job is no longer on the server (purged or not yours). */}
        {jobGone && (
          <div role="status" className="mx-3 sm:mx-6 mt-2 px-3.5 sm:px-4 py-3 bg-paper2 border border-rule rounded-card flex items-start justify-between gap-3 animate-fade shrink-0">
            <div className="flex items-start sm:items-center gap-2 text-sm text-ink2 flex-wrap min-w-0">
              <History size={16} className="text-brass shrink-0 mt-0.5 sm:mt-0" />
              <span className="font-medium">That project is no longer open</span>
              <span className="text-muted text-xs">
                {billingEnabled && isSignedIn
                  ? 'If it finished, its clips are saved in History.'
                  : 'The server has already cleared it. Start a new project to keep going.'}
              </span>
            </div>
            <button
              onClick={() => setJobGone(false)}
              aria-label="dismiss"
              className="text-muted hover:text-ink transition-colors shrink-0 -m-1 p-1"
            >
              <X size={16} />
            </button>
          </div>
        )}

        {/* A submission that finished uploading after the user had moved on. */}
        {backgroundJob && (
          <div role={backgroundJob.error ? 'alert' : 'status'} className="mx-3 sm:mx-6 mt-2 px-3.5 sm:px-4 py-3 bg-paper2 border border-rule rounded-card flex items-start justify-between gap-3 animate-fade shrink-0">
            <div className="flex items-start sm:items-center gap-2 text-sm text-ink2 flex-wrap min-w-0">
              {backgroundJob.error
                ? <AlertTriangle size={16} className="text-warn shrink-0 mt-0.5 sm:mt-0" />
                : <Activity size={16} className="text-brass shrink-0 mt-0.5 sm:mt-0" />}
              {backgroundJob.jobId && !backgroundJob.error && (
                <>
                  <span className="font-medium">Your earlier video started as its own project</span>
                  <span className="text-muted text-xs">It keeps running while you work here. When it finishes, it is also in History.</span>
                </>
              )}
              {backgroundJob.error && <span>{backgroundJob.error}</span>}
              {backgroundJob.jobId && (
                <button type="button" className="btn-quiet text-xs" onClick={() => openBackgroundJob(backgroundJob.jobId)}>
                  Open it
                </button>
              )}
            </div>
            <button
              onClick={() => setBackgroundJob(null)}
              aria-label="dismiss"
              className="text-muted hover:text-ink transition-colors shrink-0 -m-1 p-1"
            >
              <X size={16} />
            </button>
          </div>
        )}

        {/* Included tools (Clip Generator, YouTube Studio): non-blocking trial prompt. */}
        {gateThisTab && <TrialGate toolName={TOOL_NAMES[activeTab] || 'this'} />}

        {/* Advanced tools (AI Shorts, AI Agent): BYOK fal.ai + ElevenLabs notice. */}
        {advancedThisTab && <AdvancedBanner needsPlan={needsPlan} onKeys={() => goToTab('settings')} />}

        {/* Main Workspace */}
        <div className="flex-1 overflow-hidden relative">

          {/* View: Settings */}
          {activeTab === 'settings' && (
            <div className="h-full overflow-y-auto p-4 sm:p-8 max-w-2xl mx-auto animate-fade">
              <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 mb-8">
                <div>
                  <p className="eyebrow mb-1.5">08 · SETTINGS</p>
                  <h1 className="font-display lowercase text-2xl text-ink">Settings</h1>
                </div>
                <div className="flex items-center gap-2 text-xs text-muted mt-1">
                  <Shield size={12} className="text-ok shrink-0" />
                  {localMode ? 'Server providers and browser keys' : 'Privacy: browser keys are sent only with your requests'}
                </div>
              </div>
              {/* Self-hosted installs have no account page, so the agent
                  how-to lives here; cloud users get it (with OAuth) in Account. */}
              {!billingEnabled && <div className="mb-6"><McpConnectCard cloud={false} /></div>}
              {localMode && <LocalProviderSetup providers={localProviders.items} loading={localProviders.loading}
                error={localProviders.error} onRefresh={refreshLocalProviders} />}
              {localMode && <LocalAiUsage />}
              {localMode && <LocalRetentionSettings onChange={setLocalRetention} />}
              {localMode && <LocalCaptionVocabulary />}
              {isManaged ? (
                <div className="card p-6 mb-2">
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-input bg-paper3 flex items-center justify-center shrink-0">
                        <Shield size={16} className="text-brass" />
                      </div>
                      <h2 className="text-base font-medium text-ink lowercase">Included in your plan</h2>
                    </div>
                    <span className="badge-ok">Managed</span>
                  </div>
                  <p className="text-xs text-muted mb-5 leading-relaxed">
                    Your plan includes the <strong>Clip Generator</strong> and <strong>YouTube Studio</strong>,
                    fully managed — no API keys required. AI Shorts &amp; dubbing use your own fal.ai / ElevenLabs
                    keys (below). Connect your social accounts to publish directly.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={handleConnectSocials} className="btn-primary py-2 px-4 text-sm">
                      <Share2 size={16} /> Connect social accounts
                    </button>
                    <button onClick={() => setShowContentCalendar(true)} className="btn-quiet py-2 px-4 text-sm">
                      <Calendar size={16} /> Content calendar
                    </button>
                  </div>
                </div>
              ) : billingEnabled ? (
                <div className="card p-6 mb-2">
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 rounded-input bg-paper3 flex items-center justify-center shrink-0">
                        <Sparkles size={16} className="text-brass" />
                      </div>
                      <h2 className="text-base font-medium text-ink lowercase">Choose your plan</h2>
                    </div>
                    <span className="badge-ok">Free plan available</span>
                  </div>
                  <p className="text-xs text-muted mb-5 leading-relaxed">
                    Generate shorts with zero setup — no API keys needed. Start free with 20 min/month, or go paid from $12/mo. Cancel anytime.
                  </p>
                  <button onClick={() => setShowPlanChoice(true)} className="btn-primary py-2 px-4 text-sm">
                    <Sparkles size={16} /> Choose a plan
                  </button>
                </div>
              ) : (
                <>
              <KeyInput onKeySet={setApiKey} savedKey={apiKey} />

              <div className="card p-4 sm:p-6 mt-8">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-3">
                    <div className="w-9 h-9 rounded-input bg-paper3 flex items-center justify-center shrink-0">
                      <Share2 size={16} className="text-brass" />
                    </div>
                    <h2 className="text-base font-medium text-ink lowercase">Social Integration</h2>
                  </div>
                  <span className="text-xs text-muted">Optional</span>
                </div>
                <p className="text-xs text-muted mb-6 leading-relaxed">
                  Connect <strong>Upload-Post</strong> to publish clips to your social accounts.
                </p>
                <div className="space-y-4">
                  <label htmlFor="settings-upload-post-key" className="block text-sm text-muted">Upload-Post API Key</label>
                  <div className="flex flex-col sm:flex-row gap-2">
                    <input
                      id="settings-upload-post-key"
                      type="password"
                      value={uploadPostKey}
                      onChange={(e) => setUploadPostKey(e.target.value)}
                      onBlur={() => setUploadPostKeyCommitted(uploadPostKey)}
                      autoComplete="off"
                      className="input-field"
                      placeholder="ey..."
                    />
                    <button onClick={() => { setUploadPostKeyCommitted(uploadPostKey); fetchUserProfiles(); }} className="btn-quiet py-2 px-4 text-sm">
                      Connect
                    </button>
                    {(uploadPostKey || localUploadPostConfigured) && uploadUserId && (
                      <button onClick={() => setShowContentCalendar(true)} className="btn-quiet py-2 px-4 text-sm shrink-0">
                        <Calendar size={16} /> Content calendar
                      </button>
                    )}
                  </div>
                  <div className="text-xs text-muted leading-relaxed">
                    Connect your Upload-Post account to enable one-click publishing.
                    <div className="mt-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
                      <a href="https://app.upload-post.com/login" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">1. Login</span>
                        <span className="text-xs text-muted">Register account</span>
                      </a>
                      <a href="https://app.upload-post.com/manage-users" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">2. Profiles</span>
                        <span className="text-xs text-muted">Create & Connect</span>
                      </a>
                      <a href="https://app.upload-post.com/api-keys" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">3. API Key</span>
                        <span className="text-xs text-muted">Generate key</span>
                      </a>
                    </div>
                    <br />
                    <span className="text-muted">
                      Keys are only stored in your browser. They are sent to the backend only to process your request, never stored server-side.
                    </span>
                  </div>
                </div>
              </div>

                </>
              )}

              <div className="card p-4 sm:p-6 mt-8">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-3">
                    <div className="w-9 h-9 rounded-input bg-paper3 flex items-center justify-center shrink-0">
                      <Globe size={16} className="text-brass" />
                    </div>
                    <h2 className="text-base font-medium text-ink lowercase">Video Translation</h2>
                  </div>
                  <span className="readout">BYOK</span>
                </div>
                <p className="text-xs text-muted mb-6 leading-relaxed">
                  For <strong>AI Shorts &amp; dubbing</strong> — bring your own key. Translate your clips to different
                  languages using <strong>ElevenLabs</strong> AI dubbing (billed by ElevenLabs). Not covered by your plan.
                </p>
                <div className="space-y-4">
                  <label htmlFor="settings-elevenlabs-key" className="block text-sm text-muted">ElevenLabs API Key</label>
                  <div className="flex flex-col sm:flex-row gap-2">
                    <input
                      id="settings-elevenlabs-key"
                      type="password"
                      value={elevenLabsKey}
                      onChange={(e) => setElevenLabsKey(e.target.value)}
                      autoComplete="off"
                      className="input-field"
                      placeholder="sk_..."
                    />
                    {/* The key is kept in this browser as it is typed (and
                        removed when emptied); the button confirms it. */}
                    <button
                      onClick={() => {
                        setElevenLabsSaved(true);
                        setTimeout(() => setElevenLabsSaved(false), 2000);
                      }}
                      className={elevenLabsSaved ? 'badge-ok px-4' : 'btn-quiet py-2 px-4 text-sm'}
                    >
                      {elevenLabsSaved ? <><Check size={12} /> {elevenLabsKey ? 'saved' : 'removed'}</> : 'Save'}
                    </button>
                  </div>
                  {localElevenLabsConfigured && !elevenLabsKey && (
                    <p className="text-xs text-ok">Dubbing uses the ElevenLabs key saved under Server providers.</p>
                  )}
                  <div className="text-xs text-muted leading-relaxed">
                    Get your API key from ElevenLabs to enable video translation.
                    <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <a href="https://elevenlabs.io/sign-up" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">1. Sign Up</span>
                        <span className="text-xs text-muted">Create account</span>
                      </a>
                      <a href="https://elevenlabs.io/app/settings/api-keys" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">2. API Key</span>
                        <span className="text-xs text-muted">Generate key</span>
                      </a>
                    </div>
                    <br />
                    <span className="text-muted">
                      Keys are only stored in your browser. They are sent to the backend only to process your request, never stored server-side.
                    </span>
                  </div>
                </div>
              </div>

              <div className="card p-4 sm:p-6 mt-8">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-3">
                    <div className="w-9 h-9 rounded-input bg-paper3 flex items-center justify-center shrink-0">
                      <Sparkles size={16} className="text-brass" />
                    </div>
                    <h2 className="text-base font-medium text-ink lowercase">AI Shorts (UGC Videos)</h2>
                  </div>
                  <span className="readout">BYOK</span>
                </div>
                <p className="text-xs text-muted mb-6 leading-relaxed">
                  Generate UGC-style videos with AI actors for any product or business using <strong>fal.ai</strong>.
                  <strong> Not covered by your plan</strong> — bring your own fal.ai + ElevenLabs keys (billed by those
                  providers, ~$0.65-2 per video). Your plan still covers the AI script &amp; orchestration.
                </p>
                <div className="space-y-4">
                  <label htmlFor="settings-fal-key" className="block text-sm text-muted">fal.ai API Key</label>
                  <div className="flex flex-col sm:flex-row gap-2">
                    <input
                      id="settings-fal-key"
                      type="password"
                      value={falKey}
                      onChange={(e) => setFalKey(e.target.value)}
                      autoComplete="off"
                      className="input-field"
                      placeholder="fal_..."
                    />
                    <button
                      onClick={() => {
                        setFalSaved(true);
                        setTimeout(() => setFalSaved(false), 2000);
                      }}
                      className={falSaved ? 'badge-ok px-4' : 'btn-quiet py-2 px-4 text-sm'}
                    >
                      {falSaved ? <><Check size={12} /> {falKey ? 'saved' : 'removed'}</> : 'Save'}
                    </button>
                  </div>
                  <div className="text-xs text-muted leading-relaxed">
                    Get your API key from fal.ai to enable AI actor video generation.
                    <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <a href="https://fal.ai/dashboard/keys" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">1. Sign Up</span>
                        <span className="text-xs text-muted">Create fal.ai account</span>
                      </a>
                      <a href="https://fal.ai/dashboard/keys" target="_blank" rel="noopener noreferrer" className="p-2 border border-rule rounded-input hover:bg-paper3 transition-colors flex flex-col gap-1">
                        <span className="text-ink2 font-medium">2. API Key</span>
                        <span className="text-xs text-muted">Generate key</span>
                      </a>
                    </div>
                    <br />
                    <span className="text-muted">
                      Keys are only stored in your browser. Sent to backend only to process requests.
                    </span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* View: SaaS Shorts */}
          {activeTab === 'saasshorts' && (
            localMode && localGenerationEditor === 'local' ? (
              <LocalGenerationTab onOpenProject={restoreProject} onSettings={() => goToTab('settings')}
                onExternalEditor={() => setLocalGenerationEditor('providers')} />
            ) : (
              <div className="h-full flex flex-col min-h-0">
                {localMode && <div className="px-4 sm:px-8 py-3 border-b border-rule flex flex-wrap items-center justify-between gap-2">
                  <p className="text-sm text-muted">External provider editor · uses your provider credentials</p>
                  <button type="button" className="btn-quiet text-xs" onClick={() => setLocalGenerationEditor('local')}>Back to local generation</button>
                </div>}
                <div className="flex-1 min-h-0">
                  <SaaShortsTab geminiApiKey={apiKey} elevenLabsKey={elevenLabsKey} falKey={falKey} uploadPostKey={uploadPostKey} uploadUserId={uploadUserId} managed={isManaged} />
                </div>
              </div>
            )
          )}

          {/* View: AI Agent */}
          {activeTab === 'ai-agent' && (
            <div className="h-full overflow-y-auto custom-scrollbar p-4 sm:p-6 md:p-10 animate-fade">
              <div className="max-w-4xl mx-auto space-y-8">

                {/* Header */}
                <div className="space-y-3">
                  <p className="eyebrow flex items-center gap-2">
                    <Bot size={12} /> 03 · AI AGENT · AUTONOMOUS SKILL
                  </p>
                  <h1 className="font-display lowercase text-3xl md:text-4xl text-ink">
                    Your Personal Clipping Team
                  </h1>
                  <p className="text-muted text-base md:text-lg leading-relaxed max-w-2xl">
                    Drop your videos in a folder and a team of AI clippers picks the viral moments, edits them, and queues them for your approval — like having a 24/7 short-form editing crew on autopilot.
                  </p>
                </div>

                {/* Mobile-format warning */}
                <div className="px-4 py-3 rounded-card border border-rule bg-paper2 flex items-start gap-3">
                  <Smartphone size={18} className="text-warn shrink-0 mt-0.5" />
                  <div className="text-sm text-ink2">
                    <p className="font-medium text-ink mb-1">Upload videos already in vertical (9:16) mobile format.</p>
                    <p className="text-muted leading-relaxed">
                      The agent does not reframe horizontal footage. Make sure every source video is shot or pre-cropped to mobile/portrait format before dropping it into the input folder.
                    </p>
                  </div>
                </div>

                {/* Workflow */}
                <div className="grid md:grid-cols-3 gap-4">
                  <div className="card p-5 space-y-2">
                    <div className="w-10 h-10 rounded-input bg-paper3 flex items-center justify-center">
                      <Upload size={18} className="text-brass" />
                    </div>
                    <h3 className="font-medium text-ink lowercase">1. Drop your videos</h3>
                    <p className="text-xs text-muted leading-relaxed">
                      Put your long-form vertical footage in the watched folder. The skill picks one video per run.
                    </p>
                  </div>

                  <div className="card p-5 space-y-2">
                    <div className="w-10 h-10 rounded-input bg-paper3 flex items-center justify-center">
                      <Users size={18} className="text-brass" />
                    </div>
                    <h3 className="font-medium text-ink lowercase">2. AI clippers work</h3>
                    <p className="text-xs text-muted leading-relaxed">
                      Whisper transcribes, Gemini 3.1 Flash-Lite spots viral beats, FFmpeg cuts each clip and adds a hook overlay.
                    </p>
                  </div>

                  <div className="card p-5 space-y-2">
                    <div className="w-10 h-10 rounded-input bg-paper3 flex items-center justify-center">
                      <CheckCircle2 size={18} className="text-brass" />
                    </div>
                    <h3 className="font-medium text-ink lowercase">3. You validate, it ships</h3>
                    <p className="text-xs text-muted leading-relaxed">
                      Approve the candidates you like and the skill auto-publishes them to TikTok, Reels and YouTube Shorts via Upload-Post.
                    </p>
                  </div>
                </div>

                {/* Repo CTA */}
                <div className="card p-6 md:p-8 space-y-5">
                  <div className="flex items-start justify-between gap-4 flex-wrap">
                    <div>
                      <h2 className="font-display lowercase text-xl text-ink mb-1">skill-autoshorts</h2>
                      <p className="text-sm text-muted">
                        The Claude Code skill that powers this workflow. Install it once and trigger it whenever you want a fresh batch of clips.
                      </p>
                    </div>
                    <a
                      href="https://github.com/mutonby/skill-autoshorts"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-primary py-2 px-4 text-sm shrink-0"
                    >
                      View on GitHub <ExternalLink size={14} />
                    </a>
                  </div>

                  <div className="bg-paper border border-rule rounded-card p-4 font-mono text-xs text-ink2 flex items-center justify-between gap-3">
                    <span className="truncate">git clone https://github.com/mutonby/skill-autoshorts</span>
                    <button
                      onClick={() => navigator.clipboard.writeText('git clone https://github.com/mutonby/skill-autoshorts')}
                      className="text-muted hover:text-ink transition-colors shrink-0"
                      title="Copy"
                    >
                      <Copy size={14} />
                    </button>
                  </div>

                  <div className="grid sm:grid-cols-2 gap-3 text-sm">
                    <div className="flex items-start gap-2 text-ink2">
                      <Check size={16} className="text-brass shrink-0 mt-0.5" />
                      <span>Daily batch — picks one long video per run</span>
                    </div>
                    <div className="flex items-start gap-2 text-ink2">
                      <Check size={16} className="text-brass shrink-0 mt-0.5" />
                      <span>Whisper transcription with word-level timing</span>
                    </div>
                    <div className="flex items-start gap-2 text-ink2">
                      <Check size={16} className="text-brass shrink-0 mt-0.5" />
                      <span>Gemini 3.1 Flash-Lite multimodal moment detection</span>
                    </div>
                    <div className="flex items-start gap-2 text-ink2">
                      <Check size={16} className="text-brass shrink-0 mt-0.5" />
                      <span>Auto-publish to TikTok, Reels & YouTube Shorts</span>
                    </div>
                  </div>
                </div>

              </div>
            </div>
          )}

          {/* View: UGC Gallery */}
          {activeTab === 'ugc-gallery' && (
            <div className="h-full overflow-y-auto custom-scrollbar animate-fade">
              <div className="max-w-6xl mx-auto p-4 sm:p-6 md:p-8">
                <UGCGallery />
              </div>
            </div>
          )}

          {/* View: Autopilot */}
          {activeTab === 'autopilot' && (
            <div className="h-full overflow-y-auto custom-scrollbar animate-fade">
              <div className="max-w-6xl mx-auto p-4 sm:p-6 md:p-8">
                {isSignedIn ? (
                  <AutopilotTab
                    onOpenProject={restoreProject}
                    onUpgrade={() => (isManaged ? openUpsell({ source: 'autopilot' }) : setShowPlanChoice(true))}
                    justConnected={autopilotConnected}
                  />
                ) : (
                  <div className="max-w-2xl mx-auto card p-8 text-center">
                    <Rocket size={28} className="mx-auto mb-4 text-brass" />
                    <h1 className="font-display lowercase text-2xl text-ink mb-2">your channel, clipped on its own</h1>
                    <p className="text-muted text-sm mb-6">
                      Connect your YouTube channel and every new video turns into shorts automatically.
                      Sign in to set it up.
                    </p>
                    <button onClick={() => setShowLogin(true)} className="btn-primary">sign in</button>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* View: History */}
          {activeTab === 'history' && (
            <div className="h-full overflow-y-auto custom-scrollbar animate-fade">
              <div className="max-w-6xl mx-auto p-4 sm:p-6 md:p-8">
                {billingEnabled && !isSignedIn ? (
                  <div className="max-w-2xl mx-auto card p-8 text-center">
                    <History size={28} className="mx-auto mb-4 text-brass" />
                    <h1 className="font-display lowercase text-2xl text-ink mb-2">your clips are saved to your account</h1>
                    <p className="text-muted text-sm mb-6">
                      Sign in with the email address you used to create them and they open right here.
                    </p>
                    <button onClick={() => setShowLogin(true)} className="btn-primary">sign in</button>
                  </div>
                ) : (
                  <HistoryTab local={localMode} onReopenProject={restoreProject} onProjectDeleted={handleProjectDeleted} />
                )}
              </div>
            </div>
          )}

          {localMode && activeTab === 'publishing' && (
            <DesktopPublishingTab profiles={userProfiles} profile={uploadUserId}
              uploadPostKey={uploadPostKey} providerConfigured={localUploadPostConfigured}
              onSelectProfile={setUploadUserId} onOpenCalendar={() => setShowContentCalendar(true)}
              onSettings={() => goToTab('settings')} />
          )}

          {localMode && activeTab === 'live-replays' && <LiveReplaysTab onOpenReplay={handleOpenObsReplay} />}

          {localMode && activeTab === 'automation' && (
            <SelfHostedAutomationTab canPublish={Boolean(uploadPostProvider?.configured)} publishProfile={localUploadProfile}
              onOpenProject={restoreProject} onSettings={() => goToTab('settings')} />
          )}

          {localMode && activeTab === 'marketplace' && <LocalMarketplaceTab onSettings={() => setActiveTab('settings')} />}

          {activeTab === 'thumbnails' && (
            <ThumbnailStudio
              geminiApiKey={apiKey}
              uploadPostKey={uploadPostKey}
              uploadUserId={uploadUserId}
              managed={isManaged}
              onSettings={() => goToTab('settings')}
              onCreateClips={(sessionId) => {
                setActiveTab('dashboard');
                // The Studio source is the user's own upload, published to their
                // own channel; the handover carries that same attestation.
                handleProcess({ type: 'thumbnail_session', payload: sessionId, acknowledged: true });
              }}
            />
          )}

          {/* View: Dashboard (Idle) */}
          {activeTab === 'dashboard' && status === 'idle' && (
            <div className="h-full overflow-y-auto custom-scrollbar animate-fade">
              <div className="min-h-full flex flex-col items-center px-4 py-6 sm:px-6 sm:py-10">
              {/* On a phone the hero used to fill the fold on its own and push
                  the uploader — the whole point of the screen — below it. The
                  eyebrow, the display size and the gaps all shrink first. */}
              <div className="max-w-xl w-full space-y-4 sm:space-y-6">
                <div className="space-y-2">
                  <h1 className="font-display lowercase text-3xl sm:text-4xl text-ink">
                    Create shorts
                  </h1>
                  <p className="text-muted text-sm leading-relaxed">
                    Turn a long video into short clips for YouTube, Instagram, and TikTok.
                  </p>
                </div>

                {/* Shown only while idle: a running job replaces this view, so
                    there is no "processing" state to pass down here. */}
                <CreateClips onProcess={handleProcess} />

                {!tutorialLock && (
                  <p className="text-xs text-muted text-center">
                    <a
                      href={billingEnabled ? '#/account' : '#app'}
                      onClick={(e) => { if (!billingEnabled) { e.preventDefault(); goToTab('settings'); } }}
                      className="text-ink2 underline underline-offset-2 hover:text-brass transition-colors"
                    >
                      Generate clips with Claude, ChatGPT, or n8n
                    </a>
                  </p>
                )}
              </div>
              </div>
            </div>
          )}

          {activeTab === 'dashboard' && status === 'review' && (
            <CandidateReview key={jobId} jobId={jobId} results={results}
                onReviewChange={setResults} onApprove={handleApproveCandidates} onIndexTranscript={handleIndexTranscript}
                earlyPreview={earlyPreviewCard} onBackToReplays={() => goToTab('live-replays')} />
          )}

          {activeTab === 'dashboard' && status === 'paused' && (
            <section className="p-4 sm:p-6">
              <div className="card p-4 max-w-lg">
                <h2 className="text-ink font-medium">Discovery paused</h2>
                <p className="text-sm text-muted mt-2">{logs.findLast((line) => line.startsWith('The audio connection was interrupted.')) || 'Resume from the audio, transcript, and analysis saved so far.'}</p>
                {discoveryActionError && <p className="text-xs text-danger mt-2" role="alert">{discoveryActionError}</p>}
                <button className="btn-primary mt-3" type="button" disabled={!!discoveryAction}
                    onClick={() => setDiscoveryRunning(true)}>Resume discovery</button>
              </div>
              {earlyPreviewCard && <div className="max-w-lg mt-4">{earlyPreviewCard}</div>}
            </section>
          )}

          {/* View: Processing / Results (Split View) */}
          {activeTab === 'dashboard' && (status === 'processing' || status === 'complete' || status === 'error') && (
            <div className="h-full flex flex-col md:flex-row gap-3 md:gap-4 p-3 md:p-4 overflow-y-auto md:overflow-y-hidden custom-scrollbar animate-fade">

              {/* Left Panel: Preview & Status */}
              <div className={`${status === 'complete' ? 'w-full md:w-[30%] lg:w-[25%]' : 'w-full md:w-[55%] lg:w-[60%]'} md:h-full flex flex-col shrink-0 md:shrink card p-3.5 sm:p-6 md:overflow-y-auto custom-scrollbar transition-all duration-700 ease-in-out`}>
                <div className="mb-4 sm:mb-6 flex items-center justify-between gap-2">
                  <h2 className="text-sm font-medium text-ink lowercase flex items-center gap-2">
                    <Activity className={`text-brass ${status === 'processing' ? 'animate-pulse' : ''}`} size={18} />
                    Processing
                  </h2>
                  <span className={status === 'processing' ? 'badge-brass' :
                    status === 'complete' ? 'badge-ok' :
                      'badge-danger'
                    }>
                    {status.toUpperCase()}
                  </span>
                </div>

                {status === 'processing' && canPauseDiscovery && (
                  <button className="btn-quiet self-start mb-3" type="button" disabled={!!discoveryAction}
                      onClick={() => setDiscoveryRunning(false)}>{discoveryAction ? 'Pausing…' : 'Pause discovery'}</button>
                )}
                {discoveryActionError && <p className="text-xs text-danger mb-2" role="alert">{discoveryActionError}</p>}
                {status === 'processing' && (
                  <p role="status" className="flex items-center gap-2 mb-4 text-sm text-ink2">
                    <Loader2 size={16} className="animate-spin text-brass shrink-0" aria-hidden="true" />
                    <span>{jobId && jobReconnecting ? 'Reconnecting to the job' : queueInfo ? 'In queue' : !jobId && processingMedia?.type === 'file' ? 'Uploading source' : progress.stage}</span>
                    {jobId && !jobReconnecting && !queueInfo && progress.transfer && (
                      <span className="text-xs text-muted">{progress.transfer}</span>
                    )}
                  </p>
                )}
                {results?.validation_issues?.length > 0 && (
                  <div className="mb-4 space-y-2 text-sm">
                    {results.validation_issues.map(clip => (
                      <div className="rounded-input border border-rule p-3" key={clip.index}>
                        <p className="text-ink">{clip.title}</p>
                        <p className="text-xs text-warn mt-1">{clip.issues.join(' ')}</p>
                        <button className="btn-quiet mt-2 text-xs" type="button" disabled={repairingClip != null}
                            onClick={() => retryCheckedClip(clip)}>
                          {repairingClip === clip.index ? 'Rendering…' : 'Retry with Gameplay Priority'}
                        </button>
                      </div>
                    ))}
                    {repairError && <p className="text-xs text-danger" role="alert">{repairError}</p>}
                  </div>
                )}
                {status === 'error' && (
                  <p role="alert" className="mb-4 rounded-input border border-rule2 bg-paper px-3 py-2.5 text-sm text-danger break-words">
                    {jobError || 'Clip generation failed.'}
                  </p>
                )}

                {/* Trimmed run: say it while it renders, not only once the
                    clips land, so the shorter result is no surprise. */}
                {status === 'processing' && partialJob && !partialJob.chosen && plan === 'free' && isManaged && (
                  <button
                    onClick={() => openUpsell({ source: 'partial_processing', partialJob })}
                    className="mb-4 w-full text-left rounded-card border border-brass/40 bg-brass/5 px-4 py-3 text-sm hover:border-brass transition-colors"
                  >
                    <span className="text-ink">Clipping the first {partialJob.processed_minutes} of {partialJob.total_minutes} minutes with your free minutes.</span>{' '}
                    <span className="text-brass font-medium">Clip the whole video →</span>
                  </button>
                )}

                {/* Waiting in line: say where and for how long, and that paid
                    plans go first (they do: plan priority in the job queue). */}
                {status === 'processing' && queueInfo && (
                  <div className="mb-4 rounded-card border border-brass/40 bg-brass/5 px-4 py-3 text-sm">
                    <p className="text-ink">
                      {queueInfo.ahead === 0
                        ? 'You are next in line. Starting in a moment…'
                        : <>You are <b>#{queueInfo.position}</b> in line · {queueInfo.eta_is_minimum ? 'at least' : 'about'} <b>{Math.max(1, Math.round(queueInfo.eta_seconds / 60))} min</b></>}
                    </p>
                    {queueSlow ? (
                      /* The free queue is saturated and this video is far
                         back in it: later arrivals can still pass it
                         (eta_is_minimum), so the wait is hours, not minutes.
                         Said here, when it is this user's wait, with the one
                         thing that changes it. All of it is how the queue
                         works: plan priority, and paying re-keys the video
                         already in line. */
                      <>
                        <p className="mt-1 text-muted">
                          High demand right now: free videos wait behind paid ones and this can take hours.
                          We are adding capacity.
                        </p>
                        <button
                          onClick={() => { track('QueueUpsellClick', { props: { position: String(queueInfo.position), slow: '1' } }); if (isManaged) openUpsell({ source: 'queue' }); else setShowPlanChoice(true); }}
                          className="btn-primary mt-3"
                        >
                          Skip the line with a plan
                        </button>
                        <p className="mt-2 text-xs text-muted">
                          Paid videos are usually ready in minutes, and this one moves to the front as soon as you subscribe.
                        </p>
                      </>
                    ) : billingEnabled && !['starter', 'creator', 'pro'].includes(plan) && queueInfo.ahead > 0 && (
                      <button
                        onClick={() => { track('QueueUpsellClick', { props: { position: String(queueInfo.position) } }); if (isManaged) openUpsell({ source: 'queue' }); else setShowPlanChoice(true); }}
                        className="mt-2 text-xs lowercase text-brass hover:underline"
                      >
                        paid plans skip the line →
                      </button>
                    )}
                  </div>
                )}

                {/* Keep the source monitor distinct from the downloadable render. */}
                {processingMedia && (
                  <figure>
                    <figcaption className="text-xs text-muted mb-2">Original source footage</figcaption>
                    <ProcessingAnimation
                      media={processingMedia}
                      syncedTime={syncedTime}
                      isSyncedPlaying={isSyncedPlaying}
                      syncTrigger={syncTrigger}
                    />
                  </figure>
                )}

                {/* Logs Terminal */}
                <div className={`bg-paper rounded-card border border-rule overflow-hidden flex flex-col transition-all duration-500 ${status === 'complete' ? `min-h-0 opacity-50 hover:opacity-100 ${logsVisible ? 'h-32' : 'h-auto'}` : `flex-1 ${logsVisible ? 'min-h-[160px] sm:min-h-[200px]' : 'min-h-0 flex-none'}`}`}>
                  <button
                    type="button"
                    onClick={() => setLogsVisible(!logsVisible)}
                    aria-expanded={logsVisible}
                    className="w-full px-3.5 sm:px-4 py-2.5 border-b border-rule flex items-center justify-between gap-2 bg-paper2 shrink-0 text-left"
                  >
                    <span className="readout flex items-center gap-2">
                      <Terminal size={12} /> System Logs
                    </span>
                    <span className="flex items-center gap-2 text-muted">
                      {!logsVisible && logs.length > 0 && (
                        <span className="readout normal-case">{logs.length}</span>
                      )}
                      <ChevronDown size={16} className={logsVisible ? '' : 'rotate-180'} />
                    </span>
                  </button>
                  {logsVisible && (
                    <div className="flex-1 p-3.5 sm:p-4 overflow-y-auto font-mono text-[11px] sm:text-xs space-y-1.5 custom-scrollbar text-muted break-words">
                      {logs.map((log, i) => (
                        <div key={i} className={`flex gap-2 ${log.toLowerCase().includes('error') ? 'text-danger' : 'text-muted'}`}>
                          <span className="text-muted opacity-50 shrink-0 hidden sm:inline tabular-nums">
                            {logTimes[i] ? new Date(logTimes[i] * 1000).toLocaleTimeString() : ''}
                          </span>
                          <span className="min-w-0 break-words">{log}</span>
                        </div>
                      ))}
                      {status === 'processing' && (
                        <div className="animate-pulse text-brass">_</div>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* Right Panel: Results Grid */}
              <div className={`${status === 'complete' ? 'w-full md:w-[70%] lg:w-[75%]' : 'w-full md:w-[45%] lg:w-[40%]'} md:h-full flex flex-col shrink-0 md:shrink card p-3.5 sm:p-6 transition-all duration-700 ease-in-out`}>
                {/* Title + counters on one row, the two actions on their own row
                    below. Wrapping them all together dropped a lone half-width
                    "schedule week" pill under the title on a phone. */}
                <div className="mb-4 sm:mb-6 shrink-0 space-y-3">
                  <h2 className="font-display lowercase text-lg sm:text-xl text-ink flex flex-wrap items-center gap-2">
                    <span className="mr-auto">{indexingTranscript ? 'Source transcript'
                      : status === 'processing' && discoveryPreview && earlyExport?.status !== 'completed'
                        ? 'Candidate preview' : 'Rendered clips'}</span>
                    {clipsMaking ? (
                      <span className="readout bg-paper3 px-2.5 py-1 rounded-full text-brass">
                        {progress.ready}/{progress.total} Clips
                      </span>
                    ) : results?.clips?.length > 0 && (
                      <span className="readout bg-paper3 px-2.5 py-1 rounded-full">
                        {results.clips.length} Clips
                      </span>
                    )}
                    {results?.cost_analysis && !isManaged && (
                      <span className="readout bg-paper3 px-2.5 py-1 rounded-full" title={`Input: ${results.cost_analysis.input_tokens} | Output: ${results.cost_analysis.output_tokens}`}>
                        GEMINI · ${results.cost_analysis.total_cost.toFixed(5)}
                      </span>
                    )}
                  </h2>
                  {clipsMaking && (
                    <div
                      className="h-1 rounded-full bg-paper3 overflow-hidden"
                      role="progressbar" aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.ready}
                      aria-label="Clips ready"
                    >
                      <div
                        className="h-full bg-brass transition-all duration-500"
                        style={{ width: `${(progress.ready / progress.total) * 100}%` }}
                      />
                    </div>
                  )}
                  {jobId && (status === 'complete' || status === 'error') && (
                    <div className="flex flex-col sm:flex-row sm:justify-end items-stretch sm:items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setDeleteTarget({ jobId, title: results?.clips?.[0]?.video_title_for_youtube_short })}
                        className="btn-quiet px-3 py-2 text-xs"
                      >
                        <Trash2 size={14} /> delete project
                      </button>
                      {status === 'complete' && results?.clips?.length > 0 && (
                        <button
                          onClick={handleDownloadAll}
                          disabled={downloadingAll}
                          className="btn-ghost px-3 py-2 text-xs"
                          title="Download all clips as a ZIP"
                        >
                          {downloadingAll
                            ? <><Loader2 size={14} className="animate-spin" />zipping…</>
                            : <><Download size={14} />download all</>}
                        </button>
                      )}
                      {status === 'complete' && results?.clips?.length > 0 && (
                        <details className="relative">
                          <summary className="btn-ghost px-3 py-2 text-xs list-none cursor-pointer" title="Titles, hooks and captions of every clip">
                            <Download size={14} /> captions &amp; titles
                          </summary>
                          <div className="absolute right-0 z-10 mt-1 flex flex-col rounded-input border border-rule bg-paper2 p-1 text-xs shadow-lg">
                            <button type="button" className="btn-quiet justify-start px-3 py-1.5" onClick={() => handleExportText('csv')}>Spreadsheet (.csv)</button>
                            <button type="button" className="btn-quiet justify-start px-3 py-1.5" onClick={() => handleExportText('txt')}>Text (.txt)</button>
                          </div>
                        </details>
                      )}
                      {status === 'complete' && results?.clips?.length > 1 && (
                        <button
                          onClick={() => setShowScheduleWeek(true)}
                          className="btn-primary px-4 py-2 text-xs"
                        >
                          <Calendar size={14} />
                          schedule week
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {status === 'complete' && results?.clips?.length > 0 && (
                  <div className="mb-2 space-y-2">
                    {/* Partial job: the clips on screen come from the first N
                        minutes only. Say so, and sell the rest of the video. */}
                    {partialJob && !partialJob.chosen && (
                      <button
                        onClick={() => openUpsell({ source: 'partial_banner', partialJob })}
                        className="w-full text-left px-3 py-2.5 rounded-input bg-paper3 border border-brass/40 hover:border-brass text-sm transition-colors"
                      >
                        <span className="text-ink">These clips come from the first {partialJob.processed_minutes} of {partialJob.total_minutes} minutes.</span>{' '}
                        <span className="text-brass font-medium">Clip the whole video →</span>
                      </button>
                    )}
                    {/* Peak-moment upsell: they just SAW their clips — sell while
                        they're proud of the result, before asking for stars. */}
                    {firstVideoJob && !partialJob && (
                      <button
                        onClick={() => openUpsell({ source: 'first_video_banner' })}
                        className="w-full text-left px-3 py-2.5 rounded-input bg-paper3 border border-brass/40 hover:border-brass text-sm transition-colors"
                      >
                        <span className="text-ink">Your first video is on us: we clipped all of it.</span>{' '}
                        <span className="text-muted">That used this month's free minutes.</span>{' '}
                        <span className="text-brass font-medium">Keep clipping →</span>
                      </button>
                    )}
                    {plan === 'free' && (!partialJob || partialJob.chosen) && !firstVideoJob && (
                      <button
                        onClick={() => openUpsell({ source: 'results_banner' })}
                        className="w-full text-left px-3 py-2.5 rounded-input bg-paper3 border border-brass/40 hover:border-brass text-sm transition-colors"
                      >
                        <span className="text-ink">
                          {results?.clips?.length <= FREE_CLIPS_QUIET
                            ? `The free plan makes the ${FREE_CLIPS_PER_VIDEO} to ${FREE_CLIPS_QUIET} best clips of each video.`
                            : 'Like these clips?'}
                        </span>{' '}
                        <span className="text-muted">
                          {results?.clips?.length <= FREE_CLIPS_QUIET
                            ? `Plans get every clip, up to ${MAX_CLIPS_PER_VIDEO} per video, and these lose the watermark on the spot.`
                            : 'Upgrade and these exact clips lose the watermark on the spot, and stay for good.'}
                        </span>{' '}
                        <span className="text-brass font-medium">
                          {results?.clips?.length <= FREE_CLIPS_QUIET ? 'Get every clip →' : 'Remove the watermark →'}
                        </span>
                      </button>
                    )}
                    {showAutopilotNudge && (
                      <div className="w-full flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-3 px-3 py-2.5 rounded-input bg-paper3 border border-rule text-sm">
                        <div className="flex items-start gap-3 flex-1 min-w-0">
                          <Rocket size={16} className="text-brass shrink-0 mt-0.5" />
                          <div className="min-w-0 leading-relaxed">
                            <span className="text-ink">Want this for every new video, without coming back?</span>{' '}
                            <span className="text-muted">
                              Autopilot watches your YouTube channel and clips each new upload on its own
                              {plan === 'free' ? ', included in every paid plan.' : '.'}
                            </span>
                          </div>
                          <button
                            onClick={() => dismissAutopilotNudge('AutopilotNudgeDismissed')}
                            aria-label="dismiss"
                            className="sm:hidden shrink-0 -m-1 p-1 text-muted hover:text-ink"
                          >
                            <X size={16} />
                          </button>
                        </div>
                        <button
                          onClick={() => { dismissAutopilotNudge('AutopilotNudgeClicked'); setActiveTab('autopilot'); }}
                          className="btn-quiet shrink-0 text-xs py-1.5 px-3 lowercase w-full sm:w-auto"
                        >
                          set up autopilot →
                        </button>
                        <button
                          onClick={() => dismissAutopilotNudge('AutopilotNudgeDismissed')}
                          aria-label="dismiss"
                          className="hidden sm:block shrink-0 p-1 text-muted hover:text-ink"
                        >
                          <X size={14} />
                        </button>
                      </div>
                    )}
                    {/* Distribution nudge at the same peak: clips on screen,
                        publishing them is one connect away. Hidden once any
                        network is linked or the user dismisses it. */}
                    {showSocialNudge && (
                      <div className="w-full flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-3 px-3 py-2.5 rounded-input bg-paper3 border border-rule text-sm">
                        <div className="flex items-start gap-3 flex-1 min-w-0">
                          <div className="min-w-0 leading-relaxed">
                            <span className="text-ink">Publish these clips straight from here.</span>{' '}
                            <span className="text-muted">Connect your YouTube, TikTok or Instagram once — after that every clip is one click from posted.</span>
                          </div>
                          {/* On a phone the dismiss X rides the copy, so the CTA
                              below can run the full width of the card. */}
                          <button
                            onClick={() => {
                              track('SocialNudgeDismissed');
                              setSocialNudgeDismissed(true);
                              try { localStorage.setItem('os_social_nudge_dismissed', '1'); } catch (_) { /* ignore */ }
                            }}
                            aria-label="dismiss"
                            className="sm:hidden shrink-0 -m-1 p-1 text-muted hover:text-ink"
                          >
                            <X size={16} />
                          </button>
                        </div>
                        <button
                          onClick={() => { track('SocialNudgeConnect'); handleConnectSocials(); }}
                          className="btn-quiet shrink-0 text-xs py-1.5 px-3 lowercase w-full sm:w-auto"
                        >
                          connect socials →
                        </button>
                        <button
                          onClick={() => {
                            track('SocialNudgeDismissed');
                            setSocialNudgeDismissed(true);
                            try { localStorage.setItem('os_social_nudge_dismissed', '1'); } catch (_) { /* ignore */ }
                          }}
                          aria-label="dismiss"
                          className="hidden sm:block shrink-0 p-1 text-muted hover:text-ink"
                        >
                          <X size={14} />
                        </button>
                      </div>
                    )}
                    {/* Self-host only: cloud archives clips to the video library,
                        here they really are gone once the retention sweep runs. */}
                    {!billingEnabled && retentionSeconds > 0 && (
                      <div className="px-3 py-2.5 rounded-input bg-paper3 border border-paper3 text-sm">
                        <span className="text-ink">Clips are kept for {formatRetention(retentionSeconds)}, then deleted.</span>{' '}
                        <span className="text-muted">You can change project retention in Settings.</span>
                      </div>
                    )}
                  </div>
                )}

                {projectSaveErrors[jobId] && (
                  <div className="flex items-center gap-3 p-2 text-sm text-warn" role="status">
                    <span>{projectSaveErrors[jobId]}</span>
                    <button type="button" className="btn-quiet" onClick={() => projectEdits.flush(jobId, true)}>
                      retry save
                    </button>
                  </div>
                )}
                <div className="flex-1 overflow-y-auto custom-scrollbar p-1">
                  {earlyPreviewCard && <div className="mb-3">{earlyPreviewCard}</div>}
                  {status === 'complete' && <SelectionNote selection={results?.selection} replacement={results?.replacement} />}
                  {replaceError && <p className="mb-3 text-sm text-danger" role="alert">{replaceError}</p>}
                  {status === 'complete' && results?.clips?.length > 1 && (
                    <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
                      <label className="flex items-center gap-1.5 text-muted">Sort
                        <select className="input-field py-1 text-xs w-auto" value={clipOrder} onChange={(e) => setClipOrder(e.target.value)}>
                          {ORDERS.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
                        </select>
                      </label>
                      {attentionCount > 0 && (
                        <button type="button" aria-pressed={attentionOnly} onClick={() => setAttentionOnly((on) => !on)}
                          className={`btn-quiet px-2.5 py-1 ${attentionOnly ? 'text-warn' : ''}`}>
                          <AlertTriangle size={13} /> {attentionOnly ? 'Show all clips' : `${attentionCount} to look at before posting`}
                        </button>
                      )}
                    </div>
                  )}
                  {status === 'complete' && jobId && results?.clips?.length >= 3 && (
                    <ClipCollections jobId={jobId} clips={results.clips} geminiApiKey={apiKey} localMode={localMode} />
                  )}
                  {results && results.clips && results.clips.length > 0 ? (
                    <div className={`grid gap-4 pb-10 ${status === 'complete' ? 'grid-cols-[repeat(auto-fill,minmax(min(100%,600px),1fr))]' : 'grid-cols-1'}`}>
                      {(status === 'complete' ? shownClips : rankedClips).map(({ clip, index: i }) => (
                        <ResultCard
                          key={`${jobId}-${i}-${clip.video_url || ''}`}
                          clip={clip}
                          index={i}
                          jobId={jobId}
                          onEditClip={(index) => setEditingClip(index)}
                          onReframeClip={(index) => setReframingClip(index)}
                          onReplaceClip={status === 'complete' && canReplace(results, localMode) ? handleReplaceClip : null}
                          onModeChanged={status === 'processing' ? null : handleClipRerendered}
                          onUpgrade={isManaged ? openUpsell : null}
                          initialState={projectState?.clips?.find((c) => c.index === i
                            && (!c.server_file || clip.video_url?.endsWith(`/${c.server_file}`))) || null}
                          onStateChange={handleClipStateChange}
                          durable={durableClips[i]}
                          uploadPostKey={uploadPostKey}
                          providerConfigured={localUploadPostConfigured}
                          postizConfigured={localPostizConfigured}
                          uploadUserId={uploadUserId}
                          geminiApiKey={apiKey}
                          elevenLabsKey={elevenLabsKey}
                          elevenLabsServerKey={localElevenLabsConfigured}
                          isManaged={isManaged}
                          connectedPlatforms={(userProfiles.find((p) => p.username === uploadUserId) || userProfiles[0])?.connected ?? null}
                          onConnectSocials={isManaged ? handleConnectSocials : null}
                          onPlay={(time) => handleClipPlay(time)}
                          onPause={handleClipPause}
                          onBulkSubtitle={handleBulkSubtitles}
                          registerBulkCaption={registerBulkCaption}
                          clipCount={results.clips.length}
                          bulkProgress={bulkSub}
                        />
                      ))}
                    </div>
                  ) : (
                    status === 'processing' && !earlyPreviewCard ? (
                      <div className="h-full min-h-[140px] flex flex-col items-center justify-center text-muted space-y-3 text-center px-4">
                        <Loader2 size={28} className="animate-spin text-brass" />
                        <p className="text-sm lowercase">
                          {indexingTranscript ? 'Review will reopen when transcription finishes' : 'Waiting for the first clip'}
                        </p>
                      </div>
                    ) : results?.no_highlights ? (
                      <p className="text-sm text-muted">No moments with a clear payoff were found.</p>
                    ) : status === 'error' ? (
                      <div className="h-full min-h-[120px] flex items-center justify-center text-muted text-sm">
                        <p>No clips available</p>
                      </div>
                    ) : null
                  )}
                </div>
              </div>

            </div>
          )}

        </div>

        {/* Phone navigation. A flex sibling of the scrolling pane, not a fixed
            overlay, so content is never trapped behind it. */}
        <MobileTabBar />

      </main>

      {/* Missing API Key Modal */}
      <Modal
        isOpen={showKeyModal}
        onClose={() => setShowKeyModal(false)}
        eyebrow="SETUP"
        title="Set up highlight selection"
        footer={
          <div className="flex gap-3">
            <button
              onClick={() => setShowKeyModal(false)}
              className="btn-ghost flex-1 px-4 py-2 text-sm"
            >
              Cancel
            </button>
            <button
              onClick={() => { setShowKeyModal(false); goToTab('settings'); }}
              className="btn-primary flex-1 px-4 py-2 text-sm"
            >
              Go to Settings
            </button>
          </div>
        }
      >
        <div className="space-y-4">
          <p className="text-sm text-muted">
            Choose a local language model in Settings or enter a Gemini key below.
          </p>

          {/* Gemini block */}
          <div className={`rounded-input p-4 space-y-2 border ${!apiKey ? 'border-rule2' : 'border-rule opacity-70'}`}>
            <p className="text-xs font-medium text-ink flex items-center gap-2">
              {apiKey ? <Check size={12} className="text-ok" /> : <AlertTriangle size={12} className="text-warn" />}
              Gemini API Key {apiKey && <span className="text-ok">— set</span>}
            </p>
            {!apiKey && (
              <>
                <ol className="text-xs text-muted space-y-1 list-decimal list-inside">
                  <li>Go to <a href="https://aistudio.google.com/app/apikey" target="_blank" rel="noopener noreferrer" className="text-brass underline">aistudio.google.com/app/apikey</a></li>
                  <li>Sign in with your Google account</li>
                  <li>Click "Create API Key"</li>
                  <li>Copy the key and paste it below</li>
                </ol>
                <input
                  type="password"
                  placeholder="Paste your Gemini API key here..."
                  className="input-field"
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && e.target.value.trim()) {
                      setApiKey(e.target.value.trim());
                    }
                  }}
                />
              </>
            )}
          </div>

        </div>
      </Modal>

      <ScheduleWeekModal
        isOpen={showScheduleWeek}
        onClose={() => setShowScheduleWeek(false)}
        onViewCalendar={() => {
          setShowScheduleWeek(false);
          setShowContentCalendar(true);
        }}
        clips={results?.clips || []}
        jobId={jobId}
        uploadPostKey={uploadPostKey}
        providerConfigured={localUploadPostConfigured}
        uploadUserId={uploadUserId}
        isManaged={isManaged}
      />
      {showContentCalendar && (
        <ContentCalendar
          key={isManaged ? 'managed' : uploadUserId}
          isManaged={isManaged}
          uploadPostKey={uploadPostKey}
          providerConfigured={localUploadPostConfigured}
          uploadUserId={uploadUserId}
          onConnect={() => {
            setShowContentCalendar(false);
            handleConnectSocials();
          }}
          onClose={() => setShowContentCalendar(false)}
        />
      )}
      {deleteTarget && (
        <DeleteProjectDialog
          project={deleteTarget}
          onClose={() => setDeleteTarget(null)}
          onDeleted={handleProjectDeleted}
        />
      )}

      {/* Pre-flight quality gate */}
      {qualityGate && (
        <Modal isOpen={true} onClose={() => setQualityGate(null)} size="md" eyebrow="HEADS UP" title="low source quality">
          <div className="space-y-4">
            <p className="text-sm text-ink2">
              YouTube only offers <span className="text-brass font-semibold">{qualityGate.info.max_height}p</span> for this video
              (below the {qualityGate.info.min_height}p we recommend). Processing anyway will produce lower-quality clips.
            </p>
            {qualityGate.info.cookies_invalid && (
              <p className="text-xs text-muted">
                Your YouTube cookies look expired — refreshing them (export again from an incognito window) often unlocks HD.
              </p>
            )}
            <div className="flex gap-2 justify-end pt-2">
              <button onClick={() => setQualityGate(null)} className="btn-ghost">cancel</button>
              <button
                onClick={() => { const d = qualityGate.data; setQualityGate(null); handleProcess(d, true); }}
                className="btn-primary"
              >
                process anyway
              </button>
            </div>
          </div>
        </Modal>
      )}


      {editingClipData && (
        <ClipEditor
          jobId={jobId}
          clipIndex={editingClip}
          clipTitle={editingClipData.video_title_for_youtube_short || ''}
          onClose={() => setEditingClip(null)}
          onRerendered={handleClipRerendered}
        />
      )}
      {reframingClipData && (
        <ReframeEditor
          jobId={jobId}
          clipIndex={reframingClip}
          clipTitle={reframingClipData.video_title_for_youtube_short || ''}
          showLayoutPresets={localMode}
          onClose={() => setReframingClip(null)}
          onReframed={handleClipRerendered}
        />
      )}
      {openDiscoveryPreview?.jobId === jobId && (
        <Modal isOpen onClose={() => setOpenDiscoveryPreview(null)} size="lg" title="Early candidate preview">
          <DiscoveryPreview key={jobId} preview={openDiscoveryPreview} retry={earlyExport?.status === 'failed'}
            onExport={openDiscoveryPreview.can_export && (!earlyExport || earlyExport.status === 'failed')
              ? handleApproveEarlyPreview : undefined} />
        </Modal>
      )}
      {showLogin && <LoginModal onClose={() => setShowLogin(false)} queued={typeof peekPendingJob()?.data?.payload === 'string'} />}
      {showSurvey && <OnboardingSurvey onDone={() => setSurveyDone(true)} />}
      {tutorialPhase && !showSurvey && (
        <ClipTutorial
          phase={tutorialPhase}
          jobStatus={status}
          errorText={jobError}
          onStart={startTutorial}
          onSkip={skipTutorial}
          onDismissCelebrate={finishTutorial}
        />
      )}
      {showPlanChoice && <PlanChoiceModal onClose={() => setShowPlanChoice(false)} />}
      {showWmNotice && (
        <WatermarkModal
          source="results"
          jobId={jobId}
          previewSrc={results?.clips?.[0]?.video_url ? getApiUrl(results.clips[0].video_url) : null}
          onUpgrade={openUpsell}
          onClose={() => setShowWmNotice(false)}
        />
      )}
      {showTopUp && (
        <TopUpModal
          onClose={() => setShowTopUp(false)}
          required={topUpInfo.required}
          remaining={topUpInfo.remaining}
          partialMinutes={topUpInfo.partialMinutes}
          onPartial={topUpInfo.onPartial}
          context={topUpInfo.context || 'wall'}
          source={topUpInfo.source}
          highlight={topUpInfo.highlight}
          partialJob={topUpInfo.partialJob}
        />
      )}
      {showTrialUpgrade && (
        <TrialUpgradeModal
          plan={plan}
          onActivated={refreshMe}
          onClose={() => setShowTrialUpgrade(false)}
        />
      )}
    </div>
  );
}

export default App;
