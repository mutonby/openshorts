import { useState, useRef, useCallback, useEffect } from 'react';
import { Upload, Image, Loader2, Send, Check, Download, ArrowRight, ArrowLeft, Sparkles, Video, Type, X, Plus, MessageSquare, FileText, Youtube, AlertCircle, Settings } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiFetch, apiJson, QuotaError, openQuotaWall } from '../lib/api';
import { plainError, plainServerText } from '../lib/errors';
import { waitForPoll } from '../lib/jobPoll';
import StepIndicator from './ui/StepIndicator';
import SegmentedControl from './ui/SegmentedControl';

const STEPS = ['Input', 'Titles', 'Generate', 'Description', 'Publish'];
const PUBLISH_UNCONFIRMED = 'Check the publishing provider before trying again.';

// The server's reason ("This video is 240 minutes long...") instead of raw JSON.
function errorDetail(text) {
  return plainServerText(text, 'The server refused the request.');
}

function DragDropZone({ label, accept, onFile, file, onClear, icon }) {
  const Icon = icon;
  const [isDragging, setIsDragging] = useState(false);
  const inputRef = useRef(null);
  const imageRef = useRef(null);

  useEffect(() => {
    const image = imageRef.current;
    if (!file || !image) return;
    const url = URL.createObjectURL(file);
    image.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) onFile(f);
  }, [onFile]);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  if (file) {
    return (
      <div className="relative border border-rule2 rounded-card p-3 bg-paper3">
        <div className="flex items-center gap-3">
          {file.type?.startsWith('image/') ? (
            <img ref={imageRef} className="w-12 h-12 rounded-input object-cover" alt="" />
          ) : (
            <div className="w-12 h-12 rounded-input bg-paper2 border border-rule flex items-center justify-center">
              <Icon size={18} className="text-muted" />
            </div>
          )}
          <div className="flex-1 min-w-0">
            <p className="text-sm text-ink truncate">{file.name}</p>
            <p className="readout mt-0.5">{(file.size / 1024 / 1024).toFixed(1)} MB</p>
          </div>
          <button type="button" onClick={onClear} aria-label={`Remove ${file.name}`} className="text-muted hover:text-ink transition-colors">
            <X size={16} aria-hidden="true" />
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      onClick={() => inputRef.current?.click()}
      onDrop={handleDrop}
      onDragOver={handleDragOver}
      onDragLeave={() => setIsDragging(false)}
      className={`border-2 border-dashed rounded-card p-6 text-center cursor-pointer transition-colors duration-200 ${isDragging ? 'border-brass bg-paper3' : 'border-rule2 hover:border-brass'
        }`}
    >
      <Icon size={18} className="mx-auto text-muted mb-2" />
      <p className="text-sm text-ink2 lowercase">{label}</p>
      <p className="text-xs text-muted mt-1 lowercase">Drop or click to upload</p>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => e.target.files[0] && onFile(e.target.files[0])}
      />
    </div>
  );
}

export default function ThumbnailStudio({ geminiApiKey, uploadPostKey, uploadUserId, managed = false, onCreateClips = null, onSettings }) {
  // Managed (hosted plan): Gemini runs server-side via the bearer token, no BYOK key.
  // Only send X-Gemini-Key for self-host BYOK. apiFetch attaches the bearer token.
  const keyHeader = geminiApiKey ? { 'X-Gemini-Key': geminiApiKey } : {};
  const needsKey = !geminiApiKey && !managed;
  // Step management
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState(null); // 'video' or 'manual'

  // Step 1 state
  const [videoFile, setVideoFile] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // Step 2 state
  const [sessionId, setSessionId] = useState(null);
  const [titles, setTitles] = useState([]);
  const [selectedTitle, setSelectedTitle] = useState('');
  const [manualTitle, setManualTitle] = useState('');
  const [chatInput, setChatInput] = useState('');
  const [chatHistory, setChatHistory] = useState([]);
  const [isRefining, setIsRefining] = useState(false);
  const [recommended, setRecommended] = useState([]); // [{index, reason}]
  const [thumbnailTexts, setThumbnailTexts] = useState([]); // hook text paired with each title

  // Step 3 state
  const [faceImage, setFaceImage] = useState(null);
  const [bgImage, setBgImage] = useState(null);
  const [extraPrompt, setExtraPrompt] = useState('');
  const [thumbnailCount, setThumbnailCount] = useState(3);
  const [burnText, setBurnText] = useState(true); // crisp PIL text vs model-rendered text
  const [frames, setFrames] = useState(null); // null = not fetched yet
  const [framesLoading, setFramesLoading] = useState(false);
  const [framesError, setFramesError] = useState('');
  const [framesRetry, setFramesRetry] = useState(0);
  const [selectedFrame, setSelectedFrame] = useState(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [generatedThumbnails, setGeneratedThumbnails] = useState([]);

  // Description state
  const [description, setDescription] = useState('');
  const [isDescribing, setIsDescribing] = useState(false);

  // Step 4 (Publish) state
  const [selectedThumbnail, setSelectedThumbnail] = useState(null);
  const [isPublishing, setIsPublishing] = useState(false);
  const [publishResult, setPublishResult] = useState(null);
  const publishRequest = useRef(null);
  useEffect(() => () => publishRequest.current?.abort(), []);

  // Background preprocessing state
  const [preprocessSessionId, setPreprocessSessionId] = useState(null);
  const [isPreprocessing, setIsPreprocessing] = useState(false);
  // The pick each pre-upload belongs to: clearing or picking another video
  // cancels the old upload, so its answer can never be the one analysed.
  const preUpload = useRef({ token: 0, controller: null });
  const cancelPreUpload = () => {
    preUpload.current.token += 1;
    preUpload.current.controller?.abort();
    preUpload.current.controller = null;
    setPreprocessSessionId(null);
    setIsPreprocessing(false);
  };
  useEffect(() => () => preUpload.current.controller?.abort(), []);

  const chatEndRef = useRef(null);

  const scrollToBottom = () => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  // --- Background Pre-upload (starts Whisper immediately) ---
  const handlePreUpload = async (file) => {
    cancelPreUpload();
    const controller = new AbortController();
    const token = preUpload.current.token;
    preUpload.current.controller = controller;
    const current = () => preUpload.current.token === token;
    setIsPreprocessing(true);
    try {
      const formData = new FormData();
      formData.append('file', file);

      const res = await apiFetch('/api/thumbnail/upload', {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });
      if (!current()) return;

      if (res.ok) {
        const data = await res.json();
        if (!current()) return;
        if (typeof data?.session_id === 'string' && data.session_id) setPreprocessSessionId(data.session_id);
      } else {
        // Analyze still works: it uploads the file itself.
        console.error(`Thumbnail pre-upload refused (${res.status}); Analyze will upload the video.`);
      }
    } catch (e) {
      if (current()) console.error('Thumbnail pre-upload failed; Analyze will upload the video.', e);
    } finally {
      if (current()) {
        setIsPreprocessing(false);
        preUpload.current.controller = null;
      }
    }
  };

  // --- Step 1: Analyze Video ---
  const handleAnalyze = async () => {
    if (needsKey) return alert('Please set your Gemini API key in Settings first.');
    setIsAnalyzing(true);

    try {
      const formData = new FormData();

      if (preprocessSessionId) {
        // Use pre-uploaded session (Whisper already running/done in background)
        formData.append('session_id', preprocessSessionId);
      } else if (videoFile) {
        formData.append('file', videoFile);
      } else {
        return alert('Please upload a video file.');
      }

      const res = await apiFetch('/api/thumbnail/analyze', {
        method: 'POST',
        headers: keyHeader,
        body: formData
      });

      if (!res.ok) throw new Error(errorDetail(await res.text()));

      const data = await res.json();
      setSessionId(data.session_id);
      setTitles(data.titles || []);
      setThumbnailTexts(data.thumbnail_texts || []);
      setRecommended(data.recommended || []);
      setChatHistory([{
        role: 'assistant',
        content: `Here are 10 viral title suggestions based on your video. Titles marked TOP PICK are my top picks. Click one to select it, or tell me how to refine them.`
      }]);
      setStep(1);
    } catch (e) {
      if (e instanceof QuotaError) { openQuotaWall(e, 'thumbnails'); return; }
      alert(`Analysis failed: ${plainError(e)}`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleManualMode = () => {
    setMode('manual');
    setStep(1);
  };

  // --- Step 2: Title Selection / Refinement ---
  const handleSelectTitle = (title) => {
    setSelectedTitle(title);
  };

  const [confirmingTitle, setConfirmingTitle] = useState(false);
  const handleConfirmTitle = async () => {
    if (mode === 'manual' && manualTitle) {
      setSelectedTitle(manualTitle);
      // Manual mode: the server mints the session id when there is none yet
      // (crypto.randomUUID only exists on HTTPS or localhost, so a self-host
      // opened over plain-HTTP LAN threw here).
      setConfirmingTitle(true);
      try {
        const data = await apiJson('/api/thumbnail/titles', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...keyHeader
          },
          body: JSON.stringify({ title: manualTitle, ...(sessionId ? { session_id: sessionId } : {}) })
        });
        if (typeof data?.session_id === 'string' && data.session_id) setSessionId(data.session_id);
      } catch (e) {
        console.error('Saving the manual title failed', e);
        if (e instanceof QuotaError) { openQuotaWall(e, 'thumbnails'); return; }
        alert(`Could not save the title: ${plainError(e, 'the server refused it.')}`);
        return;
      } finally {
        setConfirmingTitle(false);
      }
    }
    if (selectedTitle || (mode === 'manual' && manualTitle)) {
      setStep(2);
    }
  };

  const handleRefine = async () => {
    if (!chatInput.trim() || !sessionId) return;
    setIsRefining(true);

    const userMsg = chatInput.trim();
    setChatInput('');
    setChatHistory(prev => [...prev, { role: 'user', content: userMsg }]);

    try {
      const res = await apiFetch('/api/thumbnail/titles', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...keyHeader
        },
        body: JSON.stringify({ session_id: sessionId, message: userMsg })
      });

      if (!res.ok) throw new Error(errorDetail(await res.text()));
      const data = await res.json();
      setTitles(data.titles || []);
      setThumbnailTexts(data.thumbnail_texts || []);
      setRecommended([]);
      setChatHistory(prev => [...prev, {
        role: 'assistant',
        content: `Here are refined titles based on your feedback. Click one to select it.`
      }]);
      setTimeout(scrollToBottom, 100);
    } catch (e) {
      if (e instanceof QuotaError) openQuotaWall(e, 'thumbnails');
      setChatHistory(prev => [...prev, {
        role: 'assistant',
        content: `Failed to refine: ${e instanceof QuotaError ? 'no minutes left' : plainError(e)}`
      }]);
    } finally {
      setIsRefining(false);
    }
  };

  // --- Step 3: Generate Thumbnails ---
  const handleGenerate = async () => {
    if (needsKey) return alert('Please set your Gemini API key in Settings first.');
    const finalTitle = selectedTitle || manualTitle;
    if (!finalTitle) return alert('Please select or enter a title first.');

    setIsGenerating(true);
    setGeneratedThumbnails([]);

    try {
      const formData = new FormData();
      formData.append('session_id', sessionId || 'manual');
      formData.append('title', finalTitle);
      formData.append('extra_prompt', extraPrompt);
      formData.append('count', thumbnailCount);
      formData.append('burn_text', burnText ? 'true' : 'false');
      if (selectedFrame && !faceImage) formData.append('frame', selectedFrame);
      if (faceImage) formData.append('face', faceImage);
      if (bgImage) formData.append('background', bgImage);

      const res = await apiFetch('/api/thumbnail/generate', {
        method: 'POST',
        headers: keyHeader,
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => null);
        throw new Error(errData?.detail || `Server error ${res.status}`);
      }

      const data = await res.json();
      if (!data.thumbnails || data.thumbnails.length === 0) {
        throw new Error('No thumbnails were generated. Your Gemini API key may not have access to image generation.');
      }
      setGeneratedThumbnails(data.thumbnails);
    } catch (e) {
      if (e instanceof QuotaError) { openQuotaWall(e, 'thumbnails'); return; }
      alert(`Generation failed: ${plainError(e)}`);
    } finally {
      setIsGenerating(false);
    }
  };

  // Frames with a big, sharp face from the uploaded video: one click replaces
  // the face upload nobody makes. Fetched once when the generate step opens.
  // `frames` is deliberately not a dependency: setting it inside the effect
  // would re-run it and the cleanup would discard the response in flight.
  const framesRequestedFor = useRef(null);
  useEffect(() => {
    if (step !== 2 || mode !== 'video' || !sessionId) return;
    if (framesRequestedFor.current === sessionId) return;
    const controller = new AbortController();
    setFrames([]);
    setFramesLoading(true);
    setFramesError('');
    apiJson(`/api/thumbnail/frames/${sessionId}`, { signal: controller.signal })
      .then(data => {
        if (controller.signal.aborted) return;
        framesRequestedFor.current = sessionId;
        setFrames(data.frames || []);
      })
      .catch(error => {
        if (!controller.signal.aborted) setFramesError(error.detail || 'Could not load frames from the video.');
      })
      .finally(() => { if (!controller.signal.aborted) setFramesLoading(false); });
    return () => controller.abort();
  }, [step, mode, sessionId, framesRetry]);

  const handleDownload = async (url) => {
    try {
      const response = await fetch(getApiUrl(url));
      // An expired link answers with an error page: never save it as the image.
      if (!response.ok) throw new Error(`Download failed (${response.status})`);
      const blob = await response.blob();
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = blobUrl;
      a.download = url.split('/').pop() || 'thumbnail.png';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(blobUrl);
    } catch {
      // Fallback: open in new tab if fetch fails
      window.open(getApiUrl(url), '_blank');
    }
  };

  // --- Description Generation ---
  const handleGenerateDescription = async () => {
    if (needsKey) return alert('Please set your Gemini API key in Settings first.');
    const finalTitle = selectedTitle || manualTitle;
    if (!finalTitle) return alert('Please select a title first.');
    if (!sessionId) return alert('No session available.');

    setIsDescribing(true);
    try {
      const res = await apiFetch('/api/thumbnail/describe', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...keyHeader
        },
        body: JSON.stringify({ session_id: sessionId, title: finalTitle })
      });

      if (!res.ok) {
        const err = await res.text();
        throw new Error(err);
      }

      const data = await res.json();
      setDescription(data.description || '');
    } catch (e) {
      alert(`Description generation failed: ${plainError(e)}`);
    } finally {
      setIsDescribing(false);
    }
  };

  // --- Publish to YouTube ---
  const handlePublish = async () => {
    if (publishRequest.current) return;
    if (!managed && (!uploadPostKey || !uploadUserId)) return alert('Please configure your Upload-Post API key and user in Settings first.');
    const finalTitle = selectedTitle || manualTitle;
    if (!finalTitle) return alert('No title selected.');
    if (!selectedThumbnail) return alert('Please select a thumbnail first.');
    if (!description) return alert('Please generate or write a description first.');

    const controller = new AbortController();
    const { signal } = controller;
    let submitted = false;
    let timedOut = false;
    publishRequest.current = controller;
    const deadline = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 12 * 60 * 1000 + 15000);
    setIsPublishing(true);
    setPublishResult(null);
    try {
      const formData = new FormData();
      formData.append('session_id', sessionId);
      formData.append('title', finalTitle);
      formData.append('description', description);
      formData.append('thumbnail_url', selectedThumbnail);
      if (uploadPostKey) formData.append('api_key', uploadPostKey);
      if (uploadUserId) formData.append('user_id', uploadUserId);

      const { publish_id } = await apiJson('/api/thumbnail/publish', {
        method: 'POST',
        body: formData,
        signal,
      });
      submitted = true;
      if (!publish_id) throw new Error(PUBLISH_UNCONFIRMED);
      while (!signal.aborted) {
        await waitForPoll(2000, signal);
        let status;
        try {
          status = await apiJson(`/api/thumbnail/publish/status/${encodeURIComponent(publish_id)}`, { signal });
        } catch (error) {
          if (!signal.aborted && (error instanceof TypeError || error.status === 429 || error.status >= 500)) continue;
          throw error;
        }
        if (status.status !== 'uploading') {
          setPublishResult(status);
          break;
        }
      }
    } catch (e) {
      if (signal.aborted && !timedOut) return;
      if (e instanceof QuotaError) { openQuotaWall(e, 'thumbnail_publish'); return; }
      setPublishResult(submitted || timedOut || e instanceof TypeError
        ? { status: 'unconfirmed', error: PUBLISH_UNCONFIRMED }
        : { status: 'failed', error: e.detail || 'The upload could not be started.' });
    } finally {
      clearTimeout(deadline);
      if (publishRequest.current === controller) {
        publishRequest.current = null;
        if (!signal.aborted || timedOut) setIsPublishing(false);
      }
    }
  };

  const handleReset = () => {
    publishRequest.current?.abort();
    publishRequest.current = null;
    setStep(0);
    setMode(null);
    setVideoFile(null);
    setSessionId(null);
    setTitles([]);
    setSelectedTitle('');
    setManualTitle('');
    setChatInput('');
    setChatHistory([]);
    setFaceImage(null);
    setFrames(null);
    setFramesError('');
    framesRequestedFor.current = null;
    setSelectedFrame(null);
    setThumbnailTexts([]);
    setBgImage(null);
    setExtraPrompt('');
    setGeneratedThumbnails([]);
    setDescription('');
    setIsDescribing(false);
    setSelectedThumbnail(null);
    setIsPublishing(false);
    setPublishResult(null);
    setPreprocessSessionId(null);
    setIsPreprocessing(false);
    setRecommended([]);
  };

  return (
    <div className="h-full overflow-y-auto custom-scrollbar p-4 sm:p-6 md:p-8 animate-fade">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="flex items-end justify-between mb-2">
          <div>
            <p className="eyebrow mb-2">06 · YOUTUBE STUDIO</p>
            <h1 className="font-display lowercase text-2xl text-ink flex items-center gap-3">
              <span className="w-10 h-10 rounded-card bg-paper3 flex items-center justify-center">
                <Image size={18} className="text-brass" />
              </span>
              YouTube Studio
            </h1>
          </div>
          {step > 0 && (
            <button onClick={handleReset} className="text-xs lowercase text-muted hover:text-ink transition-colors flex items-center gap-1">
              <Plus size={12} /> New Project
            </button>
          )}
        </div>
        <p className="text-sm lowercase text-muted mb-6">Generate viral titles, AI thumbnails, descriptions and publish directly to YouTube</p>

        <div className="mb-8">
          <StepIndicator steps={STEPS} current={step} />
        </div>

        {/* Gemini API Key Warning (self-host BYOK only; managed uses server key) */}
        {needsKey && (
          <div className="mb-6 p-5 bg-warn/10 rounded-card flex items-start gap-3">
            <AlertCircle size={18} className="text-warn shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-medium text-warn lowercase">Gemini API Key Required</p>
              <p className="text-xs text-muted mt-1">YouTube Studio requires a Google Gemini API key to function. Please configure it in the <strong>Settings</strong> tab before using this feature. Gemini's free tier includes 1,500 requests per day.</p>
            </div>
          </div>
        )}

        {/* ===== STEP 0: Input Mode Selection ===== */}
        {step === 0 && (
          <div className={`grid md:grid-cols-2 gap-6 ${needsKey ? 'opacity-50 pointer-events-none select-none' : ''}`}>
            {/* Mode A: Video Analysis */}
            <div className="card card-hover p-6 space-y-4">
              <div className="flex items-center gap-3 mb-2">
                <div className="w-8 h-8 rounded-input bg-paper3 flex items-center justify-center">
                  <Video size={16} className="text-brass" />
                </div>
                <div>
                  <p className="eyebrow">A · ANALYZE VIDEO</p>
                  <p className="text-xs text-muted mt-0.5">AI suggests viral titles from your content</p>
                </div>
              </div>

              <DragDropZone
                label="Upload video file"
                accept="video/*"
                onFile={(f) => { setVideoFile(f); setMode('video'); handlePreUpload(f); }}
                file={videoFile}
                onClear={() => { setVideoFile(null); cancelPreUpload(); }}
                icon={Video}
              />

              {isPreprocessing && (
                <div className="flex items-center gap-2 text-xs lowercase text-muted bg-paper3 rounded-input px-3 py-2">
                  <Loader2 size={12} className="animate-spin text-brass" />
                  Pre-processing video (Whisper transcription starting)...
                </div>
              )}
              {preprocessSessionId && !isPreprocessing && (
                <div className="flex items-center gap-2 text-xs lowercase text-ok bg-ok/10 rounded-input px-3 py-2">
                  <Check size={12} />
                  Video uploaded — transcription running in background
                </div>
              )}

              <button
                onClick={handleAnalyze}
                disabled={isAnalyzing || !videoFile}
                className="w-full btn-primary"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    Analyzing video...
                  </>
                ) : (
                  <>
                    <Sparkles size={16} className="hidden sm:block" />
                    <span className="whitespace-nowrap">Analyze & Get Titles</span>
                  </>
                )}
              </button>
            </div>

            {/* Mode B: Manual Title */}
            <div className="card card-hover p-6 space-y-4 flex flex-col">
              <div className="flex items-center gap-3 mb-2">
                <div className="w-8 h-8 rounded-input bg-paper3 flex items-center justify-center">
                  <Type size={16} className="text-brass" />
                </div>
                <div>
                  <p className="eyebrow">B · WRITE YOUR OWN</p>
                  <p className="text-xs text-muted mt-0.5">Skip analysis, enter your title directly</p>
                </div>
              </div>

              <div className="flex-1 flex flex-col justify-center">
                <input
                  type="text"
                  value={manualTitle}
                  onChange={(e) => setManualTitle(e.target.value)}
                  placeholder="Enter your YouTube title..."
                  className="input-field text-sm mb-4"
                  maxLength={70}
                />
                <p className="readout mb-4">{manualTitle.length} / 70</p>
              </div>

              <button
                onClick={handleManualMode}
                disabled={!manualTitle.trim()}
                className="w-full btn-ghost disabled:opacity-45 disabled:cursor-not-allowed"
              >
                <ArrowRight size={16} />
                Use This Title
              </button>
            </div>
          </div>
        )}

        {/* ===== STEP 1: Title Selection ===== */}
        {step === 1 && (
          <div className="grid md:grid-cols-5 gap-6">
            {/* Left: Chat / Controls */}
            <div className="md:col-span-2 flex flex-col gap-4">
              {mode === 'manual' ? (
                <div className="card p-6 space-y-4">
                  <p className="eyebrow">YOUR TITLE</p>
                  <input
                    type="text"
                    value={manualTitle}
                    onChange={(e) => setManualTitle(e.target.value)}
                    className="input-field text-sm"
                    maxLength={70}
                  />
                  <p className="readout">{manualTitle.length} / 70</p>
                  <button
                    onClick={handleConfirmTitle}
                    disabled={!manualTitle.trim() || confirmingTitle}
                    className="w-full btn-primary"
                  >
                    <ArrowRight size={16} />
                    Continue to Thumbnails
                  </button>
                </div>
              ) : (
                <div className="card p-4 flex flex-col h-[500px]">
                  <div className="flex items-center gap-2 mb-3 pb-3 border-b border-rule">
                    <MessageSquare size={14} className="text-brass" />
                    <span className="eyebrow">TITLE REFINEMENT CHAT</span>
                  </div>

                  {/* Chat messages */}
                  <div className="flex-1 overflow-y-auto space-y-3 custom-scrollbar mb-3">
                    {chatHistory.map((msg, i) => (
                      <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                        <div className={`max-w-[90%] px-3 py-2 rounded-card text-xs ${msg.role === 'user'
                          ? 'bg-paper3 text-ink2'
                          : 'border border-rule text-ink2'
                          }`}>
                          {msg.content}
                        </div>
                      </div>
                    ))}
                    <div ref={chatEndRef} />
                  </div>

                  {/* Chat input */}
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={chatInput}
                      onChange={(e) => setChatInput(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && handleRefine()}
                      placeholder="Make them more clickbait..."
                      className="input-field text-xs flex-1"
                      disabled={isRefining}
                    />
                    <button
                      onClick={handleRefine}
                      aria-label="Send the refinement request"
                      disabled={isRefining || !chatInput.trim()}
                      className="btn-quiet px-3 disabled:opacity-45 disabled:cursor-not-allowed"
                    >
                      {isRefining ? <Loader2 size={14} className="animate-spin text-brass" /> : <Send size={14} />}
                    </button>
                  </div>
                </div>
              )}

              {mode !== 'manual' && selectedTitle && (
                <button
                  onClick={handleConfirmTitle}
                  className="w-full btn-primary"
                >
                  <ArrowRight size={16} />
                  Use Selected Title
                </button>
              )}
            </div>

            {/* Right: Title Cards */}
            <div className="md:col-span-3 space-y-3">
              {selectedTitle && (
                <div className="p-3 bg-ok/10 rounded-card flex items-center gap-2 text-sm">
                  <Check size={14} className="text-ok shrink-0" />
                  <span className="text-ok font-medium truncate">Selected: {selectedTitle}</span>
                </div>
              )}

              {titles.length > 0 && (
                <div className="space-y-2">
                  {titles.map((title, i) => {
                    const rec = recommended.find(r => r.index === i);
                    const recRank = recommended.findIndex(r => r.index === i);
                    return (
                      <button
                        key={i}
                        onClick={() => handleSelectTitle(title)}
                        className={`w-full text-left p-4 rounded-card border transition-colors duration-200 text-sm ${selectedTitle === title
                          ? 'bg-paper3 border-brass text-ink'
                          : 'border-rule text-ink2 hover:bg-paper3 hover:border-rule2'
                          }`}
                      >
                        <div className="flex items-start gap-3">
                          <span className={`w-6 h-6 rounded-full border flex items-center justify-center font-mono text-micro shrink-0 mt-0.5 ${selectedTitle === title ? 'bg-brass border-brass text-brassink' :
                            rec ? 'border-rule2 text-brass' :
                              'border-rule text-muted'
                            }`}>
                            {selectedTitle === title ? <Check size={10} /> : rec ? '★' : i + 1}
                          </span>
                          <div className="flex-1 min-w-0">
                            <div className="flex items-center gap-2 flex-wrap">
                              <span className="leading-relaxed">{title}</span>
                              {rec && (
                                <span className="badge-brass shrink-0">
                                  {recRank === 0 ? 'TOP PICK' : '2ND PICK'}
                                </span>
                              )}
                            </div>
                            {rec && (
                              <p className="text-xs text-muted mt-1.5 leading-relaxed">{rec.reason}</p>
                            )}
                            {thumbnailTexts[i] && (
                              <p className="readout mt-1.5">thumbnail: {thumbnailTexts[i]}</p>
                            )}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}

              {isRefining && (
                <div className="flex items-center justify-center py-8 text-muted">
                  <Loader2 size={18} className="animate-spin mr-2 text-brass" />
                  <span className="text-sm lowercase">Refining titles...</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ===== STEP 2: Thumbnail Generation ===== */}
        {step === 2 && (
          <div className="grid md:grid-cols-5 gap-6">
            {/* Left: Controls */}
            <div className="md:col-span-2 space-y-4">
              <div className="card p-6 space-y-4">
                <p className="eyebrow mb-1">TITLE</p>
                <div className="p-3 bg-paper3 border border-rule rounded-input text-sm text-ink">
                  {selectedTitle || manualTitle}
                </div>

                <button
                  onClick={() => setStep(1)}
                  className="text-xs lowercase text-muted hover:text-ink transition-colors flex items-center gap-1"
                >
                  <ArrowLeft size={12} /> Change title
                </button>
              </div>

              {mode === 'video' && frames !== null && (
                <div className="card p-6 space-y-3">
                  <p className="eyebrow">YOUR FACE FROM THE VIDEO</p>
                  {framesError ? (
                    <div role="alert" className="space-y-2">
                      <p className="text-xs text-danger">{framesError}</p>
                      <button className="btn-quiet text-xs" onClick={() => setFramesRetry(value => value + 1)}>Retry frames</button>
                    </div>
                  ) : frames.length === 0 ? (
                    <p className="text-xs text-muted lowercase">{framesLoading ? 'Looking for sharp frames with a face...' : 'No usable face found in the video.'}</p>
                  ) : (
                    <>
                      <div className="grid grid-cols-3 gap-2">
                        {frames.map((f) => (
                          <button
                            key={f.url}
                            type="button"
                            onClick={() => setSelectedFrame(selectedFrame === f.url ? null : f.url)}
                            className={`relative rounded-input overflow-hidden border-2 transition-colors ${selectedFrame === f.url ? 'border-brass' : 'border-transparent hover:border-rule2'}`}
                          >
                            <img src={getApiUrl(f.url)} alt="" className="w-full aspect-video object-cover" />
                            <span className="absolute bottom-1 right-1 readout bg-black/60 text-white px-1 rounded">
                              {Math.floor(f.time / 60)}:{String(Math.floor(f.time % 60)).padStart(2, '0')}
                            </span>
                          </button>
                        ))}
                      </div>
                      <p className="text-xs text-muted lowercase">
                        {selectedFrame ? 'This frame is the person reference (a photo upload below overrides it).' : 'Pick a frame so the thumbnail shows you, not a stranger.'}
                      </p>
                    </>
                  )}
                </div>
              )}

              <div className="card p-6 space-y-4">
                <p className="eyebrow">FACE IMAGE · OPTIONAL</p>
                <DragDropZone
                  label="Upload face / person photo"
                  accept="image/*"
                  onFile={setFaceImage}
                  file={faceImage}
                  onClear={() => setFaceImage(null)}
                  icon={Upload}
                />
              </div>

              <div className="card p-6 space-y-4">
                <p className="eyebrow">BACKGROUND · OPTIONAL</p>
                <DragDropZone
                  label="Upload background image"
                  accept="image/*"
                  onFile={setBgImage}
                  file={bgImage}
                  onClear={() => setBgImage(null)}
                  icon={Image}
                />
              </div>

              <div className="card p-6 space-y-4">
                <p className="eyebrow">INSTRUCTIONS · OPTIONAL</p>
                <textarea
                  value={extraPrompt}
                  onChange={(e) => setExtraPrompt(e.target.value)}
                  placeholder="e.g. Use red and black colors, dramatic lighting, include money emojis..."
                  className="input-field text-sm resize-none h-20"
                />
              </div>

              <div className="card p-6 space-y-4">
                <p className="eyebrow">TEXT ON THUMBNAIL</p>
                <SegmentedControl
                  options={[{ value: true, label: 'Crisp' }, { value: false, label: 'AI painted' }]}
                  value={burnText}
                  onChange={setBurnText}
                  size="sm"
                />
                <p className="text-xs text-muted lowercase">
                  {burnText ? 'Text is set in a bold font after the image is painted: always spelled right.' : 'The image model paints the text itself: more integrated, sometimes misspelled.'}
                </p>
              </div>

              <div className="card p-6 space-y-4">
                <p className="eyebrow">COUNT</p>
                <SegmentedControl
                  options={[1, 2, 3, 4].map(n => ({ value: n, label: String(n) }))}
                  value={thumbnailCount}
                  onChange={setThumbnailCount}
                  size="sm"
                />
              </div>

              <button
                onClick={handleGenerate}
                disabled={isGenerating}
                className="w-full btn-primary"
              >
                {isGenerating ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    Generating thumbnails...
                  </>
                ) : (
                  <>
                    <Sparkles size={16} />
                    Generate Thumbnails
                  </>
                )}
              </button>

            </div>

            {/* Right: Generated Thumbnails */}
            <div className="md:col-span-3">
              {generatedThumbnails.length > 0 ? (
                <div className="space-y-4">
                  <p className="text-sm lowercase text-muted">Generated Thumbnails — click to select for publishing</p>
                  <div className="grid gap-4">
                    {generatedThumbnails.map((thumb, i) => {
                      const url = thumb.url;
                      return (
                      <div
                        key={url}
                        onClick={() => setSelectedThumbnail(url)}
                        className={`glass-panel overflow-hidden group relative cursor-pointer transition-colors duration-200 ${selectedThumbnail === url ? 'border-2 border-brass' : ''
                          }`}
                      >
                        <img
                          src={getApiUrl(url)}
                          alt={`Thumbnail ${i + 1}`}
                          className="w-full aspect-video object-cover"
                        />
                        <div className="absolute inset-0 bg-black/0 group-hover:bg-black/40 transition-all flex items-center justify-center gap-3 opacity-0 group-hover:opacity-100">
                          <button
                            onClick={(e) => { e.stopPropagation(); handleDownload(url); }}
                            className="btn-quiet"
                          >
                            <Download size={14} />
                            Download
                          </button>
                        </div>
                        <div className="p-3 flex items-center justify-between gap-3">
                          <div className="min-w-0">
                            <span className="text-xs lowercase text-muted flex items-center gap-2">
                              Thumbnail {i + 1}{thumb.text ? ` · "${thumb.text}"` : ''}
                              {selectedThumbnail === url && (
                                <span className="text-brass flex items-center gap-1"><Check size={10} /> Selected</span>
                              )}
                            </span>
                            {thumb.why && <p className="text-xs text-muted mt-1 truncate">{thumb.why}</p>}
                            {thumb.fallback && <p className="text-xs text-warn mt-1">Gemini refused to draw this person (public figures are blocked), so it was rendered without them.</p>}
                          </div>
                          <button
                            onClick={(e) => { e.stopPropagation(); handleDownload(url); }}
                            className="text-xs lowercase text-muted hover:text-ink transition-colors flex items-center gap-1 shrink-0"
                          >
                            <Download size={12} /> Save
                          </button>
                        </div>
                      </div>
                      );
                    })}
                  </div>

                  {/* How it reads in the feed on a phone, where the click is decided */}
                  <div className="card p-4 space-y-3">
                    <p className="eyebrow">PHONE PREVIEW</p>
                    <div className="space-y-3">
                      {generatedThumbnails.map((thumb) => (
                        <div key={thumb.url} className="flex gap-3 items-start">
                          <img src={getApiUrl(thumb.url)} alt="" className="w-[168px] h-[94px] object-cover rounded-input shrink-0" />
                          <div className="min-w-0">
                            <p className="text-sm text-ink leading-snug line-clamp-2">{selectedTitle || manualTitle}</p>
                            <p className="text-xs text-muted mt-1">Your channel · 1.2K views · 2 hours ago</p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Regenerate */}
                  <button
                    onClick={handleGenerate}
                    disabled={isGenerating}
                    className="w-full btn-ghost"
                  >
                    {isGenerating ? (
                      <>
                        <Loader2 size={14} className="animate-spin text-brass" />
                        Regenerating...
                      </>
                    ) : (
                      <>
                        <Sparkles size={14} />
                        Regenerate
                      </>
                    )}
                  </button>

                  {/* Proceed to Description */}
                  {selectedThumbnail && (
                    <button
                      onClick={() => setStep(3)}
                      className="w-full btn-primary"
                    >
                      <ArrowRight size={16} />
                      Next: Description
                    </button>
                  )}
                </div>
              ) : isGenerating ? (
                <div className="h-full flex flex-col items-center justify-center text-muted space-y-4 min-h-[400px]">
                  <div className="w-16 h-16 rounded-full border-2 border-rule2 border-t-brass animate-spin" />
                  <div className="text-center">
                    <p className="text-sm lowercase font-medium text-ink2">Generating thumbnails...</p>
                    <p className="text-xs lowercase text-muted mt-1">This may take a minute per thumbnail</p>
                  </div>
                </div>
              ) : (
                <div className="h-full flex flex-col items-center justify-center text-muted space-y-4 min-h-[400px]">
                  <div className="w-20 h-20 rounded-card bg-paper3 border border-rule flex items-center justify-center">
                    <Image size={28} className="text-muted" />
                  </div>
                  <div className="text-center">
                    <p className="text-sm lowercase text-ink2">Your thumbnails will appear here</p>
                    <p className="text-xs lowercase text-muted mt-1">Configure options and click Generate</p>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ===== STEP 3: YouTube Description ===== */}
        {step === 3 && (
          <div className="grid md:grid-cols-5 gap-6">
            {/* Left: Context & Controls */}
            <div className="md:col-span-2 space-y-4">
              <button
                onClick={() => setStep(2)}
                className="text-xs lowercase text-muted hover:text-ink transition-colors flex items-center gap-1 mb-2"
              >
                <ArrowLeft size={12} /> Back to Generate
              </button>

              {/* Selected Thumbnail Preview */}
              {selectedThumbnail && (
                <div className="glass-panel overflow-hidden">
                  <img
                    src={getApiUrl(selectedThumbnail)}
                    alt="Selected thumbnail"
                    className="w-full aspect-video object-cover"
                  />
                  <div className="p-3">
                    <span className="text-xs lowercase text-brass flex items-center gap-1"><Check size={10} /> Selected Thumbnail</span>
                  </div>
                </div>
              )}

              {/* Title */}
              <div className="glass-panel p-6 space-y-3">
                <p className="eyebrow">TITLE</p>
                <div className="p-3 bg-paper3 border border-rule rounded-input text-sm text-ink">
                  {selectedTitle || manualTitle}
                </div>
              </div>

              {/* Generate Description Button */}
              {mode === 'video' && (
                <div className="glass-panel p-6 space-y-4">
                  <div className="flex items-center justify-between">
                    <p className="eyebrow flex items-center gap-2">
                      <Sparkles size={14} className="text-brass" />
                      AI DESCRIPTION
                    </p>
                    <span className="readout">WITH CHAPTERS</span>
                  </div>
                  <p className="text-xs text-muted">
                    Generate a YouTube description with chapter timestamps from your video transcript.
                  </p>
                  <button
                    onClick={handleGenerateDescription}
                    disabled={isDescribing}
                    className="w-full btn-ghost"
                  >
                    {isDescribing ? (
                      <>
                        <Loader2 size={14} className="animate-spin text-brass" />
                        Generating description...
                      </>
                    ) : (
                      <>
                        <FileText size={14} />
                        {description ? 'Regenerate Description' : 'Generate Description'}
                      </>
                    )}
                  </button>
                </div>
              )}

              {/* Next: Publish */}
              {description && (
                <button
                  onClick={() => setStep(4)}
                  className="w-full btn-primary"
                >
                  <ArrowRight size={16} />
                  Next: Publish
                </button>
              )}
            </div>

            {/* Right: Editable Description */}
            <div className="md:col-span-3 space-y-4">
              <div className="glass-panel p-6 space-y-4 h-full flex flex-col">
                <div className="flex items-center justify-between">
                  <p className="eyebrow flex items-center gap-2">
                    <FileText size={14} className="text-muted" />
                    YOUTUBE DESCRIPTION
                  </p>
                  <span className="readout">{description.length} / 5000</span>
                </div>

                <textarea
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder={mode === 'video'
                    ? "Click 'Generate Description' to auto-generate with chapters, or write your own..."
                    : "Write your YouTube video description here..."
                  }
                  className="input-field text-sm resize-none flex-1 min-h-[500px] font-mono custom-scrollbar"
                  maxLength={5000}
                />

                {!description && (
                  <p className="text-xs text-muted">
                    {mode === 'video'
                      ? "AI will generate a compelling description with chapter timestamps from your video's Whisper transcript."
                      : "Write a description for your YouTube video. You can proceed to publish once you have a description."}
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ===== STEP 4: Publish to YouTube ===== */}
        {step === 4 && (
          <div className="grid md:grid-cols-5 gap-6">
            {/* Left: Summary & Publish */}
            <div className="md:col-span-2 space-y-4">
              <button
                onClick={() => setStep(3)}
                className="text-xs lowercase text-muted hover:text-ink transition-colors flex items-center gap-1 mb-2"
              >
                <ArrowLeft size={12} /> Back to Description
              </button>

              {/* Selected Thumbnail Preview */}
              {selectedThumbnail && (
                <div className="glass-panel overflow-hidden">
                  <img
                    src={getApiUrl(selectedThumbnail)}
                    alt="Selected thumbnail"
                    className="w-full aspect-video object-cover"
                  />
                  <div className="p-3">
                    <span className="text-xs lowercase text-brass flex items-center gap-1"><Check size={10} /> Selected Thumbnail</span>
                  </div>
                </div>
              )}

              {/* Editable Title */}
              <div className="glass-panel p-6 space-y-3">
                <p className="eyebrow">TITLE</p>
                <input
                  type="text"
                  value={selectedTitle || manualTitle}
                  onChange={(e) => selectedTitle ? setSelectedTitle(e.target.value) : setManualTitle(e.target.value)}
                  className="input-field text-sm"
                  maxLength={100}
                />
              </div>

              {/* Publish Button */}
              {(!managed && (!uploadPostKey || !uploadUserId)) ? (
                <div className="glass-panel p-6 space-y-3">
                  <div className="flex items-center gap-2 text-warn">
                    <AlertCircle size={16} />
                    <span className="text-sm font-medium lowercase">Upload-Post Not Configured</span>
                  </div>
                  <p className="text-xs text-muted">
                    To publish directly to YouTube, configure your Upload-Post API key and connect a profile in Settings.
                  </p>
                  {onSettings && <button
                    onClick={onSettings}
                    className="text-xs lowercase text-brass hover:underline flex items-center gap-1"
                  >
                    <Settings size={12} /> Go to Settings
                  </button>}
                </div>
              ) : (
                <button
                  onClick={handlePublish}
                  disabled={isPublishing}
                  className="w-full btn-primary"
                >
                  {isPublishing ? (
                    <>
                      <Loader2 size={16} className="animate-spin" />
                      Publishing to YouTube...
                    </>
                  ) : (
                    <>
                      <Youtube size={16} />
                      Publish to YouTube
                    </>
                  )}
                </button>
              )}

              {/* Polling status */}
              {isPublishing && (
                <div className="readout flex items-center gap-2">
                  <Loader2 size={12} className="animate-spin text-brass" />
                  Waiting for the upload provider
                </div>
              )}

              {/* Publish Result */}
              {publishResult && (
                <div className="glass-panel p-4">
                  {publishResult.status === 'done' ? (
                    <div className="space-y-2">
                      <p className="text-sm font-medium text-ink">Submitted for publishing to YouTube</p>
                      {onCreateClips && sessionId && (
                        <button
                          onClick={() => onCreateClips(sessionId)}
                          className="btn-primary px-4 py-2 text-xs mt-1"
                          title="Send this video and its transcript to the clip generator"
                        >
                          <Video size={14} />
                          create clips from this video
                        </button>
                      )}
                    </div>
                  ) : (
                    <div role="alert" className="space-y-2">
                      <p className="text-sm font-medium text-danger">{publishResult.status === 'failed' ? 'Publish failed' : 'Publish status unconfirmed'}</p>
                      <p className="text-xs text-muted">{publishResult.error || PUBLISH_UNCONFIRMED}</p>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Right: Description Preview (read-only feel, still editable) */}
            <div className="md:col-span-3 space-y-4">
              <div className="glass-panel p-6 space-y-4 h-full flex flex-col">
                <div className="flex items-center justify-between">
                  <p className="eyebrow flex items-center gap-2">
                    <FileText size={14} className="text-muted" />
                    YOUTUBE DESCRIPTION
                  </p>
                  <button
                    onClick={() => setStep(3)}
                    className="text-xs lowercase text-muted hover:text-ink flex items-center gap-1 transition-colors"
                  >
                    <ArrowLeft size={10} /> Edit
                  </button>
                </div>

                <textarea
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  className="input-field text-sm resize-none flex-1 min-h-[500px] font-mono custom-scrollbar"
                  maxLength={5000}
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
