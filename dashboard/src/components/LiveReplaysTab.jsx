import { useEffect, useState } from 'react';
import { Copy, Download, Film, Loader2 } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import { describeChatReplay, describeGameplayReplay } from '../lib/highlightPoints';
import { waitForPoll } from '../lib/jobPoll';
import ObsChatMarkers from './ObsChatMarkers';
import ObsGameplayMarkers from './ObsGameplayMarkers';
import ObsVoiceMarker from './ObsVoiceMarker';
import { plainError } from '../lib/errors';

export default function LiveReplaysTab({ onOpenReplay }) {
    const [inbox, setInbox] = useState(null);
    const [connectionError, setConnectionError] = useState('');
    const [openError, setOpenError] = useState('');
    const [opening, setOpening] = useState(null);
    const [copied, setCopied] = useState(false);
    const [dismissing, setDismissing] = useState(false);
    const [lastDismissed, setLastDismissed] = useState(null);

    useEffect(() => {
        const controller = new AbortController();
        const { signal } = controller;
        async function poll() {
            while (!signal.aborted) {
                try {
                    const data = await apiJson('/api/local/obs-replays', { signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]) });
                    if (signal.aborted) return;
                    setInbox(data);
                    setConnectionError('');
                } catch (error) {
                    if (signal.aborted) return;
                    setConnectionError(error.detail || 'Reconnecting to the replay folder…');
                }
                try { await waitForPoll(document.hidden ? 15000 : 2000, signal); } catch { return; }
            }
        }
        void poll();
        return () => controller.abort();
    }, []);

    async function open(id) {
        setOpening(id);
        setOpenError('');
        try {
            await onOpenReplay(id);
        } catch (error) {
            setOpenError(plainError(error, 'Could not open this replay.'));
        } finally {
            setOpening(null);
        }
    }

    async function setDismissal(replay, dismissed) {
        setOpenError('');
        setDismissing(true);
        try {
            await apiJson(`/api/local/obs-replays/${replay.job_id}/dismissal`, {
                method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dismissed }),
            });
            setLastDismissed(dismissed ? replay : null);
            setInbox(current => {
                const others = current.replays.filter(item => item.job_id !== replay.job_id);
                return { ...current, replays: dismissed ? others : [...others, replay].sort((a, b) => b.marked_at - a.marked_at) };
            });
        } catch (error) {
            setOpenError(error.detail || 'Could not update this replay.');
        } finally {
            setDismissing(false);
        }
    }

    const replays = (inbox?.replays || []).filter(replay => replay.job_id !== lastDismissed?.job_id);
    return (
        <section className="h-full overflow-y-auto custom-scrollbar p-4 sm:p-8">
            <div className="mx-auto max-w-3xl space-y-5">
                <h1 className="font-display text-3xl text-ink">Live Replays</h1>
                <details className="card p-4 sm:p-5" open={!replays.length}>
                    <summary className="cursor-pointer text-sm font-medium text-ink">Connect OBS Studio</summary>
                    <ol className="mt-3 space-y-3 pl-5 text-sm text-muted list-decimal">
                        <li>
                            In OBS 29 or later, set the recording path to this folder and enable Replay Buffer. Set its length to about 35 seconds for the default 20 seconds before and 5 seconds after the marker.
                            {inbox?.directory && (
                                <div className="mt-2 flex flex-wrap items-center gap-2 rounded-input bg-paper3 p-2 text-ink2">
                                    <code className="min-w-0 flex-1 break-all text-xs select-all">{inbox.directory}</code>
                                    <button type="button" className="btn-quiet shrink-0" onClick={async () => {
                                        try { await navigator.clipboard.writeText(inbox.directory); setCopied(true); }
                                        catch { setCopied(false); }
                                    }}><Copy size={14} aria-hidden="true" /> {copied ? 'Copied' : 'Copy path'}</button>
                                </div>
                            )}
                        </li>
                        <li>Download the script and load it in OBS under <strong>Tools → Scripts</strong>. Replace the previous copy if you already use the OpenShorts hotkey.</li>
                        <li>Bind <strong>OpenShorts: Mark replay</strong> under <strong>Settings → Hotkeys</strong>. Start Replay Buffer, then press the hotkey when a moment happens.</li>
                    </ol>
                    <a className="btn-quiet inline-flex mt-4" href={getApiUrl('/api/local/obs-replays/script')} download>
                        <Download size={14} aria-hidden="true" /> Download OBS script
                    </a>
                </details>
                <ObsVoiceMarker voice={inbox?.voice} />
                <ObsChatMarkers config={inbox?.chat} />
                <ObsGameplayMarkers config={inbox?.gameplay} />
                {connectionError && <p className="text-sm text-danger" role="status">{connectionError}</p>}
                {openError && <p className="text-sm text-danger" role="alert">{openError}</p>}
                {lastDismissed && (
                    <div className="flex items-center gap-3 text-sm text-muted">
                        <span role="status">{lastDismissed.gameplay ? 'Gameplay' : 'Chat'} replay dismissed.</span>
                        <button type="button" className="btn-quiet" disabled={dismissing}
                            onClick={() => setDismissal(lastDismissed, false)}>Undo</button>
                    </div>
                )}
                <section className="card divide-y divide-rule" aria-label="Saved replays">
                    {!replays.length && <p className="p-4 text-sm text-muted">{inbox ? 'Waiting for a marked OBS replay.' : 'Checking the replay folder…'}</p>}
                    {replays.map((replay) => (
                        <div key={replay.job_id} className="flex flex-wrap items-center gap-3 p-4 sm:flex-nowrap">
                            <Film size={18} className="text-brass shrink-0" aria-hidden="true" />
                            <div className="min-w-0 flex-1">
                                <h2 className="text-sm font-medium text-ink break-words">{replay.title}</h2>
                                <time className="text-xs text-muted" dateTime={new Date(replay.marked_at * 1000).toISOString()}>
                                    {new Date(replay.marked_at * 1000).toLocaleString()}
                                </time>
                                {replay.trigger === 'voice' && <span className="ml-2 text-xs text-muted">· Voice marker</span>}
                                {replay.chat && <p className="mt-1 text-xs text-muted">Twitch chat · {describeChatReplay(replay.chat)}</p>}
                                {replay.gameplay && <p className="mt-1 text-xs text-muted">GTA VI · {describeGameplayReplay(replay.gameplay)}</p>}
                            </div>
                            {(replay.chat || replay.gameplay) && !replay.opened && (
                                <button type="button" className="btn-quiet" disabled={dismissing || !!opening}
                                    aria-label={`Dismiss ${replay.title}`} onClick={() => setDismissal(replay, true)}>Dismiss</button>
                            )}
                            <button type="button" className="btn-primary" disabled={!!opening} onClick={() => open(replay.job_id)}>
                                {opening === replay.job_id ? <><Loader2 size={14} className="animate-spin" /> Opening…</>
                                    : replay.opened ? 'Open replay' : 'Review replay'}
                            </button>
                        </div>
                    ))}
                </section>
            </div>
        </section>
    );
}
