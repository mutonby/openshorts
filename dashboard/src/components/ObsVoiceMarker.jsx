import { useEffect, useRef, useState } from 'react';
import { Mic, MicOff } from 'lucide-react';
import { getApiUrl } from '../config';

const MESSAGES = {
    sent: 'Command heard. Sending the mark to OBS…',
    saving: 'OBS is saving the replay…',
    saved: 'Voice replay saved.',
    busy: 'OBS is already saving a replay.',
    failed: 'OBS could not save that replay. Say the command again to retry.',
};

function release(capture) {
    if (!capture) return;
    capture.stream?.getTracks().forEach(track => track.stop());
    capture.node?.disconnect();
    if (capture.context?.state !== 'closed') void capture.context?.close().catch(() => {});
    if (capture.socket && capture.socket.readyState < WebSocket.CLOSING) capture.socket.close();
}

export default function ObsVoiceMarker({ voice }) {
    const session = useRef(null);
    const [mode, setMode] = useState('idle');
    const [message, setMessage] = useState('');
    const [error, setError] = useState('');
    const phrase = voice?.phrase?.replace(/^open shorts /, 'OpenShorts, ');

    useEffect(() => () => {
        const capture = session.current;
        session.current = null;
        release(capture);
    }, []);

    function stop(reason = '') {
        const capture = session.current;
        session.current = null;
        release(capture);
        setMode('idle');
        setMessage('');
        setError(reason);
    }

    async function start() {
        if (!voice?.available || session.current) return;
        const capture = {};
        session.current = capture;
        setMode('starting');
        setError('');
        setMessage('Connecting the microphone and OBS…');
        try {
            if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
                throw new Error('Open Live Replays in a browser with microphone access on localhost or HTTPS.');
            }
            capture.context = new AudioContext();
            await capture.context.resume();
            const stream = await navigator.mediaDevices.getUserMedia({ audio: {
                channelCount: 1, echoCancellation: true, noiseSuppression: true,
            } });
            if (session.current !== capture) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            capture.stream = stream;
            await capture.context.audioWorklet.addModule('/obs-voice-worklet.js');
            if (session.current !== capture) return;

            const source = capture.context.createMediaStreamSource(stream);
            const node = new AudioWorkletNode(capture.context, 'openshorts-voice-capture', {
                channelCount: 1, channelCountMode: 'explicit', outputChannelCount: [1],
            });
            capture.node = node;
            const url = new URL(getApiUrl('/api/local/obs-replays/voice'), window.location.href);
            url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
            const socket = new WebSocket(url);
            capture.socket = socket;
            node.port.onmessage = ({ data }) => {
                if (session.current !== capture || socket.readyState !== WebSocket.OPEN) return;
                if (socket.bufferedAmount > 32000) {
                    stop('Microphone audio is backing up. Reconnect voice markers to keep them in sync.');
                    return;
                }
                socket.send(data);
            };
            socket.onmessage = event => {
                if (session.current !== capture) return;
                const data = JSON.parse(event.data);
                if (data.type === 'error') {
                    stop(data.detail);
                } else if (data.type === 'ready') {
                    source.connect(node).connect(capture.context.destination);
                    setMode('listening');
                    setMessage(`Listening for “${phrase}”`);
                } else if (data.type === 'marker') {
                    setMessage(MESSAGES[data.state] || '');
                }
            };
            socket.onclose = () => {
                if (session.current === capture) stop('Voice markers disconnected. Reconnect to start listening again.');
            };
            stream.getAudioTracks().forEach(track => track.addEventListener('ended', () => {
                if (session.current === capture) stop('Microphone access ended. Reconnect to start listening again.');
            }));
        } catch (failure) {
            if (session.current === capture) {
                stop(failure.name === 'NotAllowedError' ? 'Allow microphone access to use voice markers.' : failure.message);
            }
        }
    }

    if (!voice) return null;
    return (
        <section className="card p-4 flex flex-wrap items-center gap-3" aria-label="OBS voice markers">
            <div className="min-w-0 flex-1">
                <h2 className="text-sm font-medium text-ink">Voice markers</h2>
                <p className="mt-1 text-sm text-muted" role="status">
                    {message || (voice.available ? `Say “${phrase}” to mark a replay. Audio is processed locally.` : 'The local voice model is unavailable.')}
                </p>
                {error && <p className="mt-1 text-sm text-danger" role="alert">{error}</p>}
            </div>
            {mode === 'idle' ? (
                <button type="button" className="btn-primary" disabled={!voice.available} onClick={start}>
                    <Mic size={16} aria-hidden="true" /> Start voice markers
                </button>
            ) : (
                <button type="button" className="btn-quiet" onClick={() => stop()}>
                    <MicOff size={16} aria-hidden="true" /> Stop voice markers
                </button>
            )}
        </section>
    );
}
