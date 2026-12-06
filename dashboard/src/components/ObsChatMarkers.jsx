import { MessageSquare } from 'lucide-react';
import useObsMarkerConnection from '../lib/useObsMarkerConnection';

const MARKER_STATUS = {
    sent: 'Chat spike detected. Sending the mark to OBS…',
    saving: 'OBS is saving the chat replay…',
    saved: 'Chat replay saved.',
    busy: 'OBS was already saving another mark.',
    duplicate: 'A recent replay already covers this chat spike.',
    failed: 'OBS could not save this chat replay.',
};

export default function ObsChatMarkers({ config }) {
    const { armed, connection, marker, error, start, stop } = useObsMarkerConnection('chat', 'Twitch chat markers');

    function submit(event) {
        event.preventDefault();
        const form = event.currentTarget;
        const tokenInput = form.elements.namedItem('token');
        const delay = form.elements.namedItem('delay').valueAsNumber;
        const request = { delay, token: tokenInput?.value.trim() || '' };
        if (tokenInput) tokenInput.value = '';
        start(request);
    }

    if (!config) return null;
    const connectionText = {
        calibrating: connection && `Connected to @${connection.channel}. Measuring normal chat activity for ${connection.seconds} seconds.`,
        listening: connection && `Watching @${connection.channel} for chat spikes.`,
        reconnecting: 'Reconnecting to Twitch chat…',
    };
    const status = armed && (connectionText[connection?.state] || 'Connecting to OBS and Twitch…');
    return (
        <section className="card p-4 space-y-3" aria-label="Twitch chat markers">
            <div>
                <h2 className="text-sm font-medium text-ink">Twitch chat markers</h2>
                <p className="mt-1 text-sm text-muted">Save OBS replays from your live Twitch chat. Keep Live Replays open while armed.</p>
            </div>
            <form onSubmit={submit} className="flex flex-wrap items-end gap-3">
                {!config.token_configured && (
                    <label className="min-w-[13rem] flex-1 text-xs text-ink2">
                        Twitch user access token
                        <input className="input-field mt-1" name="token" type="password" autoComplete="off"
                            required disabled={armed} maxLength={512} spellCheck={false} />
                    </label>
                )}
                <label className="w-28 text-xs text-ink2">
                    Chat delay (s)
                    <input className="input-field mt-1" name="delay" type="number" min={0} max={20}
                        step={0.5} defaultValue={config.delay} required disabled={armed} />
                </label>
                {armed ? (
                    <button type="button" className="btn-quiet" onClick={() => stop()}>Stop chat markers</button>
                ) : (
                    <button type="submit" className="btn-primary">
                        <MessageSquare size={16} aria-hidden="true" /> Start chat markers
                    </button>
                )}
            </form>
            {!config.token_configured && !armed && (
                <p className="text-xs text-muted">Use your broadcaster account with <code>user:read:chat</code>.{' '}
                    <a className="underline" href="https://dev.twitch.tv/docs/cli/token-command/"
                        target="_blank" rel="noreferrer">Get a Twitch user token</a>
                </p>
            )}
            <div className="text-sm text-muted" role="status">
                {status && <p>{status}</p>}
                {marker && <p>{MARKER_STATUS[marker.state]}</p>}
            </div>
            {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        </section>
    );
}
