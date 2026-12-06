import { Gamepad2 } from 'lucide-react';
import useObsMarkerConnection from '../lib/useObsMarkerConnection';

const MARKER_STATUS = {
    saving: 'OBS is saving the gameplay replay…',
    saved: 'Gameplay replay saved.',
    busy: 'OBS was already saving another mark.',
    duplicate: 'A recent replay already covers this moment.',
    failed: 'OBS could not save this gameplay replay.',
};

function connectionText(connection) {
    if (!connection) return 'Connecting to OBS…';
    const { source, state, audio } = connection;
    if (state === 'inactive') return `Waiting for “${source}” to appear in OBS Program.`;
    if (state === 'delayed') return 'Waiting for a fresh OBS frame.';
    if (audio === 'connected') return `Watching “${source}” for defeats and pursuit impacts.`;
    if (audio === 'waiting') return `Watching “${source}” for defeats. Waiting for the game audio meter.`;
    return `Watching “${source}” for defeat screens.`;
}

export default function ObsGameplayMarkers({ config }) {
    const { armed, connection, marker, error, start, stop } = useObsMarkerConnection('gameplay', 'Gameplay markers');

    function submit(event) {
        event.preventDefault();
        const fields = event.currentTarget.elements;
        const password = fields.namedItem('password');
        start({ port: fields.namedItem('port').valueAsNumber, password: password.value,
            source: fields.namedItem('source').value, audio_source: fields.namedItem('audio_source').value });
        password.value = '';
    }

    if (!config) return null;
    const cue = marker?.event === 'defeat' ? 'Defeat screen' : 'Pursuit impact';
    const result = marker?.state === 'sent' ? `${cue} detected. Sending the mark to OBS…` : MARKER_STATUS[marker?.state];
    return (
        <section className="card p-4 space-y-3" aria-label="GTA VI gameplay markers">
            <div>
                <h2 className="text-sm font-medium text-ink">GTA VI gameplay markers</h2>
                <p className="mt-1 text-sm text-muted">
                    Enable the server in OBS under <strong>Tools → WebSocket Server Settings</strong>. Enter a game audio input to detect pursuit impacts.
                </p>
            </div>
            <form onSubmit={submit} className="space-y-3">
                <fieldset disabled={armed} className="grid gap-3 sm:grid-cols-2">
                    <label className="text-xs text-ink2">
                        OBS WebSocket port
                        <input className="input-field mt-1" name="port" type="number" min={1} max={65535}
                            defaultValue={config.port} required />
                    </label>
                    <label className="text-xs text-ink2">
                        OBS WebSocket password
                        <input className="input-field mt-1" name="password" type="password" autoComplete="off" maxLength={256} />
                    </label>
                    <label className="text-xs text-ink2">
                        OBS game video source
                        <input className="input-field mt-1" name="source" placeholder="Current Program scene" maxLength={200} />
                    </label>
                    <label className="text-xs text-ink2">
                        OBS game audio input
                        <input className="input-field mt-1" name="audio_source" placeholder="Optional" maxLength={200} />
                    </label>
                </fieldset>
                {armed ? (
                    <button type="button" className="btn-quiet" onClick={() => stop()}>Stop gameplay markers</button>
                ) : (
                    <button type="submit" className="btn-primary">
                        <Gamepad2 size={16} aria-hidden="true" /> Start gameplay markers
                    </button>
                )}
            </form>
            <div role="status" className="text-sm text-muted" hidden={!armed}>
                {armed && <p>{connectionText(connection)}</p>}
                {connection?.limited && <p>Sampling fewer frames while OBS catches up.</p>}
                {result && <p>{result}</p>}
            </div>
            {error && <p role="alert" className="text-sm text-danger">{error}</p>}
        </section>
    );
}
