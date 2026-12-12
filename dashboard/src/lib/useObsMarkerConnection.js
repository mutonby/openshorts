import { useEffect, useRef, useState } from 'react';
import { getApiUrl } from '../config';

export default function useObsMarkerConnection(kind, label) {
    const active = useRef(null);
    const [armed, setArmed] = useState(false);
    const [connection, setConnection] = useState(null);
    const [marker, setMarker] = useState(null);
    const [error, setError] = useState('');

    function release() {
        const socket = active.current;
        active.current = null;
        if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
    }

    useEffect(() => release, []);

    function stop(detail = '') {
        release();
        setArmed(false);
        setConnection(null);
        setMarker(null);
        setError(detail);
    }

    function start(settings) {
        if (active.current) return;
        let payload = JSON.stringify(settings);
        setArmed(true);
        setError('');
        try {
            const url = new URL(getApiUrl(`/api/local/obs-replays/${kind}`), window.location.href);
            url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
            const socket = new WebSocket(url);
            active.current = socket;
            socket.onopen = () => {
                if (active.current === socket) socket.send(payload);
                payload = '';
            };
            socket.onmessage = ({ data }) => {
                if (active.current !== socket) return;
                const update = JSON.parse(data);
                if (update.type === 'error') stop(update.detail);
                if (update.type === 'marker') setMarker(update);
                if (update.type === 'connection') {
                    setConnection(update);
                    if (update.state === 'calibrating' || update.state === 'reconnecting') setMarker(null);
                }
            };
            socket.onclose = () => {
                payload = '';
                if (active.current === socket) stop(`${label} disconnected. Start them again to reconnect.`);
            };
        } catch {
            stop(`Could not connect ${label.toLowerCase()}.`);
        }
    }

    return { armed, connection, marker, error, start, stop };
}
