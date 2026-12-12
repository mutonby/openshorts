import { useCallback, useEffect, useRef, useState } from 'react';
import { Settings, Sparkles } from 'lucide-react';
import { apiJson } from '../lib/api';
import GeneratedAutomationPanel from './GeneratedAutomationPanel';

export default function LocalGenerationTab({ onOpenProject, onSettings, onExternalEditor }) {
    const [data, setData] = useState(null);
    const [error, setError] = useState('');
    const requestId = useRef(0);
    const refresh = useCallback(async (signal) => {
        const sequence = ++requestId.current;
        try {
            const result = await apiJson('/api/local/automation', { signal });
            if (signal?.aborted || sequence !== requestId.current) return null;
            setData(result);
            setError('');
            return result;
        } catch (failure) {
            if (!signal?.aborted && sequence === requestId.current) {
                setError(failure.detail || 'Could not load local video generation.');
            }
            return null;
        }
    }, []);
    const pending = data?.queue?.some((item) => ['approved', 'rendering', 'publishing'].includes(item.status))
        || data?.workflows?.some((workflow) => workflow.kind === 'generated' && workflow.enabled);

    useEffect(() => {
        const controller = new AbortController();
        refresh(controller.signal);
        return () => controller.abort();
    }, [refresh]);

    useEffect(() => {
        if (!pending) return undefined;
        const controller = new AbortController();
        const timer = setInterval(() => {
            // Nobody is looking at a hidden tab; the next tick after it shows catches up.
            if (!document.hidden) refresh(controller.signal);
        }, 8000);
        return () => { clearInterval(timer); controller.abort(); };
    }, [pending, refresh]);

    return (
        <div className="h-full overflow-y-auto p-4 sm:p-8 custom-scrollbar">
            <div className="max-w-5xl mx-auto space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                        <h1 className="font-display text-2xl text-ink flex items-center gap-2">
                            <Sparkles size={21} className="text-brass" aria-hidden="true" /> AI Shorts
                        </h1>
                        <p className="mt-1 text-sm text-muted">Create narrated videos with the models and voices installed on this server.</p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                        <button type="button" className="btn-quiet" onClick={onSettings}>
                            <Settings size={15} aria-hidden="true" /> Model settings
                        </button>
                        <button type="button" className="btn-ghost text-xs" onClick={onExternalEditor}>Use external provider editor</button>
                    </div>
                </div>
                {!data && !error && <p className="text-sm text-muted" role="status">Loading local templates…</p>}
                {error && <div className="flex flex-wrap gap-2 items-center">
                    <p className="text-sm text-danger" role="alert">{error}</p>
                    <button type="button" className="btn-quiet text-xs" onClick={() => refresh()}>Retry</button>
                </div>}
                {data && <GeneratedAutomationPanel templates={data.templates || []} queue={data.queue || []}
                    onRefresh={refresh} onOpenProject={onOpenProject} />}
            </div>
        </div>
    );
}
