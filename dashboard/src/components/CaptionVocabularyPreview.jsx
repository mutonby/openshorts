import { useEffect, useRef, useState } from 'react';
import { apiJson } from '../lib/api';

export default function CaptionVocabularyPreview({ jobId, clipIndex, captions, overrides, disabled, onUse }) {
    const [result, setResult] = useState(null);
    const [applied, setApplied] = useState(null);
    const [checking, setChecking] = useState(false);
    const [error, setError] = useState('');
    const requestRef = useRef(null);

    useEffect(() => () => requestRef.current?.abort(), []);

    const current = result?.before === captions && result?.overrides === overrides ? result : null;
    const undoable = applied?.after === captions;

    async function check() {
        requestRef.current?.abort();
        const controller = new AbortController();
        requestRef.current = controller;
        setChecking(true);
        setResult(null);
        setError('');
        try {
            const data = await apiJson(`/api/clip/${jobId}/${clipIndex}/caption-vocabulary`, {
                method: 'POST', signal: controller.signal,
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ words: captions, caption_overrides: overrides }),
            });
            if (!controller.signal.aborted) setResult({ before: captions, overrides, after: data.captions, matches: data.matches });
        } catch (failure) {
            if (!controller.signal.aborted) setError(failure.detail || 'Could not check the saved vocabulary.');
        } finally {
            if (!controller.signal.aborted) setChecking(false);
        }
    }

    function apply() {
        if (!current?.matches.length) return;
        setApplied(current);
        setResult(null);
        onUse(current.after);
    }

    function undo() {
        setResult(null);
        onUse(applied.before);
        setApplied(null);
    }

    return (
        <details className="rounded-input border border-rule px-3 py-2">
            <summary className="cursor-pointer text-sm font-medium">Saved vocabulary</summary>
            <div className="mt-3 space-y-2">
                <button type="button" className="btn-ghost text-xs" disabled={disabled || checking} onClick={check}>
                    {checking ? 'Checking…' : 'Check for corrections'}
                </button>
                {current?.matches.length > 0 && <>
                    <ul className="max-h-40 space-y-1 overflow-y-auto text-xs text-ink2">
                        {current.matches.map(match => <li key={match.heard} className="break-words">
                            <bdi>{match.heard}</bdi> → <bdi>{match.preferred}</bdi> ({match.count})
                        </li>)}
                    </ul>
                    <button type="button" className="btn-quiet text-xs" disabled={disabled} onClick={apply}>Use corrections</button>
                </>}
                {current && !current.matches.length && <p role="status" className="text-xs text-muted">No saved corrections match this caption draft.</p>}
                {result && !current && <p role="status" className="text-xs text-muted">The caption draft changed. Check again to see current matches.</p>}
                {undoable && <div className="flex flex-wrap items-center gap-2">
                    <p role="status" className="text-xs text-muted">Corrections added to your draft.</p>
                    <button type="button" className="btn-quiet text-xs" disabled={disabled} onClick={undo}>Undo corrections</button>
                </div>}
                {error && <p role="alert" className="text-xs text-danger">{error}</p>}
            </div>
        </details>
    );
}
