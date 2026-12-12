import { useEffect, useRef, useState } from 'react';
import { Loader2, Search } from 'lucide-react';
import { getApiUrl } from '../config';
import { apiJson } from '../lib/api';
import { timecode } from '../lib/highlightPoints';

const COVERAGE = {
    selected_windows: 'Searching transcribed candidate windows and saved moment descriptions.',
    candidate_evidence: 'Searching saved moment descriptions. This review has no speech transcript.',
    available_transcript: 'Searching the saved transcript and moment descriptions. Use quotes for an exact phrase.',
    semantic_transcript: 'Related passages ranked by your configured embedding model.',
};

export default function ReviewMomentSearch({ jobId, offset, deferred, onPreview, onAdd, addDisabled,
    transcript, onIndexTranscript }) {
    const [query, setQuery] = useState('');
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);
    const [adding, setAdding] = useState(null);
    const [error, setError] = useState('');
    const [indexing, setIndexing] = useState(false);
    const [indexError, setIndexError] = useState('');
    const [mode, setMode] = useState('keyword');
    const request = useRef(null);
    useEffect(() => () => request.current?.abort(), []);

    async function search(event) {
        event.preventDefault();
        const text = query.trim();
        if (!text) return;
        request.current?.abort();
        const controller = new AbortController();
        request.current = controller;
        setLoading(true);
        setError('');
        setResults(null);
        try {
            const matches = await apiJson(`/api/jobs/${jobId}/search-moments`, {
                method: 'POST', signal: controller.signal,
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: text, mode }),
            });
            if (!controller.signal.aborted) setResults(matches);
        } catch (err) {
            if (!controller.signal.aborted) setError(err.detail || 'Could not search this recording.');
        } finally {
            if (!controller.signal.aborted) setLoading(false);
        }
    }

    async function add(match) {
        setAdding(match.time);
        setError('');
        try {
            await onAdd({ start: match.start, end: match.end }, 'search');
        } catch (err) {
            setError(err.detail || 'Could not add this moment to the review.');
        } finally {
            setAdding(null);
        }
    }

    async function indexTranscript() {
        setIndexing(true);
        setIndexError('');
        try {
            await onIndexTranscript();
        } catch (err) {
            setIndexError(err.detail || 'Could not start full transcription.');
        } finally {
            setIndexing(false);
        }
    }

    return (
        <section className="card p-4 mt-5" aria-label="Search this recording">
            <form onSubmit={search} className="flex flex-col gap-2 sm:flex-row">
                <input type="search" className="input-field min-w-0 flex-1" aria-label="Search this recording"
                    placeholder="Search for a word, phrase, or moment" maxLength={240}
                    value={query} onChange={event => setQuery(event.target.value)} />
                {transcript?.transcript_semantic && (
                    <select className="input-field sm:w-auto" aria-label="Search mode" value={mode} disabled={loading}
                        onChange={event => setMode(event.target.value)}>
                        <option value="keyword">Words and phrases</option>
                        <option value="semantic">Search by meaning</option>
                    </select>
                )}
                <button type="submit" className="btn-quiet shrink-0" disabled={!query.trim() || loading || adding !== null}>
                    {loading ? <Loader2 size={15} className="animate-spin" /> : <Search size={15} />}
                    {loading ? 'Searching…' : 'Find moments'}
                </button>
            </form>
            {error && <p role="alert" className="mt-2 text-sm text-danger">{error}</p>}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-2 mt-3 text-xs">
                {transcript?.transcript_complete ? (
                    <span className="text-muted">Full recording transcribed</span>
                ) : transcript?.transcript_seconds > 0 && (
                    <span className="text-muted">{timecode(transcript.transcript_seconds)} transcribed of {timecode(transcript.source_duration)}</span>
                )}
                {transcript?.transcript_segments > 0 && (
                    <>
                        <a className="text-brass hover:underline" href={getApiUrl(`/api/jobs/${jobId}/source-transcript/srt`)}>Download SRT</a>
                        <a className="text-brass hover:underline" href={getApiUrl(`/api/jobs/${jobId}/source-transcript/txt`)}>Download text</a>
                    </>
                )}
                {transcript?.transcript_can_index && (
                    <button type="button" className="btn-quiet text-xs" onClick={indexTranscript}
                        disabled={indexing || addDisabled || loading}>
                        {indexing ? 'Queuing transcription…' : 'Transcribe full recording'}
                    </button>
                )}
            </div>
            {(indexError || transcript?.transcript_index_error) && (
                <p role="alert" className="mt-2 text-sm text-danger">{indexError || transcript.transcript_index_error}</p>
            )}
            {results && <p role="status" className="mt-2 text-xs text-muted">{COVERAGE[results.scope]}
                {!results.matches.length && ' No matches found.'}</p>}
            {!!results?.matches.length && (
                <ul className="mt-3 max-h-64 space-y-2 overflow-y-auto custom-scrollbar">
                    {results.matches.map(match => (
                        <li key={`${match.kind}-${match.time}`} className="flex flex-wrap items-center justify-between gap-2 border-t border-rule pt-2">
                            <p className="min-w-0 flex-1 text-sm text-ink2">
                                <span className="readout mr-2">{timecode(offset + match.time)}</span>{match.text}
                            </p>
                            {(!deferred || match.candidate_id) && (
                                <button type="button" className="btn-quiet text-xs" onClick={() => onPreview(match)}>Preview</button>
                            )}
                            {match.kind === 'transcript' && (!deferred || !match.candidate_id) && (
                                <button type="button" className="btn-quiet text-xs" disabled={adding !== null || addDisabled} onClick={() => add(match)}>
                                    {adding === match.time ? 'Preparing…' : deferred ? 'Prepare preview' : 'Add to review'}
                                </button>
                            )}
                        </li>
                    ))}
                </ul>
            )}
        </section>
    );
}
