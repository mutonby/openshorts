import { useState } from 'react';
import { getApiUrl } from '../config';
import { timecode } from '../lib/highlightPoints';
import { plainError } from '../lib/errors';

const EXPORT_STATUS = {
    queued: 'Early export queued',
    processing: 'Rendering the early clip…',
    reconnecting: 'Reconnecting to the early export…',
    failed: 'The early export failed.',
    completed: 'Early clip ready',
};

export function EarlyPreviewCard({ preview, earlyExport, discovering, onPreview }) {
    const clip = earlyExport?.status === 'completed' ? earlyExport.result?.clips?.[0] : null;
    const video = clip?.video_url ? getApiUrl(clip.video_url) : null;
    const title = preview?.title || clip?.video_title_for_youtube_short;
    return (
        <div className="card p-4 space-y-3">
            <p role="status" className="text-sm text-muted">
                {EXPORT_STATUS[earlyExport?.status] || (discovering ? 'Early preview. Ranking continues in the background.' : 'Early preview')}
            </p>
            {title && <p className="text-sm text-ink">{title}</p>}
            <div className="flex flex-wrap gap-2">
                {preview && <button className="btn-quiet" type="button" onClick={onPreview}>Play early preview</button>}
                {video && <a className="btn-quiet" href={video} target="_blank" rel="noopener">Play early clip</a>}
                {video && <a className="btn-primary" href={clip.download_url || video} download>Download early clip</a>}
            </div>
        </div>
    );
}

export default function DiscoveryPreview({ preview, onExport, retry }) {
    const [failed, setFailed] = useState(false);
    const [exporting, setExporting] = useState(false);
    const [exportError, setExportError] = useState('');
    const { jobId, title, start, end, offset, supported } = preview;
    const stop = offset + end - start;
    const url = getApiUrl(`/api/jobs/${jobId}/first-preview#t=${offset},${stop}`);

    async function approve() {
        setExporting(true);
        setExportError('');
        try {
            await onExport();
        } catch (error) {
            setExportError(plainError(error, 'Could not start the early export.'));
        } finally {
            setExporting(false);
        }
    }

    return (
        <figure className="card p-3.5 sm:p-4">
            <figcaption className="mb-3 space-y-1">
                <h3 className="text-sm font-medium text-ink">{title || 'First candidate'}</h3>
                <p className="text-xs text-muted">
                    {timecode(start)}–{timecode(end)} in the recording
                    {!supported && ' · Needs a manual check'}
                </p>
            </figcaption>
            {failed ? (
                <div>
                    <p role="alert" className="text-sm text-danger">This preview could not be played.</p>
                    <button className="btn-quiet mt-2" type="button" onClick={() => setFailed(false)}>Try again</button>
                </div>
            ) : (
                <video src={url} controls playsInline preload="metadata" aria-label="Early candidate preview"
                    className="w-full max-h-[45vh] rounded-input bg-black"
                    onError={() => setFailed(true)}
                    onPlay={({ currentTarget: video }) => {
                        if (video.currentTime < offset || video.currentTime >= stop) video.currentTime = offset;
                    }}
                    onTimeUpdate={({ currentTarget: video }) => {
                        if (video.currentTime >= stop) video.pause();
                    }} />
            )}
            {onExport && (
                <button type="button" className="btn-primary mt-4" disabled={exporting || failed} onClick={approve}>
                    {exporting ? 'Queuing…' : retry ? 'Retry early export' : 'Approve and render this clip'}
                </button>
            )}
            {exportError && <p role="alert" className="text-sm text-danger mt-2">{exportError}</p>}
        </figure>
    );
}
