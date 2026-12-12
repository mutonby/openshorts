import { Calendar, Settings } from 'lucide-react';
import SocialAnalyticsCard from './SocialAnalyticsCard';

export default function DesktopPublishingTab({
    profiles, profile, uploadPostKey, providerConfigured, onSelectProfile, onOpenCalendar, onSettings,
}) {
    const ready = Boolean(profile && (uploadPostKey || providerConfigured));

    return (
        <div className="h-full overflow-y-auto p-4 sm:p-8 custom-scrollbar">
            <div className="max-w-4xl mx-auto space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                        <h1 className="font-display text-2xl text-ink">Publishing</h1>
                        <p className="mt-1 text-sm text-muted">Review scheduled posts and see how your published clips perform.</p>
                    </div>
                    <button type="button" className="btn-quiet" onClick={onSettings}>
                        <Settings size={16} aria-hidden="true" /> Publishing setup
                    </button>
                </div>

                <div className="card p-4 sm:p-5 flex flex-wrap items-end justify-between gap-3">
                    {profiles.length > 0 ? (
                        <label className="text-sm text-ink2">
                            Publishing profile
                            <select className="input-field mt-1 min-w-44" value={profile || ''}
                                onChange={(event) => onSelectProfile(event.target.value)}>
                                {!profile && <option value="">Choose a profile</option>}
                                {profiles.map((item) => <option key={item.username} value={item.username}>{item.username}</option>)}
                            </select>
                        </label>
                    ) : (
                        <div>
                            <p className="text-sm text-ink">{profile || 'Upload-Post'}</p>
                            {!ready && <p className="text-sm text-muted mt-1">Connect a publishing profile in Settings.</p>}
                        </div>
                    )}
                    <button type="button" className="btn-primary" disabled={!ready} onClick={onOpenCalendar}>
                        <Calendar size={16} aria-hidden="true" /> Content calendar
                    </button>
                </div>

                {ready && <SocialAnalyticsCard key={profile} uploadUserId={profile} uploadPostKey={uploadPostKey} showControls />}
            </div>
        </div>
    );
}
