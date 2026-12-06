// Shared by the highlight timeline and the candidate review cards. Kept out
// of the component files so React Fast Refresh can hot-swap those.

export const HIGHLIGHT_NAMES = {
    chat: 'Chat spike', voice: 'Streamer reaction', audio: 'Audio change',
    candidate: 'Candidate', viewer: 'Viewer clip', replay: 'Replay peak', visual: 'Picture change',
    gameplay: 'Gameplay', obs: 'OBS marker',
};

export function timecode(seconds) {
    const whole = Math.max(0, Math.floor(seconds));
    const time = [Math.floor(whole / 60) % 60, whole % 60]
        .map(value => String(value).padStart(2, '0')).join(':');
    return whole >= 3600 ? `${Math.floor(whole / 3600)}:${time}` : time;
}

export function describeChatReplay(chat) {
    const { chatters, clip_requests: requests, baseline } = chat;
    return `${chatters} distinct viewers reacted · typical ${baseline}`
        + (requests > 0 ? ` · ${requests} ${requests === 1 ? 'clip request' : 'clip requests'}` : '');
}

export function describeGameplayReplay(gameplay) {
    if (gameplay.event === 'defeat') return 'Defeat screen';
    return `Pursuit impact · game audio rose ${gameplay.audio_rise_db} dB`;
}

export function describePoint(point) {
    if (point.kind === 'chat') {
        return `${point.activity} chat messages · typical ${point.baseline}${point.participants == null
            ? '' : ` · ${point.participants} participants`}`;
    }
    if (point.kind === 'audio') return `Mixed audio rose ${point.change_db} dB`;
    if (point.kind === 'voice') return `Streamer excitement ${point.excitement} (3 is extreme)`;
    if (point.kind === 'viewer') return 'Clipped by a Twitch viewer';
    if (point.kind === 'replay') return 'Higher YouTube replay activity';
    if (point.kind === 'visual') return 'Unusual picture change near this time';
    if (point.kind === 'obs') {
        if (point.trigger === 'chat' && point.chat) return `Twitch chat · ${describeChatReplay(point.chat)}`;
        if (point.trigger === 'gameplay' && point.gameplay) return `GTA VI · ${describeGameplayReplay(point.gameplay)}`;
        return point.trigger === 'voice' ? 'Marked by voice during OBS capture' : 'Marked during OBS capture';
    }
    if (point.kind === 'gameplay' && point.event === 'defeat') {
        return point.chatters ? `Defeat screen · ${point.chatters} viewers reacted` : 'Defeat screen';
    }
    if (point.kind === 'gameplay' && point.event === 'pursuit_impact') {
        const signals = [];
        if (point.impact_db) signals.push(`audio rose ${point.impact_db} dB`);
        if (point.chatters) signals.push(`${point.chatters} viewers reacted`);
        return signals.length ? `Pursuit impact · ${signals.join(' · ')}` : 'Pursuit impact';
    }
    return point.title || 'Candidate';
}

// Why a hype-engine candidate ranked where it did, for the review card.
export function hypeSummary(candidate) {
    const analysis = candidate?.assessment || {};
    const parts = [];
    if (Number.isFinite(analysis.virality)) parts.push(`Viral score ${analysis.virality}`);
    else if (Number.isFinite(candidate?.hype?.score)) parts.push(`Hype ${candidate.hype.score.toFixed(2)}`);
    for (const reason of analysis.reasons || []) parts.push(reason);
    return parts;
}
