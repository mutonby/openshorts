import React from 'react';
import { UserRound, X } from 'lucide-react';
import { useAuth } from '../contexts/AuthContext';

// Whose account this is, after a sign-in link that this browser did not ask for
// (asked for on another device, or sent by someone else). It asks nothing and
// blocks nothing; a link asked for here never shows it.
export default function SignedInNotice() {
  const { user, linkFromElsewhere, dismissLinkNotice, logout } = useAuth();
  if (!linkFromElsewhere || !user?.email) return null;
  return (
    <div role="status" className="mx-3 sm:mx-6 mt-3 px-3.5 sm:px-4 py-2.5 rounded-card border border-rule bg-paper2 flex items-center justify-between gap-2.5 sm:gap-4 shrink-0 animate-fade">
      <div className="flex items-center gap-2.5 sm:gap-3 text-sm text-muted min-w-0 flex-1">
        <UserRound size={16} className="shrink-0" />
        <p className="min-w-0 break-words">
          You're signed in as <span className="font-medium text-ink">{user.email}</span>.{' '}
          <button onClick={logout} className="underline hover:text-ink">Not your account? Sign out</button>
        </p>
      </div>
      <button onClick={dismissLinkNotice} aria-label="dismiss" className="p-1.5 text-muted hover:text-ink shrink-0">
        <X size={14} />
      </button>
    </div>
  );
}
