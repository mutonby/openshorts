import React, { useEffect, useState } from 'react';
import { Mail, Lock, Check, Loader2 } from 'lucide-react';
import { useAuth } from '../contexts/AuthContext';
import { readPendingPlan } from '../lib/pendingPlan';
import { track } from '../lib/analytics';
import Modal from './ui/Modal';
import { plainError } from '../lib/errors';

// Sign-in modal: magic link (email) + Google OAuth.
// `queued` says the visitor pressed "get free clips" before signing in and the
// request is parked: the work resumes by itself once they are back, and saying
// so is the difference between a sign-in wall and a saved job.
// A plan picked while signed out (lib/pendingPlan) is named the same way: the
// visitor clicked a price and got a sign-in form, so the modal says the plan is
// kept and its checkout opens right after. Google leads when it is on: one tap
// and no trip to the inbox, where the plan pick is easily left behind.
export default function LoginModal({ onClose, queued = false }) {
  const { requestMagicLink, loginWithPassword, usesPassword, loginWithGoogle, googleAuthEnabled } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [needsPassword, setNeedsPassword] = useState(false);
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [picked] = useState(() => (queued ? null : readPendingPlan()));
  const pickedPrice = (() => {
    if (!picked?.amount) return '';
    try {
      const money = new Intl.NumberFormat('en-US', {
        style: 'currency', currency: (picked.currency || 'usd').toUpperCase(), maximumFractionDigits: 0,
      }).format(picked.amount / 100);
      return ` (${money}/${picked.interval === 'year' ? 'yr' : 'mo'})`;
    } catch (_) { return ''; }
  })();

  useEffect(() => {
    track('LoginModalSeen', { props: {
      pending_plan: picked?.plan || null, queued: queued ? '1' : '0', google_first: googleAuthEnabled ? '1' : '0',
    } });
    // Once per open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const method = (name) => track('LoginMethodChosen', { props: { method: name, pending_plan: picked?.plan || null } });

  // App-directory reviewers are given a username and a password: show the
  // password field as soon as their email is typed, before any button that
  // reads like an email verification step.
  useEffect(() => {
    const value = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) { setNeedsPassword(false); return undefined; }
    let live = true;
    const t = setTimeout(async () => {
      const yes = await usesPassword(value);
      if (live) setNeedsPassword(yes);
    }, 300);
    return () => { live = false; clearTimeout(t); };
  }, [email, usesPassword]);

  const submit = async (e) => {
    e.preventDefault();
    if (!email.trim()) return;
    setBusy(true);
    setError('');
    try {
      if (needsPassword) {
        await loginWithPassword(email.trim(), password);
        onClose();
        return;
      }
      method('magic_link');
      const { passwordRequired } = await requestMagicLink(email.trim());
      if (passwordRequired) setNeedsPassword(true);
      else setSent(true);
    } catch (err) {
      setError(plainError(err, 'Something went wrong.'));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal isOpen onClose={onClose} eyebrow="ACCOUNT" title="Sign in to OpenShorts" size="md">
      <p className="text-muted text-sm mb-6 lowercase">Access your plan and generate shorts with no API keys.</p>

      {queued && (
        <div className="flex items-start gap-2 border border-rule2 rounded-input bg-paper2 px-3 py-2 mb-5">
          <Check size={14} className="mt-0.5 shrink-0 text-ok" />
          <p className="text-xs text-ink2 leading-relaxed m-0">
            Your video is saved. Sign in and the clips start on their own — you will not have to paste it again.
          </p>
        </div>
      )}

      {picked?.plan && (
        <div className="flex items-start gap-2 border border-rule2 rounded-input bg-paper2 px-3 py-2 mb-5">
          <Check size={14} className="mt-0.5 shrink-0 text-ok" />
          <p className="text-xs text-ink2 leading-relaxed m-0">
            Your pick is saved: <b className="text-ink font-medium capitalize">{picked.plan}</b>{pickedPrice}.
            Sign in and the secure checkout opens on its own.
          </p>
        </div>
      )}

      {sent ? (
        <div className="text-center py-6">
          <span className="badge-ok px-3 py-1"><Check size={14} /> sent</span>
          <p className="text-ink font-medium lowercase mt-4">Check your inbox</p>
          <p className="text-muted text-sm mt-1">We sent a sign-in link to <b className="text-ink font-medium">{email}</b>. It expires in 15 minutes.</p>
        </div>
      ) : (
        <>
          {googleAuthEnabled && (
            <>
              <button
                onClick={() => { method('google'); loginWithGoogle(); }}
                className="btn-primary w-full"
              >
                <span className="inline-flex items-center justify-center w-6 h-6 rounded-full bg-white shrink-0"><svg width="16" height="16" viewBox="0 0 24 24"><path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/><path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/><path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l3.66-2.84z"/><path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/></svg></span>
                Continue with Google
              </button>
              <div className="flex items-center gap-3 my-5">
                <div className="flex-1 border-t border-rule" />
                <span className="readout">or</span>
                <div className="flex-1 border-t border-rule" />
              </div>
            </>
          )}

          <form onSubmit={submit} className="space-y-3">
            <div className="relative">
              <Mail size={18} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@email.com"
                className="input-field pl-10"
                autoFocus={!googleAuthEnabled}
              />
            </div>
            {needsPassword && (
              <div className="relative">
                <Lock size={18} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="password"
                  className="input-field pl-10"
                  autoFocus
                />
              </div>
            )}
            {error && <p className="text-danger text-sm">{error}</p>}
            <button
              type="submit"
              disabled={busy || !email.trim() || (needsPassword && !password)}
              className={`${googleAuthEnabled && !needsPassword ? 'btn-ghost' : 'btn-primary'} w-full`}
            >
              {busy ? <Loader2 size={18} className="animate-spin" /> : needsPassword ? 'Sign in' : 'Email me a sign-in link'}
            </button>
          </form>

          {/* The account is created by this button, so the terms have to be
              reachable from it: a magic-link signup never passes the footer. */}
          <p className="text-muted text-xs mt-5 text-center leading-relaxed">
            By signing in you agree to our{' '}
            <a href="/terms" target="_blank" rel="noopener noreferrer" className="text-ink2 underline underline-offset-2 hover:text-brass transition-colors">Terms of Service</a>
            {' '}and{' '}
            <a href="/privacy" target="_blank" rel="noopener noreferrer" className="text-ink2 underline underline-offset-2 hover:text-brass transition-colors">Privacy Policy</a>.
          </p>
        </>
      )}
    </Modal>
  );
}
