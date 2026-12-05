import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  KeyRound,
  Loader2,
  ShieldAlert,
  UserRound,
  X,
} from 'lucide-react';
import { fetchWithBackendFallback } from '../lib/api';

interface AccountModalProps {
  opened: boolean;
  onClose: () => void;
}

/** FastAPI puts refusals in `detail`; surface that text instead of a bare status. */
function extractDetail(payload: unknown, fallback: string): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            return String((item as { msg: unknown }).msg);
          }
          return null;
        })
        .filter((item): item is string => Boolean(item));
      if (messages.length > 0) return messages.join(' ');
    }
  }
  return fallback;
}

async function readJson(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export const AccountModal: React.FC<AccountModalProps> = ({ opened, onClose }) => {
  const [username, setUsername] = useState<string | null>(null);
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  useEffect(() => {
    if (!opened) return;
    let active = true;
    setCurrentPassword('');
    setNewPassword('');
    setConfirmation('');
    setError(null);
    setSuccess(null);
    setUsername(null);

    fetchWithBackendFallback('/api/auth/me', {
      method: 'GET',
      credentials: 'include',
      headers: { Accept: 'application/json' },
    })
      .then(async (response) => {
        if (!active) return;
        if (!response.ok) {
          setError(
            extractDetail(await readJson(response), 'Your session is no longer valid. Please log in again.')
          );
          return;
        }
        const payload = (await readJson(response)) as { username?: string } | null;
        if (active) setUsername(payload?.username ?? null);
      })
      .catch(() => {
        if (active) setError('Could not reach the Mandala backend.');
      });

    return () => {
      active = false;
    };
  }, [opened]);

  const handleSubmit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isSubmitting) return;

    setError(null);
    setSuccess(null);

    if (!currentPassword) {
      setError('Enter your current password.');
      return;
    }
    if (newPassword.length < 8) {
      setError('The new password must be at least 8 characters.');
      return;
    }
    if (newPassword !== confirmation) {
      setError('The new password and its confirmation do not match.');
      return;
    }

    setIsSubmitting(true);
    try {
      const response = await fetchWithBackendFallback('/api/auth/password', {
        method: 'POST',
        credentials: 'include',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: JSON.stringify({
          current_password: currentPassword,
          new_password: newPassword,
        }),
      });

      const payload = await readJson(response);

      if (!response.ok) {
        setError(
          extractDetail(
            payload,
            response.status === 401
              ? 'Current password is incorrect.'
              : `Password change failed (HTTP ${response.status}).`
          )
        );
        return;
      }

      const message =
        (payload as { message?: string } | null)?.message ??
        'Password updated. Other sessions were signed out.';
      setSuccess(message);
      setCurrentPassword('');
      setNewPassword('');
      setConfirmation('');
    } catch {
      setError('Cannot reach the Mandala backend. Is it running on port 8000?');
    } finally {
      setIsSubmitting(false);
    }
  };

  if (!opened) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 shadow-2xl">
        <div className="flex items-start justify-between border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <UserRound className="h-4 w-4 text-cyan-400" />
            <div>
              <h2 className="text-sm font-semibold tracking-wide text-zinc-100">Account</h2>
              <p className="font-mono text-[11px] text-zinc-500">
                {username ? `Signed in as ${username}` : 'POST /api/auth/password'}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-md p-1 text-zinc-500 hover:bg-zinc-900 hover:text-zinc-200"
            title="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="px-5 py-4">
          <div className="mb-4 flex items-start gap-2 rounded-md border border-amber-500/30 bg-amber-950/20 px-3 py-2">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
            <p className="text-[11px] leading-relaxed text-amber-200/90">
              Changing your password signs out every other session (other browsers, tabs and
              copied cookies). This session is re-issued a fresh cookie, so you stay signed in.
            </p>
          </div>

          <div className="space-y-3">
            <div>
              <label
                htmlFor="account-current-password"
                className="mb-1.5 block font-mono text-[10px] tracking-widest text-zinc-400 uppercase"
              >
                Current password
              </label>
              <input
                id="account-current-password"
                type="password"
                autoComplete="current-password"
                maxLength={256}
                value={currentPassword}
                onChange={(event) => setCurrentPassword(event.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950/80 px-3 py-2 font-mono text-xs text-zinc-100 outline-none transition focus:border-emerald-500/60 focus:ring-2 focus:ring-emerald-500/20"
              />
            </div>

            <div>
              <label
                htmlFor="account-new-password"
                className="mb-1.5 block font-mono text-[10px] tracking-widest text-zinc-400 uppercase"
              >
                New password
              </label>
              <input
                id="account-new-password"
                type="password"
                autoComplete="new-password"
                maxLength={256}
                value={newPassword}
                onChange={(event) => setNewPassword(event.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950/80 px-3 py-2 font-mono text-xs text-zinc-100 outline-none transition focus:border-emerald-500/60 focus:ring-2 focus:ring-emerald-500/20"
              />
              <p className="mt-1 text-[10px] text-zinc-500">At least 8 characters.</p>
            </div>

            <div>
              <label
                htmlFor="account-confirm-password"
                className="mb-1.5 block font-mono text-[10px] tracking-widest text-zinc-400 uppercase"
              >
                Confirm new password
              </label>
              <input
                id="account-confirm-password"
                type="password"
                autoComplete="new-password"
                maxLength={256}
                value={confirmation}
                onChange={(event) => setConfirmation(event.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950/80 px-3 py-2 font-mono text-xs text-zinc-100 outline-none transition focus:border-emerald-500/60 focus:ring-2 focus:ring-emerald-500/20"
              />
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 flex items-start gap-2 rounded-md border border-rose-500/30 bg-rose-950/30 px-3 py-2"
            >
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
              <p className="break-words font-mono text-[10px] leading-relaxed text-rose-200">
                {error}
              </p>
            </div>
          )}

          {success && (
            <div className="mt-3 flex items-start gap-2 rounded-md border border-emerald-500/30 bg-emerald-950/30 px-3 py-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
              <p className="break-words font-mono text-[10px] leading-relaxed text-emerald-200">
                {success}
              </p>
            </div>
          )}

          <div className="mt-4 flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-zinc-800 bg-zinc-900/80 px-3 py-1.5 text-xs text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-200"
            >
              Close
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="flex items-center gap-1.5 rounded-md bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 shadow-md shadow-emerald-950/50 transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isSubmitting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Updating…
                </>
              ) : (
                <>
                  <KeyRound className="h-3.5 w-3.5" />
                  Change password
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export default AccountModal;
