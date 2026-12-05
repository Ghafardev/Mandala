import React from 'react';
import { Loader2, MessageSquarePlus, Trash2 } from 'lucide-react';
import type { ChatSession } from '../../lib/chat';

interface SessionRailProps {
  sessions: ChatSession[];
  activeId: string | null;
  loading: boolean;
  busy: boolean;
  error: string | null;
  onSelect: (id: string) => void;
  onCreate: () => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
}

function label(session: ChatSession): string {
  return session.title?.trim() || 'Untitled thread';
}

function when(value: string | null): string {
  if (!value) return '';
  // SQLite writes "YYYY-MM-DD HH:MM:SS" in UTC without a zone marker.
  const parsed = new Date(value.includes('T') ? value : `${value.replace(' ', 'T')}Z`);
  if (Number.isNaN(parsed.getTime())) return '';
  return parsed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export const SessionRail: React.FC<SessionRailProps> = ({
  sessions,
  activeId,
  loading,
  busy,
  error,
  onSelect,
  onCreate,
  onDelete,
  onRename,
}) => {
  return (
    <div className="flex h-full w-56 shrink-0 flex-col overflow-hidden border-r border-zinc-800/80 bg-zinc-950/40">
      <div className="flex items-center justify-between border-b border-zinc-800/80 px-3 py-2.5">
        <h2 className="text-[10px] font-semibold uppercase tracking-wider text-zinc-300">
          Threads
        </h2>
        <button
          onClick={onCreate}
          disabled={busy}
          title="New thread"
          className="flex items-center gap-1 rounded-md border border-zinc-700 px-1.5 py-1 text-[10px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
        >
          <MessageSquarePlus className="h-3 w-3" />
          New
        </button>
      </div>

      {error && (
        <p className="mx-3 mt-2 break-words rounded border border-red-500/30 bg-red-950/30 px-2 py-1.5 text-[10px] text-red-300">
          {error}
        </p>
      )}

      <div className="flex-1 overflow-y-auto px-2 py-2">
        {loading && (
          <div className="flex items-center gap-2 px-1 text-[10px] text-zinc-500">
            <Loader2 className="h-3 w-3 animate-spin" /> Reading threads…
          </div>
        )}

        {!loading && sessions.length === 0 && (
          <p className="px-1 text-[10px] leading-relaxed text-zinc-500">
            No threads for this model yet.
          </p>
        )}

        <ul className="space-y-1">
          {sessions.map((session) => {
            const active = session.id === activeId;
            return (
              <li key={session.id}>
                <div
                  className={`group flex items-center gap-1 rounded-md border px-2 py-1.5 ${
                    active
                      ? 'border-emerald-500/40 bg-emerald-950/30'
                      : 'border-transparent hover:border-zinc-800 hover:bg-zinc-900/60'
                  }`}
                >
                  <button
                    onClick={() => onSelect(session.id)}
                    onDoubleClick={() => {
                      const next = window.prompt('Thread title', label(session));
                      if (next && next.trim() && next.trim() !== label(session)) {
                        onRename(session.id, next.trim());
                      }
                    }}
                    title={`${label(session)} · double-click to rename`}
                    className="min-w-0 flex-1 text-left"
                  >
                    <span
                      className={`block truncate text-[11px] ${
                        active ? 'text-emerald-100' : 'text-zinc-300'
                      }`}
                    >
                      {label(session)}
                    </span>
                    <span className="block font-mono text-[9px] text-zinc-600">
                      {session.message_count ?? 0} msg · {when(session.updated_at)}
                    </span>
                  </button>
                  <button
                    onClick={() => onDelete(session.id)}
                    disabled={busy}
                    title="Delete thread"
                    className="shrink-0 rounded p-1 text-zinc-600 opacity-0 hover:bg-red-950/40 hover:text-red-300 group-hover:opacity-100 disabled:opacity-0"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
};
