import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Loader2, Send } from 'lucide-react';
import {
  fetchMessages,
  streamChatReply,
  type ChatMessage,
  type ChatStats,
} from '../../lib/chat';

interface ThreadPanelProps {
  sessionId: string | null;
  modelName: string | null;
  sessionError: string | null;
}

function localMessage(
  sessionId: string,
  role: ChatMessage['role'],
  content: string
): ChatMessage {
  return {
    id: `${role}-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    session_id: sessionId,
    role,
    content,
    token_count: null,
    latency_ms: null,
    created_at: null,
  };
}

export const ThreadPanel: React.FC<ThreadPanelProps> = ({
  sessionId,
  modelName,
  sessionError,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<ChatStats | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMessages([]);
    setStats(null);
    setError(null);
    if (!sessionId) return;
    let active = true;
    fetchMessages(sessionId)
      .then((stored) => {
        if (active) setMessages(stored);
      })
      .catch((cause) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : 'Could not load the thread.');
        }
      });
    return () => {
      active = false;
    };
  }, [sessionId]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [messages]);

  const send = async () => {
    const text = draft.trim();
    if (!sessionId || !text || busy) return;

    setBusy(true);
    setError(null);
    setStats(null);
    setDraft('');

    const assistant = localMessage(sessionId, 'assistant', '');
    setMessages((previous) => [
      ...previous,
      localMessage(sessionId, 'user', text),
      assistant,
    ]);

    let streamed = false;
    try {
      await streamChatReply(sessionId, text, {
        onToken: (delta) => {
          streamed = true;
          setMessages((previous) =>
            previous.map((item) =>
              item.id === assistant.id ? { ...item, content: item.content + delta } : item
            )
          );
        },
        onStats: setStats,
        onError: (detail) => setError(detail),
      });
    } catch (cause) {
      // A refused request never persisted the turn: keep the prompt editable.
      if (!streamed) setDraft(text);
      setError(cause instanceof Error ? cause.message : 'The reply could not be streamed.');
    } finally {
      setBusy(false);
      // Re-read the persisted rows so a partial save or server-side id wins.
      try {
        setMessages(await fetchMessages(sessionId));
      } catch {
        // Keep what was streamed locally.
      }
    }
  };

  const disabled = !sessionId || busy;

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col overflow-hidden bg-zinc-950">
      <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-2.5">
        <div className="min-w-0">
          <h2 className="truncate text-xs font-semibold uppercase tracking-wider text-zinc-300">
            Thread
          </h2>
          <p className="truncate font-mono text-[10px] text-zinc-500">
            {modelName ?? 'no model loaded'}
            {sessionId ? ` · ${sessionId.slice(0, 8)}` : ''}
          </p>
        </div>
        {stats && (
          <span className="shrink-0 font-mono text-[10px] text-zinc-500">
            {stats.generated_tokens ?? '—'} tok · {(stats.latency_ms / 1000).toFixed(2)} s
            {stats.tokens_per_second ? ` · ${stats.tokens_per_second} tok/s` : ''}
          </span>
        )}
      </div>

      <div ref={scrollRef} className="flex-1 select-text space-y-3 overflow-y-auto px-4 py-4">
        {!sessionId && (
          <p className="text-xs leading-relaxed text-zinc-500">
            {sessionError
              ? sessionError
              : 'Load a registered model on the left to open a chat thread.'}
          </p>
        )}

        {sessionId && messages.length === 0 && !busy && (
          <p className="text-xs leading-relaxed text-zinc-500">
            No messages yet. Send the first prompt below.
          </p>
        )}

        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex flex-col gap-1 ${
              message.role === 'user' ? 'items-end' : 'items-start'
            }`}
          >
            <span className="font-mono text-[10px] uppercase tracking-wide text-zinc-600">
              {message.role}
            </span>
            <div
              className={`max-w-[85%] whitespace-pre-wrap rounded-lg border px-3 py-2 text-xs leading-relaxed ${
                message.role === 'user'
                  ? 'border-emerald-500/30 bg-emerald-950/30 text-emerald-100'
                  : 'border-zinc-800 bg-zinc-900/60 text-zinc-200'
              }`}
            >
              {message.content || (busy ? '…' : '')}
            </div>
          </div>
        ))}

        {error && (
          <div className="flex items-start gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-3 py-2 text-[11px] text-red-300">
            <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
            <span className="break-words">{error}</span>
          </div>
        )}
      </div>

      <div className="border-t border-zinc-800/80 px-4 py-3">
        <div className="flex items-end gap-2">
          <textarea
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                void send();
              }
            }}
            rows={2}
            disabled={disabled}
            placeholder={
              sessionId ? 'Ask the loaded model… (Enter to send)' : 'Load a model first'
            }
            className="min-h-[44px] flex-1 resize-none rounded-md border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-emerald-500/60 disabled:opacity-50"
          />
          <button
            onClick={() => void send()}
            disabled={disabled || !draft.trim()}
            className="flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Send className="h-3.5 w-3.5" />
            )}
            Send
          </button>
        </div>
      </div>
    </div>
  );
};
