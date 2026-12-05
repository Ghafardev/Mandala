import React, { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Loader2, RefreshCw, Send, Square } from 'lucide-react';
import {
  DEFAULT_SAMPLING,
  fetchMessages,
  stopChatReply,
  streamChatReply,
  updateChatSession,
  type ChatMessage,
  type ChatSession,
  type ChatStats,
  type KernelRunRef,
  type SamplingSettings,
} from '../../lib/chat';

interface ThreadPanelProps {
  session: ChatSession | null;
  modelName: string | null;
  attachedRun?: KernelRunRef | null;
  onClearAttachedRun?: () => void;
  onSessionUpdated?: (session: ChatSession) => void;
  onTurnComplete?: () => void;
  onBusyChange?: (busy: boolean) => void;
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

function samplingFrom(session: ChatSession | null): SamplingSettings {
  return {
    max_new_tokens: session?.max_new_tokens ?? DEFAULT_SAMPLING.max_new_tokens,
    temperature: session?.temperature ?? DEFAULT_SAMPLING.temperature,
    top_p: session?.top_p ?? DEFAULT_SAMPLING.top_p,
  };
}

const NumberSetting: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled: boolean;
  onChange: (value: number) => void;
  onCommit: () => void;
}> = ({ label, value, min, max, step, disabled, onChange, onCommit }) => (
  <label className="flex items-center gap-1">
    {label}
    <input
      type="number"
      min={min}
      max={max}
      step={step}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(Number(event.target.value))}
      onBlur={onCommit}
      className="w-16 rounded border border-zinc-800 bg-zinc-900 px-1 py-0.5 text-zinc-200 outline-none focus:border-emerald-500/60 disabled:opacity-50"
    />
  </label>
);

export const ThreadPanel: React.FC<ThreadPanelProps> = ({
  session,
  modelName,
  attachedRun = null,
  onClearAttachedRun,
  onSessionUpdated,
  onTurnComplete,
  onBusyChange,
}) => {
  const sessionId = session?.id ?? null;
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<ChatStats | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [sampling, setSampling] = useState<SamplingSettings>(() =>
    samplingFrom(session)
  );
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    setMessages([]);
    setStats(null);
    setError(null);
    setNote(null);
    setDraft('');
    setSampling(samplingFrom(session));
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
    // Re-reading on every session field change would fight the stream; the id
    // and the sampling defaults are what identify a thread here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  useEffect(() => {
    onBusyChange?.(busy);
  }, [busy, onBusyChange]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight });
  }, [messages]);

  // Opening a thread from a kernel run starts the question, without replacing
  // anything the user has already typed.
  useEffect(() => {
    if (!attachedRun) return;
    setDraft(
      (current) =>
        current || 'Why did this kernel perform the way it did, and what should I change first?'
    );
  }, [attachedRun?.runId]);

  const applySampling = (next: SamplingSettings) => {
    setSampling(next);
    if (!sessionId) return;
    updateChatSession(sessionId, next)
      .then((updated) => onSessionUpdated?.(updated))
      .catch(() => {
        // The controls still apply to the next turn; only the default is unsaved.
      });
  };

  const runTurn = async (text: string, regenerate = false) => {
    if (!sessionId || busy) return;
    if (!regenerate && !text.trim()) return;

    setBusy(true);
    setError(null);
    setNote(null);
    setStats(null);

    const controller = new AbortController();
    abortRef.current = controller;

    const assistant = localMessage(sessionId, 'assistant', '');
    const assistantId = assistant.id;
    setMessages((previous) => {
      // The server deletes the old reply before regenerating; mirror that here.
      const kept = regenerate
        ? previous.slice(0, previous[previous.length - 1]?.role === 'assistant' ? -1 : undefined)
        : [...previous, localMessage(sessionId, 'user', text)];
      return [...kept, assistant];
    });
    if (!regenerate) setDraft('');

    let streamed = false;
    try {
      await streamChatReply(
        sessionId,
        text,
        {
          onMeta: (meta) => {
            const clipped: string[] = [];
            if (meta.dropped_messages > 0) {
              clipped.push(`${meta.dropped_messages} older message(s) dropped`);
            }
            if (meta.truncated_chars > 0) {
              clipped.push(`${meta.truncated_chars} characters trimmed`);
            }
            setNote(clipped.length ? `Context trimmed: ${clipped.join(', ')}.` : null);
          },
          onToken: (delta) => {
            streamed = true;
            setMessages((previous) =>
              previous.map((item) =>
                item.id === assistantId ? { ...item, content: item.content + delta } : item
              )
            );
          },
          onStats: setStats,
          onError: (detail) => setError(detail),
        },
        {
          sampling,
          regenerate,
          kernelRunId: attachedRun?.runId ?? null,
          signal: controller.signal,
        }
      );
    } catch (cause) {
      const aborted = cause instanceof Error && cause.name === 'AbortError';
      if (!aborted) {
        // A refused request never persisted the turn: keep the prompt editable.
        if (!streamed && !regenerate) setDraft(text);
        setError(
          cause instanceof Error ? cause.message : 'The reply could not be streamed.'
        );
      }
    } finally {
      abortRef.current = null;
      setBusy(false);
      // Re-read the persisted rows so a partial save or server-side id wins.
      try {
        setMessages(await fetchMessages(sessionId));
      } catch {
        // Keep what was streamed locally.
      }
      onTurnComplete?.();
    }
  };

  const stop = async () => {
    if (!sessionId) return;
    try {
      await stopChatReply(sessionId);
    } catch {
      // The abort below still ends the client side of the stream.
    }
    abortRef.current?.abort();
  };

  const send = () => void runTurn(draft, false);

  const lastIsAssistant =
    messages.length > 0 && messages[messages.length - 1].role === 'assistant';
  const disabled = !sessionId || busy;

  return (
    <div className="flex h-full min-w-0 flex-1 flex-col overflow-hidden bg-zinc-950">
      <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-2.5">
        <div className="min-w-0">
          <h2 className="truncate text-xs font-semibold uppercase tracking-wider text-zinc-300">
            {session?.title?.trim() || 'Thread'}
          </h2>
          <p className="truncate font-mono text-[10px] text-zinc-500">
            {modelName ?? 'no model loaded'}
            {sessionId ? ` · ${sessionId.slice(0, 8)}` : ''}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {stats && (
            <span className="font-mono text-[10px] text-zinc-500">
              {stats.generated_tokens ?? '—'} tok · {(stats.latency_ms / 1000).toFixed(2)} s
              {stats.tokens_per_second ? ` · ${stats.tokens_per_second} tok/s` : ''}
              {stats.stopped ? ' · stopped' : ''}
            </span>
          )}
          {lastIsAssistant && !busy && (
            <button
              onClick={() => void runTurn('', true)}
              disabled={!sessionId}
              title="Regenerate the last reply"
              className="flex items-center gap-1 rounded-md border border-zinc-700 px-2 py-1 text-[10px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
            >
              <RefreshCw className="h-3 w-3" />
              Regenerate
            </button>
          )}
        </div>
      </div>

      <div ref={scrollRef} className="flex-1 select-text space-y-3 overflow-y-auto px-4 py-4">
        {!sessionId && (
          <p className="text-xs leading-relaxed text-zinc-500">
            Load a registered model on the left to open a chat thread.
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
              {message.token_count ? ` · ${message.token_count} tok` : ''}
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

        {note && (
          <p className="font-mono text-[10px] text-amber-400/80">{note}</p>
        )}

        {error && (
          <div className="flex items-start gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-3 py-2 text-[11px] text-red-300">
            <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
            <span className="break-words">{error}</span>
          </div>
        )}
      </div>

      {attachedRun && (
        <div className="flex items-center justify-between gap-2 border-t border-zinc-800/80 bg-cyan-950/20 px-4 py-1.5 font-mono text-[10px] text-cyan-200">
          <span className="min-w-0 truncate" title={`run ${attachedRun.runId}`}>
            Measured run: {attachedRun.label}
            <span className="ml-1 text-cyan-600/80">({attachedRun.runId.slice(0, 8)})</span>
          </span>
          <button
            onClick={onClearAttachedRun}
            title="Detach this run"
            className="shrink-0 rounded px-1.5 text-cyan-400 hover:bg-cyan-900/40 hover:text-cyan-200"
          >
            ×
          </button>
        </div>
      )}

      <div className="border-t border-zinc-800/80 px-4 py-2">
        <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-zinc-500">
          <NumberSetting
            label="max tokens"
            value={sampling.max_new_tokens}
            min={1}
            max={8192}
            disabled={disabled}
            onChange={(value) =>
              setSampling((previous) => ({
                ...previous,
                max_new_tokens: value || previous.max_new_tokens,
              }))
            }
            onCommit={() => applySampling(sampling)}
          />
          <NumberSetting
            label="temp"
            value={sampling.temperature}
            min={0}
            max={2}
            step={0.05}
            disabled={disabled}
            onChange={(value) =>
              setSampling((previous) => ({ ...previous, temperature: value }))
            }
            onCommit={() => applySampling(sampling)}
          />
          <NumberSetting
            label="top_p"
            value={sampling.top_p}
            min={0.05}
            max={1}
            step={0.05}
            disabled={disabled}
            onChange={(value) =>
              setSampling((previous) => ({ ...previous, top_p: value }))
            }
            onCommit={() => applySampling(sampling)}
          />
          <span className="text-zinc-600">saved on this thread</span>
        </div>
      </div>

      <div className="border-t border-zinc-800/80 px-4 py-3">
        <div className="flex items-end gap-2">
          <textarea
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                send();
              }
            }}
            rows={2}
            disabled={disabled}
            placeholder={
              sessionId ? 'Ask the loaded model… (Enter to send)' : 'Load a model first'
            }
            className="min-h-[44px] flex-1 resize-none rounded-md border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-emerald-500/60 disabled:opacity-50"
          />
          {busy ? (
            <button
              onClick={() => void stop()}
              className="flex items-center gap-1.5 rounded-md border border-red-500/40 bg-red-950/40 px-3 py-2 text-xs font-semibold text-red-300 hover:bg-red-900/40"
            >
              <Square className="h-3.5 w-3.5" />
              Stop
            </button>
          ) : (
            <button
              onClick={send}
              disabled={disabled || !draft.trim()}
              className="flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
