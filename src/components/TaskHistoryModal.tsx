import React, { useEffect, useState } from 'react';
import { AlertTriangle, History, Loader2, X } from 'lucide-react';
import {
  fetchTaskHistory,
  parseTaskTelemetry,
  type TaskHistoryRow,
} from '../lib/tasks';

interface TaskHistoryModalProps {
  opened: boolean;
  onClose: () => void;
}

const STATUS_STYLES: Record<string, string> = {
  SUCCESS: 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300',
  FAILED: 'border-red-500/40 bg-red-950/40 text-red-300',
  PENDING: 'border-amber-500/40 bg-amber-950/40 text-amber-300',
};

function formatDuration(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

/** SQLite writes `YYYY-MM-DD HH:MM:SS` in UTC. */
function formatWhen(createdAt: string | null): string {
  if (!createdAt) return '—';
  return `${createdAt.slice(0, 10)} ${createdAt.slice(11, 19)} UTC`;
}

function telemetrySummary(row: TaskHistoryRow): string {
  const telemetry = parseTaskTelemetry(row);
  return Object.entries(telemetry)
    .slice(0, 4)
    .map(([key, value]) => `${key}=${typeof value === 'string' ? value : JSON.stringify(value)}`)
    .join(' · ');
}

export const TaskHistoryModal: React.FC<TaskHistoryModalProps> = ({ opened, onClose }) => {
  const [rows, setRows] = useState<TaskHistoryRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!opened) return;
    let active = true;
    setLoading(true);
    setError(null);
    fetchTaskHistory()
      .then((history) => {
        if (active) setRows(history);
      })
      .catch((cause) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : 'Could not read task history.');
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [opened]);

  if (!opened) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-cyan-400" />
            <div>
              <h2 className="text-sm font-semibold tracking-wide text-zinc-100">
                Task history
              </h2>
              <p className="text-[11px] text-zinc-500">
                Rows this studio actually recorded: your runs and chats, plus system model events.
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

        <div className="flex-1 overflow-y-auto px-5 py-3">
          {error && (
            <div className="mb-3 flex items-start gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-3 py-2 text-xs text-red-300">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span className="break-words">{error}</span>
            </div>
          )}

          {loading && (
            <div className="flex items-center gap-2 text-[11px] text-zinc-500">
              <Loader2 className="h-3 w-3 animate-spin" /> Reading history…
            </div>
          )}

          {!loading && !error && rows.length === 0 && (
            <p className="text-[11px] leading-relaxed text-zinc-500">
              Nothing recorded yet. Model loads, chat replies and kernel runs appear here after
              they happen.
            </p>
          )}

          <ul className="space-y-2">
            {rows.map((row) => {
              const details = telemetrySummary(row);
              return (
                <li
                  key={row.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-900/40 px-3 py-2"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs text-zinc-100">{row.task_type}</span>
                        <span
                          className={`rounded-full border px-1.5 py-0.5 font-mono text-[10px] ${
                            STATUS_STYLES[row.status] ?? 'border-zinc-700 text-zinc-400'
                          }`}
                        >
                          {row.status}
                        </span>
                        {row.execution_mode && (
                          <span className="font-mono text-[10px] text-zinc-500">
                            {row.execution_mode}
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500" title={row.input_source ?? ''}>
                        {formatWhen(row.created_at)} · {formatDuration(row.execution_time_ms)}
                        {row.input_source ? ` · ${row.input_source}` : ''}
                      </div>
                      {details && (
                        <div className="mt-1 break-words font-mono text-[10px] text-zinc-600">
                          {details}
                        </div>
                      )}
                    </div>
                    {row.output_artifact && (
                      <span
                        className="max-w-[12rem] shrink-0 truncate font-mono text-[10px] text-zinc-400"
                        title={row.output_artifact}
                      >
                        {row.output_artifact}
                      </span>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </div>
  );
};
