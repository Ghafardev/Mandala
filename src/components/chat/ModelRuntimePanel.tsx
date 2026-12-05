import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, Loader2, Power, PowerOff, Trash2 } from 'lucide-react';
import {
  deleteModel,
  listModels,
  loadModel,
  unloadModel,
  type ModelRecord,
} from '../../lib/models';

interface ModelRuntimePanelProps {
  onReadyModelChange: (model: ModelRecord | null) => void;
}

const STATE_STYLES: Record<string, string> = {
  ready: 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300',
  loading: 'border-cyan-500/40 bg-cyan-950/40 text-cyan-300',
  unloading: 'border-cyan-500/40 bg-cyan-950/40 text-cyan-300',
  error: 'border-red-500/40 bg-red-950/40 text-red-300',
  registered: 'border-zinc-700/60 bg-zinc-900/80 text-zinc-400',
};

export const ModelRuntimePanel: React.FC<ModelRuntimePanelProps> = ({
  onReadyModelChange,
}) => {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [pendingId, setPendingId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setModels(await listModels());
      setError(null);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : 'Could not read the model registry.'
      );
    }
  }, []);

  useEffect(() => {
    let active = true;
    refresh().finally(() => {
      if (active) setLoading(false);
    });
    return () => {
      active = false;
    };
  }, [refresh]);

  const readyModel = models.find((model) => model.state === 'ready') ?? null;
  const readyId = readyModel?.id ?? null;
  useEffect(() => {
    onReadyModelChange(models.find((model) => model.id === readyId) ?? null);
  }, [readyId, models, onReadyModelChange]);

  const run = async (model: ModelRecord, action: 'load' | 'unload') => {
    setPendingId(model.id);
    setError(null);
    try {
      const info =
        action === 'load' ? await loadModel(model.id) : await unloadModel(model.id);
      setModels((previous) =>
        previous.map((item) =>
          item.id === model.id
            ? { ...item, state: info.state, last_error: info.last_error }
            : item
        )
      );
    } catch (cause) {
      const message =
        cause instanceof Error ? cause.message : 'The runtime refused the request.';
      await refresh();
      setError(message);
    } finally {
      setPendingId(null);
    }
  };

  const remove = async (model: ModelRecord) => {
    if (
      !window.confirm(
        `Remove ${model.display_name} from the registry?\n\nLoad or unload state is cleared for this entry.`
      )
    ) {
      return;
    }
    setPendingId(model.id);
    setError(null);
    try {
      await deleteModel(model.id);
      setModels((previous) => previous.filter((item) => item.id !== model.id));
    } catch (cause) {
      const message =
        cause instanceof Error ? cause.message : 'The runtime refused the deletion.';
      await refresh();
      setError(message);
    } finally {
      setPendingId(null);
    }
  };

  return (
    <div className="flex h-full w-80 shrink-0 flex-col overflow-hidden border-r border-zinc-800/80 bg-zinc-950/60">
      <div className="border-b border-zinc-800/80 px-4 py-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
          Registered models
        </h2>
        <p className="mt-1 text-[11px] text-zinc-500">
          Chat needs one model in the <span className="font-mono">ready</span> state.
        </p>
      </div>

      {error && (
        <div className="mx-3 mt-3 flex items-start gap-2 rounded-md border border-red-500/30 bg-red-950/30 px-2.5 py-2 text-[11px] text-red-300">
          <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
          <span className="break-words">{error}</span>
        </div>
      )}

      <div className="flex-1 overflow-y-auto px-3 py-3">
        {loading && (
          <div className="flex items-center gap-2 text-[11px] text-zinc-500">
            <Loader2 className="h-3 w-3 animate-spin" /> Reading the registry…
          </div>
        )}

        {!loading && models.length === 0 && (
          <p className="text-[11px] leading-relaxed text-zinc-500">
            No models registered yet. Use <span className="text-zinc-300">Add Model</span> in
            the header to register a local directory, a GGUF file, or a Hugging Face repo.
          </p>
        )}

        <ul className="space-y-2">
          {models.map((model) => {
            const busy = pendingId === model.id;
            const canLoad = model.state === 'registered' || model.state === 'error';
            return (
              <li
                key={model.id}
                className="rounded-lg border border-zinc-800 bg-zinc-900/40 px-3 py-2"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold text-zinc-100" title={model.display_name}>
                      {model.display_name}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-500" title={model.source_ref}>
                      {model.engine} · {model.est_vram_gb ?? '—'} GB est.
                    </div>
                  </div>
                  <span
                    className={`shrink-0 rounded-full border px-1.5 py-0.5 font-mono text-[10px] ${
                      STATE_STYLES[model.state] ?? STATE_STYLES.registered
                    }`}
                  >
                    {model.state}
                  </span>
                </div>

                {model.last_error && (
                  <p className="mt-1.5 break-words text-[10px] leading-snug text-red-300/90">
                    {model.last_error}
                  </p>
                )}

                <div className="mt-2 flex items-center justify-end gap-1.5">
                  {(model.state === 'registered' || model.state === 'error') && (
                    <button
                      onClick={() => remove(model)}
                      disabled={busy}
                      title="Remove this entry from the model registry"
                      className="flex items-center gap-1 rounded-md border border-zinc-800 px-2 py-1 text-[11px] text-zinc-500 hover:border-red-500/40 hover:bg-red-950/30 hover:text-red-300 disabled:opacity-50"
                    >
                      <Trash2 className="h-3 w-3" />
                      Delete
                    </button>
                  )}
                  {model.state === 'ready' ? (
                    <button
                      onClick={() => run(model, 'unload')}
                      disabled={busy}
                      className="flex items-center gap-1 rounded-md border border-zinc-700 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-50"
                    >
                      {busy ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <PowerOff className="h-3 w-3" />
                      )}
                      Unload
                    </button>
                  ) : (
                    <button
                      onClick={() => run(model, 'load')}
                      disabled={busy || !canLoad}
                      className="flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-950/30 px-2 py-1 text-[11px] text-emerald-300 hover:bg-emerald-900/40 disabled:opacity-50"
                    >
                      {busy ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <Power className="h-3 w-3" />
                      )}
                      {busy ? 'Loading…' : 'Load'}
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
};
