import React from 'react';
import {
    Cpu,
    Sparkles,
    Activity,
    Play,
    Plus,
    RotateCcw,
    Boxes,
    History,
    UserRound,
} from 'lucide-react';
import {
    copilotStatusLabel,
    type CopilotStatus,
    type LoadedModelSummary,
    type RuntimeCapabilityState,
} from '../lib/api';

interface HeaderProps {
    activeView?: 'workflow' | '3d-mandala' | 'chat';
    onToggleView?: (view: 'workflow' | '3d-mandala' | 'chat') => void;
    onRunKernel?: () => void;
    isCompiling?: boolean;
    isCopilotOpen?: boolean;
    onToggleCopilot?: () => void;
    isTelemetryOpen?: boolean;
    onToggleTelemetry?: () => void;
    onResetNodes?: () => void;
    onAddModel?: () => void;
    onOpenTaskHistory?: () => void;
    onOpenAccount?: () => void;
    runtimeCapability?: RuntimeCapabilityState | null;
    copilotStatus?: CopilotStatus | null;
    loadedModel?: LoadedModelSummary | null;
}

export const Header: React.FC<HeaderProps> = ({
    activeView = 'workflow',
    onToggleView,
    onRunKernel,
    isCompiling = false,
    isCopilotOpen = true,
    onToggleCopilot,
    isTelemetryOpen = true,
    onToggleTelemetry,
    onResetNodes,
    onAddModel,
    onOpenTaskHistory,
    onOpenAccount,
    runtimeCapability,
    copilotStatus,
    loadedModel,
}) => {
    const backend = runtimeCapability?.backend ?? 'cpu';
    const statusLabel =
        runtimeCapability?.status === 'available'
            ? backend === 'rocm'
                ? 'AMD ROCm Active'
                : backend === 'cuda'
                    ? 'CUDA Active'
                    : 'GPU Ready'
            : backend === 'cpu'
                ? 'CPU-Only Mode'
                : 'GPU Unavailable';

    const copilotLabel = copilotStatusLabel(copilotStatus);
    const copilotLive = copilotStatus?.source === 'pydantic_ai_ollama';
    const copilotTitle =
        copilotStatus?.detail ?? 'Waiting for /api/v1/copilot/status';

    const statusColor =
        runtimeCapability?.status === 'available'
            ? backend === 'rocm'
                ? 'border-emerald-500/30 bg-emerald-950/40 text-emerald-400'
                : 'border-cyan-500/30 bg-cyan-950/40 text-cyan-400'
            : 'border-amber-500/30 bg-amber-950/40 text-amber-400';

    return (
        <header className="flex h-14 w-full items-center justify-between border-b border-zinc-800/80 bg-zinc-950/95 px-4 backdrop-blur-md select-none z-30 font-sans">
            {/*b Left: Brand, Title, Status Indicators */}
            <div className="flex items-center gap-3.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-zinc-900 border border-zinc-700/60 shadow-inner">
                   <Cpu className="h-4 w-4 text-emerald-400" />
                </div>

                <div className="flex items-center gap-3">
                    <h1 className="text-sm font-bold tracking-wider text-zinc-100 uppercase">
            MANDALA DASHBOARD
          </h1>

          <div className={`flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono font-medium shadow-sm ${statusColor}`}>
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-current"></span>
            </span>
            <span>[{statusLabel}]</span>
          </div>

          {/* Model indicator reflects the runtime that actually answers. */}
          <div
            className="hidden lg:flex items-center gap-1.5 rounded-full border border-zinc-700/60 bg-zinc-900/80 px-2.5 py-0.5 text-[11px] font-mono text-zinc-300"
            title={copilotTitle}
          >
            <Sparkles className={`h-3 w-3 ${copilotLive ? 'text-cyan-400' : 'text-amber-400'}`} />
            <span className="text-zinc-400">LLM:</span>
            <span className={`font-semibold ${copilotLive ? 'text-cyan-300' : 'text-amber-300'}`}>
              {copilotLabel}
            </span>
          </div>

          {/* The resident model, from /api/v1/health — not the Copilot runtime. */}
          <div
            className={`hidden xl:flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono ${
              loadedModel
                ? 'border-emerald-500/30 bg-emerald-950/40 text-emerald-300'
                : 'border-zinc-800 bg-zinc-900/80 text-zinc-500'
            }`}
            title={
              loadedModel
                ? `${loadedModel.adapter ?? loadedModel.engine ?? 'runtime'} · ${loadedModel.device ?? 'device unknown'}${
                    loadedModel.vram_used_gb ? ` · ${loadedModel.vram_used_gb} GB VRAM` : ''
                  }`
                : 'No model is resident; load one from the Model Chat view'
            }
          >
            <Boxes className="h-3 w-3" />
            <span className="text-zinc-400">Model:</span>
            <span className="max-w-[12rem] truncate font-semibold">
              {loadedModel?.display_name ?? 'none loaded'}
            </span>
          </div>
        </div>
      </div>

      {/* Center: Obsidian-inspired View Switcher [ 🎛️ Workflow & Telemetry View | ☸️ 3D Mandala View ] */}
      {onToggleView && (
        <div className="flex items-center rounded-xl bg-zinc-900/90 p-1 border border-zinc-800/80 shadow-inner">
          <button
            onClick={() => onToggleView('workflow')}
            className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
              activeView === 'workflow'
                ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60 font-semibold'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/40'
            }`}
            title="Switch to 2D Workflow Canvas & Telemetry Dashboard"
          >
            <span>🎛️</span>
            <span className="hidden sm:inline">Workflow &amp; Telemetry View</span>
            <span className="sm:hidden">Workflow</span>
          </button>

          <button
            onClick={() => onToggleView('3d-mandala')}
            className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
              activeView === '3d-mandala'
                ? 'bg-gradient-to-r from-amber-500/20 to-orange-500/20 border border-amber-500/50 text-amber-200 shadow-sm font-semibold'
                : 'text-zinc-400 hover:text-amber-300 hover:bg-zinc-800/40'
            }`}
            title="Switch to Interactive 3D Mandala Radial Graph View"
          >
            <span>☸️</span>
            <span className="hidden sm:inline">3D Mandala View</span>
            <span className="sm:hidden">3D Mandala</span>
          </button>

          <button
            onClick={() => onToggleView('chat')}
            className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition-all ${
              activeView === 'chat'
                ? 'bg-cyan-500/15 border border-cyan-500/40 text-cyan-200 shadow-sm font-semibold'
                : 'text-zinc-400 hover:text-cyan-300 hover:bg-zinc-800/40'
            }`}
            title="Chat with the loaded model"
          >
            <span>💬</span>
            <span className="hidden sm:inline">Model Chat</span>
            <span className="sm:hidden">Chat</span>
          </button>
        </div>
      )}

      {/* Right: Actions & Panel Toggles */}
      <div className="flex items-center gap-2">
        {onOpenTaskHistory && (
          <button
            onClick={onOpenTaskHistory}
            title="What this studio recorded: model loads, chats and kernel runs"
            className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5 text-xs text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition"
          >
            <History className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">History</span>
          </button>
        )}

        {onAddModel && (
          <button
            onClick={onAddModel}
            title="Register a model (Hugging Face, local path, or GGUF upload)"
            className="flex items-center gap-1.5 rounded-md border border-emerald-500/30 bg-emerald-950/30 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-900/40 transition"
          >
            <Plus className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Add Model</span>
          </button>
        )}

        {onResetNodes && (
          <button
            onClick={onResetNodes}
            title="Reset Canvas Layout"
            className="hidden sm:flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/80 px-2.5 py-1.5 text-xs text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset Canvas</span>
          </button>
        )}

        {onRunKernel && (
          <button
            onClick={onRunKernel}
            disabled={isCompiling}
            className="flex items-center gap-1.5 rounded-md bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 shadow-md shadow-emerald-950/50 hover:bg-emerald-500 active:scale-95 transition disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <Play className="h-3.5 w-3.5 fill-zinc-950" />
            <span>{isCompiling ? 'Running ROCm...' : 'Run Kernel'}</span>
          </button>
        )}

        {onToggleTelemetry && (
          <button
            onClick={onToggleTelemetry}
            className={`flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-mono transition ${
              isTelemetryOpen
                ? 'border-emerald-500/40 bg-emerald-950/30 text-emerald-300'
                : 'border-zinc-800 bg-zinc-900/60 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
            }`}
          >
            <Activity className="h-3.5 w-3.5 text-emerald-400" />
            <span className="hidden sm:inline">Telemetry</span>
          </button>
        )}

        {onToggleCopilot && (
          <button
            onClick={onToggleCopilot}
            className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-medium transition ${
              isCopilotOpen
                ? 'border-cyan-500/40 bg-cyan-950/40 text-cyan-200 shadow-sm'
                : 'border-zinc-800 bg-zinc-900/60 text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            <span>Mandala Copilot</span>
          </button>
        )}

        {onOpenAccount && (
          <button
            onClick={onOpenAccount}
            title="Account & password"
            aria-label="Account & password"
            className="flex items-center justify-center rounded-md border border-zinc-800 bg-zinc-900/80 p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 transition"
          >
            <UserRound className="h-4 w-4" />
          </button>
        )}
      </div>
    </header>
  );
};
