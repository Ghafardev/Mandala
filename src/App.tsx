import React, { useState, useCallback, useEffect, useMemo, useRef } from 'react';
import { Header } from './components/Header';
import { NodeCanvas } from './components/NodeCanvas';
import { TelemetryPanel } from './components/TelemetryPanel';
import { CopilotSidebar } from './components/CopilotSidebar';
import { Mandala3DGraphView } from './components/mandala3d/Mandala3DGraphView';
import { EnvironmentStatusBanner } from './components/EnvironmentStatusBanner';
import { AddModelModal } from './components/models/AddModelModal';
import { TaskHistoryModal } from './components/TaskHistoryModal';
import { AccountModal } from './components/AccountModal';
import { ChatView } from './components/chat/ChatView';
import {
  copilotStatusLabel,
  createTelemetryWebSocket,
  fetchCopilotStatus,
  fetchLoadedModel,
  fetchRuntimeCapability,
  type CopilotStatus,
  type LoadedModelSummary,
  type RuntimeCapabilityState,
} from './lib/api';
import type { KernelRunRef } from './lib/chat';
import type { ModelRecord } from './lib/models';
import {
  TELEMETRY_HISTORY_LIMIT,
  buildTelemetryContext,
  gpuThresholds,
  shouldLogThreshold,
  thresholdMessages,
} from './lib/telemetry';
import type { TelemetryPayload } from './types';

export default function App() {
  const [activeView, setActiveView] = useState<'workflow' | '3d-mandala' | 'chat'>(
    'workflow'
  );
  const [isCompiling, setIsCompiling] = useState(false);
  const [isCopilotOpen, setIsCopilotOpen] = useState(true);
  const [isTelemetryOpen, setIsTelemetryOpen] = useState(true);
  const [isAddModelOpen, setIsAddModelOpen] = useState(false);
  const [isTaskHistoryOpen, setIsTaskHistoryOpen] = useState(false);
  const [isAccountOpen, setIsAccountOpen] = useState(false);
  const [externalPrompt, setExternalPrompt] = useState<string | null>(null);
  const [attachedKernelRun, setAttachedKernelRun] = useState<KernelRunRef | null>(null);
  const [runtimeCapability, setRuntimeCapability] = useState<RuntimeCapabilityState | null>(null);
  const [copilotStatus, setCopilotStatus] = useState<CopilotStatus | null>(null);
  const [loadedModel, setLoadedModel] = useState<LoadedModelSummary | null>(null);
  const [gpuTelemetry, setGpuTelemetry] = useState<TelemetryPayload | null>(null);
  const [telemetryStatus, setTelemetryStatus] = useState<
    'connected' | 'connecting' | 'disconnected'
  >('connecting');
  const [telemetryUrl, setTelemetryUrl] = useState<string>('');
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetryPayload[]>([]);
  const lastThresholdAt = useRef<Record<string, number>>({});

  const [logs, setLogs] = useState<string[]>([
    `[SYS-INIT] Mandala Low-Code ROCm Studio booting.`,
    `[DEVICE] Waiting for runtime capability check from the backend API.`,
    `[TRITON] Execution gates will remain closed until the environment is verified.`,
    `[LLM] Probing the Copilot runtime (model reachability is not assumed).`,
    `[3D-MANDALA] Sacred Geometry Graph Engine initialized.`,
  ]);

  const addLogMessage = useCallback((msg: string) => {
    const timestamp = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    setLogs((prev) => [...prev, `[${timestamp}] ${msg}`]);
  }, []);

  // A measured kernel run the next chat turn should reason about.
  const handleAskAboutRun = useCallback(
    (run: KernelRunRef) => {
      setAttachedKernelRun(run);
      setActiveView('chat');
      addLogMessage(
        `[CHAT] Attached measured kernel run ${run.runId.slice(0, 8)} to the next prompt.`
      );
    },
    [addLogMessage]
  );

  const handleClearLogs = useCallback(() => {
    setLogs([`[CLEAR] Terminal buffer reset at ${new Date().toLocaleTimeString()}`]);
  }, []);

  const handleTelemetryFrame = useCallback(
    (frame: TelemetryPayload) => {
      setGpuTelemetry(frame);
      setTelemetryHistory((previous) => [
        ...previous.slice(-(TELEMETRY_HISTORY_LIMIT - 1)),
        frame,
      ]);

      const now = Date.now();
      for (const event of thresholdMessages(gpuThresholds(frame.gpus?.[0]))) {
        if (shouldLogThreshold(event.key, lastThresholdAt.current, now)) {
          addLogMessage(`[THRESHOLD] ${event.message}.`);
        }
      }
    },
    [addLogMessage]
  );

  useEffect(() => {
    let active = true;
    fetchRuntimeCapability().then((capability) => {
      if (active) {
        setRuntimeCapability(capability);
        if (capability) {
          addLogMessage(
            `[RUNTIME] ${capability.backend.toUpperCase()} backend detected (${capability.execution_environment || 'unknown'}); execution ${capability.status === 'available' ? 'enabled' : 'blocked'}.`
          );
        }
      }
    });
    return () => {
      active = false;
    };
  }, [addLogMessage]);

  // The header badge follows the resident model, which changes outside this view.
  useEffect(() => {
    let active = true;
    const refresh = () => {
      fetchLoadedModel().then((model) => {
        if (active) setLoadedModel(model);
      });
    };
    refresh();
    const timer = window.setInterval(refresh, 10_000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetchCopilotStatus().then((status) => {
      if (!active) return;
      setCopilotStatus(status);
      if (!status) {
        addLogMessage('[LLM] Copilot status unavailable: the backend did not answer.');
        return;
      }
      const label = copilotStatusLabel(status);
      addLogMessage(
        status.source === 'pydantic_ai_ollama'
          ? `[LLM] Copilot ready: ${label} — ${status.detail}`
          : `[LLM] Copilot in ${label} mode — ${status.detail}`
      );
    });
    return () => {
      active = false;
    };
  }, [addLogMessage]);

  useEffect(() => {
    const cleanup = createTelemetryWebSocket(
      handleTelemetryFrame,
      (status, url) => {
        setTelemetryStatus(status);
        setTelemetryUrl(url);
      }
    );
    return cleanup;
  }, [handleTelemetryFrame]);

  const telemetryContext = useMemo(
    () => buildTelemetryContext(gpuTelemetry, telemetryHistory),
    [gpuTelemetry, telemetryHistory]
  );

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-zinc-950 font-sans text-zinc-100 select-none">
      <Header
        activeView={activeView}
        onToggleView={setActiveView}
        isCompiling={isCompiling}
        isCopilotOpen={isCopilotOpen}
        onToggleCopilot={() => setIsCopilotOpen(!isCopilotOpen)}
        isTelemetryOpen={isTelemetryOpen}
        onToggleTelemetry={() => setIsTelemetryOpen(!isTelemetryOpen)}
        onAddModel={() => setIsAddModelOpen(true)}
        onOpenTaskHistory={() => setIsTaskHistoryOpen(true)}
        onOpenAccount={() => setIsAccountOpen(true)}
        runtimeCapability={runtimeCapability}
        copilotStatus={copilotStatus}
        loadedModel={loadedModel}
      />

      <AddModelModal
        opened={isAddModelOpen}
        onClose={() => setIsAddModelOpen(false)}
        onRegistered={(model: ModelRecord) =>
          addLogMessage(
            `[MODELS] Registered ${model.display_name} (${model.engine}, ${model.est_vram_gb ?? '—'} GB est., state=${model.state}).`
          )
        }
      />

      <TaskHistoryModal
        opened={isTaskHistoryOpen}
        onClose={() => setIsTaskHistoryOpen(false)}
      />

      <AccountModal opened={isAccountOpen} onClose={() => setIsAccountOpen(false)} />

      <EnvironmentStatusBanner runtimeCapability={runtimeCapability} telemetry={gpuTelemetry} />

      {/* Main Viewport Container with Smooth Transition */}
      <div className="flex flex-1 overflow-hidden relative">
        {activeView === 'workflow' ? (
          /* Workflow View (NodeCanvas 2D + Telemetry) */
          <div className="flex-1 flex flex-col h-full w-full overflow-hidden">
            <main className="flex-1 relative h-full w-full overflow-hidden">
              <NodeCanvas
                onLogMessage={addLogMessage}
                onAskAboutRun={handleAskAboutRun}
                isCompiling={isCompiling}
                setIsCompiling={setIsCompiling}
                runtimeCapability={runtimeCapability}
              />
            </main>

            {/* 3. TelemetryPanel.tsx (in Workflow View) */}
            {isTelemetryOpen && (
              <TelemetryPanel
                logs={logs}
                onClearLogs={handleClearLogs}
                telemetry={gpuTelemetry}
                history={telemetryHistory}
                connectionStatus={telemetryStatus}
                connectedUrl={telemetryUrl}
              />
            )}
          </div>
        ) : activeView === '3d-mandala' ? (
          /* 3D Mandala Graph View Page */
          <div className="flex-1 relative h-full w-full overflow-hidden animate-in fade-in zoom-in-95 duration-200">
            <Mandala3DGraphView
              onLogMessage={addLogMessage}
              isCompiling={isCompiling}
              runtimeCapability={runtimeCapability}
            />
          </div>
        ) : (
          /* Model Chat: registered models, load/unload, one thread */
          <div className="relative h-full w-full overflow-hidden">
            <ChatView
              onLogMessage={addLogMessage}
              attachedRun={attachedKernelRun}
              onClearAttachedRun={() => setAttachedKernelRun(null)}
            />
          </div>
        )}

        {/* 4. CopilotSidebar.tsx (Accessible in both views) */}
        <CopilotSidebar
          isOpen={isCopilotOpen}
          onClose={() => setIsCopilotOpen(false)}
          externalPrompt={externalPrompt}
          onClearExternalPrompt={() => setExternalPrompt(null)}
          copilotStatus={copilotStatus}
          runtimeCapability={runtimeCapability}
          telemetryContext={telemetryContext}
        />
      </div>
    </div>
  );
}
