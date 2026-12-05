import { readSse } from './sse';

const DEFAULT_BACKEND_URL =
  (typeof window !== 'undefined' && (window as any).__MANDALA_BACKEND_URL) ||
  (typeof import.meta !== 'undefined' && (import.meta as any).env?.VITE_BACKEND_URL) ||
  'http://localhost:8000';

function backendToWs(base: string) {
  try {
    const url = new URL(base);
    const proto = url.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${url.host}/ws/gpu-telemetry`;
  } catch {
    return 'ws://localhost:8000/ws/gpu-telemetry';
  }
}

export const DEFAULT_BACKEND = DEFAULT_BACKEND_URL;

export interface RuntimeCapabilityState {
  status: 'available' | 'unavailable' | 'failed';
  backend: 'cpu' | 'cuda' | 'rocm';
  triton_available: boolean;
  execution_environment?: string | null;
  device_name?: string | null;
  device_arch?: string | null;
  diagnostic?: string | null;
  ready_for_execution?: boolean;
}

export interface LoadedModelSummary {
  model_id: string;
  display_name: string;
  engine?: string;
  adapter?: string;
  device?: string;
  vram_used_gb?: number | null;
  loaded_at?: string;
}

/** The resident model `/api/v1/health` reports, or null when nothing is loaded. */
export async function fetchLoadedModel(): Promise<LoadedModelSummary | null> {
  try {
    const response = await fetchWithBackendFallback('/api/v1/health');
    if (!response.ok) return null;
    const payload = await response.json();
    return payload.loaded_model ?? null;
  } catch {
    return null;
  }
}

export async function fetchRuntimeCapability(): Promise<RuntimeCapabilityState | null> {
  try {
    const response = await fetchWithBackendFallback('/api/v1/health');
    if (!response.ok) {
      return null;
    }
    const payload = await response.json();
    return payload.runtime_capability ?? payload;
  } catch {
    return null;
  }
}

export interface CopilotStatus {
  agent_configured: boolean;
  model: string;
  endpoint: string;
  reachable: boolean;
  model_available: boolean | null;
  source: 'pydantic_ai_ollama' | 'pydantic_ai_rule_engine';
  detail: string;
}

/** Human label for the runtime that actually answers Copilot requests. */
export function copilotStatusLabel(status: CopilotStatus | null | undefined): string {
  if (!status) return 'Checking runtime…';
  if (status.source === 'pydantic_ai_ollama') return `${status.model} (Local)`;
  return 'Rule engine (no LLM)';
}

export async function fetchCopilotStatus(): Promise<CopilotStatus | null> {
  try {
    const response = await fetchWithBackendFallback('/api/v1/copilot/status');
    if (!response.ok) return null;
    return (await response.json()) as CopilotStatus;
  } catch {
    return null;
  }
}

export interface CopilotTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  diagnosis: Record<string, unknown> | null;
  source: string | null;
  created_at: string | null;
}

/** This account's persisted Copilot turns, oldest first. */
export async function fetchCopilotHistory(limit = 20): Promise<CopilotTurn[]> {
  const response = await fetchWithBackendFallback(
    `/api/v1/copilot/history?limit=${limit}`,
    { credentials: 'include' }
  );
  if (!response.ok) return [];
  const payload = await response.json();
  return Array.isArray(payload?.messages) ? payload.messages : [];
}

/** The backend explains refusals (quota, allowlist) in `detail`; surface it. */
async function readResponseDetail(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    if (typeof payload?.detail === 'string') return payload.detail;
  } catch {
    // Fall through to the status text.
  }
  return `Copilot request failed (HTTP ${response.status})`;
}

export interface CopilotStreamMeta {
  model?: string;
  endpoint?: string;
}

export interface CopilotDiagnosisEvent {
  source?: string;
  diagnosis: Record<string, unknown>;
  notice?: string;
}

export interface CopilotStreamHandlers {
  /** The runtime about to be asked; it does not claim who will answer. */
  onMeta?: (meta: CopilotStreamMeta) => void;
  /** Only the diagnosis fields produced so far. */
  onPartial?: (diagnosis: Record<string, unknown>) => void;
  /** The model failed; the rule-engine diagnosis follows in `onDone`. */
  onNotice?: (detail: string) => void;
  onDone: (event: CopilotDiagnosisEvent) => void;
}

/** POST one Copilot turn and repaint as its diagnosis fields arrive. */
export async function streamCopilotDiagnosis(
  body: {
    message: string;
    conversation_history?: { role: string; content: string }[];
    current_kernel_context?: unknown;
  },
  handlers: CopilotStreamHandlers
): Promise<void> {
  const response = await fetchWithBackendFallback('/api/v1/copilot/stream', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(await readResponseDetail(response));
  }
  if (!response.body) {
    throw new Error('The Copilot backend returned no stream.');
  }

  let answered = false;
  for await (const { event, data } of readSse(response.body)) {
    if (event === 'meta') {
      handlers.onMeta?.(data ?? {});
    } else if (event === 'partial') {
      handlers.onPartial?.(data?.diagnosis ?? {});
    } else if (event === 'notice') {
      handlers.onNotice?.(data?.detail ?? 'The local model did not answer.');
    } else if (event === 'done') {
      answered = true;
      handlers.onDone(data as CopilotDiagnosisEvent);
    }
  }

  if (!answered) {
    throw new Error('The Copilot stream ended without a diagnosis.');
  }
}

export function canAttemptKernelExecution(
  capability: RuntimeCapabilityState | null | undefined,
  targetArch?: string
): boolean {
  if (!capability || capability.status !== 'available') return false;
  if (capability.backend === 'cpu' || capability.triton_available === false) return false;

  const arch = (targetArch || '').toLowerCase();
  if (capability.backend === 'cuda' && arch.startsWith('gfx')) return false;
  if (capability.backend === 'rocm' && arch.startsWith('sm')) return false;

  return true;
}

export async function fetchWithBackendFallback(
  endpoint: string,
  options: RequestInit = {}
): Promise<Response> {
  const targetUrl = `${DEFAULT_BACKEND_URL}${endpoint}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2000);

  // The 2s timer controls the hop to the configured backend; a caller's own
  // signal (Stop, unmount) must still be able to abort the request.
  const external = options.signal;
  const forwardAbort = () => controller.abort();
  if (external) {
    if (external.aborted) controller.abort();
    else external.addEventListener('abort', forwardAbort, { once: true });
  }

  try {
    return await fetch(targetUrl, { ...options, signal: controller.signal });
  } catch {
    // local backend unavailable; fall through to relative fetch for local dev
  } finally {
    clearTimeout(timer);
    external?.removeEventListener?.('abort', forwardAbort);
  }

  return fetch(endpoint, options);
}

export function createTelemetryWebSocket(
  onMessage: (data: any) => void,
  onStatusChange: (status: 'connected' | 'connecting' | 'disconnected', url: string) => void
): () => void {
  let ws: WebSocket | null = null;
  let isCleanedUp = false;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;

  const tryConnect = () => {
    if (isCleanedUp) return;

    const target = backendToWs(DEFAULT_BACKEND_URL);
    onStatusChange('connecting', target);

    try {
      ws = new WebSocket(target);
    } catch {
      onStatusChange('disconnected', target);
      if (!isCleanedUp) {
        retryTimer = setTimeout(tryConnect, 3000);
      }
      return;
    }

    ws.onopen = () => {
      onStatusChange('connected', target);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        onMessage(data);
      } catch (error) {
        console.error('Failed to parse telemetry packet', error);
      }
    };

    ws.onerror = () => {
      onStatusChange('disconnected', target);
    };

    ws.onclose = () => {
      onStatusChange('disconnected', target);
      if (!isCleanedUp) {
        retryTimer = setTimeout(tryConnect, 3000);
      }
    };
  };

  tryConnect();

  return () => {
    isCleanedUp = true;
    if (retryTimer) clearTimeout(retryTimer);
    if (ws) {
      ws.close();
      ws = null;
    }
  };
}
