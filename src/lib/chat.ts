import { fetchWithBackendFallback } from './api';
import { readSse } from './sse';

export interface ChatSession {
  id: string;
  user_id: string | null;
  model_id: string | null;
  title: string | null;
  system_prompt: string | null;
  max_new_tokens: number | null;
  temperature: number | null;
  top_p: number | null;
  created_at: string | null;
  updated_at: string | null;
  message_count: number | null;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  role: 'system' | 'user' | 'assistant';
  content: string;
  token_count: number | null;
  latency_ms: number | null;
  created_at: string | null;
}

export interface SamplingSettings {
  max_new_tokens: number;
  temperature: number;
  top_p: number;
}

/** Mirrors GenerationRequest's defaults on the backend. */
export const DEFAULT_SAMPLING: SamplingSettings = {
  max_new_tokens: 256,
  temperature: 0.7,
  top_p: 0.9,
};

export interface ChatStats {
  generated_tokens: number | null;
  latency_ms: number;
  tokens_per_second: number | null;
  stopped?: boolean;
}

/** A recorded kernel run the next turn should reason about. */
export interface KernelRunRef {
  runId: string;
  label: string;
}

export interface ChatMeta {
  session_id: string;
  model_id: string;
  display_name: string;
  adapter: string;
  device: string;
  max_new_tokens: number;
  temperature: number;
  top_p: number;
  prompt_tokens: number | null;
  dropped_messages: number;
  truncated_chars: number;
  regenerated: boolean;
  kernel_run_id: string | null;
}

export interface ChatStreamHandlers {
  onMeta?: (meta: ChatMeta) => void;
  onToken?: (text: string) => void;
  onStats?: (stats: ChatStats) => void;
  onError?: (detail: string) => void;
}

export interface ChatStreamOptions {
  sampling?: SamplingSettings;
  regenerate?: boolean;
  kernelRunId?: string | null;
  signal?: AbortSignal;
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    const detail = payload?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      return detail.map((item: any) => item?.msg ?? JSON.stringify(item)).join('; ');
    }
  } catch {
    // Fall through to the status text.
  }
  return `Request failed with status ${response.status}.`;
}

function jsonRequest(method: string, body?: unknown): RequestInit {
  return {
    method,
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  };
}

export async function createChatSession(modelId: string): Promise<ChatSession> {
  const response = await fetchWithBackendFallback(
    '/api/v1/chat/sessions',
    jsonRequest('POST', { model_id: modelId })
  );
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function listChatSessions(modelId?: string): Promise<ChatSession[]> {
  const query = modelId ? `?model_id=${encodeURIComponent(modelId)}` : '';
  const response = await fetchWithBackendFallback(`/api/v1/chat/sessions${query}`, {
    credentials: 'include',
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function updateChatSession(
  sessionId: string,
  patch: Partial<Pick<ChatSession, 'title' | 'system_prompt'>> & Partial<SamplingSettings>
): Promise<ChatSession> {
  const response = await fetchWithBackendFallback(
    `/api/v1/chat/${sessionId}`,
    jsonRequest('PATCH', patch)
  );
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export async function deleteChatSession(sessionId: string): Promise<void> {
  const response = await fetchWithBackendFallback(`/api/v1/chat/${sessionId}`, {
    method: 'DELETE',
    credentials: 'include',
  });
  if (!response.ok) throw new Error(await readError(response));
}

/** Ask the backend to end the in-flight reply at its next token. */
export async function stopChatReply(sessionId: string): Promise<void> {
  const response = await fetchWithBackendFallback(
    `/api/v1/chat/${sessionId}/stop`,
    jsonRequest('POST', {})
  );
  if (!response.ok) throw new Error(await readError(response));
}

export async function fetchMessages(sessionId: string): Promise<ChatMessage[]> {
  const response = await fetchWithBackendFallback(
    `/api/v1/chat/${sessionId}/messages`,
    { credentials: 'include' }
  );
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

/** POST one turn and dispatch its SSE events. Resolves when the stream ends. */
export async function streamChatReply(
  sessionId: string,
  message: string,
  handlers: ChatStreamHandlers = {},
  options: ChatStreamOptions = {}
): Promise<void> {
  const body: Record<string, unknown> = { message };
  if (options.regenerate) body.regenerate = true;
  if (options.kernelRunId) body.kernel_run_id = options.kernelRunId;
  if (options.sampling) Object.assign(body, options.sampling);

  const response = await fetchWithBackendFallback(
    `/api/v1/chat/${sessionId}/stream`,
    { ...jsonRequest('POST', body), signal: options.signal }
  );
  if (!response.ok) throw new Error(await readError(response));
  if (!response.body) throw new Error('The backend returned no stream.');

  for await (const { event, data } of readSse(response.body)) {
    if (event === 'meta') handlers.onMeta?.(data as ChatMeta);
    else if (event === 'token') handlers.onToken?.(data?.text ?? '');
    else if (event === 'stats') handlers.onStats?.(data as ChatStats);
    else if (event === 'error') handlers.onError?.(data?.detail ?? 'Generation failed.');
  }
}
