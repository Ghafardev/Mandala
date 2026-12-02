import { fetchWithBackendFallback } from './api';
import { readSse } from './sse';

export interface ChatSession {
  id: string;
  model_id: string | null;
  title: string | null;
  system_prompt: string | null;
  created_at: string | null;
  updated_at: string | null;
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

export interface ChatStats {
  generated_tokens: number | null;
  latency_ms: number;
  tokens_per_second: number | null;
}

export interface ChatStreamHandlers {
  onToken?: (text: string) => void;
  onStats?: (stats: ChatStats) => void;
  onError?: (detail: string) => void;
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

export async function createChatSession(modelId: string): Promise<ChatSession> {
  const response = await fetchWithBackendFallback('/api/v1/chat/sessions', {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_id: modelId }),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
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
  handlers: ChatStreamHandlers = {}
): Promise<void> {
  const response = await fetchWithBackendFallback(`/api/v1/chat/${sessionId}/stream`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  });
  if (!response.ok) throw new Error(await readError(response));
  if (!response.body) throw new Error('The backend returned no stream.');

  for await (const { event, data } of readSse(response.body)) {
    if (event === 'token') handlers.onToken?.(data?.text ?? '');
    else if (event === 'stats') handlers.onStats?.(data as ChatStats);
    else if (event === 'error') handlers.onError?.(data?.detail ?? 'Generation failed.');
  }
}
