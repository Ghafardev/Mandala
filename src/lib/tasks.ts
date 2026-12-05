import { fetchWithBackendFallback } from './api';

/** One row of `GET /api/tasks/history`, exactly as `task_history.list_tasks` returns it. */
export interface TaskHistoryRow {
  id: string;
  user_id: string | null;
  task_type: string;
  input_source: string | null;
  output_artifact: string | null;
  execution_mode: string | null;
  status: 'PENDING' | 'SUCCESS' | 'FAILED' | string;
  execution_time_ms: number | null;
  telemetry_json: string | null;
  created_at: string | null;
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    if (typeof payload?.detail === 'string') return payload.detail;
  } catch {
    // Fall through to the status text.
  }
  return `Request failed with status ${response.status}.`;
}

/** The caller's recorded work (their own rows plus ownerless system events). */
export async function fetchTaskHistory(): Promise<TaskHistoryRow[]> {
  const response = await fetchWithBackendFallback('/api/tasks/history', {
    credentials: 'include',
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

/** Parse the stored telemetry JSON; a row with no telemetry yields `{}`. */
export function parseTaskTelemetry(row: TaskHistoryRow): Record<string, unknown> {
  if (!row.telemetry_json) return {};
  try {
    const parsed = JSON.parse(row.telemetry_json);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}
