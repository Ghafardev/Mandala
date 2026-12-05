import { describe, expect, it } from 'vitest';
import { parseTaskTelemetry, type TaskHistoryRow } from '../tasks';

const row = (telemetry_json: string | null): TaskHistoryRow => ({
  id: 'task-1',
  user_id: 'admin',
  task_type: 'KERNEL_EXECUTION',
  input_source: 'canvas',
  output_artifact: 'run-1',
  execution_mode: 'ROCm',
  status: 'SUCCESS',
  execution_time_ms: 12.5,
  telemetry_json,
  created_at: '2026-01-01 00:00:00',
});

describe('parseTaskTelemetry', () => {
  it('returns the stored object', () => {
    expect(parseTaskTelemetry(row('{"verified":true,"max_absolute_error":0.001}'))).toEqual({
      verified: true,
      max_absolute_error: 0.001,
    });
  });

  it('returns an empty object when the row has no telemetry', () => {
    expect(parseTaskTelemetry(row(null))).toEqual({});
  });

  it('returns an empty object for damaged or non-object JSON', () => {
    expect(parseTaskTelemetry(row('{not json'))).toEqual({});
    expect(parseTaskTelemetry(row('[1,2,3]'))).toEqual({});
  });
});
