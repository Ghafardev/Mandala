import { describe, expect, it } from 'vitest';
import {
  buildTelemetryContext,
  gpuThresholds,
  shouldLogThreshold,
  thresholdMessages,
} from '../telemetry';

const gpu = (overrides: Record<string, unknown> = {}) => ({
  name: 'AMD Instinct MI300X',
  arch: 'gfx942',
  gpu_utilization: 88,
  vram_percent: 40,
  temp_edge_c: 61,
  temp_junction_c: 72,
  power_watts: 400,
  power_cap_watts: 750,
  ...overrides,
});

const frame = (devices: unknown[], timestamp = '2026-01-01T00:00:00Z') =>
  ({ timestamp, backend: 'rocm', gpus: devices }) as any;

describe('gpuThresholds', () => {
  it('reports nothing while every reading is inside its range', () => {
    expect(gpuThresholds(gpu() as any)).toEqual({
      vramHigh: false,
      edgeHot: false,
      powerCapped: false,
    });
  });

  it('flags the high VRAM, hot edge and power-cap readings', () => {
    expect(
      gpuThresholds(gpu({ vram_percent: 96, temp_edge_c: 91, power_watts: 750 }) as any)
    ).toEqual({ vramHigh: true, edgeHot: true, powerCapped: true });
  });

  it('never treats a 0 sensor value as a crossing', () => {
    expect(
      gpuThresholds(
        gpu({ vram_percent: 0, temp_edge_c: 0, power_watts: 0, power_cap_watts: 0 }) as any
      )
    ).toEqual({ vramHigh: false, edgeHot: false, powerCapped: false });
  });

  it('names only the crossed thresholds', () => {
    const messages = thresholdMessages({ vramHigh: true, edgeHot: false, powerCapped: true });

    expect(messages.map((entry) => entry.key)).toEqual(['vramHigh', 'powerCapped']);
    expect(messages[0].message).toMatch(/VRAM/);
  });
});

describe('shouldLogThreshold', () => {
  it('logs once per cooldown and records the time', () => {
    const logged: Record<string, number> = {};
    const start = 1_700_000_000_000;

    expect(shouldLogThreshold('vramHigh', logged, start)).toBe(true);
    expect(shouldLogThreshold('vramHigh', logged, start + 30_000)).toBe(false);
    expect(shouldLogThreshold('vramHigh', logged, start + 61_000)).toBe(true);
  });
});

describe('buildTelemetryContext', () => {
  it('returns null until a frame arrives', () => {
    expect(buildTelemetryContext(null, [])).toBeNull();
  });

  it('says so when the backend reports no GPU at all', () => {
    expect(buildTelemetryContext(frame([]), [])).toMatchObject({
      backend: 'rocm',
      gpu: null,
    });
  });

  it('takes peaks from the retained window and keeps measured values', () => {
    const latest = frame([gpu({ vram_percent: 50 })]);
    const history = [frame([gpu({ vram_percent: 30 })]), latest];

    const context = buildTelemetryContext(latest, history) as any;

    expect(context.gpu.vram_percent).toBe(50);
    expect(context.peaks_in_history_window.vram_percent).toBe(50);
    expect(context.peaks_in_history_window.temp_edge_c).toBe(61);
    expect(context.measured_at).toBe('2026-01-01T00:00:00Z');
  });

  it('reports unavailable sensors as null instead of 0', () => {
    const context = buildTelemetryContext(
      frame([gpu({ temp_edge_c: 0, power_watts: 0 })]),
      []
    ) as any;

    expect(context.gpu.temp_edge_c).toBeNull();
    expect(context.gpu.power_watts).toBeNull();
  });
});
