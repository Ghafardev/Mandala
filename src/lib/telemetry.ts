import type { GpuTelemetry, TelemetryPayload } from '../types';

/** Frames kept client-side: at the 1 Hz sampler this is the last minute. */
export const TELEMETRY_HISTORY_LIMIT = 60;

/** Do not repeat the same threshold log line more often than this. */
const THRESHOLD_COOLDOWN_MS = 60_000;

export interface TelemetryThresholds {
  vramHigh: boolean;
  edgeHot: boolean;
  powerCapped: boolean;
}

export type ThresholdKey = keyof TelemetryThresholds;

const THRESHOLD_MESSAGES: Record<ThresholdKey, string> = {
  vramHigh: 'VRAM above 95%',
  edgeHot: 'Edge temperature above 90 °C',
  powerCapped: 'Power at the enforced cap (throttling risk)',
};

const finite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** Thresholds are derived from reported readings only; zeros never trigger. */
export function gpuThresholds(
  gpu: GpuTelemetry | null | undefined
): TelemetryThresholds {
  const vram = finite(gpu?.vram_percent);
  const edge = finite(gpu?.temp_edge_c);
  const power = finite(gpu?.power_watts);
  const cap = finite(gpu?.power_cap_watts);
  return {
    vramHigh: vram !== null && vram > 95,
    edgeHot: edge !== null && edge > 90,
    powerCapped: power !== null && cap !== null && cap > 0 && power >= cap * 0.98,
  };
}

export function thresholdMessages(
  thresholds: TelemetryThresholds
): { key: ThresholdKey; message: string }[] {
  return (Object.keys(THRESHOLD_MESSAGES) as ThresholdKey[])
    .filter((key) => thresholds[key])
    .map((key) => ({ key, message: THRESHOLD_MESSAGES[key] }));
}

/** Returns true when this event may be logged now, and records the time. */
export function shouldLogThreshold(
  key: string,
  lastLoggedAt: Record<string, number>,
  now = Date.now()
): boolean {
  const last = lastLoggedAt[key] ?? 0;
  if (now - last < THRESHOLD_COOLDOWN_MS) {
    return false;
  }
  lastLoggedAt[key] = now;
  return true;
}

/**
 * Compact, measured telemetry snapshot for the Copilot request. It includes the
 * latest readings, the peaks seen in the retained window, and which thresholds
 * are currently crossed — no estimated or spec values are presented as readings.
 */
export function buildTelemetryContext(
  latest: TelemetryPayload | null,
  history: TelemetryPayload[]
): Record<string, unknown> | null {
  if (!latest) {
    return null;
  }

  const gpu = latest.gpus?.[0];
  if (!gpu) {
    return {
      backend: latest.backend ?? 'unknown',
      gpu: null,
      note: 'No GPU readings are being reported by this backend.',
    };
  }

  const samples = history
    .map((frame) => frame.gpus?.[0])
    .filter((sample): sample is GpuTelemetry => Boolean(sample));

  const peak = (pick: (sample: GpuTelemetry) => number): number | null => {
    const values = samples
      .map(pick)
      .filter((value) => Number.isFinite(value));
    return values.length > 0 ? Math.max(...values) : null;
  };

  return {
    backend: latest.backend ?? 'unknown',
    gpu: {
      name: gpu.name,
      arch: gpu.arch,
      spec_source: gpu.spec_source ?? null,
      gpu_utilization: gpu.gpu_utilization,
      vram_percent: gpu.vram_percent,
      temp_edge_c: gpu.temp_edge_c,
      temp_junction_c: gpu.temp_junction_c,
      power_watts: gpu.power_watts,
      power_cap_watts: gpu.power_cap_watts,
    },
    peaks_in_history_window: {
      vram_percent: peak((sample) => sample.vram_percent),
      temp_edge_c: peak((sample) => sample.temp_edge_c),
      power_watts: peak((sample) => sample.power_watts),
    },
    thresholds: gpuThresholds(gpu),
    measured_at: latest.timestamp,
  };
}
