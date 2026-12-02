import type { TelemetryPayload } from '../types';

/**
 * Dev-only fake frames: a MI300X running two training jobs plus a profiler.
 * Shapes match what `main-api.py` broadcasts, including a process whose VRAM the
 * driver refused to report (`vram_used_gb: null`), so the panel is exercised
 * without a GPU present.
 */
const frame = (
  overrides: { vramPercent: number; util: number; temperature: number; power: number },
  timestamp: number
): TelemetryPayload => ({
  detected: true,
  is_emulated: false,
  backend: 'rocm',
  driver: 'ROCm 6.2.1',
  timestamp,
  gpus: [
    {
      id: '0',
      name: 'AMD Instinct MI300X',
      arch: 'gfx942',
      compute_units: 304,
      stream_processors: 19456,
      matrix_cores: '1216',
      vram_used_gb: Number(((overrides.vramPercent / 100) * 192).toFixed(2)),
      vram_total_gb: 192,
      vram_percent: overrides.vramPercent,
      gpu_utilization: overrides.util,
      memory_bandwidth_util: 61.2,
      hbm_peak_bandwidth_tbs: 5.3,
      temp_edge_c: overrides.temperature,
      temp_junction_c: overrides.temperature + 8.4,
      temp_hbm_c: 0,
      power_watts: overrides.power,
      power_cap_watts: 750,
      fan_speed_rpm: 0,
      pcie_link: 'PCIe 5.0 x16',
      infinity_fabric_bandwidth_gbps: 896,
      status: 'OK',
      hsa_node: 'node 0',
      spec_source: 'product_spec',
    },
  ],
  cpu: {
    specs: {
      cpu_model: 'AMD EPYC 9654 96-Core Processor',
      physical_cores: 96,
      total_cores: 192,
      frequency_mhz: 3700,
    },
    status: {
      overall_utilization: 63.4,
      per_core_utilization: [
        12, 84, 78, 41, 9, 66, 74, 22, 18, 55, 61, 30, 8, 95, 88, 44, 27, 63, 70, 19, 11, 72, 58,
        35, 6, 49, 82, 24, 15, 90, 67, 51,
      ],
      load_average: [122.4, 118.7, 96.2],
    },
  },
  processes: {
    available: true,
    source: 'rocm-smi --showpids',
    note: null,
    items: [
      { pid: 41873, name: 'python train_llama3_70b.py --fsdp', gpu_id: '0', vram_used_gb: 71.42 },
      {
        pid: 22019,
        name: 'python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.1-70B',
        gpu_id: '0',
        vram_used_gb: 48.07,
      },
      {
        pid: 5511,
        name: 'torchrun --nproc_per_node=8 finetune.py',
        gpu_id: '0',
        vram_used_gb: 21.3,
      },
      { pid: 9034, name: 'rocprof --stats', gpu_id: '0', vram_used_gb: null },
    ],
  },
});

const SAMPLES = [
  { vramPercent: 74.2, util: 81.3, temperature: 68.1, power: 552 },
  { vramPercent: 76.8, util: 88.9, temperature: 69.4, power: 578 },
  { vramPercent: 77.4, util: 92.5, temperature: 71.2, power: 611 },
  { vramPercent: 75.9, util: 74.2, temperature: 70.3, power: 596 },
  { vramPercent: 77.1, util: 90.7, temperature: 70.8, power: 604 },
  { vramPercent: 78.6, util: 96.4, temperature: 72.6, power: 638 },
  { vramPercent: 77.8, util: 87.1, temperature: 71.9, power: 617 },
  { vramPercent: 76.4, util: 69.8, temperature: 69.7, power: 583 },
];

/** Enough history for the sparklines, ending on the current frame. */
export const fakeTelemetryHistory: TelemetryPayload[] = SAMPLES.map((sample, index) =>
  frame(sample, Date.now() - (SAMPLES.length - index) * 1000)
);

export const fakeTelemetryFrame: TelemetryPayload =
  fakeTelemetryHistory[fakeTelemetryHistory.length - 1];
