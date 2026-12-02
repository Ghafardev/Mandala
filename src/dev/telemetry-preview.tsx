import React from 'react';
import ReactDOM from 'react-dom/client';
import '../index.css';
import { TelemetryPanel } from '../components/TelemetryPanel';
import { fakeTelemetryFrame, fakeTelemetryHistory } from './telemetry-fixture';

/**
 * Dev-only entry (`/telemetry-preview.html`): renders the real telemetry panel
 * from `telemetry-fixture.ts` so GPU-dependent blocks can be inspected on a
 * host without a GPU. Not part of the production bundle.
 */
const logs = [
  '[TRITON] Compiling gemm_fp16_128x256x64 for gfx942 ...',
  '[DISPATCH] 1024 blocks x 256 threads, LDS 48 KiB',
  '[METRICS] 78.7% of peak TFLOPS (612 W, 71.2 °C edge)',
  '[THRESHOLD] Power at the enforced cap (throttling risk).',
  '[ROCm-HSA] agent 0: gfx942, 192 GiB HBM3 visible',
];

const Panel: React.FC<{ title: string; className?: string }> = ({ title, className }) => (
  <section className="w-full">
    <h2 className="border-y border-zinc-800 bg-zinc-900 px-4 py-1 font-mono text-[10px] text-zinc-400">
      {title}
    </h2>
    <TelemetryPanel
      logs={logs}
      telemetry={fakeTelemetryFrame}
      history={fakeTelemetryHistory}
      connectionStatus="connected"
      connectedUrl="ws://localhost:8000/ws/gpu-telemetry"
      className={className}
    />
  </section>
);

const Preview: React.FC = () => (
  <div className="flex min-h-screen w-screen flex-col bg-zinc-950 font-sans text-zinc-100">
    <p className="px-4 py-2 font-mono text-[11px] text-zinc-500">
      dev fixture · fake MI300X frame · no backend · panel left column = 384px (md:w-96)
    </p>
    <Panel title="as shipped: expanded panel is a fixed 288px (h-72), card scrolls" />
    <Panel title="natural height (h-auto), for inspecting what the card contains" className="!h-auto" />
  </div>
);

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Preview />
  </React.StrictMode>
);
