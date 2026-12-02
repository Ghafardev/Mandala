#!/usr/bin/env node
/**
 * One command for the whole dev loop: the FastAPI engine and the Vite host.
 *
 * The API is started first and must answer `/api/v1/health` before the UI comes
 * up, so the browser never renders against a dead engine. A backend that dies on
 * startup (bad import, port already taken) reports here instead of surfacing later
 * as a proxy 502 that looks like a UI bug.
 *
 * Both children share this process's stdout/stderr, so their logs interleave in
 * one terminal, and Ctrl+C stops both. Ports come from the same variables the
 * servers themselves read — `MANDALA_HOST`/`MANDALA_PORT` for the API, `PORT` for
 * the UI — and the UI's proxy target is set from the API port this command chose,
 * so the pair cannot drift apart.
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(fileURLToPath(new URL('.', import.meta.url)), '..');
const TSX_CLI = path.join(ROOT, 'node_modules', 'tsx', 'dist', 'cli.mjs');
const HEALTH_TIMEOUT_MS = 60_000;
const HEALTH_POLL_MS = 250;

const children = [];
let stopping = false;

function fail(message) {
  console.error(`\n[dev] ${message}\n`);
  stopAll();
  process.exitCode = 1;
}

function stop(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  if (process.platform === 'win32') {
    // uvicorn and tsx can own child processes; kill the tree so nothing is left
    // holding 8000 or 3000 after Ctrl+C.
    spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
  } else {
    child.kill('SIGTERM');
  }
}

function stopAll() {
  if (stopping) return;
  stopping = true;
  for (const child of children) stop(child);
}

/** Resolves true when something is already listening on host:port. */
function portInUse(host, port) {
  return new Promise((resolve) => {
    const socket = net.connect({ host, port });
    const settle = (inUse) => {
      socket.destroy();
      resolve(inUse);
    };
    socket.setTimeout(500);
    socket.once('connect', () => settle(true));
    socket.once('timeout', () => settle(false));
    socket.once('error', () => settle(false));
  });
}

function requirePort(variable, fallback) {
  const raw = process.env[variable]?.trim();
  if (!raw) return fallback;
  const value = Number(raw);
  // `PORT=0` means "unset": server.ts has always read it that way, and hosted
  // environments export it. A typo must still fail loudly, so only 0 falls back.
  if (value === 0) return fallback;
  if (!Number.isInteger(value) || value < 1 || value > 65535) {
    throw new Error(`${variable} must be a port number (got ${JSON.stringify(raw)}).`);
  }
  return value;
}

function resolvePython() {
  const configured = process.env.MANDALA_PYTHON?.trim();
  if (configured) return configured;
  const venv =
    process.platform === 'win32'
      ? path.join(ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(ROOT, '.venv', 'bin', 'python');
  if (existsSync(venv)) return venv;
  return process.platform === 'win32' ? 'python' : 'python3';
}

/** Waits until the engine answers, or explains why it never did. */
async function waitForHealth(backend, healthUrl) {
  const deadline = Date.now() + HEALTH_TIMEOUT_MS;
  while (Date.now() < deadline) {
    if (backend.exitCode !== null) {
      return `the API exited with code ${backend.exitCode} before answering ${healthUrl}`;
    }
    try {
      const response = await fetch(healthUrl, { signal: AbortSignal.timeout(2000) });
      if (response.ok) return null;
    } catch {
      // Not listening yet, or still importing.
    }
    await new Promise((resolve) => setTimeout(resolve, HEALTH_POLL_MS));
  }
  return `the API did not answer ${healthUrl} within ${HEALTH_TIMEOUT_MS} ms`;
}

async function main() {
  if (!existsSync(TSX_CLI)) {
    throw new Error('tsx is missing — run `npm install` before `npm run dev`.');
  }

  const apiHost = process.env.MANDALA_HOST?.trim() || '127.0.0.1';
  const loopback = apiHost === '0.0.0.0' || apiHost === '::' ? '127.0.0.1' : apiHost;
  const apiPort = requirePort('MANDALA_PORT', 8000);
  const uiPort = requirePort('PORT', 3000);
  const apiOrigin = `http://${loopback}:${apiPort}`;
  const healthUrl = `${apiOrigin}/api/v1/health`;

  const taken = [];
  if (await portInUse(loopback, apiPort)) taken.push(`MANDALA_PORT ${apiPort}`);
  if (await portInUse('127.0.0.1', uiPort)) taken.push(`PORT ${uiPort}`);
  if (taken.length > 0) {
    throw new Error(
      `${taken.join(' and ')} already in use — stop the stale process, or set another port.`
    );
  }

  const python = resolvePython();
  console.log(`[dev] API  ${path.basename(python)} main-api.py -> ${apiOrigin}`);
  const backend = spawn(python, ['main-api.py'], {
    cwd: ROOT,
    stdio: 'inherit',
    env: { ...process.env, MANDALA_HOST: apiHost, MANDALA_PORT: String(apiPort) },
  });
  children.push(backend);

  const unhealthy = await waitForHealth(backend, healthUrl);
  if (unhealthy !== null) throw new Error(unhealthy);

  // The proxy target is this command's API, not whatever MANDALA_API_URL said:
  // the two servers are started together, so they must agree.
  console.log(`[dev] UI   server.ts -> http://127.0.0.1:${uiPort}`);
  const ui = spawn(process.execPath, [TSX_CLI, 'server.ts'], {
    cwd: ROOT,
    stdio: 'inherit',
    env: { ...process.env, PORT: String(uiPort), MANDALA_API_URL: apiOrigin },
  });
  children.push(ui);

  for (const [name, child] of [
    ['API', backend],
    ['UI', ui],
  ]) {
    child.on('exit', (code) => {
      if (!stopping) fail(`${name} stopped (code ${code ?? 'signal'}) — shutting the other down.`);
    });
    child.on('error', (error) => {
      if (!stopping) fail(`${name} could not start: ${error.message}`);
    });
  }

  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(signal, () => {
      console.log(`\n[dev] ${signal} — stopping.`);
      stopAll();
    });
  }
}

main().catch((error) => fail(error instanceof Error ? error.message : String(error)));
