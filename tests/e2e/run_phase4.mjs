#!/usr/bin/env node
/**
 * Phase 4 End-to-End Orchestrator (`pnpm test:phase4`):
 *   1. Runs Rust unit tests (`cargo test`) & builds WASM bundles (`wasm-pack`) for
 *      `@virialmd/wasm-analysis` and `@virialmd/wasm-io`
 *   2. Generates real local `MDAnalysis 2.9.0` reference oracle (`ref_phase4_mda.json`)
 *   3. Launches `apps/web` Vite server #1 (`127.0.0.1:5174`) with ZERO Cloudflare/B2/AI env vars
 *      (for Gate 1 MDAnalysis parity, Gate 2 10k-atom >= 60 FPS benchmark, Gate 3A Local-First E2E)
 *   4. Launches `wrangler dev --local --var AI_MOCK_MODE:1` (`127.0.0.1:8788`) +
 *      `apps/web` Vite server #2 (`127.0.0.1:5175`) proxying `/api` (for Gate 3B AI Copilot proxy)
 *   5. Executes `playwright test tests/e2e/phase4.spec.ts` asynchronously
 *   6. Cleanly tears down all spawned servers and temp D1 state on exit
 */

import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const webDir = path.join(rootDir, 'apps/web');
const workerDir = path.join(rootDir, 'apps/worker');

const LOCAL_WEB_PORT = Number(process.env.VIRIALMD_P4_LOCAL_PORT ?? '5174');
const CLOUD_WEB_PORT = Number(process.env.VIRIALMD_P4_CLOUD_PORT ?? '5175');
const WORKER_PORT = Number(process.env.VIRIALMD_P4_WORKER_PORT ?? '8788');

const LOCAL_WEB_URL = `http://127.0.0.1:${LOCAL_WEB_PORT}`;
const CLOUD_WEB_URL = `http://127.0.0.1:${CLOUD_WEB_PORT}`;
const WORKER_URL = `http://127.0.0.1:${WORKER_PORT}`;

function runChecked(cmd, args, cwd = rootDir, extraEnv = {}) {
  const res = spawnSync(cmd, args, {
    cwd,
    stdio: 'inherit',
    shell: process.platform === 'win32',
    env: { ...process.env, ...extraEnv },
  });
  if (res.status !== 0) {
    throw new Error(`Command failed (${res.status}): ${cmd} ${args.join(' ')}`);
  }
}

function runAsyncChecked(cmd, args, cwd = rootDir, extraEnv = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      cwd,
      stdio: 'inherit',
      shell: process.platform === 'win32',
      env: { ...process.env, ...extraEnv },
    });
    child.on('error', reject);
    child.on('exit', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`Command failed (${code}): ${cmd} ${args.join(' ')}`));
    });
  });
}

function killProcessTree(child) {
  if (!child || child.exitCode !== null || !child.pid) return;
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
  } else {
    try {
      process.kill(-child.pid, 'SIGTERM');
    } catch {
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
    }
  }
}

function drainLogs(proc, label) {
  const logs = [];
  const onChunk = (chunk) => {
    const s = chunk.toString();
    logs.push(s);
    if (logs.length > 200) logs.shift();
    if (process.env.VIRIALMD_DEBUG_P4 === '1') process.stdout.write(`[${label}] ${s}`);
  };
  proc.stdout?.on('data', onChunk);
  proc.stderr?.on('data', onChunk);
  return logs;
}

async function waitForHttpOk(url, timeoutMs = 45_000, logs = []) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = '';
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
      lastErr = `HTTP ${res.status}`;
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
    await new Promise((r) => setTimeout(r, 350));
  }
  throw new Error(`Timed out waiting for ${url} (${lastErr})\n${logs.join('')}`);
}

async function main() {
  // 1. Rust tests + WASM builds for wasm-analysis & wasm-io
  console.log('[Phase 4] Running Rust tests & building @virialmd/wasm-analysis + @virialmd/wasm-io...');
  runChecked('pnpm', ['--filter', '@virialmd/wasm-analysis', 'test:rust']);
  runChecked('pnpm', ['--filter', '@virialmd/wasm-analysis', 'build:wasm']);
  runChecked('pnpm', ['--filter', '@virialmd/wasm-io', 'test:rust']);
  runChecked('pnpm', ['--filter', '@virialmd/wasm-io', 'build:wasm']);

  // 2. Generate real local MDAnalysis 2.9.0 oracle
  console.log('[Phase 4] Generating real MDAnalysis 2.9.0 reference oracle...');
  runChecked('node', ['tests/oracles/phase4_analysis/run_oracles.mjs']);

  const d1Dir = mkdtempSync(path.join(os.tmpdir(), 'virialmd-d1-p4-'));
  const procs = [];

  try {
    // 3. Start ZERO-CLOUD `apps/web` Vite server (explicitly strips all cloud/B2/AI/proxy env vars!)
    const zeroCloudEnv = { ...process.env };
    for (const k of [
      'VIRIALMD_API_PROXY_TARGET',
      'AI_API_URL',
      'AI_API_KEY',
      'B2_ENDPOINT',
      'B2_ACCESS_KEY_ID',
      'B2_SECRET_ACCESS_KEY',
      'JWT_SECRET',
    ]) {
      delete zeroCloudEnv[k];
    }
    zeroCloudEnv.VIRIALMD_WEB_PORT = String(LOCAL_WEB_PORT);

    console.log(`[Phase 4] Starting Zero-Cloud workbench server at ${LOCAL_WEB_URL}...`);
    const localWeb = spawn(
      'pnpm',
      ['exec', 'vite', '--host', '127.0.0.1', '--port', String(LOCAL_WEB_PORT), '--strictPort'],
      {
        cwd: webDir,
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: process.platform === 'win32',
        detached: process.platform !== 'win32',
        env: zeroCloudEnv,
      },
    );
    procs.push(localWeb);
    const localLogs = drainLogs(localWeb, 'web-local');
    await waitForHttpOk(LOCAL_WEB_URL, 30_000, localLogs);

    // 4. Start `wrangler dev --local` with `AI_MOCK_MODE=1` + proxied `apps/web` server for Gate 3B
    console.log(`[Phase 4] Starting wrangler dev (AI_MOCK_MODE=1) at ${WORKER_URL}...`);
    const wranglerProc = spawn(
      'wrangler',
      [
        'dev',
        '--local',
        '--ip',
        '127.0.0.1',
        '--port',
        String(WORKER_PORT),
        '--persist-to',
        d1Dir,
        '--show-interactive-dev-session=false',
        '--var',
        'JWT_SECRET:virialmd-phase4-local-secret',
        '--var',
        `ALLOWED_ORIGIN:${CLOUD_WEB_URL}`,
        '--var',
        'AI_MOCK_MODE:1',
      ],
      {
        cwd: workerDir,
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: process.platform === 'win32',
        detached: process.platform !== 'win32',
        env: { ...process.env, CI: '1' },
      },
    );
    procs.push(wranglerProc);
    const wranglerLogs = drainLogs(wranglerProc, 'wrangler');
    await waitForHttpOk(`${WORKER_URL}/api/health`, 45_000, wranglerLogs);

    console.log(`[Phase 4] Starting AI-proxied workbench server at ${CLOUD_WEB_URL}...`);
    const cloudWeb = spawn(
      'pnpm',
      ['exec', 'vite', '--host', '127.0.0.1', '--port', String(CLOUD_WEB_PORT), '--strictPort'],
      {
        cwd: webDir,
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: process.platform === 'win32',
        detached: process.platform !== 'win32',
        env: {
          ...process.env,
          VIRIALMD_WEB_PORT: String(CLOUD_WEB_PORT),
          VIRIALMD_API_PROXY_TARGET: WORKER_URL,
        },
      },
    );
    procs.push(cloudWeb);
    const cloudLogs = drainLogs(cloudWeb, 'web-cloud');
    await waitForHttpOk(CLOUD_WEB_URL, 30_000, cloudLogs);

    // 5. Run Playwright Phase 4 test suite asynchronously
    console.log('[Phase 4] Running Playwright Phase 4 verification gates...');
    await runAsyncChecked(
      'pnpm',
      ['exec', 'playwright', 'test', 'tests/e2e/phase4.spec.ts', ...process.argv.slice(2)],
      rootDir,
      {
        VIRIALMD_SKIP_HARNESS_SERVER: '1',
        VIRIALMD_WEB_LOCAL_URL: LOCAL_WEB_URL,
        VIRIALMD_WEB_CLOUD_AI_URL: CLOUD_WEB_URL,
      },
    );
  } finally {
    for (const p of procs) {
      killProcessTree(p);
    }
    try {
      rmSync(d1Dir, { recursive: true, force: true });
    } catch {
      // Ignore Windows file-lock races
    }
  }
}

main().catch((err) => {
  console.error('[Phase 4 Runner Error]', err);
  process.exit(1);
});
