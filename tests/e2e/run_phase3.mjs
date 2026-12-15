#!/usr/bin/env node
/**
 * Phase 3 End-to-End Orchestrator (`pnpm test:phase3`):
 *   1. Runs Rust unit tests (`cargo test`) & builds WASM bundle (`wasm-pack`) in `packages/wasm-io`
 *   2. Ensures Phase 1 Argon oracle init snapshot exists (reuses if already generated)
 *   3. Launches the real SigV4-verifying local S3 server (`tests/local-s3/server.mjs`)
 *   4. Applies D1 SQL migrations (`apps/worker/migrations/0001_initial.sql`) to a fresh local D1 dir
 *   5. Starts `wrangler dev --local` wired to the local D1 + local S3 server
 *   6. Runs `playwright test tests/e2e/phase3.spec.ts` with Vite same-origin `/api` proxy
 *   7. Cleanly tears down `wrangler dev`, local S3 server, and temp D1 directory on exit
 */

import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createLocalS3Server } from '../local-s3/server.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '../..');
const workerDir = path.join(rootDir, 'apps/worker');

const S3_HOST = '127.0.0.1';
const S3_PORT = Number(process.env.VIRIALMD_S3_PORT ?? '9009');
const WORKER_HOST = '127.0.0.1';
const WORKER_PORT = Number(process.env.VIRIALMD_WORKER_PORT ?? '8787');
const HARNESS_PORT = Number(process.env.VIRIALMD_HARNESS_PORT ?? '4173');
const HARNESS_ORIGIN = `http://127.0.0.1:${HARNESS_PORT}`;

const S3_ACCESS_KEY_ID = 'virialmd-local-ak';
const S3_SECRET_ACCESS_KEY = 'virialmd-local-sk-0123456789abcdef';
const S3_REGION = 'us-west-004';
const S3_BUCKET = 'virialmd-local';
const JWT_SECRET = 'virialmd-phase3-local-jwt-secret-9a8b7c6d5e4f3a2b1c0d';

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

/** Async child-process runner so the Node event loop remains live to serve the local S3 server! */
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

async function waitForHttpOk(url, timeoutMs = 45_000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = '';
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
      lastErr = `HTTP ${res.status}`;
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
    await new Promise((r) => setTimeout(r, 400));
  }
  throw new Error(`Timed out waiting for ${url} (${lastErr})`);
}

async function main() {
  // 1. Rust unit tests + WASM build
  console.log('[Phase 3] Running Rust tests & building @virialmd/wasm-io...');
  runChecked('pnpm', ['--filter', '@virialmd/wasm-io', 'test:rust']);
  runChecked('pnpm', ['--filter', '@virialmd/wasm-io', 'build:wasm']);

  // 2. Ensure Phase 1 Argon oracle init snapshot exists (reuse if present)
  const p1RefInit = path.join(rootDir, 'tests/oracles/phase1_argon/ref_init.bin');
  if (!existsSync(p1RefInit)) {
    console.log('[Phase 3] Generating Phase 1 Argon snapshot for resume benchmarks...');
    runChecked('node', ['tests/oracles/phase1_argon/run_oracles.mjs']);
  }

  // 3. Start real SigV4-verifying local S3 server
  const { server: s3Server } = createLocalS3Server({
    accessKeyId: S3_ACCESS_KEY_ID,
    secretAccessKey: S3_SECRET_ACCESS_KEY,
    region: S3_REGION,
    bucket: S3_BUCKET,
    allowedOrigin: HARNESS_ORIGIN,
  });

  await new Promise((resolve, reject) => {
    s3Server.once('error', reject);
    s3Server.listen(S3_PORT, S3_HOST, () => resolve());
  });
  const s3Url = `http://${S3_HOST}:${S3_PORT}`;
  console.log(`[Phase 3] SigV4 local S3 server ready at ${s3Url}`);

  const d1PersistDir = mkdtempSync(path.join(os.tmpdir(), 'virialmd-d1-p3-'));
  let wranglerProc = null;

  try {
    // 4. Apply D1 SQL migrations locally
    console.log(`[Phase 3] Applying D1 SQL migrations to ${d1PersistDir}...`);
    runChecked(
      'wrangler',
      ['d1', 'migrations', 'apply', 'virialmd', '--local', '--persist-to', d1PersistDir],
      workerDir,
    );

    // 5. Start `wrangler dev --local`
    const workerUrl = `http://${WORKER_HOST}:${WORKER_PORT}`;
    console.log(`[Phase 3] Starting wrangler dev on ${workerUrl}...`);
    const wranglerArgs = [
      'dev',
      '--local',
      '--ip',
      WORKER_HOST,
      '--port',
      String(WORKER_PORT),
      '--persist-to',
      d1PersistDir,
      '--show-interactive-dev-session=false',
      '--var',
      `JWT_SECRET:${JWT_SECRET}`,
      '--var',
      `B2_ENDPOINT:${s3Url}`,
      '--var',
      `B2_REGION:${S3_REGION}`,
      '--var',
      `B2_BUCKET:${S3_BUCKET}`,
      '--var',
      `B2_ACCESS_KEY_ID:${S3_ACCESS_KEY_ID}`,
      '--var',
      `B2_SECRET_ACCESS_KEY:${S3_SECRET_ACCESS_KEY}`,
      '--var',
      `ALLOWED_ORIGIN:${HARNESS_ORIGIN}`,
      '--var',
      'AI_MOCK_MODE:true',
    ];

    wranglerProc = spawn('wrangler', wranglerArgs, {
      cwd: workerDir,
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32',
      detached: process.platform !== 'win32',
      env: { ...process.env, CI: '1' },
    });

    const workerLogs = [];
    wranglerProc.stdout?.on('data', (chunk) => {
      const s = chunk.toString();
      workerLogs.push(s);
      if (process.env.VIRIALMD_DEBUG_P3 === '1') process.stdout.write(`[wrangler] ${s}`);
    });
    wranglerProc.stderr?.on('data', (chunk) => {
      const s = chunk.toString();
      workerLogs.push(s);
      if (process.env.VIRIALMD_DEBUG_P3 === '1') process.stderr.write(`[wrangler:err] ${s}`);
    });

    try {
      const health = await waitForHttpOk(`${workerUrl}/api/health`, 45_000);
      console.log('[Phase 3] wrangler dev healthy:', health);
    } catch (err) {
      console.error('[Phase 3] wrangler dev failed to boot. Logs:\n' + workerLogs.join(''));
      throw err;
    }

    // 6. Run Playwright Phase 3 suite asynchronously so the event loop serves the local S3 server!
    console.log('[Phase 3] Executing Playwright Phase 3 verification gates...');
    const pwArgs = ['exec', 'playwright', 'test', 'tests/e2e/phase3.spec.ts', ...process.argv.slice(2)];
    await runAsyncChecked('pnpm', pwArgs, rootDir, {
      VIRIALMD_API_PROXY_TARGET: workerUrl,
      VIRIALMD_WORKER_URL: workerUrl,
      VIRIALMD_S3_URL: s3Url,
      VIRIALMD_HARNESS_PORT: String(HARNESS_PORT),
    });
  } finally {
    // 7. Clean teardown
    killProcessTree(wranglerProc);
    if (typeof s3Server.closeAllConnections === 'function') {
      s3Server.closeAllConnections();
    }
    await new Promise((resolve) => s3Server.close(() => resolve()));
    try {
      rmSync(d1PersistDir, { recursive: true, force: true });
    } catch {
      // Ignore Windows file-lock races on temp cleanup
    }
  }
}

main().catch((err) => {
  console.error('[Phase 3 Runner Error]', err);
  process.exit(1);
});
