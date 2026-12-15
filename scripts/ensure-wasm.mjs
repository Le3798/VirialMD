#!/usr/bin/env node
/**
 * Ensures the Rust/WASM bundles (`packages/wasm-io/pkg` & `packages/wasm-analysis/pkg`)
 * exist before launching the Vite dev server (`pnpm dev`).
 * On subsequent runs when both `pkg/` outputs already exist, exits immediately (<20 ms).
 */

import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const targets = [
  {
    pkgName: '@virialmd/wasm-io',
    entry: path.join(rootDir, 'packages/wasm-io/pkg/virialmd_wasm_io.js'),
  },
  {
    pkgName: '@virialmd/wasm-analysis',
    entry: path.join(rootDir, 'packages/wasm-analysis/pkg/virialmd_wasm_analysis.js'),
  },
];

for (const target of targets) {
  if (existsSync(target.entry)) continue;
  console.log(`[VirialMD] Building missing WASM bundle for ${target.pkgName}...`);
  const res = spawnSync('pnpm', ['--filter', target.pkgName, 'build:wasm'], {
    cwd: rootDir,
    stdio: 'inherit',
    shell: process.platform === 'win32',
  });
  if (res.status !== 0) {
    console.error(
      `[VirialMD] Failed to build ${target.pkgName}. Ensure Rust (rustup target add wasm32-unknown-unknown) and wasm-pack are installed.`,
    );
    process.exit(res.status ?? 1);
  }
}
