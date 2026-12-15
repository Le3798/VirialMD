#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pyScript = path.join(__dirname, 'generate_oracle.py');
const pyBin = process.platform === 'win32' ? 'python' : 'python3';

const res = spawnSync(pyBin, [pyScript], { stdio: 'inherit' });
if (res.status !== 0) {
  process.exit(res.status ?? 1);
}
