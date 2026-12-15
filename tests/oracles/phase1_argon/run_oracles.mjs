import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const script = path.join(__dirname, 'generate_oracle.py');

const pythonCandidates = process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python'];
let ran = false;

for (const py of pythonCandidates) {
  const res = spawnSync(py, [script], { stdio: 'inherit' });
  if (res.error && /** @type {NodeJS.ErrnoException} */ (res.error).code === 'ENOENT') {
    continue;
  }
  ran = true;
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }
  break;
}

if (!ran) {
  console.error('Failed to locate python / python3 executable to generate Phase 1 oracle.');
  process.exit(1);
}

if (!existsSync(path.join(__dirname, 'ref_data.json'))) {
  console.error('Oracle generator exited without writing ref_data.json.');
  process.exit(1);
}
