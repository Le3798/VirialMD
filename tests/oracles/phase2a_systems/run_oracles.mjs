import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const script = path.join(__dirname, 'generate_oracles.py');
const refJson = path.join(__dirname, 'ref_phase2a.json');

// Skip expensive regeneration only when VIRIALMD_REUSE_ORACLE=1 and artifact exists
if (process.env.VIRIALMD_REUSE_ORACLE === '1' && existsSync(refJson)) {
  console.log('[Oracle Phase 2a] Reusing existing ref_phase2a.json (VIRIALMD_REUSE_ORACLE=1).');
  process.exit(0);
}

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
  console.error('Failed to locate python / python3 executable to generate Phase 2a oracles.');
  process.exit(1);
}

if (!existsSync(refJson)) {
  console.error('Oracle generator exited without writing ref_phase2a.json.');
  process.exit(1);
}
