import { defineConfig } from 'vite';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const oracleP1Dir = path.join(rootDir, 'tests/oracles/phase1_argon');
const oracleP2aDir = path.join(rootDir, 'tests/oracles/phase2a_systems');
const oracleP2bDir = path.join(rootDir, 'tests/oracles/phase2b_pme_triclinic');
const apiProxyTarget = process.env.VIRIALMD_API_PROXY_TARGET?.trim() || '';
const harnessPort = Number(process.env.VIRIALMD_HARNESS_PORT ?? '4173');

export default defineConfig({
  root: rootDir,
  plugins: [
    {
      name: 'serve-oracle-artifacts',
      configureServer(server) {
        server.middlewares.use('/__oracle/', (req, res, next) => {
          const clean = (req.url ?? '').split('?')[0]?.replace(/^\/+/, '') ?? '';
          if (clean === 'init-bundle.json') {
            try {
              const meta = JSON.parse(readFileSync(path.join(oracleP1Dir, 'ref_data.json'), 'utf-8'));
              const initBase64 = readFileSync(path.join(oracleP1Dir, 'ref_init.bin')).toString('base64');
              const body = JSON.stringify({ meta, initBase64 });
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.setHeader('Cache-Control', 'no-store');
              res.end(body);
            } catch {
              res.statusCode = 404;
              res.end('Not found');
            }
            return;
          }
          if (clean === 'phase2a-bundle.json') {
            try {
              const meta = JSON.parse(readFileSync(path.join(oracleP2aDir, 'ref_phase2a.json'), 'utf-8'));
              const waterInitBase64 = readFileSync(path.join(oracleP2aDir, 'ref_water_init.bin')).toString('base64');
              const alaInitBase64 = readFileSync(path.join(oracleP2aDir, 'ref_ala_init.bin')).toString('base64');
              const body = JSON.stringify({ meta, waterInitBase64, alaInitBase64 });
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.setHeader('Cache-Control', 'no-store');
              res.end(body);
            } catch {
              res.statusCode = 404;
              res.end('Not found');
            }
            return;
          }
          if (clean === 'phase2b-bundle.json') {
            try {
              const meta = JSON.parse(readFileSync(path.join(oracleP2bDir, 'ref_phase2b.json'), 'utf-8'));
              const b64 = (name: string) => readFileSync(path.join(oracleP2bDir, name)).toString('base64');
              const body = JSON.stringify({
                meta,
                neutralOrthoInitBase64: b64('ref_neutral_ortho_init.bin'),
                netChargedInitBase64: b64('ref_net_charged_init.bin'),
                triclinicSpmeInitBase64: b64('ref_triclinic_spme_init.bin'),
                alaLincsInitBase64: b64('ref_ala_lincs_init.bin'),
                triclinicLjInitBase64: b64('ref_triclinic_lj_init.bin'),
                triclinicPrInitBase64: b64('ref_triclinic_pr_init.bin'),
              });
              res.statusCode = 200;
              res.setHeader('Content-Type', 'application/json');
              res.setHeader('Cache-Control', 'no-store');
              res.end(body);
            } catch {
              res.statusCode = 404;
              res.end('Not found');
            }
            return;
          }
          next();
        });
      },
    },
  ],
  server: {
    host: '127.0.0.1',
    port: harnessPort,
    strictPort: true,
    fs: {
      allow: [rootDir],
    },
    ...(apiProxyTarget
      ? {
          proxy: {
            '/api': {
              target: apiProxyTarget,
              changeOrigin: false,
            },
          },
        }
      : {}),
  },
  worker: {
    format: 'es',
  },
  resolve: {
    alias: {
      '@virialmd/wgsl-physics': path.join(rootDir, 'packages/wgsl-physics/src/index.ts'),
      '@virialmd/wasm-io': path.join(rootDir, 'packages/wasm-io/ts/index.ts'),
      '@virialmd/web/persistence': path.join(rootDir, 'apps/web/src/persistence/index.ts'),
    },
  },
});
