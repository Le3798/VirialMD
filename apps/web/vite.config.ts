import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const webDir = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(webDir, '../..');
const apiProxyTarget = process.env.VIRIALMD_API_PROXY_TARGET?.trim() || '';
const devPort = Number(process.env.VIRIALMD_WEB_PORT ?? '5173');

export default defineConfig({
  root: webDir,
  publicDir: path.join(webDir, 'static'),
  plugins: [svelte()],
  resolve: {
    alias: {
      '@virialmd/wgsl-physics': path.join(rootDir, 'packages/wgsl-physics/src/index.ts'),
      '@virialmd/wasm-io': path.join(rootDir, 'packages/wasm-io/ts/index.ts'),
      '@virialmd/wasm-analysis': path.join(rootDir, 'packages/wasm-analysis/ts/index.ts'),
      '@virialmd/renderer': path.join(rootDir, 'packages/renderer/src/index.ts'),
    },
  },
  server: {
    host: '127.0.0.1',
    port: devPort,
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
  build: {
    target: 'esnext',
    outDir: 'dist',
    emptyOutDir: true,
  },
});
