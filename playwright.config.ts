import { defineConfig } from '@playwright/test';

const isLinux = process.platform === 'linux';
const gpuArgs = [
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
  ...(isLinux
    ? [
        '--use-angle=vulkan',
        '--enable-features=Vulkan',
        '--use-vulkan=swiftshader',
        '--enable-unsafe-swiftshader',
        '--disable-vulkan-surface',
        '--disable-dev-shm-usage',
      ]
    : []),
];

const harnessPort = Number(process.env.VIRIALMD_HARNESS_PORT ?? '4173');
const harnessOrigin = `http://127.0.0.1:${harnessPort}`;

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 180_000,
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: harnessOrigin,
    headless: true,
    launchOptions: {
      channel: 'chromium',
      args: gpuArgs,
    },
  },
  ...(process.env.VIRIALMD_SKIP_HARNESS_SERVER === '1'
    ? {}
    : {
        webServer: {
          command: `pnpm exec vite --config tests/e2e/harness/vite.config.ts --host 127.0.0.1 --port ${harnessPort} --strictPort`,
          url: `${harnessOrigin}/tests/e2e/harness/index.html`,
          reuseExistingServer: !process.env.CI && !process.env.VIRIALMD_API_PROXY_TARGET,
          timeout: 30_000,
        },
      }),
});
