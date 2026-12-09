import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  timeout: 30_000,
  retries: 0,
  // Serial: the specs share one backend and assert exact dashboard counts
  // (dashboard.spec.ts) and upload/delete datasets (eda-display.spec.ts),
  // so parallel workers would see each other's intermediate state.
  workers: 1,
  use: { baseURL: process.env.PLAYWRIGHT_BASE_URL || 'http://localhost:3000', headless: true },
  webServer: undefined, // servers are started manually (see TESTING_GUIDE.md)
});
