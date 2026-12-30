import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 65000,
  expect: { timeout: 12000 },
  reporter: 'line',
  use: {
    baseURL: 'http://127.0.0.1:18791',
    viewport: { width: 1380, height: 940 },
    reducedMotion: 'reduce',
    trace: 'retain-on-failure',
  },
  webServer: {
    command: '../.venv/bin/python ../scripts/test_studio.py',
    url: 'http://127.0.0.1:18791/api/v1/info',
    reuseExistingServer: false,
  },
})
