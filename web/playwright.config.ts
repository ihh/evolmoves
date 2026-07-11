import { defineConfig, devices } from '@playwright/test';

/**
 * playwright.config.ts — the BROWSER-PARITY smoke gate for the EvolBrew web app (EvolBrew §3.4).
 *
 * A build+run smoke (`web/e2e/smoke.spec.ts`) that proves the in-browser WASM MCMC app actually LOADS
 * and RUNS a real (tiny) chain, on the two engines that cover the deployed audience: WebKit (JSC, ≈
 * iOS/desktop Safari) AND Chromium (V8, ≈ Chrome/Edge).  This is the multi-PROJECT counterpart of the
 * single-page cross-engine `playwright.determinism.config.ts` gate: that one measures bit-exactness on
 * a headless harness page; THIS one drives the actual React UI end-to-end (config → run → dashboard →
 * result) to catch the "the app doesn't even boot / the worker fails to load / the WASM never runs"
 * class of regression a pure unit/vitest suite can't see.
 *
 * The `webServer` serves the already-built `dist` via `vite preview` — so a `npm run build` MUST run
 * first.  `npm run test:e2e` does that for you; the CI job (`.github/workflows/browser-ci.yml`) runs
 * `npm run build` then `npx playwright test` explicitly.  Install the browsers once with
 * `npx playwright install --with-deps chromium webkit`.
 */
const PORT = 5200;

export default defineConfig({
    testDir: './e2e',
    // The single smoke does a full WASM init + a short in-browser MCMC epoch per engine; keep them serial
    // and give generous headroom over the per-run waits in the spec.
    fullyParallel: false,
    workers: 1,
    timeout: 180_000,
    forbidOnly: !!process.env.CI,
    retries: process.env.CI ? 1 : 0,
    reporter: process.env.CI ? [['github'], ['list']] : [['list']],
    use: {
        baseURL: `http://localhost:${PORT}`,
        headless: true,
        trace: 'retain-on-failure',
    },
    projects: [
        { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
        { name: 'webkit', use: { ...devices['Desktop Safari'] } },
    ],
    webServer: {
        // `vite preview` serves the pre-built dist (a real production bundle, incl. the hashed WASM asset).
        command: `npm run preview -- --port ${PORT} --strictPort`,
        url: `http://localhost:${PORT}/`,
        reuseExistingServer: !process.env.CI,
        timeout: 120_000,
    },
});
