import { defineConfig } from '@playwright/test';

/**
 * Playwright config for the CROSS-ENGINE ledger determinism gate
 * (`web/playwright/determinism-gate.spec.ts`, the North-Star metric of
 * doc/plans/wasm-everywhere.md).
 *
 * The spec launches BOTH engines itself (chromium=V8 + webkit=JSC) via the Playwright
 * library API, so we need NO multi-project matrix here — just one headless, serial runner.
 *
 * `webServer` builds + previews the multi-page web app (`determinism.html` is a rollup input
 * in web/vite.config.ts) and waits until `/determinism.html` is reachable.
 *
 * Run with: `npm run test:determinism` (from web/).  WebKit must be installed once:
 * `npx playwright install webkit`.
 */
export default defineConfig({
    testDir: './playwright',
    fullyParallel: false,
    workers: 1,
    // The single test drives 3 page runs (2× Chromium + 1× WebKit) of a 500-iter pinned MCMC, each with
    // a WASM init — give it generous headroom over the per-page 120 s waitForFunction timeout.
    timeout: 600_000,
    use: {
        baseURL: 'http://localhost:5199',
        headless: true,
    },
    webServer: {
        command: 'npm run build && npm run preview -- --port 5199 --strictPort',
        url: 'http://localhost:5199/determinism.html',
        reuseExistingServer: true,
        timeout: 180_000,
    },
});
