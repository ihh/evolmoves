/**
 * smoke.spec.ts — the EvolBrew browser-parity smoke (EvolBrew §3.4).
 *
 * Proves the deployed app boots and RUNS the WASM MCMC kernel in-browser, on every engine listed as a
 * project in `playwright.config.ts` (Chromium=V8 + WebKit=JSC).  The test walks the real user path:
 *
 *   1. loads the built app (`/`) and asserts the config page rendered (the EvolBrew header + a key
 *      control — the "Inputs and Outputs" panel and the "Run in browser" CTA);
 *   2. loads a tiny baked-in worked example (Globins — 10 proteins × 159 columns), which funnels the
 *      dataset through the same paste path a user's own data uses (→ inline `inputData`), so the run
 *      button becomes enabled;
 *   3. dials the chain length DOWN to a handful of iterations (fast + deterministic), starts the run,
 *      and asserts the live dashboard appears with PROGRESS (the "Live sampler" panel + the iter
 *      counter) — the Web Worker + WASM kernel are executing;
 *   4. waits for the epoch to COMPLETE and asserts a RESULT materialised (the run summary's
 *      "final logL" line + the "Run N more" resume CTA that only appears on a finished run) — i.e. the
 *      kernel actually produced posterior output in the browser, not just spun up.
 *
 * Selectors are the REAL ones from web/src (grepped, not guessed): the h1 "EvolBrew"; the Panel <h2>
 * titles "Inputs and Outputs" / "Live sampler"; the `.source-btn` example button labelled with the
 * example's `name`; the `#opt-iterations` field (MCMCPanel "Chain length (iterations)"); the `.run-cta`
 * buttons ("▶ Run in browser" / "▶ Run N more"); the DashboardPanel progress + "final logL" summary.
 */
import { test, expect } from '@playwright/test';

// Keep the chain tiny: a full WASM init + this many TKF92 MCMC iterations completes an epoch in a few
// seconds even on WebKit, while still exercising the real sampler → consensus-decode → results path.
const ITERATIONS = 40;

test('EvolBrew loads and runs a tiny MCMC in-browser', async ({ page }) => {
    await page.goto('/');

    // --- (1) The config page rendered. ------------------------------------------------------------
    await expect(page.getByRole('heading', { name: 'EvolBrew', level: 1 })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Inputs and Outputs' })).toBeVisible();
    const runButton = page.getByRole('button', { name: /Run in browser/ });
    await expect(runButton).toBeVisible();
    // No inline data yet ⇒ the run CTA is disabled (canRun === false).
    await expect(runButton).toBeDisabled();

    // --- (2) Load a tiny baked-in worked example (parses to an inline alignment). ------------------
    await page.getByRole('button', { name: 'Globins (BAli-Phy)' }).click();
    // Loading inline data enables the run CTA (canRun becomes true after the browser-side parse).
    await expect(runButton).toBeEnabled();

    // --- (3) Dial the chain length down, then start the run. ---------------------------------------
    const iterations = page.locator('#opt-iterations');
    await iterations.fill(String(ITERATIONS));
    await expect(iterations).toHaveValue(String(ITERATIONS));

    await runButton.click();

    // The live dashboard appears immediately (status → 'running') — the worker/kernel are executing.
    await expect(page.getByRole('heading', { name: 'Live sampler' })).toBeVisible();
    // Progress line: "iter X / Y" (Y === the configured chain length).
    await expect(page.getByText(new RegExp(`iter\\s[\\d,]+\\s/\\s${ITERATIONS}`))).toBeVisible({ timeout: 30_000 });

    // --- (4) A RESULT materialised: the epoch finished and produced posterior output. --------------
    // On completion the CTA flips to the "Run N more" resume control (status === 'done'); wait for it.
    await expect(page.getByRole('button', { name: /Run\s.*\smore/ })).toBeVisible({ timeout: 120_000 });
    // The run summary reports a finite final log-likelihood — proof the WASM kernel produced a trajectory.
    await expect(page.getByText(/final logL/)).toBeVisible();
});
