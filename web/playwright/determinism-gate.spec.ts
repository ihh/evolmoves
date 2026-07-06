/**
 * determinism-gate.spec.ts — the CROSS-ENGINE leg of the ledger determinism gate
 * (the North-Star metric of doc/plans/wasm-everywhere.md).
 *
 * The SHARED pinned harness (`runDeterminismHashVector`) runs on the `determinism.html` page under two JS
 * engines — Chromium (V8) and WebKit (JSC, ≈ iOS Safari) — and this single test diffs the returned bit-exact
 * `hashChainState` vectors.  The first index where they differ, × `every`, is the first cross-engine divergent
 * iteration (recorded expectation: iter ~9 today — an accept decision tipping on a libm last-ULP difference;
 * see doc/findings/ledger-determinism-measurement-2026-07-05.md).
 *
 * Two assertions with DIFFERENT contracts:
 *   1. CONTROL (CI-BLOCKING): Chromium loaded TWICE at the same seed → firstDivergence === -1.  Proves the
 *      browser path is deterministic per-engine (no Date.now / Math.random / Map-order / chunk-dup leakage).
 *   2. CROSS-ENGINE (tracked-red, MEASURE not gate): V8 vs JSC → compute + REPORT firstDivergence.  We assert
 *      only that the measurement RAN (both vectors non-empty + equal length), NEVER that they match — the
 *      divergence is the expected result and the whole point of the metric.
 */
import { test, expect, chromium, webkit, type BrowserType } from '@playwright/test';

const SEED = 42;
const ITERS = 500;
const EVERY = 25;

/** First index where two hash vectors differ, or -1 if identical up to the shorter length.
 *  Mirrors ts/ledger/determinism-harness.ts:firstDivergence (kept local so the spec has no kernel import). */
function firstDivergence(a: string[], b: string[]): number {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
    return a.length === b.length ? -1 : n;
}

/** Launch `browserType`, drive the determinism page, and return the bit-exact hash vector it computed. */
async function hashVector(browserType: BrowserType, url: string): Promise<string[]> {
    const browser = await browserType.launch();
    try {
        const page = await (await browser.newContext()).newPage();
        await page.goto(url);
        // Poll a stable, cross-engine completion signal (the page sets document.title when done/errored),
        // rather than racing a callback.  The pinned harness (500 iters, WASM init) can take a while.
        await page.waitForFunction(
            () => document.title === 'determinism:done' || document.title === 'determinism:error',
            undefined,
            { timeout: 120_000 },
        );
        const title = await page.title();
        if (title === 'determinism:error') {
            const err = await page.evaluate(() => (window as unknown as { __determinismError?: string }).__determinismError);
            throw new Error(`determinism page (${browserType.name()}) errored:\n${err}`);
        }
        return await page.evaluate(() => (window as unknown as { __determinismResult?: string[] }).__determinismResult ?? []);
    } finally {
        await browser.close();
    }
}

test('ledger determinism gate — cross-engine (V8 vs JSC) measurement', async ({ baseURL }) => {
    const url = `${baseURL}/determinism.html?seed=${SEED}&iters=${ITERS}&every=${EVERY}`;

    // --- CONTROL (CI-BLOCKING): same engine (Chromium/V8) twice → byte-identical per-engine. -----------
    const v8a = await hashVector(chromium, url);
    const v8b = await hashVector(chromium, url);
    expect(v8a.length).toBeGreaterThanOrEqual(10);              // the run actually produced a trajectory
    expect(firstDivergence(v8a, v8b)).toBe(-1);                 // per-engine determinism holds

    // --- CROSS-ENGINE (tracked-red, MEASURE only): V8 vs JSC. -----------------------------------------
    const jsc = await hashVector(webkit, url);
    // The measurement must have RUN in both engines (this is what we assert — NOT that they match).
    expect(v8a.length).toBeGreaterThan(0);
    expect(jsc.length).toBeGreaterThan(0);
    expect(jsc.length).toBe(v8a.length);

    const idx = firstDivergence(v8a, jsc);
    const iter = idx < 0 ? 'NONE (∞)' : String(idx * EVERY);
    // eslint-disable-next-line no-console
    console.log(`[determinism] first cross-engine divergence: iter ${iter}`);
    test.info().annotations.push({
        type: 'cross-engine-divergence',
        description: idx < 0
            ? 'V8 and JSC produced a bit-identical trajectory (determinism already holds)'
            : `V8 vs JSC first divergent at hash index ${idx} = iteration ${idx * EVERY}`,
    });
    // Intentionally NO assertion that idx === -1: cross-engine divergence (~iter 9) is EXPECTED today.
});
