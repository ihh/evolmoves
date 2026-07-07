/**
 * determinism-main.ts — the browser harness page for the ledger's CROSS-ENGINE determinism gate
 * (the North-Star metric of doc/plans/wasm-everywhere.md).
 *
 * It runs the SHARED, pinned MCMC harness (`runDeterminismHashVector`, the SAME function the Node
 * control gate runs) on the page MAIN THREAD after initialising the browser WASM kernel.  Because the
 * harness is a pure function of (seed, iters, every), running THIS page under two JS engines
 * (Chromium=V8, WebKit=JSC) via Playwright and diffing the returned hash vectors measures cross-engine
 * bit-determinism; the first divergent index × `every` is the first divergent iteration.
 *
 * The Playwright spec reads the result off `window`:
 *   - success → `window.__determinismResult: string[]` + `document.title = 'determinism:done'`
 *   - failure → `window.__determinismError: string`  + `document.title = 'determinism:error'`
 * so the driver polls `document.title` (a stable, cross-engine signal) rather than racing a callback.
 *
 * MAIN-THREAD, not a Web Worker: `wasm-loader.ts`'s `isBrowser()` probes `window || importScripts`, so
 * the main thread is a fully supported host for `initBrowserWasm()` + the kernel — no worker needed.
 */
import { initBrowserWasm } from '../../ts/wasm/wasm-loader';
import { runDeterminismHashVector } from '../../ts/ledger/determinism-harness';

function intParam(params: URLSearchParams, key: string, fallback: number): number {
    const raw = params.get(key);
    if (raw === null) return fallback;
    const n = Number(raw);
    return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

async function main(): Promise<void> {
    const params = new URLSearchParams(location.search);
    const seed = intParam(params, 'seed', 42);
    const iters = intParam(params, 'iters', 500);
    const every = intParam(params, 'every', 25);
    try {
        await initBrowserWasm();                                   // MUST precede the first MCMC step
        const vec = await runDeterminismHashVector(seed, iters, every);
        (window as unknown as { __determinismResult?: string[] }).__determinismResult = vec;
        document.title = 'determinism:done';
    } catch (e) {
        (window as unknown as { __determinismError?: string }).__determinismError =
            String((e as Error)?.stack ?? e);
        document.title = 'determinism:error';
    }
}

void main();
