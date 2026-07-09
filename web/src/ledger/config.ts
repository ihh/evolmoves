/**
 * config.ts — the client-side rules for WHEN a run may contribute to the crowdsourcing ledger, plus the
 * DEFAULT API base URL.  These are pure (no `import.meta`, no DOM) so they are unit-testable off a browser.
 * The build-time override (`VITE_LEDGER_API`) is read in `App.tsx` — the one place `import.meta.env` is
 * legal — and passed down; so a deploy can repoint the ledger at `api.evolbrew.org` without touching this
 * module or any component logic.
 */
import type { GpuPolicy } from '../../../ts/gpu-policy';

/** The live EvolBrew ledger gateway — the fallback when `VITE_LEDGER_API` is unset.  Will later move
 *  behind `api.evolbrew.org`; override at build time via `VITE_LEDGER_API` (resolved in `App.tsx`). */
export const DEFAULT_LEDGER_API = 'https://mln1g96gng.execute-api.us-east-1.amazonaws.com/prod';

/** Only the reproducible CPU/WASM (f64) backend may contribute to the bit-exact audit chain: a GPU
 *  (f32) run is not bit-reproducible, so its blocks can't be posted to a `wasm-f64` chain (per the
 *  tiered-verifiability design).  This is the SAME rule the worker encodes when it stamps the tier. */
export function contributeBackendOk(gpuPolicy: GpuPolicy): boolean {
    return gpuPolicy === 'neither';
}

/** The ledger URL to hand `useSampler().start(...)` for this run: the configured base ONLY when the
 *  contribute toggle is ON *and* the backend is the reproducible CPU/WASM tier; otherwise `undefined`
 *  (⇒ the run posts nothing and is byte-identical to a non-contributing run). */
export function ledgerUrlForRun(contribute: boolean, gpuPolicy: GpuPolicy, apiBase: string = DEFAULT_LEDGER_API): string | undefined {
    return contribute && contributeBackendOk(gpuPolicy) ? apiBase : undefined;
}
