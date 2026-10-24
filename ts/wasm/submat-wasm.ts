/**
 * WASM backend for the deterministic reversible matrix exponential `exp(Q·t)`
 * — the keystone of the "WASM everywhere" bit-identical-ledger program
 * (`doc/plans/wasm-everywhere.md`, milestone M1).
 *
 * The TS `DenseRateMatrix.exp` builds `exp(Q·t)` via a mathjs symmetric
 * eigendecomposition (`math.eigs`, an iterative QR that is cross-engine
 * NON-deterministic — last-ULP V8 vs JSC) recombined with `Math.exp` (a
 * nondeterministic libm call).  That is the #1 nondeterminism source feeding the
 * whole likelihood.  The Rust kernel (`rust/src/numerics/matexp.rs` `ReversibleExp`, via
 * `wasm_api::dense_reversible_exp_wasm`) does the SAME reversible-eig scheme in
 * pure Rust (`nalgebra::symmetric_eigen` + Rust `exp`), which is DETERMINISTIC
 * across wasm runtimes.
 *
 * This wrapper ONLY exposes the capability — it does NOT touch `DenseRateMatrix`
 * or any consumer (the later wiring stage does that; it changes trajectories and
 * re-baselines goldens).  It is used by the parity/determinism test that proves
 * the Rust exp is correct (rows sum to 1, `πP = π`, `≈1e-12` vs mathjs) and
 * deterministic (identical bytes every call), with ZERO change to existing
 * behaviour.
 */
import { getWasmModuleSync } from './wasm-loader';

/** wasm-bindgen object returned by `dense_reversible_exp_wasm`. */
interface DenseReversibleExpHandle {
  exp_at(t: number): Float64Array;
  /** `ln(max(exp(Q·t)_ij, 0))` — the felsenstein log-transition matrix (row-major). */
  log_exp_at(t: number): Float64Array;
  n(): number;
  /** wasm-bindgen finaliser (present on the Node/web glue objects). */
  free?(): void;
}

interface SubmatWasmModule {
  dense_reversible_exp_wasm(
    matrix: Float64Array, n: number, pi: Float64Array,
  ): DenseReversibleExpHandle | undefined;
}

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm().  `null` when the kernel is unavailable (fresh checkout
 *  without `npm run build:wasm`). */
function load(): SubmatWasmModule | null {
  const m = getWasmModuleSync() as unknown as Partial<SubmatWasmModule> | null;
  return m && typeof m.dense_reversible_exp_wasm === 'function' ? (m as SubmatWasmModule) : null;
}

/** True when the WASM reversible-exp kernel is loadable. */
export function submatWasmAvailable(): boolean {
  return load() !== null;
}

/** A built, reusable reversible `exp(Q·t)` evaluator over the WASM kernel. */
export interface ReversibleExpWasm {
  /** `exp(Q·t)` as a dense `n×n` matrix (row `i` = "given ancestor `i`"). */
  expAt(t: number): number[][];
  /** `ln(max(exp(Q·t)_ij, 0))` as a dense `n×n` LOG-transition matrix — the
   *  felsenstein PSWM path's `Util.log(Math.max(exp_ij, 0))`, computed in Rust in
   *  ONE crossing (bit-identical: same `exp` bytes, same wasm `libm` `ln`). */
  logExpAt(t: number): number[][];
}

/**
 * Build a deterministic reversible `exp(Q·t)` evaluator from a row-major rate
 * matrix `matrix` (reversible w.r.t. `pi`) and its equilibrium `pi`.  The
 * expensive symmetric eigendecomposition runs ONCE here; each `expAt(t)` is a
 * cheap per-`t` recombination.
 *
 * Returns `null` when the WASM kernel is unavailable OR the Rust constructor
 * returned `undefined` (any `pi[i] <= 0` / non-finite, or a shape mismatch),
 * mirroring the mathjs-fallback guard in `DenseRateMatrix.ensureEig` — the later
 * wiring stage decides the fallback policy.
 */
export function reversibleExpWasm(matrix: number[][], pi: number[]): ReversibleExpWasm | null {
  const mod = load();
  if (!mod) return null;
  const n = pi.length;
  // Flatten row-major for the WASM boundary.
  const flat = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const row = matrix[i];
    for (let j = 0; j < n; j++) flat[i * n + j] = row[j];
  }
  const handle = mod.dense_reversible_exp_wasm(flat, n, Float64Array.from(pi));
  if (!handle) return null;
  const unflatten = (flat: Float64Array): number[][] => {
    const M: number[][] = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array<number>(n);
      for (let j = 0; j < n; j++) row[j] = flat[i * n + j];
      M[i] = row;
    }
    return M;
  };
  return {
    expAt(t: number): number[][] {
      return unflatten(handle.exp_at(t));
    },
    logExpAt(t: number): number[][] {
      return unflatten(handle.log_exp_at(t));
    },
  };
}
