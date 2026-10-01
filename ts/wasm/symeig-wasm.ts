/**
 * WASM backend for the symmetric-reversible eigendecomposition used by the
 * Holmes-Rubin substitution E-step (`ts/substmodels/holmes-rubin.ts` `symEig`).
 *
 * The TS E-step previously built the eigendecomposition of the symmetrised
 * reversible generator `S = D^½ Q D^-½` via mathjs `math.eigs` (an iterative QR
 * that is cross-engine NON-deterministic — last-ULP V8 vs JSC — and whose
 * last-bit output differs from the Rust engine's `nalgebra::SymmetricEigen`).
 * That was the LAST eigensolve still unshared between the TS reference and the
 * Rust engine: the reversible `exp(Q·t)` of the LIKELIHOOD already routes through
 * the Rust kernel (`ts/wasm/submat-wasm.ts` `reversibleExpWasm`), but the E-step's
 * `symEig` did not — so the engine (nalgebra) and TS (mathjs) agreed bit-for-bit
 * on "easy" matrices yet diverged by ~1 ULP on some per-class profile-mixture
 * generators, which leaked into the data-informed block-Gibbs proposal densities
 * (the C-mixture `mixProfileGibbs` logHR).  See
 * `doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md`.
 *
 * This wrapper exposes the ENGINE's eigensolve (`engine_sym_eig_full` →
 * `holmes_rubin::sym_eig`, `nalgebra::SymmetricEigen`) so `symEig` can use the
 * SAME decomposition the engine uses — bit-identical AND cross-runtime
 * deterministic (nalgebra QL), the same "WASM-everywhere" determinism the
 * reversible `exp(Q·t)` already provides.  When the kernel is unavailable (a
 * fresh checkout without `npm run build:wasm`, or a browser before
 * `initBrowserWasm()`) it returns `null` and the caller falls back to mathjs.
 */
import { getWasmModuleSync } from './wasm-loader';

interface SymEigWasmModule {
  /** `[lam (a), u (a·a row-major, u[i·a+k] = i-th component of the k-th eigenvector)]`, nalgebra order. */
  engine_sym_eig_full(q: Float64Array, pi: Float64Array, a: number): Float64Array;
}

/** The shared loader, narrowed to this shim's surface.  Node: lazily requires rust/pkg on first call.
 *  Browser: the module initialised by initBrowserWasm().  `null` when the kernel is unavailable. */
function load(): SymEigWasmModule | null {
  let m: Partial<SymEigWasmModule> | null = null;
  try {
    m = getWasmModuleSync() as unknown as Partial<SymEigWasmModule> | null;
  } catch {
    return null; // browser pre-init (getWasmModuleSync throws) ⇒ mathjs fallback
  }
  return m && typeof m.engine_sym_eig_full === 'function' ? (m as SymEigWasmModule) : null;
}

/** True when the WASM symmetric-reversible eigensolve is loadable. */
export function symEigWasmAvailable(): boolean {
  return load() !== null;
}

/**
 * Eigendecompose the symmetrised reversible generator of `Q` (row-major `a×a`,
 * reversible w.r.t. `pi`) via the Rust engine's `nalgebra::SymmetricEigen` — the
 * EXACT decomposition the engine's Holmes-Rubin E-step uses.  Returns `{ lam, U }`
 * with `U[i][k]` the i-th component of the k-th eigenvector (nalgebra order),
 * or `null` when the WASM kernel is unavailable (caller falls back to mathjs).
 *
 * The symmetrisation (`S = √π_i · Q_ij / max(√π_j, 1e-150)`, then symmetrised) is
 * done INSIDE `sym_eig` from `Q`+`pi`, identically to the TS `symEig`, so the
 * decomposed matrix is bit-identical on both paths.
 */
export function symEigWasm(Q: number[][], pi: number[]): { lam: number[]; U: number[][] } | null {
  const mod = load();
  if (!mod) return null;
  const a = pi.length;
  const qFlat = new Float64Array(a * a);
  for (let i = 0; i < a; i++) {
    const row = Q[i];
    for (let j = 0; j < a; j++) qFlat[i * a + j] = row[j];
  }
  const out = mod.engine_sym_eig_full(qFlat, Float64Array.from(pi), a);
  if (!out || out.length !== a + a * a) return null;
  const lam = new Array<number>(a);
  for (let k = 0; k < a; k++) lam[k] = out[k];
  const U: number[][] = new Array(a);
  for (let i = 0; i < a; i++) {
    const row = new Array<number>(a);
    for (let k = 0; k < a; k++) row[k] = out[a + i * a + k];
    U[i] = row;
  }
  return { lam, U };
}
