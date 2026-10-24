/**
 * #132/#133 — the DURABLE native⇔wasm bit-identity backstop for the deterministic matmul (`rust/src/numerics/detgemm.rs`).
 *
 * `ReversibleExp::exp_at` builds `exp(Q·t) = U·diag(e^{λt})·Uᵀ` via a matmul.  nalgebra's `*` dispatches the
 * `matrixmultiply` crate's AVX/blocked kernel on native x86-64 vs a scalar kernel on wasm32 — a DIFFERENT
 * accumulation order ⇒ `exp(Q·t)` diverged ~1 ULP native-vs-wasm for every protein(20)/codon(61)/mixture(≥200)
 * model (#132), breaking the ledger's audit-tier reproducibility.  `detgemm` (default ExecMode) does the matmul
 * with `wide::f64x4` lanes + a FIXED horizontal-combine (no FMA, no `reduce_add`) so the IEEE op sequence is
 * identical on both targets BY CONSTRUCTION.
 *
 * The CROSS-TIER GUARD: `detgemm::fingerprint(n)` (bit-sum of the matmul on a canonical n×n input) is exposed
 * on BOTH tiers — as the native cargo test `detgemm::detgemm_fingerprint_matches_validated_wasm` (pins the
 * NATIVE values) and the wasm `detgemm_fingerprint(n)` export (this test pins the WASM values).  Both assert the
 * SAME five numbers, so native == wasm by transitivity, and EITHER tier regresses loudly if `wide`'s f64x4
 * lane/combine semantics ever drift across targets (e.g. a crate update).  This is the native-vs-wasm value
 * comparison whose absence let #132 slip for months (the #127 capstone checked only `-o`, which can't carry a ULP).
 *
 * The values are u64 bit-sums; the wasm export returns them as a DECIMAL STRING (JS `number` can't hold a u64
 * exactly), so the assertion is string-equality against the exact decimals — no BigInt rounding risk.
 */
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { wasmAvailable } from '../wasm/smide-wasm'; // importing a shim forces the Node wasm substrate to load

interface DetGemmWasm {
  detgemm_fingerprint(n: number): string;
}

// The five validated fingerprints — IDENTICAL to the native cargo test (`rust/src/numerics/detgemm.rs`
// `detgemm_fingerprint_matches_validated_wasm`).  n=4 (DNA), 20 (protein), 61 (codon), 200/400 (rate mixtures).
const EXPECTED: ReadonlyArray<readonly [number, string]> = [
  [4, '18253881814759134975'],
  [20, '2197807559487001533'],
  [61, '16120847927047276780'],
  [200, '8958975724714743708'],
  [400, '170272569955292147'],
];

describe('detgemm fingerprint: wasm == native (ledger-audit bit-identity backstop)', () => {
  it('wasm detgemm_fingerprint(n) matches the native-validated values for n ∈ {4,20,61,200,400}', () => {
    if (!wasmAvailable()) {
      // eslint-disable-next-line no-console
      console.warn('[detgemm-parity] wasm substrate unavailable — skipping (Node should always have it)');
      return;
    }
    const m = getWasmModuleSync() as unknown as DetGemmWasm | null;
    expect(m).not.toBeNull();
    expect(typeof m!.detgemm_fingerprint).toBe('function');
    for (const [n, want] of EXPECTED) {
      const got = m!.detgemm_fingerprint(n);
      expect(got).toBe(want); // wasm detgemm == native detgemm (same IEEE op sequence by construction)
    }
  });
});
