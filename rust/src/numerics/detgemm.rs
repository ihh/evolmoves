//! Deterministic matrix multiply — bit-identical native⇔wasm BY CONSTRUCTION (#132).
//!
//! nalgebra's `*` dispatches the `matrixmultiply` crate, whose AVX/blocked kernel on native x86-64
//! accumulates dot products in a DIFFERENT order than its scalar kernel on wasm32, so `exp(Q·t)` (built
//! as `U·diag(e^{λt})·Uᵀ` in [`crate::numerics::matexp::ReversibleExp`]) differs ~1 ULP native-vs-wasm for every
//! protein (n=20) / codon (n=61) / mixture (n≥200) model — breaking the audit-tier reproducibility the
//! ledger depends on (DNA n≤4 is unaffected: nalgebra uses a naive path there).
//!
//! This module does the reversible-exp matmul with `wide::f64x4` lanes + a FIXED horizontal-combine order.
//! Bit-identity across targets rests on three invariants, all under our control (NOT the compiler's):
//!   1. Per-lane `*` and `+` are IEEE-754 f64 ops ⇒ identical on x86-64 and wasm32 (same values whether a
//!      lane sits in an AVX register, a wasm `v128`, or the scalar fallback — `wide` maps f64x4 → one AVX
//!      reg / two simd128 / a `[f64;4]` array, all element-wise-equivalent).
//!   2. NO `mul_add` / NO FMA — `acc += av*bv` is a separate multiply then add (Rust does not contract to
//!      an FMA without an explicit `.mul_add()` or `-ffast-math`, which we never enable), so the native
//!      FMA unit can't fuse-and-reround where wasm wouldn't.
//!   3. The horizontal combine of the 4 lane accumulators is an EXPLICIT fixed tree `((a0+a1)+(a2+a3))`,
//!      NOT `f64x4::reduce_add` (whose internal order is unspecified / may be target-specific), and the
//!      k-tail (n mod 4) is summed sequentially after.
//!
//! The reduction ORDER differs from both nalgebra's and the old `matrixmultiply`-scalar order, so adopting
//! this shifts every substitution-exp byte — a one-time project-wide golden re-baseline — but makes ALL
//! tiers (native, wasm, and TS via the wasm handle) compute the identical sequence.

use wide::f64x4;

/// Set the reversible-exp matmul mode: `true` = reproducible detgemm (ledger-safe), `false` = fast
/// nalgebra BLAS (native-only, not wasm-bit-identical).  Call once at startup.  INC-O0c: this is now a
/// thin alias over [`crate::numerics::exec_mode`] — the ExecMode enum is the SINGLE SOURCE, so `true` ⇒ `Audit`
/// and `false` ⇒ `Throughput` (which in INC-O0c still means exactly "non-reproducible matmul", today's
/// `--fast`; INC-O3 adds further Throughput numeric branches).  Kept so the existing `--fast` CLI wiring
/// and the `matexp.rs` call site read identically; prefer `exec_mode::set_mode` for new call sites.
pub fn set_reproducible(v: bool) {
    crate::numerics::exec_mode::set_mode(if v { crate::numerics::exec_mode::ExecMode::Audit } else { crate::numerics::exec_mode::ExecMode::Throughput });
}

/// Current matmul mode — read by [`crate::numerics::matexp::ReversibleExp::exp_at`].  Derives from the single
/// [`crate::numerics::exec_mode`] source: reproducible ⇔ the mode keeps the bit-identical (Audit) numeric order.
pub fn is_reproducible() -> bool {
    crate::numerics::exec_mode::mode().is_audit()
}

/// `C = A · Bᵀ` for row-major `n×n` `a`, `b` into row-major `out` (len `n·n`):
/// `out[i·n+j] = Σ_k a[i·n+k]·b[j·n+k]`, the dot product of row `i` of A and row `j` of B.
/// This is exactly the `&w * self.u.transpose()` of [`crate::numerics::matexp::ReversibleExp::exp_at`] once both
/// operands are laid out row-major.  Deterministic + bit-identical native⇔wasm (see module docs).
pub fn matmul_abt_rowmajor(a: &[f64], b: &[f64], n: usize, out: &mut [f64]) {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(b.len(), n * n);
    debug_assert_eq!(out.len(), n * n);
    let chunks = n / 4; // number of full 4-lane steps
    for i in 0..n {
        let ai = &a[i * n..i * n + n];
        for j in 0..n {
            let bj = &b[j * n..j * n + n];
            let mut acc = f64x4::splat(0.0);
            let mut k = 0usize;
            for _ in 0..chunks {
                let av = f64x4::from([ai[k], ai[k + 1], ai[k + 2], ai[k + 3]]);
                let bv = f64x4::from([bj[k], bj[k + 1], bj[k + 2], bj[k + 3]]);
                acc += av * bv; // separate mul then add — NO mul_add / FMA (see invariant 2)
                k += 4;
            }
            let [a0, a1, a2, a3] = acc.to_array();
            let mut tail = 0.0f64;
            while k < n {
                tail += ai[k] * bj[k];
                k += 1;
            }
            out[i * n + j] = ((a0 + a1) + (a2 + a3)) + tail; // fixed combine (invariant 3)
        }
    }
}

/// A fixed deterministic matmul fingerprint (sum of result-bit-patterns) for a canonical `n×n` input.
/// Called from BOTH a native cargo test and the `detgemm_fingerprint` wasm export (`wasm_api.rs`) so the two
/// can be diffed — the make-or-break check that `wide` is bit-identical across x86-64 and wasm32.
pub fn fingerprint(n: usize) -> u64 {
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (((i * 7 + j * 13) % 97) as f64 + 0.5) / 97.0;
            b[i * n + j] = (((i * 11 + j * 5) % 89) as f64 + 0.3) / 89.0;
        }
    }
    let mut out = vec![0.0f64; n * n];
    matmul_abt_rowmajor(&a, &b, n, &mut out);
    let mut bitsum: u64 = 0;
    for v in &out {
        bitsum = bitsum.wrapping_add(v.to_bits());
    }
    bitsum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cross-tier GUARD (#133): the native `fingerprint(n)` must equal the WASM `detgemm_fingerprint(n)`
    /// values captured + validated identical native==wasm (n ∈ {4,20,61,200,400}).  A divergence means the
    /// `wide` f64x4 lane/combine semantics drifted across targets (e.g. a crate update) — the ledger-breaking
    /// regression the whole module exists to prevent.  (The matching wasm values are asserted TS-side via the
    /// `detgemm_fingerprint` export in `ts/__tests__/detgemm-fingerprint-parity.test.ts` — the two pin the
    /// SAME five numbers, so native == wasm by transitivity.)
    #[test]
    fn detgemm_fingerprint_matches_validated_wasm() {
        assert_eq!(fingerprint(4), 18253881814759134975);
        assert_eq!(fingerprint(20), 2197807559487001533);
        assert_eq!(fingerprint(61), 16120847927047276780);
        assert_eq!(fingerprint(200), 8958975724714743708);
        assert_eq!(fingerprint(400), 170272569955292147);
    }

    /// Determinism (repeated calls byte-identical) + accuracy sanity vs a plain sequential sum (within a
    /// few ULP — DIFFERENT reduction order, so NOT bit-equal, just close).
    #[test]
    fn detgemm_deterministic_and_accurate() {
        for &n in &[4usize, 20, 61] {
            let fp1 = fingerprint(n);
            let fp2 = fingerprint(n);
            assert_eq!(fp1, fp2, "detgemm non-deterministic at n={n}");
            // accuracy vs sequential
            let mut a = vec![0.0f64; n * n];
            let mut b = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = (((i * 7 + j * 13) % 97) as f64 + 0.5) / 97.0;
                    b[i * n + j] = (((i * 11 + j * 5) % 89) as f64 + 0.3) / 89.0;
                }
            }
            let mut out = vec![0.0f64; n * n];
            matmul_abt_rowmajor(&a, &b, n, &mut out);
            let mut worst = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0.0f64;
                    for k in 0..n {
                        s += a[i * n + k] * b[j * n + k];
                    }
                    worst = worst.max((out[i * n + j] - s).abs());
                }
            }
            assert!(worst < 1e-12, "detgemm inaccurate at n={n}: worstΔ={worst:.3e}");
        }
    }
}
