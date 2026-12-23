//! General deterministic reversible matrix exponential `exp(Q·t)`.
//!
//! This is the keystone of the "WASM everywhere" bit-identical-ledger program
//! (`doc/plans/wasm-everywhere.md`, milestone M1): a `exp(Q·t)` that is
//! DETERMINISTIC across wasm runtimes (pure Rust `nalgebra::symmetric_eigen` +
//! Rust `libm` `exp` — no platform-specific transcendental / iterative-QR
//! ordering), replacing the TS `mathjs` `eigs` (cross-engine-nondeterministic
//! iterative QR) + `Math.exp` (nondeterministic libm) on the ledger signing
//! path.  It is NOT expected to bit-match the TS mathjs path (a different
//! eigensolver ⇒ last-ULP differences); it must be CORRECT (rows sum to 1,
//! `πP = π`, `≈1e-12` vs mathjs) and DETERMINISTIC (identical bytes every run).
//!
//! For reversible `Q` (detailed balance `π_i Q_ij = π_j Q_ji`), the symmetrised
//! `S = D^{½} Q D^{-½}` (`D = diag π`) is real-symmetric, so `S = U Λ Uᵀ` with
//! `U` orthonormal; then `exp(Q·t) = D^{-½} U exp(Λt) Uᵀ D^{½}`.  The
//! decomposition runs ONCE (in `new`); each `exp_at(t)` costs one column-scale +
//! one matmul (≈1 O(n³) op) vs a full Padé (≈10-20 O(n³) ops + a solve) per `t`.
//! This is the same scheme the TS `DenseRateMatrix` uses on its reversible fast
//! path (so the WASM kernel tracks the TS reference's exp algorithm, tightening
//! parity).
//!
//! Originally a private helper inside `felsenstein_paired.rs` (where `Q_pair`
//! is reversible by construction, inheriting DB from the reversible `Q₁`, `Q₂`);
//! promoted here so `wasm_api.rs` can expose it as a general capability and
//! `felsenstein_paired.rs` re-imports it unchanged.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;
use nalgebra::{DMatrix, DVector};

/// The `π`-conditioning floor.  **Re-export only, and deliberately kept with no importer** — it is
/// a SIGNPOST for anyone reading this file, which is where the guard used to live and where a reader
/// chasing `exp(Q·t)` will look first.
///
/// It, the [`crate::numerics::desym::pi_ill_conditioned`] predicate, both de-symmetrisation
/// spellings, the symmetrisation and the Padé fallback now all live in ONE module,
/// [`crate::numerics::desym`], so the guard reaches every de-symmetrisation site BY CONSTRUCTION
/// (task #190 stage 2: the arithmetic was hand-written at SEVEN sites across the two tiers and the
/// guard existed at ONE).  See that module for the derivation of the value, the measured `+4817`
/// consequence of removing it, why the "peel in the symmetrised basis" plan that was going to
/// replace it is REFUTED, and what it deliberately does NOT fix.
pub use crate::numerics::desym::PI_COND_FLOOR;

/// One-time reversible eigendecomposition of a rate matrix `Q` (reversible
/// w.r.t. equilibrium `π`), so `exp(Q·t)` at MANY branch lengths amortises the
/// O(n³) factorisation instead of re-running Padé scaling-and-squaring per `t`.
/// `Clone` is an O(n²) copy of the eigendecomposition (`u`,`lambda`,`d_*`) — far
/// cheaper than the O(n³) `symmetric_eigen` in [`ReversibleExp::new`], so the
/// per-run [`reversible_exp_cached`] memo hands out clones of a cached decomposition.
#[derive(Clone)]
pub struct ReversibleExp {
    d_half: Vec<Real>,     // √π_i
    d_inv_half: Vec<Real>, // 1/√π_i
    u: DMatrix<Real>,      // eigenvectors of S (columns)
    lambda: DVector<Real>, // eigenvalues of S
    n: usize,
    /// `Some(Q)` iff some `π_i < PI_COND_FLOOR`, i.e. the de-symmetrisation would amplify `P_sym`'s
    /// absolute round-off past usability.  Then `exp_at` ignores the eigensolve and exponentiates
    /// `Q·t` directly with the shared scaling-and-squaring Padé-13, whose interior is pure
    /// `+,−,*,/` with no `1/√π` anywhere.  `None` (every sane model) ⇒ the eigensolve path is
    /// taken unchanged ⇒ byte-identical.  See [`PI_COND_FLOOR`].
    q_ill_conditioned: Option<DMatrix<Real>>,
}

impl ReversibleExp {
    /// Build the one-time symmetric eigendecomposition.  `q` is the row-major
    /// (nalgebra) rate matrix, `pi` its equilibrium.  Assumes `q` is reversible
    /// w.r.t. `pi`; the symmetrisation step force-averages `S` so a tiny
    /// rounding asymmetry does not perturb the symmetric eigensolver.  Callers
    /// that cannot guarantee reversibility / positive `π` must guard upstream
    /// (see `wasm_api::dense_reversible_exp_wasm`, which returns `None` on a
    /// non-positive / non-finite `π`, mirroring the TS `ensureEig` fallback).
    pub fn new(q: &DMatrix<Real>, pi: &[Real]) -> Self {
        let n = pi.len();
        let d_half: Vec<Real> = pi.iter().map(|&p| p.max(0.0).sqrt()).collect();
        let d_inv_half: Vec<Real> = d_half.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect();
        // S = D^{½} Q D^{-½} (symmetric for reversible Q); force exact symmetry to
        // kill rounding asymmetry before the symmetric eigensolver.  The `√π` arithmetic itself
        // lives in `numerics::desym` (task #190 stage 2) so that module owns the basis change in
        // both directions and this file contains none of it.
        let mut q_rm = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                q_rm[i * n + j] = q[(i, j)];
            }
        }
        let s_rm = crate::numerics::desym::symmetrise_pair_rowmajor(&q_rm, &d_half, &d_inv_half, n);
        let mut s = DMatrix::<Real>::from_row_slice(n, n, &s_rm);
        // §27c RELEASE GATE — reject a genuinely NON-reversible Q loudly instead of silently
        // force-symmetrising it (below) into a WRONG exp.  For a reversible Q (detailed balance
        // π_i Q_ij = π_j Q_ji) `S = D^{½} Q D^{-½}` is symmetric to rounding (~1e-14 relative);
        // a non-reversible Q leaves an O(1) asymmetry.  A 1e-6 relative threshold cleanly separates
        // the two, so this is INERT for every supported generator (JC/GTR/protein/GY94/ECM/MutSel +
        // their +Γ/+I/+I+Γ rate-scaled block copies — all reversible w.r.t. π by construction) yet
        // catches a mis-wire.  Non-reversible generators (mascot / Lemey trait CTMC) are routed to the
        // TS fallback BEFORE the engine peel (engine/), so they never reach here in a correct run;
        // this assert is the backstop for that invariant (bit-identity to TS `math.expm` on a
        // non-reversible Q is infeasible + no production model triggers it — a GATE, not a port).
        {
            let mut max_asym = 0.0_f64;
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let a = s[(i, j)].abs();
                    if a > max_abs { max_abs = a; }
                    let d = (s[(i, j)] - s[(j, i)]).abs();
                    if d > max_asym { max_asym = d; }
                }
            }
            assert!(
                max_asym <= 1e-6 * (max_abs + 1.0),
                "ReversibleExp: Q is not reversible w.r.t. pi (max |S_ij - S_ji| = {max_asym:.3e}, \
                 scale = {max_abs:.3e}); the reversible eigensolver would silently force-symmetrise it \
                 into a WRONG exp(Q*t). Non-reversible generators (mascot / trait CTMC) must route to \
                 the TS fallback, not the Rust engine peel."
            );
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let m = 0.5 * (s[(i, j)] + s[(j, i)]);
                s[(i, j)] = m;
                s[(j, i)] = m;
            }
        }
        let se = s.symmetric_eigen();
        // Conditioning check on π (task #189), via THE shared predicate — not a local re-spelling
        // of it, which is how six sibling sites ended up unguarded (task #190 stage 2).  The
        // eigensolve is still BUILT (it is cheap relative to a chain and keeps this constructor
        // infallible); `exp_at` bypasses it when the de-symmetrisation cannot be trusted.
        let q_ill_conditioned = if crate::numerics::desym::pi_ill_conditioned(pi) {
            Some(q.clone())
        } else {
            None
        };
        Self { d_half, d_inv_half, u: se.eigenvectors, lambda: se.eigenvalues, n, q_ill_conditioned }
    }

    /// `exp(Q·t)` as a dense `n×n` matrix.
    pub fn exp_at(&self, t: Real) -> DMatrix<Real> {
        // F5.10 — the SUBSTITUTION half of the tabulated likelihood (`--tabulate-time-grid`).
        // Identity when no grid is set.  `log_exp_at` delegates here, so both are covered; this is
        // the reference's `TabulatedRateMatrix` wrapping `base.exp(t)` (`ts/submat.ts:899`).
        let t = crate::numerics::time_grid::snap(t);
        let n = self.n;
        // ILL-CONDITIONED π (task #189): the de-symmetrisation below would amplify `P_sym`'s fixed
        // absolute round-off by `1/√π_min` and return entries far outside [0,1].  Exponentiate
        // `Q·t` directly instead — the shared Padé-13 has no `1/√π` step, and was MEASURED stable
        // on exactly the profile where the eigensolve returns 8.4e13
        // (`rust/tests/cat_degenerate_profile.rs::pade_is_stable_where_the_reversible_eigensolve_is_not`).
        if let Some(q) = &self.q_ill_conditioned {
            let mut q_rm = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    q_rm[i * n + j] = q[(i, j)];
                }
            }
            let e = crate::numerics::desym::exp_qt_pade_rowmajor(&q_rm, n, t);
            return DMatrix::<Real>::from_row_slice(n, n, &e);
        }
        // ★ IDENTITY-EXPLICIT FORM (task #190 stage 1, closing #187).  `exp(λt) = 1 + expm1(λt)` and
        // `U` is orthonormal, so
        //
        //     U diag(exp(λt)) Uᵀ  =  U Uᵀ + U diag(expm1(λt)) Uᵀ  =  I + U diag(expm1(λt)) Uᵀ
        //
        // — ALGEBRAICALLY IDENTICAL, but numerically a different thing entirely.  The old form
        // obtained an O(t) off-diagonal by CANCELLING the O(1) `U Uᵀ = I` part, so its fixed
        // absolute round-off `ε ≈ 1e-16` became a RELATIVE error of `ε/t`: measured against an
        // 80-digit mpmath reference on real LG08, `2.2e-03` at `t = 1e-9` and `2.1e+05` at
        // `t = 1e-17`, with 126 NEGATIVE entries in a matrix of probabilities (#187).  Writing the
        // identity out exactly removes the cancellation: every term now carries the `expm1` factor,
        // so the absolute error scales WITH the signal and the relative error is t-INDEPENDENT.
        //
        // MEASURED (80-digit mpmath, `t = 1e-1 … 1e-17`, worst relative error over the entries that
        // are reachable in one step, i.e. `Q_ij ≠ 0`):
        //
        //   | generator            | eigensolve @1e-13 | eigensolve @1e-17 | THIS FORM (flat in t) |
        //   |----------------------|-------------------|-------------------|-----------------------|
        //   | GTR DNA  (A=4)       | 9.8e-03           | 8.3e+01           | 3.3e-15               |
        //   | LG08     (A=20)      | 2.1e+01           | 2.1e+05           | 1.3e-12               |
        //   | CAT-Poisson (A=20)   | 5.7e-01           | 5.5e+03           | 1.0e-13               |
        //   | ECM codon (A=61)     | 1.4e+29           | 1.3e+41           | 2.1e-12               |
        //
        // ⚠ The FLOOR is generator-dependent, not a universal `1e-15`: it is `≈ ε·‖S‖/|Q_ij|`, the
        // generator's own DYNAMIC RANGE (predicted 1.0e-11 for LG08 whose smallest off-diagonal is
        // 4.5e-05, measured 1.3e-12).  Flat in `t` is the property that matters and is the property
        // this buys; the earlier "~1.4e-15 everywhere" figure was measured on a 4-state toy.
        //
        // ⛔ It does NOT give relative accuracy on an off-diagonal where `Q_ij` is EXACTLY ZERO —
        // for the ECM codon generator that is 3134 of 3660 off-diagonals (codon pairs needing ≥2
        // nucleotide substitutions), whose true `exp(Q·t)_ij` is O(t²)/O(t³) and therefore below
        // this form's O(ε·‖S‖·t) noise floor.  No ADDITIVE reconstruction can resolve those; only
        // Padé-on-Q can, because squaring composes multiplicatively (measured: 0 negative entries at
        // every `t`, where this form still has 965 on ECM at `t = 1e-13`).  That is the residual
        // behind `log_exp_at`'s surviving `max(v, 0)` clamp and behind the recommendation to route
        // the large-alphabet reversible path through Padé (see the finding named in `desym`).
        //
        // ⚠ `.dexp_m1()` (NOT bare `f64::exp_m1`, which `rust/clippy.toml` bans) keeps the
        // native⇔wasm fdlibm seam, so TS — which reaches this code over wasm — moves WITH the native
        // binary rather than against it.
        //
        // W = U · diag(expm1(λ·t)) — scale each eigenvector column.
        let mut w = self.u.clone();
        for m in 0..n {
            let e = (self.lambda[m] * t).dexp_m1();
            for i in 0..n {
                w[(i, m)] *= e;
            }
        }
        // P_sym = I + W · Uᵀ = I + U expm1(Λt) Uᵀ; then de-symmetrise by D^{∓½}.
        //
        // EXEC-MODE SWITCH (#132/#133): nalgebra's `*` dispatches the `matrixmultiply` crate's AVX/blocked
        // kernel on native x86-64 vs a scalar kernel on wasm32 — a DIFFERENT accumulation order ⇒ `exp(Q·t)`
        // diverges ~1 ULP native-vs-wasm for every protein/codon/mixture model (n≥20), which breaks the
        // LEDGER's audit-tier reproducibility.  So the matmul is switchable, exactly like the GPU tier (fast
        // but non-reproducible / ledger-unsafe):
        //   • Reproducible (default) → [`crate::numerics::detgemm`]: `wide::f64x4` lanes + a FIXED horizontal-combine
        //     (no FMA, no `reduce_add`) ⇒ identical IEEE op sequence on native and wasm BY CONSTRUCTION
        //     (validated: `detgemm_fingerprint` native == wasm for n ∈ {4,20,61,200,400}).
        //   • Fast → nalgebra BLAS: native-only speed, NOT wasm-bit-identical (ledger-unsafe).
        // Flipped per run via `crate::numerics::detgemm::set_reproducible` (the native CLI's `--fast` / `--reproducible`).
        let mut psym_rm = if crate::numerics::detgemm::is_reproducible() {
            // Row-major copies (nalgebra DMatrix is column-major) → detgemm.
            let mut w_rm = vec![0.0f64; n * n];
            let mut u_rm = vec![0.0f64; n * n];
            for r in 0..n {
                for k in 0..n {
                    w_rm[r * n + k] = w[(r, k)];
                    u_rm[r * n + k] = self.u[(r, k)];
                }
            }
            let mut psym_rm = vec![0.0f64; n * n];
            crate::numerics::detgemm::matmul_abt_rowmajor(&w_rm, &u_rm, n, &mut psym_rm);
            psym_rm
        } else {
            let m = &w * self.u.transpose();
            let mut psym_rm = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    psym_rm[i * n + j] = m[(i, j)];
                }
            }
            psym_rm
        };
        // ★ Add the EXACT identity — the other half of the identity-explicit form above.  Done HERE,
        // after the matmul, so there is exactly ONE place it happens and both the detgemm and the
        // nalgebra arm get it; and it is a plain `+ 1.0` (no transcendental, correctly rounded on
        // every IEEE target), so it cannot itself break native⇔wasm bit-identity.
        for i in 0..n {
            psym_rm[i * n + i] += 1.0;
        }
        // De-symmetrise by `D^{∓½}` — SPELLING P, written ONCE in `numerics::desym` so the
        // PI_COND_FLOOR guard cannot be bypassed by a new copy of this expression (task #190).
        crate::numerics::desym::desym_pair_rowmajor_in_place(&mut psym_rm, &self.d_inv_half, &self.d_half, n);
        DMatrix::<Real>::from_row_slice(n, n, &psym_rm)
    }

    /// `ln(max(exp(Q·t)_ij, 0))` as a dense `n×n` matrix — the log-transition
    /// matrix the Felsenstein pruning consumes directly.  The `max(·, 0)` clamp
    /// matches the TS felsenstein path's `Util.dlog(Math.max(v, 0))`: a tiny
    /// NEGATIVE entry from the eigen reconstruction of a structural zero maps to
    /// `−∞` (the intended structural zero), not `NaN`; a genuine `NaN`
    /// propagates as `NaN` (matching `Math.max(NaN, 0) = NaN`, `log(NaN) = NaN`).
    ///
    /// ★ MEASURED 2026-11-19 (task #190 stage 1), since the identity-explicit `exp_at` was expected
    /// to retire this clamp: **it does not, and the clamp must stay.**  Counting entries `≤ 0` on the
    /// shipped engine over `t = 1 … 1e-17`:
    ///
    /// * **DENSE generator, well-conditioned `π` — ZERO work at every `t`** (LG08 and lg-c10 class 0
    ///   both 0, down to `t = 1e-17`; before the change LG08 had 126 to clamp at `1e-17`).
    /// * **SPARSE generator — still load-bearing**: real ECM codon has 28 at `t = 1e-4` rising to
    ///   1556 at `1e-17`, and **every one of them is a pair with `Q_ij` EXACTLY ZERO** (3134 of its
    ///   3660 off-diagonals are — codon pairs needing ≥2 nucleotide substitutions).  Their true value
    ///   is O(t²)/O(t³), below the O(ε‖S‖t) noise floor of any ADDITIVE reconstruction, so this is
    ///   not something a better eigen-route can fix.
    /// * Independently, it is still needed at tiny `π` — a different pathology, not touched here.
    ///
    /// Because it logs the SAME `exp_at(t)` bytes with the same `libm` `ln` the
    /// TS `detmath.log` uses (on the wasm target), the result is bit-identical to
    /// the TS `exp_at(t)` → per-cell `Util.dlog(Math.max(·, 0))`, but computed in
    /// ONE boundary crossing instead of `n²` scalar `det_ln` calls.
    pub fn log_exp_at(&self, t: Real) -> DMatrix<Real> {
        let mut p = self.exp_at(t);
        for v in p.iter_mut() {
            *v = if v.is_nan() {
                Real::NAN
            } else if *v > 0.0 {
                v.dln()
            } else {
                Real::NEG_INFINITY
            };
        }
        p
    }

    /// Matrix dimension (number of states).
    pub fn size(&self) -> usize {
        self.n
    }
}

// ── INC-O2a: per-run cache of the reversible eigendecomposition ─────────────────────────────────────
// The engine's hot peels (`column_log_prob_probspace` + the probspace/blocky variants) rebuild a fresh
// `ReversibleExp` for the SAME generator on EVERY peel (the eigensolve is once-per-peel, but a fixed-Q
// chain runs thousands of peels on one Q).  This thread-local memo keys a small LRU on the EXACT bits of
// (q_row, pi) — a LOSSLESS key (no 64-bit digest, so no false collision ⇒ a changed generator is always a
// MISS → rebuild, matching the [[checkpoint-resume-safety-class]] lossless-key discipline).  A hit returns a
// CLONE of the cached decomposition (O(n²)) instead of re-running `symmetric_eigen` (O(n³)); `exp_at(t)` is
// still called per-branch afterwards, so the ExecMode-gated detgemm matmul runs unchanged ⇒ BIT-IDENTICAL
// (0.00e+0) by construction.  The §27c reversibility assert in `new` runs on a MISS (a non-reversible Q has
// distinct bits from any cached reversible Q, so it never hits ⇒ its assert always fires).  Single-threaded
// per chain; bounded ⇒ no unbounded growth; a stale entry can only be returned for a BIT-IDENTICAL (q,pi)
// (which rebuilds to the identical decomposition anyway), so it is a pure, reproducibility-safe memo.
const REV_EXP_CACHE_CAP: usize = 8;
thread_local! {
    // (q_row, pi, decomposition).  Keys are the STORED copies (made once per distinct generator on insert);
    // lookups compare the caller's slices against them BIT-for-bit WITHOUT allocating a per-call key — the
    // per-call `Vec<u64>` key of the first cut cost more (a ~420-elem heap alloc per peel at A=20) than the
    // eigensolve it saved, regressing protein-8.
    static REV_EXP_CACHE: std::cell::RefCell<Vec<(Vec<f64>, Vec<f64>, ReversibleExp)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Bit-for-bit f64 slice equality (NOT `==`, which collapses ±0 and fails on NaN) — the lossless match the
/// cache keys on, so a changed generator (any differing bit) is always a MISS → rebuild.
#[inline]
fn f64_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Return a reversible eigendecomposition of the row-major `n×n` generator `q_row` (equilibrium `pi`),
/// reusing a cached decomposition when the EXACT (q_row, pi) bits recur (the common fixed-Q-chain case).
/// A CLONE of the cached (or freshly built) [`ReversibleExp`]; use `.log_exp_at(t)` / `.exp_at(t)` as before.
pub fn reversible_exp_cached(q_row: &[f64], n: usize, pi: &[f64]) -> ReversibleExp {
    debug_assert_eq!(q_row.len(), n * n);
    debug_assert_eq!(pi.len(), n);
    REV_EXP_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if let Some(idx) = cache.iter().position(|(kq, kpi, _)| f64_bits_eq(kq, q_row) && f64_bits_eq(kpi, pi)) {
            // Hit: move-to-front (LRU) + return a clone (O(n²), vs the O(n³) eigensolve it skips).
            let entry = cache.remove(idx);
            let re = entry.2.clone();
            cache.push(entry);
            return re;
        }
        // Miss: build (the O(n³) eigensolve + the §27c reversibility assert), store (copy the key slices
        // ONCE here, never per-call), return a clone.
        let re = ReversibleExp::new(&DMatrix::from_row_slice(n, n, q_row), pi);
        cache.push((q_row.to_vec(), pi.to_vec(), re.clone()));
        if cache.len() > REV_EXP_CACHE_CAP {
            cache.remove(0); // evict LRU (front)
        }
        re
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #133 N9: fingerprint the FULL `ReversibleExp::log_exp_at` (symmetric_eigen + scale + detgemm matmul +
    /// de-symmetrise) for lg-c10 class-0 at t=0.5, to diff vs the wasm `dense_reversible_exp_wasm` export.
    /// Equal ⇒ exp_at is native==wasm end-to-end (the C-mixture base 1-ULP is in the peel assembly, not here);
    /// unequal ⇒ the eigensolve (`symmetric_eigen`) diverges native-vs-wasm for this Q (detgemm fixed only the
    /// matmul; the eigensolve was never re-validated post-detgemm).
    #[test]
    fn diag_133_expat_fingerprint() {
        let text = std::fs::read_to_string("../ts/__tests__/__data__/lg-c10.json").unwrap();
        let mv: serde_json::Value = serde_json::from_str(&text).unwrap();
        let alphabet = mv.get("alphabet").cloned().unwrap();
        let c0 = &mv.get("mixture").unwrap().as_array().unwrap()[0];
        let per = serde_json::json!({ "alphabet": alphabet, "subrate": c0.get("subrate").cloned(), "rootprob": c0.get("rootprob").cloned() });
        let (av, q, pi, _l, _m, _r) = crate::io::load_model_dense_json(&per.to_string()).unwrap();
        let a = av.len();
        let p = ReversibleExp::new(&DMatrix::from_row_slice(a, a, &q), &pi).log_exp_at(0.5);
        let mut bits: u64 = 0;
        for v in p.iter() { bits = bits.wrapping_add(v.to_bits()); }
        // ★ RE-BASELINED 2026-11-19 (task #190 stage 1): `exp_at` now forms `P_sym` as
        // `I + U expm1(Λt) Uᵀ` instead of `U exp(Λt) Uᵀ`, which moves every entry by ~1 ULP.  The
        // PREVIOUS pins were bitsum 2231312022653313836, p00 0xbfd7_a46d_f87e_6a9b,
        // p57 0xc011_6fc9_ea0d_7ac1.
        //
        // ⛔ The re-pin was NOT taken from this test's own failure message — that would re-pin a
        // native-only rebuild and defeat the ONE thing this test asserts.  Both wasm targets were
        // rebuilt first (`npm run build:wasm`) and the value below was READ OFF THE WASM SIDE
        // (`dense_reversible_exp_wasm(lg-c10 class 0).log_exp_at(0.5)`), then confirmed to equal
        // what native computes.  So native == wasm still holds ACROSS the re-baseline, which is the
        // evidence that TS (which reaches this code over wasm) moved WITH the engine, not against it.
        assert_eq!(bits, 2231312022653300164, "exp_at (eigensolve+detgemm) diverged from wasm");
        assert_eq!(p[(0, 0)].to_bits(), 0xbfd7_a46d_f87e_6a90);
        assert_eq!(p[(5, 7)].to_bits(), 0xc011_6fc9_ea0d_7af7);
    }


    /// `exp(Q·t)` row-major by the **PRE-#190-stage-1** formulation, `D^{−½}·U exp(Λt) Uᵀ·D^{½}`,
    /// rebuilt from the SAME eigendecomposition the live `exp_at` holds.
    ///
    /// The non-vacuity reference for the two accuracy tests below: it differs from production in
    /// EXACTLY ONE respect — `dexp` where production now has `dexp_m1` plus the explicit identity —
    /// because the de-symmetrisation is the shared [`crate::numerics::desym`] one, not a hand-written
    /// copy.  (Writing that copy here is also what `desym_source_guards` forbids, and it fired on the
    /// first draft of this test, which is the guard working.)
    #[cfg(test)]
    fn pre_fix_exp_at(re: &ReversibleExp, t: Real) -> Vec<Real> {
        let n = re.n;
        let mut w = re.u.clone();
        for m in 0..n {
            let e = (re.lambda[m] * t).dexp();
            for i in 0..n {
                w[(i, m)] *= e;
            }
        }
        let sym = &w * re.u.transpose();
        let mut rm = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                rm[i * n + j] = sym[(i, j)];
            }
        }
        crate::numerics::desym::desym_pair_rowmajor_in_place(&mut rm, &re.d_inv_half, &re.d_half, n);
        rm
    }

    /// ★ TASK #190 STAGE 1 / issue #187 — `exp_at` must be relatively accurate as `t → 0`.
    ///
    /// THE REFERENCE IS DERIVATION-FREE, and that is the point: for `t` small enough that `‖Q‖t`
    /// is far below f64 resolution, `exp(Q·t) = I + Q·t + O((‖Q‖t)²)`, so `Q_ij·t` IS the truth to
    /// ~1e-13 relative for every `i ≠ j`.  No pinned constant, no mpmath dependency, no second
    /// implementation of the thing under test — the assertion is against elementary calculus.
    /// (Cross-checked against an 80-digit mpmath `expm` reference off-line; the floor measured
    /// there for LG08 is 1.3e-12, which is why the bound below is 1e-9 and not 1e-14.)
    ///
    /// NON-VACUITY is asserted in the same test, by reconstructing the PRE-FIX form
    /// (`U exp(Λt) Uᵀ`) from the SAME eigendecomposition: it must FAIL this bound, and badly.
    /// Without that leg the test would pass on any `exp_at` that happened to be fine at `t = 0.1`.
    #[test]
    fn exp_at_is_relatively_accurate_at_tiny_t() {
        let text = std::fs::read_to_string("../ts/__tests__/__data__/lg.json").unwrap();
        let (av, q, pi, _l, _m, _r) = crate::io::load_model_dense_json(&text).unwrap();
        let n = av.len();
        assert_eq!(n, 20, "fixture drift: lg.json is not a 20-letter alphabet");
        let re = ReversibleExp::new(&DMatrix::from_row_slice(n, n, &q), &pi);
        assert!(re.q_ill_conditioned.is_none(), "LG08 π is well-conditioned; this test is about t");

        // `t` chosen so `Q_ij·t` is the truth to ~1e-13 and so the OLD form is ~1e+1 relative.
        let t = 1e-13;
        let p = re.exp_at(t);

        let mut worst = 0.0_f64;
        let mut negatives = 0usize;
        for i in 0..n {
            for j in 0..n {
                if p[(i, j)] < 0.0 {
                    negatives += 1;
                }
                if i == j {
                    continue;
                }
                let want = q[i * n + j] * t;
                assert!(want > 0.0, "LG08 is dense: Q[{i}][{j}] should be > 0");
                worst = worst.max(((p[(i, j)] - want) / want).abs());
            }
        }
        assert_eq!(negatives, 0, "exp(Q·t) must not contain negative probabilities (#187)");
        assert!(
            worst < 1e-9,
            "exp_at off-diagonals are {worst:.3e} relatively wrong at t={t:.0e}; the \
             identity-explicit `I + U expm1(Λt) Uᵀ` form should hold them flat near 1e-12"
        );
        // Rows still sum to 1 (the identity is added to the diagonal of `P_sym`, before the
        // de-symmetrisation — a mis-placed `+1.0` would break this).
        for i in 0..n {
            let rs: f64 = (0..n).map(|j| p[(i, j)]).sum();
            assert!((rs - 1.0).abs() < 1e-12, "row {i} sums to {rs}");
        }

        // ── NON-VACUITY: the pre-fix form, same eigendecomposition, must be far worse. ──────────
        let old = pre_fix_exp_at(&re, t);
        let mut old_worst = 0.0_f64;
        let mut old_negatives = 0usize;
        for i in 0..n {
            for j in 0..n {
                if old[i * n + j] < 0.0 {
                    old_negatives += 1;
                }
                if i != j {
                    let want = q[i * n + j] * t;
                    old_worst = old_worst.max(((old[i * n + j] - want) / want).abs());
                }
            }
        }
        assert!(
            old_worst > 1.0,
            "the PRE-FIX `U exp(Λt) Uᵀ` form came out only {old_worst:.3e} wrong at t={t:.0e}; it \
             is supposed to be O(1)-wrong there, so this test is no longer measuring the fix"
        );
        assert!(
            old_negatives > 0,
            "the PRE-FIX form produced no negative entries, so #187's symptom is not reproduced here"
        );
    }

    /// The identity-explicit rewrite is an ALGEBRAIC identity (`exp(x) = 1 + expm1(x)`,
    /// `U Uᵀ = I`), so at a branch length where neither form cancels it must agree with the old one
    /// to round-off — this is the guard that the rewrite changed the CONDITIONING and not the VALUE.
    /// ⚠ Deliberately NOT a bit-identity assertion: this change IS a ~1-ULP re-baseline at every
    /// `t`, which is the whole reason the goldens were re-minted alongside it.
    #[test]
    fn the_identity_explicit_form_is_the_same_matrix_at_ordinary_branch_lengths() {
        let text = std::fs::read_to_string("../ts/__tests__/__data__/lg.json").unwrap();
        let (av, q, pi, _l, _m, _r) = crate::io::load_model_dense_json(&text).unwrap();
        let n = av.len();
        let re = ReversibleExp::new(&DMatrix::from_row_slice(n, n, &q), &pi);
        for &t in &[0.05_f64, 0.3, 1.0, 5.0] {
            let p = re.exp_at(t);
            let old = pre_fix_exp_at(&re, t);
            let mut worst = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let o = old[i * n + j];
                    worst = worst.max((p[(i, j)] - o).abs() / o.abs().max(1e-300));
                }
            }
            assert!(
                worst < 1e-10,
                "at t={t} the two forms differ by {worst:.3e} relative — they are algebraically \
                 identical, so anything above round-off means the rewrite is wrong, not re-baselined"
            );
        }
    }

    /// A reversible 2-state Q (detailed balance π_i Q_ij = π_j Q_ji) is ACCEPTED — the §27c gate is
    /// inert for a legitimate generator, and `exp_at` is a stochastic matrix (rows sum to 1).
    #[test]
    fn reversible_q_accepted_and_stochastic() {
        // π = [0.3, 0.7]; pick Q so that π_0·Q_01 = π_1·Q_10: Q_01 = 0.7·c, Q_10 = 0.3·c (c = rate).
        let c = 2.0;
        let q = DMatrix::from_row_slice(2, 2, &[-(0.7 * c), 0.7 * c, 0.3 * c, -(0.3 * c)]);
        let pi = [0.3_f64, 0.7];
        let re = ReversibleExp::new(&q, &pi);
        for &t in &[0.0_f64, 0.1, 0.7, 3.0] {
            let p = re.exp_at(t);
            for i in 0..2 {
                let row: f64 = (0..2).map(|j| p[(i, j)]).sum();
                assert!((row - 1.0).abs() < 1e-12, "row {i} sum {row} at t={t}");
            }
        }
    }

    /// §27c RELEASE GATE — a genuinely NON-reversible Q must PANIC in `ReversibleExp::new`, not be
    /// silently force-symmetrised into a wrong exp.  Here π = [0.5, 0.5] but Q_01 ≠ Q_10, so
    /// π_0·Q_01 = 0.5 ≠ 1.0 = π_1·Q_10 (S has an O(1) asymmetry, |S_01 − S_10| = 1).
    #[test]
    #[should_panic(expected = "not reversible")]
    fn non_reversible_q_rejected() {
        let q = DMatrix::from_row_slice(2, 2, &[-1.0, 1.0, 2.0, -2.0]);
        let pi = [0.5_f64, 0.5];
        let _ = ReversibleExp::new(&q, &pi); // must panic before the eigensolve
    }
    // ========================================================================
    // ★★ W12 port of the `exp(Q·t)` blocks of `ts/__tests__/submat.test.ts`.
    //
    // ✔ MEASURED 2026-12-01: `log_exp_at` has **ZERO test callers** — only
    // `diag_133_expat_fingerprint` touches it, and that is a BIT-PIN against frozen hex for the
    // native⇔wasm gate, not a statement about what the function computes. Nothing asserts the identity
    // it exists for.
    //
    // ⛔ `log_exp_at` feeds every Felsenstein branch matrix. A wrong clamp does not crash: a negative
    // round-off entry turned into `NaN` instead of `−∞` poisons a whole column, and `−∞` where a small
    // positive value belonged silently forbids a substitution.
    // ========================================================================

    /// **TS blocks: `logExpBlocks(t)` equals `log(max(exp(t), 0))` elementwise, and a structural zero
    /// gives `−∞` rather than NaN.**
    ///
    /// ★ A pure IDENTITY between two public methods of the same object — no reference implementation
    /// needed, and it holds for every generator and every `t`.
    #[test]
    fn the_log_transition_is_the_log_of_the_clamped_transition() {
        // A reversible GTR-like generator with non-uniform π.
        let a = 4usize;
        let pi = vec![0.4f64, 0.3, 0.2, 0.1];
        let exch = [(0usize, 1usize, 0.8f64), (0, 2, 1.4), (0, 3, 0.3), (1, 2, 0.6), (1, 3, 1.1), (2, 3, 0.9)];
        let mut q = vec![0.0f64; a * a];
        for &(i, j, e) in &exch {
            q[i * a + j] = e * pi[j];
            q[j * a + i] = e * pi[i];
        }
        for i in 0..a {
            q[i * a + i] = -(0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>();
        }
        let qm = DMatrix::from_row_slice(a, a, &q);
        let rev = ReversibleExp::new(&qm, &pi);

        for &t in &[1e-12f64, 0.01, 0.3, 1.0, 7.0, 100.0] {
            let p = rev.exp_at(t);
            let lp = rev.log_exp_at(t);
            for i in 0..a {
                for j in 0..a {
                    let (v, lv) = (p[(i, j)], lp[(i, j)]);
                    // ⚠ **`.dln()`, NOT `.ln()`** — and my first version used std and failed by one
                    //    ULP at t=0.3. `log_exp_at` routes through the det-math seam
                    //    (`DetMath::dln` → the `libm` crate), and ✔ std and libm disagree on ~3% of
                    //    inputs on this host (measured in W12-18). A bitwise identity test must use
                    //    the SAME transcendental the subject uses, or it is testing the seam by
                    //    accident instead of the clamp on purpose.
                    let want = if v.is_nan() {
                        f64::NAN
                    } else if v > 0.0 {
                        v.dln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    if want.is_nan() {
                        assert!(lv.is_nan(), "t={t} ({i},{j}): exp is NaN but log_exp is {lv}");
                    } else {
                        assert_eq!(
                            lv.to_bits(),
                            want.to_bits(),
                            "t={t} ({i},{j}): log_exp {lv} != ln(max(exp,0)) = {want}"
                        );
                    }
                    // ⛔ NEVER NaN from a non-NaN input — the clamp's whole purpose.
                    assert!(!lv.is_nan() || v.is_nan(), "t={t} ({i},{j}): a finite exp gave a NaN log");
                }
            }
            // ⛔ NON-VACUITY: the transition matrix must be STOCHASTIC, or the identity is about a
            //    matrix of garbage.
            for i in 0..a {
                let row: f64 = (0..a).map(|j| p[(i, j)]).sum();
                assert!((row - 1.0).abs() < 1e-12, "t={t}: row {i} sums to {row}");
            }
        }

        // ⚠ **A MEASURED SCOPE LIMIT.** Loosening the clamp from `v > 0.0` to `v > -1.0` — i.e.
        //    admitting NEGATIVE entries into `ln` — leaves this test GREEN. On these fixtures the only
        //    non-positive entries are EXACT ZEROS (the t=0 off-diagonals), where both readings give
        //    `−∞`. A genuinely negative round-off entry needs the regime #187 documents (tiny `t` on a
        //    large alphabet, where the eigensolve's cancellation bites); this test does not reach it,
        //    and says so rather than implying the negative branch is covered.
        //
        // ⛔ The STRUCTURAL-ZERO case the TS block names: at a long `t` on a near-degenerate 2-state
        //    generator, a round-off NEGATIVE entry must clamp to −∞, never NaN.
        let pi2 = vec![0.5f64, 0.5];
        let q2 = DMatrix::from_row_slice(2, 2, &[-1.0, 1.0, 1.0, -1.0]);
        let rev2 = ReversibleExp::new(&q2, &pi2);
        for &t in &[0.0f64, 1e-300, 1e3] {
            let lp = rev2.log_exp_at(t);
            for v in lp.iter() {
                assert!(!v.is_nan(), "t={t}: a NaN escaped the clamp");
                assert!(*v <= 1e-12, "t={t}: a log-probability {v} is above 0");
            }
        }
    }

    /// **TS block: the eigendecomposition path agrees with the general matrix exponential.**
    ///
    /// ★★ The strongest check available here, and it needs no external reference: `ReversibleExp` is a
    /// symmetrised EIGENSOLVE and `expm_pade13` is scaling-and-squaring with a RATIONAL approximant.
    /// They share no code and fail in different ways — so agreement to ~1e-12 over a range of `t` is
    /// evidence about the arithmetic rather than about one implementation's self-consistency.
    ///
    /// ⚠ This is also the comparison the TypeScript makes against mathjs `expm`; here both sides are
    /// in-crate, which makes it a permanent gate rather than one that dies with the reference.
    #[test]
    fn the_reversible_eigensolve_agrees_with_the_independent_pade_exponential() {
        let a = 4usize;
        let pi = vec![0.37f64, 0.28, 0.21, 0.14];
        let exch = [(0usize, 1usize, 1.2f64), (0, 2, 0.5), (0, 3, 2.1), (1, 2, 0.9), (1, 3, 0.4), (2, 3, 1.7)];
        let mut q = vec![0.0f64; a * a];
        for &(i, j, e) in &exch {
            q[i * a + j] = e * pi[j];
            q[j * a + i] = e * pi[i];
        }
        for i in 0..a {
            q[i * a + i] = -(0..a).filter(|&j| j != i).map(|j| q[i * a + j]).sum::<f64>();
        }
        let qm = DMatrix::from_row_slice(a, a, &q);
        let rev = ReversibleExp::new(&qm, &pi);

        let mut worst_overall = 0.0f64;
        for &t in &[0.01f64, 0.1, 0.5, 1.0, 3.0, 10.0] {
            let eig = rev.exp_at(t);
            // Padé on `Q·t`, built as a plain Vec<Vec<f64>>.
            let scaled: crate::numerics::matexp_pade::Mat =
                (0..a).map(|i| (0..a).map(|j| q[i * a + j] * t).collect()).collect();
            let pade = crate::numerics::matexp_pade::expm_pade13(&scaled);
            let mut worst = 0.0f64;
            for i in 0..a {
                for j in 0..a {
                    worst = worst.max((eig[(i, j)] - pade[i][j]).abs());
                }
            }
            assert!(
                worst < 1e-12,
                "t={t}: the eigensolve and Padé exponentials differ by {worst} — two independent \
                 algorithms disagree, so at least one is wrong"
            );
            worst_overall = worst_overall.max(worst);
            // REVERSIBILITY of the transition matrix: π_i P_ij = π_j P_ji.
            for i in 0..a {
                for j in 0..a {
                    assert!(
                        (pi[i] * eig[(i, j)] - pi[j] * eig[(j, i)]).abs() < 1e-14,
                        "t={t}: exp(Q·t) is not reversible at ({i},{j})"
                    );
                }
            }
        }
        // ⛔ NON-VACUITY: the comparison must be of REAL matrices — at t=0 both are the identity and
        //    the agreement is free.
        // ⚠ At t=10 the chain is CLOSE to π but not within 1e-6 — ✔ measured, P[0][1] = 0.2800132
        //    against π_1 = 0.28, a 1.3e-5 residual. My first version asserted 1e-6 and failed against
        //    correct code; convergence is exponential in t, so the right fix is a longer branch, not a
        //    looser bound on an arbitrary one.
        let far = rev.exp_at(60.0);
        for j in 0..a {
            assert!(
                (far[(0, j)] - pi[j]).abs() < 1e-9,
                "at t=60 the chain has not converged to π (P[0][{j}] = {}, π_{j} = {})",
                far[(0, j)],
                pi[j]
            );
        }
        let near = rev.exp_at(0.01);
        assert!(near[(0, 0)] > 0.9, "at t=0.01 the chain has already mixed ({})", near[(0, 0)]);
    }


    // ========================================================================
    // ★★ W12 port of the `reversible_exp_cached` half of `prefels-cache-consistency.test.ts`.
    //
    // ⛔ The existing tests pin that the cache KEY is lossless (`f64_bits_eq`), but NOTHING asserted
    // the end-to-end PURITY: that a value read through a warm cache equals the value a cold cache
    // would have produced. A cache is only legitimate if it is invisible, and this one is an LRU with
    // move-to-front, so a key collision or an eviction bug returns a plausible matrix for the WRONG
    // generator — a silent wrong likelihood, not a crash.
    // ========================================================================

    fn gtr(pi: &[f64], exch: &[f64]) -> (Vec<f64>, Vec<f64>) {
        (crate::kernels::block_gibbs::build_gtr_q(exch, pi, true), pi.to_vec())
    }

    /// **A warm cache returns exactly what a cold one would — over an INTERLEAVED sequence.**
    ///
    /// ⚠ Interleaved on purpose: evaluating each generator once would never exercise a hit at all, and
    /// evaluating them in blocks would never exercise an EVICTION-then-reload. The round-robin is what
    /// makes the LRU actually churn.
    #[test]
    fn the_reversible_exp_cache_is_invisible_to_its_callers() {
        let gens: Vec<(Vec<f64>, Vec<f64>)> = vec![
            gtr(&[0.3, 0.2, 0.25, 0.25], &[1.0, 2.0, 0.8, 1.3, 0.9, 1.7]),
            gtr(&[0.25, 0.25, 0.25, 0.25], &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            gtr(&[0.1, 0.4, 0.3, 0.2], &[2.0, 0.5, 1.1, 0.4, 3.0, 0.7]),
        ];
        // The cold answer for each (computed BEFORE any of them is cached, via the uncached ctor).
        let cold: Vec<DMatrix<Real>> = gens.iter()
            .map(|(q, pi)| ReversibleExp::new(&DMatrix::from_row_slice(4, 4, q), pi).log_exp_at(0.37))
            .collect();

        // ⛔ NON-VACUITY: the three generators must give DIFFERENT answers, or "returned the right one"
        //    is satisfied by returning any of them.
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d: f64 = cold[i].iter().zip(cold[j].iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(d > 1e-3, "generators {i} and {j} agree to {d} — the fixture cannot discriminate");
            }
        }

        // Round-robin, long enough to force hits AND to churn the LRU.
        for k in 0..60usize {
            let i = k % 3;
            let (q, pi) = &gens[i];
            let got = reversible_exp_cached(q, 4, pi).log_exp_at(0.37);
            for (g, c) in got.iter().zip(cold[i].iter()) {
                assert_eq!(g.to_bits(), c.to_bits(), "iteration {k}, generator {i}: cache returned {g}, cold gives {c}");
            }
        }
    }

    /// **A generator differing by `1e-15` must NOT share a cache entry — the key is BITS, not a
    /// tolerance.**
    ///
    /// ⛔ Reachable rather than theoretical: the GTR block-Gibbs proposes a fresh `Q` on every accept,
    /// and consecutive proposals differ by tiny amounts. A key that compared with a tolerance would
    /// hand the proposal the CURRENT state's transition matrix, so the move would score as if it
    /// changed nothing — an acceptance computed against the wrong proposal.
    ///
    /// ⚠ **THE PERTURBATION SIZE IS MEASURED, not chosen for roundness, and my first attempt at this
    /// test could not bite.** It nudged by ONE ULP (~2.8e-17), and ✔ measured, a one-ULP input leaves
    /// `log_exp_at` BIT-IDENTICAL on this generator (0 of 16 entries move at 1e-17 AND at 1e-16; 14 of
    /// 16 move at 1e-15). So a one-ULP fixture is satisfied by a tolerant key and proves nothing. The
    /// nudge here is the smallest that is observable at the OUTPUT while still being orders of
    /// magnitude below any tolerance a "same model" comparison would use.
    #[test]
    fn a_tiny_difference_in_the_generator_is_a_different_cache_key() {
        let (q, pi) = gtr(&[0.3, 0.2, 0.25, 0.25], &[1.0, 2.0, 0.8, 1.3, 0.9, 1.7]);
        let mut q2 = q.clone();
        q2[1] += 1e-15; // one OFF-DIAGONAL entry (the diagonal is a derived row-sum)

        let a = reversible_exp_cached(&q, 4, &pi).log_exp_at(0.37);
        let b = reversible_exp_cached(&q2, 4, &pi).log_exp_at(0.37);
        let cold_b = ReversibleExp::new(&DMatrix::from_row_slice(4, 4, &q2), &pi).log_exp_at(0.37);
        for (x, y) in b.iter().zip(cold_b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "the nudged generator got the cached neighbour's answer");
        }
        // ⛔ NON-VACUITY: the nudge must be OBSERVABLE at the output, or a tolerant key would pass.
        let moved = a.iter().zip(cold_b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert!(moved >= 8, "only {moved}/16 entries moved — the nudge is below the output's resolution");
    }
}
