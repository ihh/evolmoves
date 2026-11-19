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

/// ⚠ **STOPGAP, NOT THE RESTING STATE — tracked for removal (task #190).**  Ian, 2026-11-19: invisible
/// clamps/guards/thresholds "accumulate in AI-generated codebases like amyloid plaques"; it is almost
/// always better to switch to a small-epsilon approximation — a formulation uniformly accurate through
/// the degenerate limit — than to detect the bad case and branch.  This constant is a threshold branch.
/// Both of its arms are correct and the value is derived rather than guessed, which makes it better
/// than a clamp, but it is still invisible in the output and will sit here until deliberately removed.
///
/// THE REFORMULATION THAT REPLACES IT (task #190) changes coordinates so the small quantity never
/// reaches a denominator: peel in the SYMMETRISED basis, `L~[i] = √π_i·L[i]`, so Felsenstein reads
/// `L~_node[i] = Σ_j P_sym[i][j]·L~_child[j]` — algebraically identical, with `1/√π` absent from the
/// recursion; the root read-off `Σ_i √π_i·L~_root[i]` multiplies BY the small quantity, harmlessly.
/// Paired with the identity-explicit `exp(St) = I + U·diag(expm1(λt))·Uᵀ` for forming `P_sym`, that
/// closes BOTH routes into this pathology at once — tiny equilibrium frequency (#189, here) and tiny
/// branch length (#187) — since they are one phenomenon: fixed absolute noise against a vanishing
/// signal.  It also removes the reason `log_exp_at`'s `max(v, 0)` exists, which is what made #189
/// silent.  Until then, keep this: reverting it restores a measured silent wrong answer (+4817).
///
/// Smallest equilibrium frequency for which the symmetric-eigensolve route is numerically usable.
///
/// DERIVED, not chosen. `exp_at` recovers `P` from the symmetrised `P_sym` by
/// `P_ij = (1/√π_i)·P_sym_ij·√π_j`, and `P_sym` is computed to fixed ABSOLUTE accuracy
/// `ε ≈ 1e-16` however small its true value is.  The de-symmetrisation therefore amplifies that
/// absolute noise by `1/√π_min`, giving an absolute error in `P` of about `ε/√π_min`.  Requiring
/// that to stay below `1e-9` — far under probability scale — gives `√π_min > 1e-7`, i.e.
/// `π_min > 1e-14`.
///
/// ⚠ The pre-existing guard at `ReversibleExp::new` was `if x > 0.0 { 1.0/x }`, which catches π
/// EXACTLY zero and nothing else.  `π = 3.3e-61` is `> 0.0`, so `1/√π = 1.7e30` passed straight
/// through: that is a guard against dividing by ZERO, not against dividing by something
/// catastrophically SMALL.  Measured consequence (task #189): a `--sample-cat` chain whose sparse
/// Dirichlet profile (α_Z ≈ 0.26) drifted one component to 3.3e-61 produced `exp(Q·t)` entries of
/// 8.4e13 — not transition probabilities — which `log_exp_at`'s `max(v,0)` clamp and the
/// Felsenstein `sum > 0.0` guard passed on as FINITE, yielding a positive log-likelihood (+4817)
/// from a chain that exited 0 with empty stderr.  A single column of 10 taxa scored +173.59.
///
/// Every real model sits orders of magnitude above this floor (LG08's smallest π is ~0.01), so the
/// fallback is unreachable for them and this is byte-neutral for every currently-working run — a
/// claim that is MEASURED in the commit that introduces it, not assumed.
pub const PI_COND_FLOOR: Real = 1e-14;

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
        // kill rounding asymmetry before the symmetric eigensolver.
        let mut s = DMatrix::<Real>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                s[(i, j)] = d_half[i] * q[(i, j)] * d_inv_half[j];
            }
        }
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
        // Conditioning check on π (task #189).  The eigensolve is still BUILT — it is cheap relative
        // to a chain and keeps this constructor infallible — but `exp_at` will bypass it when the
        // de-symmetrisation cannot be trusted.  The predicate is on the MINIMUM π, because the
        // amplification factor is `1/√π_min`.
        let q_ill_conditioned = if pi.iter().any(|&p| p.is_finite() && p < PI_COND_FLOOR) {
            Some(q.clone())
        } else {
            None
        };
        Self { d_half, d_inv_half, u: se.eigenvectors, lambda: se.eigenvalues, n, q_ill_conditioned }
    }

    /// `exp(Q·t)` as a dense `n×n` matrix.
    pub fn exp_at(&self, t: Real) -> DMatrix<Real> {
        let n = self.n;
        // ILL-CONDITIONED π (task #189): the de-symmetrisation below would amplify `P_sym`'s fixed
        // absolute round-off by `1/√π_min` and return entries far outside [0,1].  Exponentiate
        // `Q·t` directly instead — the shared Padé-13 has no `1/√π` step, and was MEASURED stable
        // on exactly the profile where the eigensolve returns 8.4e13
        // (`rust/tests/cat_degenerate_profile.rs::pade_is_stable_where_the_reversible_eigensolve_is_not`).
        if let Some(q) = &self.q_ill_conditioned {
            let scaled: crate::numerics::matexp_pade::Mat =
                (0..n).map(|i| (0..n).map(|j| q[(i, j)] * t).collect()).collect();
            let e = crate::numerics::matexp_pade::expm_pade13(&scaled);
            let mut p = DMatrix::<Real>::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    p[(i, j)] = e[i][j];
                }
            }
            return p;
        }
        // W = U · diag(exp(λ·t)) — scale each eigenvector column.
        let mut w = self.u.clone();
        for m in 0..n {
            let e = (self.lambda[m] * t).dexp();
            for i in 0..n {
                w[(i, m)] *= e;
            }
        }
        // P_sym = W · Uᵀ = U exp(Λt) Uᵀ; then de-symmetrise by D^{∓½}.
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
        let p_sym = if crate::numerics::detgemm::is_reproducible() {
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
            DMatrix::<Real>::from_row_slice(n, n, &psym_rm)
        } else {
            &w * self.u.transpose()
        };
        let mut p = DMatrix::<Real>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                p[(i, j)] = self.d_inv_half[i] * p_sym[(i, j)] * self.d_half[j];
            }
        }
        p
    }

    /// `ln(max(exp(Q·t)_ij, 0))` as a dense `n×n` matrix — the log-transition
    /// matrix the Felsenstein pruning consumes directly.  The `max(·, 0)` clamp
    /// matches the TS felsenstein path's `Util.dlog(Math.max(v, 0))`: a tiny
    /// NEGATIVE entry from the eigen reconstruction of a structural zero maps to
    /// `−∞` (the intended structural zero), not `NaN`; a genuine `NaN`
    /// propagates as `NaN` (matching `Math.max(NaN, 0) = NaN`, `log(NaN) = NaN`).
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
        // Validated identical to the wasm `dense_reversible_exp_wasm(...).log_exp_at(0.5)` bitsum (2026-10-20).
        assert_eq!(bits, 2231312022653313836, "exp_at (eigensolve+detgemm) diverged from wasm");
        assert_eq!(p[(0, 0)].to_bits(), 0xbfd7_a46d_f87e_6a9b);
        assert_eq!(p[(5, 7)].to_bits(), 0xc011_6fc9_ea0d_7ac1);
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
}
