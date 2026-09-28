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

use crate::detm::DetMath;
use crate::math::Real;
use nalgebra::{DMatrix, DVector};

/// One-time reversible eigendecomposition of a rate matrix `Q` (reversible
/// w.r.t. equilibrium `π`), so `exp(Q·t)` at MANY branch lengths amortises the
/// O(n³) factorisation instead of re-running Padé scaling-and-squaring per `t`.
pub struct ReversibleExp {
    d_half: Vec<Real>,     // √π_i
    d_inv_half: Vec<Real>, // 1/√π_i
    u: DMatrix<Real>,      // eigenvectors of S (columns)
    lambda: DVector<Real>, // eigenvalues of S
    n: usize,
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
        // TS fallback BEFORE the engine peel (engine.rs), so they never reach here in a correct run;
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
        Self { d_half, d_inv_half, u: se.eigenvectors, lambda: se.eigenvalues, n }
    }

    /// `exp(Q·t)` as a dense `n×n` matrix.
    pub fn exp_at(&self, t: Real) -> DMatrix<Real> {
        let n = self.n;
        // W = U · diag(exp(λ·t)) — scale each eigenvector column.
        let mut w = self.u.clone();
        for m in 0..n {
            let e = (self.lambda[m] * t).dexp();
            for i in 0..n {
                w[(i, m)] *= e;
            }
        }
        // P_sym = W · Uᵀ = U exp(Λt) Uᵀ; then de-symmetrise by D^{∓½}.
        let p_sym = &w * self.u.transpose();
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

#[cfg(test)]
mod tests {
    use super::*;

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
