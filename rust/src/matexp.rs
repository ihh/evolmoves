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
