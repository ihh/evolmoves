//! Substitution rate matrix + matrix exponential.  Mirrors
//! `ts/submat.ts:DenseRateMatrix`.
//!
//! We use `nalgebra`'s eigendecomposition for `exp(Q · t)`.  This is
//! valid for diagonalisable Q (covers reversible models like LG, WAG,
//! JC, HKY, and the mixtures used in the project's tests).  For
//! non-diagonalisable Q a Padé-with-scaling-squaring implementation
//! would be needed (Higham 2005); deferred until a test fixture
//! demands it.

use crate::numerics::math::Real;
use nalgebra::{DMatrix, DVector};

/// Trait for substitution rate matrices.  Mirrors the TS `RateMatrix`
/// interface: `exp(t)` for transition probabilities and `eqm()` for
/// equilibrium.
pub trait RateMatrix {
    /// Return P(t) = exp(Q · t) as a row-major matrix of conditional
    /// probabilities.  Row i = "given ancestor i", column j =
    /// "descendant j", entry = P(j | i, t).
    fn exp(&self, time: Real) -> DMatrix<Real>;
    /// Equilibrium distribution.
    fn eqm(&self) -> Vec<Real>;
    /// Number of alphabet states (matrix dimension).
    fn size(&self) -> usize;
}

/// Dense rate matrix.  Use eigendecomposition for `exp(Q · t)`:
///
///   exp(Q · t) = V · diag(exp(λ_i · t)) · V⁻¹
///
/// where Q = V · diag(λ_i) · V⁻¹.
#[derive(Clone, Debug)]
pub struct DenseRateMatrix {
    /// Row-major rate matrix.  `q[i][j]` = rate from i to j (with the
    /// usual convention that diagonal entries are `-Σ_{j≠i} q[i][j]`).
    matrix: DMatrix<Real>,
    /// Equilibrium probabilities.
    eqm: DVector<Real>,
}

impl DenseRateMatrix {
    /// Build with uniform equilibrium and zero rates.
    pub fn new_uniform(size: usize) -> Self {
        Self {
            matrix: DMatrix::zeros(size, size),
            eqm: DVector::from_element(size, 1.0 / size as Real),
        }
    }

    pub fn new(rates: DMatrix<Real>, eqm: DVector<Real>) -> Self {
        assert_eq!(rates.nrows(), rates.ncols());
        assert_eq!(eqm.len(), rates.nrows());
        Self { matrix: rates, eqm }
    }

    /// Set the rate from `i` to `j`.  Diagonal entries are set by
    /// `set_negative_diagonal`.
    pub fn set_rate(&mut self, i: usize, j: usize, value: Real) {
        self.matrix[(i, j)] = value;
    }

    /// Set the equilibrium probability for state `i`.
    pub fn set_prob(&mut self, i: usize, value: Real) {
        self.eqm[i] = value;
    }

    /// Set the diagonal `Q[i][i]` to `-Σ_{j≠i} Q[i][j]` (row-sum-to-
    /// zero).
    pub fn set_negative_diagonal(&mut self) {
        let n = self.matrix.nrows();
        for i in 0..n {
            self.matrix[(i, i)] = 0.0;
            let row_sum: Real = (0..n).map(|j| self.matrix[(i, j)]).sum();
            self.matrix[(i, i)] = -row_sum;
        }
    }

    /// Return Q as a borrowed nalgebra matrix.
    pub fn matrix(&self) -> &DMatrix<Real> {
        &self.matrix
    }
}

impl RateMatrix for DenseRateMatrix {
    fn exp(&self, time: Real) -> DMatrix<Real> {
        // exp(Q · t).  nalgebra's MATRIX exp() (Padé + scaling/squaring) — a matrix method,
        // NOT the scalar transcendental, so it is deliberately NOT routed through detm.
        //
        // ⚠ LATENT NATIVE⇔WASM FOOTGUN (#133): nalgebra's matrix `.exp()` does scaling/squaring whose
        // internal `DMatrix*DMatrix` products dispatch the `matrixmultiply` crate (AVX/blocked on native
        // x86-64, scalar on wasm32) — the exact #132 divergence class, ~1 ULP for n≥20.  It is currently
        // reachable ONLY from #[cfg(test)] helpers (submat.rs tests + felsenstein_paired.rs:627), so it is
        // NOT in any scoring path.  MUST NOT be wired into a scoring path — use `crate::numerics::matexp::ReversibleExp`
        // (reversible → eigensolve + deterministic detgemm) or `crate::numerics::matexp_pade::expm_pade13` (shared,
        // bit-identical by construction) instead.  (Audit: native-wasm-determinism, 2026-10-20.)
        (&self.matrix * time).exp()
    }

    fn eqm(&self) -> Vec<Real> {
        self.eqm.iter().copied().collect()
    }

    fn size(&self) -> usize {
        self.matrix.nrows()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::detm::DetMath;

    /// Jukes-Cantor on 4 letters: row-sums are zero, off-diagonal
    /// rates are all 1/3, diagonal -1.  At `t = ln 2`, the off-diagonal
    /// matrix exponential should be roughly 7/24 = 0.2917... (the JC
    /// formula `(1 - exp(-4t/3)) / 4`).
    #[test]
    fn jc_exp_at_half_saturation() {
        let mut q = DenseRateMatrix::new_uniform(4);
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    q.set_rate(i, j, 1.0 / 3.0);
                }
            }
        }
        q.set_negative_diagonal();
        let p = q.exp(2.0_f64.dln());
        // Off-diagonal = (1 - exp(-4t/3)) / 4
        let expected_off = (1.0 - (-4.0 * 2.0_f64.dln() / 3.0).dexp()) / 4.0;
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    assert!((p[(i, j)] - expected_off).abs() < 1e-12);
                }
            }
            // Row sums to 1
            let row_sum: f64 = (0..4).map(|j| p[(i, j)]).sum();
            assert!((row_sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn eqm_uniform() {
        let q = DenseRateMatrix::new_uniform(20);
        let eqm = q.eqm();
        assert_eq!(eqm.len(), 20);
        for p in eqm {
            assert!((p - 0.05).abs() < 1e-15);
        }
    }
}
