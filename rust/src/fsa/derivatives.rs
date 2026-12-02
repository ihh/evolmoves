//! Closed-form analytic τ-derivatives of the FSA objective.
//!
//! Mirrors `ts/fsa/derivatives.ts` line-for-line at f64 precision.  The
//! `g(x) = (e^x − 1)/x` Taylor branch (|x| < 1e-2) avoids the catastrophic
//! cancellation that hits the closed form at the λ = μ regime.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;
use crate::fsa::{S, M, I, D, E};
use nalgebra::DMatrix;

/// `g(x) = (e^x − 1)/x` and its first two derivatives.  Taylor for |x| < 1e-2.
#[derive(Clone, Copy, Debug)]
pub struct GDerivs {
    pub g: Real,
    pub g1: Real,
    pub g2: Real,
}

#[inline]
pub fn g_and_derivs(x: Real) -> GDerivs {
    if x.abs() < 1e-2 {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x3 * x;
        let x5 = x4 * x;
        let g  = 1.0 + x / 2.0 + x2 / 6.0  + x3 / 24.0  + x4 / 120.0 + x5 / 720.0;
        let g1 = 0.5           + x / 3.0 + x2 / 8.0   + x3 / 30.0   + x4 / 144.0;
        let g2 = 1.0 / 3.0     + x / 4.0 + x2 / 10.0  + x3 / 36.0   + x4 / 168.0;
        return GDerivs { g, g1, g2 };
    }
    let ex = x.dexp();
    let x2 = x * x;
    let x3 = x2 * x;
    let g  = (ex - 1.0) / x;
    let g1 = ((x - 1.0) * ex + 1.0) / x2;
    let g2 = ((x2 - 2.0 * x + 2.0) * ex - 2.0) / x3;
    GDerivs { g, g1, g2 }
}

/// α, Φ, β, γ and their first two τ-derivatives.
#[derive(Clone, Copy, Debug)]
pub struct ChiAtoms {
    pub alpha: Real, pub alpha1: Real, pub alpha2: Real,
    pub phi:   Real, pub phi1:   Real, pub phi2:   Real,
    pub beta:  Real, pub beta1:  Real, pub beta2:  Real,
    pub gamma: Real, pub gamma1: Real, pub gamma2: Real,
}

pub fn chi_atoms(lambda: Real, mu: Real, tau: Real) -> ChiAtoms {
    // α (survival) and Φ = 1 − α
    let alpha  = (-mu * tau).dexp();
    let alpha1 = -mu * alpha;
    let alpha2 = mu * mu * alpha;
    let phi    = 1.0 - alpha;
    let phi1   = mu * alpha;
    let phi2   = -mu * mu * alpha;

    // β via the g(x) construction (no branch, finite at λ=μ)
    let eps = mu - lambda;
    let x = eps * tau;
    let GDerivs { g, g1, g2 } = g_and_derivs(x);
    let rho  = g;
    let rho1 = eps * g1;
    let rho2 = eps * eps * g2;
    let w  = tau * rho;
    let w1 = rho + tau * rho1;
    let w2 = 2.0 * rho1 + tau * rho2;
    let delta = mu * w + 1.0;
    let beta  = (lambda * w) / delta;
    let beta1 = (lambda * w1) / (delta * delta);
    let beta2 = (lambda * (w2 * delta - 2.0 * mu * w1 * w1)) / (delta * delta * delta);

    // γ = 1 − (μ/λ) · β / Φ
    let c = mu / lambda;
    let rr = beta / phi;
    let gamma = 1.0 - c * rr;
    let m_term = beta1 * phi - beta * phi1;
    let rr1 = m_term / (phi * phi);
    let gamma1 = -c * rr1;
    let m_prime = beta2 * phi - beta * phi2;
    let rr2 = (m_prime * phi - 2.0 * m_term * phi1) / (phi * phi * phi);
    let gamma2 = -c * rr2;

    ChiAtoms { alpha, alpha1, alpha2, phi, phi1, phi2, beta, beta1, beta2, gamma, gamma1, gamma2 }
}

/// 4-vector (M, I, D, E) of column atoms for one source row of χ.
struct ProdAtoms {
    v: [Real; 4],
    d1: [Real; 4],
    d2: [Real; 4],
}

fn prod_atoms(
    kappa: Real,
    alpha: Real, alpha1: Real, alpha2: Real,
    phi: Real,   phi1: Real,   phi2: Real,
    b: Real,     b1: Real,     b2: Real,
) -> ProdAtoms {
    // dest M
    let m_  = kappa * alpha * (1.0 - b);
    let m1_ = kappa * (alpha1 * (1.0 - b) - alpha * b1);
    let m2_ = kappa * (alpha2 * (1.0 - b) - 2.0 * alpha1 * b1 - alpha * b2);
    // dest I
    let i_  = b;
    let i1_ = b1;
    let i2_ = b2;
    // dest D
    let d_  = kappa * phi * (1.0 - b);
    let d1_ = kappa * (phi1 * (1.0 - b) - phi * b1);
    let d2_ = kappa * (phi2 * (1.0 - b) - 2.0 * phi1 * b1 - phi * b2);
    // dest E
    let e_  = (1.0 - kappa) * (1.0 - b);
    let e1_ = -(1.0 - kappa) * b1;
    let e2_ = -(1.0 - kappa) * b2;
    ProdAtoms {
        v:  [m_, i_, d_, e_],
        d1: [m1_, i1_, d1_, e1_],
        d2: [m2_, i2_, d2_, e2_],
    }
}

/// χ matrix and its first two τ-derivatives.  State order (S, M, I, D, E).
#[derive(Clone, Debug)]
pub struct ChiMats {
    pub chi:  [[Real; 5]; 5],
    pub chi1: [[Real; 5]; 5],
    pub chi2: [[Real; 5]; 5],
}

pub fn chi_and_derivs(lambda: Real, mu: Real, r: Real, tau: Real) -> ChiMats {
    let atoms = chi_atoms(lambda, mu, tau);
    let kappa = lambda / mu;
    let a = prod_atoms(
        kappa,
        atoms.alpha, atoms.alpha1, atoms.alpha2,
        atoms.phi, atoms.phi1, atoms.phi2,
        atoms.beta, atoms.beta1, atoms.beta2,
    );
    let b = prod_atoms(
        kappa,
        atoms.alpha, atoms.alpha1, atoms.alpha2,
        atoms.phi, atoms.phi1, atoms.phi2,
        atoms.gamma, atoms.gamma1, atoms.gamma2,
    );

    let cols = [M, I, D, E];
    let mut chi  = [[0.0; 5]; 5];
    let mut chi1 = [[0.0; 5]; 5];
    let mut chi2 = [[0.0; 5]; 5];

    // Row S: factor 1, no self-loop, A atoms
    for (k, &j) in cols.iter().enumerate() {
        chi[S][j]  = a.v[k];
        chi1[S][j] = a.d1[k];
        chi2[S][j] = a.d2[k];
    }
    // Rows M, I: (1−r)·A + r on diagonal
    for &src in &[M, I] {
        for (k, &j) in cols.iter().enumerate() {
            chi[src][j]  = (1.0 - r) * a.v[k] + if j == src { r } else { 0.0 };
            chi1[src][j] = (1.0 - r) * a.d1[k];
            chi2[src][j] = (1.0 - r) * a.d2[k];
        }
    }
    // Row D: (1−r)·B + r on diagonal
    for (k, &j) in cols.iter().enumerate() {
        chi[D][j]  = (1.0 - r) * b.v[k] + if j == D { r } else { 0.0 };
        chi1[D][j] = (1.0 - r) * b.d1[k];
        chi2[D][j] = (1.0 - r) * b.d2[k];
    }
    ChiMats { chi, chi1, chi2 }
}

/// Convenience: copy a 2D Vec<Vec<Real>> as a `DMatrix`.
fn copy_as_dmatrix(rows: &[Vec<Real>]) -> DMatrix<Real> {
    let n = rows.len();
    let m = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut mat = DMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            mat[(i, j)] = rows[i][j];
        }
    }
    mat
}

/// matrix-exp of (Q · τ) via the SHARED scaling-&-squaring Padé-13
/// (`crate::numerics::matexp_pade::expm_pade13` ⇄ `ts/timetree/expm.ts expmPade13`, bit-identical
/// across tiers by construction — the MASCO Inc-19 shared impl).  Previously nalgebra's
/// `.exp()` (a DIFFERENT Padé), which diverged from the TS mathjs `math.expm` tier at ~1e-10
/// and could flip a BioNJ guide-tree pair-selection near-tie on near-saturated input (the
/// model-finder guide reproducibility bug; TS is now on the same shared Padé).  `Q·τ` is
/// scaled element-wise (`q[i][j]·τ` == TS `scaleMat(Q, τ)`).
pub fn expm_q_tau(q_rows: &[Vec<Real>], tau: Real) -> DMatrix<Real> {
    let scaled: crate::numerics::matexp_pade::Mat =
        q_rows.iter().map(|row| row.iter().map(|&x| x * tau).collect()).collect();
    let p = crate::numerics::matexp_pade::expm_pade13(&scaled);
    let n = p.len();
    let mut out = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = p[i][j];
        }
    }
    out
}

/// Matrix product with the SAME i-k-j accumulation order (and exact-zero skip) as TS
/// `matmul` in `ts/fsa/derivatives.ts` — load-bearing for cross-tier bit-identity of the
/// distance-Newton emission terms (`Q·P`, `Q²·P`).  nalgebra's `*` uses a different
/// accumulation order, which left a ULP-level residual that could flip a BioNJ near-tie.
fn matmul_ikj(a: &DMatrix<Real>, b: &DMatrix<Real>) -> DMatrix<Real> {
    let n = a.nrows();
    let p = a.ncols();
    let m = b.ncols();
    let mut out = DMatrix::zeros(n, m);
    for i in 0..n {
        for k in 0..p {
            let aik = a[(i, k)];
            if aik == 0.0 {
                continue;
            }
            for j in 0..m {
                out[(i, j)] += aik * b[(k, j)];
            }
        }
    }
    out
}

/// FSA τ-objective derivatives in u = log τ space (the Newton variable).
///
/// Returns `(Q1, Q2, gLog, hLog)` exactly as the TS implementation:
///   gLog = τ · Q1
///   hLog = τ² · Q2 + τ · Q1
///
/// `n` is the 5×5 expected transition-count matrix; `w` is the A×A expected
/// match-emission counts indexed `[ancestor, descendant]`.
pub fn tau_objective_derivs(
    lambda: Real, mu: Real, r: Real, tau: Real,
    qsub_rows: &[Vec<Real>],
    n: &[[Real; 5]; 5],
    w_rows: &[Vec<Real>],
    use_indels: bool,
) -> (Real, Real, Real, Real) {
    // --- transition (indel) term; dropped in the substitution-only objective (TS `useIndels=false`) ---
    let mut t1 = 0.0;
    let mut t2 = 0.0;
    if use_indels {
        let cm = chi_and_derivs(lambda, mu, r, tau);
        for i in 0..5 {
            for j in 0..5 {
                let nij = n[i][j];
                if nij == 0.0 { continue; }
                let cij = cm.chi[i][j];
                if cij <= 0.0 { continue; }
                let ratio = cm.chi1[i][j] / cij;
                t1 += nij * ratio;
                t2 += nij * (cm.chi2[i][j] / cij - ratio * ratio);
            }
        }
    }
    // Emission term: needs P = exp(Q τ), Q·P, Q²·P
    let p = expm_q_tau(qsub_rows, tau);
    let q = copy_as_dmatrix(qsub_rows);
    let qp = matmul_ikj(&q, &p);
    let q2p = matmul_ikj(&q, &qp);
    let mut e1 = 0.0;
    let mut e2 = 0.0;
    let a_size = p.nrows();
    for a in 0..a_size {
        for b in 0..a_size {
            let wab = w_rows[a][b];
            if wab == 0.0 { continue; }
            let pab = p[(a, b)];
            if pab <= 0.0 { continue; }
            let ratio = qp[(a, b)] / pab;
            e1 += wab * ratio;
            e2 += wab * (q2p[(a, b)] / pab - ratio * ratio);
        }
    }
    let q1 = t1 + e1;
    let q2 = t2 + e2;
    let g_log = tau * q1;
    let h_log = tau * tau * q2 + tau * q1;
    (q1, q2, g_log, h_log)
}

/// FSA τ-objective value (for FD verification and convergence diagnostics).
pub fn tau_objective_value(
    lambda: Real, mu: Real, r: Real, tau: Real,
    qsub_rows: &[Vec<Real>],
    pi: &[Real],
    n: &[[Real; 5]; 5],
    w_rows: &[Vec<Real>],
    use_indels: bool,
) -> Real {
    let mut t_term = 0.0;
    if use_indels {
        let cm = chi_and_derivs(lambda, mu, r, tau);
        for i in 0..5 {
            for j in 0..5 {
                let nij = n[i][j];
                if nij == 0.0 { continue; }
                let cij = cm.chi[i][j];
                if cij <= 0.0 { continue; }
                t_term += nij * cij.dln();
            }
        }
    }
    let p = expm_q_tau(qsub_rows, tau);
    let mut e_term = 0.0;
    let a_size = p.nrows();
    for a in 0..a_size {
        for b in 0..a_size {
            let wab = w_rows[a][b];
            if wab == 0.0 { continue; }
            let pab = p[(a, b)];
            if pab <= 0.0 { continue; }
            e_term += wab * (pi[a].dln() + pab.dln());
        }
    }
    t_term + e_term
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At x → 0, g → 1, g1 → 1/2, g2 → 1/3.
    #[test]
    fn g_limits_at_zero() {
        let r = g_and_derivs(0.0);
        assert!((r.g - 1.0).abs() < 1e-15);
        assert!((r.g1 - 0.5).abs() < 1e-15);
        assert!((r.g2 - 1.0 / 3.0).abs() < 1e-15);
    }

    /// At x = 0.5, the exp branch should give the exact closed form.
    #[test]
    fn g_at_half() {
        let r = g_and_derivs(0.5);
        let ex = 0.5_f64.dexp();
        let g_exact  = (ex - 1.0) / 0.5;
        let g1_exact = ((0.5 - 1.0) * ex + 1.0) / 0.25;
        let g2_exact = ((0.25 - 1.0 + 2.0) * ex - 2.0) / 0.125;
        assert!((r.g - g_exact).abs()   < 1e-15, "g mismatch: {} vs {}", r.g, g_exact);
        assert!((r.g1 - g1_exact).abs() < 1e-14);
        assert!((r.g2 - g2_exact).abs() < 1e-14);
    }

    /// FD check of τ-objective gradient at a representative point.
    #[test]
    fn td_objective_fd_check() {
        let lambda = 0.03;
        let mu = 0.032;
        let r = 0.65;
        let tau = 0.8;
        // 2x2 Q (binary alphabet for simplicity); rates 1
        let q_rows = vec![
            vec![-1.0,  1.0],
            vec![ 1.0, -1.0],
        ];
        let pi = vec![0.5, 0.5];
        // toy counts
        let mut n = [[0.0; 5]; 5];
        n[S][M] = 1.0;
        n[M][M] = 3.0;
        n[M][I] = 1.0;
        n[I][M] = 1.0;
        n[M][E] = 1.0;
        let w_rows = vec![
            vec![2.0, 1.0],
            vec![1.0, 2.0],
        ];
        // dQ/dτ via FD on value
        let h = 1e-6;
        let v0 = tau_objective_value(lambda, mu, r, tau - h, &q_rows, &pi, &n, &w_rows, true);
        let v1 = tau_objective_value(lambda, mu, r, tau + h, &q_rows, &pi, &n, &w_rows, true);
        let fd = (v1 - v0) / (2.0 * h);
        let (q1, _q2, _gl, _hl) = tau_objective_derivs(lambda, mu, r, tau, &q_rows, &n, &w_rows, true);
        assert!((q1 - fd).abs() < 1e-7, "Q1 vs FD: {} vs {}", q1, fd);
    }

    /// At λ = μ, the formula must remain finite (no 0/0).
    #[test]
    fn lambda_equals_mu_no_singularity() {
        let lambda = 0.03;
        let mu = 0.03;
        let tau = 1.0;
        let atoms = chi_atoms(lambda, mu, tau);
        assert!(atoms.beta.is_finite());
        assert!(atoms.beta1.is_finite());
        assert!(atoms.beta2.is_finite());
        assert!(atoms.gamma.is_finite());
        assert!(atoms.gamma1.is_finite());
        assert!(atoms.gamma2.is_finite());
    }

    // ========================================================================
    // ★★ W12 port of the CLOSED-FORM half of `ts/__tests__/fsa-derivatives.test.ts`.
    //
    // ⛔ The existing tests pin FINITENESS and a single-point gradient finite-difference. Finiteness
    // is the weakest possible statement about a `0/0` branch: `lambda_equals_mu_no_singularity` would
    // stay green if the λ = μ arm returned ANY finite number.
    // ========================================================================

    /// **β against the TEXTBOOK closed form `λ(η − α)/(μη − λα)` with `η = e^{−λτ}`, `α = e^{−μτ}`.**
    ///
    /// ⛔ The shipped form is written to avoid cancellation, so it shares almost no arithmetic with the
    /// textbook one — which is what makes this a cross-check rather than a restatement. ⚠ Checked away
    /// from λ = μ, where the textbook expression is well-conditioned; the degenerate case has its own
    /// closed form below.
    #[test]
    fn beta_matches_the_textbook_closed_form_away_from_the_degenerate_point() {
        for &(lambda, mu, tau) in &[
            (0.01f64, 0.011f64, 1.0f64), (0.03, 0.05, 0.4), (0.2, 0.05, 2.5), (0.001, 0.9, 0.7),
        ] {
            let a = chi_atoms(lambda, mu, tau);
            let eta = (-lambda * tau).exp();
            let alpha = (-mu * tau).exp();
            let want = lambda * (eta - alpha) / (mu * eta - lambda * alpha);
            assert!(
                (a.beta - want).abs() <= 1e-9 * want.abs().max(1e-12),
                "λ={lambda} μ={mu} τ={tau}: β = {} vs textbook {want}", a.beta
            );
            // γ = 1 − (μ/λ)·β/Φ — the identity that ties the third atom to the first two.
            let gamma_want = 1.0 - (mu / lambda) * a.beta / a.phi;
            assert!(
                (a.gamma - gamma_want).abs() <= 1e-9 * gamma_want.abs().max(1e-12),
                "λ={lambda} μ={mu} τ={tau}: γ = {} vs 1 − (μ/λ)β/Φ = {gamma_want}", a.gamma
            );
        }
    }

    /// **AT λ = μ, β IS THE L'HÔPITAL LIMIT `s/(1+s)` with `s = μτ` — not merely finite.**
    ///
    /// ⛔ The textbook form is `0/0` there, so the arm that handles it is a separate branch, and
    /// `lambda_equals_mu_no_singularity` asserts only that it returns a number. ⚠ And the limit must
    /// also be APPROACHED continuously from both sides, or the branch is computing a different
    /// function that happens to be finite — which is exactly what a wrong L'Hôpital expansion looks
    /// like.
    #[test]
    fn at_lambda_equals_mu_beta_is_the_lhopital_limit_and_is_approached_continuously() {
        for &(mu, tau) in &[(0.03f64, 1.0f64), (0.5, 0.4), (0.011, 7.0)] {
            let s = mu * tau;
            let want = s / (1.0 + s);
            let got = chi_atoms(mu, mu, tau).beta;
            assert!((got - want).abs() < 1e-12, "μ={mu} τ={tau}: β = {got} vs s/(1+s) = {want}");

            // Continuity: nudging λ off μ must land essentially on the same value.
            for eps in [1e-7f64, -1e-7, 1e-9, -1e-9] {
                let near = chi_atoms(mu * (1.0 + eps), mu, tau).beta;
                assert!(
                    (near - want).abs() < 1e-6,
                    "μ={mu} τ={tau} ε={eps}: β = {near} vs the limit {want} — the two branches disagree"
                );
            }
        }
        // ⛔ NON-VACUITY: `s/(1+s)` must genuinely VARY over the cases, or "β equals the limit" is a
        //    statement about a constant.
        let a = 0.03f64 * 1.0 / (1.0 + 0.03 * 1.0);
        let b = 0.5f64 * 0.4 / (1.0 + 0.5 * 0.4);
        assert!((a - b).abs() > 1e-3, "the fixtures do not separate the limit values");
    }

    /// **χ IS A TRANSITION MATRIX: every live row sums to 1.**
    ///
    /// ⛔ The row-sum is what catches a MIS-ASSEMBLED χ — a cell routed to the wrong column — which a
    /// mis-SCALED one would not show. ⚠ The two derivative matrices must then sum to ZERO per row, for
    /// the same reason: differentiating a constant 1 gives 0, so a derivative that broke the identity
    /// would be the derivative of something else.
    #[test]
    fn the_chi_rows_sum_to_one_and_its_derivative_rows_sum_to_zero() {
        for &(lambda, mu, r, tau) in &[
            (0.01f64, 0.011f64, 0.4f64, 1.0f64), (0.03, 0.05, 0.0, 0.4), (0.2, 0.05, 0.8, 2.5),
        ] {
            let m = chi_and_derivs(lambda, mu, r, tau);
            // Rows S(0), M(1), I(2), D(3) are live; E(4) is absorbing.
            for row in 0..4usize {
                let s: f64 = (0..5).map(|c| m.chi[row][c]).sum();
                assert!((s - 1.0).abs() < 1e-9, "λ={lambda} μ={mu} r={r} τ={tau}: χ row {row} sums to {s}");
                let d1: f64 = (0..5).map(|c| m.chi1[row][c]).sum();
                let d2: f64 = (0..5).map(|c| m.chi2[row][c]).sum();
                assert!(d1.abs() < 1e-9, "χ' row {row} sums to {d1}, not 0");
                assert!(d2.abs() < 1e-9, "χ'' row {row} sums to {d2}, not 0");
            }
            // ⛔ NON-VACUITY: χ must have several NON-ZERO entries per live row, or "sums to 1" is
            //    satisfied by a one-hot matrix that encodes nothing.
            for row in 0..4usize {
                let nz = (0..5).filter(|&c| m.chi[row][c].abs() > 1e-12).count();
                assert!(nz >= 2, "χ row {row} has only {nz} non-zero entries");
            }
        }
    }

    /// **The SECOND derivative against central differences of the ANALYTIC first — one order better
    /// than differencing the value.**
    ///
    /// ⛔ Differencing the VALUE to check `χ''` loses two orders of accuracy and would need a loose
    /// tolerance that a real error could hide inside. Differencing the analytic `χ'` tests the second
    /// derivative against an independent quantity at ~1e-7. ⚠ Including λ = μ, which is where the
    /// derivative branches are most likely to be written separately and so most likely to diverge.
    #[test]
    fn the_second_derivative_matches_central_differences_of_the_analytic_first() {
        let h = 1e-5f64;
        for &(lambda, mu, r, tau) in &[
            (0.01f64, 0.011f64, 0.4f64, 1.0f64),
            (0.03, 0.05, 0.0, 0.4),
            (0.2, 0.05, 0.8, 2.5),
            (0.03, 0.03, 0.4, 1.0), // λ = μ — the degenerate branch
            (0.03, 0.03, 0.0, 0.9),
            (0.5, 0.5, 0.9, 0.3),
        ] {
            let mid = chi_and_derivs(lambda, mu, r, tau);
            let up = chi_and_derivs(lambda, mu, r, tau + h);
            let dn = chi_and_derivs(lambda, mu, r, tau - h);
            let mut worst = 0.0f64;
            for row in 0..5usize {
                for col in 0..5usize {
                    let fd = (up.chi1[row][col] - dn.chi1[row][col]) / (2.0 * h);
                    let d = (fd - mid.chi2[row][col]).abs();
                    assert!(
                        d <= 1e-6 * mid.chi2[row][col].abs().max(1.0),
                        "λ={lambda} μ={mu} r={r} τ={tau} [{row}][{col}]: χ'' = {} vs FD {fd}", mid.chi2[row][col]
                    );
                    worst = worst.max(d);
                }
            }
            // ⛔ NON-VACUITY: the second derivative must be genuinely NON-ZERO somewhere, or the
            //    comparison is 0 against 0.
            let mx = (0..5).flat_map(|i| (0..5).map(move |j| (i, j)))
                .map(|(i, j)| mid.chi2[i][j].abs()).fold(0.0f64, f64::max);
            assert!(mx > 1e-6, "λ={lambda} μ={mu} τ={tau}: χ'' is essentially zero (max {mx:.3e})");
            let _ = worst;
        }
    }
}
