/**
 * Closed-form analytic derivatives of the FSA τ-objective.
 *
 * Reference: doc/handoff `FSA_PORTING_NOTES.md` (kept in `~/tkf-mixdom`).
 * Verified at ~1e-10 vs JAX autodiff and ~1e-7 vs finite-differenced objective
 * value across λ≠μ and λ=μ regimes.  The closed form is *better-behaved* than
 * autodiff at λ=μ because the textbook β = λ(η−α)/(μη−λα) has a 0/0 there;
 * the `g(x) = (e^x − 1)/x` expansion below has no branch and no singularity.
 */

import { expmPade13, scaleMat } from '../timetree/expm';
import { Real , Util } from '../mathutil';

// SMIDE state indices (must match `ts/smide.ts`).
const S = 0, M = 1, I = 2, D = 3, E = 4;

/**
 * `g(x) = (e^x − 1)/x` and its first two derivatives.  Uses a Taylor expansion
 * for |x| ≲ 1e-2 to avoid catastrophic cancellation near x=0 (this is the
 * λ = μ regime).
 */
export function gAndDerivs(x: Real): { g: Real; g1: Real; g2: Real } {
  if (Math.abs(x) < 1e-2) {
    const x2 = x * x;
    const x3 = x2 * x;
    const x4 = x3 * x;
    const x5 = x4 * x;
    const g  = 1 + x / 2 + x2 / 6  + x3 / 24  + x4 / 120 + x5 / 720;
    const g1 = 0.5     + x / 3 + x2 / 8  + x3 / 30  + x4 / 144;
    const g2 = 1 / 3   + x / 4 + x2 / 10 + x3 / 36  + x4 / 168;
    return { g, g1, g2 };
  }
  const ex = Util.exp(x);
  const x2 = x * x;
  const x3 = x2 * x;
  const g  = (ex - 1) / x;
  const g1 = ((x - 1) * ex + 1) / x2;
  const g2 = ((x2 - 2 * x + 2) * ex - 2) / x3;
  return { g, g1, g2 };
}

/**
 * α, Φ, β, γ and their first two τ-derivatives, evaluated at (λ, μ, r, τ).
 * All quantities are scalars.  See §4b of the porting note for the formulas.
 */
export interface ChiAtoms {
  alpha: Real;  alpha1: Real;  alpha2: Real;
  Phi:   Real;  Phi1:   Real;  Phi2:   Real;
  beta:  Real;  beta1:  Real;  beta2:  Real;
  gamma: Real;  gamma1: Real;  gamma2: Real;
}

export function chiAtoms(lambda: Real, mu: Real, tau: Real): ChiAtoms {
  // α (survival) and Φ = 1 − α
  const alpha  = Util.exp(-mu * tau);
  const alpha1 = -mu * alpha;
  const alpha2 = mu * mu * alpha;
  const Phi    = 1 - alpha;
  const Phi1   = mu * alpha;
  const Phi2   = -mu * mu * alpha;

  // β via the g(x) construction (no branch, finite at λ=μ)
  const eps  = mu - lambda;
  const x    = eps * tau;
  const { g, g1, g2 } = gAndDerivs(x);
  const rho   = g;
  const rho1  = eps * g1;
  const rho2  = eps * eps * g2;
  const w     = tau * rho;
  const w1    = rho + tau * rho1;
  const w2    = 2 * rho1 + tau * rho2;
  const Delta = mu * w + 1;
  const beta  = (lambda * w) / Delta;
  const beta1 = (lambda * w1) / (Delta * Delta);
  const beta2 = (lambda * (w2 * Delta - 2 * mu * w1 * w1)) / (Delta * Delta * Delta);

  // γ = 1 − (μ/λ) · β / Φ
  const c   = mu / lambda;
  const Rr  = beta / Phi;
  const gamma = 1 - c * Rr;
  const mTerm  = beta1 * Phi - beta * Phi1;
  const Rr1    = mTerm / (Phi * Phi);
  const gamma1 = -c * Rr1;
  const mPrime = beta2 * Phi - beta * Phi2;
  const Rr2    = (mPrime * Phi - 2 * mTerm * Phi1) / (Phi * Phi * Phi);
  const gamma2 = -c * Rr2;

  return { alpha, alpha1, alpha2, Phi, Phi1, Phi2, beta, beta1, beta2, gamma, gamma1, gamma2 };
}

/**
 * Build the 4-vector (M, I, D, E) of column atoms for a single source-row of
 * χ, given the row's offspring/orphan parameter b ∈ {β, γ} and its
 * derivatives.  κ = λ/μ.
 *
 * Returns `[values, firstDerivs, secondDerivs]`, each a length-4 array indexed
 * `[M, I, D, E]`.
 */
function prodAtoms(
  kappa: Real,
  alpha: Real, alpha1: Real, alpha2: Real,
  Phi: Real,   Phi1: Real,   Phi2: Real,
  b: Real,     b1: Real,     b2: Real,
): { v: Real[]; d1: Real[]; d2: Real[] } {
  // dest M
  const M_  = kappa * alpha * (1 - b);
  const M1_ = kappa * (alpha1 * (1 - b) - alpha * b1);
  const M2_ = kappa * (alpha2 * (1 - b) - 2 * alpha1 * b1 - alpha * b2);
  // dest I
  const I_  = b;
  const I1_ = b1;
  const I2_ = b2;
  // dest D
  const D_  = kappa * Phi * (1 - b);
  const D1_ = kappa * (Phi1 * (1 - b) - Phi * b1);
  const D2_ = kappa * (Phi2 * (1 - b) - 2 * Phi1 * b1 - Phi * b2);
  // dest E
  const E_  = (1 - kappa) * (1 - b);
  const E1_ = -(1 - kappa) * b1;
  const E2_ = -(1 - kappa) * b2;
  return {
    v:  [M_, I_, D_, E_],
    d1: [M1_, I1_, D1_, E1_],
    d2: [M2_, I2_, D2_, E2_],
  };
}

/**
 * χ matrix and its first two τ-derivatives at fixed (λ, μ, r, τ).
 *
 * χ is the 5×5 TKF92 joint pair-HMM transition matrix, state order
 * (S, M, I, D, E) = (0, 1, 2, 3, 4).  Reference: `tkf92_trans` in the JAX
 * implementation.
 */
export function chiAndDerivs(
  lambda: Real, mu: Real, r: Real, tau: Real,
): { chi: Real[][]; chi1: Real[][]; chi2: Real[][] } {
  const atoms = chiAtoms(lambda, mu, tau);
  const kappa = lambda / mu;
  const A = prodAtoms(
    kappa,
    atoms.alpha, atoms.alpha1, atoms.alpha2,
    atoms.Phi, atoms.Phi1, atoms.Phi2,
    atoms.beta, atoms.beta1, atoms.beta2,
  );
  const B = prodAtoms(
    kappa,
    atoms.alpha, atoms.alpha1, atoms.alpha2,
    atoms.Phi, atoms.Phi1, atoms.Phi2,
    atoms.gamma, atoms.gamma1, atoms.gamma2,
  );

  // Cols are stored at [M, I, D, E] in atoms; chi is 5x5 over (S, M, I, D, E).
  const cols = [M, I, D, E];
  const chi  = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const chi1 = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const chi2 = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));

  // Row S: factor 1, no self-loop, A atoms
  for (let k = 0; k < 4; k++) {
    const j = cols[k];
    chi[S][j]  = A.v[k];
    chi1[S][j] = A.d1[k];
    chi2[S][j] = A.d2[k];
  }
  // Rows M, I: (1−r)·A + r on diagonal
  for (const src of [M, I]) {
    for (let k = 0; k < 4; k++) {
      const j = cols[k];
      chi[src][j]  = (1 - r) * A.v[k] + (j === src ? r : 0);
      chi1[src][j] = (1 - r) * A.d1[k];
      chi2[src][j] = (1 - r) * A.d2[k];
    }
  }
  // Row D: (1−r)·B + r on diagonal
  for (let k = 0; k < 4; k++) {
    const j = cols[k];
    chi[D][j]  = (1 - r) * B.v[k] + (j === D ? r : 0);
    chi1[D][j] = (1 - r) * B.d1[k];
    chi2[D][j] = (1 - r) * B.d2[k];
  }

  return { chi, chi1, chi2 };
}

/** Convenience matmul on 2D Real arrays.  No mathjs dependency. */
function matmul(A: Real[][], B: Real[][]): Real[][] {
  const n = A.length;
  const m = B[0].length;
  const p = B.length;
  const out = Array.from({ length: n }, () => Array<Real>(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < p; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < m; j++) out[i][j] += aik * B[k][j];
    }
  }
  return out;
}

/** Matrix-exp of (Q·τ) via the SHARED scaling-&-squaring Padé-13 (`ts/timetree/expm.ts`
 *  `expmPade13` ⇄ `rust/src/numerics/matexp_pade.rs` `expm_pade13` — bit-identical across tiers by
 *  construction, the MASCO Inc-19 shared impl).  Previously mathjs `math.expm`, a DIFFERENT
 *  Padé implementation that diverged from the Rust tier at ~1e-10 and could flip a BioNJ
 *  guide-tree pair-selection near-tie on near-saturated input (the model-finder guide-tree
 *  reproducibility bug).  `scaleMat(Q, τ)` = element-wise `Q[i][j]·τ` (== the old
 *  `math.multiply(Q, τ)`). */
function expm(Q: Real[][], tau: Real): Real[][] {
  return expmPade13(scaleMat(Q, tau));
}

/**
 * The FSA τ-objective and its first two derivatives w.r.t. τ.
 *
 *   Q(τ) = Σ_ij N_ij log χ_ij(τ)               (transition term)
 *        + Σ_ab W_ab ( log π_a + log P_ab(τ) ) (emission term; log π_a drops out under d/dτ)
 *
 * `N` is a 5×5 matrix of expected pair-HMM transition counts at fixed τ.  Only
 * rows {S, M, I, D} × cols {M, I, D, E} are structurally non-zero.  `W` is the
 * A×A matrix of expected match-emission counts indexed `[ancestor, descendant]`
 * (i.e. ancestor is the row of the substitution probability matrix P; this
 * matches `match_W_fixed`'s `einsum('ij,ia,jb->ab', …)`).
 *
 * Returned values:
 *   `Q1, Q2`           — first and second derivative w.r.t. τ
 *   `g_log, h_log`     — log-τ-space gradient and Hessian for Newton
 *                          (g_log = τ · Q1, h_log = τ² · Q2 + τ · Q1)
 */
export function tauObjectiveDerivs(args: {
  lambda: Real;
  mu: Real;
  r: Real;
  tau: Real;
  Qsub: Real[][];     // A×A substitution rate matrix
  N: Real[][];        // 5×5 expected transition counts
  W: Real[][];        // A×A expected match-emission counts
  /**
   * Include the pair-HMM transition (indel) term in the objective.  Default
   * `true` — the full joint TKF92-τ objective (transition term + emission
   * term).  When `false`, only the substitution-emission term (`Qsub`, `W`)
   * contributes, so the optimum is the ML branch length under the substitution
   * CTMC alone (the λ,μ,r,N indel term is dropped).  See `distancesFromMSA`'s
   * `useIndels` flag for why the alignment-conditioned indel counts are the
   * suspect part (the gap placement is heuristic) while the emission counts
   * are not.
   */
  useIndels?: boolean;
}): { Q1: Real; Q2: Real; gLog: Real; hLog: Real } {
  const { lambda, mu, r, tau, Qsub, N, W } = args;
  const useIndels = args.useIndels ?? true;

  // --- transition (indel) term; dropped in the substitution-only objective ---
  let T1 = 0, T2 = 0;
  if (useIndels) {
    const { chi, chi1, chi2 } = chiAndDerivs(lambda, mu, r, tau);
    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        const nij = N[i][j];
        if (nij === 0) continue;
        const cij = chi[i][j];
        if (cij <= 0) continue;
        const ratio = chi1[i][j] / cij;
        T1 += nij * ratio;
        T2 += nij * (chi2[i][j] / cij - ratio * ratio);
      }
    }
  }

  // --- emission term ---
  const P = expm(Qsub, tau);
  const QP = matmul(Qsub, P);
  const Q2P = matmul(Qsub, QP);
  let E1 = 0, E2 = 0;
  const A = P.length;
  for (let a = 0; a < A; a++) {
    for (let b = 0; b < A; b++) {
      const wab = W[a][b];
      if (wab === 0) continue;
      const pab = P[a][b];
      if (pab <= 0) continue;
      const ratio = QP[a][b] / pab;
      E1 += wab * ratio;
      E2 += wab * (Q2P[a][b] / pab - ratio * ratio);
    }
  }

  const Q1 = T1 + E1;
  const Q2 = T2 + E2;
  const gLog = tau * Q1;
  const hLog = tau * tau * Q2 + tau * Q1;
  return { Q1, Q2, gLog, hLog };
}

/**
 * The FSA τ-objective value (no derivatives) — useful for finite-difference
 * verification and convergence diagnostics.
 */
export function tauObjectiveValue(args: {
  lambda: Real;
  mu: Real;
  r: Real;
  tau: Real;
  Qsub: Real[][];
  pi: Real[];
  N: Real[][];
  W: Real[][];
  /** Include the transition (indel) term.  Default `true`; see
   *  `tauObjectiveDerivs`. */
  useIndels?: boolean;
}): Real {
  const { lambda, mu, r, tau, Qsub, pi, N, W } = args;
  const useIndels = args.useIndels ?? true;
  let Tterm = 0;
  if (useIndels) {
    const { chi } = chiAndDerivs(lambda, mu, r, tau);
    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        const nij = N[i][j];
        if (nij === 0) continue;
        const cij = chi[i][j];
        if (cij <= 0) continue;
        Tterm += nij * Util.log(cij);
      }
    }
  }
  const P = expm(Qsub, tau);
  let Eterm = 0;
  const A = P.length;
  for (let a = 0; a < A; a++) {
    for (let b = 0; b < A; b++) {
      const wab = W[a][b];
      if (wab === 0) continue;
      const pab = P[a][b];
      if (pab <= 0) continue;
      Eterm += wab * (Util.log(pi[a]) + Util.log(pab));
    }
  }
  return Tterm + Eterm;
}
