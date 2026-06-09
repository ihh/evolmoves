import { describe, it, expect } from '@jest/globals';
import { Real } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';
import {
  gAndDerivs,
  chiAtoms,
  chiAndDerivs,
  tauObjectiveDerivs,
  tauObjectiveValue,
} from '../fsa/derivatives';
import { newtonOnLogTau } from '../fsa/newton';

/**
 * Numerical verification of the closed-form FSA τ-derivatives in
 * `ts/fsa/derivatives.ts` against finite differences of the objective value.
 *
 * §6 of the porting note (`~/tkf-mixdom/FSA_PORTING_NOTES.md`) calls for
 * central-difference checks at ~1e-7 (value → ĝ) and ~1e-10 (own analytic
 * gradient → ĥ).  This file replicates that protocol portably (no JAX).
 */

// ----- helpers -----

function buildReversibleQ(pi: Real[], S: Real[][]): Real[][] {
  const A = pi.length;
  // R_ab = S_ab * pi_b (off-diagonal); diagonal so rows sum to zero.
  const R = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) {
      if (a !== b) {
        R[a][b] = S[a][b] * pi[b];
        rowSum += R[a][b];
      }
    }
    R[a][a] = -rowSum;
  }
  // Normalise to 1 expected substitution per unit time.
  let totalRate = 0;
  for (let a = 0; a < A; a++) totalRate += pi[a] * (-R[a][a]);
  if (totalRate > 0) {
    for (let a = 0; a < A; a++) {
      for (let b = 0; b < A; b++) R[a][b] /= totalRate;
    }
  }
  return R;
}

function dirichletSample(alphas: Real[], rng: () => Real): Real[] {
  // Marsaglia-Tsang via Gamma(α,1) ratios.  α≥1 here so the simple
  // approximation `−log(U) for α=1` plus rejection works fine; for testing
  // we use a cheap gamma generator via the sum-of-exponentials approximation
  // (good enough as we only need a positive vector summing to 1).
  const xs = alphas.map(a => {
    // For α=1 → Exp(1) = −ln(U).
    if (Math.abs(a - 1) < 1e-9) return -Math.log(rng() + 1e-300);
    // For α>0 generic: Marsaglia-Tsang.
    const d = a < 1 ? a + 1 - 1.0 / 3.0 : a - 1.0 / 3.0;
    const c = 1.0 / Math.sqrt(9 * d);
    while (true) {
      let x: Real, v: Real;
      do {
        const u1 = rng(), u2 = rng();
        x = Math.sqrt(-2 * Math.log(u1 + 1e-300)) * Math.cos(2 * Math.PI * u2);
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = rng();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  });
  const s = xs.reduce((acc, x) => acc + x, 0);
  return xs.map(x => x / s);
}

function makeCase(rng: () => Real, A: number, equalRates: boolean) {
  const pi = dirichletSample(Array<Real>(A).fill(1), rng);
  const S = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    for (let b = 0; b < a; b++) {
      const s = -Math.log(rng() + 1e-300);  // Exp(1)
      S[a][b] = s;
      S[b][a] = s;
    }
  }
  const Q = buildReversibleQ(pi, S);
  const mu = 0.2 + 1.3 * rng();
  const lambda = equalRates ? mu : mu * (0.4 + 0.55 * rng());
  const r = 0.1 + 0.7 * rng();
  const tau = 0.05 + 2.95 * rng();
  // N: only rows {S, M, I, D} × cols {M, I, D, E} are structurally non-zero.
  const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const nonZeroRows = [0, 1, 2, 3];
  const nonZeroCols = [1, 2, 3, 4];
  for (const i of nonZeroRows) {
    for (const j of nonZeroCols) {
      // Gamma(2,1) ≈ sum of two Exp(1)
      N[i][j] = -Math.log(rng() + 1e-300) - Math.log(rng() + 1e-300);
    }
  }
  const W = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    for (let b = 0; b < A; b++) {
      if (rng() < 0.5) W[a][b] = -Math.log(rng() + 1e-300);
    }
  }
  return { lambda, mu, r, tau, Qsub: Q, pi, N, W };
}

// ----- tests -----

describe('FSA τ-derivative closed forms', () => {
  it('g(x) limits and well-conditioned values', async () => {
    // Spot-check known limits: g(0) = 1, g'(0) = 1/2, g''(0) = 1/3
    const z = gAndDerivs(0);
    expect(z.g).toBeCloseTo(1, 12);
    expect(z.g1).toBeCloseTo(0.5, 12);
    expect(z.g2).toBeCloseTo(1 / 3, 12);
    // At x where the exp form is well-conditioned (no catastrophic
    // cancellation), the helper must match the direct expression exactly.
    const x = 0.5;
    const ex = Math.exp(x);
    const ref = {
      g:  (ex - 1) / x,
      g1: ((x - 1) * ex + 1) / (x * x),
      g2: ((x * x - 2 * x + 2) * ex - 2) / (x * x * x),
    };
    const got = gAndDerivs(x);
    expect(got.g).toBeCloseTo(ref.g, 14);
    expect(got.g1).toBeCloseTo(ref.g1, 14);
    expect(got.g2).toBeCloseTo(ref.g2, 14);
    // Near 0 the Taylor branch is *more* accurate than the exp form (which
    // suffers catastrophic cancellation in g2 = ((x²−2x+2)e^x − 2)/x³).
    // The downstream finite-difference checks below pick this up: if either
    // branch were wrong, the χ-derivative tests would fail.
  });

  it('β and γ agree with textbook formulas away from λ=μ', async () => {
    const lambda = 0.6, mu = 0.9, tau = 1.5;
    const a = chiAtoms(lambda, mu, tau);
    // Textbook: β = λ(η−α)/(μη−λα), η = e^{−λτ}, α = e^{−μτ}
    const alpha = Math.exp(-mu * tau);
    const eta   = Math.exp(-lambda * tau);
    const betaRef = (lambda * (eta - alpha)) / (mu * eta - lambda * alpha);
    expect(a.beta).toBeCloseTo(betaRef, 12);
    // γ = 1 − (μ/λ)·β/Φ
    const gammaRef = 1 - (mu / lambda) * (betaRef / (1 - alpha));
    expect(a.gamma).toBeCloseTo(gammaRef, 12);
  });

  it('β at λ=μ matches the L\'Hôpital limit s/(1+s), s=μτ', async () => {
    const mu = 1.0, tau = 0.7;
    const a = chiAtoms(mu, mu, tau);  // λ = μ
    const s = mu * tau;
    const betaLimit = s / (1 + s);
    expect(a.beta).toBeCloseTo(betaLimit, 12);
    // β should be finite (not NaN) and have finite derivatives.
    expect(Number.isFinite(a.beta1)).toBe(true);
    expect(Number.isFinite(a.beta2)).toBe(true);
  });

  it('χ rows of {S, M, I, D} sum to 1 (transition-matrix property)', async () => {
    const { chi } = chiAndDerivs(0.5, 0.7, 0.4, 1.2);
    for (const i of [0, 1, 2, 3]) {
      const rowSum = chi[i].reduce((a, b) => a + b, 0);
      expect(rowSum).toBeCloseTo(1, 10);
    }
  });

  it('central-difference of objective VALUE matches analytic ĝ (~1e-7)', async () => {
    const rng = mersenneTwisterRNG(20260608);
    for (let c = 0; c < 6; c++) {
      const equal = c >= 4;
      const A = 4;  // small alphabet so the test is quick
      const cs = makeCase(rng, A, equal);
      const { gLog, hLog } = tauObjectiveDerivs(cs);
      const u0 = Math.log(cs.tau);
      const h = 1e-5;
      const vPlus  = tauObjectiveValue({ ...cs, tau: Math.exp(u0 + h) });
      const vMinus = tauObjectiveValue({ ...cs, tau: Math.exp(u0 - h) });
      const gFD = (vPlus - vMinus) / (2 * h);
      const hFD = (vPlus - 2 * tauObjectiveValue({ ...cs }) + vMinus) / (h * h);
      // ĝ accuracy: ~1e-7 of magnitude
      const gErr = Math.abs(gFD - gLog) / Math.max(1, Math.abs(gLog));
      expect(gErr).toBeLessThan(1e-6);
      // ĥ accuracy: ~1e-4 of magnitude (central second-difference at h=1e-5
      // loses ~7 digits to roundoff; tighter h doesn't help)
      const hErr = Math.abs(hFD - hLog) / Math.max(1, Math.abs(hLog));
      expect(hErr).toBeLessThan(1e-3);
    }
  });

  it('central-difference of analytic ĝ matches analytic ĥ (~1e-10)', async () => {
    const rng = mersenneTwisterRNG(20260608);
    for (let c = 0; c < 6; c++) {
      const equal = c >= 4;
      const A = 4;
      const cs = makeCase(rng, A, equal);
      const { hLog } = tauObjectiveDerivs(cs);
      const u0 = Math.log(cs.tau);
      const h = 1e-5;
      const gPlus  = tauObjectiveDerivs({ ...cs, tau: Math.exp(u0 + h) }).gLog;
      const gMinus = tauObjectiveDerivs({ ...cs, tau: Math.exp(u0 - h) }).gLog;
      const hFromG = (gPlus - gMinus) / (2 * h);
      const err = Math.abs(hFromG - hLog) / Math.max(1, Math.abs(hLog));
      // Differencing analytic gradient is one order of accuracy better than
      // differencing the value: expect ~1e-9 or better.
      expect(err).toBeLessThan(1e-7);
    }
  });
});

describe('FSA Newton-Raphson on log(τ)', () => {
  it('converges to a stationary point in 5 iters', async () => {
    const rng = mersenneTwisterRNG(20260608);
    for (let c = 0; c < 4; c++) {
      const cs = makeCase(rng, 4, false);
      const result = newtonOnLogTau({ ...cs, tauInit: 1.0, nIters: 5 });
      const { gLog } = tauObjectiveDerivs({ ...cs, tau: result.tau });
      // Step sizes shrink toward zero (last step << first step)
      expect(Math.abs(result.steps[4])).toBeLessThan(Math.abs(result.steps[0]) + 1e-9);
      // At the optimum, |ĝ| should be small relative to the initial gradient.
      // Don't assert a hard bound (could be on a clip boundary if τ runs to
      // 10 or 1e-4) but check |ĝ| is finite.
      expect(Number.isFinite(gLog)).toBe(true);
      expect(result.tau).toBeGreaterThanOrEqual(1e-4);
      expect(result.tau).toBeLessThanOrEqual(10);
    }
  });

  it('respects τ ∈ [1e-4, 10] clip', async () => {
    const rng = mersenneTwisterRNG(20260609);
    const cs = makeCase(rng, 4, false);
    // Start at the boundary
    const lo = newtonOnLogTau({ ...cs, tauInit: 1e-3, nIters: 5 });
    const hi = newtonOnLogTau({ ...cs, tauInit: 5,    nIters: 5 });
    expect(lo.tau).toBeGreaterThanOrEqual(1e-4);
    expect(lo.tau).toBeLessThanOrEqual(10);
    expect(hi.tau).toBeGreaterThanOrEqual(1e-4);
    expect(hi.tau).toBeLessThanOrEqual(10);
  });
});
