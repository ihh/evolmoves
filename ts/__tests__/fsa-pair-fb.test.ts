import { describe, it, expect } from '@jest/globals';
import { Real } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';
import { buildPairHMMParams, forwardBackward, forwardBackwardLinearSpace } from '../fsa/pair_fb';
import { newtonOnLogTau } from '../fsa/newton';

/**
 * Forward-Backward correctness on the TKF92 joint pair HMM.
 *
 * Key invariants to check:
 *   1. logZ is finite and non-positive (it's a log-likelihood).
 *   2. The match-state posterior at any X-position sums to ≤ 1 across
 *      Y-positions (and vice versa) — each X residue is "spent" by at most
 *      one alignment column.
 *   3. Expected counts: ΣW match-emissions ≈ Σ_{(s,t)} N[s][t] for t = M;
 *      they should equal each other (every match transition emits one
 *      match-residue-pair).
 *   4. Two-FB-pass invariant: FB at τ_init → NR → FB at τ*; logZ at τ*
 *      ≥ logZ at τ_init (the M-step increased the objective).
 */

// --- helpers (small DNA-style alphabet, A=4, F81-like Q) ---

function buildF81Q(pi: Real[]): Real[][] {
  const A = pi.length;
  const Q = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  // F81 rate matrix: rate from a→b (a≠b) is pi[b].
  let totalRate = 0;
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) {
      if (a !== b) {
        Q[a][b] = pi[b];
        rowSum += pi[b];
      }
    }
    Q[a][a] = -rowSum;
    totalRate += pi[a] * rowSum;
  }
  // Normalise so the expected substitution rate per site at equilibrium is 1.
  if (totalRate > 0) {
    for (let a = 0; a < A; a++) {
      for (let b = 0; b < A; b++) Q[a][b] /= totalRate;
    }
  }
  return Q;
}

function randomSeq(L: number, A: number, rng: () => Real): number[] {
  return Array.from({ length: L }, () => Math.floor(rng() * A));
}

const PFAM_LAMBDA = 0.0297;
const PFAM_MU     = 0.0303;
const PFAM_R      = 0.651;

describe('FSA Forward-Backward on TKF92 joint pair HMM', () => {
  it('logZ is finite and the match posteriors form a partial doubly-stochastic shape', async () => {
    const rng = mersenneTwisterRNG(20260608);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    const X = randomSeq(8, A, rng);
    const Y = randomSeq(7, A, rng);
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 1.0, Qsub: Q, pi,
    });
    const fb = forwardBackward(X, Y, params, 1e-6);
    expect(Number.isFinite(fb.logZ)).toBe(true);
    expect(fb.logZ).toBeLessThanOrEqual(0);

    // Build a dense [Lx+1, Ly+1] grid of match posteriors for the doubly-
    // stochastic check.
    const rowSum = Array<Real>(X.length + 1).fill(0);
    const colSum = Array<Real>(Y.length + 1).fill(0);
    for (const [key, p] of fb.matchPost) {
      const [iStr, jStr] = key.split(',');
      const i = parseInt(iStr), j = parseInt(jStr);
      rowSum[i] += p;
      colSum[j] += p;
    }
    for (const s of rowSum) expect(s).toBeLessThanOrEqual(1 + 1e-9);
    for (const s of colSum) expect(s).toBeLessThanOrEqual(1 + 1e-9);
  });

  it('expected match-emission counts ΣW equal Σ_s N[s][M] (every match transition emits one match)', async () => {
    const rng = mersenneTwisterRNG(20260609);
    const A = 4;
    const pi = [0.3, 0.2, 0.3, 0.2];
    const Q = buildF81Q(pi);
    const X = randomSeq(6, A, rng);
    const Y = randomSeq(6, A, rng);
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 0.5, Qsub: Q, pi,
    });
    const fb = forwardBackward(X, Y, params, 1e-6);
    let sumW = 0;
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) sumW += fb.W[a][b];
    let sumNm = 0;
    for (let s = 0; s < 5; s++) sumNm += fb.N[s][1];  // column M = 1
    expect(sumW).toBeCloseTo(sumNm, 9);
  });

  it('two-FB-pass invariant: NR-on-τ does not decrease the logZ', async () => {
    const rng = mersenneTwisterRNG(20260610);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    // Construct X and Y that are close to identical so we know there's a
    // good τ to find.
    const Xbase = randomSeq(10, A, rng);
    const Y = Xbase.slice(0, 10).map(x => (rng() < 0.1 ? Math.floor(rng() * A) : x));
    const X = Xbase;

    const params1 = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 1.0, Qsub: Q, pi,
    });
    const fb1 = forwardBackward(X, Y, params1, 1e-6);
    // NR on τ using fb1's expected counts
    const nr = newtonOnLogTau({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tauInit: 1.0, Qsub: Q, N: fb1.N, W: fb1.W, nIters: 5,
    });
    // FB pass #2 at τ*
    const params2 = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: nr.tau, Qsub: Q, pi,
    });
    const fb2 = forwardBackward(X, Y, params2, 1e-6);
    // The OBJECTIVE that NR maximised is Q(τ) = Σ N log χ + Σ W (log π + log P),
    // not logZ directly.  But for close sequences and a reasonable τ_init, the
    // optimum is near the maximum-likelihood τ, and re-running FB at τ* should
    // give logZ ≥ logZ(τ_init) up to a small slack (NR maximises the expected
    // complete-data log-lik, not the marginal; the inequality holds generically
    // but not strictly).  Allow a tiny safety margin.
    expect(fb2.logZ).toBeGreaterThan(fb1.logZ - 1e-6);
    // For nearly-identical sequences, τ* should be small (~0.1) not τ_init=1.
    expect(nr.tau).toBeLessThan(1.0);
  });

  it('linear-space FB matches dense FB outputs at f64 (small fixed-Lx-Ly case)', async () => {
    // Force budget recursion: budgetCells = 4 · (Ly+1) makes most strips
    // < 4 rows tall, so the D&C cuts repeatedly.
    const rng = mersenneTwisterRNG(20260612);
    const A = 4;
    const pi = [0.27, 0.23, 0.28, 0.22];
    const Q = buildF81Q(pi);
    const X = randomSeq(13, A, rng);
    const Y = randomSeq(11, A, rng);
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 0.7, Qsub: Q, pi,
    });
    const dense = forwardBackward(X, Y, params, 1e-4);
    const linsp = forwardBackwardLinearSpace(X, Y, params, 1e-4,
      { budgetCells: 4 * (Y.length + 1) });
    expect(linsp.logZ).toBeCloseTo(dense.logZ, 10);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
      expect(linsp.N[s][t]).toBeCloseTo(dense.N[s][t], 10);
    }
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
      expect(linsp.W[a][b]).toBeCloseTo(dense.W[a][b], 10);
    }
    // matchPost: same keys (since threshold is the same), same values.
    const keysD = Array.from(dense.matchPost.keys()).sort();
    const keysL = Array.from(linsp.matchPost.keys()).sort();
    expect(keysL).toEqual(keysD);
    for (const k of keysD) {
      expect(linsp.matchPost.get(k)!).toBeCloseTo(dense.matchPost.get(k)!, 10);
    }
  });

  it('linear-space FB matches dense FB when Ly > Lx (orientation transpose)', async () => {
    const rng = mersenneTwisterRNG(20260613);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    const X = randomSeq(8, A, rng);  // shorter
    const Y = randomSeq(15, A, rng); // longer — triggers Ly > Lx transposition
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 0.5, Qsub: Q, pi,
    });
    const dense = forwardBackward(X, Y, params, 1e-4);
    const linsp = forwardBackwardLinearSpace(X, Y, params, 1e-4,
      { budgetCells: 4 * (X.length + 1) });
    expect(linsp.logZ).toBeCloseTo(dense.logZ, 10);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
      expect(linsp.N[s][t]).toBeCloseTo(dense.N[s][t], 10);
    }
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
      expect(linsp.W[a][b]).toBeCloseTo(dense.W[a][b], 10);
    }
    const keysD = Array.from(dense.matchPost.keys()).sort();
    const keysL = Array.from(linsp.matchPost.keys()).sort();
    expect(keysL).toEqual(keysD);
    for (const k of keysD) {
      expect(linsp.matchPost.get(k)!).toBeCloseTo(dense.matchPost.get(k)!, 10);
    }
  });

  it('linear-space FB with budgetCells=Infinity degenerates to a single base case (== dense)', async () => {
    const rng = mersenneTwisterRNG(20260614);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    const X = randomSeq(7, A, rng);
    const Y = randomSeq(9, A, rng);
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 1.0, Qsub: Q, pi,
    });
    const dense = forwardBackward(X, Y, params, 1e-2);
    const linsp = forwardBackwardLinearSpace(X, Y, params, 1e-2,
      { budgetCells: Infinity, noTranspose: true });
    expect(linsp.logZ).toBeCloseTo(dense.logZ, 12);
    for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
      expect(linsp.N[s][t]).toBeCloseTo(dense.N[s][t], 12);
    }
  });

  it('threshold reporting is identical between dense and linear-space FB', async () => {
    // The FSA-paper threshold convention: matchPost filters by `threshold`;
    // W accumulates full posterior mass.  Both DP layouts must honour this.
    const rng = mersenneTwisterRNG(20260615);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    const X = randomSeq(10, A, rng);
    const Y = randomSeq(10, A, rng);
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 0.5, Qsub: Q, pi,
    });
    // High threshold ⇒ very few matchPost entries (or none); W still summed.
    for (const t of [1e-2, 1e-4, 0.5]) {
      const d = forwardBackward(X, Y, params, t);
      const l = forwardBackwardLinearSpace(X, Y, params, t,
        { budgetCells: 4 * (Y.length + 1) });
      expect(l.matchPost.size).toEqual(d.matchPost.size);
      let sumWd = 0, sumWl = 0;
      for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) {
        sumWd += d.W[a][b]; sumWl += l.W[a][b];
      }
      // Both should equal Σ_s N[s][M] — the FSA convention.
      let sumNm = 0;
      for (let s = 0; s < 5; s++) sumNm += d.N[s][1];
      expect(sumWd).toBeCloseTo(sumNm, 9);
      expect(sumWl).toBeCloseTo(sumNm, 9);
    }
  });

  it('identical sequences at small τ have most match posterior on the diagonal', async () => {
    const rng = mersenneTwisterRNG(20260611);
    const A = 4;
    const pi = [0.25, 0.25, 0.25, 0.25];
    const Q = buildF81Q(pi);
    const X = randomSeq(8, A, rng);
    const Y = X.slice();  // identical
    const params = buildPairHMMParams({
      lambda: PFAM_LAMBDA, mu: PFAM_MU, r: PFAM_R,
      tau: 0.05, Qsub: Q, pi,
    });
    const fb = forwardBackward(X, Y, params, 1e-2);
    // Diagonal mass: Σ p[i, i]
    let diagMass = 0, offDiagMass = 0;
    for (const [key, p] of fb.matchPost) {
      const [iStr, jStr] = key.split(',');
      if (iStr === jStr) diagMass += p;
      else offDiagMass += p;
    }
    expect(diagMass).toBeGreaterThan(offDiagMass);
  });
});
