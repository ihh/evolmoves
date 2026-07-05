import { describe, it, expect } from '@jest/globals';
import * as math from 'mathjs';
import { Real } from '../mathutil';
import {
  distancesFromMSA,
  matchedColumnCounts,
  DEFAULT_MIN_ALIGNED_SITES,
  DEFAULT_FALLBACK_DISTANCE,
} from '../fsa/distance';
import { newtonOnLogTau } from '../fsa/newton';

/**
 * Tests for the substitution-only default of `distancesFromMSA`
 * (`useIndels: false`), the sparse-overlap fallback, and the `useIndels: true`
 * regression against the historical joint TKF92-τ.
 *
 * The default was flipped to substitution-only (2026-07) because the indel
 * counts read off a fixed heuristic MSA are statistically suspect (arbitrary
 * gap placement); the substitution emissions are not.  These tests pin:
 *   (a) subs-only ≠ joint on a gappy pair, but ≈ on a (near) gap-free pair;
 *   (b) `useIndels: true` reproduces the pre-change joint τ (regression);
 *   (c) the `minAlignedSites` fallback fires for a barely-overlapping pair;
 *   (d) subs-only τ equals an INDEPENDENT ML-substitution-distance (the JC
 *       binary closed form + a golden-section optimum of the raw objective).
 */

// ----- helpers -----

/** Unit-normalised reversible GTR generator from π and symmetric exchange S. */
function buildReversibleQ(pi: Real[], Sxc: Real[][]): Real[][] {
  const A = pi.length;
  const R = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) {
      if (a !== b) { R[a][b] = Sxc[a][b] * pi[b]; rowSum += R[a][b]; }
    }
    R[a][a] = -rowSum;
  }
  let totalRate = 0;
  for (let a = 0; a < A; a++) totalRate += pi[a] * (-R[a][a]);
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) R[a][b] /= totalRate;
  return R;
}

/** Raw substitution-only objective Σ_ab W_ab · log P(τ)_ab (NO derivatives,
 *  NO transition term) — an independent reference for the subs-only optimum. */
function subsObjective(Qsub: Real[][], W: Real[][], tau: Real): Real {
  const P = (math.expm(math.multiply(math.matrix(Qsub), tau) as math.Matrix).toArray() as unknown) as Real[][];
  let s = 0;
  for (let a = 0; a < W.length; a++)
    for (let b = 0; b < W.length; b++) {
      if (W[a][b] === 0) continue;
      s += W[a][b] * Math.log(P[a][b]);
    }
  return s;
}

/** Golden-section maximisation of a unimodal f on [lo, hi]. */
function goldenMax(f: (x: Real) => Real, lo: Real, hi: Real, iters = 200): Real {
  const gr = (Math.sqrt(5) - 1) / 2;
  let a = lo, b = hi;
  let c = b - gr * (b - a), d = a + gr * (b - a);
  let fc = f(c), fd = f(d);
  for (let i = 0; i < iters; i++) {
    if (fc > fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = f(d); }
  }
  return (a + b) / 2;
}

const JC4 = buildReversibleQ(
  [0.25, 0.25, 0.25, 0.25],
  [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],
);
const PI4 = [0.25, 0.25, 0.25, 0.25];

// ----- (d) subs-only formula vs independent ML -----

describe('distancesFromMSA — substitution-only τ matches an independent ML distance', () => {
  it('binary JC closed form: subs-only τ = −½ ln((m−k)/(m+k))', async () => {
    // Q = [[−1,1],[1,−1]], π = (½,½): P_same = ½(1+e^{−2τ}), P_diff = ½(1−e^{−2τ}).
    // ML from m matches, k mismatches ⇒ τ* = −½ ln((m−k)/(m+k)).
    // This asserts the subs-only OBJECTIVE's optimum equals the closed-form ML
    // distance.  We start Newton near the expected range (tauInit 0.3): the
    // shared fixed-step Newton, without the indel term's added curvature, is
    // only reliable when started within the concave basin — a known Newton
    // limitation (the historical JOINT distance is Newton-fragile on this same
    // 2-state alphabet too; see the `with_gaps_bin` sparse pairs).  Biological
    // alphabets (≥4 states) converge from the default tauInit 1 across the whole
    // distance range.
    const Q = [[-1, 1], [1, -1]];
    const cases: [number, number][] = [[8, 2], [15, 3], [20, 5], [30, 6]];
    for (const [m, k] of cases) {
      // pack matches on the diagonal, mismatches off-diagonal (symmetric)
      const W = [[m / 2, k / 2], [k / 2, m / 2]];
      const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
      const nr = newtonOnLogTau({
        lambda: 0.1, mu: 0.1, r: 0.5, tauInit: 0.3, Qsub: Q, N, W,
        nIters: 40, useIndels: false,
      });
      const tauClosed = -0.5 * Math.log((m - k) / (m + k));
      expect(nr.tau).toBeCloseTo(tauClosed, 6);
    }
  });

  it('4-state GTR: subs-only Newton = golden-section optimum of the raw objective', async () => {
    // A non-uniform reversible Q and an asymmetric W; the raw-objective optimum
    // shares no code with the analytic Newton derivatives.
    const pi = [0.1, 0.2, 0.3, 0.4];
    const Sxc = [
      [0, 1.2, 0.4, 0.9],
      [1.2, 0, 1.5, 0.3],
      [0.4, 1.5, 0, 1.1],
      [0.9, 0.3, 1.1, 0],
    ];
    const Q = buildReversibleQ(pi, Sxc);
    const W = [
      [12, 1, 0, 2],
      [1, 20, 3, 0],
      [0, 3, 25, 1],
      [2, 0, 1, 18],
    ];
    const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
    const nr = newtonOnLogTau({
      lambda: 0.07, mu: 0.09, r: 0.4, tauInit: 1.0, Qsub: Q, N, W,
      nIters: 60, useIndels: false,
    });
    const tauGolden = goldenMax((t) => subsObjective(Q, W, t), 1e-3, 9.99);
    expect(nr.tau).toBeCloseTo(tauGolden, 5);
  });
});

// ----- (a) subs-only vs joint: gappy differs, gap-free ≈ equal -----

describe('distancesFromMSA — subs-only vs joint (useIndels)', () => {
  const relDiff = (a: Real, b: Real) => Math.abs(a - b) / Math.abs(b);

  it('gap-free pair: subs-only ≈ joint (substitution term dominates)', async () => {
    // A long, fully-aligned pair with a small handful of mismatches and TINY
    // indel rates: the transition term barely moves τ, so subs-only ≈ joint.
    const L = 40;
    const s0: number[] = [], s1: number[] = [];
    for (let c = 0; c < L; c++) {
      s0.push(c % 4);
      s1.push(c % 7 === 0 ? (c + 1) % 4 : c % 4); // ~6 mismatches, no gaps
    }
    const col = [Array.from({ length: L }, (_, k) => k), Array.from({ length: L }, (_, k) => k)];
    const common = { sequences: [s0, s1], colAssignments: col, nCols: L, lambda: 0.01, mu: 0.01, r: 0.5, Qsub: JC4, pi: PI4, minAlignedSites: 0 };
    const subs = distancesFromMSA({ ...common, useIndels: false }).d[0][1];
    const joint = distancesFromMSA({ ...common, useIndels: true }).d[0][1];
    expect(relDiff(subs, joint)).toBeLessThan(0.02);
  });

  it('gappy pair: subs-only ≠ joint (indel counts pull the estimate)', async () => {
    // The two sequences interleave many insertions/deletions; with non-trivial
    // indel rates the transition term shifts τ noticeably away from subs-only.
    // seq0 occupies even columns, seq1 odd columns, with a block of shared
    // matched columns so the substitution signal is real but the alignment is
    // gap-dominated.
    const nCols = 30;
    const c0: number[] = [], c1: number[] = [], s0: number[] = [], s1: number[] = [];
    for (let c = 0; c < nCols; c++) {
      const shared = c < 8;               // first 8 columns are matched
      if (shared) {
        c0.push(c); s0.push(c % 4);
        c1.push(c); s1.push(c % 4 === 0 ? (c + 1) % 4 : c % 4);
      } else if (c % 2 === 0) {            // deletion (only seq0)
        c0.push(c); s0.push(c % 4);
      } else {                            // insertion (only seq1)
        c1.push(c); s1.push(c % 4);
      }
    }
    const common = { sequences: [s0, s1], colAssignments: [c0, c1], nCols, lambda: 0.2, mu: 0.25, r: 0.5, Qsub: JC4, pi: PI4, minAlignedSites: 0 };
    const subs = distancesFromMSA({ ...common, useIndels: false }).d[0][1];
    const joint = distancesFromMSA({ ...common, useIndels: true }).d[0][1];
    expect(relDiff(subs, joint)).toBeGreaterThan(0.05);
  });
});

// ----- (b) useIndels:true regression vs the pre-change joint fixtures -----

describe('distancesFromMSA — useIndels:true reproduces the historical joint τ', () => {
  // Pre-change joint distances captured in the Rust-port fixtures.  Disable the
  // fallback (minAlignedSites: 0) since the historical joint had none.
  it('three_seq_dna joint fixture', async () => {
    const sequences = [[0, 1, 2, 3, 0], [0, 1, 2, 3, 1], [0, 2, 2, 3, 0]];
    const col = [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]];
    const Q = [
      [-1, 1 / 3, 1 / 3, 1 / 3], [1 / 3, -1, 1 / 3, 1 / 3],
      [1 / 3, 1 / 3, -1, 1 / 3], [1 / 3, 1 / 3, 1 / 3, -1],
    ];
    const golden = [
      [0, 0.21446283503149105, 0.2144628350314911],
      [0.21446283503149105, 0, 0.5097377877955223],
      [0.2144628350314911, 0.5097377877955223, 0],
    ];
    const { d } = distancesFromMSA({
      sequences, colAssignments: col, nCols: 5,
      lambda: 0.05, mu: 0.06, r: 0.55, Qsub: Q, pi: [0.25, 0.25, 0.25, 0.25],
      tauInit: 1.0, nNewtonIters: 5, useIndels: true, minAlignedSites: 0,
    });
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        expect(d[i][j]).toBeCloseTo(golden[i][j], 9);
  });

  it('with_gaps_bin joint fixture', async () => {
    const sequences = [[0, 1, 0], [0, 1, 1, 0], [1, 0]];
    const col = [[0, 1, 3], [0, 1, 2, 3], [1, 3]];
    const golden = [
      [0, 0.7161045093991982, 0.36787944117144233],
      [0.7161045093991982, 0, 0.36787944117144233],
      [0.36787944117144233, 0.36787944117144233, 0],
    ];
    const { d } = distancesFromMSA({
      sequences, colAssignments: col, nCols: 4,
      lambda: 0.03, mu: 0.032, r: 0.65, Qsub: [[-1, 1], [1, -1]], pi: [0.5, 0.5],
      tauInit: 1.0, nNewtonIters: 5, useIndels: true, minAlignedSites: 0,
    });
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        expect(d[i][j]).toBeCloseTo(golden[i][j], 9);
  });
});

// ----- (c) sparse-overlap fallback -----

describe('distancesFromMSA — sparse-overlap fallback', () => {
  it('barely-overlapping pair returns the fallback distance (default)', async () => {
    // Two sequences share only 1 matched column (< DEFAULT_MIN_ALIGNED_SITES).
    const sequences = [[0, 1, 2], [3, 1, 0]];
    const col = [[0, 1, 2], [3, 1, 4]];  // only column 1 is matched
    const nCols = 5;
    expect(matchedColumnCounts(sequences, col, nCols)[0][1]).toBe(1);
    const { d } = distancesFromMSA({
      sequences, colAssignments: col, nCols,
      lambda: 0.05, mu: 0.06, r: 0.55, Qsub: JC4, pi: PI4,
    });
    expect(d[0][1]).toBe(DEFAULT_FALLBACK_DISTANCE);
    expect(d[1][0]).toBe(DEFAULT_FALLBACK_DISTANCE);
  });

  it('honours custom minAlignedSites / fallbackDistance and applies regardless of useIndels', async () => {
    // 2 matched columns; require ≥ 5 ⇒ fallback fires for both objectives.
    const sequences = [[0, 1, 2], [0, 3, 2]];
    const col = [[0, 1, 2], [0, 4, 2]];  // columns 0 and 2 matched (2 sites)
    const nCols = 5;
    expect(matchedColumnCounts(sequences, col, nCols)[0][1]).toBe(2);
    for (const useIndels of [false, true]) {
      const { d } = distancesFromMSA({
        sequences, colAssignments: col, nCols,
        lambda: 0.05, mu: 0.06, r: 0.55, Qsub: JC4, pi: PI4,
        minAlignedSites: 5, fallbackDistance: 7.5, useIndels,
      });
      expect(d[0][1]).toBe(7.5);
    }
  });

  it('does NOT fire when overlap meets the threshold', async () => {
    // 3 matched columns == DEFAULT_MIN_ALIGNED_SITES ⇒ real Newton estimate.
    const sequences = [[0, 1, 2], [0, 1, 2]];
    const col = [[0, 1, 2], [0, 1, 2]];
    const { d } = distancesFromMSA({
      sequences, colAssignments: col, nCols: 3,
      lambda: 0.05, mu: 0.06, r: 0.55, Qsub: JC4, pi: PI4,
    });
    expect(d[0][1]).toBeLessThan(DEFAULT_FALLBACK_DISTANCE);
    expect(d[0][1]).toBeGreaterThan(0);
  });
});

// ----- default is substitution-only -----

describe('distancesFromMSA — default objective', () => {
  it('defaults to substitution-only (differs from explicit useIndels:true on a gappy pair)', async () => {
    const nCols = 20;
    const c0: number[] = [], c1: number[] = [], s0: number[] = [], s1: number[] = [];
    for (let c = 0; c < nCols; c++) {
      if (c < 6) { c0.push(c); s0.push(c % 4); c1.push(c); s1.push((c + 1) % 4); }
      else if (c % 2 === 0) { c0.push(c); s0.push(c % 4); }
      else { c1.push(c); s1.push(c % 4); }
    }
    const common = { sequences: [s0, s1], colAssignments: [c0, c1], nCols, lambda: 0.2, mu: 0.25, r: 0.5, Qsub: JC4, pi: PI4, minAlignedSites: 0 };
    const def = distancesFromMSA({ ...common }).d[0][1];                 // default
    const subs = distancesFromMSA({ ...common, useIndels: false }).d[0][1];
    const joint = distancesFromMSA({ ...common, useIndels: true }).d[0][1];
    expect(def).toBe(subs);          // default === subs-only
    expect(def).not.toBe(joint);     // and differs from the joint τ
  });
});
