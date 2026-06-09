import { describe, it, expect } from '@jest/globals';
import { Real } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';
import { pairPosteriors } from '../fsa/pair_posteriors';
import { sequenceAnnealing, PairPosterior } from '../fsa/amap';

/**
 * AMAP sequence annealing smoke + correctness tests.
 *
 *   - Identical short sequences must end up perfectly aligned
 *     (one column per residue position, both sequences map to it).
 *   - Three sequences (A, A, B) where the first two are identical and the
 *     third diverges should align the identical pair into the same columns.
 *   - The output `colAssignments` for each sequence must be strictly
 *     increasing (preserves residue order in the partial-order MSA).
 */

function buildF81Q(pi: Real[]): Real[][] {
  const A = pi.length;
  const Q = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  let totalRate = 0;
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) {
      if (a !== b) { Q[a][b] = pi[b]; rowSum += pi[b]; }
    }
    Q[a][a] = -rowSum;
    totalRate += pi[a] * rowSum;
  }
  if (totalRate > 0) {
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Q[a][b] /= totalRate;
  }
  return Q;
}

const PFAM = { lambda: 0.0297, mu: 0.0303, r: 0.651 };
const PI = [0.25, 0.25, 0.25, 0.25];
const Q = buildF81Q(PI);

function buildAllPairPosts(seqs: number[][]): Map<string, PairPosterior> {
  const out = new Map<string, PairPosterior>();
  for (let si = 0; si < seqs.length; si++) {
    for (let sj = si + 1; sj < seqs.length; sj++) {
      const X = seqs[si], Y = seqs[sj];
      const pp = pairPosteriors({
        X, Y, ...PFAM, Qsub: Q, pi: PI,
        tauInit: 1.0, threshold: 1e-2, nNewtonIters: 5,
      });
      out.set(`${si},${sj}`, { Li: X.length, Lj: Y.length, matches: pp.matchPost });
    }
  }
  return out;
}

describe('AMAP sequence annealing', () => {
  it('identical short sequences align perfectly', async () => {
    const X = [0, 1, 2, 3, 0, 1];
    const Y = X.slice();
    const pps = buildAllPairPosts([X, Y]);
    const result = sequenceAnnealing({
      seqLengths: [X.length, Y.length],
      pairPosteriors: pps,
      gapFactor: 0.5,  // accept all merges above 0.5 TGF
    });
    // Same number of columns as sequence length (perfect alignment)
    expect(result.nCols).toBe(X.length);
    // Each residue maps to its position
    for (let i = 0; i < X.length; i++) {
      expect(result.colAssignments[0][i]).toBe(result.colAssignments[1][i]);
    }
    // Column assignments strictly increasing
    for (const ca of result.colAssignments) {
      for (let i = 1; i < ca.length; i++) {
        expect(ca[i]).toBeGreaterThan(ca[i - 1]);
      }
    }
  });

  it('three sequences (A, A, B) align the identical pair into shared columns', async () => {
    const A = [0, 1, 2, 0, 1, 2];
    const B = [3, 2, 1, 0, 3, 2];
    const pps = buildAllPairPosts([A, A.slice(), B]);
    const result = sequenceAnnealing({
      seqLengths: [A.length, A.length, B.length],
      pairPosteriors: pps,
      gapFactor: 0.5,
    });
    // Sequences 0 and 1 (identical) should share every column.
    for (let i = 0; i < A.length; i++) {
      expect(result.colAssignments[0][i]).toBe(result.colAssignments[1][i]);
    }
    // Column assignments strictly increasing for each sequence
    for (const ca of result.colAssignments) {
      for (let i = 1; i < ca.length; i++) {
        expect(ca[i]).toBeGreaterThan(ca[i - 1]);
      }
    }
  });

  it('random unrelated sequences produce a valid (column-ordered) MSA', async () => {
    const rng = mersenneTwisterRNG(20260608);
    const seqs = [
      Array.from({ length: 8 }, () => Math.floor(rng() * 4)),
      Array.from({ length: 7 }, () => Math.floor(rng() * 4)),
      Array.from({ length: 9 }, () => Math.floor(rng() * 4)),
    ];
    const pps = buildAllPairPosts(seqs);
    const result = sequenceAnnealing({
      seqLengths: seqs.map(s => s.length),
      pairPosteriors: pps,
      gapFactor: 1.0,
    });
    // Strictly increasing column assignments per sequence
    for (const ca of result.colAssignments) {
      for (let i = 1; i < ca.length; i++) {
        expect(ca[i]).toBeGreaterThan(ca[i - 1]);
      }
    }
    // nCols ≥ max sequence length and ≤ total residue count (in [maxLen, totalLen])
    expect(result.nCols).toBeGreaterThanOrEqual(Math.max(...seqs.map(s => s.length)));
    expect(result.nCols).toBeLessThanOrEqual(seqs.reduce((a, s) => a + s.length, 0));
  });
});
