import { describe, it, expect } from '@jest/globals';
import { Real } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';
import { buildPairHMMParams, PairHMMParams } from '../fsa/pair_fb';
import { pairViterbi } from '../fsa/viterbi_sl';
import { pairViterbiLinearSpace } from '../fsa/viterbi_linspace';

/**
 * The linear-space (Hirschberg D&C) Viterbi must return the SAME most-probable
 * alignment and logJoint as the full-matrix reference {@link pairViterbi}.
 * Params are generic real values (random τ + a reversible GTR-ish Q), so the
 * optimal path is unique (ties have measure zero) and `columns` must match
 * exactly — not just the score.
 */

/** A reversible 4-letter (DNA) rate matrix Q[a][b] = exch[a][b]·π[b], with
 *  generic exchangeabilities and π (no symmetry that would induce ties). */
function buildReversibleQ(): { Q: Real[][]; pi: Real[] } {
  const pi = [0.27, 0.21, 0.33, 0.19];
  const exch = [
    [0, 1.3, 0.7, 0.9],
    [1.3, 0, 1.1, 0.5],
    [0.7, 1.1, 0, 1.7],
    [0.9, 0.5, 1.7, 0],
  ];
  const A = 4;
  const Q: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    let rowSum = 0;
    for (let b = 0; b < A; b++) if (a !== b) { Q[a][b] = exch[a][b] * pi[b]; rowSum += Q[a][b]; }
    Q[a][a] = -rowSum;
  }
  return { Q, pi };
}

function makeParams(tau: Real): PairHMMParams {
  const { Q, pi } = buildReversibleQ();
  return buildPairHMMParams({ lambda: 0.03, mu: 0.034, r: 0.55, tau, Qsub: Q, pi });
}

function randSeq(rng: () => number, len: number): number[] {
  const s: number[] = [];
  for (let k = 0; k < len; k++) s.push(Math.floor(rng() * 4));
  return s;
}

function colsEqual(a: { a?: number; b?: number }[], b: { a?: number; b?: number }[]): boolean {
  if (a.length !== b.length) return false;
  for (let k = 0; k < a.length; k++) {
    if ((a[k].a ?? -1) !== (b[k].a ?? -1) || (a[k].b ?? -1) !== (b[k].b ?? -1)) return false;
  }
  return true;
}

describe('pairViterbiLinearSpace (Hirschberg D&C) == pairViterbi (full matrix)', () => {
  it('matches the full-matrix Viterbi on small fixtures (logJoint + alignment)', () => {
    const params = makeParams(0.4);
    const cases: Array<[number[], number[]]> = [
      [[0, 1, 2], [0, 1, 2]],
      [[0, 1, 2, 3], [0, 2, 3]],
      [[3, 2, 1, 0, 3], [3, 2, 0, 3]],
      [[0], [0]],
      [[0, 0, 0], [0]],
      [[1], [2, 3, 1]],
    ];
    for (const [X, Y] of cases) {
      const ref = pairViterbi(X, Y, params);
      const lin = pairViterbiLinearSpace(X, Y, params);
      expect(lin.logJoint).toBeCloseTo(ref.logJoint, 9);
      expect(colsEqual(lin.columns, ref.columns)).toBe(true);
    }
  });

  it('matches across budgets (Infinity / default / tiny) on a medium pair', () => {
    const rng = mersenneTwisterRNG(7);
    const params = makeParams(0.6);
    const X = randSeq(rng, 47), Y = randSeq(rng, 39);
    const ref = pairViterbi(X, Y, params);
    for (const budgetCells of [Infinity, undefined, 64, 16] as (number | undefined)[]) {
      const lin = pairViterbiLinearSpace(X, Y, params, budgetCells === undefined ? {} : { budgetCells });
      expect(lin.logJoint).toBeCloseTo(ref.logJoint, 9);
      expect(colsEqual(lin.columns, ref.columns)).toBe(true);
    }
  });

  it('matches on long sequences (deep recursion) for several seeds and τ', () => {
    for (const [seed, tau, lx, ly] of [[11, 0.3, 240, 210], [23, 0.8, 180, 300], [101, 1.2, 320, 64]] as Array<[number, number, number, number]>) {
      const rng = mersenneTwisterRNG(seed);
      const params = makeParams(tau);
      const X = randSeq(rng, lx), Y = randSeq(rng, ly);
      const ref = pairViterbi(X, Y, params);
      const lin = pairViterbiLinearSpace(X, Y, params);   // default budget → multi-level recursion
      expect(lin.logJoint).toBeCloseTo(ref.logJoint, 6);
      expect(colsEqual(lin.columns, ref.columns)).toBe(true);
    }
  });

  it('handles all-insert / all-delete / single-residue degenerate pairs', () => {
    const params = makeParams(0.5);
    const cases: Array<[number[], number[]]> = [
      [[], [0, 1, 2]],      // all insertions
      [[0, 1, 2], []],      // all deletions
      [[2], []],
      [[], [3]],
    ];
    for (const [X, Y] of cases) {
      const ref = pairViterbi(X, Y, params);
      const lin = pairViterbiLinearSpace(X, Y, params);
      expect(lin.logJoint).toBeCloseTo(ref.logJoint, 9);
      expect(colsEqual(lin.columns, ref.columns)).toBe(true);
    }
  });
});
