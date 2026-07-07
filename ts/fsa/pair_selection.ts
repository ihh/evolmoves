/**
 * Pair selection strategies for the FSA aligner.
 *
 * - `selectPairsFull(N)`: all O(N²) pairs.
 * - `selectPairsErdosRenyi(N, rng, c)`: each pair included independently with
 *   probability p = c · ln(N) / N (yielding O(N log N) expected pairs).  Adds
 *   a connectivity guarantee so the implied alignment graph is connected with
 *   high probability, even after random sparsification.  Falls back to full
 *   selection for N ≤ 3.
 *
 * Reference: `select_pairs_full` / `select_pairs_erdos_renyi` in the JAX
 * implementation (`~/tkf-mixdom/python/tkfmixdom/jax/tree/fsa_anneal.py`
 * lines 1303–1374).
 */

import { Real , Util } from '../mathutil';
import { RandomNumberGenerator } from '../mathutil';

export type Pair = [number, number];

/**
 * Per-sequence degree that `selectPairs('auto')` targets once a family is too big
 * for full pairs.  The bare Erdős–Rényi connectivity setting (c≈2 ⇒ expected
 * degree ≈ 2·ln N) is tuned so the pair *graph* is connected — enough for BioNJ
 * distances, but NOT for the sequence-annealer, which needs *overlapping* pairwise
 * evidence to merge residues into shared columns.  Empirically the annealer needs
 * ~20 partners per sequence: degree ~7 (c=2 at N≈30) yields a seed-fragile,
 * near-diagonal MSA (≈1 residue/column — every residue in its own column); degree
 * ~20 recovers ~60% of full-pairs compaction robustly; full (degree N−1) is best
 * but O(N²) and too slow at N≳100.  See ts/fsa diagnostics / the BAliBASE deep-MSA
 * investigation.
 */
export const AUTO_TARGET_DEGREE = 22;

/** All (i, j) pairs with i < j. */
export function selectPairsFull(nSeqs: number): Pair[] {
  const pairs: Pair[] = [];
  for (let i = 0; i < nSeqs; i++) {
    for (let j = i + 1; j < nSeqs; j++) pairs.push([i, j]);
  }
  return pairs;
}

/**
 * Erdős–Rényi sparsification.  c > 1 gives connectivity w.h.p.; default 2.0
 * matches the JAX reference.
 */
export function selectPairsErdosRenyi(
  nSeqs: number,
  rng: RandomNumberGenerator,
  c: Real = 2.0,
): Pair[] {
  if (nSeqs <= 3) return selectPairsFull(nSeqs);
  const p = Math.min(1.0, (c * Util.log(nSeqs)) / nSeqs);
  const pairSet = new Set<string>();
  const pairs: Pair[] = [];
  for (let i = 0; i < nSeqs; i++) {
    for (let j = i + 1; j < nSeqs; j++) {
      if (rng() < p) {
        pairs.push([i, j]);
        pairSet.add(`${i},${j}`);
      }
    }
  }
  // Connectivity patch: any sequence with degree 0 gets one random edge.
  const degree = new Array<number>(nSeqs).fill(0);
  for (const [i, j] of pairs) {
    degree[i]++;
    degree[j]++;
  }
  for (let i = 0; i < nSeqs; i++) {
    if (degree[i] === 0) {
      let j: number;
      do { j = Math.floor(rng() * nSeqs); } while (j === i);
      const lo = Math.min(i, j), hi = Math.max(i, j);
      const key = `${lo},${hi}`;
      if (!pairSet.has(key)) {
        pairs.push([lo, hi]);
        pairSet.add(key);
        degree[lo]++;
        degree[hi]++;
      }
    }
  }
  pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return pairs;
}

/**
 * High-level dispatcher: full vs ER, with a default threshold.  When `nSeqs`
 * is small (default ≤ 16), prefer the full-pairs strategy because the
 * constant savings from ER are negligible at that scale; above the
 * threshold, sparsify to keep cost O(N log N).
 */
export function selectPairs(args: {
  nSeqs: number;
  rng: RandomNumberGenerator;
  strategy?: 'full' | 'erdos_renyi' | 'auto';
  fullThreshold?: number;
  c?: Real;
  /** Per-sequence degree 'auto' targets beyond the full threshold (default
   *  {@link AUTO_TARGET_DEGREE}). */
  targetDegree?: number;
}): Pair[] {
  const strategy = args.strategy ?? 'auto';
  const fullThreshold = args.fullThreshold ?? 16;
  if (strategy === 'full') return selectPairsFull(args.nSeqs);
  // Explicit 'erdos_renyi' keeps the connectivity default (c≈2, JAX-faithful).
  if (strategy === 'erdos_renyi') return selectPairsErdosRenyi(args.nSeqs, args.rng, args.c);
  // 'auto': full pairs for small families; for larger ones sparsify, but target a
  // roughly constant per-sequence DEGREE (not bare connectivity).  Expected degree
  // under selectPairsErdosRenyi is ≈ c·ln N, so c = D/ln N holds degree ≈ D as N
  // grows; that function saturates p to 1 (full pairs) when D ≳ N−1, so small
  // families still get full coverage.  Connectivity-only (c=2 ⇒ degree ≈ 2·ln N ≈
  // 6–10) starves the annealer and collapses deep MSAs to ≈1 residue/column.
  if (args.nSeqs <= fullThreshold) return selectPairsFull(args.nSeqs);
  if (args.c !== undefined) return selectPairsErdosRenyi(args.nSeqs, args.rng, args.c);
  const D = args.targetDegree ?? AUTO_TARGET_DEGREE;
  return selectPairsErdosRenyi(args.nSeqs, args.rng, D / Util.log(args.nSeqs));
}
