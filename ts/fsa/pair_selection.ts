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

import { Real } from '../mathutil';
import { RandomNumberGenerator } from '../mathutil';

export type Pair = [number, number];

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
  const p = Math.min(1.0, (c * Math.log(nSeqs)) / nSeqs);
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
}): Pair[] {
  const strategy = args.strategy ?? 'auto';
  const fullThreshold = args.fullThreshold ?? 16;
  if (strategy === 'full') return selectPairsFull(args.nSeqs);
  if (strategy === 'erdos_renyi') return selectPairsErdosRenyi(args.nSeqs, args.rng, args.c);
  // 'auto'
  if (args.nSeqs <= fullThreshold) return selectPairsFull(args.nSeqs);
  return selectPairsErdosRenyi(args.nSeqs, args.rng, args.c);
}
