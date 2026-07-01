/**
 * Distance estimation from a multiple sequence alignment.
 *
 * For every (i, j) pair, extract the pairwise alignment implied by the MSA
 * (each column where both sequences have a residue → match column; column
 * where only i has a residue → deletion; only j → insertion), tabulate
 * deterministic counts N[5×5] and W[A×A], and run Newton-Raphson on log(τ)
 * with the analytic derivatives in `derivatives.ts` to obtain τ_ij.
 *
 * Mirrors the FSA per-pair routine but skips Forward-Backward — counts come
 * directly from the alignment, not from posteriors.  This is step (B) of the
 * `doc/archive/isolated-roadmap-improvements.txt` pipeline.
 */

import { Real } from '../mathutil';
import { newtonOnLogTau } from './newton';

const S = 0, M = 1, I = 2, D = 3, E = 4;

export interface DistanceMatrix {
  /** d[i][j] = ML τ between sequence i and sequence j; diagonal is 0; matrix is symmetric. */
  d: Real[][];
  /** logZ per pair from the M-step's optimal τ; useful for diagnostics. */
  Qstar: Real[][];
}

/**
 * Given sequences (alphabet-indexed) and their MSA column assignments, compute
 * a τ distance matrix via NR-on-τ on the alignment-implied counts.
 *
 * `colAssignments[i][k]` is the column index assigned to residue k of
 * sequence i (0-indexed); columns are 0..nCols−1.
 */
export function distancesFromMSA(args: {
  sequences: number[][];
  colAssignments: number[][];
  nCols: number;
  lambda: Real;
  mu: Real;
  r: Real;
  Qsub: Real[][];
  pi: Real[];
  /** Initial τ for NR.  Default 1.0. */
  tauInit?: Real;
  /** Newton iterations.  Default 5. */
  nNewtonIters?: Real;
}): DistanceMatrix {
  const { sequences, colAssignments, nCols, lambda, mu, r, Qsub, pi } = args;
  const tauInit = args.tauInit ?? 1.0;
  const nIters = args.nNewtonIters ?? 5;
  const n = sequences.length;
  const A = pi.length;
  const d = Array.from({ length: n }, () => Array<Real>(n).fill(0));
  const Qstar = Array.from({ length: n }, () => Array<Real>(n).fill(0));

  // Per-sequence "column-to-residue" lookup tables for fast pair iteration.
  const colToRes: Map<number, number>[] = sequences.map((_, si) => {
    const m = new Map<number, number>();
    for (let k = 0; k < sequences[si].length; k++) m.set(colAssignments[si][k], k);
    return m;
  });

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const { N, W } = pairCountsFromMSA(sequences[i], sequences[j], colToRes[i], colToRes[j], nCols, A);
      const nr = newtonOnLogTau({ lambda, mu, r, tauInit, Qsub, N, W, nIters });
      d[i][j] = nr.tau;
      d[j][i] = nr.tau;
      Qstar[i][j] = nr.tau;
      Qstar[j][i] = nr.tau;
    }
  }
  return { d, Qstar };
}

/**
 * Extract pair-HMM transition counts N and emission counts W from the MSA-
 * implied alignment of sequences (i, j).
 *
 * Walk the columns in order.  For each column the (i, j) pair is in one of
 * four observed configurations:
 *   - both have a residue        → M-state visit at (X[k_i], Y[k_j])
 *   - only i has a residue       → D-state visit (consume X[k_i])
 *   - only j has a residue       → I-state visit (consume Y[k_j])
 *   - neither has a residue      → not a visit; both gap, skip
 * Track the previous state; the transition (prev → cur) increments N.  Start
 * with prev = S; finish with → E.
 */
function pairCountsFromMSA(
  Xseq: number[], Yseq: number[],
  XcolToRes: Map<number, number>, YcolToRes: Map<number, number>,
  nCols: number, A: number,
): { N: Real[][]; W: Real[][] } {
  const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const W = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  let prev = S;
  for (let c = 0; c < nCols; c++) {
    const ki = XcolToRes.get(c);
    const kj = YcolToRes.get(c);
    let cur: number | null = null;
    if (ki !== undefined && kj !== undefined) {
      cur = M;
      W[Xseq[ki]][Yseq[kj]] += 1;
    } else if (ki !== undefined) {
      cur = D;
    } else if (kj !== undefined) {
      cur = I;
    } else {
      continue;
    }
    N[prev][cur] += 1;
    prev = cur;
  }
  N[prev][E] += 1;
  return { N, W };
}
