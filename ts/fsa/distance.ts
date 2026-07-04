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
 *
 * ## Substitution-only vs joint τ (`useIndels`, default FALSE)
 *
 * The τ-objective splits into an indel (transition) term over the pair-HMM
 * counts `N` (with λ,μ,r) and a substitution (emission) term over the residue-
 * pair counts `W` (with `Qsub`).  Reading the indel counts off a **fixed,
 * heuristic** MSA is statistically suspect: the gap placement is arbitrary, so
 * `N` does not carry a Forward-Backward posterior's calibration — it is NOT the
 * posterior-expected-count pathway where indels would be principled (that
 * pathway does not exist as a distance here).  The substitution emissions do
 * not have this problem: given the matched columns, `W` is a well-defined count
 * of aligned residue pairs.
 *
 * So the DEFAULT (`useIndels: false`) fits τ from the substitution CTMC alone
 * (the ML branch length under `Qsub` and `W`), and `useIndels: true` restores
 * the historical joint TKF92-τ (byte-identical to the pre-2026-07 behaviour) as
 * an opt-in.  This is a deliberate methodological choice — warm-init trees
 * built with the default now reflect substitution distances only.
 *
 * The substitution-only objective drops the indel term's curvature, so the
 * shared fixed-step Newton (`newton.ts`) relies on the substitution term alone
 * for concavity.  From the default `tauInit = 1` this is robust for biological
 * alphabets (≥4 states — DNA/protein/codon converge across the full
 * near-identical→saturated range); it can be Newton-fragile only on very sharp
 * low-cardinality (2-state) alphabets, which are already Newton-fragile under
 * the historical joint objective too.
 *
 * ## Sparse-overlap fallback (`minAlignedSites`, `fallbackDistance`)
 *
 * A pair sharing very few MATCHED columns (Σ W, i.e. columns where both
 * sequences have a residue) carries almost no substitution signal, so the ML τ
 * from a handful of residue pairs has enormous variance.  For any pair with
 * fewer than `minAlignedSites` matched columns we skip the Newton estimate and
 * emit a fixed high `fallbackDistance`: "few/no shared sites" just means "very
 * far apart", and BioNJ's variance model down-weights the large distance
 * anyway, so a fixed high value is as good as a wildly noisy estimate.  The
 * fallback is applied regardless of `useIndels`.
 */

import { Real } from '../mathutil';
import { newtonOnLogTau } from './newton';

const S = 0, M = 1, I = 2, D = 3, E = 4;

/**
 * Default minimum number of matched (both-residue) columns a pair needs before
 * we trust the ML branch length.  Below this we fall back to a fixed high
 * distance.  Three is a conservative floor: with only a couple of aligned
 * residue pairs the substitution likelihood is essentially flat and the ML τ is
 * dominated by sampling noise.  Adjustable per-call.
 */
export const DEFAULT_MIN_ALIGNED_SITES = 3;

/**
 * Default fallback distance for sparse-overlap pairs.  This equals the
 * Newton τ ceiling (`TAU_MAX = 10` in `newton.ts`) — the largest distance the
 * estimator can express — so a sparse pair reads as "as far as we can tell,
 * maximally diverged", well above the ~1-subs/site scale of typical pairs.
 */
export const DEFAULT_FALLBACK_DISTANCE = 10.0;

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
  /**
   * Include the pair-HMM indel (transition) term in the τ-objective.  Default
   * **FALSE** → substitution-only ML distance (see the module doc comment).
   * `true` → the historical joint TKF92-τ (byte-identical regression).
   */
  useIndels?: boolean;
  /**
   * Minimum matched (both-residue) columns for a pair before the ML estimate is
   * trusted; below it, `fallbackDistance` is used.  Default
   * {@link DEFAULT_MIN_ALIGNED_SITES}.  Applied regardless of `useIndels`.  Set
   * to 0 to disable the fallback entirely.
   */
  minAlignedSites?: number;
  /**
   * Distance assigned to pairs below `minAlignedSites`.  Default
   * {@link DEFAULT_FALLBACK_DISTANCE}.
   */
  fallbackDistance?: Real;
}): DistanceMatrix {
  const { sequences, colAssignments, nCols, lambda, mu, r, Qsub, pi } = args;
  const tauInit = args.tauInit ?? 1.0;
  const nIters = args.nNewtonIters ?? 5;
  const useIndels = args.useIndels ?? false;
  const minAlignedSites = args.minAlignedSites ?? DEFAULT_MIN_ALIGNED_SITES;
  const fallbackDistance = args.fallbackDistance ?? DEFAULT_FALLBACK_DISTANCE;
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
      const { N, W, matched } = pairCountsFromMSA(sequences[i], sequences[j], colToRes[i], colToRes[j], nCols, A);
      let tau: Real;
      if (matched < minAlignedSites) {
        // Too little substitution signal to estimate a reliable ML distance;
        // treat the pair as very far apart (see module doc comment).
        tau = fallbackDistance;
      } else {
        const nr = newtonOnLogTau({ lambda, mu, r, tauInit, Qsub, N, W, nIters, useIndels });
        tau = nr.tau;
      }
      d[i][j] = tau;
      d[j][i] = tau;
      Qstar[i][j] = tau;
      Qstar[j][i] = tau;
    }
  }
  return { d, Qstar };
}

/**
 * Number of MATCHED columns (both sequences have a residue) for every pair.
 * `m[i][j]` is symmetric; the diagonal is 0.  Exposed so accelerated backends
 * (e.g. the Rust/WASM joint-distance kernel, which has no fallback of its own)
 * can apply the same sparse-overlap fallback as {@link distancesFromMSA}.
 */
export function matchedColumnCounts(
  sequences: number[][], colAssignments: number[][], nCols: number,
): number[][] {
  const n = sequences.length;
  const colToRes: Map<number, number>[] = sequences.map((_, si) => {
    const m = new Map<number, number>();
    for (let k = 0; k < sequences[si].length; k++) m.set(colAssignments[si][k], k);
    return m;
  });
  const counts = Array.from({ length: n }, () => Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let matched = 0;
      for (let c = 0; c < nCols; c++) {
        if (colToRes[i].has(c) && colToRes[j].has(c)) matched++;
      }
      counts[i][j] = matched;
      counts[j][i] = matched;
    }
  }
  return counts;
}

/**
 * Extract pair-HMM transition counts N and emission counts W from the MSA-
 * implied alignment of sequences (i, j), plus the matched-column count.
 *
 * Walk the columns in order.  For each column the (i, j) pair is in one of
 * four observed configurations:
 *   - both have a residue        → M-state visit at (X[k_i], Y[k_j])
 *   - only i has a residue       → D-state visit (consume X[k_i])
 *   - only j has a residue       → I-state visit (consume Y[k_j])
 *   - neither has a residue      → not a visit; both gap, skip
 * Track the previous state; the transition (prev → cur) increments N.  Start
 * with prev = S; finish with → E.  `matched` counts M-state visits (= Σ W).
 */
function pairCountsFromMSA(
  Xseq: number[], Yseq: number[],
  XcolToRes: Map<number, number>, YcolToRes: Map<number, number>,
  nCols: number, A: number,
): { N: Real[][]; W: Real[][]; matched: number } {
  const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const W = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  let prev = S;
  let matched = 0;
  for (let c = 0; c < nCols; c++) {
    const ki = XcolToRes.get(c);
    const kj = YcolToRes.get(c);
    let cur: number | null = null;
    if (ki !== undefined && kj !== undefined) {
      cur = M;
      W[Xseq[ki]][Yseq[kj]] += 1;
      matched++;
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
  return { N, W, matched };
}
