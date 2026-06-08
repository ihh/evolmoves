/**
 * Forward-Backward on the TKF92 joint pair HMM.
 *
 * For an ancestor sequence X and descendant sequence Y, computes expected
 * transition counts N[5×5] and expected match-emission counts W[A×A], plus
 * residue-alignment posteriors P(i ~ j) suitable for AMAP-style annealing.
 *
 * Standard probability convention: M emits the pair (a, b) with probability
 * π_a · P_ab(τ); I emits a single residue with probability π_b; D emits a
 * single residue with probability π_a.  This is NOT the odds-ratio convention
 * used internally by `ts/smide.ts` `SmideForwardMatrix` — the odds-ratio form
 * makes expected match-emission counts inconvenient to read off.  We pay one
 * full DP here so the counts come out clean.
 *
 * State order: (S, M, I, D, E) = (0, 1, 2, 3, 4), matching `ts/smide.ts`.
 *
 * Reference: `_pairwise_posteriors_tkf92_jax` and `forward_backward_2d` in
 * `~/tkf-mixdom/python/tkfmixdom/jax/tree/fsa_anneal.py` (lines ~212–264).
 */

import { Real } from '../mathutil';
import { logSumExp } from '../mathutil';
import * as math from 'mathjs';

const S = 0, M = 1, I = 2, D = 3, E = 4;
const NEG_INF = -Infinity;

/** P(τ) = exp(Q τ) computed via mathjs Padé. */
function expmQtau(Q: Real[][], tau: Real): Real[][] {
  const Qm = math.matrix(Q);
  const scaled = math.multiply(Qm, tau) as math.Matrix;
  return (math.expm(scaled).toArray() as unknown) as Real[][];
}

/** logsumexp of two values (one of which may be -Inf). */
function lse2(a: Real, b: Real): Real {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/** logsumexp of an array. */
function lseArr(xs: Real[]): Real {
  let m = NEG_INF;
  for (const x of xs) if (x > m) m = x;
  if (m === NEG_INF) return NEG_INF;
  let s = 0;
  for (const x of xs) s += Math.exp(x - m);
  return m + Math.log(s);
}

export interface PairHMMParams {
  /** TKF92 5×5 transition matrix χ at the current τ. */
  chi: Real[][];
  /** A×A substitution probability matrix P_ab(τ) = exp(Qτ)_ab. */
  P: Real[][];
  /** Equilibrium frequency vector π over the alphabet. */
  pi: Real[];
}

/**
 * Build the TKF92 pair-HMM parameter bundle at a given τ.  This is the
 * place that calls `chiAndDerivs` (well, `chiAndDerivs`'s value branch via
 * `chiAtoms`).  Kept here so callers don't have to know about χ assembly.
 */
export function buildPairHMMParams(args: {
  lambda: Real; mu: Real; r: Real; tau: Real;
  Qsub: Real[][]; pi: Real[];
}): PairHMMParams {
  // Re-import chiAndDerivs lazily to avoid a circular import.
  const { chiAndDerivs } = require('./derivatives');
  const { chi } = chiAndDerivs(args.lambda, args.mu, args.r, args.tau);
  const P = expmQtau(args.Qsub, args.tau);
  return { chi, P, pi: args.pi };
}

/**
 * Result of one Forward-Backward pass at fixed (X, Y, params).
 *
 * - `logZ`: total log-likelihood log P(X, Y).
 * - `N`:    5×5 expected transition counts (only rows {S,M,I,D} × cols {M,I,D,E,E}
 *           are structurally non-zero; the implementation zeroes the rest).
 * - `W`:    A×A expected match-emission counts, indexed `[ancestor, descendant]`.
 * - `matchPost`: sparse posterior P(X[i] ~ Y[j]) for (i, j) with prob ≥ threshold.
 *           Keys are encoded `"i,j"` with i, j 1-indexed; values are
 *           probabilities in [0, 1].
 */
export interface PairFBResult {
  logZ: Real;
  N: Real[][];
  W: Real[][];
  matchPost: Map<string, Real>;
}

/**
 * Forward-Backward.  Sequences X, Y are arrays of small-integer alphabet
 * indices (0..A-1).  Returns expected counts and sparse match posteriors.
 *
 * Notation: F[i][j][s] = log P(emit X[1..i], Y[1..j] and end in state s).
 * `i` ranges over 0..|X|, `j` over 0..|Y|.  X[i] (1-indexed) lives in
 * the input array as X[i-1].
 *
 * Backward: B[i][j][s] = log P(emit X[i+1..|X|], Y[j+1..|Y|] | in state s
 * having consumed X[1..i], Y[1..j]).
 *
 * `threshold` controls the sparsity of `matchPost`: posterior alignment
 * probabilities below this are dropped.  Default 1e-2 per the FSA paper.
 */
export function forwardBackward(
  X: number[],
  Y: number[],
  params: PairHMMParams,
  threshold: Real = 1e-2,
): PairFBResult {
  const Lx = X.length;
  const Ly = Y.length;
  const A  = params.pi.length;

  // Pre-compute log-emission tables.
  // logEmitM[i-1][j-1] = log( π_{X[i-1]} · P_{X[i-1], Y[j-1]} ), 1-indexed
  // logEmitI[j-1]      = log( π_{Y[j-1]} )
  // logEmitD[i-1]      = log( π_{X[i-1]} )
  const logEmitI: Real[] = Y.map(y => Math.log(params.pi[y]));
  const logEmitD: Real[] = X.map(x => Math.log(params.pi[x]));
  const logEmitM: Real[][] = X.map(x => Y.map(y => Math.log(params.pi[x] * params.P[x][y])));
  const logChi: Real[][] = params.chi.map(row => row.map(v => v > 0 ? Math.log(v) : NEG_INF));

  // -------- Forward --------
  // F[i][j][s]; allocate (Lx+1)·(Ly+1)·5.  We store all five states even
  // though only S/M/I/D/E are meaningful at specific cells; logSumExp over
  // -Inf is a no-op.
  const F: Real[][][] = Array.from({ length: Lx + 1 }, () =>
    Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG_INF))
  );
  F[0][0][S] = 0;  // log 1

  for (let i = 0; i <= Lx; i++) {
    for (let j = 0; j <= Ly; j++) {
      if (i === 0 && j === 0) continue;
      // M arrives at (i, j) from (i-1, j-1), consuming X[i-1] and Y[j-1]
      if (i >= 1 && j >= 1) {
        const incoming: Real[] = [];
        for (let t = 0; t < 5; t++) {
          incoming.push(F[i - 1][j - 1][t] + logChi[t][M]);
        }
        F[i][j][M] = lseArr(incoming) + logEmitM[i - 1][j - 1];
      }
      // I arrives at (i, j) from (i, j-1), consuming Y[j-1]
      if (j >= 1) {
        const incoming: Real[] = [];
        for (let t = 0; t < 5; t++) {
          incoming.push(F[i][j - 1][t] + logChi[t][I]);
        }
        F[i][j][I] = lseArr(incoming) + logEmitI[j - 1];
      }
      // D arrives at (i, j) from (i-1, j), consuming X[i-1]
      if (i >= 1) {
        const incoming: Real[] = [];
        for (let t = 0; t < 5; t++) {
          incoming.push(F[i - 1][j][t] + logChi[t][D]);
        }
        F[i][j][D] = lseArr(incoming) + logEmitD[i - 1];
      }
    }
  }
  // E only at the corner
  const Eincoming: Real[] = [];
  for (let t = 0; t < 5; t++) Eincoming.push(F[Lx][Ly][t] + logChi[t][E]);
  F[Lx][Ly][E] = lseArr(Eincoming);
  const logZ = F[Lx][Ly][E];

  // -------- Backward --------
  const B: Real[][][] = Array.from({ length: Lx + 1 }, () =>
    Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG_INF))
  );
  // At the bottom-right, transitioning to E:
  B[Lx][Ly][E] = 0;  // log 1
  for (let s = 0; s < 5; s++) {
    if (s === E) continue;
    B[Lx][Ly][s] = logChi[s][E];
  }
  // Sweep (i, j) in reverse.
  for (let i = Lx; i >= 0; i--) {
    for (let j = Ly; j >= 0; j--) {
      if (i === Lx && j === Ly) continue;  // already initialised
      for (let s = 0; s < 5; s++) {
        const contribs: Real[] = [];
        // From s, we go to t.  t = M (move to i+1, j+1), I (j+1), D (i+1), E (i=Lx, j=Ly).
        if (i + 1 <= Lx && j + 1 <= Ly) {
          contribs.push(logChi[s][M] + logEmitM[i][j] + B[i + 1][j + 1][M]);
        }
        if (j + 1 <= Ly) {
          contribs.push(logChi[s][I] + logEmitI[j]     + B[i][j + 1][I]);
        }
        if (i + 1 <= Lx) {
          contribs.push(logChi[s][D] + logEmitD[i]     + B[i + 1][j][D]);
        }
        if (i === Lx && j === Ly) {
          contribs.push(logChi[s][E] + B[i][j][E]);
        }
        B[i][j][s] = lseArr(contribs);
      }
    }
  }

  // -------- Expected transition counts --------
  // N[s][t] = Σ_{(i,j) where transition s→t emits at appropriate offset}
  //          F[i][j][s] · χ[s][t] · emit_t · B[i+Δi][j+Δj][t] / Z
  const N = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  for (let i = 0; i <= Lx; i++) {
    for (let j = 0; j <= Ly; j++) {
      for (let s = 0; s < 5; s++) {
        const fsij = F[i][j][s];
        if (fsij === NEG_INF) continue;
        // s → M (consume X[i+1-1]=X[i], Y[j+1-1]=Y[j])
        if (i + 1 <= Lx && j + 1 <= Ly) {
          const c = fsij + logChi[s][M] + logEmitM[i][j] + B[i + 1][j + 1][M] - logZ;
          if (c > -Infinity) N[s][M] += Math.exp(c);
        }
        // s → I (consume Y[j])
        if (j + 1 <= Ly) {
          const c = fsij + logChi[s][I] + logEmitI[j] + B[i][j + 1][I] - logZ;
          if (c > -Infinity) N[s][I] += Math.exp(c);
        }
        // s → D (consume X[i])
        if (i + 1 <= Lx) {
          const c = fsij + logChi[s][D] + logEmitD[i] + B[i + 1][j][D] - logZ;
          if (c > -Infinity) N[s][D] += Math.exp(c);
        }
        // s → E only at corner
        if (i === Lx && j === Ly) {
          const c = fsij + logChi[s][E] + B[i][j][E] - logZ;
          if (c > -Infinity) N[s][E] += Math.exp(c);
        }
      }
    }
  }

  // -------- Expected match-emission counts + sparse posteriors --------
  // Match state posterior at (i, j), i ∈ [1..Lx], j ∈ [1..Ly]:
  //   p(M at (i, j)) = F[i][j][M] + B[i][j][M] − logZ
  // (because F already includes the M emission of X[i-1] and Y[j-1].)
  const W = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  const matchPost = new Map<string, Real>();
  for (let i = 1; i <= Lx; i++) {
    for (let j = 1; j <= Ly; j++) {
      const lp = F[i][j][M] + B[i][j][M] - logZ;
      if (lp === NEG_INF) continue;
      const p = Math.exp(lp);
      if (p < 1e-15) continue;
      W[X[i - 1]][Y[j - 1]] += p;
      if (p >= threshold) matchPost.set(`${i},${j}`, p);
    }
  }

  return { logZ, N, W, matchPost };
}
