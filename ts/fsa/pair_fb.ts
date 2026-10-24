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

import { Real , Util } from '../mathutil';
import { logSumExp } from '../mathutil';
import { expmPade13, scaleMat } from '../timetree/expm';
import { chiAndDerivs } from './derivatives';

const S = 0, M = 1, I = 2, D = 3, E = 4;
const NEG_INF = -Infinity;

/** P(τ) = exp(Q·τ) via the SHARED scaling-&-squaring Padé-13 (`ts/timetree/expm.ts`
 *  `expmPade13` ⇄ `rust/src/numerics/matexp_pade.rs` `expm_pade13`, bit-identical across tiers — the
 *  MASCO Inc-19 shared impl; was mathjs `math.expm`, a cross-tier reproducibility seam). */
function expmQtau(Q: Real[][], tau: Real): Real[][] {
  return expmPade13(scaleMat(Q, tau));
}

/** logsumexp of two values (one of which may be -Inf). */
function lse2(a: Real, b: Real): Real {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  const m = Math.max(a, b);
  return m + Util.log(Util.exp(a - m) + Util.exp(b - m));
}

/** logsumexp of an array. */
function lseArr(xs: Real[]): Real {
  let m = NEG_INF;
  for (const x of xs) if (x > m) m = x;
  if (m === NEG_INF) return NEG_INF;
  let s = 0;
  for (const x of xs) s += Util.exp(x - m);
  return m + Util.log(s);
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
 * probabilities below this are dropped.  Default 1e-2 per the FSA paper
 * (Bradley et al. 2009, eq. and §3.2 of the supplement; also `MinPostProb`
 * in the original Probcons C++ code that FSA's annealer was forked from).
 * The threshold is a property of the FSA pipeline contract, not of the DP
 * implementation: the dense {@link forwardBackward} and the linear-space
 * {@link forwardBackwardLinearSpace} apply it identically.  Expected
 * transition counts `N` and emission counts `W` are NOT threshold-filtered
 * — they accumulate full posterior mass (with a small ε floor to drop
 * floating-point noise).
 */
export function forwardBackward(
  X: number[],
  Y: number[],
  params: PairHMMParams,
  threshold: Real = 1e-2,
  topK?: number,
): PairFBResult {
  const Lx = X.length;
  const Ly = Y.length;
  const A  = params.pi.length;

  // Pre-compute log-emission tables.
  // logEmitM[i-1][j-1] = log( π_{X[i-1]} · P_{X[i-1], Y[j-1]} ), 1-indexed
  // logEmitI[j-1]      = log( π_{Y[j-1]} )
  // logEmitD[i-1]      = log( π_{X[i-1]} )
  const logEmitI: Real[] = Y.map(y => Util.log(params.pi[y]));
  const logEmitD: Real[] = X.map(x => Util.log(params.pi[x]));
  const logEmitM: Real[][] = X.map(x => Y.map(y => Util.log(params.pi[x] * params.P[x][y])));
  const logChi: Real[][] = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG_INF));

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
          if (c > -Infinity) N[s][M] += Util.exp(c);
        }
        // s → I (consume Y[j])
        if (j + 1 <= Ly) {
          const c = fsij + logChi[s][I] + logEmitI[j] + B[i][j + 1][I] - logZ;
          if (c > -Infinity) N[s][I] += Util.exp(c);
        }
        // s → D (consume X[i])
        if (i + 1 <= Lx) {
          const c = fsij + logChi[s][D] + logEmitD[i] + B[i + 1][j][D] - logZ;
          if (c > -Infinity) N[s][D] += Util.exp(c);
        }
        // s → E only at corner
        if (i === Lx && j === Ly) {
          const c = fsij + logChi[s][E] + B[i][j][E] - logZ;
          if (c > -Infinity) N[s][E] += Util.exp(c);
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
  // When `topK` is set, keep the K strongest match posteriors instead of every
  // posterior >= threshold.  This is adaptive to the pair: on divergent pairs
  // (where every posterior is tiny and a fixed threshold would keep nothing,
  // collapsing the annealed MSA to a diagonal) the top K candidates survive; and
  // it bounds the map at K (the FB already pays O(Lx·Ly), so a transient O(Lx·Ly)
  // candidate list is no worse), avoiding the unbounded blow-up a near-zero
  // threshold would cause.  W (substitution counts) still accumulates ALL mass.
  const cand: Array<[string, Real]> | null = topK !== undefined ? [] : null;
  for (let i = 1; i <= Lx; i++) {
    for (let j = 1; j <= Ly; j++) {
      const lp = F[i][j][M] + B[i][j][M] - logZ;
      if (lp === NEG_INF) continue;
      const p = Util.exp(lp);
      if (p < 1e-15) continue;
      W[X[i - 1]][Y[j - 1]] += p;
      if (cand) cand.push([`${i},${j}`, p]);
      else if (p >= threshold) matchPost.set(`${i},${j}`, p);
    }
  }
  if (cand) {
    cand.sort((a, b) => b[1] - a[1]);
    const keep = Math.min(topK!, cand.length);
    for (let k = 0; k < keep; k++) matchPost.set(cand[k][0], cand[k][1]);
  }

  return { logZ, N, W, matchPost };
}


// ============================================================
// Linear-space Forward-Backward (Hirschberg-style D&C applied to FB)
// ============================================================
//
// Same outputs as {@link forwardBackward} (logZ, N, W, matchPost) at f64
// precision, but the DP storage drops from O(Lx · Ly · 5) to
// O((Ly + 1) · 5 · log Lx) plus an O(budgetCells) base-case strip.
//
// Citation note.  The earlier "Meyer & Miklós 2005" header was a
// misattribution: Miklós & Meyer 2005 explicitly avoid Hirschberg-style
// D&C ("an algorithm along the lines of the Hirschberg algorithm cannot
// be applied") because they target SUMMARY STATISTICS only (expected
// transition + emission counts) and achieve O(M) memory by augmented-
// Forward propagation without ever materialising per-cell posteriors.
// Our algorithm DOES materialise per-cell posteriors (we need sparse
// matchPost above ε for the second FB pass of each pair in the
// FSA warm-start), and that's incompatible with the M-M aggregation
// trick.  See doc/tex/main.tex appendix "FSA warm-start" §"Linear-space
// FB via D&C" for the full discussion.  Algorithmic ancestor:
// Hirschberg 1975 (linear-space LCS via D&C).
//
// Algorithm: Hirschberg-style divide and conquer.  At each level we
// (a) roll a Forward strip from row i0 to a midpoint row iCut,
// (b) roll a Backward strip from row i1 to iCut, then
// (c) recurse on [i0..iCut] (using F[i0] given and B[iCut] just computed)
//     and [iCut..i1] (using F[iCut] and B[i1]).
// At the leaves (when the strip fits within `budgetCells`) we materialise
// the full FB on the small strip and aggregate per-cell contributions to
// N, W, and matchPost.
//
// Responsibility split (no double counting):
//   Strip [i0..i1] handles transitions whose TAIL is in rows [i0..i1-1].
//   If i1 == Lx it additionally handles transitions with tail in row Lx —
//   the s→I stays and the s→E at (Lx, Ly).
//   Strip [i0..i1] handles M-state cells (i, j, M) for i ∈ [i0+1..i1].
// The cut at iCut splits as [i0..iCut] + [iCut..i1]; the TOP child owns
// M-cells at rows (i0, iCut] (iCut included), the BOTTOM child owns M-cells
// at (iCut, i1] and transitions out of row iCut.
//
// Time: O(Lx · Ly · log Lx) — at each level the strip work totals O(Lx · Ly),
// across O(log Lx) levels, plus one full FB pass at the base cases.
//
// Substitution convention for transposition: if Ly > Lx we re-orient onto
// X' = Y, Y' = X with a relabelled χ (I↔D), keeping P and π.  This is
// correct when the joint emission π[a]·P[a][b] is symmetric in (a, b)
// — i.e., when Q is reversible (which is the case for every standard
// nucleotide / amino-acid model: JC, K2P, F81, HKY, GTR, JTT, WAG, LG).

const STATES_VEC: [number, number, number, number, number] = [0, 1, 2, 3, 4];
/** A `(Ly+1)·5` row of log F or B values.  Exported so the WGSL dispatcher
 *  can feed GPU-computed boundary rows back into the CPU base case. */
export type StateRow = Real[];

/** Shared context for the linear-space FB.  Holds the precomputed
 *  log-emission tables and log-χ.  Exported so the WGSL dispatcher can
 *  build one and pass it to {@link fbBaseCase}. */
export interface FBLinCtx {
  X: number[];
  Y: number[];
  Lx: number;
  Ly: number;
  A: number;
  logChi: Real[][];
  logEmitM: Real[][]; // (Lx) × (Ly)
  logEmitI: Real[];   // (Ly)
  logEmitD: Real[];   // (Lx)
}

function emptyRow(Ly: number): StateRow[] {
  const r: StateRow[] = new Array(Ly + 1);
  for (let j = 0; j <= Ly; j++) r[j] = [NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF];
  return r;
}

function resetRow(row: StateRow[]): void {
  for (let j = 0; j < row.length; j++) {
    const c = row[j];
    c[0] = NEG_INF; c[1] = NEG_INF; c[2] = NEG_INF; c[3] = NEG_INF; c[4] = NEG_INF;
  }
}

function copyRow(src: StateRow[]): StateRow[] {
  const Ly1 = src.length;
  const r: StateRow[] = new Array(Ly1);
  for (let j = 0; j < Ly1; j++) r[j] = src[j].slice();
  return r;
}

function lseN(values: Real[]): Real {
  let m = NEG_INF;
  for (let k = 0; k < values.length; k++) if (values[k] > m) m = values[k];
  if (m === NEG_INF) return NEG_INF;
  let s = 0;
  for (let k = 0; k < values.length; k++) s += Util.exp(values[k] - m);
  return m + Util.log(s);
}

/**
 * Within-row Forward I-recurrence, starting from `row[0]` and filling
 * `row[j][I]` for j ∈ [1..Ly] using `row[j-1][·]`.  All other state slots
 * at j ≥ 1 remain at their seeded value (typically NEG_INF).  Used to
 * complete the F-boundary at row 0 once F[0][0][S] = 0 is seeded.
 */
function propagateForwardI(ctx: FBLinCtx, row: StateRow[]): void {
  const logChi = ctx.logChi;
  for (let j = 1; j <= ctx.Ly; j++) {
    const t0 = row[j - 1][0] + logChi[0][I];
    const t1 = row[j - 1][1] + logChi[1][I];
    const t2 = row[j - 1][2] + logChi[2][I];
    const t3 = row[j - 1][3] + logChi[3][I];
    const t4 = row[j - 1][4] + logChi[4][I];
    row[j][I] = lseN([t0, t1, t2, t3, t4]) + ctx.logEmitI[j - 1];
  }
}

/**
 * Within-row Backward I-recurrence at the bottom edge row Lx.  Seeds
 * `row[Ly][E] = 0` and `row[Ly][s≠E] = logChi[s][E]`, then propagates
 * I-stays right-to-left so `row[j][s] = lseN_{stays} (logChi[s][I] +
 * logEmitI[j] + row[j+1][I])` for j < Ly.  All M/D transitions out of
 * row Lx are impossible (i+1 > Lx).
 */
export function buildBoundaryB_atLastRow(ctx: FBLinCtx): StateRow[] {
  const row = emptyRow(ctx.Ly);
  const Ly = ctx.Ly;
  const logChi = ctx.logChi;
  row[Ly][E] = 0;
  for (let s = 0; s < 5; s++) if (s !== E) row[Ly][s] = logChi[s][E];
  for (let j = Ly - 1; j >= 0; j--) {
    for (let s = 0; s < 5; s++) {
      // Only s→I is possible from (Lx, j) (j < Ly): consume Y[j], head at (Lx, j+1).
      // s→E requires j == Ly (handled above).  s→M / s→D require i+1 ≤ Lx, false.
      row[j][s] = logChi[s][I] + ctx.logEmitI[j] + row[j + 1][I];
    }
  }
  return row;
}

/**
 * Rolling-row Forward strip.  Given F[i0] (`Fi0`), advances row by row to
 * compute and return F[i1].  Memory: O(Ly · 5).  Time: O((i1 - i0) · Ly).
 * Caller owns the returned row.
 */
function stripForward(ctx: FBLinCtx, i0: number, i1: number, Fi0: StateRow[]): StateRow[] {
  if (i1 === i0) return copyRow(Fi0);
  const logChi = ctx.logChi;
  const Ly = ctx.Ly;
  let prev: StateRow[] = copyRow(Fi0);
  let cur: StateRow[] = emptyRow(Ly);
  for (let i = i0 + 1; i <= i1; i++) {
    resetRow(cur);
    const eD_i = ctx.logEmitD[i - 1];
    for (let j = 0; j <= Ly; j++) {
      // M: tail at prev[j-1]
      if (j >= 1) {
        const p = prev[j - 1];
        cur[j][M] = lseN([
          p[0] + logChi[0][M], p[1] + logChi[1][M], p[2] + logChi[2][M],
          p[3] + logChi[3][M], p[4] + logChi[4][M],
        ]) + ctx.logEmitM[i - 1][j - 1];
      }
      // D: tail at prev[j]
      {
        const p = prev[j];
        cur[j][D] = lseN([
          p[0] + logChi[0][D], p[1] + logChi[1][D], p[2] + logChi[2][D],
          p[3] + logChi[3][D], p[4] + logChi[4][D],
        ]) + eD_i;
      }
      // I: tail at cur[j-1] (left-to-right ordering ensures availability)
      if (j >= 1) {
        const p = cur[j - 1];
        cur[j][I] = lseN([
          p[0] + logChi[0][I], p[1] + logChi[1][I], p[2] + logChi[2][I],
          p[3] + logChi[3][I], p[4] + logChi[4][I],
        ]) + ctx.logEmitI[j - 1];
      }
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev;
}

/**
 * Rolling-row Backward strip.  Given B[i1] (`Bi1`), retreats row by row to
 * compute and return B[i0].  Memory: O(Ly · 5).  Time: O((i1 - i0) · Ly).
 * Caller owns the returned row.  Handles the s→E transition implicitly via
 * the bottom-edge seeding inside `Bi1` (built by `buildBoundaryB_atLastRow`
 * at top level, or computed by a previous strip).
 */
function stripBackward(ctx: FBLinCtx, i0: number, i1: number, Bi1: StateRow[]): StateRow[] {
  if (i1 === i0) return copyRow(Bi1);
  const logChi = ctx.logChi;
  const Lx = ctx.Lx, Ly = ctx.Ly;
  let next: StateRow[] = copyRow(Bi1);
  let cur: StateRow[] = emptyRow(Ly);
  for (let i = i1 - 1; i >= i0; i--) {
    resetRow(cur);
    const eD_i = ctx.logEmitD[i]; // for s→D at (i, j) → (i+1, j); valid since i+1 ≤ i1 ≤ Lx
    for (let j = Ly; j >= 0; j--) {
      const eM_ij = (j + 1 <= Ly) ? ctx.logEmitM[i][j] : NEG_INF; // only used when j+1 ≤ Ly
      const eI_j  = (j + 1 <= Ly) ? ctx.logEmitI[j]   : NEG_INF;
      for (let s = 0; s < 5; s++) {
        const contribs: Real[] = [];
        if (j + 1 <= Ly) contribs.push(logChi[s][M] + eM_ij + next[j + 1][M]);
        if (j + 1 <= Ly) contribs.push(logChi[s][I] + eI_j  + cur[j + 1][I]);
        if (true)        contribs.push(logChi[s][D] + eD_i  + next[j][D]);
        // s→E only at (Lx, Ly); never inside a strip with i < i1 ≤ Lx.
        cur[j][s] = lseN(contribs);
      }
    }
    const tmp = next; next = cur; cur = tmp;
  }
  return next;
}

/**
 * Materialise the full FB on a small strip [i0..i1] and aggregate
 * contributions into the running N / W / matchPost accumulators.  Allocates
 * O((i1-i0+1) · Ly · 5) scratch — bounded by `budgetCells` at the call site.
 *
 * Exported so async dispatchers (WGSL, future WASM-async) that handle the
 * D&C recursion themselves can delegate the leaf strip's full FB pass + N/W
 * aggregation to the same CPU code path used internally.
 */
export function fbBaseCase(
  ctx: FBLinCtx,
  i0: number, i1: number,
  Fi0: StateRow[], Bi1: StateRow[],
  logZ: Real, threshold: Real,
  N: Real[][], W: Real[][], matchPost: Map<string, Real>,
): void {
  const Lx = ctx.Lx, Ly = ctx.Ly;
  const logChi = ctx.logChi;
  const nRows = i1 - i0 + 1;
  const F: StateRow[][] = new Array(nRows);
  const B: StateRow[][] = new Array(nRows);
  for (let r = 0; r < nRows; r++) { F[r] = emptyRow(Ly); B[r] = emptyRow(Ly); }
  // Seed boundaries.
  for (let j = 0; j <= Ly; j++) for (let s = 0; s < 5; s++) F[0][j][s] = Fi0[j][s];
  for (let j = 0; j <= Ly; j++) for (let s = 0; s < 5; s++) B[nRows - 1][j][s] = Bi1[j][s];
  // Forward fill F[1..nRows-1].
  for (let i = i0 + 1; i <= i1; i++) {
    const ri = i - i0;
    const eD_i = ctx.logEmitD[i - 1];
    for (let j = 0; j <= Ly; j++) {
      if (j >= 1) {
        const p = F[ri - 1][j - 1];
        F[ri][j][M] = lseN([
          p[0] + logChi[0][M], p[1] + logChi[1][M], p[2] + logChi[2][M],
          p[3] + logChi[3][M], p[4] + logChi[4][M],
        ]) + ctx.logEmitM[i - 1][j - 1];
      }
      {
        const p = F[ri - 1][j];
        F[ri][j][D] = lseN([
          p[0] + logChi[0][D], p[1] + logChi[1][D], p[2] + logChi[2][D],
          p[3] + logChi[3][D], p[4] + logChi[4][D],
        ]) + eD_i;
      }
      if (j >= 1) {
        const p = F[ri][j - 1];
        F[ri][j][I] = lseN([
          p[0] + logChi[0][I], p[1] + logChi[1][I], p[2] + logChi[2][I],
          p[3] + logChi[3][I], p[4] + logChi[4][I],
        ]) + ctx.logEmitI[j - 1];
      }
    }
  }
  // Backward fill B[0..nRows-2].
  for (let i = i1 - 1; i >= i0; i--) {
    const ri = i - i0;
    const eD_i = ctx.logEmitD[i];
    for (let j = Ly; j >= 0; j--) {
      for (let s = 0; s < 5; s++) {
        const contribs: Real[] = [];
        if (i + 1 <= Lx && j + 1 <= Ly) contribs.push(logChi[s][M] + ctx.logEmitM[i][j] + B[ri + 1][j + 1][M]);
        if (j + 1 <= Ly)               contribs.push(logChi[s][I] + ctx.logEmitI[j]    + B[ri][j + 1][I]);
        if (i + 1 <= Lx)               contribs.push(logChi[s][D] + eD_i               + B[ri + 1][j][D]);
        if (i === Lx && j === Ly)      contribs.push(logChi[s][E]);
        B[ri][j][s] = lseN(contribs);
      }
    }
  }
  // Aggregate transitions: tail in rows [i0..i1-1].
  for (let i = i0; i <= i1 - 1; i++) {
    const ri = i - i0;
    for (let j = 0; j <= Ly; j++) {
      for (let s = 0; s < 5; s++) {
        const fsij = F[ri][j][s];
        if (fsij === NEG_INF) continue;
        if (i + 1 <= Lx && j + 1 <= Ly) {
          const c = fsij + logChi[s][M] + ctx.logEmitM[i][j] + B[ri + 1][j + 1][M] - logZ;
          if (c > NEG_INF) N[s][M] += Util.exp(c);
        }
        if (j + 1 <= Ly) {
          const c = fsij + logChi[s][I] + ctx.logEmitI[j] + B[ri][j + 1][I] - logZ;
          if (c > NEG_INF) N[s][I] += Util.exp(c);
        }
        if (i + 1 <= Lx) {
          const c = fsij + logChi[s][D] + ctx.logEmitD[i] + B[ri + 1][j][D] - logZ;
          if (c > NEG_INF) N[s][D] += Util.exp(c);
        }
      }
    }
  }
  // If i1 == Lx, also handle row-Lx tail transitions (I and E).  These have
  // tail in row Lx, which the [i0..i1-1] sweep above excludes.
  if (i1 === Lx) {
    const ri = Lx - i0;
    for (let j = 0; j <= Ly; j++) {
      for (let s = 0; s < 5; s++) {
        const fsij = F[ri][j][s];
        if (fsij === NEG_INF) continue;
        if (j + 1 <= Ly) {
          const c = fsij + logChi[s][I] + ctx.logEmitI[j] + B[ri][j + 1][I] - logZ;
          if (c > NEG_INF) N[s][I] += Util.exp(c);
        }
        if (j === Ly) {
          const c = fsij + logChi[s][E] - logZ;
          if (c > NEG_INF) N[s][E] += Util.exp(c);
        }
      }
    }
  }
  // Aggregate M-state posteriors (W and matchPost) at rows [i0+1..i1].
  for (let i = i0 + 1; i <= i1; i++) {
    const ri = i - i0;
    for (let j = 1; j <= Ly; j++) {
      const lp = F[ri][j][M] + B[ri][j][M] - logZ;
      if (lp === NEG_INF) continue;
      const p = Util.exp(lp);
      if (p < 1e-15) continue;
      W[ctx.X[i - 1]][ctx.Y[j - 1]] += p;
      if (p >= threshold) matchPost.set(`${i},${j}`, p);
    }
  }
}

function fbRecurse(
  ctx: FBLinCtx,
  i0: number, i1: number,
  Fi0: StateRow[], Bi1: StateRow[],
  logZ: Real, threshold: Real, budgetCells: number,
  N: Real[][], W: Real[][], matchPost: Map<string, Real>,
): void {
  const nCells = (i1 - i0 + 1) * (ctx.Ly + 1);
  if (nCells <= budgetCells || (i1 - i0) <= 1) {
    fbBaseCase(ctx, i0, i1, Fi0, Bi1, logZ, threshold, N, W, matchPost);
    return;
  }
  const iCut = (i0 + i1) >> 1;
  const F_at_iCut = stripForward(ctx, i0, iCut, Fi0);
  const B_at_iCut = stripBackward(ctx, iCut, i1, Bi1);
  fbRecurse(ctx, i0, iCut, Fi0, B_at_iCut, logZ, threshold, budgetCells, N, W, matchPost);
  fbRecurse(ctx, iCut, i1, F_at_iCut, Bi1, logZ, threshold, budgetCells, N, W, matchPost);
}

/**
 * Build the F-boundary at row 0: F[0][0][S] = 0; F[0][j][I] for j ≥ 1
 * propagated via the within-row I-recurrence; all other entries NEG_INF.
 */
export function buildBoundaryF_atFirstRow(ctx: FBLinCtx): StateRow[] {
  const row = emptyRow(ctx.Ly);
  row[0][S] = 0;
  propagateForwardI(ctx, row);
  return row;
}

/**
 * Compute log P(X, Y) via a rolling-row Forward sweep — used to obtain the
 * normaliser before the D&C recursion (which needs logZ at every base case
 * to convert mass-products into posteriors).  Memory O(Ly · 5).  This pass
 * is shared with `stripForward`'s recurrence; we don't reuse the recursion's
 * own strip results here because the recursion's logZ-at-base-case would
 * need to bubble up before any cell can be aggregated — a noisier control
 * flow than just running one extra Forward sweep.
 */
function computeLogZ(ctx: FBLinCtx, F0: StateRow[]): Real {
  const FLx = stripForward(ctx, 0, ctx.Lx, F0);
  // Read absorbing mass: F[Lx][Ly][E] = lseN_s (F[Lx][Ly][s] + logChi[s][E]).
  // F0 already includes the within-row I-mass at row 0; stripForward
  // propagates it through.  We do NOT add it again here.
  const terms: Real[] = [];
  for (let s = 0; s < 5; s++) terms.push(FLx[ctx.Ly][s] + ctx.logChi[s][E]);
  return lseN(terms);
}

function transposePairHMMParams(p: PairHMMParams): PairHMMParams {
  const swap = (s: number): number => (s === I ? D : (s === D ? I : s));
  const newChi: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  for (let s = 0; s < 5; s++)
    for (let t = 0; t < 5; t++)
      newChi[swap(s)][swap(t)] = p.chi[s][t];
  // For reversible Q, joint(a, b) = π[a] · P[a][b] is symmetric in (a, b),
  // so the substitution matrix carries over unchanged.  See module header
  // for the reversibility caveat.
  return { chi: newChi, P: p.P, pi: p.pi };
}

function untransposeFBResult(result: PairFBResult, A: number): PairFBResult {
  const swap = (s: number): number => (s === I ? D : (s === D ? I : s));
  const N: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) N[swap(s)][swap(t)] = result.N[s][t];
  const W: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) W[b][a] = result.W[a][b];
  const matchPost = new Map<string, Real>();
  for (const [key, p] of result.matchPost) {
    const [iStr, jStr] = key.split(',');
    matchPost.set(`${jStr},${iStr}`, p);
  }
  return { logZ: result.logZ, N, W, matchPost };
}

export interface ForwardBackwardLinearSpaceOpts {
  /**
   * Maximum cells (rows × (Ly+1)) for a base-case strip — controls the
   * memory/time tradeoff.  Smaller ⇒ less memory, more recursion overhead.
   * Default: `max(256, 8 · (Ly + 1))`.  Setting this to `Infinity`
   * degenerates to a single base case (equivalent to dense FB).
   */
  budgetCells?: number;
  /**
   * If true, skip the Ly > Lx transposition that orients the longer
   * sequence onto the row axis.  Default: false.  Disable only if your Q
   * is non-reversible (i.e., π[a]·P[a][b] is asymmetric in (a, b)).
   */
  noTranspose?: boolean;
}

/**
 * Linear-space Forward-Backward — same outputs as {@link forwardBackward}
 * (logZ, N, W, sparse matchPost) at f64 precision, but O((Ly+1)·5·log Lx)
 * peak memory instead of O(Lx·Ly·5).  See the module banner above
 * `STATES_VEC` for the algorithm and responsibility split.
 *
 * `threshold` has the SAME semantic as in {@link forwardBackward}: it
 * filters which match-state posteriors land in `matchPost` and is not
 * applied to N or W.  Given identical (X, Y, params, threshold), the two
 * functions return identical results up to f64 floating-point noise.
 */
/** Build the {@link FBLinCtx} shared between every strip/base-case call
 *  for a single (X, Y, params) triple — precomputes log-emission tables
 *  and log-χ in f64.  Exported so async dispatchers (e.g. WGSL) can
 *  reuse the same context. */
export function buildFBLinCtx(X: number[], Y: number[], params: PairHMMParams): FBLinCtx {
  const Lx = X.length, Ly = Y.length, A = params.pi.length;
  const logEmitI: Real[] = Y.map(y => Util.log(params.pi[y]));
  const logEmitD: Real[] = X.map(x => Util.log(params.pi[x]));
  const logEmitM: Real[][] = X.map(x => Y.map(y => Util.log(params.pi[x] * params.P[x][y])));
  const logChi: Real[][] = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG_INF));
  return { X, Y, Lx, Ly, A, logChi, logEmitM, logEmitI, logEmitD };
}

export function forwardBackwardLinearSpace(
  X: number[],
  Y: number[],
  params: PairHMMParams,
  threshold: Real = 1e-2,
  opts: ForwardBackwardLinearSpaceOpts = {},
): PairFBResult {
  if (!opts.noTranspose && Y.length > X.length) {
    const paramsT = transposePairHMMParams(params);
    const result = forwardBackwardLinearSpace(Y, X, paramsT, threshold,
      { ...opts, noTranspose: true });
    return untransposeFBResult(result, params.pi.length);
  }

  const Lx = X.length, Ly = Y.length;
  const A = params.pi.length;
  const budgetCells = opts.budgetCells ?? Math.max(256, 8 * (Ly + 1));

  const ctx = buildFBLinCtx(X, Y, params);

  const F0 = buildBoundaryF_atFirstRow(ctx);
  const BL = buildBoundaryB_atLastRow(ctx);
  const logZ = computeLogZ(ctx, F0);

  const N: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const W: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  const matchPost = new Map<string, Real>();

  fbRecurse(ctx, 0, Lx, F0, BL, logZ, threshold, budgetCells, N, W, matchPost);

  // Silence the unused-state-vec lint while keeping the constant available
  // for future loop-unrolled inner products.
  void STATES_VEC;

  return { logZ, N, W, matchPost };
}
