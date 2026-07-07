/**
 * Linear-space (Hirschberg divide-and-conquer) pairwise Viterbi for the TKF92
 * one-hot pair HMM — the same most-probable alignment as the full-matrix
 * {@link pairViterbi} (`ts/fsa/viterbi_sl.ts`), but in O((Ly+1)·5·log Lx)
 * rolling-strip memory plus O(budget) base-case scratch, instead of the full
 * O(Lx·Ly·5) Viterbi + backpointer matrices.  For long sequences the full
 * matrices are the limiting cost; the D&C trades a ~2× constant in time for a
 * quadratic→linear cut in memory.
 *
 * This is the max-plus analogue of the linear-space Forward-Backward in
 * `ts/fsa/pair_fb.ts` (rolling strips, same FSA scalar emissions) wearing the
 * traceback-reconstructing recursion of `ts/smide.ts`
 * (`smideLinSpaceTracebackRec`): cut on the row axis, compute a forward-max
 * strip to the cut row and a backward-max strip from it, pick the optimal
 * crossing cell (cut, j*, s*∈{M,D}) by argmax of Vf+Vb, and recurse on the two
 * sub-rectangles.  Unlike the SMIDE traceback (which *samples* a path for an
 * MCMC proposal), Viterbi takes the argmax — deterministic, no RNG.
 *
 * State order (S, M, I, D, E) = (0, 1, 2, 3, 4), matching `pair_fb.ts` /
 * `smide.ts`.  Emissions are the one-hot TKF92 convention (M emits π_x·P_xy,
 * I emits π_y, D emits π_x), identical to {@link pairViterbi}; the only
 * O(Lx·Ly) table (logEmitM) is evaluated lazily as logπ_x + logP_xy so the
 * working set stays linear.
 *
 * This TS function is the definitive correctness reference for the Rust/WASM
 * (`rust/src/fsa/viterbi.rs`) and WGSL (`fsa_viterbi_*_strip.wgsl`) ports.
 */
import { Real , Util } from '../mathutil';
import { PairHMMParams } from './pair_fb';
import { PairCol, ViterbiResult } from './viterbi_sl';

const S = 0, M = 1, I = 2, D = 3, E = 4;
const NEG = -Infinity;

/** Shared, truly-linear context for the D&C Viterbi.  `lm(i, j)` is the lazy
 *  M-emission logπ_{X[i]} + logP_{X[i],Y[j]} (0-indexed residues); the only
 *  O(Lx·Ly) table is never materialised. */
export interface ViterbiLinCtx {
  X: number[];
  Y: number[];
  Lx: number;
  Ly: number;
  logChi: Real[][];      // 5×5
  logEmitI: Real[];      // O(Ly): logπ_{Y[j]}
  logEmitD: Real[];      // O(Lx): logπ_{X[i]}
  logPi: Real[];         // O(A)
  logP: Real[][];        // O(A²)
  lm(i: number, j: number): Real;  // logπ_{X[i]} + logP_{X[i],Y[j]} (0-indexed)
}

export function makeViterbiLinCtx(X: number[], Y: number[], params: PairHMMParams): ViterbiLinCtx {
  const A = params.pi.length;
  const logPi: Real[] = params.pi.map(p => Util.log(p));
  const logP: Real[][] = params.P.map(row => row.map(v => Util.log(v)));
  const logChi: Real[][] = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));
  const logEmitI: Real[] = Y.map(y => logPi[y]);
  const logEmitD: Real[] = X.map(x => logPi[x]);
  void A;
  return {
    X, Y, Lx: X.length, Ly: Y.length, logChi, logEmitI, logEmitD, logPi, logP,
    lm: (i: number, j: number): Real => logPi[X[i]] + logP[X[i]][Y[j]],
  };
}

/** max over a short list, -Infinity-safe (Math.max(-Inf, x) = x). */
function mx4(a: Real, b: Real, c: Real, d: Real): Real {
  let m = a; if (b > m) m = b; if (c > m) m = c; if (d > m) m = d; return m;
}

/**
 * Forward-max strip.  Rolls rows i0..iCut keeping only two rows, returns row
 * iCut as `[j - j0][state - 1]` for state ∈ {M, I, D}: the max log-score of a
 * path that starts at (i0, j0) in state s0 and ends at (iCut, j, state).  The
 * crossing/seed handling mirrors `smideForwardStripLastRow`; the M/I/D
 * recurrence and emissions mirror `pair_fb.ts` `stripForward` (max not lse).
 */
function viterbiForwardStripLastRow(c: ViterbiLinCtx, i0: number, j0: number, s0: number, iCut: number, j1: number): Real[][] {
  const lt = c.logChi, Cn = j1 - j0 + 1;
  const newRow = (): Real[][] => Array.from({ length: Cn }, () => [NEG, NEG, NEG]);
  let prev = newRow(), cur = newRow();
  for (let i = i0; i <= iCut; i++) {
    for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = NEG; cur[rj][1] = NEG; cur[rj][2] = NEG; }
    for (let j = j0; j <= j1; j++) {
      const rj = j - j0;
      // M: tail at (i-1, j-1).
      if (i > i0 && j > j0) {
        const p = prev[rj - 1];
        const ps = (s0 === S && i === i0 + 1 && j === j0 + 1) ? lt[S][M] : NEG;
        cur[rj][M - 1] = mx4(ps, p[M - 1] + lt[M][M], p[I - 1] + lt[I][M], p[D - 1] + lt[D][M]) + c.lm(i - 1, j - 1);
      }
      // D: tail at (i-1, j).
      if (i > i0) {
        const p = prev[rj];
        const ps = (s0 === S && i === i0 + 1 && j === j0) ? lt[S][D] : NEG;
        cur[rj][D - 1] = mx4(ps, p[M - 1] + lt[M][D], p[I - 1] + lt[I][D], p[D - 1] + lt[D][D]) + c.logEmitD[i - 1];
      }
      // I: tail at (i, j-1) (current row, left-to-right).
      if (j > j0) {
        const p = cur[rj - 1];
        const ps = (s0 === S && i === i0 && j === j0 + 1) ? lt[S][I] : NEG;
        cur[rj][I - 1] = mx4(ps, p[M - 1] + lt[M][I], p[I - 1] + lt[I][I], p[D - 1] + lt[D][I]) + c.logEmitI[j - 1];
      }
      // Seed the start cell (its emission was counted by the parent strip).
      if (i === i0 && j === j0 && s0 !== S && cur[rj][s0 - 1] < 0) cur[rj][s0 - 1] = 0;
    }
    const t = prev; prev = cur; cur = t;
  }
  return prev;
}

/**
 * Backward-max strip.  Rolls rows i1..iCut, returns row iCut as
 * `[j - j0][state - 1]`: the max log-score of a path from (iCut, j, state) to
 * (i1, j1, s1) (s1 ∈ {M, D, E}; E only at (Lx, Ly)).  Emissions belong to the
 * destination cell (FSA convention), mirroring `pair_fb.ts` `stripBackward`.
 */
function viterbiReverseStripLastRow(c: ViterbiLinCtx, iCut: number, j0: number, i1: number, j1: number, s1: number): Real[][] {
  const lt = c.logChi, Cn = j1 - j0 + 1;
  const newRow = (): Real[][] => Array.from({ length: Cn }, () => [NEG, NEG, NEG]);
  let next = newRow(), cur = newRow();
  const calc = (i: number, j: number, s: number, curR: Real[][], nextR: Real[][]): Real => {
    const rj = j - j0;
    let m = NEG;
    if (i === i1 && j === j1 && s === s1) m = 0;                                   // reached target
    if (s1 === E && i === c.Lx && j === c.Ly) { const v = lt[s][E]; if (v > m) m = v; }  // terminate into E
    if (i < i1 && j < j1) { const v = lt[s][M] + c.lm(i, j) + nextR[rj + 1][M - 1]; if (v > m) m = v; }
    if (j < j1) { const v = lt[s][I] + c.logEmitI[j] + curR[rj + 1][I - 1]; if (v > m) m = v; }
    if (i < i1) { const v = lt[s][D] + c.logEmitD[i] + nextR[rj][D - 1]; if (v > m) m = v; }
    return m;
  };
  for (let i = i1; i >= iCut; i--) {
    for (let rj = 0; rj < Cn; rj++) { cur[rj][0] = NEG; cur[rj][1] = NEG; cur[rj][2] = NEG; }
    for (let j = j1; j >= j0; j--) {
      const rj = j - j0;
      cur[rj][M - 1] = calc(i, j, M, cur, next);
      cur[rj][I - 1] = calc(i, j, I, cur, next);
      cur[rj][D - 1] = calc(i, j, D, cur, next);
    }
    const t = next; next = cur; cur = t;
  }
  return next;
}

/** Full forward-max subrect over [i0..i1]×[j0..j1], seeded at (i0,j0,s0).
 *  Returns F as `[i - i0][j - j0][state - 1]`.  O((i1-i0+1)·(j1-j0+1)) — bounded
 *  by `budgetCells` at the call site.  Mirrors `smideForwardSubrect` (max). */
function viterbiForwardSubrect(c: ViterbiLinCtx, i0: number, j0: number, s0: number, i1: number, j1: number): Real[][][] {
  const lt = c.logChi, nRows = i1 - i0 + 1, Cn = j1 - j0 + 1;
  const F: Real[][][] = Array.from({ length: nRows }, () => Array.from({ length: Cn }, () => [NEG, NEG, NEG]));
  for (let i = i0; i <= i1; i++) {
    const ri = i - i0;
    for (let j = j0; j <= j1; j++) {
      const rj = j - j0;
      if (i > i0 && j > j0) {
        const p = F[ri - 1][rj - 1];
        const ps = (s0 === S && i === i0 + 1 && j === j0 + 1) ? lt[S][M] : NEG;
        F[ri][rj][M - 1] = mx4(ps, p[M - 1] + lt[M][M], p[I - 1] + lt[I][M], p[D - 1] + lt[D][M]) + c.lm(i - 1, j - 1);
      }
      if (i > i0) {
        const p = F[ri - 1][rj];
        const ps = (s0 === S && i === i0 + 1 && j === j0) ? lt[S][D] : NEG;
        F[ri][rj][D - 1] = mx4(ps, p[M - 1] + lt[M][D], p[I - 1] + lt[I][D], p[D - 1] + lt[D][D]) + c.logEmitD[i - 1];
      }
      if (j > j0) {
        const p = F[ri][rj - 1];
        const ps = (s0 === S && i === i0 && j === j0 + 1) ? lt[S][I] : NEG;
        F[ri][rj][I - 1] = mx4(ps, p[M - 1] + lt[M][I], p[I - 1] + lt[I][I], p[D - 1] + lt[D][I]) + c.logEmitI[j - 1];
      }
      if (i === i0 && j === j0 && s0 !== S && F[ri][rj][s0 - 1] < 0) F[ri][rj][s0 - 1] = 0;
    }
  }
  return F;
}

/** Base case: build the full subrect F, then walk the argmax predecessors from
 *  (i1,j1,s1) back to (i0,j0,s0).  Returns the state list s0 … (excluding s1).
 *  Deterministic (Viterbi); mirrors `smideBaseSubrectTraceback` with argmax.
 *  Exported so the WebGPU dispatcher can delegate leaf strips to the same CPU
 *  code path (the strips are on the GPU; the base case + crossing stay on CPU). */
export function viterbiBaseSubrectTraceback(c: ViterbiLinCtx, i0: number, j0: number, s0: number, i1: number, j1: number, s1: number): number[] {
  const F = viterbiForwardSubrect(c, i0, j0, s0, i1, j1);
  const lt = c.logChi;
  const states: number[] = [];
  let i = i1, j = j1, k = s1; states.push(k);
  while (!(i === i0 && j === j0 && k === s0)) {
    // Predecessor offsets by current state k.
    const prevs: [number, number, number][] =
      k === M ? [[M, -1, -1], [I, -1, -1], [D, -1, -1], [S, -1, -1]] :
      k === I ? [[M, 0, -1], [I, 0, -1], [D, 0, -1], [S, 0, -1]] :
      k === D ? [[M, -1, 0], [I, -1, 0], [D, -1, 0], [S, -1, 0]] :
      k === E ? [[M, 0, 0], [I, 0, 0], [D, 0, 0], [S, 0, 0]] : [];
    let bestP = -1, bestI = -1, bestJ = -1, bestScore = NEG;
    for (const [p, di, dj] of prevs) {
      const ni = i + di, nj = j + dj;
      if (ni < i0 || nj < j0) continue;
      let lf: Real;
      if (p === S) { if (!(ni === i0 && nj === j0 && s0 === S)) continue; lf = 0; }
      else lf = F[ni - i0][nj - j0][p - 1];
      const ltpk = lt[p][k];
      if (lf > NEG && ltpk > NEG) {
        const score = lf + ltpk;
        if (score > bestScore) { bestScore = score; bestP = p; bestI = ni; bestJ = nj; }
      }
    }
    if (bestP < 0) throw new Error('pairViterbiLinearSpace: no traceback path in base case');
    i = bestI; j = bestJ; k = bestP; states.push(k);
  }
  states.reverse();  // s0 … s1
  states.pop();      // drop s1 (recursion is inclusive of s0, exclusive of s1)
  return states;
}

/** D&C recursion over ((i0,j0,s0),(i1,j1,s1)) → states s0 … (excluding s1). */
function viterbiLinSpaceRec(c: ViterbiLinCtx, i0: number, j0: number, s0: number, i1: number, j1: number, s1: number, budget: number): number[] {
  const cells = (i1 - i0 + 1) * (j1 - j0 + 1);
  if (cells <= budget || i1 - i0 <= 1) {
    return viterbiBaseSubrectTraceback(c, i0, j0, s0, i1, j1, s1);
  }
  const cut = (i0 + i1) >> 1;
  const Fr = viterbiForwardStripLastRow(c, i0, j0, s0, cut, j1);
  const Rr = viterbiReverseStripLastRow(c, cut, j0, i1, j1, s1);
  // Optimal crossing cell (cut, j*, s*∈{M,D}) by argmax of forward+backward.
  // I-states move within a row, so the path's cross-row entry into row `cut`
  // is always an M (diagonal) or D (vertical) cell.
  let bestJ = -1, bestS = -1, bestScore = NEG;
  for (let j = j0; j <= j1; j++) {
    const rj = j - j0;
    for (const s of [M, D]) {
      const lf = Fr[rj][s - 1], lr = Rr[rj][s - 1];
      if (lf > NEG && lr > NEG) {
        const score = lf + lr;
        if (score > bestScore) { bestScore = score; bestJ = j; bestS = s; }
      }
    }
  }
  if (bestS < 0) throw new Error('pairViterbiLinearSpace: no crossing at cut row');
  const upper = viterbiLinSpaceRec(c, i0, j0, s0, cut, bestJ, bestS, budget);
  const lower = viterbiLinSpaceRec(c, cut, bestJ, bestS, i1, j1, s1, budget);
  return upper.concat(lower);
}

/** Convert a state path (S, …, E) into the alignment columns of a
 *  {@link ViterbiResult} (0-indexed residues, forward order).  Exported for the
 *  WebGPU dispatcher, which reconstructs the same column list from its path. */
export function statePathToColumns(path: number[]): PairCol[] {
  const cols: PairCol[] = [];
  let ai = 0, bj = 0;
  for (const s of path) {
    if (s === M) { cols.push({ a: ai, b: bj }); ai++; bj++; }
    else if (s === I) { cols.push({ b: bj }); bj++; }
    else if (s === D) { cols.push({ a: ai }); ai++; }
    // S / E contribute no column.
  }
  return cols;
}

export interface PairViterbiLinearSpaceOpts {
  /** Max cells (rows × cols) for a base-case subrect.  Smaller ⇒ less memory,
   *  more recursion overhead.  Default `max(256, 8·(Ly+1))`; `Infinity`
   *  degenerates to a single base case (dense Viterbi). */
  budgetCells?: number;
}

/**
 * Linear-space pairwise Viterbi.  Returns the same most-probable alignment
 * (`columns`) and its `logJoint` as {@link pairViterbi}, in O((Ly+1)·log Lx)
 * working memory.  For generic (tie-free) params the alignment is unique, so
 * `columns` matches {@link pairViterbi} exactly; on exact ties both functions
 * return *an* optimal path with the identical `logJoint`.
 */
export function pairViterbiLinearSpace(
  X: number[], Y: number[], params: PairHMMParams, opts: PairViterbiLinearSpaceOpts = {},
): ViterbiResult {
  const c = makeViterbiLinCtx(X, Y, params);
  const Lx = c.Lx, Ly = c.Ly;
  // Degenerate empty pair: the only path is S → E (no M/I/D cell).
  if (Lx === 0 && Ly === 0) return { columns: [], logJoint: c.logChi[S][E] };
  const budget = opts.budgetCells ?? Math.max(256, 8 * (Ly + 1));

  // logJoint: forward-max to (Lx, Ly), then terminate into E.
  const lastRow = viterbiForwardStripLastRow(c, 0, 0, S, Lx, Ly);
  const end = lastRow[Ly];
  const logJoint = Math.max(
    end[M - 1] + c.logChi[M][E],
    end[I - 1] + c.logChi[I][E],
    end[D - 1] + c.logChi[D][E],
  );

  // Path via Hirschberg recursion; (0,0,S) → (Lx,Ly,E).
  const states = viterbiLinSpaceRec(c, 0, 0, S, Lx, Ly, E, budget);
  // `states` is S … (excluding E); the leading S contributes no column.
  return { columns: statePathToColumns(states), logJoint };
}
