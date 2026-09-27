/**
 * MixFrag indel model — fixed-alignment scoring.
 *
 * MixFrag (LaTeX Appendix `\secref{mixfrag}`, `\cite{LargeHolmes2026tkfdp}`) is
 * TKF92 with the scalar fragment-extension `r` promoted to a per-fragment
 * categorical latent ("fragtype") `f ∈ {1..F}` with weight `w_f` and extension
 * `r_f`.  The joint pair HMM grows from 5 states (`S,M,I,D,E`) to `3F+2`
 * (`S, M_1..M_F, I_1..I_F, D_1..D_F, E`); emissions and the substitution model
 * are fragtype-independent.  At `F=1, w=[1]` it is exactly TKF92.
 *
 * This module provides the indel-SCORING surface (no proposals — MixFrag has no
 * WFST/triad; alignment moves stay TKF92):
 *   - {@link mixfragPairTransLog}      — the `(3F+2)²` log transition matrix
 *     (`\secref{mixfragmatrix}`), built from the TKF91 joint matrix.
 *   - {@link logMixFragPairGapProb}    — the fixed-alignment indel gap score
 *     (`\secref{mixfraggapprob}`): a per-gap-region 2D forward (no `₂F₁` closed
 *     form survives the mixture) composed as an F-vector matrix-chain along the
 *     match anchors.  The MixFrag analogue of `logPairAlignGapProb`.
 *   - {@link mixfragMarginalLengthLogProb} — the phase-type equilibrium length
 *     (`\secref{mixfrageqmlen}`), the per-internal-node degree correction; the
 *     MixFrag analogue of `tkf92MarginalLengthLogProb`.
 *
 * Every piece reduces to its TKF92 counterpart at `F=1` (the basis of the
 * reduce-check tests).
 */

import { Real, Integer, logSumExp, logAddExp, Util } from "../mathutil";
import { TKFProbs, TKF92Params, ComputeTKFProbs, buildTKF91JointMatrixLog } from "../tkf";
import { PairwiseAlignment } from "../pairalign";
import { History } from "../history";
import { parseBranch, GetTreeNodes, degree } from "../tree";
import { LogTargetTerm, LikelihoodFactorOverride, factorOverrideTerm, ChainState, StateSlot, Operator, EffectClass } from "../priors";
import { type Move } from "../moves/move";
import { paramSlideDescriptor, type MoveDescriptor } from "../moves/move-descriptor";
import { sampleDirichlet, logDirichletDensity } from "./gtr";
import { registerKernelCache } from "../cache/cache-registry";

const NINF = -Infinity;

/** MixFrag fragtype mixture (the only parameters beyond TKF91 `λ,μ`). */
export interface MixFragMixture {
  /** Fragtype extension probabilities `r_f ∈ [0,1)`, length `F`. */
  exts: number[];
  /** Fragtype weights `w_f ≥ 0`, `Σ_f w_f = 1`, length `F`. */
  weights: number[];
}

/**
 * Base indices `(S, M0, I0, D0, E)` for the `(3F+2)`-state MixFrag pair HMM,
 * state order `S, M_1..M_F, I_1..I_F, D_1..D_F, E` (`M_f` at `M0+f`, `I_f` at
 * `I0+f`, `D_f` at `D0+f`, `f=0..F-1`).  Matches `mixfrag_pair_index` in the
 * reference (`params.py:127`).  At `F=1`, `(0,1,2,3,4)` — i.e. the SMIDE order.
 */
export function mixfragPairIndex(F: Integer): { S: number; M0: number; I0: number; D0: number; E: number } {
  return { S: 0, M0: 1, I0: 1 + F, D0: 1 + 2 * F, E: 3 * F + 1 };
}

/**
 * Validate a MixFrag mixture: `F ≥ 1`, equal-length `exts`/`weights`, every
 * `r_f ∈ [0,1)`, every `w_f ≥ 0`, `Σ w_f = 1` (to f64 tolerance).  Throws on a
 * malformed mixture (loud, per the project no-silent-fault rule).
 */
export function validateMixFragMixture(m: MixFragMixture): void {
  const F = m.exts.length;
  if (F < 1) throw new Error(`MixFrag: need F≥1 fragtypes, got ${F}`);
  if (m.weights.length !== F) throw new Error(`MixFrag: exts/weights length mismatch (${F} vs ${m.weights.length})`);
  for (let f = 0; f < F; f++) {
    if (!(m.exts[f] >= 0 && m.exts[f] < 1)) throw new Error(`MixFrag: ext r_${f}=${m.exts[f]} not in [0,1)`);
    if (!(m.weights[f] >= 0)) throw new Error(`MixFrag: weight w_${f}=${m.weights[f]} < 0`);
  }
  const sum = m.weights.reduce((a, b) => a + b, 0);
  if (Math.abs(sum - 1) > 1e-9) throw new Error(`MixFrag: weights sum to ${sum}, not 1`);
}

/**
 * Build the `(3F+2)²` MixFrag joint pair HMM **log** transition matrix
 * (`\secref{mixfragmatrix}`) from the TKF91 joint log matrix.
 *
 * Construction rule (`X,Y ∈ {M,I,D}`, fragtypes `f,g`; `τ91` = TKF91 joint):
 *   τ[S,   Y_g] = w_g·τ91[S,Y]                         τ[S,  E] = τ91[S,E]
 *   τ[X_f, Y_g] = (1−r_f)·w_g·τ91[X,Y] + r_f·[X=Y][f=g]
 *   τ[X_f, E  ] = (1−r_f)·τ91[X,E]                      τ[E, ·] = 0
 *
 * At `F=1, w=[1]` this is byte-identical to the TKF92 matrix built by
 * `TKF92JointPairHMM` (the `logAddExp(log r, log(1−r)+logτ91[i][i])` self-loop;
 * raw TKF91 `S` row).  `tempIndel` divides every finite entry by `T_ind`, exactly
 * as `TKF92JointPairHMM` tempers the indel transition matrix.
 *
 * @param probs   TKF probabilities at the branch length (`ComputeTKFProbs(params,t,true)`).
 * @param mixture fragtype `exts`/`weights`.
 * @param tempIndel indel-side temperature `T_ind` (default 1).
 */
export function mixfragPairTransLog(probs: TKFProbs, mixture: MixFragMixture, tempIndel: Real = 1): Real[][] {
  const { exts, weights } = mixture;
  const F = exts.length;
  const { S, M0, I0, D0, E } = mixfragPairIndex(F);
  const n = 3 * F + 2;

  // TKF91 joint log matrix, SMIDE order S=0,M=1,I=2,D=3,E=4.
  const logTKF91 = buildTKF91JointMatrixLog(probs);
  const sS = 0, sM = 1, sI = 2, sD = 3, sE = 4;

  const log_w = weights.map((w) => (w > 0 ? Util.log(w) : NINF));
  const log_1mr = exts.map((r) => Util.log1p(-r));
  const log_r = exts.map((r) => (r === 0 ? NINF : Util.log(r)));

  // Emitting types: (block base index, SMIDE type index).
  const blocks: Array<[number, number]> = [[M0, sM], [I0, sI], [D0, sD]];

  const T: Real[][] = Array.from({ length: n }, () => new Array<Real>(n).fill(NINF));

  // S row (non-emitting: no (1−r) factor, no self-loop — just w_g on the open).
  for (const [db, dty] of blocks) {
    for (let g = 0; g < F; g++) {
      T[S][db + g] = logTKF91[sS][dty] === NINF ? NINF : log_w[g] + logTKF91[sS][dty];
    }
  }
  T[S][E] = logTKF91[sS][sE];

  // Emitting rows M_f, I_f, D_f.
  for (const [sb, sty] of blocks) {
    for (let f = 0; f < F; f++) {
      const src = sb + f;
      for (const [db, dty] of blocks) {
        for (let g = 0; g < F; g++) {
          const off = logTKF91[sty][dty] === NINF ? NINF : log_1mr[f] + log_w[g] + logTKF91[sty][dty];
          // Same state, same fragtype: add the r_f extension self-loop.
          T[src][db + g] = sty === dty && f === g ? logAddExp(log_r[f], off) : off;
        }
      }
      T[src][E] = logTKF91[sty][sE] === NINF ? NINF : log_1mr[f] + logTKF91[sty][sE];
    }
  }
  // E row stays −∞ (absorbing); S column stays −∞ (no transitions into S).

  if (tempIndel !== 1 && tempIndel !== undefined) {
    const invT = 1 / tempIndel;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) if (T[i][j] !== NINF) T[i][j] *= invT;
    }
  }
  return T;
}

/**
 * MixFrag fixed-alignment indel gap probability (`\secref{mixfraggapprob}`) —
 * the MixFrag analogue of `logPairAlignGapProb`.
 *
 * The hypergeometric `₂F₁` of `\secref{gapprob}` has no mixture analogue, so the
 * per-gap-region marginalisation (over indel orderings, fragment boundaries, and
 * fragtype labels) is a 2D forward over the `(n_del × n_ins)` lattice carrying the
 * `2F` indel states.  Consecutive match columns share a fragment whose fragtype
 * couples them, so the boundary fragtype is carried as an `F`-vector along the
 * alignment: `Γ_S (∏_k Γ_k) Γ_E` where `Γ_S` is `1×F`, each interior `Γ_k` is
 * `F×F`, and `Γ_E` is `F×1`.  At `F=1` every factor is a scalar and this equals
 * the TKF92 `logPairAlignGapProb` product (DP vs `₂F₁`) to f64 round-off.
 *
 * Linear-space: each gap region keeps a single rolling lattice row.
 *
 * @param matLog `(3F+2)²` MixFrag log transition matrix from {@link mixfragPairTransLog}.
 * @param pairwise the fixed pairwise alignment (ordered matched pairs).
 * @param lenX ancestor length, `lenY` descendant length.
 */
export function logMixFragPairGapProb(
  matLog: Real[][],
  pairwise: PairwiseAlignment,
  lenX: Integer,
  lenY: Integer,
): Real {
  const n = matLog.length;
  const F = (n - 2) / 3;
  const { S, M0, I0, D0, E } = mixfragPairIndex(F);

  // Indel-state local indexing: s ∈ [0,F) → I_s (matrix I0+s); s ∈ [F,2F) → D_{s−F} (matrix D0+s−F).
  const twoF = 2 * F;
  const localToMat = new Array<number>(twoF);
  for (let s = 0; s < F; s++) localToMat[s] = I0 + s;
  for (let s = 0; s < F; s++) localToMat[F + s] = D0 + s;

  // Transitions among indel states (2F×2F): Tind[s][s'] = τ[localToMat[s]][localToMat[s']].
  const Tind: Real[][] = Array.from({ length: twoF }, (_unused, s) =>
    Array.from({ length: twoF }, (_u2, sp) => matLog[localToMat[s]][localToMat[sp]]),
  );
  // Exit to match dests / end: exitM[s][g] = τ[localToMat[s]][M0+g]; exitE[s] = τ[localToMat[s]][E].
  const exitM: Real[][] = Array.from({ length: twoF }, (_unused, s) =>
    Array.from({ length: F }, (_u2, g) => matLog[localToMat[s]][M0 + g]),
  );
  const exitE: Real[] = Array.from({ length: twoF }, (_unused, s) => matLog[localToMat[s]][E]);

  // Gap-region forward from a single source boundary state `xIdx` over a gap of
  // `i` deletions and `j` insertions.  Returns G_{X,M_g}(i,j) for g=0..F-1 (toM)
  // and G_{X,E}(i,j) (toE).  i=j=0 is the direct transition τ[X,·].
  const gapForward = (xIdx: number, i: Integer, j: Integer): { toM: Float64Array; toE: Real } => {
    if (i === 0 && j === 0) {
      const toM = new Float64Array(F);
      for (let g = 0; g < F; g++) toM[g] = matLog[xIdx][M0 + g];
      return { toM, toE: matLog[xIdx][E] };
    }
    // Entry vectors from X: τ[X, I_g] / τ[X, D_g].
    const entryI = new Float64Array(F);
    const entryD = new Float64Array(F);
    for (let g = 0; g < F; g++) {
      entryI[g] = matLog[xIdx][I0 + g];
      entryD[g] = matLog[xIdx][D0 + g];
    }
    // W(a,b) ∈ R^{2F}, rolling over a.  prevRow holds W(a−1,·); curRow W(a,·).
    let prevRow: Float64Array[] = Array.from({ length: j + 1 }, () => new Float64Array(twoF).fill(NINF));
    for (let a = 0; a <= i; a++) {
      const curRow: Float64Array[] = new Array<Float64Array>(j + 1);
      for (let b = 0; b <= j; b++) {
        const cell = new Float64Array(twoF).fill(NINF);
        if (a === 0 && b === 0) { curRow[b] = cell; continue; } // W(0,0)=0 (no indel consumed)
        // Insert states I_g: base = τ[X,I_g] iff first step is an insert; else from W(a,b−1).
        if (b >= 1) {
          const left = curRow[b - 1];
          for (let g = 0; g < F; g++) {
            let acc = a === 0 && b === 1 ? entryI[g] : NINF;
            for (let s = 0; s < twoF; s++) acc = logAddExp(acc, left[s] + Tind[s][g]);
            cell[g] = acc;
          }
        }
        // Delete states D_g (local F+g): base = τ[X,D_g] iff first step is a delete; else from W(a−1,b).
        if (a >= 1) {
          const up = prevRow[b];
          for (let g = 0; g < F; g++) {
            let acc = a === 1 && b === 0 ? entryD[g] : NINF;
            for (let s = 0; s < twoF; s++) acc = logAddExp(acc, up[s] + Tind[s][F + g]);
            cell[F + g] = acc;
          }
        }
        curRow[b] = cell;
      }
      prevRow = curRow;
    }
    const Wij = prevRow[j]; // W(i,j)
    const toM = new Float64Array(F);
    for (let g = 0; g < F; g++) {
      let acc = NINF;
      for (let s = 0; s < twoF; s++) acc = logAddExp(acc, Wij[s] + exitM[s][g]);
      toM[g] = acc;
    }
    let toE = NINF;
    for (let s = 0; s < twoF; s++) toE = logAddExp(toE, Wij[s] + exitE[s]);
    return { toM, toE };
  };

  // Walk the alignment, carrying the boundary fragtype as a log F-vector `phi`.
  let prevX = -1, prevY = -1;
  let phi: Float64Array | null = null;
  for (const [x, y] of pairwise.getPairs()) {
    const i = x - (prevX + 1);
    const j = y - (prevY + 1);
    if (phi === null) {
      // Γ_S: source S → M_g.
      phi = gapForward(S, i, j).toM;
    } else {
      // Γ_k: φ'_g = logΣ_f φ_f · G_{M_f,M_g}(i,j).
      const next = new Float64Array(F).fill(NINF);
      for (let f = 0; f < F; f++) {
        if (phi[f] === NINF) continue;
        const gM = gapForward(M0 + f, i, j).toM;
        for (let g = 0; g < F; g++) next[g] = logAddExp(next[g], phi[f] + gM[g]);
      }
      phi = next;
    }
    prevX = x;
    prevY = y;
  }

  const fi = lenX - (prevX + 1);
  const fj = lenY - (prevY + 1);
  if (phi === null) {
    // K=0: no matched columns — a single gap S→E.
    return gapForward(S, fi, fj).toE;
  }
  // Γ_E: result = logΣ_f φ_f · G_{M_f,E}(fi,fj).
  let result = NINF;
  for (let f = 0; f < F; f++) {
    if (phi[f] === NINF) continue;
    result = logAddExp(result, phi[f] + gapForward(M0 + f, fi, fj).toE);
  }
  return result;
}

/**
 * MixFrag equilibrium / per-node marginal length log-probability
 * (`\secref{mixfrageqmlen}`) — the MixFrag analogue of
 * `tkf92MarginalLengthLogProb` (the degree-correction term).
 *
 *   P(0) = 1−κ,   P(k) = κ · wᵀ S^{k−1} c   (k>0),   κ = λ/μ,
 *   S_{fg} = (1−r_f) w_g κ + r_f[f=g],   c_f = (1−r_f)(1−κ).
 *
 * At `F=1` this is `κ ν^{k−1}(1−ν)` with `ν = r + (1−r)κ`, i.e.
 * `tkf92RootLengthLogProb`.  Degenerate `(κ ∉ (0,1))` returns −∞ (a clean
 * zero-density reject), matching the TKF92 term.  `tempIndel` divides the final
 * log-probability by `T_ind`, as `tkf92RootLengthLogProb` does.
 */
export function mixfragMarginalLengthLogProb(
  L: Integer,
  lambda: Real,
  mu: Real,
  mixture: MixFragMixture,
  tempIndel: Real = 1,
): Real {
  const { exts, weights } = mixture;
  const F = exts.length;
  const kappa = mu > 0 ? lambda / mu : 2; // μ=0 ⇒ degenerate sentinel κ≥1 (rejected below)
  if (!(kappa > 0 && kappa < 1)) return NINF;

  let logP: Real;
  if (L === 0) {
    logP = Util.log1p(-kappa); // 1−κ
  } else {
    const logKappa = Util.log(kappa);
    const log1mKappa = Util.log1p(-kappa);
    const log_w = weights.map((w) => (w > 0 ? Util.log(w) : NINF));
    const log_1mr = exts.map((r) => Util.log1p(-r));
    const log_r = exts.map((r) => (r === 0 ? NINF : Util.log(r)));
    // logS[f][g] = log( (1−r_f) w_g κ + r_f[f=g] ).
    const logS: Real[][] = Array.from({ length: F }, (_unused, f) =>
      Array.from({ length: F }, (_u2, g) => {
        const off = log_1mr[f] + log_w[g] + logKappa;
        return f === g ? logAddExp(log_r[f], off) : off;
      }),
    );
    const logc = exts.map((r) => Util.log1p(-r) + log1mKappa); // (1−r_f)(1−κ)

    // φ = w; apply S^{L−1}; then dot with c; ×κ out front (all in log space).
    let phi = log_w.slice();
    for (let step = 1; step < L; step++) {
      const next = new Array<Real>(F).fill(NINF);
      for (let g = 0; g < F; g++) {
        const terms = new Array<Real>(F);
        for (let f = 0; f < F; f++) terms[f] = phi[f] + logS[f][g];
        next[g] = logSumExp(terms);
      }
      phi = next;
    }
    const dotTerms = new Array<Real>(F);
    for (let f = 0; f < F; f++) dotTerms[f] = phi[f] + logc[f];
    logP = logKappa + logSumExp(dotTerms);
  }
  return tempIndel === 1 || tempIndel === undefined ? logP : logP / tempIndel;
}

// ============================================================================
// Plugin term — MixFrag as the indel target factor ('indel-pairhmm' override).
// ============================================================================

/**
 * Trained F=2 fragtype mixture (Pfam, LG substitution; orientation doc §5).
 * A short-fragment class (`r≈0.41`, mean length ≈1.7) and a long-fragment class
 * (`r≈0.86`, mean length ≈7.2).  These are dimensionless and transfer regardless
 * of the time unit / substitution model; the safe-v1 term keeps the chain's own
 * `λ,μ` (which are unit-dependent) and adopts only this mixture.
 */
export const MIXFRAG_F2_PFAM: MixFragMixture = {
  exts: [0.4139631, 0.8603085],
  weights: [0.7008607, 0.2991393],
};

/** Options for {@link mixfragIndelTarget}.  Plain data (structured-clone-safe)
 *  so it can cross the replica worker boundary via the term codec. */
export interface MixfragIndelOpts {
  /** The fragtype mixture `{exts, weights}` (defaults to {@link MIXFRAG_F2_PFAM}). */
  mixture?: MixFragMixture;
}

// ============================================================================
// Per-branch result cache (MixFrag-only).
//
// The MixFrag indel factor recomputes ALL branches every likelihood eval, but a
// single MCMC move changes only a few branches' `(t, alignment)` — and rejected
// moves REVERT, so a state recurs.  A persistent memo keyed by
// `(indel-params, t, gap-signature)` therefore turns the per-eval cost from "all
// B branches" into "the few branches the move actually changed" (+ reverts).
//
// The per-branch gap score is a pure function of `(λ, μ, {r_f,w_f}, t,
// gap-block structure of the alignment)` — the alignment enters ONLY through the
// ordered gap sizes the matrix-chain walks (`mixfragGapSig`) — so the cache is
// bit-identical to recompute (a complete key, no temperature: the override
// returns the UNTEMPERED score and the framework tempers the SUM outside, so a
// cached value is rung-independent).  Two-level `paramsKey → innerKey`, mirroring
// `branchExpCache`.  Disable with `EVOLMOVES_DISABLE_MIXFRAG_CACHE=1`.
// ============================================================================

const mixfragScoreCache = new Map<string, Map<string, number>>();   // paramsKey → "t|gapSig" → log gap prob
const mixfragMatrixCache = new Map<string, Map<number, Real[][]>>(); // paramsKey → t → log transition matrix
const mixfragMarginalCache = new Map<string, Map<number, number>>(); // paramsKey → L → log marginal length
/** Generational bound: continuous branch-length moves create unbounded distinct
 *  `t`/`gapSig`, so clear an inner map when it grows past this (one expensive
 *  full-tree recompute, then back to cheap).  High enough that clears are rare
 *  relative to the per-iteration unchanged-branch reuse. */
const MIXFRAG_CACHE_CAP = 200_000;

/** Clear all MixFrag per-branch caches (tests / benchmarking). */
export function clearMixfragCache(): void {
  mixfragScoreCache.clear();
  mixfragMatrixCache.clear();
  mixfragMarginalCache.clear();
}

// Register with the central cache registry (flush + trace + no-hidden-global guard).  The three
// paramsKey-keyed maps share one handle; `size` sums the outer (paramsKey) counts.
registerKernelCache({
  name: 'mixfrag.byParamsKey',
  reset: clearMixfragCache,
  size: () => mixfragScoreCache.size + mixfragMatrixCache.size + mixfragMarginalCache.size,
});

function mixfragParamsKey(lambda: number, mu: number, mixture: MixFragMixture): string {
  // JS number.toString() is shortest-round-trippable ⇒ distinct doubles ⇒ distinct keys.
  return `${lambda}|${mu}|${mixture.exts.join(',')}|${mixture.weights.join(',')}`;
}

/** Ordered gap signature: exactly the `(gapX,gapY)` sequence `logMixFragPairGapProb`
 *  walks (per anchor, then the final gap), which fully determines the score given
 *  the transition matrix.  `O(K)` over matched columns. */
function mixfragGapSig(pairwise: PairwiseAlignment, lenX: Integer, lenY: Integer): string {
  let prevX = -1, prevY = -1;
  const parts: string[] = [];
  for (const [x, y] of pairwise.getPairs()) {
    parts.push(`${x - (prevX + 1)},${y - (prevY + 1)}`);
    prevX = x; prevY = y;
  }
  parts.push(`F${lenX - (prevX + 1)},${lenY - (prevY + 1)}`);
  return parts.join(';');
}

/** Cached MixFrag transition matrix for `(params, t)` (alignment-independent). */
function mixfragMatrixCached(p: TKF92Params, paramsKey: string, mixture: MixFragMixture, t: number): Real[][] {
  let mats = mixfragMatrixCache.get(paramsKey);
  if (mats === undefined) { mats = new Map(); mixfragMatrixCache.set(paramsKey, mats); }
  let mat = mats.get(t);
  if (mat === undefined) {
    mat = mixfragPairTransLog(ComputeTKFProbs(p, t, true), mixture, 1);
    if (mats.size >= MIXFRAG_CACHE_CAP) mats.clear();
    mats.set(t, mat);
  }
  return mat;
}

/** Cached per-branch MixFrag gap score; bit-identical to the direct computation. */
function mixfragBranchScoreCached(
  p: TKF92Params, paramsKey: string, mixture: MixFragMixture,
  t: number, alignment: PairwiseAlignment, lenX: Integer, lenY: Integer,
): number {
  const innerKey = `${t}|${mixfragGapSig(alignment, lenX, lenY)}`;
  let scores = mixfragScoreCache.get(paramsKey);
  if (scores === undefined) { scores = new Map(); mixfragScoreCache.set(paramsKey, scores); }
  const hit = scores.get(innerKey);
  if (hit !== undefined) return hit;
  const score = logMixFragPairGapProb(mixfragMatrixCached(p, paramsKey, mixture, t), alignment, lenX, lenY);
  if (scores.size >= MIXFRAG_CACHE_CAP) scores.clear();
  scores.set(innerKey, score);
  return score;
}

/** Cached MixFrag marginal-length term for the degree correction. */
function mixfragMarginalCached(paramsKey: string, lambda: number, mu: number, mixture: MixFragMixture, L: Integer): number {
  let inner = mixfragMarginalCache.get(paramsKey);
  if (inner === undefined) { inner = new Map(); mixfragMarginalCache.set(paramsKey, inner); }
  const hit = inner.get(L);
  if (hit !== undefined) return hit;
  const v = mixfragMarginalLengthLogProb(L, lambda, mu, mixture, 1);
  if (inner.size >= MIXFRAG_CACHE_CAP) inner.clear();
  inner.set(L, v);
  return v;
}

/**
 * Build the MixFrag indel-scoring term (LaTeX `\secref{mixfrag}`): a
 * `LogTargetTerm` that overrides the `'indel-pairhmm'` likelihood factor with the
 * MixFrag indel score, leaving the substitution factor and all proposals as
 * TKF92 (valid M-H; MixFrag has no triad).  v1 holds the mixture fixed (no
 * sampled state, no operators); the chain's own `λ,μ` are used per branch.
 *
 * The override returns the UNTEMPERED indel log-likelihood (the framework applies
 * `1/T_indel` outside), so the per-branch matrix and the marginal-length term are
 * built untempered here (`tempIndel = 1`):
 *   Σ_branches logMixFragPairGapProb − Σ_internal (deg−1)·mixfragMarginalLengthLogProb.
 *
 * ⚠ TEMPERING DIVERGENCE (intentional; do NOT unify): because the framework
 * tempers this RESULT-LEVEL (`(1/T_indel)·logP`, the power posterior
 * `P_indel^{1/T}`), MixFrag's hot replica rungs have a different SHAPE from base
 * TKF92's (which tempers the pair-HMM per transition).  They are IDENTICAL at T=1
 * (the target).  Result-level is the standard power posterior and is what the MC³
 * swap criterion assumes, so this is the swap-consistent choice — see the
 * `mcmc.ts` indel-override branch, CLAUDE.md "Conventions", and
 * `memory/mixfrag-indel-scoring.md`.  (Do not pass a non-1 `tempIndel` to the
 * matrix here — that would double-temper.)
 */
/** The MixFrag indel log-factor for a given mixture — shared by the fixed-mixture
 *  ({@link mixfragIndelTarget}) and the mixture-SAMPLING ({@link mixfragSamplingTarget})
 *  terms.  Per-branch gap score (memoised by `(params, t, gap-signature)`; the matrix
 *  is built untempered, `T_indel` applied to the SUM outside) plus the per-internal-node
 *  degree correction (untempered marginal length, memoised by `L`).  Returns the
 *  UNTEMPERED sum.  Most branches are unchanged move-to-move ⇒ cache hits. */
function mixfragIndelScore(history: History, params: TKF92Params, mixture: MixFragMixture): Real {
  const { lambda, mu } = params.indel;
  const paramsKey = mixfragParamsKey(lambda, mu, mixture);
  let logIndel = 0;
  // CANONICAL ascending-BranchKey order (ledger reproducibility): the per-branch indel score sum is
  // order-dependent in f64, so iterate a content-derived order, NOT the `pairwise` Map insertion order.
  for (const branch of [...history.pairwise.keys()].sort((a, b) => a - b)) {
    const [m, n] = parseBranch(branch);
    const alignment = history.pairwise.get(m, n)!;
    const t = history.branchLength.get(branch)!;
    logIndel += mixfragBranchScoreCached(
      params, paramsKey, mixture, t, alignment, history.seqLen.get(m)!, history.seqLen.get(n)!,
    );
  }
  for (const node of GetTreeNodes(history.tree)) {
    const deg = degree(node, history.tree);
    if (deg <= 1) continue;
    logIndel -= (deg - 1) * mixfragMarginalCached(paramsKey, lambda, mu, mixture, history.seqLen.get(node)!);
  }
  return logIndel;
}

export function mixfragIndelTarget(opts: MixfragIndelOpts = {}): LogTargetTerm {
  const mixture = opts.mixture ?? MIXFRAG_F2_PFAM;
  validateMixFragMixture(mixture);

  const indelOverride: LikelihoodFactorOverride = async (history, params) =>
    mixfragIndelScore(history, params as TKF92Params, mixture);

  // A pure-scoring term (fixed mixture ⇒ no own sampled state): the blessed
  // factor-override convenience (R1).  The scalar fragment-extension `r` is inert
  // under MixFrag (the mixture replaces it), so disable its resampling move if
  // `--sample-indel` is on (no-op when indelRatesPrior isn't loaded).
  return factorOverrideTerm({
    name: 'mixfrag-indel',
    overrides: new Map<string, LikelihoodFactorOverride>([['indel-pairhmm', indelOverride]]),
    moveWeightOverrides: new Map<string, number>([['indelRSlide', 0]]),
  });
}

// ----------------------------------------------------------------------------
// MixFrag v2 — sampling the fragtype mixture (LaTeX \secref{mixfragsample}).
//
// The mixture {(r_f, w_f)} becomes chain STATE in ONE slot,
// `mixfrag.mixture` = [r_1..r_F, w_1..w_F] (length 2F), with priors r_f ~ U(0,1)
// and w ~ Dir(α0) (α0=1 ⇒ uniform).  Two scalar Metropolis slides keep every
// parameter in its domain by construction (no support rejections); the override
// reads the CURRENT mixture from `boundExtra` (#157, threaded by the runner per
// evaluation), so the proposed mixture drives the indel factor.  Each operator's
// `logHR` is the listed proposal Jacobian only; the runner adds the target ratio
// (this term's `logProb` delta + the likelihood delta).
// ----------------------------------------------------------------------------

/** The MixFrag fragtype-mixture parameter slot ([r_1..r_F, w_1..w_F], length 2F).
 *  F2.8: this is the GLOBAL (shareable) parameter slot — under `--families` it is
 *  marked `scope:'global'` so the mixture is pooled across families. */
export const MIXFRAG_SLOT = 'mixfrag.mixture';
const slotToMixture = (v: Real[]): MixFragMixture => {
  const F = v.length / 2;
  return { exts: v.slice(0, F), weights: v.slice(F) };
};
const mixtureToSlot = (m: MixFragMixture): Real[] => [...m.exts, ...m.weights];

const mfLogit = (x: Real): Real => Util.log(x / (1 - x));
const mfExpit = (y: Real): Real => 1 / (1 + Util.exp(-y));
const mfClampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));
/** Standard-normal variate (Box-Muller), as in ts/substmodels/{gamma,indel-rates}.ts. */
function mfNormal(rng: () => number): Real {
  const u1 = Math.max(1e-300, rng());
  return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * rng());
}

/** Extension move (\secref{mixfragsample}): pick a fragtype f, logit-slide r_f,
 *  holding the other extensions and all weights fixed.  Jacobian
 *  r_f'(1−r_f') / [r_f(1−r_f)].  Adaptive σ toward the 0.44 scalar-slide target. */
class MixfragExtSlideOperator implements Move {
  readonly name = 'mixfragExtSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = paramSlideDescriptor({
    name: this.name, cliFlag: '--weight-mixfrag-ext', weightKey: 'weightMixfragExt', label: 'MixFrag extension r_f',
    summary: "Pick a fragtype f and logit-slide its extension r_f (Metropolis), holding the other exts + all weights fixed.",
    owner: 'sampleMixfrag',
  });
  constructor(private readonly F: number, readonly weight: Real, private sigma: Real) {}
  /** Explicit adaptation state (the slide width `sigma`) — checkpoint-serializable so it
   *  cannot silently escape a resume.  This is the whole point of the Move contract. */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get(MIXFRAG_SLOT);
    if (!slot) throw new Error(`mixfragSamplingTarget: '${MIXFRAG_SLOT}' slot not in state.extra`);
    const v = (slot.value as Real[]).slice();
    const f = Math.min(this.F - 1, Math.floor(rng() * this.F));
    const r = v[f];
    const rN = mfExpit(mfLogit(r) + this.sigma * mfNormal(rng));
    v[f] = rN;
    const extra = new Map(state.extra);
    extra.set(MIXFRAG_SLOT, { kind: 'RealArray', value: v });
    const logHR = Util.log((rN * (1 - rN)) / (r * (1 - r)));
    return { proposed: { history: state.history, extra }, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = mfClampSigma(this.sigma * Util.exp(a.acceptanceRate - 0.44)); }
}

/** Weight move (\secref{mixfragsample}): pick i≠j, hold the total s=w_i+w_j and the
 *  other weights fixed, and slide the logit of the conditional proportion p=w_i/s;
 *  w_i'=s·p', w_j'=s·(1−p').  Jacobian p'(1−p') / [p(1−p)]; stays on the simplex by
 *  construction.  At F=2 this is the single w_1↔w_2 slide. */
class MixfragWeightSlideOperator implements Move {
  readonly name = 'mixfragWeightSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = paramSlideDescriptor({
    name: this.name, cliFlag: '--weight-mixfrag-weight', weightKey: 'weightMixfragWeight', label: 'MixFrag weight w_f',
    summary: "Pick i≠j, hold the total w_i+w_j and slide the logit of the conditional proportion (Metropolis), staying on the weight simplex.",
    owner: 'sampleMixfrag',
  });
  constructor(private readonly F: number, readonly weight: Real, private sigma: Real) {}
  /** Explicit adaptation state (the slide width `sigma`) — checkpoint-serializable so it
   *  cannot silently escape a resume.  This is the whole point of the Move contract. */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
    const slot = state.extra.get(MIXFRAG_SLOT);
    if (!slot) throw new Error(`mixfragSamplingTarget: '${MIXFRAG_SLOT}' slot not in state.extra`);
    const v = (slot.value as Real[]).slice();
    const F = this.F;
    const i = Math.min(F - 1, Math.floor(rng() * F));
    let j = Math.min(F - 2, Math.floor(rng() * (F - 1)));
    if (j >= i) j++;
    const wi = v[F + i], wj = v[F + j], s = wi + wj;
    const p = wi / s;
    const pN = mfExpit(mfLogit(p) + this.sigma * mfNormal(rng));
    v[F + i] = s * pN;
    v[F + j] = s * (1 - pN);
    const extra = new Map(state.extra);
    extra.set(MIXFRAG_SLOT, { kind: 'RealArray', value: v });
    const logHR = Util.log((pN * (1 - pN)) / (p * (1 - p)));
    return { proposed: { history: state.history, extra }, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = mfClampSigma(this.sigma * Util.exp(a.acceptanceRate - 0.44)); }
}

/** Options for {@link mixfragSamplingTarget}.  Plain data (structured-clone-safe). */
export interface MixfragSampleOpts {
  /** Starting mixture (default {@link MIXFRAG_F2_PFAM}); F is read from it. */
  mixture?: MixFragMixture;
  /** Symmetric Dirichlet concentration α0 of the weight prior (default 1 = uniform). */
  weightConc?: Real;
  /** Initial slide widths (adapted during burn-in).  Default 0.3 each. */
  extSigma?: Real; weightSigma?: Real;
  /** Per-operator selection weights (default 1; 0 omits the operator). */
  extWeight?: Real; weightWeight?: Real;
  /** SBC: draw the initial mixture from the prior (r~U(0,1), w~Dir(α0)) instead of
   *  `mixture`.  On a real chain leave false to start at the configured mixture. */
  sampleInitialFromPrior?: boolean;
}

/**
 * MixFrag indel target WITH the fragtype mixture resampled (\secref{mixfragsample}).
 * Owns the `mixfrag.mixture` slot (priors r_f~U(0,1), w~Dir(α0)) and the two slide
 * operators, and overrides the `'indel-pairhmm'` factor to read the CURRENT mixture
 * from the slot.  Like {@link mixfragIndelTarget} it keeps the chain's own λ,μ and
 * leaves proposals TKF92; the difference is the mixture is sampled, not fixed.  The
 * scalar fragment-extension `r` of the base TKF92 indel is inert under MixFrag, so
 * the indel-r resampling move is disabled if `--sample-indel` is also on.
 */
export function mixfragSamplingTarget(opts: MixfragSampleOpts = {}): LogTargetTerm {
  const initialMixture = opts.mixture ?? MIXFRAG_F2_PFAM;
  validateMixFragMixture(initialMixture);
  const F = initialMixture.exts.length;
  const alpha0 = opts.weightConc ?? 1;
  const priorAlpha = new Array(F).fill(alpha0);

  const indelOverride: LikelihoodFactorOverride = async (history, params, extra) => {
    const slot = extra.get(MIXFRAG_SLOT);
    const m = slot ? slotToMixture(slot.value as Real[]) : initialMixture;
    return mixfragIndelScore(history, params as TKF92Params, m);
  };

  const ops: Operator[] = [new MixfragExtSlideOperator(F, opts.extWeight ?? 1, opts.extSigma ?? 0.3)];
  if (F >= 2) ops.push(new MixfragWeightSlideOperator(F, opts.weightWeight ?? 1, opts.weightSigma ?? 0.3));

  return {
    name: 'mixfragSamplingTarget',
    stateSchema: [{ slotName: MIXFRAG_SLOT, kind: 'RealArray' }],
    requiredConstraints: {},
    likelihoodFactorOverrides: new Map<string, LikelihoodFactorOverride>([['indel-pairhmm', indelOverride]]),
    moveWeightOverrides: new Map<string, number>([['indelRSlide', 0]]),
    sampleInitial: (rng: () => number) => {
      let mix: MixFragMixture;
      if (opts.sampleInitialFromPrior) {
        const exts = Array.from({ length: F }, () => rng());     // r_f ~ U(0,1)
        const weights = sampleDirichlet(priorAlpha, rng);         // w ~ Dir(α0)
        mix = { exts, weights };
      } else {
        mix = initialMixture;
      }
      const m = new Map<string, StateSlot>();
      m.set(MIXFRAG_SLOT, { kind: 'RealArray', value: mixtureToSlot(mix) });
      return m;
    },
    logProb: (state: ChainState): Real => {
      const slot = state.extra.get(MIXFRAG_SLOT);
      if (!slot) return 0;
      const m = slotToMixture(slot.value as Real[]);
      for (const r of m.exts) if (!(r > 0 && r < 1)) return NINF;          // r_f ~ U(0,1) support
      for (const w of m.weights) if (!(w > 0)) return NINF;
      return logDirichletDensity(m.weights, priorAlpha);                    // w ~ Dir(α0)
    },
    operators: ops.filter((op) => (op.weight ?? 0) > 0),
  };
}
