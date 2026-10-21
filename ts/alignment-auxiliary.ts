/**
 * Alignment-auxiliary factor `q(a | x, y)` — a NORMALIZED conditional over the
 * pairwise alignment `a` of two EXPLICIT sequences `x` (ancestor) and `y`
 * (descendant).
 *
 * Purpose.  A sequence-only target (e.g. a future neural seq2seq model that
 * scores `P(node residues, tree)` directly) can carry an explicit pairwise
 * alignment as a NUISANCE variable without biasing the sequence marginal,
 * PROVIDED the alignment is introduced through a properly normalized conditional
 * `q(a | x, y)` (Σ_a q(a | x, y) = 1).  Then `P(seqs) · q(a | seqs)` is a joint
 * over `(seqs, a)` whose `a`-marginal collapses back to `P(seqs)` exactly — the
 * alignment rides along but never tilts the sequence posterior.
 *
 * Two modes:
 *
 *  1. **uniform-matches** (O(1)).  A combinatorial reference measure that is
 *     uniform over alignments with a given number of match cells, then uniform
 *     over the count:
 *       log q = −log(min(Lx,Ly)+1) − logBinom(Lx, m) − logBinom(Ly, m)
 *     where `m` = number of match cells in `a`.  There are exactly
 *     C(Lx,m)·C(Ly,m) monotone match sets of size `m` (choose which ancestor and
 *     which descendant positions are matched; the monotone pairing is then
 *     forced), and `m` ranges over `0..min(Lx,Ly)`, so this normalizes to 1 by
 *     construction.  Substitution-agnostic; depends on the alignment only
 *     through `m` and on the sequences only through their lengths.
 *
 *  2. **tkf92-conditional** (O(Lx·Ly)).  The model-based conditional
 *       log q = logPairAlignProb(a, x, y, t) − logForward(x, y, t)
 *     i.e. the joint TKF92 pair-HMM probability of the explicit alignment minus
 *     the pair-HMM Forward normalizer `P(x, y | TKF92, t)` (the O(L²) sum over
 *     all alignments).  This is `P(a | x, y, TKF92, t)` exactly, so it is
 *     normalized over alignments.  With `substitutionNeutral`, the SAME flat /
 *     equilibrium emission convention is used in BOTH the numerator and the
 *     Forward denominator, so it stays normalized while reflecting gap structure
 *     only (not substitution preferences).
 *
 * Both modes are exposed as plain helpers AND, for the tkf92 mode, as a reusable
 * {@link LikelihoodFactorOverride} ({@link tkf92AlignmentAuxiliaryOverride}) so a
 * plugin can register `q(a | x, y)` as its alignment factor.  The per-branch
 * Forward normalizer is cached, keyed on `(x_seq, y_seq, t)` (a
 * {@link BoundedPairLikelihoodCache}) — an alignment-only move is a cache HIT;
 * an ancestral-seq or branch-length change is a MISS.
 */

import { Real , Util } from './mathutil';
import { lgamma } from './substmodels/block-gibbs';
import { PairwiseAlignment } from './pairalign';
import { Sequence } from './sequence';
import { History } from './history';
import { parseBranch } from './tree';
import { StateSlot } from './priors';
import { logPairAlignProb } from './hmm';
import { smideProbspaceLogForward } from './smide-probspace';
import { FullEnvelope } from './envelope';
import { TKF92Params, TKF92JointPairHMM } from './tkf';
import type { LogProfile } from './felsenstein';
import { buildObservationMap } from './felsenstein';
import { BoundedPairLikelihoodCache } from './cluster/pair-marginal';

// ---------------------------------------------------------------------------
// Mode 1 — uniform-matches (combinatorial reference, O(1))
// ---------------------------------------------------------------------------

/** log of the binomial coefficient C(n,k), via lgamma.  Returns −∞ for k<0 or
 *  k>n (an impossible match count), so an out-of-range alignment scores 0. */
export function logBinom(n: number, k: number): Real {
  if (k < 0 || k > n || n < 0) return -Infinity;
  // lgamma(n+1) − lgamma(k+1) − lgamma(n−k+1)
  return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);
}

/**
 * `log q(a | x, y)` under the **uniform-matches** reference measure.  Depends on
 * the alignment only through `m` (its number of match cells) and on the
 * sequences only through their lengths `Lx`, `Ly`:
 *
 *   log q = −log(min(Lx,Ly)+1) − logBinom(Lx, m) − logBinom(Ly, m).
 *
 * Normalizes to 1 over all monotone match sets (proof: `Σ_{m=0}^{min(Lx,Ly)}`
 * `C(Lx,m)·C(Ly,m)` alignments at count `m`, each weighted by the reciprocal of
 * that and by `1/(min+1)`).
 */
export function logUniformMatchesAux(Lx: number, Ly: number, m: number): Real {
  const minL = Math.min(Lx, Ly);
  if (m < 0 || m > minL) return -Infinity;
  return -Util.log(minL + 1) - logBinom(Lx, m) - logBinom(Ly, m);
}

/** Convenience wrapper of {@link logUniformMatchesAux} that reads `m`, `Lx`,
 *  `Ly` from a {@link PairwiseAlignment} (a monotone match set). */
export function logUniformMatchesAuxForAlignment(
  a: PairwiseAlignment, Lx: number, Ly: number,
): Real {
  return logUniformMatchesAux(Lx, Ly, a.size());
}

// ---------------------------------------------------------------------------
// Delta (multi-one-hot) log-profiles for explicit residues
// ---------------------------------------------------------------------------

/**
 * Build the multi-one-hot {@link LogProfile} of an EXPLICIT residue sequence
 * under `params.sub`.  Each observed residue lights up every augmented symbol
 * that observes it (the K rate-category copies for a site-class mixture; a
 * single class ⇒ a plain one-hot).  Mirrors the leaf encoding in
 * `computeFelsensteinMatrix` / `logHistoryRootPSWM`, so a Forward over these
 * delta profiles is the explicit-residue joint pair-HMM probability.
 */
export function deltaLogProfile(seq: Sequence, params: TKF92Params): LogProfile {
  const alphabetSize = params.sub.getSize();
  const inverted = buildObservationMap(params.sub.getAlphabetMapping());
  return seq.map((symIdx) => {
    const row = new Array<Real>(alphabetSize).fill(-Infinity);
    for (const aug of inverted.get(symIdx) ?? [symIdx]) row[aug] = 0; // log 1
    return row;
  });
}

/**
 * A `substitutionNeutral` delta profile: the residue is replaced by a FLAT
 * (log 0 over every within-class augmented symbol) profile, so the match
 * emission carries no substitution preference.  Insert/delete already emit `π`;
 * to keep the conditional normalized the SAME flat profile must be used for both
 * sequences in BOTH the numerator and the Forward denominator (which this is —
 * the caller passes `substitutionNeutral` through to both). */
export function flatLogProfile(len: number, params: TKF92Params): LogProfile {
  const alphabetSize = params.sub.getSize();
  // Every augmented symbol "present": the alignment conditional then reflects
  // only the indel transition structure, not which residue substitutes for
  // which.  (Both numerator and denominator share this, so Σ_a q = 1.)
  const row = new Array<Real>(alphabetSize).fill(0);
  return Array.from({ length: len }, () => row.slice());
}

// ---------------------------------------------------------------------------
// Per-branch Forward cache (keyed on (x_seq, y_seq, t))
// ---------------------------------------------------------------------------

/** Stable key for the per-branch Forward over two EXPLICIT residue sequences at
 *  branch length `t`.  Packs the residue sequences + the (substitution-neutral?)
 *  emission flavour + the length; the sub-model identity is namespaced by the
 *  enclosing cache, which is rebuilt whenever `params.sub` changes. */
function forwardCacheKey(x: Sequence, y: Sequence, t: Real, neutral: boolean): string {
  return `${neutral ? 'n' : 's'}|${t}|${x.join(',')}|${y.join(',')}`;
}

/**
 * The TKF92 pairwise pair-HMM Forward `logForward(x, y, t)` over two EXPLICIT
 * residue sequences = `log P(x, y | TKF92, t)` (the O(L²) sum over alignments).
 * Uses the joint pair HMM emissions: match = `π(parent)·exp(Qt)`, ins/del = `π`.
 * With `substitutionNeutral`, flat profiles replace the residues so the match
 * emission carries no substitution weight (ins/del still emit `π`); pair this
 * with the SAME flavour in the numerator to keep the conditional normalized.
 */
export function tkf92PairForward(
  x: Sequence, y: Sequence, t: Real, params: TKF92Params,
  substitutionNeutral = false,
): Real {
  const hmm = new TKF92JointPairHMM(params, t, false);
  const px = substitutionNeutral ? flatLogProfile(x.length, params) : deltaLogProfile(x, params);
  const py = substitutionNeutral ? flatLogProfile(y.length, params) : deltaLogProfile(y, params);
  const env = FullEnvelope(x.length, y.length, hmm.getNumStates());
  // Rescaled probability-space full-matrix Forward (log→prob consolidation, Window 3 coordinated
  // set).  Value-consistent with the log SmideForwardMatrix.getLogForward() to ~1e-12.  This single
  // per-branch Forward backs BOTH the summed-out target B (tkf92SummedOutParts → this cache) AND the
  // tkf92-conditional Service A (logTkf92AlignmentAux denominator), so the acceptance identity
  // `summedOut_B + A_total == base_explicit` keeps its exact cancellation (the same Forward appears
  // with + and −), and the `Σ_a q(a|x,y) == 1` normalizer stays ≤1e-12 (probspace ≈ true forward to
  // ~1e-13).  RESULT-ONLY marginal — no traceback pairing — so DB-safe by the parity argument.
  return smideProbspaceLogForward(hmm, px, py, env);
}

/**
 * A per-`params.sub` bounded cache of the per-branch Forward normalizer.  Keyed
 * (inside) on `(x_seq, y_seq, t, substitutionNeutral)`; the OUTER namespacing on
 * the substitution model is the caller's responsibility (build a fresh
 * `AlignmentAuxiliaryForwardCache(params)` whenever `params.sub` changes — the
 * enclosing target config does this per iteration, so a same-`Q` alignment-only
 * move reuses every Forward, while an ancestral-seq or branch-length change
 * produces a different key and misses).
 */
export class AlignmentAuxiliaryForwardCache {
  private readonly cache: BoundedPairLikelihoodCache;
  private readonly params: TKF92Params;
  constructor(params: TKF92Params, maxEntries = Infinity) {
    this.params = params;
    this.cache = new BoundedPairLikelihoodCache(maxEntries);
  }
  /** `logForward(x, y, t)` with memoisation on `(x_seq, y_seq, t, neutral)`. */
  forward(x: Sequence, y: Sequence, t: Real, substitutionNeutral = false): Real {
    const key = forwardCacheKey(x, y, t, substitutionNeutral);
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    const v = tkf92PairForward(x, y, t, this.params, substitutionNeutral);
    this.cache.set(key, v);
    return v;
  }
  /** Cache hit/miss/eviction stats (for diagnostics / tests). */
  stats(): { hits: number; misses: number } {
    return { hits: (this.cache as any)._hits ?? 0, misses: (this.cache as any)._misses ?? 0 };
  }
}

// ---------------------------------------------------------------------------
// Mode 2 — tkf92-conditional q(a | x, y, t)
// ---------------------------------------------------------------------------

/**
 * `log q(a | x, y, t)` under the **tkf92-conditional** mode:
 *   log q = logPairAlignProb(a, x, y, t) − logForward(x, y, t).
 *
 * The numerator is the joint TKF92 pair-HMM probability of the explicit
 * alignment `a` (summed over the unobservable indel ORDERING within each gap, as
 * the kernel's `logGapProb` does — i.e. the probability of the monotone match
 * set, the natural alignment object); the denominator is the Forward sum over
 * all alignments.  The difference is `P(a | x, y, TKF92, t)`, normalized over
 * alignments.
 *
 * `substitutionNeutral` ⇒ flat match emissions (gap structure only) in BOTH the
 * numerator and the Forward denominator, so it stays normalized.  When a
 * `forwardCache` is supplied the Forward normalizer is memoised; otherwise it is
 * recomputed.
 */
export function logTkf92AlignmentAux(
  a: PairwiseAlignment, x: Sequence, y: Sequence, t: Real, params: TKF92Params,
  opts?: { substitutionNeutral?: boolean; forwardCache?: AlignmentAuxiliaryForwardCache },
): Real {
  const neutral = opts?.substitutionNeutral ?? false;
  const hmm = new TKF92JointPairHMM(params, t, false);
  const px = neutral ? flatLogProfile(x.length, params) : deltaLogProfile(x, params);
  const py = neutral ? flatLogProfile(y.length, params) : deltaLogProfile(y, params);
  const logJoint = logPairAlignProb(hmm, a, px, py);
  const logZ = opts?.forwardCache
    ? opts.forwardCache.forward(x, y, t, neutral)
    : tkf92PairForward(x, y, t, params, neutral);
  return logJoint - logZ;
}

/**
 * Sum the tkf92-conditional Service-A factor over EVERY branch of a History with
 * EXPLICIT residues (FULL substitution-aware; NOT substitutionNeutral).  This is
 * the `tkf92Conditional_A_total(h)` of the acceptance identity
 * `summedOut_B(h) + tkf92Conditional_A_total(h) == base_explicit(h)`.  Iterates
 * branches in CANONICAL `(lo, hi)` orientation — the same orientation
 * {@link import('./mcmc').makeTargetLogLikelihood} and the summed-out target B
 * use — so the per-branch Forward terms cancel exactly.
 */
export function tkf92AlignmentAuxTotal(
  history: History, params: TKF92Params,
  forwardCache?: AlignmentAuxiliaryForwardCache,
): Real {
  let total = 0;
  // CANONICAL ascending-BranchKey order (ledger reproducibility — the f64 sum + the per-branch Forward
  // that appears here with a `−` sign and in `tkf92SummedOutParts` with a `+` sign must cancel in the SAME
  // order to stay bit-stable; `history.pairwise` iteration is Map-insertion (build-history-dependent) order).
  for (const [branch, alignment] of [...history.pairwise].sort((a, b) => a[0] - b[0])) {
    const [m, n] = parseBranch(branch);
    const x = history.seqs.get(m)!;
    const y = history.seqs.get(n)!;
    const t = history.branchLength.get(branch)!;
    total += logTkf92AlignmentAux(alignment, x, y, t, params, { forwardCache });
  }
  return total;
}

/**
 * Realise the tkf92-conditional Service-A factor as a reusable
 * {@link LikelihoodFactorOverride} (registered under `'alignment-auxiliary'` by
 * a plugin), so a sequence-only target can attach `q(a | x, y)` as its alignment
 * nuisance factor.  Each invocation builds a fresh per-`params.sub` Forward
 * cache (the `params` handed to an override are rebound per iteration, and the
 * cache namespacing is the substitution model), then sums the conditional over
 * all branches.
 *
 * NOTE: this is NOT one of {@link import('./mcmc').KNOWN_LIKELIHOOD_FACTORS} —
 * it is an alignment-nuisance factor a plugin adds on TOP of its own sequence
 * target, not an override of the base substitution/indel factors.  Register it
 * through a plugin's own additive seam (or call {@link tkf92AlignmentAuxTotal}
 * directly).  Exposed here so the wiring is reusable.
 */
export function tkf92AlignmentAuxiliaryOverride(): (
  history: History, params: unknown, extra: Map<string, StateSlot>,
) => Promise<Real> {
  return async (history: History, params: unknown, _extra: Map<string, StateSlot>): Promise<Real> => {
    const p = params as TKF92Params;
    const cache = new AlignmentAuxiliaryForwardCache(p);
    return tkf92AlignmentAuxTotal(history, p, cache);
  };
}
