/**
 * A pluggable FINAL TARGET that swaps ONLY the substitution model (#145B/#146).
 *
 * The indel pair-HMM + length terms stay base TKF92; the per-column substitution
 * likelihood is recomputed under `swapSub` (e.g. an LG+C10/C20/C60 mixture) via
 * the same Felsenstein pruning the base likelihood uses.  Pair this with a CHEAP
 * base substitution model for the MCMC PROPOSAL (e.g. plain LG) and an expensive
 * `swapSub` here: the proposal's O(L²·C·A) mixture Forward is never run, and the
 * accept step rescores only the columns that changed (the #35 per-column memo,
 * since this target is `substitutionOnly` + `perColumnCacheable`).
 *
 * Because the target is substitution-only, the chain still samples the SAME
 * posterior it would under a full `swapSub` run with matched indel params — only
 * the proposal differs (cheap LG vs expensive mixture).  That is exactly the
 * cheap-proposal / expensive-target comparison the pluggable infra was built for.
 */
import { Real } from './mathutil';
import { History, BuildMSA } from './history';
import { MSAColumn, ColumnResidues } from './msa';
import { canonicalRoot, BranchLengthMap } from './tree';
import { RateMatrix } from './submat';
import { ColumnLogProb, precomputeFelsensteinParams } from './felsenstein';
import { branchExpInner, boundBranchExp, memoParamsHash, memoParamsKey } from './cache/felsenstein-cache';
import type { PluggableFinalTarget } from './mcmc';

type Prefels = ReturnType<typeof precomputeFelsensteinParams>;

/**
 * Build a substitution-only pluggable target whose per-column / wholesale
 * substitution likelihood is computed under `swapSub`.  `label` is folded into
 * the target name (which namespaces the #35 column memo); the swap model's
 * `paramsHash` is appended so two different swap models never share a memo
 * namespace.  `substitutionLogL == Σ_columns columnLogProb`, so the memo-on and
 * memo-off paths agree exactly.
 */
export function makeSubstitutionSwapTarget(swapSub: RateMatrix, label: string): PluggableFinalTarget {
  const branchExp = branchExpInner(memoParamsKey(swapSub));   // lossless cache key (no false-collision)
  // prefels (the per-branch exp(Q·t) scaffold) is per-history, not per-column, so
  // cache it by the history's branchLength Map identity — the per-column loop then
  // builds it once.  WeakMap ⇒ released when the proposed history is GC'd.
  const prefelsByHistory = new WeakMap<BranchLengthMap, { prefels: Prefels; root: number }>();
  const getPrefels = (history: History): { prefels: Prefels; root: number } => {
    let pf = prefelsByHistory.get(history.branchLength);
    if (pf === undefined) {
      const root = canonicalRoot(history.tree);   // stable content-determined root (resume-safe)
      const prefels = precomputeFelsensteinParams(swapSub, history.branchLength, history.tree, root, branchExp);
      boundBranchExp(branchExp, swapSub.getSize(), swapSub.getConnectedComponents().length);
      pf = { prefels, root };
      prefelsByHistory.set(history.branchLength, pf);
    }
    return pf;
  };
  return {
    name: `subswap:${label}:${memoParamsHash(swapSub)}`,
    // Substitution-only target: overrides the substitution factor (column-cached),
    // leaves the indel half base TKF92 (no `indelLogL`).  #157: `substitutionOnly`
    // is gone — override-ness is now per-factor (presence of `columnLogProb`).
    perColumnCacheable: true,
    columnLogProb: (history: History, _params, col: MSAColumn): Real => {
      const { prefels, root } = getPrefels(history);
      return ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, root);
    },
    substitutionLogL: async (history: History): Promise<Real> => {
      const { prefels, root } = getPrefels(history);
      let s = 0;
      for (const col of BuildMSA(history))
        s += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, root);
      return s;
    },
  };
}
