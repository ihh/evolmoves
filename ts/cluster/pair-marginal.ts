/**
 * DP-1 — the class-marginal likelihood functions of the cap-2 TKF-DP model
 * (LaTeX `\secref{tkfdp-pair-ctmc}`, \eqref{tkfdp-psingle-marg}/\eqref{tkfdp-ppair-marg}).
 *
 * The chain marginalises out per-column site-class assignments (Rao-Blackwellised),
 * so a column scores under either:
 *   - `p_smarg(c) = Σ_n w_n · p_single(c; Q^(n))`   — a SINGLETON; and
 *   - `p_pmarg(c_i, c_j) = Σ_{n₁,n₂} w_{n₁} w_{n₂} · P_pair(c_i, c_j; Q_pair^(n₁,n₂))`
 *     — a coevolving PAIR.
 *
 * `p_smarg` is exactly the host site-class mixture's per-column Felsenstein on the
 * `BlockyRateMatrix`: the block-diagonal pruning gives root state `(c,i)` the
 * per-class-c CLV, and the augmented equilibrium `w_c·π_c(i)` makes the root
 * `logSumExp` collapse to `logSumExp_c [log w_c + p_single(c; Q^(c))]`.  So no new
 * code is needed for `p_smarg` — it reuses `ColumnLogProb` on the blocky.
 *
 * `p_pmarg` is the new sum: K_c² pair-Felsensteins ({@link pairColumnLogProb} on
 * `Q_pair^(n₁,n₂)` = {@link buildPairRateMatrix}).  The per-class-pair values are
 * cached (key `pairHash|treeHash|n₁|n₂|H_hash`) so a cache miss is ONE
 * pair-Felsenstein, not a sum of K_c² — keeping amortisation high across sweeps
 * where tree/columns/H are unchanged.
 *
 * Factorable-null reduction (the DP-1 gate): at H ≡ 0 each `P_pair^(n₁,n₂)`
 * factorises (DP-0), so the K_c² sum factorises into two K_c sums and
 *   p_pmarg(c_i, c_j) = p_smarg(c_i) + p_smarg(c_j).
 */
import { Real, logSumExp } from './../mathutil';
import { Node } from '../tree';
import { History } from '../history';
import { MSAColumn, ColumnResidues } from '../msa';
import { BlockyRateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { canonicalizeTree, treeHash, columnPairDataHash } from '../cache/canonical-hash';
import { buildPairRateMatrix, pairColumnLogProb } from '../felsenstein-paired';

/** Minimal interface for the per-class-pair likelihood cache (a Map suffices). */
export interface PairLikelihoodCache {
  get(key: string): number | undefined;
  set(key: string, value: number): void;
}

const _fb = new Float64Array(1);
const _fu = new Uint32Array(_fb.buffer);
/** Compact deterministic FNV-1a hash over the Potts matrix entries' float bits. */
export function pottsHash(H: number[][]): string {
  let h = 0x811c9dc5 >>> 0;
  for (const row of H) for (const x of row) {
    _fb[0] = x;
    h = (Math.imul(h ^ _fu[0], 0x01000193) >>> 0);
    h = (Math.imul(h ^ _fu[1], 0x01000193) >>> 0);
  }
  return 'H' + h.toString(16);
}

/**
 * `p_smarg(c)` — the class-marginal singleton log-likelihood (\eqref{tkfdp-psingle-marg}),
 * = the host site-class mixture's per-column Felsenstein on `blocky`.
 */
export function pSmarg(history: History, root: Node, col: MSAColumn, blocky: BlockyRateMatrix): Real {
  const params = precomputeFelsensteinParams(blocky, history.branchLength, history.tree, root);
  return ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, params, root);
}

/**
 * `p_pmarg(c_i, c_j)` — the class-marginal pair log-likelihood
 * (\eqref{tkfdp-ppair-marg}): `Σ_{n₁,n₂} w_{n₁} w_{n₂} P_pair(c_i,c_j; Q_pair^(n₁,n₂))`.
 * With a `cache`, each per-class-pair `P_pair` is memoised by
 * `pairHash|treeHash|n₁|n₂|H_hash` (a miss is one pair-Felsenstein).
 */
export function pPmarg(
  history: History, root: Node, colI: MSAColumn, colJ: MSAColumn,
  blocky: BlockyRateMatrix, H: number[][], cache?: PairLikelihoodCache,
): Real {
  const C = blocky.getNumClasses();
  const logW = Array.from({ length: C }, (_unused, c) => Math.log(blocky.getClassWeight(c)));

  let pairHash = '', tHash = '', hHash = '';
  if (cache) {
    const canon = canonicalizeTree(history.tree, root, history.nodeName?.nodeToName);
    tHash = treeHash(history.tree, history.branchLength, canon);
    pairHash = columnPairDataHash(ColumnResidues(colI, history.seqs), ColumnResidues(colJ, history.seqs), canon);
    hHash = pottsHash(H);
  }

  const terms: Real[] = [];
  for (let n1 = 0; n1 < C; n1++) for (let n2 = 0; n2 < C; n2++) {
    let p: number;
    if (cache) {
      const key = `${pairHash}|${tHash}|${n1}|${n2}|${hHash}`;
      const hit = cache.get(key);
      if (hit !== undefined) {
        p = hit;
      } else {
        p = pairColumnLogProb(history, root, colI, colJ, buildPairRateMatrix(blocky.getClassDense(n1), blocky.getClassDense(n2), H));
        cache.set(key, p);
      }
    } else {
      p = pairColumnLogProb(history, root, colI, colJ, buildPairRateMatrix(blocky.getClassDense(n1), blocky.getClassDense(n2), H));
    }
    terms.push(logW[n1] + logW[n2] + p);
  }
  return logSumExp(terms);
}
