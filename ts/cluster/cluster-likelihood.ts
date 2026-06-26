/**
 * DP-2b — the cluster-aware substitution log-likelihood of the cap-2 TKF-DP model
 * (LaTeX `\secref{tkfdp-pair-ctmc}`): the `'substitution-felsenstein'` factor when
 * the `columnCRPCap2Prior` term is active.
 *
 * Each MSA column belongs to a cap-2 block: a SINGLETON scores under `pSmarg`
 * (the host site-class mixture marginal), a PAIR under `pPmarg` (the K_c²-marginal
 * pair likelihood, DP-1).  The partition lives in the term's `column.partition`
 * `StringMap` slot keyed by `columnCoordsHash` (so it survives column shuffles and
 * is stable across iterations whenever both partners survive): a singleton maps to
 * its own coord-hash; a pair's two columns both map to `sorted(h_i, h_j).join(':')`.
 *
 * At an all-singleton partition this reduces EXACTLY to the production substitution
 * factor `Σ_col ColumnLogProb(col, blocky)` (same root = last `GetTreeNodes`, same
 * per-column DP), so registering the term with no pairs is a no-op — the DP-2b gate.
 */
import { Real } from './../mathutil';
import { Node, GetTreeNodes } from '../tree';
import { History, BuildMSA } from '../history';
import { MSAColumn } from '../msa';
import { BlockyRateMatrix } from '../submat';
import { canonicalizeTree, columnCoordsHash } from '../cache/canonical-hash';
import { pSmarg, pPmarg, PairLikelihoodCache } from './pair-marginal';

/** Separator for a pair's cluster id `sorted(h_i, h_j).join(':')`.  Coord-hashes
 *  are FNV hex digests, so they never contain ':'. */
export const PAIR_SEP = ':';
/** Canonical cluster id for the pair {h_a, h_b}. */
export function pairClusterId(hA: string, hB: string): string {
  return hA < hB ? hA + PAIR_SEP + hB : hB + PAIR_SEP + hA;
}
/** The OTHER coord-hash in a pair cluster id `sorted(h_a,h_b).join(':')`, given
 *  one member `h`.  Coord-hashes are FNV hex (no ':'), so the first ':' is the
 *  separator. */
export function partnerOf(clusterId: string, h: string): string {
  const i = clusterId.indexOf(PAIR_SEP);
  const a = clusterId.slice(0, i), b = clusterId.slice(i + 1);
  return a === h ? b : a;
}

/** Per-history scaffolding the cluster likelihood + bookkeeping share. */
export interface ClusterContext {
  root: Node;
  canon: Map<Node, number>;
  msa: MSAColumn[];
  /** coord-hash → column, and column → coord-hash. */
  hashToCol: Map<string, MSAColumn>;
  colHash: Map<MSAColumn, string>;
}

/** Build the {@link ClusterContext}: production root (last `GetTreeNodes`),
 *  canonical ids, the MSA, and the coord-hash ↔ column maps. */
export function buildClusterContext(history: History): ClusterContext {
  const nodes = Array.from(GetTreeNodes(history.tree));
  const root = nodes[nodes.length - 1];
  const canon = canonicalizeTree(history.tree, root, history.nodeName?.nodeToName);
  const msa = BuildMSA(history);
  const hashToCol = new Map<string, MSAColumn>();
  const colHash = new Map<MSAColumn, string>();
  for (const col of msa) {
    const h = columnCoordsHash(col, canon);
    // The whole cluster layer keys columns by their 64-bit FNV-1a coord-hash and ASSUMES it
    // is injective on the columns of one history (the partition slot, pPmarg cache, and
    // anchor selection all index by it).  At 64 bits a genuine collision among distinct
    // columns is astronomically unlikely (~n²/2⁶⁵), but if one ever occurs — or a future
    // hash-width/canonicalisation change makes it likely — silently conflating two columns
    // would corrupt the partition undetectably.  Make it loud instead of assumed.
    const prev = hashToCol.get(h);
    if (prev !== undefined && prev !== col) {
      throw new Error(`buildClusterContext: 64-bit columnCoordsHash collision (${h}) between two distinct columns — the cluster layer assumes injective column hashing; this indicates a hash-width or canonicalisation bug.`);
    }
    hashToCol.set(h, col); colHash.set(col, h);
  }
  return { root, canon, msa, hashToCol, colHash };
}

/** Count singletons S, pairs P, blocks K over the CURRENT MSA columns given the
 *  partition slot (columns absent from the slot default to singletons). */
export function partitionSummaryFromSlot(partition: Map<string, string>, ctx: ClusterContext): { S: number; P: number; M: number; K: number } {
  const M = ctx.msa.length;
  let P = 0;
  const done = new Set<string>();
  for (const col of ctx.msa) {
    const h = ctx.colHash.get(col)!;
    if (done.has(h)) continue;
    const cid = partition.get(h) ?? h;
    if (cid !== h) { P++; done.add(h); done.add(partnerOf(cid, h)); } else done.add(h);
  }
  return { S: M - 2 * P, P, M, K: M - P };
}

/**
 * F2.5b DP-7 — the separable decomposition of the cluster substitution factor
 * into the two pieces the three-axis tempering (`\secref{tkfdp-tempering}`) needs:
 *
 *   - `fSub`       = Σ_{all cols} log p_smarg(c)   (\eqref{eq:tkfdp-fsub}): EVERY
 *     column — singleton OR pair member — contributes its class-marginal
 *     singleton-Felsenstein.  This is exactly the production substitution factor
 *     (`Σ_col ColumnLogProb`), partition-INDEPENDENT.
 *   - `fCoupExcess` = Σ_{pairs {i,j}} Δ_coup(c_i,c_j)  (the coupling factor
 *     f_coup, \eqref{eq:tkfdp-fcoup}), where
 *     Δ_coup = log p_pmarg(c_i,c_j) − log p_smarg(c_i) − log p_smarg(c_j)
 *     (\eqref{eq:tkfdp-coupling-excess}).  At H ≡ 0 the pair marginal factorises
 *     and `fCoupExcess ≡ 0`.
 *
 * Their sum is the cluster substitution log-likelihood
 * `Σ_singletons pSmarg + Σ_pairs pPmarg` ({@link clusterAwareSubstitutionLogL}),
 * because for a pair `pPmarg = pSmarg(i) + pSmarg(j) + Δ_coup`.  The CRP partition
 * prior (untempered, NOT part of f_coup — Amendment 3) lives in the term's `logProb` /
 * `logProbDecomposed` and is NOT computed here.
 *
 * `ctx` may be passed to avoid rebuilding the MSA/canon scaffolding; `cache` is the
 * per-class-pair `pPmarg` cache (DP-1).
 */
export function clusterFactorDecomposition(
  history: History, partition: Map<string, string>, blocky: BlockyRateMatrix, H: number[][],
  ctx?: ClusterContext, cache?: PairLikelihoodCache,
): { fSub: Real; fCoupExcess: Real } {
  const c = ctx ?? buildClusterContext(history);
  // pSmarg is needed for EVERY column (the f_sub sum), so compute + memo once.
  const pS = new Map<MSAColumn, Real>();
  let fSub = 0;
  for (const col of c.msa) {
    const v = pSmarg(history, c.root, col, blocky);
    pS.set(col, v);
    fSub += v;
  }
  // Coupling excess: one Δ_coup per pair (each pair visited once via `done`).
  let fCoupExcess = 0;
  const done = new Set<string>();
  for (const col of c.msa) {
    const h = c.colHash.get(col)!;
    if (done.has(h)) continue;
    const cid = partition.get(h) ?? h;
    if (cid === h) { done.add(h); continue; }
    const ph = partnerOf(cid, h);
    const partnerCol = c.hashToCol.get(ph);
    if (!partnerCol) throw new Error(`clusterFactorDecomposition: pair partner column ${ph} (cluster ${cid}) not present`);
    fCoupExcess += pPmarg(history, c.root, col, partnerCol, blocky, H, cache) - pS.get(col)! - pS.get(partnerCol)!;
    done.add(h); done.add(ph);
  }
  return { fSub, fCoupExcess };
}

/**
 * The cluster-aware substitution log-likelihood: `Σ_singletons pSmarg + Σ_pairs pPmarg`
 * = `fSub + fCoupExcess` ({@link clusterFactorDecomposition}).  This is the value the
 * `'substitution-felsenstein'` factor override returns (so a coevolving pair under
 * non-zero H moves it); the separable tempering splits it back into fSub / fCoupExcess.
 * `ctx` may be passed to avoid rebuilding the MSA/canon scaffolding; `cache` is the
 * per-class-pair `pPmarg` cache (DP-1).
 */
export function clusterAwareSubstitutionLogL(
  history: History, partition: Map<string, string>, blocky: BlockyRateMatrix, H: number[][],
  ctx?: ClusterContext, cache?: PairLikelihoodCache,
): Real {
  const { fSub, fCoupExcess } = clusterFactorDecomposition(history, partition, blocky, H, ctx, cache);
  return fSub + fCoupExcess;
}

/** Pack a symmetric k×k Potts matrix into the `cluster.pottsMatrix` slot
 *  (upper-triangle incl. diagonal, row-major; length k(k+1)/2). */
export function pottsToSlot(H: number[][]): number[] {
  const k = H.length, out: number[] = [];
  for (let i = 0; i < k; i++) for (let j = i; j < k; j++) out.push(H[i][j]);
  return out;
}
/** Reconstruct the symmetric k×k Potts matrix from its slot packing. */
export function slotToPotts(arr: number[], k: number): number[][] {
  const H = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  let idx = 0;
  for (let i = 0; i < k; i++) for (let j = i; j < k; j++) { H[i][j] = H[j][i] = arr[idx++]; }
  return H;
}
