/**
 * DP-2b — the cluster-aware substitution log-likelihood of the cap-2 TKF-DP model
 * (LaTeX `\secref{tkfdp-pair-ctmc}`): the `'substitution-felsenstein'` factor when
 * the `columnCRPCap2Prior` term is active.
 *
 * Each MSA column belongs to a cap-2 block: a SINGLETON scores under `pSmarg`
 * (the host site-class mixture marginal), a PAIR under `pPmarg` (the K_c²-marginal
 * pair likelihood, DP-1).  The partition lives in the term's `column.partition`
 * `StringMap` slot keyed by the LOSSLESS `columnCoordsKey` (so it survives column shuffles
 * and is stable across iterations whenever both partners survive, AND can never collide two
 * distinct columns — uniqueness is definitional, not probabilistic): a singleton maps to its
 * own coord-key; a pair's two columns both map to `sorted(h_i, h_j).join(':')`.
 *
 * At an all-singleton partition this reduces EXACTLY to the production substitution
 * factor `Σ_col ColumnLogProb(col, blocky)` (same root = last `GetTreeNodes`, same
 * per-column DP), so registering the term with no pairs is a no-op — the DP-2b gate.
 */
import { Real } from './../mathutil';
import { Node, GetTreeNodes } from '../tree';
import { History, BuildMSA } from '../history';
import { MSAColumn } from '../msa';
import { RateMatrix } from '../submat';
import { canonicalizeTree, columnCoordsKey } from '../cache/canonical-hash';
import { PairLikelihoodCache } from './pair-marginal';
import type { CovariationModel, LatentFieldParams } from './covariation-model';

/** Separator for a block's cluster id `sorted(h_1, …, h_n).join(':')`.  Lossless coord-keys
 *  use only `K`, digits, `,` and `.`, so they never contain ':'. */
export const PAIR_SEP = ':';
/** Alias of {@link PAIR_SEP} for the n-ary (cap>2) codec — same separator, blocks of any size. */
export const BLOCK_SEP = PAIR_SEP;

/**
 * LF-2 — the GENERAL (n-ary) block cluster-id codec (cap>2 dynamic-latent-field
 * model): the canonical id of a block `{h_1, …, h_n}` is `sorted(h_1…h_n).join(':')`.
 * A singleton `[h]` is its own coord-key `h` (no ':').  At size 2 this is EXACTLY
 * {@link pairClusterId}, so the cap-2 partition slot is unchanged (bit-identical).
 */
export function blockClusterId(hashes: string[]): string {
  return [...hashes].sort().join(BLOCK_SEP);
}
/** The member coord-keys of a block cluster id `sorted(h_1…h_n).join(':')`.  A singleton
 *  id (no ':') returns `[h]`; coord-keys never contain ':', so `split` is lossless. */
export function blockMembersOf(clusterId: string): string[] {
  return clusterId.split(BLOCK_SEP);
}

/** Canonical cluster id for the pair {h_a, h_b} — the size-2 case of {@link blockClusterId}. */
export function pairClusterId(hA: string, hB: string): string {
  return hA < hB ? hA + PAIR_SEP + hB : hB + PAIR_SEP + hA;
}
/** The OTHER coord-key in a PAIR cluster id (cap-2 convenience; for n-ary use
 *  {@link blockMembersOf}).  Coord-keys never contain ':', so the first ':' is the
 *  separator.  THROWS on a size>2 block — `partnerOf` is meaningless for n-ary, and a
 *  silent wrong substring would corrupt the partition; this converts every
 *  not-yet-n-ary-converted cap-2 consumer into a loud failure (mirrors the
 *  {@link partitionSummaryFromSlot} guard). */
export function partnerOf(clusterId: string, h: string): string {
  const i = clusterId.indexOf(PAIR_SEP);
  if (clusterId.indexOf(PAIR_SEP, i + 1) >= 0) {
    throw new Error(`partnerOf: block ${clusterId} has size > 2; use blockMembersOf for n-ary blocks.`);
  }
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
 *  canonical ids, the MSA, and the coord-hash ↔ column maps.  `msaOverride` lets a caller
 *  build the context over an EXISTING MSA (e.g. `AlignSubtree`'s `guideMSA`) instead of a
 *  fresh `BuildMSA` — the `colHash` is keyed with the same canonical ids, so the returned
 *  columns are the SAME objects that MSA holds (used by the S-1 pinned-realign env-proposer
 *  to map a partition `columnCoordsKey` back to a column of the MSA being enveloped). */
export function buildClusterContext(history: History, msaOverride?: MSAColumn[]): ClusterContext {
  const nodes = Array.from(GetTreeNodes(history.tree));
  const root = nodes[nodes.length - 1];
  const canon = canonicalizeTree(history.tree, root, history.nodeName?.nodeToName);
  const msa = msaOverride ?? BuildMSA(history);
  const hashToCol = new Map<string, MSAColumn>();
  const colHash = new Map<MSAColumn, string>();
  for (const col of msa) {
    // The whole cluster layer keys columns by this string (the partition slot, pPmarg cache,
    // and anchor selection all index by it) and REQUIRES it injective on one history's
    // columns — a collision would silently merge two columns' pairing state.  `columnCoordsKey`
    // is a LOSSLESS encoding of the column's (canonicalId, seqPos) content, so collisions are
    // impossible by construction (not merely improbable, as a fixed-width hash would be): two
    // distinct keys ⟺ two distinct columns.  The guard below is therefore a true invariant
    // assertion, not a probabilistic safety net — it fires only if `BuildMSA` ever emitted two
    // distinct column objects with byte-identical homology content, which it must never do.
    const h = columnCoordsKey(col, canon);
    const prev = hashToCol.get(h);
    if (prev !== undefined && prev !== col) {
      throw new Error(`buildClusterContext: two distinct MSAColumn objects share the lossless coord key ${h} — they encode identical (node, seqPos) content, which BuildMSA must never produce.`);
    }
    hashToCol.set(h, col); colHash.set(col, h);
  }
  return { root, canon, msa, hashToCol, colHash };
}

/** Count singletons S, pairs P, blocks K over the CURRENT MSA columns given the
 *  partition slot (columns absent from the slot default to singletons).  cap-2 ONLY
 *  (asserts no block of size > 2 via `partnerOf`); for n-ary use {@link blockSizesFromSlot}. */
export function partitionSummaryFromSlot(partition: Map<string, string>, ctx: ClusterContext): { S: number; P: number; M: number; K: number } {
  const M = ctx.msa.length;
  let P = 0;
  const done = new Set<string>();
  for (const col of ctx.msa) {
    const h = ctx.colHash.get(col)!;
    if (done.has(h)) continue;
    const cid = partition.get(h) ?? h;
    if (cid !== h) {
      // Footgun guard: this counter is cap-2-only (P = #pairs).  An n-ary block would be
      // silently mis-counted by `partnerOf`; fail loud so LF-5 must route n-ary partitions
      // through `blockSizesFromSlot` + the general Ewens density instead.
      if (cid.indexOf(BLOCK_SEP, cid.indexOf(BLOCK_SEP) + 1) >= 0) {
        throw new Error(`partitionSummaryFromSlot: block ${cid} has size > 2; cap-2 only — use blockSizesFromSlot / crpLogDensity for n-ary.`);
      }
      P++; done.add(h); done.add(partnerOf(cid, h));
    } else done.add(h);
  }
  return { S: M - 2 * P, P, M, K: M - P };
}

/**
 * LF-2 — block sizes over the CURRENT MSA columns for the GENERAL (n-ary) Ewens
 * density ({@link crpLogDensity}).  Each distinct block contributes one entry = its
 * member count (a singleton ⇒ 1); `Σ = M`.  On a cap-2 partition the multiset is
 * `{1×S, 2×P}` so `crpLogDensity(blockSizesFromSlot(...)) === crpCap2LogDensity(...)`
 * (bit-identical, every `logΓ(≤2)=0`).
 *
 * Fails LOUD on a stale member (a block partner absent from the current MSA), matching
 * {@link clusterFactorDecomposition}'s throw — the partition is always re-keyed to the
 * live columns by the bookkeeping before any density/likelihood eval, so a stale member
 * is a bookkeeping bug, not a normal state.  Keeping both the prior (this) and the
 * likelihood fail-loud on the SAME condition prevents a silent prior/likelihood
 * disagreement over what a block is.
 */
export function blockSizesFromSlot(partition: Map<string, string>, ctx: ClusterContext): number[] {
  const sizes: number[] = [];
  const done = new Set<string>();
  for (const col of ctx.msa) {
    const h = ctx.colHash.get(col)!;
    if (done.has(h)) continue;
    const members = blockMembersOf(partition.get(h) ?? h);
    for (const mh of members) {
      if (!ctx.hashToCol.has(mh)) throw new Error(`blockSizesFromSlot: block member ${mh} (block ${members.join(BLOCK_SEP)}) absent from the current MSA — re-key the partition first.`);
      done.add(mh);
    }
    sizes.push(members.length);
  }
  return sizes;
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
  history: History, partition: Map<string, string>, model: CovariationModel, sub: RateMatrix, H: number[][],
  ctx?: ClusterContext, cache?: PairLikelihoodCache, siteClass?: Map<string, number>, fieldParams?: LatentFieldParams,
): { fSub: Real; fCoupExcess: Real } {
  const c = ctx ?? buildClusterContext(history);
  // The covariation LIKELIHOOD is the model's: a lazy BlockScorer (no `swept` hint).  fSub = Σ
  // singletonLogLik over EVERY column; fCoupExcess = Σ couplingExcess over the blocks (cap-2: pairs).
  // `siteClass` (latent-field model) conditions the per-column class; `fieldParams` supplies the LIVE
  // field params (the field-parameter moves' slots); cap-2 Potts ignores both.
  const scorer = model.prepare(history, c, { sub, H, pairCache: cache, siteClass, fieldParams });
  let fSub = 0;
  for (const col of c.msa) fSub += scorer.singletonLogLik(col);
  // Coupling excess: one Δ_coup per block (each visited once via `done`).  LF-2 — n-ary
  // blocks via {@link blockMembersOf}; bit-identical at cap-2 (a 2-block ⇒ couplingExcess
  // over [currentCol, partnerCol], the same order/value as the old pair path).  The block's
  // columns are ordered current-first then the remaining (sorted) members — order-invariant
  // for the exchangeable block likelihood, current-first for cap-2 bit-identicality.
  let fCoupExcess = 0;
  const done = new Set<string>();
  for (const col of c.msa) {
    const h = c.colHash.get(col)!;
    if (done.has(h)) continue;
    const members = blockMembersOf(partition.get(h) ?? h);
    if (members.length === 1) { done.add(h); continue; }   // singleton (cid === h)
    const blockCols: MSAColumn[] = [col];
    for (const mh of members) {
      if (mh === h) continue;
      const mc = c.hashToCol.get(mh);
      if (!mc) throw new Error(`clusterFactorDecomposition: block member column ${mh} (block ${members.join(BLOCK_SEP)}) not present`);
      blockCols.push(mc);
    }
    fCoupExcess += scorer.couplingExcess(blockCols);
    for (const mh of members) done.add(mh);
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
  history: History, partition: Map<string, string>, model: CovariationModel, sub: RateMatrix, H: number[][],
  ctx?: ClusterContext, cache?: PairLikelihoodCache, siteClass?: Map<string, number>, fieldParams?: LatentFieldParams,
): Real {
  const { fSub, fCoupExcess } = clusterFactorDecomposition(history, partition, model, sub, H, ctx, cache, siteClass, fieldParams);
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
