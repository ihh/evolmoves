/**
 * Midpoint-node PSWM from ONE inside–outside peel (P2 of the BMTR marginal build,
 * doc/archive/batched-multitry-reattachment.md).
 *
 * For a candidate reattachment on edge (l,n) at split u (m sits u·ℓ from l), the node `m`'s
 * profile — what {@link AlignNodes} feeds its pendant Forward as `seqm` — is the posterior at
 * a point on the edge.  The current move gets it by re-peeling the split history per candidate
 * (`logHistoryRootPSWM(hm, m)`); this computes ALL candidates' midpoint PSWMs from ONE peel of
 * the contracted tree by propagating the edge's two directional messages to m:
 *
 *   seqm[col][s] = logπ[s] + pullUp(exp(Q·u·ℓ), lSide)[s] + pullUp(exp(Q·(1−u)·ℓ), nSide)[s]
 *
 * where (lSide, nSide) are the two directional messages ON edge (l,n) from the shared
 * {@link insideOutsideMessages} pass (rooting at l makes `down[n]` the n-side inside and
 * `restAtP[n]` the l-side message at l's position).  Reversible-Q root-invariance makes the
 * profile at m independent of where the peel is rooted, so it matches the per-candidate
 * re-peel bit-for-bit (parity-pinned by reattach-marginal.test.ts).
 *
 * v1 SCOPE: the all-present (ungapped) column case + the all-match midpoint stub (m mirrors l).
 * The gapped-column / induced-subtree m-presence bookkeeping (which columns m appears in under a
 * sampled midpoint split) rides on top in P3 (it only restricts the column SET, not these
 * per-column profiles — σ-invariance).
 */
import { Real, logSumExp } from './mathutil';
import { Node, BranchKey, makeBranchKey, parseBranch, GetTreeNodes } from './tree';
import { History, BuildMSA, SplitBranch } from './history';
import { ColumnResidues, ColumnNodes, GetPair, MSAColumn } from './msa';
import { NodeSeqMap } from './sequence';
import { columnLeafKeyPacked } from './cache/canonical-hash';
import { LogProfile } from './felsenstein';
import { precomputeFelsensteinParams, computeFelsensteinMatrix, logHistoryRootPSWM, ColumnLogProb, PrecomputedFelsensteinParams } from './felsenstein';
import { RateMatrix } from './submat';
import { insideOutsideMessages, pullUp, logExpMatrixBlocks } from './carried-clv';
import { insideProbspace, outsideProbspaceRestAtP, scaledVecToLog, pullUpLogViaProb } from './reattach-peel-probspace';
import { TKF92Params, TKF92JointPairHMM, tkf92RootLengthLogProb } from './tkf';
import { makeTKFLogLikelihoodComponents, computeLogIndel, computeLogIndelSplitDelta } from './mcmc';
import { smideProbspaceLogForward } from './smide-probspace';
import { FullEnvelope } from './envelope';
import { PairwiseAlignment } from './pairalign';

/**
 * Per-column midpoint PSWM at split `u` on edge (l,n) of the contracted `history`, from one peel.
 * `u` is the fraction of the edge on l's side (l_lm = u·ℓ_ln).  Returns one length-(A+1)
 * log-profile per MSA column in which l is present (matching `logHistoryRootPSWM(split, m)`'s
 * column set for the all-match-to-l stub).  Peels ONCE (rooted at l); every candidate on this
 * edge reuses the result, and different `u` only re-propagate the two messages.
 */
export function midpointColumnPSWM(
  history: History, l: Node, n: Node, u: Real, rateMatrix: RateMatrix,
): LogProfile {
  return midpointPSWMFromPeel(peelEdge(history, l, n, rateMatrix), u, rateMatrix);
}

/**
 * The per-EDGE reusable peel (M4, the coordinate-proposal seam) — everything about edge (l,n) that
 * is INDEPENDENT of the split fraction u.  Computing it once lets an EXTERNALLY-supplied list of
 * coordinate tries `(u, l_mx)` (uniform / likelihood / a neural kernel) each be turned into a
 * midpoint PSWM by a cheap two-matrix propagation — the peel is NOT recomputed per try, and the
 * external proposer never has to encode (or re-run) the peel to read the same quantities.
 */
export interface EdgePeel {
  ell: Real;                                             // branch length ℓ_ln
  A: number;                                             // observed-alphabet max index
  bs: number;                                            // site-class block size
  blockMembers: number[][];
  /** Per column (in which l is present): the two directional messages ON edge (l,n) at l's and n's
   *  positions — `lSide` = l-side message, `nSide` = n-side inside.  Propagating these by u·ℓ and
   *  (1−u)·ℓ and multiplying gives the midpoint CLV at any split u. */
  cols: { lSide: Real[]; nSide: Real[] }[];
}

/** Peel edge (l,n) ONCE (rooted at l), returning the u-independent {@link EdgePeel}. */
export function peelEdge(history: History, l: Node, n: Node, rateMatrix: RateMatrix): EdgePeel {
  const ell = history.branchLength.get(makeBranchKey(l, n));
  if (ell === undefined) throw new Error(`peelEdge: edge (${l},${n}) absent`);
  const prefels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, l);
  const { blockMembers, blockSize: bs, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials } = prefels;
  const A = rateMatrix.getSize() - 1;
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) {
    const bk = makeBranchKey(p, c);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    logExpMap.set(bk, (branchMatrixLogExponentials.get(bk) as any).map((mm: any) => mm.toArray() as number[][]));
  }
  const msa = BuildMSA(history);
  const cols: { lSide: Real[]; nSide: Real[] }[] = [];
  for (const col of msa) {
    if (!col.has(l)) continue;   // m mirrors l ⇒ present iff l present (matches logHistoryRootPSWM(split,m))
    const res = ColumnResidues(col, history.seqs);
    const alpha = computeFelsensteinMatrix(prefels, col, res);
    const down = new Map<Node, Real[]>();
    for (const vn of postorderNodes) down.set(vn, alpha[vn]);
    let rootMask: Real[] | undefined;
    const lObs = res.get(l);
    if (lObs !== undefined) {
      const allowed = new Set<number>(prefels.invertedObservationMap.get(lObs) ?? []);
      rootMask = new Array<Real>(A + 1).fill(0);
      for (let i = 0; i <= A; i++) if (!allowed.has(i)) rootMask[i] = -Infinity;
    }
    const { restAtP } = insideOutsideMessages(down, prefels, logExpMap, l, blockMembers, A, bs, rootMask);
    cols.push({
      lSide: restAtP.get(n) ?? new Array<Real>(A + 1).fill(0),   // l-side message at l's position
      nSide: down.get(n) ?? new Array<Real>(A + 1).fill(0),      // n-side inside at n
    });
  }
  return { ell, A, bs, blockMembers, cols };
}

// ─────────────────────────────────────────────────────────────────────────────
// P3 — the SAMPLED (possibly gapped) midpoint.
//
// The move samples the midpoint path (SampleMidpoint, mcmc.ts), which fixes m's ACTUAL
// column set via a_lm/a_mn — NOT the all-match-to-l stub {@link peelEdge} assumes.  Under a
// gapped midpoint, m occupies columns where l is present but n is not (`[lm-]`), or n is
// present but l is not (`[-mn]`), as well as the all-match `[lmn]` columns.  We still want
// m's per-column PSWM `logHistoryRootPSWM(h_m, m)` from ONE peel of the CONTRACTED tree.
//
// ★ The linchpin (verified over many random sampled midpoints, DNA+protein):  every m-column of
// `h_m`, with m removed, is content-identical (same node set + same residues) to exactly ONE
// contracted-tree column.  Splicing m onto edge (l,n) via a_lm/a_mn changes NO other node's
// residues or column memberships — it only inserts m into columns.  So we can peel the contracted
// tree ONCE, key the two directional edge messages (lSide,nSide) by contracted-column CONTENT, and
// for each m-present column of `h_m` look up its (m-removed) content to get those messages.  Two
// contracted columns of identical content have identical messages (the peel is a pure function of
// column content + tree), so content-keying is exact.
//
// Per m-column, m's CLV (= `logHistoryRootPSWM`'s per-column profile, at SubtreeRoot=m, WITHOUT the
// root prior logπ) is
//     seqm[col][s] = pullUp(exp(Q·u·ℓ), lSide)[s] + pullUp(exp(Q·(1−u)·ℓ), nSide)[s]
// where (lSide,nSide) are the l-side / n-side messages of the mapped contracted column:
//   • `[lmn]` — both sides present: the all-match case (lSide carries l's observation, nSide n's).
//   • `[lm-]` — n's WHOLE side absent in that contracted column ⇒ nSide = all-zeros (log 1) ⇒ the
//     n-ward pullUp is all-zeros; m's CLV = the l-ward contribution only.  This is EXACTLY what
//     `computeFelsensteinMatrix(h_m, m-col)` does — m's absent child contributes the neutral
//     all-ones CLV (init 0), so the branch sum is 0.
//   • `[-mn]` — l's WHOLE side absent ⇒ lSide = all-zeros ⇒ m's CLV = the n-ward contribution only.
//   • `[-m-]` (pure m-insertion, both sides absent) — would give all-zeros; not produced by Mode-1
//     midpoint sampling (an (l,n) indel becomes an indel on exactly one sub-branch), handled anyway.
// The l-absent / n-absent contracted columns (which `peelEdge` skips) are peeled here too:
// {@link contentKeyedEdgePeel} builds lSide/nSide for EVERY column whose edge component is present,
// applying l's / n's residue mask only when that endpoint is present.

/** A content-keyed peel of edge (l,n) of `history` — the P3 generalisation of {@link peelEdge}.
 *  For EVERY MSA column whose edge-endpoint component reaches (l,n), stores the two u-independent
 *  directional messages `lSide` (l-side, at l's position) / `nSide` (n-side inside, at n's position),
 *  keyed by the column's CONTENT (sorted `node:sym`/`node:I`).  Columns where l is absent (but l's
 *  side present) and where n is absent (but n's side present) are INCLUDED — the gapped-midpoint
 *  m-columns map onto them.  Existing {@link peelEdge} is left untouched (its `.cols` list is the
 *  all-match fast path); this is the alongside variant for the sampled midpoint. */
export interface ContentKeyedEdgePeel {
  ell: Real;
  A: number;
  bs: number;
  blockMembers: number[][];
  /** content-key → the two directional messages on edge (l,n) for that contracted column. */
  byContent: Map<string, { lSide: Real[]; nSide: Real[] }>;
  /** Scratch length used for {@link columnLeafKeyPacked} — the apply MUST reuse the same length so
   *  its packed keys match the peel's (the packed key is scratch-length-dependent).  Reserves a slot
   *  for the future midpoint node m (a fresh id = maxContractedNode+1); m is internal ⇒ its byte is
   *  always 0, so it never perturbs a key. */
  scratchLen: number;
}

/** O(1)-lookup content key: the LEAF-residue-and-presence packing {@link columnLeafKeyPacked} (the same
 *  cheap key the per-column memo uses).  The peel messages are a pure function of the column's LEAF
 *  observations (the tree + branch lengths are fixed), so two columns with equal leaf keys have equal
 *  messages — a faithful key, and O(N) with NO sort (the sorted `node:sym` string was the apply's
 *  killer, making it as costly as the re-peel it was meant to replace).  Internal nodes — including m —
 *  carry no `seqs` entry, so they are auto-excluded; the same call keys a contracted column (no m) and
 *  an m-column (m internal). */
function leafKey(col: MSAColumn, seqs: NodeSeqMap, scratch: Uint8Array): string {
  return columnLeafKeyPacked(col, seqs, scratch);
}

export function contentKeyedEdgePeel(history: History, l: Node, n: Node, rateMatrix: RateMatrix): ContentKeyedEdgePeel {
  const ell = history.branchLength.get(makeBranchKey(l, n));
  if (ell === undefined) throw new Error(`contentKeyedEdgePeel: edge (${l},${n}) absent`);
  const prefels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, l);
  const { blockMembers, blockSize: bs, parentToChildrenMap, branchMatrixLogExponentials } = prefels;
  const A = rateMatrix.getSize() - 1;
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) {
    const bk = makeBranchKey(p, c);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    logExpMap.set(bk, (branchMatrixLogExponentials.get(bk) as any).map((mm: any) => mm.toArray() as number[][]));
  }
  const zeros = (): Real[] => new Array<Real>(A + 1).fill(0);
  // Scratch for the packed leaf key.  Length = maxContractedNode + 2: covers every current node AND
  // reserves the slot for the future midpoint m (id = maxContractedNode + 1) so the apply's keys (over
  // h_m, which has m) match these (over the contracted tree, no m) — the packed key is length-dependent.
  let maxNode = 0; for (const v of GetTreeNodes(history.tree)) if (v > maxNode) maxNode = v;
  const scratchLen = maxNode + 2;
  const scratch = new Uint8Array(scratchLen);
  const byContent = new Map<string, { lSide: Real[]; nSide: Real[] }>();
  for (const col of BuildMSA(history)) {
    const nodes = ColumnNodes(col);
    // Skip columns whose edge component is entirely absent (they produce no m-column): m sits on the
    // (l,n) edge, so it is present in an m-column only if l's side and/or n's side reaches the edge.
    // Concretely, m-columns map to contracted columns that contain l, n, or a descendant of l or n.
    // A column with NEITHER endpoint present AND no descendant of either is off the edge entirely;
    // but such a column is on some OTHER subtree hanging off l or n — its message still lands at l/n.
    // We include every column here and let the content lookup (driven by the m-columns) pick the
    // ones actually needed; harmless columns just never get looked up.
    const res = ColumnResidues(col, history.seqs);
    // Prob-space inside + outside passes (rescaled linear space, ZERO per-cell logSumExp/exp/log) —
    // the two stored messages are converted BACK to log space so the apply is unchanged and the
    // result stays bit-parity (~1e-12) with the log-space peel (see reattach-peel-probspace.ts).
    const { down, probExpMap } = insideProbspace(prefels, col, res, logExpMap, A, bs);
    // l's residue mask only when l is PRESENT in this column (else its side is summed out).
    let rootMask: Real[] | undefined;
    const lObs = res.get(l);
    if (nodes.has(l) && lObs !== undefined) {
      const allowed = new Set<number>(prefels.invertedObservationMap.get(lObs) ?? []);
      rootMask = zeros();
      for (let i = 0; i <= A; i++) if (!allowed.has(i)) rootMask[i] = -Infinity;
    }
    const restAtP = outsideProbspaceRestAtP(down, prefels, probExpMap, logExpMap, l, A, bs, rootMask);
    const key = leafKey(col, history.seqs, scratch);   // O(1) packed leaf key (no m present here)
    byContent.set(key, {
      lSide: scaledVecToLog(restAtP.get(n), A),   // l-side message at l's position (l's observation folded in if present)
      nSide: scaledVecToLog(down.get(n), A),      // n-side inside at n's position (n's observation folded in if present)
    });
  }
  return { ell, A, bs, blockMembers, byContent, scratchLen };
}

// ─────────────────────────────────────────────────────────────────────────────
// BMTR whole-tree peel — the branch-axis amortisation of {@link contentKeyedEdgePeel}.
//
// A single BMTR move (\secref{batchreattach}) evaluates N reattachment candidates on N DIFFERENT
// edges of the SAME contracted tree (x pruned, the (i,j,k) path merged).  {@link contentKeyedEdgePeel}
// roots at one edge endpoint and runs a FULL inside+outside sweep per call, so N candidates cost N
// sweeps.  But reversible-Q root invariance means ONE sweep, rooted anywhere, already carries every
// edge's two directional messages: for a tree edge {p,c} (c the child in the fixed rooting),
//   • the c-side message (at c, incl. c's emission)  = down[c]        (the inside CLV)
//   • the p-side message (at p, incl. p's emission)  = restAtP[c] ⊙ emission(p)
// where `restAtP[c]` is the outside message at c's parent p (which by construction EXCLUDES p's own
// emission — a node's emission is only ever in its inside CLV), so p's emission is folded back in.
// In the BMTR contracted tree only LEAVES are observed and a leaf is always a child (degree 1), so
// the emission(p) fold is a no-op in practice; it is applied for completeness (observed-internal
// endpoints).  `forEdge(l,n)` assigns the two messages to `lSide`/`nSide` by orientation, reproducing
// {@link contentKeyedEdgePeel}(contracted,l,n) to prob-space parity (~1e-12) — pinned edge-by-edge by
// `reattach-wholetree-peel.test.ts`, so the entire downstream (`pruneGraftAlignForward`'s `peels`
// seam) is ALREADY validated.

/** A whole-tree content-keyed peel: ONE inside+outside sweep of `history` per column, from which
 *  `forEdge(l,n)` derives the per-edge {@link ContentKeyedEdgePeel} every BMTR candidate needs. */
export interface ContentKeyedWholeTreePeel {
  A: number;
  bs: number;
  blockMembers: number[][];
  scratchLen: number;
  /** The per-edge {@link ContentKeyedEdgePeel} for edge (l,n) — bit-parity with a direct
   *  {@link contentKeyedEdgePeel}(history, l, n) call (so `pruneGraftAlignForward`'s `peels` seam is
   *  unchanged).  Throws if (l,n) is not a tree edge of `history`. */
  forEdge(l: Node, n: Node): ContentKeyedEdgePeel;
}

/** Peel the WHOLE contracted tree ONCE (rooted at the max-id node), storing every edge's two
 *  directional messages content-keyed — the branch-axis amortisation for BMTR.  See the block comment
 *  above.  `forEdge` reads them back into the per-edge {@link ContentKeyedEdgePeel} shape. */
export function contentKeyedWholeTreePeel(history: History, rateMatrix: RateMatrix): ContentKeyedWholeTreePeel {
  let root = 0; for (const v of GetTreeNodes(history.tree)) if (v > root) root = v;
  const prefels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, root);
  const { blockMembers, blockSize: bs, parentToChildrenMap, branchMatrixLogExponentials } = prefels;
  const A = rateMatrix.getSize() - 1;
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) {
    const bk = makeBranchKey(p, c);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    logExpMap.set(bk, (branchMatrixLogExponentials.get(bk) as any).map((mm: any) => mm.toArray() as number[][]));
  }
  // R-rooted parent map (which endpoint of an edge is the child c).
  const parentOf = new Map<Node, Node>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) parentOf.set(c, p);
  const scratchLen = root + 2;   // same length rule as contentKeyedEdgePeel (reserves m's slot)
  const scratch = new Uint8Array(scratchLen);
  const zeros = (): Real[] => new Array<Real>(A + 1).fill(0);

  // byEdge[branchKey][contentKey] = the two messages, tagged with the R-child so `forEdge` can orient.
  const byEdge = new Map<BranchKey, Map<string, { childMsg: Real[]; parentMsg: Real[]; child: Node }>>();
  for (const bk of history.tree) byEdge.set(bk, new Map());

  for (const col of BuildMSA(history)) {
    const nodes = ColumnNodes(col);
    const res = ColumnResidues(col, history.seqs);
    // Per-node emission mask (present & observed only) — a no-op (all-ones) for absent / unobserved.
    const emissionMask = (v: Node): Real[] | undefined => {
      if (!nodes.has(v)) return undefined;
      const obs = res.get(v);
      if (obs === undefined) return undefined;
      const allowed = new Set<number>(prefels.invertedObservationMap.get(obs) ?? []);
      const mask = zeros();
      for (let i = 0; i <= A; i++) if (!allowed.has(i)) mask[i] = -Infinity;
      return mask;
    };
    // ONE inside + ONE outside sweep (rooted at R).  rootMask undefined: R's own emission (if any) is
    // folded back per-edge via emission(p).
    const { down, probExpMap } = insideProbspace(prefels, col, res, logExpMap, A, bs);
    const restAtP = outsideProbspaceRestAtP(down, prefels, probExpMap, logExpMap, root, A, bs, undefined);
    const key = leafKey(col, history.seqs, scratch);
    for (const bk of history.tree) {
      const [a, b] = parseBranch(bk);
      const c = parentOf.get(b) === a ? b : a;    // the R-child of this edge
      const p = c === a ? b : a;                   // the R-parent
      const childMsg = scaledVecToLog(down.get(c), A);   // at c, incl. c's emission (inside)
      const parentMsg = scaledVecToLog(restAtP.get(c), A);   // at p, EXCLUDING p's own emission
      const pMask = emissionMask(p);
      if (pMask !== undefined) for (let s = 0; s <= A; s++) parentMsg[s] += pMask[s];   // fold p's emission
      byEdge.get(bk)!.set(key, { childMsg, parentMsg, child: c });
    }
  }

  const forEdge = (l: Node, n: Node): ContentKeyedEdgePeel => {
    const bk = makeBranchKey(l, n);
    const ell = history.branchLength.get(bk);
    if (ell === undefined) throw new Error(`contentKeyedWholeTreePeel.forEdge: edge (${l},${n}) absent`);
    const em = byEdge.get(bk)!;
    const byContent = new Map<string, { lSide: Real[]; nSide: Real[] }>();
    for (const [key, { childMsg, parentMsg, child }] of em) {
      // lSide = the message at l's endpoint (incl. l's emission); nSide = at n's endpoint.
      const lSide = l === child ? childMsg : parentMsg;
      const nSide = n === child ? childMsg : parentMsg;
      byContent.set(key, { lSide, nSide });
    }
    return { ell, A, bs, blockMembers, byContent, scratchLen };
  };
  return { A, bs, blockMembers, scratchLen, forEdge };
}

/**
 * P3 — the SAMPLED-midpoint per-column PSWM `seqm` for split history `h_m` (node `m` spliced onto
 * edge (l,n) of `contracted` at fraction `u` from l), computed from ONE peel of the contracted tree.
 *
 * BIT-FOR-BIT equal to `logHistoryRootPSWM(h_m, m, rateMatrix)` — same #columns, SAME ORDER (that of
 * `BuildMSA(h_m)` filtered to m-present, exactly as `logRootProfile` iterates), same per-column values
 * (to ~1e-12; a peel-vs-repeel Felsenstein round-off residual, no algebraic difference).  Handles the
 * gapped `[lm-]` / `[-mn]` and all-match `[lmn]` m-columns (see the block comment above).
 *
 * The peel is over the CONTRACTED tree, so it is done ONCE per edge and REUSED across split fractions
 * u AND across sampled midpoints on the same edge; only the two u-dependent matrix propagations rerun.
 */
export function midpointColumnPSWMForSplit(
  contracted: History, l: Node, n: Node, m: Node, h_m: History, u: Real, rateMatrix: RateMatrix,
): LogProfile {
  return midpointColumnPSWMForSplitFromPeel(contentKeyedEdgePeel(contracted, l, n, rateMatrix), m, h_m, u, rateMatrix);
}

/** As {@link midpointColumnPSWMForSplit} but from a pre-computed {@link contentKeyedEdgePeel} — the
 *  edge peel is reused; only the u-dependent propagation + the m-column mapping run per split. */
export function midpointColumnPSWMForSplitFromPeel(
  peel: ContentKeyedEdgePeel, m: Node, h_m: History, u: Real, rateMatrix: RateMatrix,
): LogProfile {
  const { ell, A, bs, blockMembers, byContent, scratchLen } = peel;
  const halfL = logExpMatrixBlocks(rateMatrix, u * ell);          // l-side: propagate u·ℓ
  const halfN = logExpMatrixBlocks(rateMatrix, (1 - u) * ell);    // n-side: propagate (1−u)·ℓ
  const zeros = (): Real[] => new Array<Real>(A + 1).fill(0);
  const scratch = new Uint8Array(scratchLen);   // SAME length as the peel's ⇒ matching packed keys
  const out: LogProfile = [];
  for (const col of BuildMSA(h_m)) {
    if (!ColumnNodes(col).has(m)) continue;   // logRootProfile skips columns without the root (=m)
    // m-column with m removed = the mapped contracted column (the linchpin); m is internal ⇒
    // `leafKey` auto-excludes it, so the same packed key indexes the peel's messages.
    const msgs = byContent.get(leafKey(col, h_m.seqs, scratch));
    // A pure m-insertion (both sides absent) misses the map; m's CLV = zeros.
    const lSide = msgs?.lSide ?? zeros();
    const nSide = msgs?.nSide ?? zeros();
    // Prob-space pullUp of the two log messages (mul-add, no per-cell logSumExp) — bit-parity (~1e-12).
    const lAtM = pullUpLogViaProb(halfL, lSide, blockMembers, A, bs);
    const nAtM = pullUpLogViaProb(halfN, nSide, blockMembers, A, bs);
    const prof = new Array<Real>(A + 1);
    for (let s = 0; s <= A; s++) prof[s] = lAtM[s] + nAtM[s];   // WITHOUT the root prior logπ (as logHistoryRootPSWM)
    out.push(prof);
  }
  return out;
}

/** Midpoint PSWM at split `u` from a reused {@link EdgePeel} — the cheap per-try step (two exps +
 *  a pullUp per column).  Bit-identical to {@link midpointColumnPSWM} (parity-pinned). */
export function midpointPSWMFromPeel(peel: EdgePeel, u: Real, rateMatrix: RateMatrix): LogProfile {
  const { ell, A, bs, blockMembers } = peel;
  const halfL = logExpMatrixBlocks(rateMatrix, u * ell);          // l-side: propagate u·ℓ
  const halfN = logExpMatrixBlocks(rateMatrix, (1 - u) * ell);    // n-side: propagate (1−u)·ℓ
  const out: LogProfile = [];
  for (const { lSide, nSide } of peel.cols) {
    const lAtM = pullUp(halfL, lSide, blockMembers, A, bs);
    const nAtM = pullUp(halfN, nSide, blockMembers, A, bs);
    // The CLV at m — product of the two directional messages — WITHOUT the root prior logπ.
    const prof = new Array<Real>(A + 1);
    for (let s = 0; s <= A; s++) prof[s] = lAtM[s] + nAtM[s];
    out.push(prof);
  }
  return out;
}

/** The column-marginal log-likelihood implied by a midpoint profile (logSumExp over states) —
 *  a convenience for tests/consumers that want the per-column evidence at m. */
export function columnProfileLogEvidence(profile: Real[]): Real { return logSumExp(profile); }

/** Insert an all-match midpoint m on edge (l,n) of `contracted` at fraction u from l (l_lm=u·ℓ),
 *  m mirroring l (l→m all-match, m→n inherits l→n) — the same split {@link midpointColumnPSWM}
 *  and buildCarriedHPrime assume.  Returns the split history + m's node id. */
function allMatchSplit(contracted: History, l: Node, n: Node, u: Real): { hm: History; m: Node } {
  const ell = contracted.branchLength.get(makeBranchKey(l, n));
  if (ell === undefined) throw new Error(`allMatchSplit: edge (${l},${n}) absent`);
  const msa = BuildMSA(contracted);
  const aLN = GetPair(msa, l, n);                    // m→n inherits l→n
  const seqLenL = contracted.seqLen.get(l) ?? 0;
  const idPairs: [number, number][] = [];
  for (let p = 0; p < seqLenL; p++) idPairs.push([p, p]);
  const aLM = new PairwiseAlignment(idPairs, seqLenL, seqLenL);   // l→m all-match
  const m = Math.max(...GetTreeNodes(contracted.tree)) + 1;
  const hm = SplitBranch(l, m, n, contracted, u * ell, (1 - u) * ell, seqLenL, aLM, aLN, `m${m}`);
  return { hm, m };
}

/**
 * The **deferred-pendant marginal reattachment weight** `W(l,n)` (M3, BMTR marginal path,
 * doc/archive/batched-multitry-reattachment.md) — the whole-history log-density of grafting the
 * pruned subtree `hx` onto edge (l,n) at split `u` with pendant length `l_mx`, **marginalised
 * over the pendant alignment φ_mx** (i.e. NOT sampling the pendant), computed from ONE peel of
 * the contracted tree:
 *
 *   logW  = getLogForward                        (a) m-present cols' sub via m's PSWM + (b) x-insert
 *                                                     cols' sub + the (m,x) pendant indel — MARGINAL over φ_mx
 *         + Σ_{cols invisible to both m,x} logSub (c) the substitution getLogForward can't see
 *                                                     (contracted cols where l — hence m — is absent)
 *         + logIndel(h_m)                          the indel of every branch EXCEPT the pendant
 *
 *   deferredWeight = logW − tkf92RootLengthLogProb(Lm)      ← the value to USE (see below)
 *
 * `deferredWeight` is the EXACT pendant marginal `logSumExp_{DISTINCT φ_mx} logTarget(H'(l,n,φ_mx))`
 * (two independent machine-precision gates: `reattach-marginal-weight.test.ts` vs the brute-force
 * marginal, 7e-15; `deferred-reattach-weight-identity.test.ts` vs `reattachMTM`'s ACTUAL per-candidate
 * weight `logLHPrime − logProbAlignFwd`, 1.4e-14).  The single correction is `G = tkf92RootLengthLogProb(Lm)`,
 * m's TKF92 length prior: `getLogForward`'s joint pendant HMM double-counts m's generation, which the
 * sampled-midpoint terms of `reattachMTM` already carry, so it is SUBTRACTED.  (`logW` alone — no G — is
 * the joint-HMM value; the earlier "near-constant baseline offset ~3.5 nat" was NOT a real term, it was
 * an alignment DOUBLE-COUNTING bug in the oracle's enumeration, now fixed by deduping to distinct
 * alignments.  `Lm` = m's column count, = seqm.length for the all-match midpoint.)
 *
 * ── Relation to `reattachMTM` (the DB-exact move) ──
 * `mcmc-runner.ts:reattachWeight` computes the SAME per-candidate weight but by SAMPLING one pendant:
 * `logLHPrime − logProbAlignFwd`, which is φ-INDEPENDENT given the midpoint and equals `deferredWeight`
 * exactly.  So the deferred move uses `deferredWeight` (+ the lifts − mid − q `reattachMTM` computes),
 * scoring the pendant by its marginal instead of sampling it, and sampling the winner's pendant only
 * (an exact single-branch alignment Gibbs).  DB is INHERITED from `reattachMTM` (`\secref{deferredpendant}`).
 *
 * SCOPE: `Lm`/m-presence assume the ALL-MATCH midpoint (m = l).  The move samples the midpoint, so the
 * gapped/degenerate case (m's columns ≠ all-match) still needs the P3 m-presence generalisation.
 */
export async function marginalReattachWeight(
  contracted: History, hx: History, l: Node, n: Node, x: Node, u: Real, l_mx: Real, params: TKF92Params,
): Promise<{ logW: Real; deferredWeight: Real; getLogForward: Real; logIndelRest: Real; mInvisibleSub: Real }> {
  const [w] = await marginalReattachWeightsForEdge(contracted, hx, l, n, x, [{ u, l_mx }], params);
  return w;
}

/** One externally-supplied coordinate try: the split fraction `u` (l_lm = u·ℓ_ln) and the pendant
 *  length `l_mx`.  (ρ / dated-clock coordinates ride here in the Mode-2 extension — named-deferred.) */
export interface CoordinateTry { u: Real; l_mx: Real; }

/**
 * M4 — the EXTERNAL coordinate-proposal seam.  Evaluate {@link marginalReattachWeight} for a LIST
 * of `(u, l_mx)` tries on ONE edge (l,n), supplied from OUTSIDE (uniform / likelihood / a neural
 * kernel), reusing a SINGLE peel of the contracted tree.  This is the coordinate-axis analogue of
 * the branch-axis `attachmentPolicy.candidateScorer` seam (`priors.ts:AttachScorerCtx`): the kernel
 * does NOT bake in how the tries are chosen, and the external proposer reads the SAME peeled
 * quantities the weight uses (via {@link peelEdge} / {@link midpointPSWMFromPeel}) WITHOUT encoding
 * or re-running the peel — the user's requirement, and the consistency `reattachMTM` needs too
 * (its `attach` policy scores the branch, this scores the coordinate).
 *
 * The u-INDEPENDENT work (the edge peel + x's PSWM + the m-invisible substitution) is done ONCE;
 * each try costs only a two-matrix propagation + one pendant Forward + one logIndel(h_m).  See
 * {@link marginalReattachWeight} for the DB firewall — every returned `logW` is a proposal weight.
 */
export async function marginalReattachWeightsForEdge(
  contracted: History, hx: History, l: Node, n: Node, x: Node, coords: CoordinateTry[], params: TKF92Params,
): Promise<{ logW: Real; deferredWeight: Real; getLogForward: Real; logIndelRest: Real; mInvisibleSub: Real }[]> {
  // ── u-independent, computed ONCE ──
  const peel = peelEdge(contracted, l, n, params.sub);               // the reusable edge peel
  const seqx = logHistoryRootPSWM(hx, x, params.sub);               // x's PSWM (pendant descendant)
  // (c) m-and-x-invisible substitution: contracted cols where l (hence all-match m) is absent are
  // unreachable by the pendant Forward; their sub is the contracted-tree column likelihood.
  const root = Math.max(...GetTreeNodes(contracted.tree));
  const pf = precomputeFelsensteinParams(params.sub, contracted.branchLength, contracted.tree, root);
  let mInvisibleSub = 0;
  for (const col of BuildMSA(contracted)) {
    const nodes = ColumnNodes(col);
    if (nodes.has(l) || !nodes.has(root)) continue;
    mInvisibleSub += ColumnLogProb(ColumnResidues(col, contracted.seqs), col, contracted.tree, pf, root);
  }
  const comp = makeTKFLogLikelihoodComponents(params);

  // ── per external coordinate try ──
  const out: { logW: Real; deferredWeight: Real; getLogForward: Real; logIndelRest: Real; mInvisibleSub: Real }[] = [];
  for (const { u, l_mx } of coords) {
    // (a)+(b) getLogForward — m's PSWM at split u (cheap propagation of the reused peel), aligned to
    // seqx over the (m,x) branch under a FULL envelope ([[no-band-for-hard-alignments]]).
    const seqm = midpointPSWMFromPeel(peel, u, params.sub);
    const jointHMM = new TKF92JointPairHMM(params, l_mx);
    const nStates = jointHMM.getLogTransitionMatrix().length;
    const getLogForward = smideProbspaceLogForward(
      jointHMM, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates));
    // non-pendant indel = logIndel of the contracted tree split at m (u-dependent split lengths).
    const { hm } = allMatchSplit(contracted, l, n, u);
    const logIndelRest = comp(hm).logIndel;
    const logW = getLogForward + mInvisibleSub + logIndelRest;
    // `deferredWeight` = reattachMTM's EXACT per-candidate pendant-marginal weight
    // (logLHPrime − logProbAlignFwd), matched to 1.4e-14 by `deferred-reattach-weight-identity.test.ts`.
    // It is `logW − G`, G = m's TKF92 length prior (Lm = seqm.length for the all-match midpoint): the
    // joint pendant HMM's m-generation double-counts m's length prior, which the sampled-midpoint terms
    // already carry, so it is subtracted.  (The `logW`-vs-₂F₁-alignment-marginal offset is a SEPARATE
    // state-path augmentation ~0.05 nat that cancels here because both sides use the odds getLogForward.)
    const deferredWeight = logW - tkf92RootLengthLogProb(seqm.length, params.indel);
    out.push({ logW, deferredWeight, getLogForward, logIndelRest, mInvisibleSub });
  }
  return out;
}

/**
 * The deferred-pendant weight for a GIVEN split history `h_m` — the general (SAMPLED-midpoint) form.
 *
 * The move samples the midpoint path (a triad-HMM proposal), which fixes m's ACTUAL column set — not
 * the all-match-to-l stub {@link marginalReattachWeight} assumes.  This scores the pendant marginal for
 * m's real columns in `h_m` (m present, x NOT yet attached):
 *
 *   deferredWeight = getLogForward(seqm=RootPSWM(h_m,m) vs seqx)      (a)+(b) sub of m/x cols + pendant indel
 *                  + Σ_{h_m cols where m absent & root present} logSub (c) the m-and-x-invisible substitution
 *                  + logIndel(h_m)                                     non-pendant indel
 *                  − tkf92RootLengthLogProb(Lm)                        − m's length prior (joint-HMM m-generation)
 *
 * This equals `reattachMTM`'s per-candidate weight `logLHPrime − logProbAlignFwd` at the SAME sampled
 * midpoint — including gapped/degenerate midpoints — gated by `deferred-reattach-weight-identity-gapped`.
 * (For the all-match midpoint, {@link marginalReattachWeight} is the peel-reuse fast path giving the same
 * value; this form re-peels `h_m` per candidate — correctness first; peel-reuse for sampled midpoints is
 * a later optimisation.)
 */
export async function deferredReattachWeightFromSplit(
  h_m: History, hx: History, m: Node, x: Node, l_mx: Real, params: TKF92Params,
): Promise<{ deferredWeight: Real; logW: Real; getLogForward: Real; logIndelRest: Real; mInvisibleSub: Real }> {
  const [w] = await batchedDeferredWeights([{ h_m, l_mx }], hx, m, x, params);
  return w;
}

/** The pendant-Forward-INDEPENDENT part of the deferred weight for a split `h_m`: m's PSWM `seqm`
 *  (the ancestor for the batched Forward), the m-invisible substitution, the non-pendant indel, and
 *  m's length `Lm`.  Cheap (a peel + a few column evals + the indel probs) — separated from the
 *  O(L·Ly) pendant Forward so the Forwards can be BATCHED across candidates (Phase B). */
/** Shared per-candidate-batch context for the deferred move (Stage 5 amortisation): every candidate
 *  (AND the home) is a degree-2 midpoint split of the SAME `contracted` tree, so `logIndel(contracted)`
 *  (`baseIndel`) is computed ONCE and each candidate pays only the O(L) split delta
 *  ({@link computeLogIndelSplitDelta}) instead of a whole-tree O(nodes·L) recompute (was ~33% of Phase A).
 *  `untempered` MUST be the temp-1 params `makeTKFLogLikelihoodComponents` uses; `baseIndel =
 *  computeLogIndel(contracted, untempered)`.  (seqm amortisation via a shared peel is a named follow-on.) */
export interface DeferredPrepShared {
  contracted: History; baseIndel: Real; untempered: TKF92Params;
  // Stage-5 seqm amortisation: ONE whole-tree inside+outside peel of the shared contracted tree.  Each
  // candidate's seqm = midpointColumnPSWMForSplitFromPeel(wholePeel.forEdge(l,n), …) is O(1) — the sweep
  // is done ONCE per fwd/rev batch and `forEdge` just reads back the two directional messages, vs the old
  // per-EDGE re-peel that cost O(distinct target edges) sweeps (⇒ per-move cost scaled with the number of
  // DISTINCT candidate edges, i.e. ~linearly in N for a uniform trial set).  `forEdge` is reference-exact
  // vs `logHistoryRootPSWM` — pinned by `reattach-wholetree-peel.test.ts` incl. the deep, non-uniform-π
  // `DNA-deep-skewedπ` case (the earlier "forEdge outside message is buggy" note was a false alarm; the
  // skip it blamed is a provably-correct perf optimisation — see that test's header).
  wholePeel?: ContentKeyedWholeTreePeel; rateMatrix?: RateMatrix;
  // mInvisibleSub amortisation: a shared Felsenstein precompute of the contracted tree + a leaf-content
  // memo of per-column probs, so the m-absent (single-sided) columns are peeled ONCE across the batch
  // rather than a per-candidate `precomputeFelsensteinParams` + peel (the residual per-N scaling).
  contractedPf?: PrecomputedFelsensteinParams; contractedRoot?: Node;
  contractedColProb?: Map<string, Real>; contractedScratch?: Uint8Array;
}

export function deferredWeightPrep(
  h_m: History, m: Node, params: TKF92Params, shared?: DeferredPrepShared,
): { seqm: LogProfile; mInvisibleSub: Real; logIndelRest: Real; Lm: number } {
  // seqm: ONE shared whole-tree peel + O(1) per-candidate `forEdge` + sampled-midpoint combine (Stage 5),
  // else a full per-candidate re-peel.  `forEdge(l,n)` is a bit-exact (~1e-9) drop-in for the single-edge
  // `contentKeyedEdgePeel(contracted,l,n)` this used to build per edge — same seqm, O(1) instead of a sweep.
  let seqm: LogProfile;
  if (shared?.wholePeel && shared.rateMatrix) {
    const nbrs: Node[] = [];
    for (const bk of h_m.tree) { const [u, v] = parseBranch(bk); if (u === m) nbrs.push(v); else if (v === m) nbrs.push(u); }
    if (nbrs.length === 2) {
      const [l, n] = nbrs;
      const ellLm = h_m.branchLength.get(makeBranchKey(l, m))!;
      const ellMn = h_m.branchLength.get(makeBranchKey(m, n))!;
      seqm = midpointColumnPSWMForSplitFromPeel(shared.wholePeel.forEdge(l, n), m, h_m, ellLm / (ellLm + ellMn), shared.rateMatrix);
    } else {
      seqm = logHistoryRootPSWM(h_m, m, params.sub);
    }
  } else {
    seqm = logHistoryRootPSWM(h_m, m, params.sub);
  }
  // mInvisibleSub = Σ substitution log-prob of the columns where m is ABSENT (m-present columns are
  // scored by the pendant Forward).  An m-absent column is provably SINGLE-SIDED w.r.t. the (l,n)
  // split edge — a residue present on both sides would have m as its MRCA ⇒ m present — so its
  // Felsenstein peel never traverses m's sub-branches and equals the CONTRACTED-tree peel BIT-FOR-BIT.
  // With `shared` we therefore precompute the contracted per-column probs ONCE (keyed by leaf content)
  // and look each column up (O(L) per candidate), instead of a per-candidate `precomputeFelsensteinParams`
  // + peel (the ~O(branches·A³) expm that made the deferred cost scale with N).
  const root = Math.max(...GetTreeNodes(h_m.tree));
  let mInvisibleSub = 0;
  if (shared?.contractedPf && shared.contractedColProb && shared.contractedScratch && shared.contractedRoot !== undefined) {
    for (const col of BuildMSA(h_m)) {
      const nodes = ColumnNodes(col);
      if (nodes.has(m) || !nodes.has(root)) continue;   // m present ⇒ pendant Forward; keep the EXACT m-filter
      // A single-sided m-absent column ⇒ its peel is identical on the contracted tree; memoise by leaf
      // content across the whole fwd/rev batch and compute (once) via the SHARED contracted precompute.
      const key = columnLeafKeyPacked(col, h_m.seqs, shared.contractedScratch);
      let v = shared.contractedColProb.get(key);
      if (v === undefined) {
        v = ColumnLogProb(ColumnResidues(col, h_m.seqs), col, shared.contracted.tree, shared.contractedPf, shared.contractedRoot);
        shared.contractedColProb.set(key, v);
      }
      mInvisibleSub += v;
    }
  } else {
    const pf = precomputeFelsensteinParams(params.sub, h_m.branchLength, h_m.tree, root);
    for (const col of BuildMSA(h_m)) {
      const nodes = ColumnNodes(col);
      if (nodes.has(m) || !nodes.has(root)) continue;   // m present ⇒ scored by the pendant Forward
      mInvisibleSub += ColumnLogProb(ColumnResidues(col, h_m.seqs), col, h_m.tree, pf, root);
    }
  }
  const logIndelRest = shared
    ? shared.baseIndel + computeLogIndelSplitDelta(shared.contracted, h_m, m, shared.untempered)
    : makeTKFLogLikelihoodComponents(params)(h_m).logIndel;
  return { seqm, mInvisibleSub, logIndelRest, Lm: h_m.seqLen.get(m) ?? seqm.length };
}

/** The N pendant marginals `getLogForward` for a shared descendant `seqx` (the pruned subtree x — the
 *  SAME across all candidates) against N varying ancestors `seqms` over branches `l_mxs`.  The Phase-B
 *  batch point: the descendant is computed once, and the Forwards are the batchable work.  Default: the
 *  TS reference loop (correct; the parity oracle for the WASM/GPU batched dispatch).  A `batchImpl` may
 *  route to `smideForwardScalarBatchedWebGPU` (inc-5) — one dispatch, shared descendant, length-bucketed. */
export type BatchForwardImpl = (seqms: LogProfile[], seqx: LogProfile, l_mxs: Real[], params: TKF92Params) => Promise<Real[]>;

const tsBatchForward: BatchForwardImpl = async (seqms, seqx, l_mxs, params) => seqms.map((seqm, k) => {
  const hmm = new TKF92JointPairHMM(params, l_mxs[k]);
  const nStates = hmm.getLogTransitionMatrix().length;
  return smideProbspaceLogForward(hmm, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates));
});

/**
 * Batched deferred weights (Phase B): score N candidate splits `{h_m, l_mx}` (SHARED pruned subtree
 * `hx`, attachment node `m`, descendant `x`) by the pendant marginal, computing the N pendant Forwards
 * in ONE batch (`batchImpl`) with the descendant `seqx` shared.  Bit-identical to N calls of
 * {@link deferredReattachWeightFromSplit} (parity-pinned by `batched-deferred-weights.test.ts`).
 */
export async function batchedDeferredWeights(
  splits: { h_m: History; l_mx: Real }[], hx: History, m: Node, x: Node, params: TKF92Params,
  batchImpl: BatchForwardImpl = tsBatchForward, shared?: DeferredPrepShared,
): Promise<{ deferredWeight: Real; logW: Real; getLogForward: Real; logIndelRest: Real; mInvisibleSub: Real }[]> {
  const seqx = logHistoryRootPSWM(hx, x, params.sub);            // SHARED descendant — computed ONCE
  const preps = splits.map(s => deferredWeightPrep(s.h_m, m, params, shared));
  const getLogForwards = await batchImpl(preps.map(p => p.seqm), seqx, splits.map(s => s.l_mx), params);
  return preps.map((p, k) => {
    const getLogForward = getLogForwards[k];
    const logW = getLogForward + p.mInvisibleSub + p.logIndelRest;
    const deferredWeight = logW - tkf92RootLengthLogProb(p.Lm, params.indel);
    return { deferredWeight, logW, getLogForward, logIndelRest: p.logIndelRest, mInvisibleSub: p.mInvisibleSub };
  });
}
