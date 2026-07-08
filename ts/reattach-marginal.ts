/**
 * Midpoint-node PSWM from ONE inside–outside peel (P2 of the BMTR marginal build,
 * doc/plans/batched-multitry-reattachment.md).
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
import { Node, BranchKey, makeBranchKey } from './tree';
import { History, BuildMSA } from './history';
import { ColumnResidues } from './msa';
import { LogProfile } from './felsenstein';
import { precomputeFelsensteinParams, computeFelsensteinMatrix } from './felsenstein';
import { RateMatrix } from './submat';
import { insideOutsideMessages, pullUp, logExpMatrixBlocks } from './carried-clv';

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
  const ell = history.branchLength.get(makeBranchKey(l, n));
  if (ell === undefined) throw new Error(`midpointColumnPSWM: edge (${l},${n}) absent`);
  // Root the peel at l: then n is l's child, `down[n]` = n-side inside, `restAtP[n]` = the
  // l-side message at l's position (l's other subtrees + l's own observation via the root).
  const prefels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, l);
  const { blockMembers, blockSize: bs, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials } = prefels;
  const A = rateMatrix.getSize() - 1;

  // The shared pass wants a Map<BranchKey, number[][][]> of edge log-exp matrices.
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) {
    const bk = makeBranchKey(p, c);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    logExpMap.set(bk, (branchMatrixLogExponentials.get(bk) as any).map((mm: any) => mm.toArray() as number[][]));
  }
  // Split-length propagation matrices (per (edge,u); cheap, one exp each side).
  const halfL = logExpMatrixBlocks(rateMatrix, u * ell);          // l-side: propagate u·ℓ
  const halfN = logExpMatrixBlocks(rateMatrix, (1 - u) * ell);    // n-side: propagate (1−u)·ℓ

  const msa = BuildMSA(history);
  const out: LogProfile = [];
  for (const col of msa) {
    if (!col.has(l)) continue;   // m mirrors l ⇒ present iff l present (matches logHistoryRootPSWM(split,m))
    const res = ColumnResidues(col, history.seqs);
    const alpha = computeFelsensteinMatrix(prefels, col, res);
    const down = new Map<Node, Real[]>();
    for (const vn of postorderNodes) down.set(vn, alpha[vn]);
    // Root mask for the leaf-root case (l observed): 0 on observed states, −∞ elsewhere.
    let rootMask: Real[] | undefined;
    const lObs = res.get(l);
    if (lObs !== undefined) {
      const allowed = new Set<number>(prefels.invertedObservationMap.get(lObs) ?? []);
      rootMask = new Array<Real>(A + 1).fill(0);
      for (let i = 0; i <= A; i++) if (!allowed.has(i)) rootMask[i] = -Infinity;
    }
    const { restAtP } = insideOutsideMessages(down, prefels, logExpMap, l, blockMembers, A, bs, rootMask);
    const lSide = restAtP.get(n) ?? new Array<Real>(A + 1).fill(0);   // l-side message at l's position
    const nSide = down.get(n) ?? new Array<Real>(A + 1).fill(0);      // n-side inside at n
    const lAtM = pullUp(halfL, lSide, blockMembers, A, bs);
    const nAtM = pullUp(halfN, nSide, blockMembers, A, bs);
    // The ROOT PROFILE at m (what logHistoryRootPSWM returns) is the CLV at m — the product of
    // m's two directional messages — WITHOUT the root prior logπ (π is applied only when the
    // profile is summed to a total likelihood, e.g. in the pendant Forward's emission).
    const prof = new Array<Real>(A + 1);
    for (let s = 0; s <= A; s++) prof[s] = lAtM[s] + nAtM[s];
    out.push(prof);
  }
  return out;
}

/** The column-marginal log-likelihood implied by a midpoint profile (logSumExp over states) —
 *  a convenience for tests/consumers that want the per-column evidence at m. */
export function columnProfileLogEvidence(profile: Real[]): Real { return logSumExp(profile); }
