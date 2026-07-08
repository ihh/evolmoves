/**
 * Felsenstein per-node column MARGINALS — the inside×outside message-passing exposed at EVERY node.
 *
 * This is Increment 1 of the "reproduce the Felsenstein likelihood with neural tree message-passing" build
 * (`doc/proposals/reproduce-felsenstein-tree-mp.md`): the EXACT log-semiring inside+outside pass, expressed so
 * every node's readout is the full column likelihood.  It is the reference (R²=1) anchor the neural tree
 * message-passing must reproduce — NOT a neural achievement itself (it is pure Felsenstein: the only
 * nonlinearity is `logSumExp`, no activations, no learnable weights).  Rung 0 of the ladder sits exactly here.
 *
 * The inside CLV is `computeFelsensteinMatrix` (α_v).  The outside CLV β_v is the standard preorder pass built
 * from the SAME `pullUp` log-semiring edge transform, with β carrying the root prior (β_root = logπ, and if the
 * `nodes[last]` rooting picks a LEAF root, β_root also carries that leaf's observed residue).  The
 * parent→child outside message uses the REVERSED edge; for a reversible Q, logP[i][j] = logP[j][i] + logπ[j] −
 * logπ[i], so it is `logπ + pullUp(logP, rest − logπ)`.  Then the per-node marginal is
 *
 *     γ_v[i] = α_v[i] + β_v[i],     logSumExp_i γ_v[i] == ColumnLogProb  for EVERY present node v,
 *
 * i.e. rooting the (reversible) tree at any node gives the same likelihood.  The identity holds only on nodes
 * PRESENT in the column's induced subtree (a gapped column skips absent nodes, `felsenstein.ts:263`).
 */
import * as math from 'mathjs';
import { Real } from './mathutil';
import { Node, BranchKey, makeBranchKey } from './tree';
import { MSAColumn } from './msa';
import { NodeSymMap } from './sequence';
import { PrecomputedFelsensteinParams, computeFelsensteinMatrix } from './felsenstein';
import { insideOutsideMessages } from './carried-clv';

/** Log-space neutral (all-zeros = all-ones in probability) message of width A+1. */
function zeros(A: number): Real[] { return new Array<Real>(A + 1).fill(0); }

/** `prefels.branchMatrixLogExponentials` holds mathjs `Matrix[]` (per block); `pullUp` wants plain
 *  `number[][][]`.  Convert once per edge (no re-exponentiation — just `.toArray()` the existing log-matrices). */
function edgeLogExpGetter(prefels: PrecomputedFelsensteinParams): (bk: BranchKey) => number[][][] {
  const cache = new Map<BranchKey, number[][][]>();
  return (bk: BranchKey): number[][][] => {
    let e = cache.get(bk);
    if (e === undefined) {
      e = (prefels.branchMatrixLogExponentials.get(bk) as unknown as math.Matrix[]).map(m => m.toArray() as number[][]);
      cache.set(bk, e);
    }
    return e;
  };
}

/**
 * Per-node column marginals γ_v for one MSA column — one length-(A+1) log-vector per PRESENT node.
 * `logSumExp_i γ_v[i]` equals the column log-likelihood at every present node (the reproduction anchor).
 * `root` must be the SAME root the caller scores `ColumnLogProb`/`computeLogSub` against (root-invariant for
 * reversible Q, but the induced-subtree bookkeeping uses it).  `A = sub.getSize() - 1`.
 */
export function computeColumnNodeMarginals(
  prefels: PrecomputedFelsensteinParams, msaColumn: MSAColumn, colResidues: NodeSymMap, root: Node, A: number,
): Map<Node, Real[]> {
  const alpha = computeFelsensteinMatrix(prefels, msaColumn, colResidues);   // inside CLV per node
  const { logPi, blockMembers, blockSize: bs, postorderNodes, parentToChildrenMap, invertedObservationMap } = prefels;
  const logExp = edgeLogExpGetter(prefels);

  // Outside pass via THE shared inside–outside primitive (carried-clv `insideOutsideMessages`) — no second
  // implementation.  It returns `aOut[v]` (the node outside WITHOUT logπ); the standard node outside is
  // β_v = logπ + aOut[v], so the marginal is γ_v = logπ + α_v + aOut[v].  `rootMask` seeds aOut[root]: an
  // internal root ⇒ zeros (β_root = logπ); a LEAF root ⇒ 0 on the observed augmented states, −∞ elsewhere
  // (β_root = logπ restricted to the observed residue), matching `computeFelsensteinMatrix`'s leaf init.
  const down = new Map<Node, Real[]>();
  for (const v of postorderNodes) down.set(v, alpha[v]);
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of parentToChildrenMap) for (const c of kids) { const bk = makeBranchKey(p, c); logExpMap.set(bk, logExp(bk)); }
  let rootMask: Real[] | undefined;
  const rootObs = colResidues.get(root);
  if (rootObs !== undefined) {
    const allowed = new Set<number>(invertedObservationMap.get(rootObs) ?? []);
    rootMask = new Array<Real>(A + 1).fill(0);
    for (let i = 0; i <= A; i++) if (!allowed.has(i)) rootMask[i] = -Infinity;
  }
  const { aOut } = insideOutsideMessages(down, prefels, logExpMap, root, blockMembers, A, bs, rootMask);

  // γ_v = logπ + α_v + aOut[v], present nodes only.
  const gamma = new Map<Node, Real[]>();
  for (const v of postorderNodes) {
    if (!msaColumn.has(v)) continue;
    const ov = aOut.get(v);
    if (ov === undefined) continue;
    const av = alpha[v];
    const g = new Array<Real>(A + 1);
    for (let i = 0; i <= A; i++) g[i] = logPi[i] + av[i] + ov[i];
    gamma.set(v, g);
  }
  return gamma;
}
