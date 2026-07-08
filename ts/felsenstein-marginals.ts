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
import { pullUp } from './carried-clv';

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

  // Outside pass (preorder = reverse postorder): β carries the ROOT PRIOR (standard inside–outside: β_root =
  // logπ, propagated down), so the marginal is γ_v = α_v + β_v (no extra prior); β_c = pullUp(logT_{p,c},
  // β_p + Σ_{siblings s≠c} pullUp(logT_{p,s}, α_s)).
  const beta = new Map<Node, Real[]>();
  // β_root = logπ, but if the root is itself a LEAF (the `nodes[last]` rooting can pick one) it also carries
  // its OWN observed residue — restrict β_root to the observed augmented states (a one-hot mask on logπ),
  // exactly as `computeFelsensteinMatrix` inits a leaf.  An internal root ⇒ plain logπ.
  const betaRoot = logPi.slice();
  const rootObs = colResidues.get(root);
  if (rootObs !== undefined) {
    const allowed = new Set<number>(invertedObservationMap.get(rootObs) ?? []);
    for (let i = 0; i <= A; i++) if (!allowed.has(i)) betaRoot[i] = -Infinity;
  }
  beta.set(root, betaRoot);
  for (const p of [...postorderNodes].reverse()) {
    const kids = parentToChildrenMap.get(p) ?? [];
    if (kids.length === 0) continue;
    const betaP = beta.get(p) ?? logPi.slice();
    // Child→parent INSIDE messages (pullUp reads logP in the inside orientation logP[parent][child]).
    const childUp = new Map<Node, Real[]>();
    for (const c of kids) childUp.set(c, pullUp(logExp(makeBranchKey(p, c)), alpha[c], blockMembers, A, bs));
    for (const c of kids) {
      // rest = outside-at-parent for c (everything above p + c's siblings), carrying logπ.
      const rest = betaP.slice();
      for (const c2 of kids) { if (c2 === c) continue; const m = childUp.get(c2)!; for (let s = 0; s <= A; s++) rest[s] += m[s]; }
      // Parent→child OUTSIDE message needs the REVERSED edge, logP[child][parent].  For a reversible Q,
      // logP[i][j] = logP[j][i] + logπ[j] − logπ[i], so the transpose read = logπ + pullUp(logP, rest − logπ):
      const restMinusPi = rest.map((r, i) => r - logPi[i]);
      const pulled = pullUp(logExp(makeBranchKey(p, c)), restMinusPi, blockMembers, A, bs);
      beta.set(c, pulled.map((v, j) => logPi[j] + v));
    }
  }

  // γ_v = α_v + β_v (β already carries logπ), present nodes only.
  const gamma = new Map<Node, Real[]>();
  for (const v of postorderNodes) {
    if (!msaColumn.has(v)) continue;
    const bv = beta.get(v);
    if (bv === undefined) continue;
    const av = alpha[v];
    const g = new Array<Real>(A + 1);
    for (let i = 0; i <= A; i++) g[i] = av[i] + bv[i];
    gamma.set(v, g);
  }
  return gamma;
}
