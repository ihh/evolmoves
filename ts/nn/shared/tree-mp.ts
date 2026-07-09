/**
 * Neural tree message-passing — the pluggable-component skeleton (INC-A of `doc/plans/tree-mp-framework.md`).
 *
 * This is the FelsExpm reduction skeleton, NO neural code: `runTreeMPPass` is `computeColumnNodeMarginals`
 * (the exact inside+outside Felsenstein pass, `felsenstein-marginals.ts`) generalized to take pluggable
 * `(InitFn, EdgeFn, CombineFn)` closures instead of hardcoding `pullUp`/log-sum. The FelsExpm config
 * (`felsInit`/`felsExpmEdge`/`logSumCombine`) reproduces the oracle BIT-IDENTICALLY — the gate
 * (`nn-tree-mp-reduction.test.ts`) asserts `Object.is` on every node/column vs the untouched oracle. The rest
 * of the framework (Mamba RowEncoders, learned edges, multi-stream pipelines) is WRITTEN DESIGN in the plan
 * doc, materialized only when a specific variant is trained and measured — per the adversarial "don't build
 * the config space on speculation" (CLAUDE.md).
 *
 * The two blocking-defect fixes from the adversarial review are baked into the interfaces here:
 *   - {@link ReadoutFn} is an ADDITIVE RESIDUAL over the FelsExpm base score (never a replacement) — matching
 *     the shipped `withResidual` DB firewall (`mcmc-runner.ts`). A zero residual ⇒ the exact FelsExpm anchor.
 *   - {@link CombineFn} consumes an UNORDERED multiset of child messages; every impl must be a commutative,
 *     float-stable reduce (the sole DB-canonicality obligation for the combine). LogSum is commutative; a
 *     permute-invariance test is the gate when non-LogSum combines land. (The A-stream's exact bit-identity to
 *     the oracle uses the oracle's child order; strict permute-canonicalisation is a named follow-on.)
 */
import * as math from 'mathjs';
import { Real } from '../../mathutil';
import { Node, BranchKey, makeBranchKey } from '../../tree';
import { MSAColumn } from '../../msa';
import { NodeSymMap } from '../../sequence';
import { PrecomputedFelsensteinParams, computeFelsensteinMatrix } from '../../felsenstein';
import { pullUp } from '../../carried-clv';

/** A per-node message / marginal — a length-(A+1) log-vector (one channel block for the FelsExpm stream). */
export type NodeState = Real[];

/** Shared per-column context: the schedule owner (postorder/preorder + parent→children) + the edge scaffold.
 *  Components read the tree ONLY through this — never a raw node id or child index — so canonicality is by
 *  construction (`TreeContext` owns the ordering; components see states, not positions). */
export interface TreeMPContext {
  prefels: PrecomputedFelsensteinParams;
  root: Node;
  A: number;
  bs: number;
  /** Per-edge log-transition blocks (`pullUp`'s scaffold), lazily converted from `prefels`. */
  logExp(bk: BranchKey): number[][][];
}

/** Outside-pass root initialisation — the `logπ`-less root outside message (all-zeros for an internal root;
 *  0/−∞ masked to the root's own observation if the root is a leaf).  `logπ` enters at the marginal, not here. */
export interface InitFn { rootOutside(root: Node, res: NodeSymMap, ctx: TreeMPContext): NodeState; }

/** The branch message transform, both directions. */
export interface EdgeFn {
  /** child→parent INSIDE message (used to build the sibling rest during the outside pass). */
  insideMessage(childState: NodeState, bk: BranchKey, ctx: TreeMPContext): NodeState;
  /** parent→child OUTSIDE message (the reversible-Q transpose for FelsExpm). */
  outsideMessage(rest: NodeState, bk: BranchKey, ctx: TreeMPContext): NodeState;
}

/** Combine over the UNORDERED multiset of incoming messages at a node.  MUST be commutative + float-stable
 *  (the DB-canonicality obligation).  FelsExpm = elementwise log-sum (un-normalised — a convex/softmax combine
 *  is forbidden, it cannot represent the un-normalised child-sum). */
export type CombineFn = (messages: NodeState[]) => NodeState;

/** The reattachment readout — an ADDITIVE RESIDUAL over the FelsExpm base score (never a replacement), so a
 *  zero residual is exactly the FelsExpm anchor (the Extension-I firewall).  Not used in INC-A; typed here so
 *  the DB-safe shape is fixed up front. */
export interface ReadoutFn {
  residual(xPSWM: NodeState, candPSWMs: Map<Node, NodeState>, baseScore: Map<Node, Real>, ctx: TreeMPContext): Map<Node, Real>;
}

/** A single-stream Pass configuration. */
export interface TreeMPPass {
  init: InitFn;
  edge: EdgeFn;
  combine: CombineFn;
  /** Per-node additive prior folded into the marginal FIRST, as `γ_v = (prior_v + α_v) + β_v`.  The FelsExpm
   *  config returns `logπ` here — matching the shared {@link import('../../carried-clv').insideOutsideMessages}
   *  convention where the outside message `β_v` is `logπ`-LESS and `logπ` is added ONCE at the readout (float
   *  addition is not associative, so the marginal must add `logπ` in exactly this position to stay bit-identical
   *  to `computeColumnNodeMarginals`).  Absent ⇒ `γ_v = α_v + β_v` (the neutral, no-prior readout). */
  marginalPrior?: (ctx: TreeMPContext) => NodeState;
}

/** Build the per-column {@link TreeMPContext} (lazy per-edge log-transition conversion, mathjs Matrix[] →
 *  number[][][], once per edge — no re-exponentiation). */
export function makeTreeMPContext(prefels: PrecomputedFelsensteinParams, root: Node, A: number): TreeMPContext {
  const cache = new Map<BranchKey, number[][][]>();
  return {
    prefels, root, A, bs: prefels.blockSize,
    logExp(bk: BranchKey): number[][][] {
      let e = cache.get(bk);
      if (e === undefined) { e = (prefels.branchMatrixLogExponentials.get(bk) as unknown as math.Matrix[]).map(m => m.toArray() as number[][]); cache.set(bk, e); }
      return e;
    },
  };
}

/**
 * One inside+outside Pass → per-node column marginals γ_v, via pluggable components.  The FelsExpm config is
 * bit-identical to {@link import('../../felsenstein-marginals').computeColumnNodeMarginals}: the inside CLV is the
 * shared `computeFelsensteinMatrix`; the outside is the same preorder recursion, but the child→parent and
 * parent→child messages go through `pass.edge` and the sibling accumulation through `pass.combine` (in the
 * oracle's child order, for exact bit-identity).  γ_v = (prior_v + α_v) + β_v on present nodes, with `prior`
 * from `pass.marginalPrior` (= logπ for FelsExpm, absent ⇒ γ_v = α_v + β_v).
 */
export function runTreeMPPass(
  ctx: TreeMPContext, msaColumn: MSAColumn, colResidues: NodeSymMap, pass: TreeMPPass,
): Map<Node, NodeState> {
  const { prefels, root, A } = ctx;
  const alpha = computeFelsensteinMatrix(prefels, msaColumn, colResidues);   // inside CLV (shared exact anchor)
  const { postorderNodes, parentToChildrenMap } = prefels;

  const beta = new Map<Node, NodeState>();
  beta.set(root, pass.init.rootOutside(root, colResidues, ctx));
  for (const p of [...postorderNodes].reverse()) {                            // preorder
    const kids = parentToChildrenMap.get(p) ?? [];
    if (kids.length === 0) continue;
    const betaP = beta.get(p) ?? pass.init.rootOutside(p, colResidues, ctx);
    const childUp = new Map<Node, NodeState>();
    for (const c of kids) childUp.set(c, pass.edge.insideMessage(alpha[c], makeBranchKey(p, c), ctx));
    for (const c of kids) {
      const siblings = kids.filter(c2 => c2 !== c).map(c2 => childUp.get(c2)!);
      const rest = pass.combine([betaP, ...siblings]);                        // outside-at-parent for c
      beta.set(c, pass.edge.outsideMessage(rest, makeBranchKey(p, c), ctx));
    }
  }

  const prior = pass.marginalPrior ? pass.marginalPrior(ctx) : undefined;
  const gamma = new Map<Node, NodeState>();
  for (const v of postorderNodes) {
    if (!msaColumn.has(v)) continue;
    const bv = beta.get(v);
    if (bv === undefined) continue;
    const av = alpha[v];
    const g = new Array<Real>(A + 1);
    // (prior + α) + β, folded in this order to bit-match `computeColumnNodeMarginals`'s `logπ + α + aOut`.
    for (let i = 0; i <= A; i++) g[i] = prior ? (prior[i] + av[i]) + bv[i] : av[i] + bv[i];
    gamma.set(v, g);
  }
  return gamma;
}

// ---------------------------------------------------------------------------
// FelsExpm config — the exact-Felsenstein reduction (Rung 0). Thin wrappers over pullUp / log-add / leaf-init.
// ---------------------------------------------------------------------------

/** aOut_root seed (the `logπ`-LESS outside at the root, matching `insideOutsideMessages`' `rootMask`): all-zeros
 *  for an internal root; 0 on the observed augmented states / −∞ elsewhere if the root is a leaf (leaf-root fix).
 *  `logπ` is NOT carried in the outside message — it is folded in once at the marginal (see {@link FELS_EXPM_PASS}). */
export const felsInit: InitFn = {
  rootOutside(root, res, ctx) {
    const b = new Array<Real>(ctx.A + 1).fill(0);
    const obs = res.get(root);
    if (obs !== undefined) {
      const allowed = new Set<number>(ctx.prefels.invertedObservationMap.get(obs) ?? []);
      for (let i = 0; i <= ctx.A; i++) if (!allowed.has(i)) b[i] = -Infinity;
    }
    return b;
  },
};

/** FelsExpm edge (the `insideOutsideMessages` convention): inside = pullUp; outside (reversible-Q transpose) =
 *  pullUp(logP, rest) with rest the `logπ`-less sibling accumulation — NO `logπ` dance, since `logπ` is added
 *  at the marginal, not carried in the message. */
export const felsExpmEdge: EdgeFn = {
  insideMessage(childState, bk, ctx) {
    return pullUp(ctx.logExp(bk), childState, ctx.prefels.blockMembers, ctx.A, ctx.bs);
  },
  outsideMessage(rest, bk, ctx) {
    return pullUp(ctx.logExp(bk), rest, ctx.prefels.blockMembers, ctx.A, ctx.bs);
  },
};

/** Un-normalised elementwise log-sum over the child-message multiset (commutative; accumulated in the given
 *  order for exact bit-identity to the oracle). */
export const logSumCombine: CombineFn = (messages) => {
  if (messages.length === 0) return [];
  const acc = messages[0].slice();
  for (let k = 1; k < messages.length; k++) { const m = messages[k]; for (let i = 0; i < acc.length; i++) acc[i] += m[i]; }
  return acc;
};

/** The exact-Felsenstein Pass config (Rung 0) — bit-identical to `computeColumnNodeMarginals` (which itself
 *  routes through the shared `insideOutsideMessages`).  `marginalPrior = logπ` folds the root prior in at the
 *  readout, matching that primitive's `logπ`-less outside + `logπ`-at-marginal convention. */
export const FELS_EXPM_PASS: TreeMPPass = {
  init: felsInit, edge: felsExpmEdge, combine: logSumCombine,
  marginalPrior: (ctx) => ctx.prefels.logPi,
};
