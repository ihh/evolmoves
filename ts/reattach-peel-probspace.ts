/**
 * Rescaled PROBABILITY-space inside + outside passes for the content-keyed edge peel
 * ({@link contentKeyedEdgePeel} in `reattach-marginal.ts`).
 *
 * The peel runs an inside–outside sweep of the CONTRACTED tree per MSA column to store two
 * directional messages (l-side / n-side) on edge (l,n).  Its log-space form
 * (`computeFelsensteinMatrix` inside + `insideOutsideMessages` outside) spends a per-cell
 * `logSumExp` over the substitution block in EVERY pullUp — O(L·b·A²) transcendentals — which made
 * the peel ~7.5× a single re-peel.  This module runs the IDENTICAL recurrence in rescaled linear
 * probability space (the `felsenstein-probspace.ts` `mm_rescale` pattern): the per-branch transition
 * blocks are exponentiated ONCE, the per-cell combine is a plain mul-add, and each node/message
 * carries a running `logScale` so f64's ~±700-nat range holds the dynamic spread.  The two stored
 * messages are converted BACK to log space (`log(prob) + logScale`) so the apply
 * (`midpointColumnPSWMForSplitFromPeel`, which does its own log-space `pullUp`) is UNCHANGED and the
 * result stays bit-parity (~1e-12) with the log-space peel.
 *
 * Correctness levers (same as `felsenstein-probspace.ts`): reversible-Q root invariance +
 * per-node/per-message rescale; a structural log-0 transition maps to an exact 0 factor.  Gaps /
 * absent nodes keep the neutral all-ones CLV (logScale 0), exactly as the log-space code does.
 *
 * Absent-child handling MIRRORS the engine's `updown_column_probspace_*_into` bit-for-bit, and it is
 * ASYMMETRIC between the two passes (deliberately — this is what the engine does): the INSIDE pass
 * ({@link insideProbspace}) SKIPS an absent child (`!msaColumn.has(child)`) so a present parent's
 * `down` CLV gets an EXACT factor of 1 (not the ×row-sum≈1±1 ULP a full combine would inject); the
 * OUTSIDE pass ({@link outsideProbspaceRestAtP}) INCLUDES every child's `childUp` (an absent child's
 * `down` is all-ones ⇒ `childUp` = the transition row-sum ≈ 1), matching the engine's outside loop.
 */
import { Real, Util } from './mathutil';
import { Node, BranchKey, makeBranchKey } from './tree';
import { MSAColumn } from './msa';
import { NodeSymMap, SymIndex } from './sequence';
import type { PrecomputedFelsensteinParams } from './felsenstein';

/** A CLV / message in rescaled probability space: the axes are normalised (max ≤ 1) and the log of
 *  the accumulated divisors is folded into `logScale`; the true log-CLV is `log(prob[a]) + logScale`. */
export interface ScaledVec {
  prob: Float64Array;   // length A+1, linear probability space (rescaled)
  logScale: Real;       // running log-divisor sum
}

/** exp a per-block log-exponential `logExp(Q·ℓ)` (row-major `number[][]` per class) to a PROBABILITY
 *  Float64Array ONCE, cached by array identity.  `exp(log P)` recovers the transition probs; a
 *  structural −∞ (log 0) maps to an exact 0.  Mirrors `felsenstein-probspace.ts:flatProbExp` but keyed
 *  on the peel's already-`.toArray()`'d `number[][]` blocks (the `logExpMap`). */
const _flatProbExpCache = new WeakMap<number[][], Float64Array>();
function flatProbExp(logBlock: number[][], bs: number): Float64Array {
  let f = _flatProbExpCache.get(logBlock);
  if (f === undefined) {
    f = new Float64Array(bs * bs);
    for (let i = 0; i < bs; i++) {
      const ri = logBlock[i];
      for (let j = 0; j < bs; j++) f[i * bs + j] = Util.exp(ri[j]);
    }
    _flatProbExpCache.set(logBlock, f);
  }
  return f;
}

/** Prob-space upward (child→parent) message: `out[a] = Σ_{b∈block(a)} P[a][b]·vecProb[b]` — the
 *  linear image of the log-space `pullUp`'s `logSumExp_b(logP[a][b] + vec[b])`.  `probBlocks` are the
 *  exp'd per-block transition matrices (via {@link flatProbExp}); NO transcendentals. */
function pullUpProb(
  probBlocks: Float64Array[], vecProb: Float64Array, block: SymIndex[][], A: number, bs: number,
): Float64Array {
  const out = new Float64Array(A + 1);
  for (let a = 0; a <= A; a++) {
    const blk = (bs === A + 1) ? 0 : Math.floor(a / bs);
    const off = blk * bs;
    const flat = probBlocks[blk];
    const rowBase = (a - off) * bs;
    const members = block[a];
    let msg = 0;
    for (let bi = 0; bi < members.length; bi++) {
      const b = members[bi];
      msg += flat[rowBase + (b - off)] * vecProb[b];
    }
    out[a] = msg;
  }
  return out;
}

/** In-place rescale of `prob` by its max; returns the log of the divisor to fold into a logScale.
 *  A zero / non-finite max leaves `prob` untouched and returns 0 (the all-zero column ⇒ −∞ later). */
function rescale(prob: Float64Array): Real {
  let mx = 0;
  for (let a = 0; a < prob.length; a++) if (prob[a] > mx) mx = prob[a];
  if (mx > 0 && Number.isFinite(mx)) {
    const inv = 1 / mx;
    for (let a = 0; a < prob.length; a++) prob[a] *= inv;
    return Util.log(mx);
  }
  return 0;
}

/**
 * Prob-space INSIDE pass — the linear-space image of `computeFelsensteinMatrix`.  Returns per-node
 * `down[v]` as a {@link ScaledVec} (rescaled prob CLV + logScale); the true log-CLV is
 * `log(prob[a]) + logScale`.  Mirrors `computeFelsensteinMatrix` node-for-node (postorder, per-child
 * block-restricted pullUp, gaps skipped) but combines children by elementwise product in prob space
 * with a per-node rescale.  Also returns the exp'd transition blocks (`probExpMap`) so the outside
 * pass reuses them.
 */
export function insideProbspace(
  prefels: PrecomputedFelsensteinParams, msaColumn: MSAColumn, colResidues: NodeSymMap,
  logExpMap: Map<BranchKey, number[][][]>, A: number, bs: number,
): { down: Map<Node, ScaledVec>; probExpMap: Map<BranchKey, Float64Array[]> } {
  const { maxNode, invertedObservationMap, postorderNodes, parentToChildrenMap, blockMembers } = prefels;

  const probExpMap = new Map<BranchKey, Float64Array[]>();
  const getProbBlocks = (bk: BranchKey): Float64Array[] | undefined => {
    let pb = probExpMap.get(bk);
    if (pb === undefined) {
      const lb = logExpMap.get(bk);
      if (lb === undefined) return undefined;
      pb = lb.map(block => flatProbExp(block, bs));
      probExpMap.set(bk, pb);
    }
    return pb;
  };

  // Per-node CLV (rescaled prob) + logScale.  Gap / absent node ⇒ all-ones (fully ambiguous), scale 0.
  // Leaf (in colResidues) ⇒ all-zeros then light up observed augmented states to 1.
  const prob: Float64Array[] = new Array(maxNode + 1);
  const logScale = new Float64Array(maxNode + 1);
  for (let v = 0; v <= maxNode; v++) prob[v] = new Float64Array(A + 1).fill(colResidues.has(v) ? 0 : 1);
  for (const [leafNode, observedSym] of colResidues.entries()) {
    const cl = prob[leafNode];
    for (const aug of invertedObservationMap.get(observedSym) ?? []) cl[aug] = 1;
  }

  for (const node of postorderNodes) {
    if (!msaColumn.has(node)) continue;                 // gap: skip (all-ones CLV, no factor)
    const children = parentToChildrenMap.get(node) ?? [];
    if (children.length === 0) continue;                // leaf: CLV already set
    const nodeClv = prob[node];                         // starts all-ones (present internal node)
    let childScaleSum = 0;
    for (const child of children) {
      // Absent child (subtree all-gap) ⇒ exact factor 1: SKIP (do not multiply by its row-sum≈1±1 ULP).
      // Mirrors the engine's inside pass `prune_column_probspace_into` (`if !in_col[child] continue`).
      if (!msaColumn.has(child)) continue;
      const pb = getProbBlocks(makeBranchKey(node, child));
      if (pb === undefined) continue;
      childScaleSum += logScale[child];
      const msg = pullUpProb(pb, prob[child], blockMembers, A, bs);
      for (let a = 0; a <= A; a++) nodeClv[a] *= msg[a];
    }
    logScale[node] = childScaleSum + rescale(nodeClv);
  }

  const down = new Map<Node, ScaledVec>();
  for (const v of postorderNodes) down.set(v, { prob: prob[v], logScale: logScale[v] });
  return { down, probExpMap };
}

/**
 * Prob-space OUTSIDE pass — the linear-space image of `insideOutsideMessages`, returning ONLY the
 * pre-edge message `restAtP[c]` (which the peel reads at `c=n`).  Mirrors the log-space preorder:
 *   A_out[root] = rootMask (log ⇒ prob: 0/1) ;  for each p:
 *     restAtP[c] = A_out[p] ⊙ Π_{c2≠c} pullUp(edge_{p,c2}, down[c2])  ;  A_out[c] = pullUp(edge_{p,c}, restAtP[c])
 * in rescaled prob space (elementwise product = ⊙, logScales summed, rescaled per message).  `down`
 * comes from {@link insideProbspace}; `probExpMap` is reused from it.
 */
export function outsideProbspaceRestAtP(
  down: Map<Node, ScaledVec>, prefels: PrecomputedFelsensteinParams,
  probExpMap: Map<BranchKey, Float64Array[]>, logExpMap: Map<BranchKey, number[][][]>,
  root: Node, A: number, bs: number, rootMask?: Real[],
): Map<Node, ScaledVec> {
  const { postorderNodes, parentToChildrenMap, blockMembers } = prefels;
  const getProbBlocks = (bk: BranchKey): Float64Array[] => {
    let pb = probExpMap.get(bk);
    if (pb === undefined) {
      pb = logExpMap.get(bk)!.map(block => flatProbExp(block, bs));
      probExpMap.set(bk, pb);
    }
    return pb;
  };
  const restAtP = new Map<Node, ScaledVec>();
  const aOut = new Map<Node, ScaledVec>();

  // A_out[root] = rootMask (log-space 0/−∞ ⇒ prob 1/0); logScale 0.  Default: all-ones.
  const rootProb = new Float64Array(A + 1);
  for (let a = 0; a <= A; a++) rootProb[a] = rootMask ? (rootMask[a] === -Infinity ? 0 : 1) : 1;
  aOut.set(root, { prob: rootProb, logScale: 0 });

  for (const p of [...postorderNodes].reverse()) {      // preorder
    const kids = parentToChildrenMap.get(p) ?? [];
    if (kids.length === 0) continue;
    const above = aOut.get(p) ?? { prob: new Float64Array(A + 1).fill(1), logScale: 0 };
    // pullUp each child's inside CLV over the p→c edge (prob space; logScale carried).
    const childUp = new Map<Node, ScaledVec>();
    for (const c of kids) {
      const d = down.get(c)!;
      childUp.set(c, { prob: pullUpProb(getProbBlocks(makeBranchKey(p, c)), d.prob, blockMembers, A, bs), logScale: d.logScale });
    }
    for (const c of kids) {
      // restAtP[c] = above ⊙ Π_{c2≠c} childUp[c2]  (elementwise product; logScales summed; rescale).
      const acc = new Float64Array(A + 1);
      acc.set(above.prob);
      let scale = above.logScale;
      for (const c2 of kids) {
        if (c2 === c) continue;
        const m2 = childUp.get(c2)!;
        for (let a = 0; a <= A; a++) acc[a] *= m2.prob[a];
        scale += m2.logScale;
      }
      scale += rescale(acc);
      restAtP.set(c, { prob: acc, logScale: scale });
      // A_out[c] = pullUp(edge_{p,c}, restAtP[c]) — for the recursion below c.
      const outProb = pullUpProb(getProbBlocks(makeBranchKey(p, c)), acc, blockMembers, A, bs);
      let outScale = scale;
      outScale += rescale(outProb);
      aOut.set(c, { prob: outProb, logScale: outScale });
    }
  }
  return restAtP;
}

/** Convert a rescaled prob-space message back to the log-space vector the apply consumes:
 *  `log(prob[a]) + logScale` (an exact 0 prob ⇒ −∞, matching the log-space message). */
export function scaledVecToLog(sv: ScaledVec | undefined, A: number): Real[] {
  if (sv === undefined) return new Array<Real>(A + 1).fill(0);
  const out = new Array<Real>(A + 1);
  const { prob, logScale } = sv;
  for (let a = 0; a <= A; a++) out[a] = prob[a] > 0 ? Util.log(prob[a]) + logScale : -Infinity;
  return out;
}

/**
 * Prob-space image of the apply's per-column `pullUp(logExp, logVec)` — propagate a LOG-space message
 * `logVec` (a peel `lSide`/`nSide`) over a branch by the prob-space transition matrix, returning the
 * LOG-space pulled-up message (the log-space `logSumExp_b(logExp[a][b] + logVec[b])`).  The message is
 * exponentiated with a max-shift (so the largest entry is 1, holding f64 range), mul-added against the
 * exp'd transition matrix, then log-shifted back.  `probBlocks` are the exp'd `logExp` blocks (via
 * {@link flatProbExp}, cached).  ~1e-12 parity with the log-space `pullUp`.
 */
export function pullUpLogViaProb(
  logBlocks: number[][][], logVec: Real[], block: SymIndex[][], A: number, bs: number,
): Real[] {
  // Exponentiate logVec with a max-shift: vecProb[b] = exp(logVec[b] − vmax); result += vmax at the end.
  let vmax = -Infinity;
  for (let b = 0; b <= A; b++) if (logVec[b] > vmax) vmax = logVec[b];
  const out = new Array<Real>(A + 1);
  if (vmax === -Infinity) { out.fill(-Infinity); return out; }   // all −∞ ⇒ pulls up to all −∞
  const vecProb = new Float64Array(A + 1);
  for (let b = 0; b <= A; b++) vecProb[b] = logVec[b] === -Infinity ? 0 : Util.exp(logVec[b] - vmax);
  const probBlocks = logBlocks.map(bk => flatProbExp(bk, bs));
  const msg = pullUpProb(probBlocks, vecProb, block, A, bs);
  for (let a = 0; a <= A; a++) out[a] = msg[a] > 0 ? Util.log(msg[a]) + vmax : -Infinity;
  return out;
}

/**
 * INC-O3b: the probspace-handoff image of {@link pullUpLogViaProb}.  Takes the sweep message as a rescaled
 * prob-space {@link ScaledVec} (`prob` with max 1, + `logScale`) instead of the log vector `log(prob)+logScale`.
 * Because `pullUpLogViaProb`'s `vmax` equals `logScale` and its `vecProb` equals `prob` exactly (the sweep
 * rescaled each message's max → 1), this uses `prob` as `vecProb` and `logScale` as `vmax` DIRECTLY —
 * removing the `scaledVecToLog` read-out and the consumer's re-`exp`.  The mul-add + final `log(msg)+logScale`
 * are byte-for-byte as `pullUpLogViaProb`, so the matching Rust substitution (`pull_up_prob`) keeps the two
 * tiers bit-identical.  Degenerate cases need no guard: an all-zero `prob` ⇒ `msg=0` ⇒ `−∞`; a `logScale=−∞`
 * ⇒ `log(msg)+(−∞)=−∞` (matching `pullUpLogViaProb`'s `vmax===−∞` short-circuit).  Numerically equal (not
 * byte-identical) to the log path — the intended O3b ~1-ULP shift that re-baselines the absolute goldens.
 */
export function pullUpScaledVec(
  logBlocks: number[][][], sv: ScaledVec, block: SymIndex[][], A: number, bs: number,
): Real[] {
  const vmax = sv.logScale;
  const probBlocks = logBlocks.map(bk => flatProbExp(bk, bs));
  const msg = pullUpProb(probBlocks, sv.prob, block, A, bs);
  const out = new Array<Real>(A + 1);
  for (let a = 0; a <= A; a++) out[a] = msg[a] > 0 ? Util.log(msg[a]) + vmax : -Infinity;
  return out;
}
