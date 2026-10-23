/**
 * Optimized carried-homology attachment scorer (#127) — the production speed-up
 * for the likelihood-guided attachment policy (`\secref{attachpolicy}`,
 * `doc/archive/proposals/likelihood-guided-attachment.md`).
 *
 * {@link pruneGraftCarriedLogSub} (the reference) rebuilds the regrafted history
 * `h'` AND runs a FULL Felsenstein peel — O(cols·nodes·A²) — for EVERY candidate
 * edge, so scoring all ~2n−6 attachment points costs O(cands·cols·nodes·A²).
 * Bali-phy instead reuses conditional-likelihood vectors across the candidates;
 * this module does the same.
 *
 * Crucially the carried homology is NOT candidate-invariant: the pendant `a_mx`
 * threads x through the chosen attachment endpoint `l`, so `h'`'s columns differ
 * per candidate (under internal indels).  We therefore build the TRUE `h'` per
 * candidate (`buildCarriedHPrime`, the same surgery the reference uses — O(L), no
 * Felsenstein) and peel it, but the expensive DP is reused:
 *
 *   • per column the pendant subtree X is collapsed to a pre-peeled CLV `clvX`
 *     (cached by X-residue content — X's internal homology is fixed);
 *   • the contracted tree T′ part is peeled by an up–down (inside–outside) sweep
 *     giving the two DIRECTIONAL CLVs `down[v]` / `restAtP[v]` at the attachment
 *     edge, cached by the column's contracted content (T′ is the SAME across
 *     candidates, so these recur);
 *   • the attachment node m combines those messages in O(A²).
 *
 * Both caches are content-keyed and populated lazily, so each distinct column DP
 * runs once across the whole candidate scan: O(cols·nodes·A²) total + O(cands·(L +
 * cols·A²)), an ≈ nodes-fold reduction over the reference.
 *
 * **Why the peel is exact** (parity-tested bit-for-bit vs the reference
 * Felsenstein on the same `h'`, `carried-clv-parity.test.ts`):
 *   1. An internal node m present with ≤1 informative neighbour contributes π(obs)
 *      by reversibility — the same as absent — so the midpoint indel attribution
 *      (which only moves m through del/ins columns) is score-invariant
 *      (`_diag_carried_midpoint_invariance`, spread 0).
 *   2. x-absent columns reduce to the T′ column prob: m marginalises EXACTLY via
 *      the substitution Chapman–Kolmogorov identity
 *      Σ_{s_m} π(s_m)P(a|s_m,t₁)P(b|s_m,t₂)=π(s_a)P(b|s_a,t₁+t₂).
 *   3. Reversible-Q root invariance: the combine roots each x-present column at m;
 *      the reference roots at SubtreeRoot.  Equal for reversible Q (EvolMoves is
 *      reversible throughout — the eigendecomp expm path assumes it).
 *
 * The score is a FREE choice for detailed balance (any deterministic per-candidate
 * score gives a DB-correct proposal), so using this scorer consistently on the
 * forward AND reverse sides preserves the importance-selection Hastings even were
 * parity inexact; we hold it to ~1e-9 as a faithfulness bar.
 */
import { Real, logSumExp, RandomNumberGenerator, Util } from './mathutil';
import { Node, BranchKey, makeBranchKey, parseBranch, Children, canonicalRootOf } from './tree';
import { History, BuildMSA, DeleteBranch, MergeBranches } from './history';
import { MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import { SymIndex, NodeSymMap } from './sequence';
import { TKF92Params } from './tkf';
import {
  precomputeFelsensteinParams, computeFelsensteinMatrix, ColumnLogProb,
  PrecomputedFelsensteinParams,
} from './felsenstein';
import { RateMatrix } from './submat';
import { buildCarriedHPrime } from './mcmc';
import { insideProbspace, outsideProbspaceRestAtP, pullUpLogViaProb, pullUpScaledVec, type ScaledVec } from './reattach-peel-probspace';
import * as math from 'mathjs';

const NEG = -Infinity;

/** Per-block elementwise log of exp(Q·len): one bs×bs log-matrix per
 *  substitution block (log P(from→to) within a class).  Single-class → one block
 *  (the whole matrix).  Never assembles the (C·A)² augmented matrix.
 *
 *  The `Math.max(v, 0)` clamp is LOAD-BEARING for large alphabets at TINY branch lengths: a
 *  reversible-eigensolve `exp(Q·t)` off-diagonal that should be `≈Q_ij·t` (tiny-positive) can round
 *  SLIGHTLY NEGATIVE (~1e-16) for a 61-codon Q at `t~1e-4`, and the old bare `log(v)` returned NaN
 *  there — poisoning the SMIDE Forward into a SPURIOUS NoTracebackPath (the reattach edge-peel
 *  midpoint profile at a near-endpoint split on a very short edge; found by the GY94 codon fast-path
 *  parity).  `log(max(v,0))=−∞` is harmless (it exps back to 0 in the prob-space pullUp, so the
 *  diagonal dominates ⇒ a finite CLV), and for every positive `v` it is BIT-IDENTICAL to the old
 *  `log(v)` (`max(v,0)=v`) — so the mixture (`+Γ`) proposal-scoring path is unchanged.  It stays on
 *  `expBlocks()` + `Util.log` (NOT the reversible-WASM `logExpBlocks`), because that fast path's
 *  in-Rust `ln` diverges from `Util.log` by ULPs on the BlockyRateMatrix mixture blocks and flips
 *  `+Γ` align/attach accept decisions. */
export function logExpMatrixBlocks(sub: RateMatrix, len: number): number[][][] {
  return sub.expBlocks(len).map(
    (b) => (math.map(b, (v) => Util.log(Math.max(v, 0))) as math.Matrix).toArray() as number[][],
  );
}

/** Upward (child→parent) message: out[a] = logSumExp_{b∈block[a]} logP[a][b] +
 *  vec[b].  Reads the transition from the BLOCK-PACKED per-block matrices: a is a
 *  global augmented index, blk=⌊a/bs⌋ is its class, and the within-block entry is
 *  `logPBlocks[blk][a−blk·bs][b−blk·bs]`.  Single-class ⇒ bs=A+1, blk=0 ⇒ the
 *  familiar full-matrix read. */
export function pullUp(logPBlocks: number[][][], vec: Real[], block: SymIndex[][], A: number, bs: number): Real[] {
  const out = new Array<Real>(A + 1);
  for (let a = 0; a <= A; a++) {
    const blk = Math.floor(a / bs);
    const off = blk * bs;
    const row = logPBlocks[blk][a - off]; const members = block[a]; const terms: Real[] = [];
    for (let bi = 0; bi < members.length; bi++) { const b = members[bi]; terms.push(row[b - off] + vec[b]); }
    out[a] = logSumExp(terms);
  }
  return out;
}

export interface CarriedCLVScorer {
  /** β-less carried substitution logSub for regrafting x onto edge (l,n).  Caller
   *  multiplies by β.  (l,n) must be an edge of the contracted tree T′. */
  scoreEdge(l: Node, n: Node): Real;
  /** The two non-x neighbours of j (the contraction anchors). */
  readonly anchors: [Node, Node];
  /** Phase 1: `computeLogSub(hp)` for an EXTERNAL history `hp` (x grafted at split node `m` on edge
   *  (l,n)) via the shared T′ up-down peel — bit-parity with `computeLogSub(hp)`, reusing the same
   *  candidate-invariant caches as {@link scoreEdge}.  Split lengths are read from `hp` (no convention
   *  mismatch with how `hp` was built). */
  scoreExternalHPrime(hp: History, m: Node, l: Node, n: Node): Real;
}

/**
 * Build the reusable scorer for pruning subtree-root `x` off its parent `j` in
 * `base`.  `scoreEdge(l,n)` builds the true carried regraft `h'` and peels it in
 * O(cols·A²) using lazily content-cached directional CLVs (T′) + pendant CLVs (X).
 */
export function makeCarriedCLVScorer(
  base: History, j: Node, x: Node, params: TKF92Params,
): CarriedCLVScorer {
  const sub = params.sub;
  const A = sub.getSize() - 1;
  // --- surgery shared with every candidate: pendant X and contracted T′ ----------
  const [historyJ, historyX, l_jx] = DeleteBranch(j, x, base);
  const nbrs = neighboursOf(j, base.tree).filter((v: Node) => v !== x);
  if (nbrs.length !== 2) throw new Error(`makeCarriedCLVScorer: j=${j} is not degree-3 after removing x`);
  const [iAnchor, kAnchor] = nbrs;
  const [contracted] = MergeBranches(iAnchor, j, kAnchor, historyJ);
  const Tp = contracted.tree;
  // CANONICAL (ascending-id) node order — NOT tree-Set-insertion order — so `rootTp` (and any iteration
  // over these) is a pure function of CONTENT, resume-safe across a checkpoint round trip
  // ([[checkpoint-resume-safety-class]]).  `[...Tp].flatMap(parseBranch)` alone is Set-insertion-ordered.
  const TpNodeSet = new Set<Node>([...new Set<Node>([...Tp].flatMap(parseBranch))].sort((a, b) => a - b));
  const xNodes = new Set<Node>([...historyX.tree].flatMap(parseBranch));
  if (historyX.tree.size === 0) xNodes.add(x);

  // Felsenstein precomputes (fixed rooting) for T′; X peeled rooted AT x.  Canonical (min-id degree≥2) root.
  const rootTp = [...TpNodeSet].find((v) => degreeIn(v, Tp) >= 2) ?? canonicalRootOf(TpNodeSet);
  const prefelsTp = precomputeFelsensteinParams(sub, contracted.branchLength, Tp, rootTp);
  const { logPi, blockMembers, invertedObservationMap: invMap } = prefelsTp;
  const parentOf = buildParentMap(prefelsTp, rootTp);
  // Per-edge branch log-exponentials, kept PER BLOCK (one bs×bs log-matrix per
  // substitution class) — never the dense (C·A)² augmented matrix.  `bs` is the
  // block size (= A+1 for a single class); the peel's pullUp indexes these by
  // (class, local-from, local-to).
  const bs = prefelsTp.blockSize;
  const logExpByEdge = new Map<BranchKey, number[][][]>();
  for (const [bk, m] of prefelsTp.branchMatrixLogExponentials)
    logExpByEdge.set(bk, m.map((mb) => mb.toArray() as number[][]));
  const prefelsX = historyX.tree.size === 0 ? undefined
    : precomputeFelsensteinParams(sub, historyX.branchLength, historyX.tree, x);
  const logP_pendant = logExpMatrixBlocks(sub, l_jx);

  // --- lazy content caches (amortise the DP across candidates) -------------------
  // INC-O3b: cache the rescaled-prob ScaledVec messages directly (pullUpScaledVec consumes prob+scale) —
  // no scaledVecToLog read-out + re-exp round-trip.
  const upDownCache = new Map<string, { down: Map<Node, ScaledVec>; restAtP: Map<Node, ScaledVec> }>();
  const colProbCache = new Map<string, Real>();   // x-absent T′ column prob
  const xMsgCache = new Map<string, Real[]>();     // pendant message π-less, pre-pulled over l_jx
  const xColProbCache = new Map<string, Real>();   // x-only-insertion column prob (X subtree, own root)
  const halfCache = new Map<number, number[][][]>(); // per-block logExp(0.5·l_ln) by l_ln
  const clvXCache = new Map<string, Real[]>();      // raw pendant CLV at x (BEFORE the pendant pull) — Phase-1 reuse
  const matexpCache = new Map<number, number[][][]>(); // logExp(Q·len) by ARBITRARY len (Phase-1 actual splits)
  const matexp = (len: number): number[][][] => {
    let m = matexpCache.get(len);
    if (m === undefined) { m = logExpMatrixBlocks(sub, len); matexpCache.set(len, m); }
    return m;
  };

  /** Content key over a node subset: sorted "node:sym" (leaf) / "node:I" (present). */
  function key(present: Set<Node>, res: NodeSymMap, nodeSet: Set<Node>): string {
    const parts: string[] = [];
    for (const v of present) if (nodeSet.has(v)) parts.push(`${v}:${res.has(v) ? res.get(v) : 'I'}`);
    parts.sort();
    return parts.join('|');
  }
  function restrict(col: MSAColumn, res: NodeSymMap, nodeSet: Set<Node>): { col: MSAColumn; res: NodeSymMap } {
    const c = new Map<Node, number>(); const r = new Map<Node, SymIndex>();
    for (const [v, p] of col) if (nodeSet.has(v)) c.set(v, p);
    for (const [v, s] of res) if (nodeSet.has(v)) r.set(v, s);
    return { col: c, res: r };
  }

  // NOTE (2026-09-24, `doc/findings/rust-port-p0b-2026-09-24.md`): routing this scorer's T′ up-down sweep
  // through the Rust `felsenstein_batch_updown` kernel (the win Phase 0b got for `contentKeyedWholeTreePeel`)
  // was implemented, proven BYTE-IDENTICAL, and MEASURED — it REGRESSED 1.45× (contracted tree is small,
  // its columns dedup heavily, and `getUpDown` is already on the fast TS probspace sweep [Phase 0], so the
  // eager-all-columns batch + crossing/output-copy overhead exceeds the sweep saving).  So it stays on the
  // TS probspace sweep (`getUpDown`).  "Measure before wiring" (incremental-subst-clv §8 risk #1).

  function scoreEdge(l: Node, n: Node): Real {
    const lnKey = makeBranchKey(l, n);
    const l_ln = base.branchLength.get(lnKey);
    if (l_ln === undefined) return NEG;
    const built = buildCarriedHPrime(iAnchor, j, x, l, n, base, 0.5 * l_ln, l_jx);
    if (built === null) return NEG;
    const hp = built.h_prime;
    let half = halfCache.get(l_ln);
    if (half === undefined) { half = logExpMatrixBlocks(sub, 0.5 * l_ln); halfCache.set(l_ln, half); }
    const v = parentOf.get(l) === n ? l : n;   // child endpoint of edge (l,n) in T′ rooting

    let total = 0;
    for (const col of BuildMSA(hp)) {
      const present = ColumnNodes(col);
      const res = ColumnResidues(col, hp.seqs);
      const cKey = key(present, res, TpNodeSet);
      if (!anyIn(present, xNodes)) {
        if (cKey !== '') total += getColProb(cKey, col, res);     // contracted-only (m marginalises)
      } else if (cKey === '') {
        // Pure x-insertion: peel the X data at its OWN induced root (NOT pulled through
        // the pendant).  x's root may be absent in an insertion column, so the attachment
        // node m is absent too (connectivity) and the column is a free-standing X-subtree
        // column; combinePi(pullUp(pendant, clvX@x)) is only correct when x is a leaf
        // (reversibility makes the pendant pull a no-op there).
        total += getXColProb(col, res);
      } else {                                                   // x and contracted both present: combine at m
        const xMsg = getXMsg(col, res);
        const { down, restAtP } = getUpDown(cKey, col, res);
        const downMsg = pullUpScaledVec(half, down.get(v) ?? onesSV(A), blockMembers, A, bs);
        const restMsg = pullUpScaledVec(half, restAtP.get(v) ?? onesSV(A), blockMembers, A, bs);
        const terms: Real[] = [];
        for (let s = 0; s <= A; s++) terms.push(logPi[s] + downMsg[s] + restMsg[s] + xMsg[s]);
        total += logSumExp(terms);
      }
    }
    return Number.isFinite(total) ? total : NEG;
  }

  /**
   * Phase 1 — `computeLogSub(hp)` via the SHARED T′ up-down peel, for an EXTERNALLY-supplied history
   * `hp` (x grafted at split node `m` on edge (l,n)) at ARBITRARY split lengths.  Unlike {@link scoreEdge}
   * (which builds the carried h′ at 0.5·ℓ / l_jx), this scores `hp`'s OWN columns — so it handles the
   * REALIGNED h′ the reattach weight uses — at hp's ACTUAL geometry.  Bit-parity (~1e-12) with
   * `computeLogSub(hp)`; the T′ up-down (`getUpDown`), x-absent (`getColProb`) and pure-x (`getXColProb`)
   * caches are the SAME candidate-invariant ones {@link scoreEdge} fills, so a scan reuses them.
   *
   * The split lengths are READ FROM `hp` (the (l,m)/(m,n)/(m,x) branches), NOT passed — so there is no
   * convention mismatch with however `hp` was built (e.g. `buildCarriedHPrime` places `m` relative to the
   * NEAR endpoint, not `l`).  The two edge sides propagate by the m-to-endpoint distances: `down.get(v)`
   * (the T′-child v's inside) by m-to-v, `restAtP.get(v)` (the other side) by m-to-other; x's CLV by
   * `l_mx`.  Reduces to {@link scoreEdge} when hp is the midpoint carried split (both sides ½ℓ, x at l_jx).
   */
  function scoreExternalHPrime(hp: History, m: Node, l: Node, n: Node): Real {
    const l_lm = hp.branchLength.get(makeBranchKey(l, m));
    const l_mn = hp.branchLength.get(makeBranchKey(m, n));
    const l_mx = hp.branchLength.get(makeBranchKey(m, x));
    if (l_lm === undefined || l_mn === undefined || l_mx === undefined) return NEG;
    const v = parentOf.get(l) === n ? l : n;             // T′-child endpoint of edge (l,n)
    const downLen = (v === l) ? l_lm : l_mn;             // m-to-v distance (down.get(v) is v's inside at v)
    const restLen = (v === l) ? l_mn : l_lm;             // m-to-other distance (restAtP.get(v) is at the other endpoint)
    const halfDown = matexp(downLen), halfRest = matexp(restLen), xPend = matexp(l_mx);
    let total = 0;
    for (const col of BuildMSA(hp)) {
      const present = ColumnNodes(col);
      const res = ColumnResidues(col, hp.seqs);
      const cKey = key(present, res, TpNodeSet);
      if (!anyIn(present, xNodes)) {
        if (cKey !== '') total += getColProb(cKey, col, res);
      } else if (cKey === '') {
        total += getXColProb(col, res);
      } else {
        const xMsg = pullUpLogViaProb(xPend, getClvX(col, res), blockMembers, A, bs);
        const { down, restAtP } = getUpDown(cKey, col, res);
        const downMsg = pullUpScaledVec(halfDown, down.get(v) ?? onesSV(A), blockMembers, A, bs);
        const restMsg = pullUpScaledVec(halfRest, restAtP.get(v) ?? onesSV(A), blockMembers, A, bs);
        const terms: Real[] = [];
        for (let s = 0; s <= A; s++) terms.push(logPi[s] + downMsg[s] + restMsg[s] + xMsg[s]);
        total += logSumExp(terms);
      }
    }
    return Number.isFinite(total) ? total : NEG;
  }
  /** Raw pendant CLV at x (before the pendant pull), cached by x-content — the split-length-INDEPENDENT
   *  half of {@link getXMsg}, reused by {@link scoreExternalHPrime} which pulls it over `l_mx`. */
  function getClvX(col: MSAColumn, res: NodeSymMap): Real[] {
    const xKey = key(ColumnNodes(col), res, xNodes);
    let v = clvXCache.get(xKey);
    if (v === undefined) { v = peelX(col, res, prefelsX, x, A, invMap); clvXCache.set(xKey, v); }
    return v;
  }

  function combinePi(msg: Real[]): Real {
    const terms: Real[] = []; for (let s = 0; s <= A; s++) terms.push(logPi[s] + msg[s]);
    return logSumExp(terms);
  }
  function getColProb(cKey: string, col: MSAColumn, res: NodeSymMap): Real {
    let v = colProbCache.get(cKey);
    if (v === undefined) {
      const { col: cTp, res: rTp } = restrict(col, res, TpNodeSet);
      v = ColumnLogProb(rTp, cTp, Tp, prefelsTp, rootTp);
      colProbCache.set(cKey, v);
    }
    return v;
  }
  function getUpDown(cKey: string, col: MSAColumn, res: NodeSymMap): { down: Map<Node, ScaledVec>; restAtP: Map<Node, ScaledVec> } {
    let ud = upDownCache.get(cKey);
    if (ud === undefined) {
      const { col: cTp, res: rTp } = restrict(col, res, TpNodeSet);
      // Probspace inside+outside — the FAST tier.  Replaces the log-space per-column sweep
      // (`computeFelsensteinMatrix` + `upPass`), the measured 233 ms first-candidate bottleneck.
      // INC-O3b: KEEP the ScaledVec (rescaled prob + scale) messages; pullUpScaledVec consumes prob as
      // vecProb and logScale as vmax directly, so the scaledVecToLog read-out + the pull's re-exp are gone.
      // (A node absent from downSV / restAtPSV ⇒ `?? onesSV(A)` at the consumer = the old scaledVecToLog(⊥)
      // neutral.)  Same primitives as the BMTR whole-tree peel.
      const { down: downSV, probExpMap } = insideProbspace(prefelsTp, cTp, rTp, logExpByEdge, A, bs);
      const restAtPSV = outsideProbspaceRestAtP(downSV, prefelsTp, probExpMap, logExpByEdge, rootTp, A, bs, undefined);
      ud = { down: downSV, restAtP: restAtPSV };
      upDownCache.set(cKey, ud);
    }
    return ud;
  }
  function getXMsg(col: MSAColumn, res: NodeSymMap): Real[] {
    const xKey = key(ColumnNodes(col), res, xNodes);
    let msg = xMsgCache.get(xKey);
    if (msg === undefined) {
      const clvX = peelX(col, res, prefelsX, x, A, invMap);
      msg = pullUp(logP_pendant, clvX, blockMembers, A, bs);
      xMsgCache.set(xKey, msg);
    }
    return msg;
  }
  /** x-only-insertion column prob: the X data peeled at its OWN induced root, with π
   *  applied once (NOT pulled through the pendant — x's root may be absent, so the
   *  attachment node m is absent too and the column is free-standing).  For x a leaf,
   *  X = {x} and this is logSumExp_s(logπ + leaf-onehot) = log π(obs). */
  function getXColProb(col: MSAColumn, res: NodeSymMap): Real {
    const xKey = key(ColumnNodes(col), res, xNodes);
    let v = xColProbCache.get(xKey);
    if (v === undefined) {
      if (prefelsX === undefined) {
        v = combinePi(peelX(col, res, prefelsX, x, A, invMap));
      } else {
        const xset = new Set(prefelsX.postorderNodes);
        const xCol = new Map<Node, number>(); const xRes = new Map<Node, SymIndex>();
        for (const [vn, p] of col) if (xset.has(vn)) xCol.set(vn, p);
        for (const [vn, s] of res) if (xset.has(vn)) xRes.set(vn, s);
        v = ColumnLogProb(xRes, xCol, historyX.tree, prefelsX, x);
      }
      xColProbCache.set(xKey, v);
    }
    return v;
  }

  return { scoreEdge, anchors: [iAnchor, kAnchor], scoreExternalHPrime };
}

// ---------------------------------------------------------------------------- //
// helpers
// ---------------------------------------------------------------------------- //

function zeros(A: number): Real[] { return new Array<Real>(A + 1).fill(0); }
/** INC-O3b: the prob-space neutral ScaledVec (all-ones prob, scale 0) — the pullUpScaledVec fallback for a
 *  node absent from the inside/outside maps, = the old scaledVecToLog(undefined) → all-zeros log vector. */
function onesSV(A: number): ScaledVec { return { prob: new Float64Array(A + 1).fill(1), logScale: 0 }; }

function neighboursOf(v: Node, tree: Set<BranchKey>): Node[] {
  const out: Node[] = [];
  for (const bk of tree) { const [a, b] = parseBranch(bk); if (a === v) out.push(b); else if (b === v) out.push(a); }
  return out;
}

function degreeIn(v: Node, tree: Set<BranchKey>): number {
  let d = 0; for (const bk of tree) { const [a, b] = parseBranch(bk); if (a === v || b === v) d++; } return d;
}

function anyIn(present: Set<Node>, nodes: Set<Node>): boolean {
  for (const p of present) if (nodes.has(p)) return true; return false;
}

function buildParentMap(prefels: PrecomputedFelsensteinParams, root: Node): Map<Node, Node> {
  const parent = new Map<Node, Node>();
  for (const [p, kids] of prefels.parentToChildrenMap) for (const c of kids) parent.set(c, p);
  parent.delete(root);
  return parent;
}

/** Up (outside) pass: restAtP[v] = CLV at parent(v) of everything except subtree(v),
 *  at s_parent.  Standard inside–outside over the FULL T′ (absent subtrees give the
 *  neutral [0..] message, so it is correct at every edge, even outside the column's
 *  induced subtree). */
/**
 * THE shared outside (preorder) pass of the inside–outside peel.  Given the inside CLVs
 * `down` (= `computeFelsensteinMatrix` per node), returns the two directional message maps:
 *   • `restAtP[c]` — the parent-side message at the PARENT's position (before the p→c edge):
 *     everything above p + p's other children, NOT carrying logπ.  This is what a MIDPOINT
 *     lands on: propagating `down[c]` by `u·ℓ` and `restAtP[c]` by `(1−u)·ℓ` and adding logπ
 *     gives the posterior at a point splitting edge (p,c) at fraction u from c.
 *   • `aOut[c]` — the outside message AT c (after crossing the edge) = `pullUp(edge, restAtP[c])`,
 *     NO logπ.  The node outside is `β_c = logπ + aOut[c]`, so the node marginal is
 *     `γ_c = logπ + down[c] + aOut[c]` (this is what {@link computeColumnNodeMarginals} reads).
 * `rootMask` seeds `aOut[root]` (default all-zeros ⇒ β_root = logπ); a LEAF root passes a
 * one-hot-over-observed mask (−∞ off the observed residue), matching the leaf-root β restriction.
 *
 * This is the ONE outside pass — carried-clv's surrogate combine, the node marginals
 * (felsenstein-marginals), and the midpoint PSWM all consume it, so there is no second
 * inside–outside implementation.
 */
export function insideOutsideMessages(
  down: Map<Node, Real[]>, prefels: PrecomputedFelsensteinParams,
  logExpByEdge: Map<BranchKey, number[][][]>, root: Node, block: SymIndex[][], A: number, bs: number,
  rootMask?: Real[],
): { restAtP: Map<Node, Real[]>; aOut: Map<Node, Real[]> } {
  const restAtP = new Map<Node, Real[]>();
  const A_out = new Map<Node, Real[]>();
  A_out.set(root, rootMask ? rootMask.slice() : zeros(A));
  for (const p of [...prefels.postorderNodes].reverse()) {     // preorder
    const kids = prefels.parentToChildrenMap.get(p) ?? [];
    if (kids.length === 0) continue;
    const aboveP = A_out.get(p) ?? zeros(A);
    const childUp = new Map<Node, Real[]>();
    for (const c of kids) childUp.set(c, pullUp(logExpByEdge.get(makeBranchKey(p, c))!, down.get(c) ?? zeros(A), block, A, bs));
    for (const c of kids) {
      const acc = aboveP.slice();
      for (const c2 of kids) { if (c2 === c) continue; const m2 = childUp.get(c2)!; for (let s = 0; s <= A; s++) acc[s] += m2[s]; }
      restAtP.set(c, acc);
      // Outside message p→c: m_{p→c}(s_c) = Σ_{s_p} P(s_p|s_c)·restAtP[c](s_p) =
      // pullUp(logT_pc, restAtP[c]).  EVERY Felsenstein message (inside or outside)
      // is a pullUp — the a→b message is Σ_{s_a} P(s_a|s_b)·aCLV(s_a), with the
      // transition matrix read as logT[s_b][s_a].  (pullDown — P(s_c|s_p) — only
      // coincides for a symmetric Q; for a non-symmetric reversible Q it is wrong.)
      A_out.set(c, pullUp(logExpByEdge.get(makeBranchKey(p, c))!, acc, block, A, bs));
    }
  }
  return { restAtP, aOut: A_out };
}

/** clvX = CLV of pruned subtree X at the attachment point x (prefelsX rooted at x). */
function peelX(
  col: MSAColumn, res: NodeSymMap,
  prefelsX: PrecomputedFelsensteinParams | undefined, x: Node, A: number,
  invMap: Map<SymIndex, SymIndex[]>,
): Real[] {
  if (prefelsX === undefined) {
    const obs = res.get(x);
    if (obs === undefined) return zeros(A);
    const v = new Array<Real>(A + 1).fill(NEG);
    for (const s of (invMap.get(obs) ?? [obs])) v[s] = 0;
    return v;
  }
  const xCol = new Map<Node, number>(); const xRes = new Map<Node, SymIndex>();
  const xset = new Set(prefelsX.postorderNodes);
  for (const [vn, p] of col) if (xset.has(vn)) xCol.set(vn, p);
  for (const [vn, s] of res) if (xset.has(vn)) xRes.set(vn, s);
  return computeFelsensteinMatrix(prefelsX, xCol, xRes)[x] ?? zeros(A);
}
