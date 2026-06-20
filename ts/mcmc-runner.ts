/**
 * Async MCMC runner — Phase 4 stage 3 + 5a.
 *
 * `runMCMC` awaits the WGSL-aware async kernels (AlignSubtree,
 * PruneGraftAlign) so GPU dispatches can land between iterations.
 *
 * Node-selection for PG/PGA mirrors `tryPruneGraftMove` in
 * `mcmc-runner.ts` line-by-line (LaTeX `\prunegraftalign` /
 * `\prunegraft`).  AS selection mirrors `tryAlignSubtree`.
 *
 * Differs from `runMCMC` in scope:
 *   - No tree-scale / branch-slide / NNI moves (parity stages 5b, 5c).
 *   - No prior terms (5d), snapshot/resume (5e), length caps (5f),
 *     full MCMCTrace (5g), per-iter callbacks (5h), envelope-coords
 *     (5i), or replica-exchange (5j).
 *
 * Use this when you want GPU-accelerated MCMC and don't need
 * runMCMC's full feature set.  Full parity is task #145.
 */
import {
    History, isValidHistory, EnvelopeCoordinates, BuildMSA,
    DeleteBranch, MergeBranches, SplitBranch, AddBranch,
} from './history';
import { GetPair } from './msa';
import { GetTreeNodes, Node, parseBranch, makeBranchKey, BranchKey, Tree, degree, Parent, Children } from './tree';
import { sliceSample, sliceSampleMulti, SliceSheet } from './slice';
import { ComposeSmideStatePaths } from './smide';
import { MSA } from './msa';
import { TKF92Params, TKF92_SLOT_SPECS, tkf92ParamsFromState } from './tkf';
import { branchLengthsStateSlot, validateTreeStateMode, validateCalibrationMandate, deriveBranchLengths,
    nodeTimesFromState, clockRatesFromState, rootFromState, nodeTimesStateSlot, clockRatesStateSlot } from './tree-state';
import { timeValidEdges, sampleTimeValidAttachment, timeValidAttachmentLogDensity, TimeValidEdge } from './timetree/topology';
import { lognormalLogDensity } from './timetree/clocks';
import { lugsailESS, vatsKnudsonRHat, autoBurnIn, alignmentTraceESS, robinsonFouldsDistance } from './diagnostics';

/** Move types that can change the tree topology (RF-jump is attributed to these). */
const TOPOLOGY_MOVES: ReadonlySet<string> = new Set([
    'pruneGraftAlign', 'pruneGraft', 'gibbsSPR', 'nniAlign', 'nni',
    'slideNode', 'slideNodeAlign', 'slicedSlideNode', 'slicedSlideNodeAlign',
    'spraPendantMtm', 'timeValidSlideMtm', 'timeValidSlide', 'timeValidSlideReattachMtm',
]);

/**
 * F3.2 Stage C helper: take a (possibly undefined) proposedExtra from a
 * topology move and ensure it carries the new branch-length slot.  Used by
 * the topology dispatchers (tryAlignSubtree, tryAlignBranch, tryAlignNode,
 * tryPruneGraftMove) to migrate from "operator mutates h_prime.branchLength;
 * runner mirrors after accept" to "operator writes new branch lengths via
 * proposedExtra".  The base map is the chain's currentExtra; the patch
 * starts as a copy of base or (if a hook already produced a patch) the
 * hook's output.  Returns a fresh map either way so callers can mutate
 * without aliasing.
 */
function withBranchLengthSlot(
    hookExtra: Map<string, StateSlot>,
    currentExtra: Map<string, StateSlot>,
    h_prime: History,
): Map<string, StateSlot> {
    const out = hookExtra === currentExtra ? new Map(currentExtra) : new Map(hookExtra);
    out.set('tree.branchLengths', branchLengthsStateSlot(h_prime.branchLength));
    return out;
}

/**
 * F3.2 Stage D — attachment-point proposal for SPR-class topology moves.
 *
 * Decoupled from the graft-position sampling and the kernel call.  Picks
 * (j, x, i, k, l, n, targetBranch) topologically; in Mode 1 (today's
 * default), every choice is uniform over its candidate set and the
 * proposal density is therefore state-independent.  Mode 2 (time-tree;
 * future Phase 2 of F3.2) will need to consult node times to filter
 * eligible target branches — at which point this function gains a
 * `currentExtra` parameter and a non-trivial logQ return.
 *
 * Steps mirror the per-LaTeX-§3.10.5 enumeration:
 *   1. Pick j uniformly from internal nodes of degree ≥ 3.
 *   2. Pick x uniformly from j's neighbours.
 *   3. Pick targetBranch uniformly from candidates — branches NOT
 *      incident to j, AND on j's non-x side of the tree, AND (when
 *      nniOnly) adjacent to one of j's non-x neighbours.
 *   4. Identify i geometrically — the j-neighbour whose subtree (with
 *      (j, nb) edge removed) contains targetBranch.
 *   5. k = the third j-neighbour.
 *   6. l, n = endpoints of targetBranch, with l on j's side.
 *
 * Returns null when any selection step's candidate set is empty (e.g.
 * tree has no degree-≥3 internal nodes, j has fewer than 3 neighbours,
 * etc.).  The caller treats null as a "skipped iteration" rejection
 * with `accepted: false`.
 */
interface AttachmentPoint {
    j: Node;
    x: Node;
    i: Node;
    k: Node;
    l: Node;
    n: Node;
    targetBranch: BranchKey;
}

/** A candidate target branch for an attachment at `(j, x)`, with its `i/k/l/n`
 *  orientation (the `j`-half of an {@link AttachmentPoint}).  `dist` is the graph
 *  distance (edge count) from `j` to the near, `j`-reachable endpoint `l` — used
 *  by the distance-weighted proposal; uniform ignores it. */
interface OrientedCandidate {
    targetBranch: BranchKey;
    i: Node;
    k: Node;
    l: Node;
    n: Node;
}

/** `j`'s neighbours in `tree`, in tree-iteration order (the order `x` is drawn
 *  from, so it must be stable for resume bit-replay). */
function neighboursOf(j: Node, tree: Tree): Node[] {
    const neighbours: Node[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbours.push(v);
        else if (v === j) neighbours.push(u);
    }
    return neighbours;
}

/**
 * Enumerate (and orient) every candidate target branch for an attachment at
 * internal node `j` with pruned-neighbour `x`: branches on `j`'s non-`x` side,
 * not incident to `j` (and, for `nniOnly`, adjacent to a non-`x` neighbour of
 * `j`).  Each is oriented (`i`/`k`/`l`/`n`) via {@link orientGibbsTarget}.
 *
 * Shared by `proposeAttachmentPoint` (uniform pick over the returned list) and
 * the distance-weighted proposal + its normalizer, so the candidate set never
 * drifts between the forward sampler and the reverse density.  The returned
 * order matches the `for (const bk of tree)` iteration, so a uniform pick by
 * index is bit-identical to the previous inline construction (pinned by
 * `attachment-proposal-bit-identical.test.ts`).
 */
function enumerateAttachmentCandidates(
    tree: Tree, j: Node, x: Node, neighbours: Node[], nniOnly: boolean,
): OrientedCandidate[] {
    const reachableFromJSansX = reachableFromExcludingEdge(tree, j, makeBranchKey(j, x));
    const nonXNeighbourSet: Set<Node> = nniOnly
        ? new Set(neighbours.filter(nb => nb !== x))
        : new Set();
    const out: OrientedCandidate[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        if (nniOnly && !nonXNeighbourSet.has(u) && !nonXNeighbourSet.has(v)) continue;
        const o = orientGibbsTarget(tree, j, x, neighbours, bk);
        if (o === null) continue;  // unreachable for a valid non-x-side candidate
        out.push({ targetBranch: bk, i: o.i, k: o.k, l: o.l, n: o.n });
    }
    return out;
}

export function proposeAttachmentPoint(
    rng: RandomNumberGenerator,
    history: History,
    nniOnly: boolean,
): AttachmentPoint | null {
    const nodes = GetTreeNodes(history.tree);

    // Step 1: pick j uniformly from internal nodes (degree ≥ 3).
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 3) internalNodes.push(n);
    }
    if (internalNodes.length < 1) return null;
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // j's neighbours.
    const neighbours = neighboursOf(j, history.tree);
    if (neighbours.length < 3) return null;

    // Step 2: pick x uniformly from j's three neighbours.
    const x = neighbours[Math.floor(rng() * neighbours.length)];

    // Steps 3–6: enumerate + orient candidate target branches, then pick one
    // uniformly.  (Orientation is now done up-front for the whole candidate set
    // instead of only the picked branch; the pick consumes the identical rng
    // draw, so the result is unchanged.)
    const candidates = enumerateAttachmentCandidates(history.tree, j, x, neighbours, nniOnly);
    if (candidates.length === 0) return null;
    const chosen = candidates[Math.floor(rng() * candidates.length)];

    return { j, x, i: chosen.i, k: chosen.k, l: chosen.l, n: chosen.n, targetBranch: chosen.targetBranch };
}

/**
 * A pluggable attachment-point proposal for the prune-graft family.  Factored out
 * of `tryPruneGraftMove` (\secref{slidenode}) so PruneGraft / PruneGraftAlign / NNI /
 * NNIAlign (uniform attachment) and the SlideNode family (distance-weighted
 * attachment) share ONE prune/graft/align path and differ only in the attachment
 * proposal — a clean seam for trying further attachment densities.
 */
export interface AttachmentProposal {
    /** Sample an attachment `(j,x,i,k,l,n,targetBranch)` from `history`; `nniOnly`
     *  restricts the target set to the NNI special case. */
    sample(rng: RandomNumberGenerator, history: History, nniOnly: boolean): AttachmentPoint | null;
    /** The attachment-selection Hastings contribution
     *  `log q(reverse | h') − log q(forward | h)` for the move that grafted
     *  `attachment` (drawn from `history`) to produce `h_prime`.  Symmetric
     *  proposals (uniform) return 0. */
    logHRContribution(history: History, h_prime: History, attachment: AttachmentPoint, nniOnly: boolean): Real;
}

/**
 * Uniform over (internal node `j`, neighbour `x`, candidate target branch) — i.e.
 * today's `proposeAttachmentPoint`.  The reduced-tree candidate count is fixed by
 * tree size (and asserted symmetric for NNI, LaTeX §3.10.5), so the attachment
 * Hastings contribution is exactly 0: PG/PGA/NNI/NNIAlign keep their current
 * behaviour bit-for-bit (pinned by `attachment-proposal-bit-identical.test.ts`).
 * A future audit could verify the NNI count symmetry numerically; that is a
 * separate concern from this factoring, which preserves current behaviour.
 */
export const uniformAttachmentProposal: AttachmentProposal = {
    sample: (rng, history, nniOnly) => proposeAttachmentPoint(rng, history, nniOnly),
    logHRContribution: () => 0,
};

/** Graph distance (edge count) from `source` to every node, by BFS over `tree`. */
function bfsNodeDepths(tree: Tree, source: Node): Map<Node, number> {
    const depth = new Map<Node, number>([[source, 0]]);
    const queue: Node[] = [source];
    let head = 0;
    while (head < queue.length) {
        const u = queue[head++];
        const du = depth.get(u)!;
        for (const bk of tree) {
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !depth.has(v)) {
                depth.set(v, du + 1);
                queue.push(v);
            }
        }
    }
    return depth;
}

/** Tunables for the distance-weighted attachment proposal (\secref{slidenode}).
 *  The pruned subtree `x` is re-grafted onto a target branch `e` of the reduced
 *  tree `T'` with probability ∝ `decay^(d-1)` for `d = dist(j, e) ≤ reach`, else
 *  0, where `d` is the graph distance from the sliding node `j` to `e`'s near
 *  endpoint.  `reach=∞, decay=1` reproduces the uniform proposal (every term in
 *  the reverse density cancels). */
export interface DistanceWeightConfig {
    /** Maximum graph distance of an eligible target branch.  `d=1` ≈ NNI-local
     *  (only the branches incident to `j`'s non-`x` neighbours); `d=∞` is the
     *  whole reduced tree. */
    reach: number;
    /** Geometric decay per extra edge of distance.  `decay=1` ⇒ uniform within
     *  reach; `decay<1` concentrates proposals near the current position. */
    decay: number;
}

/**
 * A {@link AttachmentProposal} that concentrates re-graft targets near the
 * sliding node — the SlideNode family's proposal (\secref{slidenode}).  It is
 * `\prunegraft`/`\prunegraftalign`'s attachment seam with a non-uniform target
 * density, so SlideNode / SlideNodeAlign are literally those moves under this
 * proposal (no duplicated prune/graft/align machinery).
 *
 * Reverse density (the term `\prunegraft`/`\prunegraftalign` omit because the
 * uniform proposal is symmetric).  Let `q(b) = w(b)/Z` with `w(b) = decay^(d-1)`
 * over candidates `b`.  The forward draw moves `x` from its source edge `e_h`
 * (`(i,k)` merged) to `e_{h'} = (l,n)`; the reverse moves it back.  The two
 * chosen-target weights are EQUAL — graph distance is symmetric, and
 * `dist_h(j, l) = dist_{h'}(m, i)` (the slid node `m` reuses `j`'s index) — and
 * the uniform node/neighbour factors cancel (SPR preserves the internal-node
 * count; `j` and `m` are both degree-3).  So the whole contribution collapses to
 * the normalizer ratio:
 *
 *     log q(reverse | h') − log q(forward | h) = log Z_fwd − log Z_rev,
 *
 * with `Z_fwd` summed around `(j, x)` in `h` and `Z_rev` around `(m=j, x)` in
 * `h'`.  These differ (the distance profile from `e_h` differs from that from
 * `e_{h'}`), so the term is genuinely non-zero — it is exactly the correction
 * that keeps the non-symmetric proposal detailed-balanced.
 */
export function distanceWeightedAttachmentProposal(
    cfg: DistanceWeightConfig,
): AttachmentProposal {
    const weight = (dist: number): number =>
        (dist >= 1 && dist <= cfg.reach) ? Math.pow(cfg.decay, dist - 1) : 0;

    /** Σ over candidate target branches of `weight(dist(node, near endpoint))` —
     *  the proposal normalizer around `(node, x)` in `tree`. */
    const normalizer = (
        tree: Tree, node: Node, x: Node, neighbours: Node[], nniOnly: boolean,
    ): Real => {
        const cands = enumerateAttachmentCandidates(tree, node, x, neighbours, nniOnly);
        const depths = bfsNodeDepths(tree, node);
        let Z = 0;
        for (const c of cands) Z += weight(depths.get(c.l)!);
        return Z;
    };

    return {
        sample(rng, history, nniOnly) {
            // j, x picked uniformly (identical to the uniform proposal — same two
            // rng draws), then the target ∝ distance weight (third draw).
            const internalNodes: Node[] = [];
            for (const n of GetTreeNodes(history.tree)) {
                if (degree(n, history.tree) >= 3) internalNodes.push(n);
            }
            if (internalNodes.length < 1) return null;
            const j = internalNodes[Math.floor(rng() * internalNodes.length)];
            const neighbours = neighboursOf(j, history.tree);
            if (neighbours.length < 3) return null;
            const x = neighbours[Math.floor(rng() * neighbours.length)];

            const cands = enumerateAttachmentCandidates(history.tree, j, x, neighbours, nniOnly);
            if (cands.length === 0) return null;
            const depths = bfsNodeDepths(history.tree, j);
            const weights = cands.map(c => weight(depths.get(c.l)!));
            const Z = weights.reduce((a, b) => a + b, 0);
            if (!(Z > 0)) return null;  // no candidate within reach

            // Cumulative ∝-weight pick; the loop never stops on a zero-weight
            // candidate (those are skipped) and always lands on a positive one.
            let u = rng() * Z;
            let idx = 0;
            while (idx < weights.length - 1 && u >= weights[idx]) {
                u -= weights[idx];
                idx++;
            }
            const chosen = cands[idx];
            return {
                j, x, i: chosen.i, k: chosen.k, l: chosen.l, n: chosen.n,
                targetBranch: chosen.targetBranch,
            };
        },
        logHRContribution(history, h_prime, attachment, nniOnly) {
            const { j, x } = attachment;
            // The slid node reuses j's index, so m = j; its (m,x) edge must exist
            // in h' (self-check that the reverse pendant is where we expect).
            const m = j;
            if (!h_prime.tree.has(makeBranchKey(m, x))) {
                throw new Error(
                    `distanceWeightedAttachmentProposal: reverse pendant edge (${m},${x}) absent in h_prime`,
                );
            }
            const Z_fwd = normalizer(history.tree, j, x, neighboursOf(j, history.tree), nniOnly);
            const Z_rev = normalizer(h_prime.tree, m, x, neighboursOf(m, h_prime.tree), nniOnly);
            // log q(reverse) − log q(forward) = log Z_fwd − log Z_rev (see the
            // factory docstring; the chosen-target weights and the uniform
            // node/neighbour factors all cancel).  Z_fwd > 0 (we sampled from it);
            // Z_rev > 0 (the reverse target (i,k) sits at the same distance and so
            // carries the same positive weight).  Guard the degenerate case.
            if (!(Z_fwd > 0) || !(Z_rev > 0)) return -Infinity;
            return Math.log(Z_fwd) - Math.log(Z_rev);
        },
    };
}
import { Real, Integer, RandomNumberGenerator, logSumExp } from './mathutil';
import {
    AlignSubtree,
    PruneGraftAlign,
    pruneGraftAlignForward,
    pruneGraftForward,
    PruneGraft,
    SampleSubtree,
    SamplePaths,
    logSplitAndAlignProb,
    makeTKFLogLikelihood,
    makeTKFLogLikelihoodComponents,
    makePeeledLogIndel,
    TreeScaling,
    BranchSliding,
} from './mcmc';
import { makePeeledLogSub } from './felsenstein';
import type { AlignSubtreeBreakdown, PGAForwardBreakdown } from './mcmc';
import {
    LogTargetTerm, ChainState, StateSlot, Operator,
    chainStateFromHistory, sumTermLogProbs, applyHistoryProposedHooks,
    emptyExtraState, serializeExtra, deserializeExtra,
    validateCanonicalSlotOwnership, checkAllTermsValidHistory,
} from './priors';
import { NoTracebackPathError } from './smide';
import { getForwardMemoryBudget, setForwardMemoryBudget } from './wasm/smide-wasm';
import { GpuPolicy, getGpuPolicyRaw, setGpuPolicy } from './gpu-policy';
import { resetTierUsage, getTierUsage, TierUsage } from './tier-usage';
import { seededRNG, withCallCount, fastForwardRNG } from './rng';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { Alphabet } from './sequence';
import * as fs from 'fs';

/**
 * Self-contained snapshot of an MCMC chain at a single iteration.  Sufficient
 * to deterministically resume the chain via `resumeMCMC`.  Persisted as JSON;
 * the History is cigartree-encoded (node ids preserved for bit-exact resume).
 */
export interface MCMCSnapshot {
    /** Iteration index of the last completed loop iteration (resume picks up at
     *  `iter + 1`; for the on-error case this is the in-flight iteration). */
    iter: number;
    /** Full History as a cigartree-JSON object. */
    history: Record<string, unknown>;
    /** Cached log-target at `history`, to avoid recomputation on resume. */
    currentLogLikelihood: number;
    rngSeed: number;
    /** Number of `rng()` calls made up to (and including) `iter`. */
    rngCallCount: number;
    acceptanceCounts: Record<string, { accepted: number; proposed: number }>;
    errorCounts: Record<string, number>;
    burnInRecords: number;
    alphabet: Alphabet;
    /** True if captured because the iteration loop threw. */
    failedIter?: boolean;
    errorMessage?: string;
    errorStack?: string;
    timestampMs: number;
    /** F5.5 Stage 2 — serialized `ChainState.extra`.  Omitted (legacy
     *  shape) when no term has populated extra-state.  Round-trips via
     *  `serializeExtra` / `deserializeExtra` (slot-codec registry in
     *  `ts/priors.ts`). */
    extra?: Record<string, { kind: string; value: unknown }>;
}

export type MoveType =
    | 'alignSubtree'
    | 'alignBranch'
    | 'alignNode'
    | 'alignBranchFull'
    | 'alignNodeFull'
    | 'pruneGraftAlign'
    | 'pruneGraft'
    | 'gibbsSPR'
    | 'nniAlign'
    | 'nni'
    | 'treeScale'
    | 'branchSlide'
    | 'sliceBranch'
    | 'slideNode'
    | 'slideNodeAlign'
    | 'slicedSlideNode'
    | 'slicedSlideNodeAlign'
    | 'spraPendantMtm'
    | 'timeValidSlideMtm'
    | 'timeValidSlide'
    | 'timeValidSlideReattachMtm'
    /** F5.5 Stage 2B — a term-provided Operator picked from `term.operators[]`.
     *  Per-operator detail is recorded in `MCMCResult.termOpAcceptanceCounts`
     *  (keyed by `${termName}.${opName}`); this lumped tag is what wall-clock
     *  + `perIterMoveType` use. */
    | 'termOperator';

/** #71 — one diminishing-adaptation step for the auto-adjusting move-mix
 *  weights.  Given the windowed ESJD (Σ of squared jumps in log-target) and
 *  proposal counts for each active built-in move, nudge each move's weight by
 *  `(meanESJD_m / mean-of-means)^gain`, clamped per step to `[clampLo, clampHi]`,
 *  then apply an ergodicity floor (`floorFrac` of the equal share) and
 *  renormalise so the active set sums back to `activeTotal`.  Moves not proposed
 *  this window keep their weight (no information); a dead window (zero total
 *  ESJD, e.g. all-rejected) is a no-op.  Mutates `cur` in place.
 *
 *  Validity (Roberts & Rosenthal 2007): the caller supplies a `gain` that decays
 *  with the adaptation count, so the per-step perturbation → 0 (diminishing
 *  adaptation) while the update is bounded and continuous in the chain history —
 *  hence the adapted chain stays ergodic with the correct stationary law without
 *  any freeze.  The floor keeps every active move's selection probability
 *  bounded below (containment), and the constant `activeTotal` keeps the
 *  built-in/term-operator balance fixed.
 *
 *  @returns true iff at least one weight was changed (the step actually adapted).
 */
export function reweightMovesByESJD(
    active: MoveType[],
    cur: Map<MoveType, number>,
    esjd: Map<MoveType, number>,
    prop: Map<MoveType, number>,
    activeTotal: number,
    gain: number,
    floorFrac = 0.1,
    clampLo = 0.7,
    clampHi = 1.4,
): boolean {
    if (active.length === 0 || !(activeTotal > 0)) return false;
    let totalEsjd = 0;
    for (const m of active) totalEsjd += esjd.get(m) ?? 0;
    if (!(totalEsjd > 0)) return false;
    // Mean ESJD per active move that was actually proposed this window.
    const means = new Map<MoveType, number>();
    let meanSum = 0, meanCount = 0;
    for (const m of active) {
        const p = prop.get(m) ?? 0;
        if (p > 0) {
            const mean = (esjd.get(m) ?? 0) / p;
            means.set(m, mean);
            meanSum += mean; meanCount++;
        }
    }
    const meanOfMeans = meanCount > 0 ? meanSum / meanCount : 0;
    if (!(meanOfMeans > 0)) return false;
    for (const m of active) {
        const mean = means.get(m);
        if (mean === undefined) continue;           // not proposed → keep weight
        const ratio = mean / meanOfMeans;           // >1 ⇒ out-jumps average ⇒ grow
        let factor = Math.exp(gain * Math.log(Math.max(ratio, 1e-12)));
        factor = Math.min(clampHi, Math.max(clampLo, factor));
        cur.set(m, (cur.get(m) ?? 0) * factor);
    }
    // Apply the ergodicity floor in a way that SURVIVES renormalisation: reserve
    // `nActive · floor` mass for the floors up front, then distribute the
    // remaining `activeTotal · (1−floorFrac)` proportionally to the factor-
    // adjusted weights.  (Flooring then rescaling to the total would let the
    // rescale push a just-floored weight back below the floor — the bug a naive
    // max(floor, w)·scale ordering hides.)  Guarantees w_m ≥ floor AND
    // Σ w_m = activeTotal exactly for any floorFrac ∈ [0,1).
    const floor = floorFrac * activeTotal / active.length;
    const reserve = activeTotal - active.length * floor;   // = activeTotal·(1−floorFrac) ≥ 0
    let adjSum = 0; for (const m of active) adjSum += cur.get(m)!;
    for (const m of active) {
        const share = adjSum > 0 ? cur.get(m)! / adjSum : 1 / active.length;
        cur.set(m, floor + reserve * share);
    }
    return true;
}

/** Snapshot of in-progress mixing state, handed to `MCMCConfig.onDiagnostic`
 *  on the ESS-check cadence (hands-free mode). */
export interface MCMCDiagnosticSnapshot {
    /** Iterations elapsed. */
    iter: Integer;
    /** Recorded (thinned, post-fixed-burn-in) samples so far. */
    samples: Integer;
    /** Samples remaining after the live auto-burn-in cut. */
    postBurnIn: Integer;
    /** Live auto-burn-in cut (records discarded as not-yet-stationary). */
    burnIn: Integer;
    /** Lugsail ESS of the post-burn-in log-likelihood trace. */
    essLL: number;
    /** Alignment-trace ESS of the post-burn-in sampled histories (NaN if not
     *  computed — only evaluated when `essMetric === 'alignment'`). */
    essAlignment: number;
    /** Which ESS the `targetESS` stop is tracking this run. */
    essMetric: 'logL' | 'alignment';
    /** Vats-Knudson R-hat of the post-burn-in log-likelihood trace. */
    rHatLL: number;
}

export interface MCMCConfig {
    /** RNG seed. */
    seed: number;
    /** Number of MCMC iterations. */
    numIterations: Integer;
    /** Per-move-type proposal weights.  AS / PGA / PG / NNIAlign /
     *  NNI / TS / BS all implemented. */
    moveWeights: {
        alignSubtree: number;
        /** Single-branch alignment Gibbs resample (Holmes-Bruno 2001): pick a
         *  uniform random branch and resample its pairwise alignment via the
         *  AlignSubtree kernel.  Unlike `alignSubtree` (random SampleSubtree,
         *  which discards single-branch neighbourhoods via a leaves>=2 guard),
         *  this ALWAYS fires the single-branch move.  Default 0. */
        alignBranch?: number;
        /** Three-branch around-a-node alignment resample (Redelings-Suchard /
         *  BAli-Phy sample_node): pick a uniform random degree-3 internal node
         *  and jointly resample its three incident pairwise alignments via the
         *  AlignSubtree kernel.  Default 0. */
        alignNode?: number;
        /** Like `alignBranch` but ALWAYS uses the full (unbanded) envelope,
         *  regardless of the config's `bandWidth`.  The single-branch move is
         *  Gibbs, so at full envelope it accepts ~100% (vs banded, where the
         *  band breaks reversibility and costs acceptance) and resamples the
         *  WHOLE alignment, not just a ±band excursion — perfect mixing per
         *  move at O(L^2) cost.  Default 0. */
        alignBranchFull?: number;
        /** Like `alignNode` but ALWAYS full (unbanded) envelope.  Default 0. */
        alignNodeFull?: number;
        pruneGraftAlign: number;
        pruneGraft: number;
        /** GibbsSPR — multiple-try prune-and-regraft (\secref{gibbsspr}): prune a
         *  subtree and score reattachment to EVERY branch of the reduced tree,
         *  sampling the destination ∝ posterior weight (one expensive, high-acceptance
         *  far jump vs many rejected single SPRAs).  O(|B'|) realignments/move.
         *  Default 0. */
        gibbsSpr?: number;
        /** NNI with realignment — PGA restricted to i=l.  Default 0. */
        nniAlign?: number;
        /** NNI without realignment — PG restricted to i=l.  Default 0. */
        nni?: number;
        /** Tree-scaling.  Default 0. */
        treeScale?: number;
        /** Branch-sliding.  Default 0. */
        branchSlide?: number;
        /** SliceBranch (\secref{slicesample}) — Gibbs slice-sample one branch
         *  length in log-space.  Default 0. */
        sliceBranch?: number;
        /** SlideNode (\secref{slidenode}) — PruneGraft under a distance-weighted
         *  attachment proposal (local, fixed-MSA, single MH).  Default 0. */
        slideNode?: number;
        /** SlideNodeAlign — PruneGraftAlign under the distance-weighted proposal
         *  (local realign, single MH).  Default 0. */
        slideNodeAlign?: number;
        /** SlicedSlideNode — fixed-MSA Gibbs slide (SliceSampleMulti).  Default 0. */
        slicedSlideNode?: number;
        /** SlicedSlideNodeAlign — reach-d gibbsSPR (local realign-marginal MTM).
         *  Default 0. */
        slicedSlideNodeAlign?: number;
        /** spraPendantMtm (\secref{spraPendantMTM}, #103) — single-target SPRA that
         *  RESAMPLES the pendant length ℓ_mx via a K-try LLW MTM over (offset,
         *  pendant) pairs (vs the baseline's inherited ℓ_jx).  The diagnostic lever
         *  for the topology freeze on divergent protein.  Default 0. */
        spraPendantMtm?: number;
        /** timeValidSlideMtm (\secref{timevalidspr}, #111) — the Mode-2 time-valid
         *  subtree-slide, MULTIPLE-TRY: gibbsSPR-in-Mode-2 over the time-valid
         *  attachment edges, exploiting the relaxed-clock reattachment freedom (free
         *  merged edge + split + age) by selecting (age, rates) ∝ realign-marginal
         *  weight.  Requires Mode 2 + a `uclnClockTerm` in `priorTerms` (the
         *  created-rate marginal).  Default 0. */
        timeValidSlideMtm?: number;
        /** timeValidSlide (\secref{timevalidspr}) — the SINGLE-TRY Mode-2 time-valid
         *  subtree-slide: ONE realignment DP at one drawn time-valid edge, single-MH
         *  accept (the bali-phy-shaped move; ~1–2 DPs/move vs the MTM's ~2|B_valid|).
         *  Pairs with the cheap time/rate slice moves that optimise lengths given the
         *  alignment.  Requires Mode 2 + a `uclnClockTerm`.  Default 0. */
        timeValidSlide?: number;
        /** timeValidSlideReattachMtm (\secref{timevalidreattach}) — multiple-try over
         *  the reattachment parameters θ=(t_m,ρ_mn,ρ_mx) conditional on a once-sampled
         *  alignment; accepts on ΣW_F/ΣW_R · Q_R/Q_F · |B_valid|/|B_valid'|.  The
         *  regraft-length-bottleneck cure.  Requires Mode 2 + a `uclnClockTerm`.  Default 0. */
        timeValidSlideReattachMtm?: number;
    };
    /** SlideNode-family tunables (\secref{slidenode}).  `slideReach` is the
     *  graph-distance cap of the local attachment set; `slideDecay` the geometric
     *  weight per extra edge (1 = uniform within reach) for the single-MH
     *  variants; `sliceWidth`/`sliceSteps`/`numSliceSamples` are the slice
     *  hyperparameters for the sliced variants and SliceBranch. */
    slideReach?: number;
    slideDecay?: number;
    sliceWidth?: number;
    sliceSteps?: number;
    numSliceSamples?: number;
    /** spraPendantMtm (\secref{spraPendantMTM}) tunables: `pendantTries` is K, the
     *  number of (offset, pendant) MTM trials; `pendantRate` is the rate of the
     *  fixed Exp pendant proposal q (must be a run constant — symmetric fwd/rev). */
    pendantTries?: number;
    pendantRate?: number;
    /** #71 — auto-adjusting kernel (move-mix) weights.  When true, the
     *  built-in move weights are periodically re-tuned toward the moves
     *  that produce the largest expected squared jump in log-target
     *  (ESJD), via diminishing adaptation (Roberts & Rosenthal 2007): the
     *  per-step gain decays as `gain0/(1+0.1·k)` so the total perturbation
     *  is finite and the chain stays ergodic without a freeze.  Only moves
     *  that START with positive weight are adapted (a disabled move stays
     *  disabled), an ergodicity floor keeps every active move ≥10% of its
     *  equal share, and the active-builtin weight total (hence the overall
     *  proposal scale relative to any term-operators) is held constant.
     *  Default false ⇒ bit-identical to legacy chains.  The final weights
     *  are returned in `MCMCResult.finalMoveWeights`. */
    adaptMoveWeights?: boolean;
    /** #71 — iterations between move-weight re-tunings.  Default 200. */
    moveWeightAdaptInterval?: Integer;
    /** #71 — initial diminishing-adaptation gain `gain0` for move-weight
     *  re-tuning (the exponent on each move's relative ESJD before a per-
     *  step ±clamp).  Default 0.4. */
    moveWeightAdaptGain?: Real;
    /** #71 — seed for the move-weight adaptation counter (the `k` in the
     *  decaying gain `gain0/(1+0.1·k)`).  Default 0.  Used to carry the
     *  diminishing-adaptation schedule across a sequence of short runs that
     *  together form one logical chain — e.g. replica exchange's per-swap
     *  blocks (`replica-mcmc.ts`), where each block adapts once and passes
     *  `moveWeightAdaptCount0 = result.moveWeightAdaptCount` to the next so
     *  the gain keeps decaying instead of resetting every block. */
    moveWeightAdaptCount0?: Integer;
    /** Subtree-expansion probability for AlignSubtree's SampleSubtree. */
    subtreeExpansionProb: number;
    /** Band width for envelope (Infinity = full). */
    bandWidth: Integer;
    /** Log-scale bound for TreeScaling (A in LaTeX).  Default 0.5. */
    logScaleBound?: number;
    /** TKF92 model parameters. */
    params: TKF92Params;
    /** Optional list of prior terms (LogTargetTerms).  Their summed
     *  log-prob is added to the M-H acceptance ratio as
     *  `priorLogProb(proposed) - priorLogProb(current)`. */
    priorTerms?: LogTargetTerm[];
    /** Roadmap F4.4 — stepping-stone β-power.  When set, the chain targets
     *  the power posterior `π_β(θ) ∝ p(D|θ)^β · p(θ)` by scaling the
     *  untempered TKF92 log-likelihood by `β` before adding the prior:
     *
     *      logTarget_β(h) = β · logL(h) + Σ_t term[t].logProb(state)
     *
     *  `β = 1` (default) is the untempered posterior, identical to leaving
     *  this field unset.  `β = 0` is the prior (likelihood term drops out).
     *
     *  The `logLikelihoods` / `logLikelihoodThinned` recorded in
     *  `MCMCResult` store the **scaled** value `β · logL(h)`; divide by
     *  β to recover the untempered likelihood (β=0 is degenerate — the
     *  stored value is always 0 and the caller must re-evaluate
     *  `makeTKFLogLikelihood(params)(h)` to recover untempered logL).
     *
     *  Distinct from `temperatureSub` / `temperatureIndel` on `params`
     *  (per-component model tempering, not a linear β-power on the total
     *  likelihood).  Setting both is rejected — the two knobs serve
     *  different sampling regimes (replica exchange vs stepping-stone
     *  marginal-likelihood) and combining them is almost certainly a
     *  configuration mistake. */
    betaPower?: Real;
    /** Hard cap on internal sequence lengths, expressed as a multiplier of
     *  max-leaf-length.  Default 2.  Mathematically this IS a prior: it places
     *  zero probability mass on histories with `max_internal L > ratio ·
     *  max_leaf L` and renormalises everything else.  Operationally enforced
     *  as a post-acceptance reversion; the simulator must respect the same
     *  cap for the chain target and the truth distribution to coincide.  Any
     *  accepted proposal violating this cap is silently reverted and counted
     *  in `result.lengthCapRejections`. */
    maxInternalSeqLenRatio?: number;
    /** Hard absolute cap on every node's sequence length (applies to
     *  leaves too — useful for paranoid safety nets).  Default Infinity.
     *  Same prior-style semantics as `maxInternalSeqLenRatio`. */
    maxSeqLength?: number;
    /** Hard cap on every individual branch length.  Same prior-style semantics
     *  as `maxInternalSeqLenRatio`: places zero mass on histories with any
     *  branch length > this value; operationally enforced as a post-
     *  acceptance reversion.  Default Infinity (no cap, uniform improper
     *  on positive reals — which lets TreeScaling drift the chain into
     *  numerically pathological branch-length regimes at high T_sub, where
     *  triad-HMM transition matrices underflow and the proposal-density
     *  arithmetic degenerates).  The simulator must respect the same cap
     *  for the chain target and the truth distribution to coincide. */
    maxBranchLength?: number;
    /** Wall-clock cap.  Chain exits early once this is exceeded.
     *  Default 1800 (30 min). */
    maxWallClockSeconds?: number;
    /** #174: cap the SMIDE Forward working memory (envelope-cell count).  Finite
     *  ⇒ the alignment-proposal kernels sample/score via O(SMIDE·min(Lx,Ly))
     *  linear-space strips instead of the full Lx·Ly matrix (same proposal
     *  distribution, ~2× compute, far less memory).  Default Infinity preserves
     *  the WGSL>WASM>TS full-matrix path. */
    forwardMemoryBudget?: number;
    /** Program-wide GPU policy for this run (`'neither' | 'felsenstein' | 'both'`
     *  — see `ts/gpu-policy.ts`).  `'neither'` = all CPU; `'felsenstein'` =
     *  Felsenstein + triad-gap on GPU, Forward on CPU; `'both'` = + Forward (still
     *  length-thresholded).  Use `'felsenstein'`/`'neither'` for many-chains-in-
     *  parallel workloads (SBC swarms): the GPU can't be shared across the swarm,
     *  so CPU parallelism wins for the Forward.  Run-scoped: restored in a
     *  `finally`.  When omitted, the ambient policy is left unchanged. */
    gpuPolicy?: GpuPolicy;
    /** Optional envelope-coordinates proposer for AlignSubtree (#154).
     *  When set, `logEnvCoordsProposalProb` MUST also be set. */
    proposeEnvCoords?: (rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates;
    /** Companion to `proposeEnvCoords`: log proposal density. */
    logEnvCoordsProposalProb?: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real;
    /** Alphabet used for cigartree-encoded snapshots.  Required when
     *  `snapshotPath` or `errorSnapshotPath` is set. */
    alphabet?: Alphabet;
    /** Periodic snapshot (#150).  When set, writes a full chain-state
     *  JSON to `snapshotPath` every `snapshotInterval` iterations. */
    snapshotPath?: string;
    snapshotInterval?: number;
    /** On-error snapshot.  When set, the runner catches any exception
     *  in the iteration loop, writes the snapshot of the last completed
     *  iter to this path with `failedIter: true`, and rethrows. */
    errorSnapshotPath?: string;
    /** Iteration index to start from on resume.  Defaults to 0 (fresh
     *  start).  Not normally set by callers — populated by
     *  `resumeMCMC`. */
    resumeIter?: Integer;
    /** RNG call count to advance past on resume.  Defaults to 0. */
    resumeRngCallCount?: Integer;
    /** F5.5 Stage 2 — `ChainState.extra` to restore on resume.  When set,
     *  skips the initial `term.sampleInitial` walk and adopts this map
     *  verbatim.  Populated by `resumeMCMC` from the snapshot.  Not
     *  intended for external callers. */
    resumeExtra?: Map<string, StateSlot>;
    /** Sample every `thinning` iterations into `result.sampledHistories`
     *  (and the per-thinned-record arrays `logLikelihoodThinned`,
     *  `logPriorThinned`).  Default 1 (no thinning). */
    thinning?: Integer;
    /** Number of initial iterations to discard from the thinned trace.
     *  Acceptance counts are still tallied across the full chain.
     *  Default 0. */
    burnIn?: Integer;
    /** When true, records `result.perIterMoveType` and
     *  `result.perIterAccepted`.  Default false (saves memory on long
     *  chains). */
    recordPerIter?: boolean;
    /** When true, records each accepted/rejected proposal's resulting
     *  History into `result.sampledHistories` at thinning intervals.
     *  Default true. */
    recordSampledHistories?: boolean;
    /** Progress callback, called every `progressInterval` iterations. */
    progressInterval?: Integer;
    onProgress?: (iter: Integer, accepted: number, total: number) => void;
    /** Per-iteration callback called AFTER accept/reject decision.
     *  Receives the current history (= accepted h_prime, or unchanged
     *  if rejected), iter index, move type, and the accept flag. */
    onSample?: (h: History, iter: Integer, moveType: MoveType, accepted: boolean) => void;
    /** Per-iteration callback called AFTER accept/reject, like {@link onSample}
     *  but also passing the current `ChainState.extra` (the accepted-or-held
     *  extra-state map).  The only way to observe sampled extra-state — Mode-2
     *  node times / clock rates, sampled substitution parameters, etc. — from a
     *  running chain; existing chains that don't set it pay nothing. */
    onSampleState?: (h: History, extra: Map<string, StateSlot>, iter: Integer, moveType: MoveType, accepted: boolean) => void;
    /** Per-iteration callback called AFTER each proposal is drawn,
     *  before any post-kernel bookkeeping.  Receives the pre-move
     *  history, the proposed history, and the move outcome. */
    onProposal?: (
        h_pre: History, h_proposed: History | undefined,
        iter: Integer, moveType: MoveType, accepted: boolean,
        breakdown?: unknown, rngCallCountBefore?: number,
    ) => void;
    /** Per-iteration callback called BEFORE the move kernel runs (sync-API
     *  parity).  Receives the iter index, the chosen move type, and the current
     *  history.  May throw to abort the chain (the error-snapshot path). */
    onIterStart?: (iter: Integer, moveType: MoveType, current: History) => void;
    /** Hands-free mode: ESS-targeted auto-stop.  When set, the runner computes
     *  a live auto-burn-in cut + lugsail ESS on the recorded log-likelihood
     *  trace every `essCheckIntervalSamples` samples and breaks the chain once
     *  ESS(logL) ≥ `targetESS`.  `numIterations` / `maxWallClockSeconds` remain
     *  upper bounds (budget caps).  Unset ⇒ no ESS stopping (back-compatible). */
    targetESS?: number;
    /** Cadence (in recorded samples) of the ESS check + `onDiagnostic` callback.
     *  Default 50. */
    essCheckIntervalSamples?: Integer;
    /** Minimum recorded samples before the first ESS check fires.  Default 50. */
    essMinSamples?: Integer;
    /** Which trace the `targetESS` stop tracks: `'logL'` (lugsail ESS of the
     *  log-likelihood) or `'alignment'` (alignment-trace ESS of the sampled
     *  histories).  For MSA-consensus work `'alignment'` is the right signal —
     *  logL ESS can decouple from alignment mixing in both directions (a fast-
     *  logL/slow-alignment model stops too early; an identical-sequence delta
     *  posterior never equilibrates logL and never stops).  Default `'logL'`
     *  (back-compatible); the CLI defaults `--auto` to `'alignment'`.
     *  `'alignment'` requires `recordSampledHistories` (the default). */
    essMetric?: 'logL' | 'alignment';
    /** Hands-free live-diagnostics callback, fired on the ESS-check cadence with
     *  a snapshot of the in-progress mixing state (for periodic printing). */
    onDiagnostic?: (snap: MCMCDiagnosticSnapshot) => void;
    /** Reference history for Robinson-Foulds / alignment-distance diagnostics.
     *  When set, `trace.treeDistance` / `trace.alignmentDistance` are filled at
     *  thinning intervals (cheap; both skipped entirely when unset). */
    referenceHistory?: History;
    /** Accepted for sync-API compatibility; the async runner always propagates
     *  move-kernel exceptions (strict), so this is a no-op. */
    strictMoves?: boolean;
    /** Inverse of `recordSampledHistories` (sync-API name).  True ⇒ do not store
     *  sampled histories. */
    skipSampledHistoriesStorage?: boolean;
}

/** Per-move-type per-iter wall-clock summary (sync-API parity). */
export interface MoveWallStats {
    sumMs: number;
    sumMsSq: number;
    count: number;
}

/**
 * Per-move observability (the BAli-Phy-bar instrumentation).  Combined with the
 * per-move acceptance counts and {@link MoveWallStats} this gives, for every move
 * type: how often it fires, how often it accepts, how much wall it costs, how far
 * it moves the chain in log-target (ESJD), and — for topology moves — how much
 * topology it actually changes (Robinson-Foulds).  The derived headline is
 * `sumRfJump / totalWall` = topology-change-per-second, the per-move mixing
 * efficiency we benchmark against BAli-Phy.
 */
export interface MoveObsStats {
    /** Σ (Δlog-target)² over all PROPOSALS (rejected → contributes 0; a true
     *  expected-squared-jump numerator).  Model-free "how much it moves the chain". */
    sumEsjd: number;
    /** Σ Robinson-Foulds distance between pre- and post-move trees, over ACCEPTED
     *  topology moves only (0 for non-topology moves and rejects). */
    sumRfJump: number;
    /** Number of accepts that actually changed the topology (RF > 0). */
    topoChanges: number;
}

/** Named move-weight map (sync-API parity); same shape as MCMCConfig.moveWeights. */
export type MCMCMoveWeights = MCMCConfig['moveWeights'];

/** Sync-API-compatible trace view of a run.  A superset projection of the flat
 *  MCMCResult arrays so existing `result.trace.*` consumers keep working. */
export interface MCMCTrace {
    logLikelihood: Real[];
    acceptanceRates: Map<string, { accepted: number; proposed: number }>;
    errorCounts: Map<string, number>;
    wallClockByMoveType: Map<string, MoveWallStats>;
    sampledHistories: History[];
    treeDistance: number[];
    alignmentDistance: number[];
    totalSeqLength: number[];
    maxSeqLength: number[];
    wallClockMs: number[];
    perIterMoveType?: MoveType[];
    perIterAccepted?: boolean[];
    burnInRecords: Integer;
    lengthCapRejections: Integer;
}

export interface MCMCResult {
    /** Final history at the end of the chain. */
    finalHistory: History;
    /** Per-move-type acceptance counts. */
    acceptanceCounts: {
        alignSubtree: { accepted: number; proposed: number };
        alignBranch: { accepted: number; proposed: number };
        alignNode: { accepted: number; proposed: number };
        alignBranchFull: { accepted: number; proposed: number };
        alignNodeFull: { accepted: number; proposed: number };
        pruneGraftAlign: { accepted: number; proposed: number };
        pruneGraft: { accepted: number; proposed: number };
        gibbsSPR: { accepted: number; proposed: number };
        nniAlign: { accepted: number; proposed: number };
        /** F5.5 Stage 2B — lumped count across all term-provided operators.
         *  Per-operator breakdown is in `termOpAcceptanceCounts`. */
        termOperator: { accepted: number; proposed: number };
        nni: { accepted: number; proposed: number };
        treeScale: { accepted: number; proposed: number };
        branchSlide: { accepted: number; proposed: number };
        sliceBranch: { accepted: number; proposed: number };
        slideNode: { accepted: number; proposed: number };
        slideNodeAlign: { accepted: number; proposed: number };
        slicedSlideNode: { accepted: number; proposed: number };
        slicedSlideNodeAlign: { accepted: number; proposed: number };
        spraPendantMtm: { accepted: number; proposed: number };
        timeValidSlideMtm: { accepted: number; proposed: number };
        timeValidSlide: { accepted: number; proposed: number };
        timeValidSlideReattachMtm: { accepted: number; proposed: number };
    };
    /** F5.5 Stage 2B — per-term-operator acceptance counts, keyed by
     *  `${termName}.${opName}` (the operator's stable identifier).  Empty
     *  when no term provides operators.  Use alongside `acceptanceCounts.termOperator`
     *  (the lumped total) to spot a single stuck operator in a multi-op term. */
    termOpAcceptanceCounts: Map<string, { accepted: number; proposed: number }>;
    /** Per-move observability (ESJD + topology RF-jump); see {@link MoveObsStats}.
     *  Populated by single-chain `runMCMC`; omitted by aggregate constructors. */
    moveObs?: Map<string, MoveObsStats>;
    /** Per-iteration log Hastings ratios (for trace plots). */
    logHRs: Real[];
    /** Per-iteration log likelihoods (for trace plots). */
    logLikelihoods: Real[];
    /** Per-iteration log priors (sum over `priorTerms`).  Empty when
     *  no `priorTerms` configured. */
    logPriors: Real[];
    /** Histories sampled at thinning intervals (after burn-in). */
    sampledHistories: History[];
    /** Log-likelihood at each thinned, post-burn-in record (parallel
     *  to `sampledHistories`). */
    logLikelihoodThinned: Real[];
    /** Log-prior at each thinned, post-burn-in record. */
    logPriorThinned: Real[];
    /** Number of thinned records that were discarded as burn-in. */
    burnInRecords: Integer;
    /** Per-iteration move type that was attempted.  Length = numIterations.
     *  Populated only when `recordPerIter: true`. */
    perIterMoveType?: MoveType[];
    /** Per-iteration accept/reject flag, parallel to perIterMoveType. */
    perIterAccepted?: boolean[];
    /** Number of otherwise-accepted moves reverted by the length cap. */
    lengthCapRejections: Integer;
    /** True iff the chain exited early because `maxWallClockSeconds`
     *  was reached. */
    wallClockHit: boolean;
    /** Why the chain stopped: ran out of `numIterations`, hit the wall-clock
     *  cap, or (hands-free) reached `targetESS`. */
    stoppedReason: 'iterations' | 'wallClock' | 'targetESS' | 'asdsf';
    /** Which compute tier (gpu/wasm/ts) each DP engine actually used during
     *  this run — behaviour-neutral observability (ts/tier-usage.ts). Counts are
     *  per-call dispatches: forward ≈ #alignment-DP builds, felsenstein ≈
     *  #likelihood evals.  Exact for one chain per process (the campaign layout). */
    tierUsage?: TierUsage;
    /** #71 — final adapted move-mix weights, keyed by built-in `MoveType`
     *  (only the moves that started with positive weight, i.e. the adapted
     *  set).  Present iff `config.adaptMoveWeights` was true; absent
     *  otherwise so legacy result shapes are unchanged. */
    finalMoveWeights?: Map<MoveType, number>;
    /** #71 — number of move-weight re-tunings that actually fired this run
     *  (a dead, all-rejected window does not count).  Present iff
     *  `config.adaptMoveWeights` was true.  Feed back as the next run's
     *  `moveWeightAdaptCount0` to continue the diminishing-adaptation
     *  schedule across blocks (see `replica-mcmc.ts`). */
    moveWeightAdaptCount?: Integer;
    /** Sync-API-compatible trace view (a superset projection of the flat arrays
     *  above).  `treeDistance`/`alignmentDistance` are populated only when
     *  `config.referenceHistory` is set; otherwise empty. */
    trace: MCMCTrace;
}

/** Reachable nodes from `start` in `tree`, NOT using edges that pass through
 *  `excludedEdge`.  Mirrors the helper in mcmc-runner.ts. */
function reachableFromExcludingEdge(
    tree: Tree, start: Node, excludedEdge: BranchKey,
): Set<Node> {
    const visited = new Set<Node>([start]);
    const queue: Node[] = [start];
    while (queue.length > 0) {
        const u = queue.shift()!;
        for (const bk of tree) {
            if (bk === excludedEdge) continue;
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !visited.has(v)) {
                visited.add(v);
                queue.push(v);
            }
        }
    }
    return visited;
}

type MoveOutcome = {
    h_prime: History;
    accepted: boolean;
    proposed?: History;
    logHR?: Real;
    /** AlignSubtree-family moves only: the rich HR-component breakdown the
     *  diagnostic harnesses (`_rng_replay`, `_alignnodes_context_replay`,
     *  `_stat_kernel_q_density*`) consume via `onProposal`. */
    breakdown?: AlignSubtreeBreakdown;
    /** F5.5 Stage 2: patched `ChainState.extra` to adopt on accept.  Only
     *  populated by topology-changing moves (PG/PGA/NNI/NNIA) when a
     *  registered term's `onHistoryProposed` hook returned a patch.  The
     *  runner assigns this to `currentExtra` if and only if `accepted=true`. */
    proposedExtra?: Map<string, StateSlot>;
};

/** Async parallel of `tryAlignSubtree` (mcmc-runner.ts:547). */
async function tryAlignSubtree(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    expansionProb: number,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    proposeEnvCoords?: MCMCConfig['proposeEnvCoords'],
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'],
    /** F3.2 Stage C: when provided, accepted moves return a `proposedExtra`
     *  carrying the new `'tree.branchLengths'` slot.  Topology-only moves
     *  like AS don't change branch lengths, but the slot is written
     *  unconditionally for consistency with PG/PGA/TS/BS which DO change them. */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** #76 — propagate the length cap into the kernel (early over-length reject). */
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, history.tree, expansionProb);
    if (leaves.length < 2) return { h_prime: history, accepted: false };

    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { h_prime: history, accepted: false };

    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);

    let proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown;
    try {
        [proposed, logHR, breakdown] = await AlignSubtree(
            rng, nodes, rootNode, filteredLeaves, history, bandWidth, params,
            proposeEnvCoords, logEnvCoordsProposalProb, maxProposalSeqLen,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            return { h_prime: history, accepted: false, logHR: -Infinity };
        }
        throw e;
    }
    if (!isValidHistory(proposed)) {
        const reasons: string[] = [];
        isValidHistory(proposed, { logger: m => reasons.push(m) });
        throw new Error(`AlignSubtree returned an invalid history (kernel bug). Reasons: [${reasons.join('; ')}]`);
    }
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (kernel bug).`);
    }
    // AS reports the full M-H ratio (already includes likelihood
    // ratio); we only add the prior delta.
    const priorDelta = priorLogProb(proposed) - priorLogProb(history);
    const logAccept = logHR + priorDelta;
    if (Math.log(rng()) < logAccept) {
        return {
            h_prime: proposed, accepted: true, proposed, logHR: logAccept, breakdown,
            proposedExtra: withBranchLengthSlot(currentExtra, currentExtra, proposed),
        };
    }
    return { h_prime: history, accepted: false, proposed, logHR: logAccept, breakdown };
}

/** Shared accept step for a CHOSEN AlignSubtree neighbourhood: run the
 *  AlignSubtree kernel on (nodes, rootNode, orderedLeaves) and apply the
 *  M-H accept.  Used by the single-branch (Holmes-Bruno) and 3-branch
 *  around-a-node (Redelings-Suchard) flavours.  The kernel's H-R already
 *  includes the target ratio; the neighbourhood-SELECTION probability cancels
 *  because AlignSubtree leaves the topology unchanged (same symmetry argument
 *  as NNI/PG), so every flavour shares this identical accept. */
async function proposeAlignSubtree(
    rng: RandomNumberGenerator,
    nodes: Set<Node>,
    rootNode: Node,
    orderedLeaves: Node[],
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    /** F3.2 Stage C — see tryAlignSubtree. */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** #76 — propagate the length cap into the kernel (early over-length reject). */
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    let proposed: History, logHR: Real, breakdown: AlignSubtreeBreakdown;
    try {
        [proposed, logHR, breakdown] = await AlignSubtree(
            rng, nodes, rootNode, orderedLeaves, history, bandWidth, params,
            undefined, undefined, maxProposalSeqLen,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            return { h_prime: history, accepted: false, logHR: -Infinity };
        }
        throw e;
    }
    if (!isValidHistory(proposed)) {
        const reasons: string[] = [];
        isValidHistory(proposed, { logger: m => reasons.push(m) });
        throw new Error(`AlignSubtree returned an invalid history (kernel bug). Reasons: [${reasons.join('; ')}]`);
    }
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (kernel bug).`);
    }
    const priorDelta = priorLogProb(proposed) - priorLogProb(history);
    const logAccept = logHR + priorDelta;
    if (Math.log(rng()) < logAccept) {
        return {
            h_prime: proposed, accepted: true, proposed, logHR: logAccept, breakdown,
            proposedExtra: withBranchLengthSlot(currentExtra, currentExtra, proposed),
        };
    }
    return { h_prime: history, accepted: false, proposed, logHR: logAccept, breakdown };
}

/** Single-branch alignment Gibbs resample (Holmes-Bruno 2001).  Picks a
 *  uniform random branch (u,v) and resamples its pairwise alignment via the
 *  AlignSubtree kernel (profile-vs-profile Forward).  No SampleSubtree — this
 *  ALWAYS fires the single-branch neighbourhood, which the random-subtree path
 *  (`tryAlignSubtree`) discards via its `leaves >= 2` guard. */
async function tryAlignBranch(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    const branches = Array.from(history.tree);
    if (branches.length === 0) return { h_prime: history, accepted: false };
    const [u, v] = parseBranch(branches[Math.floor(rng() * branches.length)]);
    return proposeAlignSubtree(
        rng, new Set([u, v]), u, [v], history, params, bandWidth, priorLogProb, currentExtra, maxProposalSeqLen,
    );
}

/** Three-branch around-a-node alignment resample (Redelings-Suchard /
 *  BAli-Phy `sample_node`).  Picks a uniform random degree-3 internal node m
 *  and jointly resamples the three pairwise alignments incident to m via the
 *  AlignSubtree kernel (m's residues marginalised through the Felsenstein
 *  profiles).  No SampleSubtree — this ALWAYS fires the 3-branch star. */
async function tryAlignNode(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    const internal: Node[] = [];
    for (const n of GetTreeNodes(history.tree)) {
        if (degree(n, history.tree) === 3) internal.push(n);
    }
    if (internal.length === 0) return { h_prime: history, accepted: false };
    const m = internal[Math.floor(rng() * internal.length)];
    const nb: Node[] = [];
    for (const bk of history.tree) {
        const [a, b] = parseBranch(bk);
        if (a === m) nb.push(b); else if (b === m) nb.push(a);
    }
    if (nb.length !== 3) return { h_prime: history, accepted: false };
    const [a, b, c] = nb;
    return proposeAlignSubtree(
        rng, new Set([m, a, b, c]), a, [b, c], history, params, bandWidth, priorLogProb, currentExtra, maxProposalSeqLen,
    );
}

/** Async parallel of `tryPruneGraftMove` (mcmc-runner.ts:676).
 *  `withAlignment === true` ⇒ PGA (async); `false` ⇒ PG (sync; no
 *  SMIDE Forward call).  Node-selection is identical to the sync
 *  runner, including the LaTeX `l_ln / l_ik` length correction. */
async function tryPruneGraftMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    withAlignment: boolean,
    priorLogProb: (h: History) => Real,
    /** When true, restrict the target branch set so the resulting i
     *  equals the lower-endpoint l of the target branch — the NNI /
     *  NNIA special case (LaTeX §3.10.5).  Proposal is symmetric so the
     *  length correction is omitted. */
    nniOnly: boolean = false,
    /** Roadmap F5.5: registered LogTargetTerms.  After the kernel proposes
     *  a new history, any term defining `onHistoryProposed` patches its
     *  per-branch slots and contributes a Hastings density (e.g. relaxed
     *  clock sampling fresh rates at reattachment points).  No-op when
     *  empty or when no term defines the hook. */
    terms: LogTargetTerm[] = [],
    /** F5.5 Stage 2: current `ChainState.extra` map.  Read at hook time so
     *  the term's onHistoryProposed sees the live state.  Defaults to empty
     *  for legacy callers. */
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    /** #76 — propagate the length cap into PGA's realignment (early reject). */
    maxProposalSeqLen: number = Infinity,
    /** Pluggable attachment proposal (\secref{slidenode}).  Default = uniform
     *  (today's behaviour, bit-identical); the SlideNode family passes a
     *  distance-weighted proposal whose Hastings contribution is non-zero. */
    attachmentProposal: AttachmentProposal = uniformAttachmentProposal,
): Promise<MoveOutcome> {
    // F3.2 Stage D — attachment-point proposal factored out into
    // `proposeAttachmentPoint` above.  Mode 1 proposals are state-
    // independent uniform picks; Mode 2 (time-tree) will plumb extra
    // through this call to filter time-eligible target branches.
    const attachment = attachmentProposal.sample(rng, history, nniOnly);
    if (attachment === null) return { h_prime: history, accepted: false };
    const { j, x, i, k, l, n, targetBranch } = attachment;

    // Graft position l_lm = u * l_ln.
    const l_ln = history.branchLength.get(targetBranch)!;
    const u = rng();
    const l_lm = u * l_ln;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;
    const l_mx = l_jx;

    // Length correction l_ln / l_ik (LaTeX line ~3185).  Per LaTeX
    // line 3253, NNI/NNIA's topology selection is symmetric so the
    // correction is omitted.
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    const logLengthCorrection = nniOnly
        ? 0
        : Math.log(l_ln) - Math.log(l_ij + l_jk);

    if (withAlignment) {
        let result;
        try {
            result = await PruneGraftAlign(
                rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params, maxProposalSeqLen,
            );
        } catch (e) {
            if (e instanceof NoTracebackPathError) {
                return { h_prime: history, accepted: false, logHR: -Infinity };
            }
            throw e;
        }
        const [h_prime, hr] = result;
        if (!isValidHistory(h_prime)) {
            const reasons: string[] = [];
            isValidHistory(h_prime, { logger: m => reasons.push(m) });
            throw new Error(`PruneGraftAlign returned an invalid history. Reasons: [${reasons.join('; ')}]`);
        }
        const priorDelta = priorLogProb(h_prime) - priorLogProb(history);
        // Roadmap F5.5 Stage 2: walk `terms` for `onHistoryProposed` hooks.
        // Zero rng consumption / zero allocation when no term defines the
        // hook.  Hook contributes to the M-H acceptance ratio via `hook.logHR`
        // and patches `extra` via `hook.extra`; the patch is applied to the
        // runner's tracked `currentExtra` ONLY on accept (returned via
        // `proposedExtra` on the MoveOutcome).
        const hook = applyHistoryProposedHooks(
            terms, { history, extra: currentExtra }, h_prime, rng,
        );
        const logAccept = hr + logLengthCorrection + priorDelta + hook.logHR
            + attachmentProposal.logHRContribution(history, h_prime, attachment, nniOnly);
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraftAlign returned NaN logHR.`);
        }
        if (Math.log(rng()) < logAccept) {
            return {
                h_prime, accepted: true, proposed: h_prime, logHR: logAccept,
                proposedExtra: withBranchLengthSlot(hook.extra, currentExtra, h_prime),
            };
        }
        return { h_prime: history, accepted: false, proposed: h_prime, logHR: logAccept };
    } else {
        const { h_prime, logHastingsRatio: hr } = await PruneGraft(
            rng, i, j, x, l, n, history, l_lm, l_mx, params,
        );
        if (!isValidHistory(h_prime)) {
            const reasons: string[] = [];
            isValidHistory(h_prime, { logger: m => reasons.push(m) });
            throw new Error(`PruneGraft returned an invalid history. Reasons: [${reasons.join('; ')}]`);
        }
        // PruneGraft's reported HR already embeds the target-likelihood ratio,
        // evaluated through the unified async `makeTKFLogLikelihood` (gpuPolicy-
        // routed) — same tier as every other accept-path eval, so detailed
        // balance is preserved with no f32/f64 swap needed.
        const priorDelta = priorLogProb(h_prime) - priorLogProb(history);
        // Roadmap F5.5 Stage 2: see PGA branch above.
        const hook = applyHistoryProposedHooks(
            terms, { history, extra: currentExtra }, h_prime, rng,
        );
        const logAccept = hr + logLengthCorrection + priorDelta + hook.logHR
            + attachmentProposal.logHRContribution(history, h_prime, attachment, nniOnly);
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraft returned NaN logHR.`);
        }
        if (Math.log(rng()) < logAccept) {
            return {
                h_prime, accepted: true, proposed: h_prime, logHR: logAccept,
                proposedExtra: withBranchLengthSlot(hook.extra, currentExtra, h_prime),
            };
        }
        return { h_prime: history, accepted: false, proposed: h_prime, logHR: logAccept };
    }
}

/**
 * The SlideNode move family, single-proposal variants (\secref{slidenode}).
 *
 * `\slidenode` (`withAlignment=false`) and `\slidenodealign` (`withAlignment=true`)
 * ARE `\prunegraft` / `\prunegraftalign` — same prune/graft/align kernel
 * (`tryPruneGraftMove`) — run with a {@link distanceWeightedAttachmentProposal}
 * instead of the uniform one, so re-graft targets concentrate near the sliding
 * node (reach `cfg.reach`).  The proposal's non-zero
 * `log q(reverse) − log q(forward)` term is restored into the acceptance ratio
 * automatically (it is `uniformAttachmentProposal`'s missing piece).  The sliced
 * (Gibbs) variants \slicedslidenode / \slicedslidenodealign are separate kernels
 * (tasks #94/#95); this is the single-try MH analogue.
 */
export async function slideNodeMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    withAlignment: boolean,
    priorLogProb: (h: History) => Real,
    cfg: DistanceWeightConfig,
    terms: LogTargetTerm[] = [],
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    return tryPruneGraftMove(
        rng, history, params, bandWidth, withAlignment, priorLogProb,
        /* nniOnly */ false, terms, currentExtra, maxProposalSeqLen,
        distanceWeightedAttachmentProposal(cfg),
    );
}

/** Standard normal via Box–Muller (consumes two rng draws). */
function standardNormal(rng: RandomNumberGenerator): Real {
    let u = rng(); while (u <= 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/**
 * Time-valid subtree-slide (Wilson–Balding, \secref{timevalidspr}) — the Mode-2
 * topology move.  It IS `\prunegraftalign` run under a time-valid attachment
 * proposal: the sliding node `j` (reused as the inserted node `m`) is pruned
 * with one child `x`, the `i–j–k` path contracted to `i–k`, and `m` re-inserted
 * on a time-valid edge `(l,n)` of the contracted tree at a fresh age `t_m`, with
 * fresh clock rates on the created edges.  The PGA path-lift machinery
 * (`h1,h2,p1,p2` + the likelihood ratio) is reused verbatim via
 * {@link pruneGraftAlignForward} with the Mode-2 derived lengths; the Mode-1
 * offset Jacobian is replaced by the valid-edge-count + height-density
 * attachment factor and the coalescent tree-prior ratio is added.  The clock
 * prior cancels (created rates drawn from the UCLN marginal vs the rate-draw
 * Hastings) — `\eqref{eq:timevalidspracc}`.
 *
 * Internal-edge attachments only: each direction EXCLUDES its own just-merged
 * self-edge from the target set ((i,k) forward, (l,n) reverse).  This keeps the
 * destroyed-rate set {ρ_ij,ρ_jk,ρ_ln} well-defined and preserves reversibility
 * (each direction's self-edge is the OTHER direction's legal target).  The
 * Wilson–Balding root case (attach above the root) is not yet handled.
 *
 * Returns the FULL M-H log ratio in `logHR` (like AS/PGA/PG) — the runner
 * accepts directly and adopts `proposedExtra`.
 */
export async function tryTimeValidSlideMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    terms: LogTargetTerm[],
    currentExtra: Map<string, StateSlot>,
    /** UCLN clock hyperparameters — the marginal the created rates are drawn
     *  from (the cancellation principle).  (A future generalisation passes a
     *  clock-specific rate proposal instead.) */
    ucln: { logMean: Real; logSd: Real },
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    const reject: MoveOutcome = { h_prime: history, accepted: false };
    const nodeTimes = nodeTimesFromState(currentExtra);
    const clockRates = clockRatesFromState(currentExtra);
    const root = rootFromState(currentExtra);
    if (nodeTimes === undefined || clockRates === undefined || root === undefined) {
        throw new Error('tryTimeValidSlideMove requires Mode 2 (tree.nodeTimes/clockRates/root)');
    }
    const tree = history.tree;
    const M = ucln.logMean, S = ucln.logSd;

    // --- prune selection: an internal non-root binary node j (parent i, kids x,k) ---
    const internal: Node[] = [];
    for (const v of GetTreeNodes(tree)) if (v !== root && degree(v, tree) >= 3) internal.push(v);
    if (internal.length === 0) return reject;
    const j = internal[Math.floor(rng() * internal.length)];
    const i = Parent(j, tree, root);
    if (i === null) return reject;
    const kids = Children(j, tree, root);
    if (kids.length !== 2) return reject;
    const x = kids[Math.floor(rng() * 2)];
    const k = kids[0] === x ? kids[1] : kids[0];
    const tX = nodeTimes.get(x)!, tI = nodeTimes.get(i)!, tK = nodeTimes.get(k)!;
    const ikKey = makeBranchKey(i, k);

    // --- forward contracted tree T' (j removed, i–k merged, x-subtree floating) ---
    const Tprime = MergeBranches(i, j, k, DeleteBranch(j, x, history)[0])[0];
    // valid attachment edges of T', EXCLUDING the just-merged self-edge (i,k).
    const fwdEdges = timeValidEdges(Tprime.tree, nodeTimes, root, tX).filter(e => e.edge !== ikKey);
    if (fwdEdges.length === 0) return reject;
    const fwd = sampleTimeValidAttachment(rng, fwdEdges);
    const l = fwd.edge.parent, n = fwd.edge.child, tM = fwd.age;
    const forwardAttachLogDensity = fwd.logDensity;

    // --- fresh rates for the created edges (i,k),(l,m),(m,n); (m,x)=(j,x) preserved ---
    const rho_ik = Math.exp(M + S * standardNormal(rng));
    const rho_lm = Math.exp(M + S * standardNormal(rng));
    const rho_mn = Math.exp(M + S * standardNormal(rng));
    const rho_mx = clockRates.get(makeBranchKey(j, x))!; // (j,x) edge persists
    const l_lm = rho_lm * (nodeTimes.get(l)! - tM);
    const l_mn = rho_mn * (tM - nodeTimes.get(n)!);
    const l_mx = rho_mx * (tM - tX);
    const l_ik = rho_ik * (tI - tK);

    // --- PGA path-lift with the derived Mode-2 lengths ---
    let bd;
    try {
        bd = await pruneGraftAlignForward(
            rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params, maxProposalSeqLen, { l_mn, l_ik },
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) return { h_prime: history, accepted: false, logHR: -Infinity };
        throw e;
    }
    if (!bd.valid) return { h_prime: history, accepted: false, logHR: -Infinity };
    const h_prime = bd.h_prime;
    if (!isValidHistory(h_prime)) {
        const reasons: string[] = [];
        isValidHistory(h_prime, { logger: msg => reasons.push(msg) });
        throw new Error(`tryTimeValidSlideMove: invalid h_prime: [${reasons.join('; ')}]`);
    }

    // --- proposed Mode-2 extra: j repositioned to age t_m; rates updated.
    //     delete-before-set so a local slide (l or n incident to j) where a
    //     created edge coincides with a destroyed one resolves to the new rate. ---
    const newTimes = new Map(nodeTimes); newTimes.set(j, tM);
    const newRates = new Map(clockRates);
    newRates.delete(makeBranchKey(i, j)); newRates.delete(makeBranchKey(j, k)); newRates.delete(makeBranchKey(l, n));
    newRates.set(ikKey, rho_ik); newRates.set(makeBranchKey(l, j), rho_lm); newRates.set(makeBranchKey(j, n), rho_mn);
    const proposedExtra = new Map(currentExtra);
    proposedExtra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
    proposedExtra.set('tree.clockRates', clockRatesStateSlot(newRates));
    // Internal consistency: the kernel's h_prime branch lengths must equal the
    // Mode-2 derivation from the proposed slots (a mismatch is a kernel bug).
    const derived = deriveBranchLengths(proposedExtra, h_prime.tree);
    for (const [bk, ell] of derived) {
        const got = h_prime.branchLength.get(bk);
        if (got === undefined || Math.abs(got - ell) > 1e-7 * (1 + Math.abs(ell))) {
            throw new Error(`tryTimeValidSlideMove: derived/kernel branch-length mismatch on ${bk}: kernel=${got} derived=${ell}`);
        }
    }

    // --- reverse attachment density on the reverse-contracted tree T'' (j removed
    //     from H', l–n merged); reverse re-inserts j on (i,k) with window (max(tX,tK),tI) ---
    const Tdoubleprime = MergeBranches(l, j, n, DeleteBranch(j, x, h_prime)[0])[0];
    const lnKey = makeBranchKey(l, n);
    const revEdges = timeValidEdges(Tdoubleprime.tree, newTimes, root, tX).filter(e => e.edge !== lnKey);
    const revWidth = tI - Math.max(tX, tK);
    if (!(revWidth > 0) || revEdges.length === 0 || !revEdges.some(e => e.edge === ikKey)) {
        return { h_prime: history, accepted: false, logHR: -Infinity };
    }
    const reverseAttachLogDensity = -Math.log(revEdges.length) - Math.log(revWidth);

    // --- Hastings ratio (\eqref{eq:timevalidspracc}) ---
    const pathLift = (bd.logProbSplitPrime - bd.logProbSplit)
        + (bd.logProbSampledPathsPrime - bd.logProbSampledPaths)
        + (bd.logLHPrime - bd.logLHistory);
    const priorDelta = sumTermLogProbs(terms, { history: h_prime, extra: proposedExtra })
        - sumTermLogProbs(terms, { history, extra: currentExtra });
    // rate-draw Hastings: reverse re-draws the 3 destroyed rates, forward drew the
    // 3 created rates.  Cancels the UCLN ratio inside priorDelta ⇒ clock prior drops.
    const ld = (r: Real) => lognormalLogDensity(r, M, S);
    const rho_ij = clockRates.get(makeBranchKey(i, j))!, rho_jk = clockRates.get(makeBranchKey(j, k))!, rho_ln = clockRates.get(lnKey)!;
    const rateDrawLogHR = (ld(rho_ij) + ld(rho_jk) + ld(rho_ln)) - (ld(rho_ik) + ld(rho_lm) + ld(rho_mn));
    const attachment = reverseAttachLogDensity - forwardAttachLogDensity;
    const logAccept = pathLift + priorDelta + rateDrawLogHR + attachment;
    if (Number.isNaN(logAccept)) throw new Error('tryTimeValidSlideMove: NaN logAccept');

    if (Math.log(rng()) < logAccept) {
        return { h_prime, accepted: true, proposed: h_prime, logHR: logAccept, proposedExtra };
    }
    return { h_prime: history, accepted: false, proposed: h_prime, logHR: logAccept };
}

// ───── Time-valid subtree-slide, MULTIPLE-TRY (\secref{timevalidspr}, #111) ─────
//
// gibbsSPR-in-Mode-2.  The committed single-try `tryTimeValidSlideMove` draws ONE
// reattachment (edge, age, rates) blindly from the prior — the diagnosed Mode-1
// bottleneck (#103, `regraft-branchlen-bottleneck`).  This MTM enumerates EVERY
// time-valid attachment edge of the contracted tree, draws a (age, 3 rates)
// proposal per edge, weights each by the realign-marginal posterior, and selects
// ∝ weight — turning the relaxed-clock reattachment freedom (free merged (i,k)
// edge, free split, free age) into acceptance.  It reuses {@link gibbsSPRMove}'s
// Liu–Liang–Wong scaffolding VERBATIM in structure, with two weight substitutions
// (`doc/proposals/f3-timevalid-slide-mtm.md`):
//   1. prior(H'_b)      → Σterms({H'_b, extra'_b}) − rateDraw_b   (coalescent×UCLN
//      Mode-2 prior; the three created-rate lognormal densities cancel the UCLN
//      factor of those same rates, leaving coalescent + UCLN(unchanged rates));
//   2. log ℓ_b [offset] → log(window_b) [age window t_l − max(t_x,t_n)].
// The home/contracted (i,k) is the STAY (scored in place, no draws, full UCLN).
//
// REFINEMENT over the build spec: the reverse present-state stratum re-draws the
// three rates H DESTROYED {ρ_ij,ρ_jk,ρ_ln} — staying is rate-free, but REACHING H
// from H' creates those three rates, so their lognormal density enters the reverse
// weight (the single-try's `rateDrawLogHR` reverse half, `tryTimeValidSlideMove`
// :1467-1468).  The spec omitted it; with it, the MTM's dominant-term acceptance
// reduces EXACTLY to the DB-validated single-try (the candidate-count asymmetry the
// single-try carries explicitly is instead handled by ΣW/ΣW̃ over the
// different-sized valid-edge sets).  Gated by the flux-balance DB test.

/** One reattachment candidate's half-weight for the time-valid MTM.  Draws the
 *  inserted node's age `t_m ~ U(window)` and the three created clock rates
 *  {ρ_ik, ρ_lm, ρ_mn} ~ lognormal(M,σ), derives the Mode-2 lengths, runs the PGA
 *  forward construction with the Mode-2 kernel hook, and forms
 *    log W = logLHPrime + [Σterms(H'_b) − rateDraw_b] − p₂ − h₁ + log(window_b)
 *  (the {@link gibbsCandidateWeight} weight with prior→Σterms−rateDraw and
 *  log ℓ_b→log window_b).  The contraction structure (`i,j,k,x,ikKey`) and the
 *  base times/rates are passed so the SAME routine serves both the forward (base
 *  H, merge i–j–k→(i,k)) and the reverse (base H', merge l*–j–n*→(l*,n*)) sets. */
async function timeValidCandidateWeight(
    rng: RandomNumberGenerator,
    base: History, baseExtra: Map<string, StateSlot>,
    baseTimes: Map<Node, Real>, baseRates: Map<BranchKey, Real>,
    i: Node, j: Node, k: Node, x: Node, ikKey: BranchKey,
    edge: TimeValidEdge,
    terms: LogTargetTerm[], ucln: { logMean: Real; logSd: Real },
    params: TKF92Params, bandWidth: Integer, maxProposalSeqLen: number,
): Promise<{ logW: Real; bd: PGAForwardBreakdown | null; proposedExtra: Map<string, StateSlot> | null }> {
    const M = ucln.logMean, S = ucln.logSd;
    const l = edge.parent, n = edge.child;
    const tM = edge.windowLo + rng() * edge.width;
    const rho_ik = Math.exp(M + S * standardNormal(rng));
    const rho_lm = Math.exp(M + S * standardNormal(rng));
    const rho_mn = Math.exp(M + S * standardNormal(rng));
    const rho_mx = baseRates.get(makeBranchKey(j, x))!; // (j,x) persists, rate preserved
    const tL = baseTimes.get(l)!, tN = baseTimes.get(n)!, tI = baseTimes.get(i)!, tK = baseTimes.get(k)!, tX = baseTimes.get(x)!;
    const l_lm = rho_lm * (tL - tM);
    const l_mn = rho_mn * (tM - tN);
    const l_mx = rho_mx * (tM - tX);
    const l_ik = rho_ik * (tI - tK);
    let bd: PGAForwardBreakdown;
    try {
        bd = await pruneGraftAlignForward(rng, i, j, x, l, n, base, l_lm, l_mx, bandWidth, params, maxProposalSeqLen, { l_mn, l_ik });
    } catch (e) {
        if (e instanceof NoTracebackPathError) return { logW: -Infinity, bd: null, proposedExtra: null };
        throw e;
    }
    if (!bd.valid || !isValidHistory(bd.h_prime)) return { logW: -Infinity, bd, proposedExtra: null };
    // proposed Mode-2 extra (delete-before-set; mirrors the single-try).
    const newTimes = new Map(baseTimes); newTimes.set(j, tM);
    const newRates = new Map(baseRates);
    newRates.delete(makeBranchKey(i, j)); newRates.delete(makeBranchKey(j, k)); newRates.delete(makeBranchKey(l, n));
    newRates.set(ikKey, rho_ik); newRates.set(makeBranchKey(l, j), rho_lm); newRates.set(makeBranchKey(j, n), rho_mn);
    const proposedExtra = new Map(baseExtra);
    proposedExtra.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
    proposedExtra.set('tree.clockRates', clockRatesStateSlot(newRates));
    const ld = (r: Real): Real => lognormalLogDensity(r, M, S);
    const rateDraw = ld(rho_ik) + ld(rho_lm) + ld(rho_mn);
    const logW = bd.logLHPrime
        + (sumTermLogProbs(terms, { history: bd.h_prime, extra: proposedExtra }) - rateDraw)
        - bd.logProbSampledPaths - bd.logProbSplit + Math.log(edge.width);
    return { logW: Number.isFinite(logW) ? logW : -Infinity, bd, proposedExtra };
}

/** In-place "stay" weight for the time-valid MTM — the contracted (i,k) edge of
 *  the scored state, x reattached where it already sits.  Mirrors
 *  {@link gibbsHomeWeight} with prior→Σterms (full UCLN, NO rate draw — staying
 *  draws no rates) and log ℓ_home→log(window).  `window` = the age window node j
 *  occupies on the contracted edge = t_i − max(t_x, t_k); `i` MUST be j's parent
 *  in `base` (SamplePaths roots there). */
async function timeValidHomeWeight(
    rng: RandomNumberGenerator,
    base: History, baseExtra: Map<string, StateSlot>,
    i: Node, j: Node, k: Node, x: Node, window: Real,
    bandWidth: Integer, params: TKF92Params,
    terms: LogTargetTerm[], logTarget: (h: History) => Promise<Real>,
): Promise<Real> {
    const tempTree = new Set<BranchKey>([makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x)]);
    const [sp, logProbSampledPaths] = SamplePaths(rng, tempTree, i, base, params);
    const phi_ij = sp.get(i, j)!, phi_jk = sp.get(j, k)!, phi_jx = sp.get(j, x)!;
    const phi_ik = ComposeSmideStatePaths(phi_ij, phi_jk);
    const logSplitProb = await logSplitAndAlignProb(
        i, j, k, x, base, phi_ik, phi_ij, phi_jk, phi_jx, BuildMSA(base), bandWidth, null, params,
    );
    const logW = (await logTarget(base)) + sumTermLogProbs(terms, { history: base, extra: baseExtra })
        - logProbSampledPaths - logSplitProb + Math.log(window);
    return Number.isFinite(logW) ? logW : -Infinity;
}

/**
 * Time-valid subtree-slide, MULTIPLE-TRY (Liu–Liang–Wong, \secref{timevalidspr},
 * \cite{LiuLiangWong2000}) — the Mode-2 topology move that exploits the
 * relaxed-clock reattachment freedom.  Prune (j,x); enumerate every time-valid
 * attachment edge of the contracted tree; weight each (drawn age + 3 created
 * rates) by the realign-marginal posterior; select ∝ weight; accept against a
 * matched-reverse reference set with the present state as the home stratum
 * (`min(1, ΣW/ΣW̃)`).  Returns the FULL MTM log acceptance in `logHR`; the runner
 * accepts directly and adopts `proposedExtra`.  See the block comment above for
 * the gibbsSPR correspondence and the reverse present-state rate-draw refinement.
 */
export async function tryTimeValidSlideMTM(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    terms: LogTargetTerm[],
    currentExtra: Map<string, StateSlot>,
    ucln: { logMean: Real; logSd: Real },
    maxProposalSeqLen: number = Infinity,
    /** Graph-distance cap from the sliding node `j` to a reattachment edge's
     *  nearer endpoint (the time-valid analogue of gibbsSPR's `reach`, #95).
     *  `∞` = the whole valid-edge set (the default; ~2|B_valid| DPs/move).  A
     *  finite reach makes the move LOCAL — only the ~constant edges within `reach`
     *  hops are scored, cutting the DP count for tractable full-envelope use.
     *  DB-exact: the MTM (Liu–Liang–Wong) permits asymmetric proposals, and the
     *  present-state reverse stratum stays reachable because the slide distance
     *  `dist(j-in-H, b*) = dist(j-in-H', home)` is symmetric, so the home edge is
     *  within `reach` in the reverse iff `b*` was within `reach` forward. */
    reach: number = Infinity,
): Promise<MoveOutcome> {
    /** Nearer-endpoint graph depth of a time-valid edge from the BFS `depths`. */
    const nearDepth = (e: TimeValidEdge, depths: Map<Node, number>): number =>
        Math.min(depths.get(e.parent) ?? Infinity, depths.get(e.child) ?? Infinity);
    const reject: MoveOutcome = { h_prime: history, accepted: false };
    const nodeTimes = nodeTimesFromState(currentExtra);
    const clockRates = clockRatesFromState(currentExtra);
    const root = rootFromState(currentExtra);
    if (nodeTimes === undefined || clockRates === undefined || root === undefined) {
        throw new Error('tryTimeValidSlideMTM requires Mode 2 (tree.nodeTimes/clockRates/root)');
    }
    const tree = history.tree;
    const M = ucln.logMean, S = ucln.logSd;
    const logTarget = makeTKFLogLikelihood(params);

    // --- prune selection: internal non-root binary node j (parent i, kids x,k) ---
    const internal: Node[] = [];
    for (const v of GetTreeNodes(tree)) if (v !== root && degree(v, tree) >= 3) internal.push(v);
    if (internal.length === 0) return reject;
    const j = internal[Math.floor(rng() * internal.length)];
    const i = Parent(j, tree, root);
    if (i === null) return reject;
    const kids = Children(j, tree, root);
    if (kids.length !== 2) return reject;
    const x = kids[Math.floor(rng() * 2)];
    const k = kids[0] === x ? kids[1] : kids[0];
    const tX = nodeTimes.get(x)!, tI = nodeTimes.get(i)!, tK = nodeTimes.get(k)!;
    const ikKey = makeBranchKey(i, k);
    const windowHome = tI - Math.max(tX, tK);

    // --- forward: home (stay at the contracted (i,k)) + every other time-valid edge
    //     (restricted to the reach-d graph neighbourhood of j when `reach` is finite) ---
    const Tprime = MergeBranches(i, j, k, DeleteBranch(j, x, history)[0])[0];
    const depthsF = Number.isFinite(reach) ? bfsNodeDepths(history.tree, j) : null;
    const fwdRealEdges = timeValidEdges(Tprime.tree, nodeTimes, root, tX)
        .filter(e => e.edge !== ikKey && (depthsF === null || nearDepth(e, depthsF) <= reach));
    const fwd: { logW: Real; bd: PGAForwardBreakdown | null; proposedExtra: Map<string, StateSlot> | null; isHome: boolean }[] = [];
    fwd.push({
        logW: await timeValidHomeWeight(rng, history, currentExtra, i, j, k, x, windowHome, bandWidth, params, terms, logTarget),
        bd: null, proposedExtra: null, isHome: true,
    });
    for (const e of fwdRealEdges) {
        const w = await timeValidCandidateWeight(
            rng, history, currentExtra, nodeTimes, clockRates, i, j, k, x, ikKey, e, terms, ucln, params, bandWidth, maxProposalSeqLen,
        );
        fwd.push({ logW: w.logW, bd: w.bd, proposedExtra: w.proposedExtra, isHome: false });
    }
    const logWs = fwd.map(f => f.logW);
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return reject;

    // --- select b* ∝ W ---
    const targetSel = Math.log(rng()) + logZF;
    let acc = -Infinity, starIdx = -1;
    for (let b = 0; b < fwd.length; b++) {
        acc = logSumExp([acc, logWs[b]]);
        if (acc >= targetSel) { starIdx = b; break; }
    }
    if (starIdx < 0) starIdx = fwd.length - 1;
    const star = fwd[starIdx];
    // Selecting the home/stay is a self-transition — the chain stays put.
    if (star.isHome || star.bd === null || star.proposedExtra === null) return reject;
    const hPrime = star.bd.h_prime;
    const proposedExtra = star.proposedExtra;
    const eStar = fwdRealEdges[starIdx - 1]; // fwd[0] is the home, so real-edge index = starIdx − 1
    const lStar = eStar.parent, nStar = eStar.child;
    const lnStarKey = makeBranchKey(lStar, nStar);
    const newTimes = nodeTimesFromState(proposedExtra)!;
    const newRates = clockRatesFromState(proposedExtra)!;

    // --- reverse reference set at H': present-state (i,k)=H + (l*,n*) stay + fresh ---
    const Tdprime = MergeBranches(lStar, j, nStar, DeleteBranch(j, x, hPrime)[0])[0];
    const revAllEdges = timeValidEdges(Tdprime.tree, newTimes, root, tX);
    if (!revAllEdges.some(e => e.edge === lnStarKey)) {
        throw new Error(`tryTimeValidSlideMTM: reverse (l*,n*) stay ${lnStarKey} absent from reverse edges`);
    }
    const ikRev = revAllEdges.find(e => e.edge === ikKey);
    if (ikRev === undefined) {
        // The home (i,k) must reappear in the reverse valid-edge set — the crux of
        // MTM reversibility.  Its absence is a geometry bug, not an edge case.
        throw new Error(`tryTimeValidSlideMTM: home branch ${ikKey} absent from the reverse candidate set`);
    }
    // Reach-d reverse neighbourhood of j (in H').  The present-state (i,k) MUST be
    // within reach for the MTM to be reversible — the slide-distance symmetry
    // (dist(j-in-H, b*) = dist(j-in-H', home)) guarantees it since b* was drawn from
    // the within-reach forward set; a violation is a geometry bug.
    const depthsR = Number.isFinite(reach) ? bfsNodeDepths(hPrime.tree, j) : null;
    if (depthsR !== null && nearDepth(ikRev, depthsR) > reach) {
        throw new Error(`tryTimeValidSlideMTM: present-state ${ikKey} beyond reach ${reach} in reverse (slide-symmetry violation)`);
    }
    const ld = (r: Real): Real => lognormalLogDensity(r, M, S);
    const refWs: Real[] = [];
    // Present-state stratum: reattach j on (i,k) → reproduces H.  Reverse densities
    // from the selected move + the three rates H DESTROYED {ρ_ij,ρ_jk,ρ_ln} re-drawn.
    const rho_ij = clockRates.get(makeBranchKey(i, j))!, rho_jk = clockRates.get(makeBranchKey(j, k))!, rho_ln = clockRates.get(lnStarKey)!;
    const reverseRateDraw = ld(rho_ij) + ld(rho_jk) + ld(rho_ln);
    const wPresent = star.bd.logLHistory
        + (sumTermLogProbs(terms, { history, extra: currentExtra }) - reverseRateDraw)
        - star.bd.logProbSampledPathsPrime - star.bd.logProbSplitPrime + Math.log(ikRev.width);
    refWs.push(Number.isFinite(wPresent) ? wPresent : -Infinity);
    // (l*,n*) stay of H' (scored in place, rate-free).
    const tNstar = nodeTimes.get(nStar)!, tLstar = nodeTimes.get(lStar)!;
    const windowStay = tLstar - Math.max(tX, tNstar);
    refWs.push(await timeValidHomeWeight(rng, hPrime, proposedExtra, lStar, j, nStar, x, windowStay, bandWidth, params, terms, logTarget));
    // Fresh reverse reattachments — every reverse real edge except the present-state
    // (i,k) and the (l*,n*) stay.
    for (const e of revAllEdges) {
        if (e.edge === ikKey || e.edge === lnStarKey) continue;
        if (depthsR !== null && nearDepth(e, depthsR) > reach) continue;
        const w = await timeValidCandidateWeight(
            rng, hPrime, proposedExtra, newTimes, newRates, lStar, j, nStar, x, lnStarKey, e, terms, ucln, params, bandWidth, maxProposalSeqLen,
        );
        refWs.push(w.logW);
    }
    const logZR = logSumExp(refWs);
    if (!Number.isFinite(logZR)) return { h_prime: history, accepted: false, proposed: hPrime };

    // --- MTM accept A = min(1, ΣW/ΣW̃) ---
    const logA = logZF - logZR;
    if (Number.isNaN(logA)) throw new Error('tryTimeValidSlideMTM produced NaN acceptance ratio');
    if (Math.log(rng()) < logA) {
        return { h_prime: hPrime, accepted: true, proposed: hPrime, logHR: logA, proposedExtra };
    }
    return { h_prime: history, accepted: false, proposed: hPrime, logHR: logA };
}

// ── Time-valid slide, REATTACHMENT-PARAMETER multiple-try (\secref{timevalidreattach}) ──
//
// The single-try slide and the edge-MTM draw the reattachment age+rates blindly
// from the prior → the #103 length bottleneck.  This move samples the alignment
// a_mx ONCE (one Forward at an auxiliary driver θ_I) and multiple-tries the
// reattachment PARAMETERS θ=(t_m, ρ_mn, ρ_mx) conditional on a_mx (re-score, NO DP
// per candidate), selecting θ_J ∝ W.  Acceptance (\eqref{eq:timevalidreattachacc},
// DB-derived + INDEPENDENTLY verified — doc/proposals/timevalid-length-resample.md):
//     A = min(1, ΣW_F/ΣW_R · Q_R/Q_F · |B_valid|/|B_valid'|).
// Inherit ρ_ik:=ρ_ij AND ρ_lm:=ρ_ln (both directions): this is what makes the
// reverse reach the start exactly (the discarded ρ_jk,ρ_jx,ρ_ln are recreated by
// the involution ρ_jk↔ρ_mn, ρ_jx↔ρ_mx + the inherited carries).  Four DB guards
// (the independent verifier's FLAG 1–4): (1) W = full-target re-score with a_mx
// FIXED, Q_F OUTSIDE ΣW (else the alignment is double-counted); (2) full envelope
// so Q_R>0; (3) reverse-reachability ((i,k)∈B_valid(τ''), window>0, else reject);
// (4) the two inherits.  K=1 collapses to the single-try slide.  (Per-candidate
// re-score is the full Felsenstein for now; the exact O(M·|A|²) factorisation — root
// the profiles of the l/n/x subtrees once, combine at m — is the perf layer, bit-
// identical-gated, added next.)
export async function tryTimeValidSlideReattachMTM(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    terms: LogTargetTerm[],
    currentExtra: Map<string, StateSlot>,
    ucln: { logMean: Real; logSd: Real },
    maxProposalSeqLen: number = Infinity,
    numTries: number = 8,
): Promise<MoveOutcome> {
    const reject: MoveOutcome = { h_prime: history, accepted: false };
    const nodeTimes = nodeTimesFromState(currentExtra);
    const clockRates = clockRatesFromState(currentExtra);
    const root = rootFromState(currentExtra);
    if (nodeTimes === undefined || clockRates === undefined || root === undefined) {
        throw new Error('tryTimeValidSlideReattachMTM requires Mode 2 (tree.nodeTimes/clockRates/root)');
    }
    const tree = history.tree;
    const M = ucln.logMean, S = ucln.logSd;
    const components = makeTKFLogLikelihoodComponents(params);
    const ld = (r: Real): Real => lognormalLogDensity(r, M, S);
    const K = Math.max(1, Math.floor(numTries));

    // --- prune: internal non-root binary node j (parent i, kids x,k) ---
    const internal: Node[] = [];
    for (const v of GetTreeNodes(tree)) if (v !== root && degree(v, tree) >= 3) internal.push(v);
    if (internal.length === 0) return reject;
    const j = internal[Math.floor(rng() * internal.length)];
    const i = Parent(j, tree, root);
    if (i === null) return reject;
    const kids = Children(j, tree, root);
    if (kids.length !== 2) return reject;
    const x = kids[Math.floor(rng() * 2)];
    const k = kids[0] === x ? kids[1] : kids[0];
    const tX = nodeTimes.get(x)!, tI = nodeTimes.get(i)!, tK = nodeTimes.get(k)!;
    const ikKey = makeBranchKey(i, k);
    const rho_ik = clockRates.get(makeBranchKey(i, j))!;   // INHERIT ρ_ik := ρ_ij (FLAG 4)

    // --- forward contracted tree T', single target edge (l,n) (exclude self-edge (i,k)) ---
    const Tprime = MergeBranches(i, j, k, DeleteBranch(j, x, history)[0])[0];
    const fwdEdges = timeValidEdges(Tprime.tree, nodeTimes, root, tX).filter((e) => e.edge !== ikKey);
    if (fwdEdges.length === 0) return reject;
    const fe = fwdEdges[Math.floor(rng() * fwdEdges.length)];
    const l = fe.parent, n = fe.child;
    const tL = nodeTimes.get(l)!, tN = nodeTimes.get(n)!;
    const lnKey = makeBranchKey(l, n);
    const rho_lm = clockRates.get(lnKey)!;   // INHERIT ρ_lm := ρ_ln (FLAG 4)
    const windowFwd = tL - Math.max(tX, tN);
    if (!(windowFwd > 0)) return reject;
    const ljKey = makeBranchKey(l, j), jnKey = makeBranchKey(j, n), jxKey = makeBranchKey(j, x);

    // --- K candidate θ_k = (t_m, ρ_mn, ρ_mx) ~ prior; driver I picks the one a_mx is sampled at ---
    const tms: Real[] = [], rmns: Real[] = [], rmxs: Real[] = [];
    for (let c = 0; c < K; c++) {
        tms.push(Math.max(tX, tN) + rng() * windowFwd);
        rmns.push(Math.exp(M + S * standardNormal(rng)));
        rmxs.push(Math.exp(M + S * standardNormal(rng)));
    }
    const I = Math.floor(rng() * K);

    // --- one Forward at θ_I → a_mx, Q_F (fwd align proposal), Q_R (reverse score of a_old; no 2nd DP) ---
    const l_lm_I = rho_lm * (tL - tms[I]);
    const l_mn_I = rmns[I] * (tms[I] - tN);
    const l_mx_I = rmxs[I] * (tms[I] - tX);
    const l_ik = rho_ik * (tI - tK);
    let bd: PGAForwardBreakdown;
    try {
        bd = await pruneGraftAlignForward(rng, i, j, x, l, n, history, l_lm_I, l_mx_I, bandWidth, params, maxProposalSeqLen, { l_mn: l_mn_I, l_ik });
    } catch (e) {
        if (e instanceof NoTracebackPathError) return { h_prime: history, accepted: false, logHR: -Infinity };
        throw e;
    }
    if (!bd.valid || !isValidHistory(bd.h_prime)) return { h_prime: history, accepted: false, logHR: -Infinity };
    const hPrime = bd.h_prime;
    const logQF = bd.logProbSplit + bd.logProbSampledPaths;                   // FLAG 1: stays OUTSIDE ΣW
    const logQR = bd.logProbSplitPrime + bd.logProbSampledPathsPrime;

    // Peeled three-branch logSub (\secref{timevalidreattach}): across the K
    // candidates only the three branches incident to m=j vary, so root the
    // substitution re-score at j, precompute the l/n/x neighbour CLVs ONCE and
    // redo only m's combine per candidate — O(M_dyn·A²) vs a full O(M·N·A²) each.
    // Bit-identical to `components(hk).logSub` (peeled-logsub-bit-identical.test.ts);
    // the cheap per-branch indel side is recomputed in full.  EVOLMOVES_DISABLE_
    // PEELED_LOGSUB=1 forces the full re-score (A/B + DB cross-check).
    const usePeel = (typeof process === 'undefined') || process.env.EVOLMOVES_DISABLE_PEELED_LOGSUB !== '1';
    const hPrimeNodes = Array.from(GetTreeNodes(hPrime.tree));
    const rootHP = hPrimeNodes[hPrimeNodes.length - 1];
    const peelFwdSub = usePeel ? makePeeledLogSub(hPrime, params.sub, j, l, n, x, rootHP) : null;
    const peelFwdIndel = usePeel ? makePeeledLogIndel(hPrime, params, j, l, n, x) : null;
    const scoreLL = (
        peelSub: ReturnType<typeof makePeeledLogSub> | null,
        peelIndel: ReturnType<typeof makePeeledLogIndel> | null,
        hk: History, lm: BranchKey, mn: BranchKey, mx: BranchKey,
    ): { logIndel: Real; logSub: Real } => {
        if (peelSub && peelIndel) {
            const Llm = hk.branchLength.get(lm)!, Lmn = hk.branchLength.get(mn)!, Lmx = hk.branchLength.get(mx)!;
            return { logIndel: peelIndel.evaluate(Llm, Lmn, Lmx), logSub: peelSub.evaluate(Llm, Lmn, Lmx) };
        }
        return components(hk);
    };

    // --- forward weights W_k = π̂(τ',a_mx,θ_k)/q0(θ_k): full target re-score, a_mx FIXED, NO DP (FLAG 1) ---
    const logWs: Real[] = [];
    const fwdExtras: Map<string, StateSlot>[] = [];
    for (let c = 0; c < K; c++) {
        const newTimes = new Map(nodeTimes); newTimes.set(j, tms[c]);
        const newRates = new Map(clockRates);
        newRates.delete(makeBranchKey(i, j)); newRates.delete(makeBranchKey(j, k)); newRates.delete(lnKey);
        newRates.set(ikKey, rho_ik); newRates.set(ljKey, rho_lm); newRates.set(jnKey, rmns[c]); newRates.set(jxKey, rmxs[c]);
        const ext = new Map(currentExtra);
        ext.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
        ext.set('tree.clockRates', clockRatesStateSlot(newRates));
        const hk = { ...hPrime, branchLength: deriveBranchLengths(ext, hPrime.tree) };
        const { logIndel, logSub } = scoreLL(peelFwdSub, peelFwdIndel, hk, ljKey, jnKey, jxKey);
        const logPi = logIndel + logSub + sumTermLogProbs(terms, { history: hk, extra: ext });
        const logq0 = -Math.log(windowFwd) + ld(rmns[c]) + ld(rmxs[c]);
        logWs.push(Number.isFinite(logPi) ? logPi - logq0 : -Infinity);
        fwdExtras.push(ext);
    }
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return { h_prime: history, accepted: false, proposed: hPrime };

    // --- select θ_J ∝ W ---
    const targetSel = Math.log(rng()) + logZF;
    let accW = -Infinity, J = -1;
    for (let c = 0; c < K; c++) { accW = logSumExp([accW, logWs[c]]); if (accW >= targetSel) { J = c; break; } }
    if (J < 0) J = K - 1;
    const proposedExtra = fwdExtras[J];
    const hPrimeFinal = { ...hPrime, branchLength: deriveBranchLengths(proposedExtra, hPrime.tree) };

    // --- reverse: prune x at m=j in H', contract (l,j),(j,n)→(l,n); target (i,k) (FLAG 3) ---
    const Tdprime = MergeBranches(l, j, n, DeleteBranch(j, x, hPrimeFinal)[0])[0];
    const newTimesJ = nodeTimesFromState(proposedExtra)!;
    const revEdges = timeValidEdges(Tdprime.tree, newTimesJ, root, tX).filter((e) => e.edge !== lnKey);
    const windowRev = tI - Math.max(tX, tK);
    if (!(windowRev > 0) || !revEdges.some((e) => e.edge === ikKey)) {
        return { h_prime: history, accepted: false, proposed: hPrimeFinal };
    }

    // --- reverse weights: re-score H (x at j, a_old FIXED) at K reverse trials θ̃=(t_j,ρ_jk,ρ_jx);
    //     trial 0 = realized old (reproduces H); inherit ρ_ij:=ρ_ik(=ρ_ij old), ρ_ln:=ρ_lm(=ρ_ln old) ---
    const rho_jk_old = clockRates.get(makeBranchKey(j, k))!;
    const rho_jx_old = clockRates.get(jxKey)!;
    const tj_old = nodeTimes.get(j)!;
    // Reverse peel: same regraft node j, but its ORIGINAL neighbours i,k,x; the
    // three varying branches are (i,j),(j,k),(j,x).
    const ijKey = makeBranchKey(i, j), jkKey = makeBranchKey(j, k);
    const histNodes = Array.from(GetTreeNodes(history.tree));
    const rootH = histNodes[histNodes.length - 1];
    const peelRevSub = usePeel ? makePeeledLogSub(history, params.sub, j, i, k, x, rootH) : null;
    const peelRevIndel = usePeel ? makePeeledLogIndel(history, params, j, i, k, x) : null;
    const revLogWs: Real[] = [];
    for (let c = 0; c < K; c++) {
        let tj: Real, rjk: Real, rjx: Real;
        if (c === 0) { tj = tj_old; rjk = rho_jk_old; rjx = rho_jx_old; }
        else { tj = Math.max(tX, tK) + rng() * windowRev; rjk = Math.exp(M + S * standardNormal(rng)); rjx = Math.exp(M + S * standardNormal(rng)); }
        const newTimes = new Map(nodeTimes); newTimes.set(j, tj);
        const newRates = new Map(clockRates);
        newRates.set(ijKey, rho_ik);                 // inherited ρ_ij := ρ_ik
        newRates.set(jkKey, rjk);
        newRates.set(jxKey, rjx);
        newRates.set(lnKey, rho_lm);                 // inherited ρ_ln := ρ_lm
        const ext = new Map(currentExtra);
        ext.set('tree.nodeTimes', nodeTimesStateSlot(newTimes));
        ext.set('tree.clockRates', clockRatesStateSlot(newRates));
        const hk = { ...history, branchLength: deriveBranchLengths(ext, history.tree) };
        const { logIndel, logSub } = scoreLL(peelRevSub, peelRevIndel, hk, ijKey, jkKey, jxKey);
        const logPi = logIndel + logSub + sumTermLogProbs(terms, { history: hk, extra: ext });
        const logq0 = -Math.log(windowRev) + ld(rjk) + ld(rjx);
        revLogWs.push(Number.isFinite(logPi) ? logPi - logq0 : -Infinity);
    }
    const logZR = logSumExp(revLogWs);
    if (!Number.isFinite(logZR)) return { h_prime: history, accepted: false, proposed: hPrimeFinal };

    // --- A = ΣW_F/ΣW_R · Q_R/Q_F · |B_valid(τ')|/|B_valid(τ'')| ---
    const logA = (logZF - logZR) + (logQR - logQF) + (Math.log(fwdEdges.length) - Math.log(revEdges.length));
    if (Number.isNaN(logA)) throw new Error('tryTimeValidSlideReattachMTM: NaN logA');
    if (Math.log(rng()) < logA) {
        return { h_prime: hPrimeFinal, accepted: true, proposed: hPrimeFinal, logHR: logA, proposedExtra };
    }
    return { h_prime: history, accepted: false, proposed: hPrimeFinal, logHR: logA };
}

/**
 * `\slicebranch` (\secref{slicesample}): univariate slice sampling of one
 * branch length (Gibbs; accepts with probability one).  Runs `sliceSample` on
 * `t = log ℓ_b` for a chosen branch `b`, with the Jacobian-folded full
 * conditional `g̃(t) = log π(H | ℓ_b = e^t) + t` — one (synchronous) likelihood
 * evaluation per slice step (`makeTKFLogLikelihoodComponents`, untempered
 * `logIndel + logSub`, plus the prior).  Pairs with `\slidenode`: a topology
 * slide changes which branches exist, and `\slicebranch` relaxes their lengths.
 *
 * Returns a Gibbs `MoveOutcome` (`accepted: true`, `logHR: 0`); the runner
 * adopts the new length via `proposedExtra`'s canonical branch-length slot.
 * `branch` defaults to a uniform random branch; the tests pin a specific one.
 */
export function sliceBranchMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    priorLogProb: (h: History) => Real,
    w: number = 1,
    m: number = 10,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
    branch?: BranchKey,
): MoveOutcome {
    const branches = Array.from(history.tree);
    if (branches.length === 0) return { h_prime: history, accepted: false };
    const bk = branch ?? branches[Math.floor(rng() * branches.length)];
    const ell0 = history.branchLength.get(bk);
    if (ell0 === undefined || !(ell0 > 0)) return { h_prime: history, accepted: false };

    const components = makeTKFLogLikelihoodComponents(params);
    const withEll = (ell: number): History => {
        const newBL = new Map(history.branchLength);
        newBL.set(bk, ell);
        return { ...history, branchLength: newBL };
    };
    // g̃(t) = logL(H | ℓ_b = eᵗ) + log prior + t, with the +t Jacobian for the
    // log-length coordinate.  Non-positive / non-finite lengths score −∞.
    const gtilde = (t: number): number => {
        const ell = Math.exp(t);
        if (!(ell > 0) || !Number.isFinite(ell)) return -Infinity;
        const hT = withEll(ell);
        const { logIndel, logSub } = components(hT);
        const v = logIndel + logSub + priorLogProb(hT) + t;
        return Number.isFinite(v) ? v : -Infinity;
    };

    const tNew = sliceSample({ logDensity: gtilde }, Math.log(ell0), w, m, rng);
    const ellNew = Math.exp(tNew);
    const h_prime = withEll(ellNew);
    return {
        h_prime, accepted: true, proposed: h_prime, logHR: 0,
        proposedExtra: withBranchLengthSlot(currentExtra, currentExtra, h_prime),
    };
}

/**
 * `\slicedslidenode` (\secref{slidenode}, #94): the FIXED-MSA, sliced (Gibbs)
 * SlideNode.  Picks a degree-3 node `m` and pendant `x`, prunes `x` (→ reduced
 * tree `T'`), and jointly slice-samples (which branch of `T'` to graft onto,
 * offset `δ` along it) from the conditional via {@link sliceSampleMulti} — one
 * sheet per branch of `T'`, the coordinate the offset `δ ∈ (0, ℓ_e)` with the
 * branch total held fixed.  No Forward: each sheet's scorer rescores the CARRIED
 * homology at `(e, δ)` — the alignments on the new `(u,m),(m,v),(m,x)` branches
 * are deterministic projections of the FIXED MSA (`GetPair`), and only the two
 * sub-branch lengths move with `δ`.  Pure Gibbs (accepts w.p. 1, `logHR: 0`).
 *
 * reach is ∞ by construction: the sheet set is ALL branches of `T'` — a function
 * of `T'` alone (identical forward and reverse, the analogue of `\prunegraft`'s
 * deterministic `B'`), so the Gibbs update is detailed-balance-exact.  Locality
 * is supplied by the slice itself: a bumpy target gives short/empty far slices,
 * so distant branches self-prune (no finite-reach knob, which would make the
 * support state-dependent and break DB without a Hastings term).
 */
export function slicedSlideNodeMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    priorLogProb: (h: History) => Real,
    w: number = 0.5,
    mStep: number = 10,
    numSliceSamples: number = 128,
    currentExtra: Map<string, StateSlot> = emptyExtraState(),
): MoveOutcome {
    // 1. Pick the sliding node m (degree-3 internal) + pendant x; l0,n0 = the
    //    other two neighbours (the home branch of T').
    const internal: Node[] = [];
    for (const nd of GetTreeNodes(history.tree)) {
        if (degree(nd, history.tree) === 3) internal.push(nd);
    }
    if (internal.length === 0) return { h_prime: history, accepted: false };
    const m = internal[Math.floor(rng() * internal.length)];
    const nb = neighboursOf(m, history.tree);
    if (nb.length !== 3) return { h_prime: history, accepted: false };
    const x = nb[Math.floor(rng() * 3)];
    const others = nb.filter(z => z !== x);
    if (others.length !== 2) return { h_prime: history, accepted: false };
    const [l0, n0] = others;

    // 2. Fixed MSA + reduced tree T' (prune x, merge m out).  Fix the merged home
    //    branch alignment to the direct MSA projection (m no longer mediates it
    //    once x leaves home; only re-split when the home sheet is chosen).
    const M = BuildMSA(history);
    const seqLen_m = history.seqLen.get(m)!;
    const nameForM = history.nodeName.nodeToName.get(m);
    const [hM, hX, ell_mx] = DeleteBranch(m, x, history);
    const [Tprime] = MergeBranches(l0, m, n0, hM);
    const homeKey = makeBranchKey(l0, n0);
    // MergeBranches composed the home alignment THROUGH m (a_{l0 m} ∘ a_{m n0});
    // once x/m leave home, l0–n0 align directly, so use the direct MSA projection.
    // (Tprime is freshly built by MergeBranches, so this in-place set is safe.)
    {
        const [uh, vh] = parseBranch(homeKey);
        Tprime.pairwise.set(uh, vh, GetPair(M, uh, vh));
    }

    const components = makeTKFLogLikelihoodComponents(params);

    // 3. One sheet per branch of T' (reach = ∞).  Build each grafted history's
    //    structure once; the scorer only moves the two sub-branch lengths with δ.
    const sheets: SliceSheet[] = [];
    const builders: Array<(delta: number) => History> = [];
    const X0: number[] = [];
    let homeIdx = -1;
    for (const e of Tprime.tree) {
        const [u, v] = parseBranch(e);
        const ell_e = Tprime.branchLength.get(e)!;
        const a_um = GetPair(M, u, m), a_mv = GetPair(M, m, v), a_mx = GetPair(M, m, x);
        const build = (delta: number): History => {
            const splitH = SplitBranch(u, m, v, Tprime, delta, ell_e - delta, seqLen_m, a_um, a_mv, nameForM);
            return AddBranch(m, x, splitH, hX, ell_mx, a_mx);
        };
        const structure = build(ell_e / 2);   // tree + alignments fixed; δ only sets lengths
        const umKey = makeBranchKey(u, m), mvKey = makeBranchKey(m, v);
        const g = (delta: number): number => {
            if (!(delta > 0) || !(delta < ell_e)) return -Infinity;
            const bl = new Map(structure.branchLength);
            bl.set(umKey, delta);
            bl.set(mvKey, ell_e - delta);
            const Hd: History = { ...structure, branchLength: bl };
            const { logIndel, logSub } = components(Hd);
            const val = logIndel + logSub + priorLogProb(Hd);
            return Number.isFinite(val) ? val : -Infinity;
        };
        sheets.push({ logDensity: g, lower: 0, upper: ell_e });
        builders.push(build);
        if (e === homeKey) {
            homeIdx = sheets.length - 1;
            // current offset of m along the home branch, measured from u.
            X0.push(history.branchLength.get(makeBranchKey(u, m))!);
        } else {
            X0.push(ell_e / 2);   // search seed: branch midpoint
        }
    }
    if (homeIdx < 0) return { h_prime: history, accepted: false };

    // 4. Joint slice over (sheet, offset); adopt the draw (Gibbs).
    const res = sliceSampleMulti(sheets, homeIdx, X0, w, mStep, numSliceSamples, rng);
    const h_prime = builders[res.sheet](res.x);
    if (!isValidHistory(h_prime)) {
        // A degenerate projection should not occur; never silently corrupt the chain.
        const reasons: string[] = [];
        isValidHistory(h_prime, { logger: (s) => reasons.push(s) });
        throw new Error(`slicedSlideNodeMove produced an invalid history: [${reasons.join('; ')}]`);
    }
    return {
        h_prime, accepted: true, proposed: h_prime, logHR: 0,
        proposedExtra: withBranchLengthSlot(currentExtra, currentExtra, h_prime),
    };
}

// ───────────────────────── GibbsSPR (\secref{gibbsspr}) ─────────────────────────
//
// Multiple-try (Liu-Liang-Wong 2000) prune-and-regraft: prune subtree x at node
// j, then score reattachment to EVERY branch of the reduced tree T' and sample the
// destination ∝ posterior weight.  The per-candidate importance weight
//   log W_b = logTarget(H'_b) + prior(H'_b) − logProbSampledPaths − logProbSplit + log(l_b)
// is — by the keystone identity (`_diag_gibbsspr_marginal_keystone`) — the EXACT
// alignment-marginal (the sampled φ_mx cancels because q^F carries the exact
// conditional logProbAlign).  It is exactly PruneGraftAlign's own forward
// half-weight, so we reuse `pruneGraftAlignForward`; its breakdown also supplies the
// REVERSE densities, so the MTM home-branch reference needs no extra realignment.

/** Orient a target branch for a `pruneGraftAlignForward` call, mirroring
 *  `proposeAttachmentPoint`: `i` = the non-x neighbour of `j` whose subtree
 *  (with the `(j,nb)` edge cut) contains a target endpoint, `k` = the other
 *  non-x neighbour, `l` = the target endpoint reachable from `j`.  Returns null
 *  for a branch that cannot be oriented (should not happen for a non-x-side,
 *  non-j-incident branch). */
function orientGibbsTarget(
    tree: Tree, j: Node, x: Node, neighbours: Node[], targetBranch: BranchKey,
): { i: Node; k: Node; l: Node; n: Node } | null {
    const [tA, tB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbours) {
        if (nb === x) continue;
        const reach = reachableFromExcludingEdge(tree, nb, makeBranchKey(j, nb));
        if (reach.has(tA) || reach.has(tB)) { i = nb; break; }
    }
    if (i === null) return null;
    const k = neighbours.find(nb => nb !== i && nb !== x);
    if (k === undefined) return null;
    const reachFromJ = reachableFromExcludingEdge(tree, j, targetBranch);
    if (reachFromJ.has(tA)) return { i, k, l: tA, n: tB };
    if (reachFromJ.has(tB)) return { i, k, l: tB, n: tA };
    return null;
}

export interface GibbsCandidate {
    key: BranchKey;
    i: Node; k: Node; l: Node; n: Node;
    /** target branch length in the base history (contracted length for the home). */
    l_b: Real;
    isContracted: boolean;
}

/** Enumerate B'(T') — the branches of the reduced tree formed by pruning `(j,x)`
 *  and contracting `j`'s two non-x neighbours `[a,b]`.  Real non-x-side branches
 *  of `base` not incident to `j`, PLUS the contracted home branch `(a,b)`. */
export function enumerateGibbsCandidates(
    base: History, j: Node, x: Node, neighbours: Node[], contractedNonx: [Node, Node],
    /** Graph-distance cap from the pruned node `j` to a candidate's near endpoint
     *  (\secref{slidenode} sliced-realign / "reach-d gibbsSPR").  `∞` = the whole
     *  reduced tree (gibbsSPR proper, bit-identical default).  A finite reach keeps
     *  the realign-marginal SPR LOCAL; DB is preserved because graph distance is
     *  SYMMETRIC (`b ∈ S(e₀) ⟺ e₀ ∈ S(b)`) so the MTM `ΣW_b/ΣW̃_b` ratio over the
     *  local set is still exact (the weight is ∝ the marginal target).  The home
     *  (contracted) branch is distance 0 and always included. */
    reach: number = Infinity,
): GibbsCandidate[] {
    const tree = base.tree;
    const reachSansX = reachableFromExcludingEdge(tree, j, makeBranchKey(j, x));
    const depths = Number.isFinite(reach) ? bfsNodeDepths(tree, j) : null;
    const [a, b] = contractedNonx;
    const out: GibbsCandidate[] = [];
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachSansX.has(u) || !reachSansX.has(v)) continue;
        const o = orientGibbsTarget(tree, j, x, neighbours, bk);
        if (o === null) continue;
        // Distance from j to the near (j-reachable) endpoint l; symmetric in T',
        // so reach-d membership is forward/reverse-consistent.
        if (depths !== null && (depths.get(o.l) ?? Infinity) > reach) continue;
        out.push({ key: bk, ...o, l_b: base.branchLength.get(bk)!, isContracted: false });
    }
    const l_ab = base.branchLength.get(makeBranchKey(a, j))! + base.branchLength.get(makeBranchKey(j, b))!;
    out.push({ key: makeBranchKey(a, b), i: a, k: b, l: a, n: b, l_b: l_ab, isContracted: true });
    return out;
}

/** Forward half-weight of one reattachment candidate (PGA forward weight):
 *  `log W = logLHPrime + prior(H'_b) − logProbSampledPaths − logProbSplit + log(l_b)`.
 *  Returns the breakdown so the caller can adopt the selected candidate's history. */
export async function gibbsCandidateWeight(
    rng: RandomNumberGenerator, base: History, cand: GibbsCandidate, j: Node, x: Node,
    params: TKF92Params, bandWidth: Integer, priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number,
): Promise<{ logW: Real; bd: PGAForwardBreakdown }> {
    if (cand.isContracted) {
        // The contracted/home branch is the "stay" candidate — x is reattached where it
        // already is, which `pruneGraftAlignForward` cannot SplitAndAlign (the (i,k)
        // branch is not real pre-merge).  It is scored in place via `gibbsHomeWeight`
        // (SplitAndAlignProb), exactly as PruneGraftAlign scores its home branch — the
        // caller must route it there, never here.
        throw new Error('gibbsCandidateWeight: contracted branch must use gibbsHomeWeight.');
    }
    const l_jx = base.branchLength.get(makeBranchKey(j, x))!;
    const u = rng();
    const l_lm = u * cand.l_b;
    const bd = await pruneGraftAlignForward(
        rng, cand.i, j, x, cand.l, cand.n, base, l_lm, l_jx, bandWidth, params, maxProposalSeqLen,
    );
    if (!bd.valid || !isValidHistory(bd.h_prime)) return { logW: -Infinity, bd };
    const logW = bd.logLHPrime + priorLogProb(bd.h_prime)
        - bd.logProbSampledPaths - bd.logProbSplit + Math.log(cand.l_b);
    return { logW: Number.isFinite(logW) ? logW : -Infinity, bd };
}

/** Weight of the home/"stay" candidate — x reattached at the contracted branch
 *  (i,k), i.e. where it already sits.  Scored IN PLACE (no construction): sample
 *  auxiliary paths on the home's three branches {(i,j),(j,k),(j,x)} and score the
 *  existing split of (i,k) into (i,j)+(j,k) with x via `logSplitAndAlignProb`
 *  (the same primitive PruneGraftAlign uses for its home/reverse term).  Mirrors
 *  a real candidate's weight with SplitAndAlignProb in place of SplitAndAlign and
 *  logTarget(base) in place of logTarget(H'_b):
 *    log W = logTarget(base) + prior(base) − logProbSampledPaths − logSplitProb + log(l_home). */
export async function gibbsHomeWeight(
    rng: RandomNumberGenerator, base: History, i: Node, j: Node, k: Node, x: Node,
    l_home: Real, bandWidth: Integer, params: TKF92Params,
    priorLogProb: (h: History) => Real, logTarget: (h: History) => Promise<Real>,
): Promise<Real> {
    const tempTree = new Set<BranchKey>([
        makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x),
    ]);
    const [sp, logProbSampledPaths] = SamplePaths(rng, tempTree, i, base, params);
    const phi_ij = sp.get(i, j)!, phi_jk = sp.get(j, k)!, phi_jx = sp.get(j, x)!;
    const phi_ik = ComposeSmideStatePaths(phi_ij, phi_jk);
    // h_2: the SplitAndAlignProb score of the existing (i,k)-split — the same primitive
    // PruneGraftAlign uses for its home/reverse term.  (A diagnostic A/B run confirmed
    // the move is detailed-balance-correct both with and without this term — it modulates
    // the self-transition rate, not the stationary distribution — so it is kept as the
    // principled, PGA-mirroring form.)
    const logSplitProb = await logSplitAndAlignProb(
        i, j, k, x, base, phi_ik, phi_ij, phi_jk, phi_jx, BuildMSA(base), bandWidth, null, params,
    );
    const logW = (await logTarget(base)) + priorLogProb(base)
        - logProbSampledPaths - logSplitProb + Math.log(l_home);
    return Number.isFinite(logW) ? logW : -Infinity;
}

/** GibbsSPR — one multiple-try prune-and-regraft (\algoref{gibbsspr}).  Returns
 *  the MoveOutcome (the runner / DB harness applies the accept just like PGA, but
 *  the reported `logHR` is the full MTM log acceptance `logΣW_b − logΣW̃_b`). */
export async function gibbsSPRMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number = Infinity,
    /** Reach-d cap on the reattachment candidate set (\secref{slidenode}); `∞` =
     *  gibbsSPR proper.  A finite reach is the DB-exact local realign slide
     *  (`\slicedslidenodealign`): the realign-marginal MTM restricted to a
     *  symmetric graph-distance-d neighbourhood. */
    reach: number = Infinity,
): Promise<MoveOutcome> {
    // 1. Pick the prune (j, x) — uniform internal node, uniform neighbour.  The
    //    prune-selection probability is symmetric forward/reverse (same internal
    //    count, same degree) so it cancels and contributes no Hastings term.
    const nodes = GetTreeNodes(history.tree);
    const internal: Node[] = [];
    for (const nd of nodes) if (degree(nd, history.tree) >= 3) internal.push(nd);
    if (internal.length < 1) return { h_prime: history, accepted: false };
    const j = internal[Math.floor(rng() * internal.length)];
    const neighbours: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbours.push(v); else if (v === j) neighbours.push(u);
    }
    if (neighbours.length !== 3) return { h_prime: history, accepted: false };
    const x = neighbours[Math.floor(rng() * neighbours.length)];
    const nonx = neighbours.filter(nb => nb !== x) as [Node, Node];
    const homeKey = makeBranchKey(nonx[0], nonx[1]);

    const logTarget = makeTKFLogLikelihood(params);

    // 2. Forward: enumerate B' and score every candidate — real TARGET branches via
    //    SplitAndAlign (pruneGraftAlignForward), the HOME/contracted branch via
    //    SplitAndAlignProb (gibbsHomeWeight, x scored where it already sits).
    const candsF = enumerateGibbsCandidates(history, j, x, neighbours, nonx, reach);
    const fwd: { logW: Real; hPrime: History; bd: PGAForwardBreakdown | null; cand: GibbsCandidate }[] = [];
    for (const cand of candsF) {
        if (cand.isContracted) {
            const logW = await gibbsHomeWeight(
                rng, history, cand.i, j, cand.k, x, cand.l_b, bandWidth, params, priorLogProb, logTarget,
            );
            fwd.push({ logW, hPrime: history, bd: null, cand });
        } else {
            const { logW, bd } = await gibbsCandidateWeight(
                rng, history, cand, j, x, params, bandWidth, priorLogProb, maxProposalSeqLen,
            );
            fwd.push({ logW, hPrime: bd.h_prime, bd, cand });
        }
    }
    const logWs = fwd.map(f => f.logW);
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return { h_prime: history, accepted: false };

    // 3. Select b* ∝ W_b.
    const target = Math.log(rng()) + logZF;   // == log(u) + logΣW, i.e. u·ΣW in log-space
    let acc = -Infinity, starIdx = -1;
    for (let b = 0; b < fwd.length; b++) {
        acc = logSumExp([acc, logWs[b]]);
        if (acc >= target) { starIdx = b; break; }
    }
    if (starIdx < 0) starIdx = fwd.length - 1;   // numerical guard
    const star = fwd[starIdx];

    // Selecting the home/contracted branch is a "stay" — x is reattached where it
    // already is, so the proposed state IS H (a self-transition).  No reference set
    // or accept step is needed; the chain stays put.
    if (star.cand.isContracted || star.bd === null) {
        return { h_prime: history, accepted: false };
    }
    const hPrime = star.bd.h_prime;
    if (!isValidHistory(hPrime)) return { h_prime: history, accepted: false };

    // 4. Reference set at h'_{b*}: prune the SAME (j, x); j now sits between the split
    //    endpoints (l*, n*) of b*.  Strata:
    //      - homeKey=(i,k): the PRESENT state H — weight π(H)/q^R_{b*} from the
    //        selected move's reverse densities (no realignment);
    //      - the contracted branch (l*,n*)=b* (where x sits in h'_{b*}): the "stay"
    //        of h'_{b*}, scored in place via gibbsHomeWeight;
    //      - every other branch: a fresh reattachment from h'_{b*}.
    const nonxR: [Node, Node] = [star.cand.l, star.cand.n];
    const neighboursR: Node[] = [];
    for (const bk of hPrime.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighboursR.push(v); else if (v === j) neighboursR.push(u);
    }
    if (neighboursR.length !== 3) {
        throw new Error(`gibbsSPRMove: h'_{b*} midpoint node ${j} has degree ${neighboursR.length}, expected 3`);
    }
    const candsR = enumerateGibbsCandidates(hPrime, j, x, neighboursR, nonxR, reach);
    const logWtildes: Real[] = [];
    let homeFound = false;
    for (const cand of candsR) {
        if (cand.key === homeKey) {
            // home stratum reference = the present state H, weight π(H)/q^R_{b*}.
            homeFound = true;
            const bd = star.bd;
            const logWtildeHome = bd.logLHistory + priorLogProb(history)
                - bd.logProbSampledPathsPrime - bd.logProbSplitPrime + Math.log(cand.l_b);
            logWtildes.push(Number.isFinite(logWtildeHome) ? logWtildeHome : -Infinity);
        } else if (cand.isContracted) {
            // b* stratum: x's current spot in h'_{b*} — scored in place.
            const logW = await gibbsHomeWeight(
                rng, hPrime, cand.i, j, cand.k, x, cand.l_b, bandWidth, params, priorLogProb, logTarget,
            );
            logWtildes.push(logW);
        } else {
            const { logW } = await gibbsCandidateWeight(
                rng, hPrime, cand, j, x, params, bandWidth, priorLogProb, maxProposalSeqLen,
            );
            logWtildes.push(logW);
        }
    }
    if (!homeFound) {
        // The home branch (a,b) must reappear in the reverse candidate set — it is
        // the crux of MTM reversibility.  Its absence is a geometry bug, not a
        // numerical edge case, so fail loudly.
        throw new Error(`gibbsSPRMove: home branch ${homeKey} absent from the reverse candidate set.`);
    }
    const logZR = logSumExp(logWtildes);
    if (!Number.isFinite(logZR)) return { h_prime: history, accepted: false, proposed: hPrime };

    // 5. MTM accept A = min(1, ΣW / ΣW̃).
    const logA = logZF - logZR;
    if (Number.isNaN(logA)) {
        throw new Error('gibbsSPRMove produced NaN acceptance ratio.');
    }
    if (Math.log(rng()) < logA) {
        return {
            h_prime: hPrime, accepted: true, proposed: hPrime, logHR: logA,
            proposedExtra: withBranchLengthSlot(emptyExtraState(), emptyExtraState(), hPrime),
        };
    }
    return { h_prime: history, accepted: false, proposed: hPrime, logHR: logA };
}

/** Fixed-rate Exp pendant proposal `q` for `\spraPendantMTM` — SYMMETRIC
 *  forward/reverse (the rate is a run constant), so its only Hastings imprint is
 *  the explicit `−log q` factors below; never tie the rate to the (direction-
 *  dependent) current pendant or it would break detailed balance. */
function expProposalSample(rng: RandomNumberGenerator, rate: number): number { return -Math.log(rng()) / rate; }
function expProposalLogDensity(ell: number, rate: number): number { return Math.log(rate) - rate * ell; }

/** SPRA with the pendant length resampled (\secref{spraPendantMTM}, #103).
 *  Single-target Liu–Liang–Wong MTM (\cite{LiuLiangWong2000}) over `K` trial
 *  pairs `(u, ℓ_mx)` on ONE attachment-chosen target branch `(l,n)`: each trial
 *  grafts `x` at offset `u·ℓ_ln` with pendant `ℓ_mx ∼ q`, weight
 *    log W = logLHPrime + prior(H') − p₂ − h₁ + log ℓ_ln − log q(ℓ_mx)
 *  (the `\pgag` weight `mcmc-runner.ts:1575` plus the resampled-pendant term).
 *  The matched reverse is the present state as the home stratum (scored at the
 *  selected move's reverse density `p₁h₂`, with `−log q(ℓ_jx)`) together with
 *  `K−1` fresh reverse trials grafting `x` onto the reverse target `(i,k)` — a
 *  real branch in H'.  Accept `min(1, ΣW/ΣW̃)`.  Detailed balance is `\pgag`'s
 *  (LLW Theorem 1) unchanged; the home stratum carrying the current continuous
 *  `(u_r, ℓ_jx)` is what makes the continuous pendant resample reversible.
 *  Reduces to the baseline single-uniform-offset SPRA at `K=1` with `q` degenerate
 *  at `ℓ_jx`.  The attachment (prune + target branch) is the uniform
 *  `proposeAttachmentPoint`, symmetric forward/reverse (the reduced-tree candidate
 *  count is shared), so it contributes no Hastings term — as baseline SPRA. */
export async function spraPendantMTMMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number = Infinity,
    pendantTries: number = 4,
    pendantRate: number = 10,
): Promise<MoveOutcome> {
    const K = Math.max(1, Math.floor(pendantTries));
    const att = proposeAttachmentPoint(rng, history, false);
    if (att === null) return { h_prime: history, accepted: false };
    const { i, j, x, k, l, n, targetBranch } = att;
    const l_ln = history.branchLength.get(targetBranch)!;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;

    // 2. Forward: K trials (u, ℓ_mx) grafting x onto (l,n).
    const fwd: { logW: Real; bd: PGAForwardBreakdown | null }[] = [];
    for (let t = 0; t < K; t++) {
        const l_lm = rng() * l_ln;                       // offset on (l,n), simplex total preserved
        const l_mx = expProposalSample(rng, pendantRate); // resampled pendant
        let bd: PGAForwardBreakdown;
        try {
            bd = await pruneGraftAlignForward(rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params, maxProposalSeqLen);
        } catch (e) {
            if (e instanceof NoTracebackPathError) { fwd.push({ logW: -Infinity, bd: null }); continue; }
            throw e;
        }
        const ok = bd.valid && isValidHistory(bd.h_prime);
        const logW = ok
            ? bd.logLHPrime + priorLogProb(bd.h_prime) - bd.logProbSampledPaths - bd.logProbSplit
              + Math.log(l_ln) - expProposalLogDensity(l_mx, pendantRate)
            : -Infinity;
        fwd.push({ logW: Number.isFinite(logW) ? logW : -Infinity, bd });
    }
    const logWs = fwd.map(f => f.logW);
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return { h_prime: history, accepted: false };

    // 3. Select k* ∝ W.
    const targetSel = Math.log(rng()) + logZF;
    let acc = -Infinity, starIdx = -1;
    for (let t = 0; t < fwd.length; t++) {
        acc = logSumExp([acc, logWs[t]]);
        if (acc >= targetSel) { starIdx = t; break; }
    }
    if (starIdx < 0) starIdx = fwd.length - 1;
    const star = fwd[starIdx];
    if (star.bd === null || !star.bd.valid) return { h_prime: history, accepted: false };
    const hPrime = star.bd.h_prime;
    if (!isValidHistory(hPrime)) return { h_prime: history, accepted: false };

    // 4. Reference at H': home stratum (present state H via the selected move's
    //    reverse density p₁h₂) + (K−1) fresh reverse trials grafting x onto (i,k).
    const ikKey = makeBranchKey(i, k);
    const l_ik = hPrime.branchLength.get(ikKey);
    if (l_ik === undefined) throw new Error(`spraPendantMTMMove: merged branch ${ikKey} absent in H'.`);
    const logWtildeHome = star.bd.logLHistory + priorLogProb(history)
        - star.bd.logProbSampledPathsPrime - star.bd.logProbSplitPrime
        + Math.log(l_ik) - expProposalLogDensity(l_jx, pendantRate);
    const refWs: Real[] = [Number.isFinite(logWtildeHome) ? logWtildeHome : -Infinity];

    const neighboursR: Node[] = [];
    for (const bk of hPrime.tree) {
        const [a, b] = parseBranch(bk);
        if (a === j) neighboursR.push(b); else if (b === j) neighboursR.push(a);
    }
    const orientedR = orientGibbsTarget(hPrime.tree, j, x, neighboursR, ikKey);
    if (orientedR === null) throw new Error(`spraPendantMTMMove: cannot orient reverse target ${ikKey} at H'.`);
    for (let t = 0; t < K - 1; t++) {
        const l_im = rng() * l_ik;
        const l_mx = expProposalSample(rng, pendantRate);
        let bdR: PGAForwardBreakdown;
        try {
            bdR = await pruneGraftAlignForward(rng, orientedR.i, j, x, orientedR.l, orientedR.n, hPrime, l_im, l_mx, bandWidth, params, maxProposalSeqLen);
        } catch (e) {
            if (e instanceof NoTracebackPathError) { refWs.push(-Infinity); continue; }
            throw e;
        }
        const ok = bdR.valid && isValidHistory(bdR.h_prime);
        const logW = ok
            ? bdR.logLHPrime + priorLogProb(bdR.h_prime) - bdR.logProbSampledPaths - bdR.logProbSplit
              + Math.log(l_ik) - expProposalLogDensity(l_mx, pendantRate)
            : -Infinity;
        refWs.push(Number.isFinite(logW) ? logW : -Infinity);
    }
    const logZR = logSumExp(refWs);
    if (!Number.isFinite(logZR)) return { h_prime: history, accepted: false, proposed: hPrime };

    // 5. MTM accept A = min(1, ΣW/ΣW̃).
    const logA = logZF - logZR;
    if (Number.isNaN(logA)) throw new Error('spraPendantMTMMove produced NaN acceptance ratio.');
    if (Math.log(rng()) < logA) {
        return {
            h_prime: hPrime, accepted: true, proposed: hPrime, logHR: logA,
            proposedExtra: withBranchLengthSlot(emptyExtraState(), emptyExtraState(), hPrime),
        };
    }
    return { h_prime: history, accepted: false, proposed: hPrime, logHR: logA };
}

/** Pendant-length policy for {@link reattachMTM}: inherit ℓ_jx (q degenerate, no
 *  Hastings term) or resample ℓ_mx ∼ Exp(rate). */
export type PendantPolicy = 'inherited' | { rate: number };

/** Options for {@link reattachMTM} — the unified reattachment move
 *  (\secref{prunegraftalign}: \pgmtm/\pgamtm). */
export interface ReattachOpts {
    realign: boolean;              // true ⇒ \pgamtm (w_z weight); false ⇒ \pgmtm
    K: number;                     // length-tuple tries on the one target branch
    pendant: PendantPolicy;
    /** Attachment policy (\secref{attachpolicy}):
     *  - `'uniform'`: symmetric uniform pick over the reduced-tree candidate
     *    branches (no Hastings term — matches the validated PG/PGA base);
     *  - {@link DistanceWeightConfig}: distance-weighted reach-d slide, with the
     *    exact `log Z_fwd − log Z_rev` normalizer ratio
     *    ({@link distanceWeightedAttachmentProposal}).
     *
     *  The nearest-neighbour (`'nn'`/NNI) policy is deferred to the Mode-1 degree-2
     *  suppression refactor (`doc/proposals/mode1-degree2-suppression.md`): with no
     *  degree-2 root, NNI is the plain symmetric edge-first move (ratio 1, no
     *  selection term), so the earlier node-first count-ratio variant is dropped. */
    attach: 'uniform' | DistanceWeightConfig;
}

/** `reattachMTM` — the unified single-target × K-try reattachment MTM
 *  (\secref{prunegraftalign}).  `realign=true` is \pgamtm scored by the
 *  augmented-target **w_z** weight (DB-validated, `_stat_db_pga_mtm_wz`):
 *    log W      = (logLHPrime − logProbAlignFwd) + prior(H')
 *               + destLiftSum + log ℓ_ln − logProbMidFwd − log q(ℓ_mx)
 *    log W_home = (logLHistory − logProbAlignRev) + prior(H)
 *               + srcLiftSum + log ℓ_ik − logProbMidRev − log q(ℓ_jx)
 *  i.e. {@link spraPendantMTMMove}'s exact MTM structure with the (★) weight
 *  (logLHPrime − p₂ − h₁) replaced by the w_z augmented-target form (the pendant
 *  marginalised via the keystone, the destination path-lifts carried as target
 *  factors).  `q` degenerate ⇒ inherited pendant ⇒ the q terms drop.
 *
 *  The attachment-selection Hastings term `log q(reverse) − log q(forward)` is
 *  supplied by `opts.attach` (\secref{attachpolicy}) and ADDED to the MTM accept:
 *  `'uniform'` → 0 (symmetric); reach-d → exact `log Z_fwd − log Z_rev`
 *  ({@link distanceWeightedAttachmentProposal}).  The `(j,x)` prune is symmetric (j and
 *  the slid node m=j are both degree-3), and the offset/length correction rides in the
 *  w_z weight via `log ℓ_ln`/`log ℓ_ik`, so the attachment term is the complete extra
 *  factor.  (NNI attachment is deferred to the degree-2 suppression refactor —
 *  `doc/proposals/mode1-degree2-suppression.md` — where it is symmetric by construction.) */
export async function reattachMTM(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    maxProposalSeqLen: number,
    opts: ReattachOpts,
): Promise<MoveOutcome> {
    const K = Math.max(1, Math.floor(opts.K));
    const pend = opts.pendant;
    const drawMx = (): number => pend === 'inherited' ? NaN : expProposalSample(rng, pend.rate);
    const logQ = (ell: number): number => pend === 'inherited' ? 0 : expProposalLogDensity(ell, pend.rate);

    // Resolve the attachment policy (\secref{attachpolicy}).  `uniform` is symmetric
    // (no Hastings term); reach-d supplies the exact `log Z_fwd − log Z_rev` via
    // `logHRContribution` below.  (NNI is deferred to the degree-2 suppression
    // refactor, where it becomes the plain symmetric edge-first move.)
    const nniOnly = false;
    const attachmentProposal: AttachmentProposal =
        opts.attach === 'uniform' ? uniformAttachmentProposal
        : distanceWeightedAttachmentProposal(opts.attach);

    const att = attachmentProposal.sample(rng, history, nniOnly);
    if (att === null) return { h_prime: history, accepted: false };
    const { i, j, x, k, l, n, targetBranch } = att;
    const l_ln = history.branchLength.get(targetBranch)!;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;

    // Per-candidate forward dispatched on realign: \pgamtm realigns
    // (pruneGraftAlignForward, w_z marginal); \pgmtm carries the alignment through
    // (pruneGraftForward, plain target).  Both return a PGAForwardBreakdown whose
    // w_z pieces wzFwd/wzHome consume identically (\pgmtm sets logProbAlign*=0).
    const forward = (h: History, ii: Node, ll: Node, nn: Node, llm: Real, lmx: Real): Promise<PGAForwardBreakdown> =>
        opts.realign
            ? pruneGraftAlignForward(rng, ii, j, x, ll, nn, h, llm, lmx, bandWidth, params, maxProposalSeqLen)
            : pruneGraftForward(rng, ii, j, x, ll, nn, h, llm, lmx, params, maxProposalSeqLen);

    const wzFwd = (bd: PGAForwardBreakdown, ell_mx: number): Real => {
        const w = (bd.logLHPrime - bd.logProbAlignFwd) + priorLogProb(bd.h_prime)
            + bd.destLiftSum + Math.log(bd.lenLn) - bd.logProbMidFwd - logQ(ell_mx);
        return Number.isFinite(w) ? w : -Infinity;
    };

    // Forward: K trials (offset u, pendant ℓ_mx) grafting x onto (l,n).
    const fwd: { logW: Real; bd: PGAForwardBreakdown | null }[] = [];
    for (let t = 0; t < K; t++) {
        const l_lm = rng() * l_ln;
        const l_mx = pend === 'inherited' ? l_jx : drawMx();
        let bd: PGAForwardBreakdown;
        try {
            bd = await forward(history, i, l, n, l_lm, l_mx);
        } catch (e) {
            if (e instanceof NoTracebackPathError) { fwd.push({ logW: -Infinity, bd: null }); continue; }
            throw e;
        }
        const ok = bd.valid && isValidHistory(bd.h_prime);
        fwd.push({ logW: ok ? wzFwd(bd, l_mx) : -Infinity, bd });
    }
    const logWs = fwd.map(f => f.logW);
    const logZF = logSumExp(logWs);
    if (!Number.isFinite(logZF)) return { h_prime: history, accepted: false };

    // Select k* ∝ W.
    const targetSel = Math.log(rng()) + logZF;
    let acc = -Infinity, starIdx = -1;
    for (let t = 0; t < fwd.length; t++) {
        acc = logSumExp([acc, logWs[t]]);
        if (acc >= targetSel) { starIdx = t; break; }
    }
    if (starIdx < 0) starIdx = fwd.length - 1;
    const star = fwd[starIdx];
    if (star.bd === null || !star.bd.valid) return { h_prime: history, accepted: false };
    const hPrime = star.bd.h_prime;
    if (!isValidHistory(hPrime)) return { h_prime: history, accepted: false };

    // Reference set at H': home stratum (present H via the selected move's reverse
    // pieces, w_z home weight) + (K−1) fresh reverse trials grafting x onto (i,k).
    const logWtildeHome = (star.bd.logLHistory - star.bd.logProbAlignRev) + priorLogProb(history)
        + star.bd.srcLiftSum + Math.log(star.bd.lenIk) - star.bd.logProbMidRev - logQ(l_jx);
    const refWs: Real[] = [Number.isFinite(logWtildeHome) ? logWtildeHome : -Infinity];

    const ikKey = makeBranchKey(i, k);
    const l_ik = hPrime.branchLength.get(ikKey);
    if (l_ik === undefined) throw new Error(`reattachMTM: merged branch ${ikKey} absent in H'.`);
    const neighboursR: Node[] = [];
    for (const bk of hPrime.tree) {
        const [a, b] = parseBranch(bk);
        if (a === j) neighboursR.push(b); else if (b === j) neighboursR.push(a);
    }
    const orientedR = orientGibbsTarget(hPrime.tree, j, x, neighboursR, ikKey);
    if (orientedR === null) throw new Error(`reattachMTM: cannot orient reverse target ${ikKey} at H'.`);
    for (let t = 0; t < K - 1; t++) {
        const l_im = rng() * l_ik;
        const l_mx = pend === 'inherited' ? l_jx : drawMx();
        let bdR: PGAForwardBreakdown;
        try {
            bdR = await forward(hPrime, orientedR.i, orientedR.l, orientedR.n, l_im, l_mx);
        } catch (e) {
            if (e instanceof NoTracebackPathError) { refWs.push(-Infinity); continue; }
            throw e;
        }
        const ok = bdR.valid && isValidHistory(bdR.h_prime);
        refWs.push(ok ? wzFwd(bdR, l_mx) : -Infinity);
    }
    const logZR = logSumExp(refWs);
    if (!Number.isFinite(logZR)) return { h_prime: history, accepted: false, proposed: hPrime };

    // Outer attachment-selection Hastings: log q(reverse target | H') − log q(forward
    // target | H).  Zero for uniform; the exact count / Z ratio for nn / reach-d.  It
    // wraps the inner length-MTM on orthogonal (discrete branch) coordinates, so it
    // multiplies the MTM accept (verified exact at K=1; the inner K>1 LLW balance is
    // unchanged).  The K−1 reverse reference trials already graft onto (i,k); this term
    // corrects only for which target branch the forward vs reverse move selects.
    const logAttach = attachmentProposal.logHRContribution(history, hPrime, att, nniOnly);
    const logA = logZF - logZR + logAttach;
    if (Number.isNaN(logA)) throw new Error('reattachMTM produced NaN acceptance ratio.');
    if (Math.log(rng()) < logA) {
        return {
            h_prime: hPrime, accepted: true, proposed: hPrime, logHR: logA,
            proposedExtra: withBranchLengthSlot(emptyExtraState(), emptyExtraState(), hPrime),
        };
    }
    return { h_prime: history, accepted: false, proposed: hPrime, logHR: logA };
}

/**
 * `\slicedslidenodealign` (\secref{slidenode}, #95): the realign, LOCAL member of
 * the SlideNode family — the realign analogue of `\slicedslidenode` (#94).
 *
 * Per the marginal proof + independent verification
 * (`doc/proposals/slicedslidenodealign-marginal-proof.md`), a *pure-Gibbs* realign
 * slice does not close (marginalising the midpoint hits a state-path lift; fixing
 * it makes the scorer MSA-dependent).  The DB-correct realisation is `gibbsSPR`'s
 * augmented-MH (matched-reverse) MTM — which already samples reattachment ∝ the
 * exact realign-marginal weight — restricted to a `reach`-d neighbourhood.  That
 * restriction stays detailed-balance-exact because graph distance is SYMMETRIC
 * (`b ∈ S(e₀) ⟺ e₀ ∈ S(b*)`) and the weight is ∝ the marginal target, so the
 * `ΣW_b / ΣW̃_b` ratio over the LOCAL set is still exact (NOT a slice-height set,
 * which would be asymmetric and break DB).  `reach=∞` is `gibbsSPR` proper.
 */
export async function slicedSlideNodeAlignMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    priorLogProb: (h: History) => Real,
    reach: number,
    maxProposalSeqLen: number = Infinity,
): Promise<MoveOutcome> {
    return gibbsSPRMove(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, reach);
}

/** Async MCMC main loop.  Awaits the per-iteration kernel calls so
 *  WGSL dispatches can land. */
export async function runMCMC(
    initialHistory: History,
    config: MCMCConfig,
): Promise<MCMCResult> {
    const startIter = config.resumeIter ?? 0;
    const resumeRngCallCount = config.resumeRngCallCount ?? 0;
    const baseRng = resumeRngCallCount > 0
        ? fastForwardRNG(config.seed, resumeRngCallCount)
        : seededRNG(config.seed);
    const rng = withCallCount(baseRng);
    // The target likelihood is async: its Felsenstein column-sum runs on GPU
    // (f32) or CPU/WASM (f64) per the program-wide `gpuPolicy`, so the whole
    // chain scores on one tier (sampler == scorer; detailed balance preserved).
    //
    // F5.5 Phase 3a (registry version) — sampled parameters live in
    // `currentExtra` and are folded into TKF92Params by `tkf92ParamsFromState`
    // on demand (per likelihood eval, per kernel call).  No `currentParams`
    // cache, no rebuild-on-accept invariant: state-derivation is centralised
    // in `tkf92ParamsFromState`, which returns `config.params` by identity
    // (zero-cost fast path) when no canonical sampled-param slot is present.
    // F4.4 stepping-stone β-power: scale the untempered likelihood by β so
    // the chain targets π_β(θ) ∝ p(D|θ)^β · p(θ).  β=1 (or unset) is the
    // posterior — no-op.  β=0 is the prior — likelihood drops out.  Forbid
    // combining with `params.temperature*` (different sampling regime).
    const betaPower = config.betaPower ?? 1;
    if (!(betaPower >= 0 && betaPower <= 1 && Number.isFinite(betaPower))) {
        throw new Error(`runMCMC: betaPower must be in [0, 1], got ${betaPower}`);
    }
    if (betaPower !== 1) {
        const tSub = config.params.temperatureSub ?? config.params.temperature ?? 1;
        const tInd = config.params.temperatureIndel ?? config.params.temperature ?? 1;
        if (tSub !== 1 || tInd !== 1) {
            throw new Error(
                `runMCMC: betaPower=${betaPower} cannot be combined with non-trivial ` +
                `params.temperature*/temperatureSub/temperatureIndel (=${tSub}/${tInd}).  ` +
                `Use one tempering mechanism at a time — betaPower is the F4.4 linear ` +
                `β-power on the total likelihood, temperatureSub/Indel are per-component ` +
                `model tempering for replica exchange.`,
            );
        }
    }
    // `evalLL` re-derives the live TKF92Params from `currentExtra` on every
    // call via {@link tkf92ParamsFromState} (zero-cost fast path = object
    // identity when no canonical sampled-param slot is present).  The
    // mutable closure on `currentExtra` keeps the function-pointer type
    // unchanged at call sites — sites still pass a History; the params
    // come implicitly through the chain's extra-state.
    const evalLLCore = async (h: History): Promise<Real> => {
        const params = tkf92ParamsFromState(currentExtra, config.params);
        return makeTKFLogLikelihood(params)(h);
    };
    const evalLL: (h: History) => Promise<Real> = betaPower === 1
        ? evalLLCore
        : betaPower === 0
            ? async (_h: History) => 0
            : async (h: History) => betaPower * await evalLLCore(h);
    resetTierUsage(); // run-scoped tier tally (one chain per worker process in the campaign)

    // Snapshot configuration validation.
    if (config.snapshotPath !== undefined && !config.alphabet) {
        throw new Error('runMCMC: alphabet required when snapshotPath is set');
    }
    if (config.errorSnapshotPath !== undefined && !config.alphabet) {
        throw new Error('runMCMC: alphabet required when errorSnapshotPath is set');
    }
    const snapshotInterval = config.snapshotInterval ?? 0;

    // Prior terms.  Mirrors mcmc-runner.ts pattern: chain target is
    // `logLikelihood(h) + priorLogProb(h)`; move-accept ratios include
    // only the *prior delta* (each kernel's reported HR already covers
    // the likelihood-ratio term for AS/PGA/PG).
    const terms = config.priorTerms ?? [];
    // F5.5 Stage 2: track `extra` (term-introduced sampled state) through the
    // chain.  Initialize by walking each term's `sampleInitial` in registration
    // order so later terms can read earlier-populated slots.  No-op for terms
    // with empty `stateSchema` (the only in-tree term today,
    // exponentialBranchLengthPrior, returns an empty Map).
    let currentExtra: Map<string, StateSlot> = emptyExtraState();
    if (config.resumeExtra !== undefined) {
        currentExtra = config.resumeExtra;
    } else {
        for (const term of terms) {
            const partial: ChainState = { history: initialHistory, extra: currentExtra };
            const slots = term.sampleInitial(rng, partial);
            for (const [name, slot] of slots) currentExtra.set(name, slot);
        }
    }
    // F5.5 Phase 3a (registry version) — validate at chain start that no
    // two terms claim the same canonical sampled-parameter slot and that
    // each canonical slot is declared with the registry-required kind.
    // Catches the order-dependence footgun the old `paramsOverlay` had no
    // way to detect.  Throws on violation.
    validateCanonicalSlotOwnership(terms, TKF92_SLOT_SPECS);
    // F3 (\secref{timetree}) — resolve the tree-state mode from the slots the
    // terms / resume populated, BEFORE seeding the Mode-1 branch-length slot
    // (which would otherwise collide with the Mode-2 slots).  Mode 1 (every
    // chain today) returns 'mode1' and proceeds unchanged.
    const treeMode = validateTreeStateMode(currentExtra);
    if (treeMode === 'mode2') {
        // Enforce the rate–time calibration mandate (\secref{calibration}).
        validateCalibrationMandate(terms, currentExtra, initialHistory.tree);
        // Mode-2 branch lengths are DERIVED B_n = clockRate_n·(t_parent−t_n)
        // (\eqref{eq:timetreebranchlength}).  The likelihood reads
        // history.branchLength directly, so seed the working history with the
        // derived lengths; the time-tree moves (\secref{timetreemoves}) keep
        // history.branchLength in sync by re-deriving on every proposal.  No
        // tree.branchLengths slot in Mode 2 (mutually exclusive with the Mode-2
        // slots; the per-accept mirror below is gated to Mode 1).
        initialHistory = { ...initialHistory, branchLength: deriveBranchLengths(currentExtra, initialHistory.tree) };
    } else {
        // F3.2 Stage A (Mode 1) — populate the canonical `'tree.branchLengths'`
        // slot from the initial history's branch lengths.  System-owned slot;
        // not claimed by any term.  Subsequent stages migrate operators to
        // write to this slot via extraPatch; for now the slot is a passive
        // mirror refreshed after every accepted move.
        currentExtra.set('tree.branchLengths', branchLengthsStateSlot(initialHistory.branchLength));
    }

    // priorLogProb reads `currentExtra` via closure — when the runner accepts
    // a topology move whose `onHistoryProposed` hook patched extra-state, the
    // assignment below propagates to subsequent prior evaluations naturally.
    const priorLogProb: (h: History) => Real = terms.length === 0
        ? () => 0
        : (h: History) => sumTermLogProbs(terms, { history: h, extra: currentExtra });

    let current = initialHistory;
    let currentLL = await evalLL(current);
    let currentPrior = priorLogProb(current);
    const recordPerIter = config.recordPerIter ?? false;
    const recordSampled = config.recordSampledHistories ?? !(config.skipSampledHistoriesStorage ?? false);
    const moveTypeKeys = ['alignSubtree', 'alignBranch', 'alignNode', 'alignBranchFull', 'alignNodeFull',
        'pruneGraftAlign', 'pruneGraft', 'gibbsSPR',
        'nniAlign', 'nni', 'treeScale', 'branchSlide',
        'sliceBranch', 'slideNode', 'slideNodeAlign', 'slicedSlideNode', 'slicedSlideNodeAlign',
        'spraPendantMtm', 'timeValidSlideMtm', 'timeValidSlide', 'timeValidSlideReattachMtm', 'termOperator'] as const;
    const wallByMove = new Map<string, MoveWallStats>(
        moveTypeKeys.map((k) => [k, { sumMs: 0, sumMsSq: 0, count: 0 }]),
    );
    // BAli-Phy-bar observability: ESJD + topology RF-jump per move type.
    const moveObs = new Map<string, MoveObsStats>(
        moveTypeKeys.map((k) => [k, { sumEsjd: 0, sumRfJump: 0, topoChanges: 0 }]),
    );
    const thinning = config.thinning ?? 1;
    if (thinning < 1) throw new Error(`thinning must be >= 1; got ${thinning}`);
    const burnIn = config.burnIn ?? 0;
    if (burnIn < 0) throw new Error(`burnIn must be >= 0; got ${burnIn}`);

    const result: MCMCResult = {
        finalHistory: current,
        acceptanceCounts: {
            alignSubtree: { accepted: 0, proposed: 0 },
            alignBranch: { accepted: 0, proposed: 0 },
            alignNode: { accepted: 0, proposed: 0 },
            alignBranchFull: { accepted: 0, proposed: 0 },
            alignNodeFull: { accepted: 0, proposed: 0 },
            pruneGraftAlign: { accepted: 0, proposed: 0 },
            pruneGraft: { accepted: 0, proposed: 0 },
            gibbsSPR: { accepted: 0, proposed: 0 },
            nniAlign: { accepted: 0, proposed: 0 },
            nni: { accepted: 0, proposed: 0 },
            treeScale: { accepted: 0, proposed: 0 },
            branchSlide: { accepted: 0, proposed: 0 },
            sliceBranch: { accepted: 0, proposed: 0 },
            slideNode: { accepted: 0, proposed: 0 },
            slideNodeAlign: { accepted: 0, proposed: 0 },
            slicedSlideNode: { accepted: 0, proposed: 0 },
            slicedSlideNodeAlign: { accepted: 0, proposed: 0 },
            spraPendantMtm: { accepted: 0, proposed: 0 },
            timeValidSlideMtm: { accepted: 0, proposed: 0 },
            timeValidSlide: { accepted: 0, proposed: 0 },
            timeValidSlideReattachMtm: { accepted: 0, proposed: 0 },
            termOperator: { accepted: 0, proposed: 0 },
        },
        termOpAcceptanceCounts: new Map(),
        moveObs,
        logHRs: [],
        logLikelihoods: [],
        logPriors: [],
        sampledHistories: [],
        logLikelihoodThinned: [],
        logPriorThinned: [],
        burnInRecords: 0,
        lengthCapRejections: 0,
        wallClockHit: false,
        stoppedReason: 'iterations',
        // Placeholder; the real projection is assembled from the flat arrays
        // just before `return result`.
        trace: {
            logLikelihood: [], acceptanceRates: new Map(), errorCounts: new Map(),
            wallClockByMoveType: new Map(), sampledHistories: [], treeDistance: [],
            alignmentDistance: [], totalSeqLength: [], maxSeqLength: [], wallClockMs: [],
            burnInRecords: 0, lengthCapRejections: 0,
        },
    };
    if (recordPerIter) {
        result.perIterMoveType = [];
        result.perIterAccepted = [];
    }

    // #71: these are `let` (not `const`) so auto-weighting can rewrite them
    // in place — `selectMove` reads them through its closure, so updating the
    // scalars retunes the proposal mix with no other change.  When
    // `adaptMoveWeights` is false they are never reassigned ⇒ bit-identical.
    let wAS = config.moveWeights.alignSubtree;
    let wAB = config.moveWeights.alignBranch ?? 0;
    let wAN = config.moveWeights.alignNode ?? 0;
    let wABF = config.moveWeights.alignBranchFull ?? 0;
    let wANF = config.moveWeights.alignNodeFull ?? 0;
    let wPGA = config.moveWeights.pruneGraftAlign;
    let wPG = config.moveWeights.pruneGraft;
    let wGSPR = config.moveWeights.gibbsSpr ?? 0;
    let wNNIA = config.moveWeights.nniAlign ?? 0;
    let wNNI = config.moveWeights.nni ?? 0;
    let wTS = config.moveWeights.treeScale ?? 0;
    let wBS = config.moveWeights.branchSlide ?? 0;
    let wSB = config.moveWeights.sliceBranch ?? 0;
    let wSN = config.moveWeights.slideNode ?? 0;
    let wSNA = config.moveWeights.slideNodeAlign ?? 0;
    let wSSN = config.moveWeights.slicedSlideNode ?? 0;
    let wSSNA = config.moveWeights.slicedSlideNodeAlign ?? 0;
    let wSPM = config.moveWeights.spraPendantMtm ?? 0;
    let wTVSM = config.moveWeights.timeValidSlideMtm ?? 0;
    let wTVS = config.moveWeights.timeValidSlide ?? 0;
    let wTVSR = config.moveWeights.timeValidSlideReattachMtm ?? 0;
    // SlideNode-family tunables (\secref{slidenode}).
    const slideReach = config.slideReach ?? Infinity;
    const slideDecay = config.slideDecay ?? 1;
    const sliceWidth = config.sliceWidth ?? 1;
    const sliceSteps = config.sliceSteps ?? 10;
    const numSliceSamples = config.numSliceSamples ?? 128;
    // spraPendantMtm (\secref{spraPendantMTM}) tunables.
    const pendantTries = config.pendantTries ?? 4;
    // Fixed Exp pendant-proposal rate: a RUN CONSTANT (symmetric fwd/rev → DB-safe).
    // When not set (or ≤0) default to 1/mean-initial-branch-length so the proposed
    // pendant lengths match the data scale (protein ≈0.4, DNA ≈0.1) rather than a
    // one-size constant; computed once from the initial history so it never drifts.
    const pendantRate = (config.pendantRate !== undefined && config.pendantRate > 0)
        ? config.pendantRate
        : (() => {
            let s = 0, c = 0;
            for (const v of initialHistory.branchLength.values()) { s += v; c++; }
            const mean = c > 0 ? s / c : 0.1;
            return mean > 0 ? 1 / mean : 10;
        })();
    // timeValidSlideMtm (\secref{timevalidspr}, #111): the created-rate marginal
    // (UCLN hyperparameters) the move draws reattachment rates from.  Sourced from
    // the single `priorTerms` entry that declares `clockHyper` (the uclnClockTerm).
    let uclnHyper: { logMean: Real; logSd: Real } | undefined;
    for (const t of terms) if (t.clockHyper !== undefined) uclnHyper = t.clockHyper;
    if ((wTVSM > 0 || wTVS > 0 || wTVSR > 0) && uclnHyper === undefined) {
        throw new Error(
            'runMCMC: timeValidSlide/timeValidSlideMtm move requires a uclnClockTerm in priorTerms ' +
            '(the created-rate marginal the move draws reattachment clock rates from).',
        );
    }
    // F5.5 Stage 2B — flatten term-provided operators into the move pool.
    // Each operator (e.g. `mvSkylineNeSlide`, a Dirichlet-on-exchangeabilities
    // proposal) carries an optional `weight` field (default 1); we sum these
    // alongside the built-in move weights so the user can balance kernel-mix
    // and term-introduced moves through a single weighting scheme.
    const termOps: { termName: string; op: Operator; weight: Real }[] = [];
    for (const t of terms) {
        for (const op of t.operators) {
            termOps.push({ termName: t.name, op, weight: op.weight ?? 1 });
        }
    }
    // F5.5 extension F: per-op window for adaptive step-size driving.
    // We track `recentAccepted` / `recentProposed` since the last
    // `adapt` call so each op sees the rate of its recent regime, not
    // a stale cumulative mean.  Only allocated when at least one op
    // declares `adapt` — backward compat for the existing terms.
    const ADAPT_INTERVAL_ITERS = 100;
    const adaptiveOps = termOps.filter(({ op }) => op.adapt !== undefined);
    const adaptWindow: Map<number, { accepted: number; proposed: number }> = new Map();
    if (adaptiveOps.length > 0) {
        for (let i = 0; i < termOps.length; i++) {
            if (termOps[i].op.adapt !== undefined) {
                adaptWindow.set(i, { accepted: 0, proposed: 0 });
            }
        }
    }
    const wTermOps = termOps.reduce((s, { weight }) => s + weight, 0);
    // #71: `let` so the periodic re-tune can keep it consistent with the
    // rewritten weight scalars (the active-builtin total is held constant, so
    // this only ever drifts by float-rounding — recomputed defensively).
    let totalWeight = wAS + wAB + wAN + wABF + wANF + wPGA + wPG + wGSPR + wNNIA + wNNI + wTS + wBS + wSB + wSN + wSNA + wSSN + wSSNA + wSPM + wTVSM + wTVS + wTVSR + wTermOps;
    if (totalWeight <= 0) {
        throw new Error('runMCMC: at least one move weight must be > 0');
    }
    const logScaleBound = config.logScaleBound ?? 0.5;

    // #71 — auto-adjusting kernel (move-mix) weights state.  `mwActive` is the
    // set of BUILT-IN moves that start with positive weight; only these are
    // adapted (term-operators and disabled moves are untouched).  `mwActiveTotal`
    // is the constant their weights are renormalised back to each round, so the
    // built-in/term-op balance and `totalWeight` stay fixed.  All state is inert
    // unless `adaptMoveWeights` is set.
    const adaptMoveWeights = config.adaptMoveWeights ?? false;
    const mwAdaptInterval = config.moveWeightAdaptInterval ?? 200;
    const mwGain0 = config.moveWeightAdaptGain ?? 0.4;
    if (mwAdaptInterval < 1) {
        throw new Error(`moveWeightAdaptInterval must be >= 1; got ${mwAdaptInterval}`);
    }
    const mwInitial: [MoveType, number][] = [
        ['alignSubtree', wAS], ['alignBranch', wAB], ['alignNode', wAN],
        ['alignBranchFull', wABF], ['alignNodeFull', wANF],
        ['pruneGraftAlign', wPGA], ['pruneGraft', wPG], ['gibbsSPR', wGSPR],
        ['nniAlign', wNNIA], ['nni', wNNI], ['treeScale', wTS], ['branchSlide', wBS],
        ['sliceBranch', wSB], ['slideNode', wSN], ['slideNodeAlign', wSNA],
        ['slicedSlideNode', wSSN], ['slicedSlideNodeAlign', wSSNA],
        ['spraPendantMtm', wSPM], ['timeValidSlideMtm', wTVSM], ['timeValidSlide', wTVS],
        ['timeValidSlideReattachMtm', wTVSR],
    ];
    const mwActive: MoveType[] = mwInitial.filter(([, w]) => w > 0).map(([m]) => m);
    const mwCur = new Map<MoveType, number>(mwInitial.filter(([, w]) => w > 0));
    const mwActiveTotal = mwActive.reduce((s, m) => s + mwCur.get(m)!, 0);
    // Windowed ESJD accumulators (squared jump in log-target) + proposal counts,
    // reset every `mwAdaptInterval` iters so each re-tune sees the recent regime.
    const mwEsjd = new Map<MoveType, number>(mwActive.map((m) => [m, 0]));
    const mwProp = new Map<MoveType, number>(mwActive.map((m) => [m, 0]));
    // Seedable so a multi-block chain (replica exchange) keeps the gain decaying
    // across blocks instead of resetting it every block (see `moveWeightAdaptCount0`).
    let mwAdaptCount = config.moveWeightAdaptCount0 ?? 0;

    // Length cap.  Mirror mcmc-runner.ts §"Hard cap on internal seq
    // lengths": ratio cap on internals (default 2× max-leaf), plus an
    // optional absolute cap on every node.
    const ratio = config.maxInternalSeqLenRatio ?? 2;
    if (ratio < 1) throw new Error(`maxInternalSeqLenRatio must be >= 1; got ${ratio}`);
    let maxLeafLen = 0;
    for (const [n, len] of initialHistory.seqLen.entries()) {
        if (degree(n, initialHistory.tree) === 1 && len > maxLeafLen) maxLeafLen = len;
    }
    const lengthCap = ratio * maxLeafLen;
    const absSeqCap = config.maxSeqLength ?? Infinity;
    // #76 — effective cap handed to the realignment kernels so they reject an
    // over-length proposal BEFORE the O(L²) DP (the post-acceptance reversion
    // below would reject it anyway; this just bounds the per-iter cost so a hot
    // tempered rung can't generate a runaway-length proposal that hangs).
    const proposalSeqCap = Math.min(lengthCap, absSeqCap);
    if (Number.isFinite(absSeqCap) && absSeqCap < 1) {
        throw new Error(`maxSeqLength must be >= 1; got ${absSeqCap}`);
    }
    const branchLengthCap = config.maxBranchLength ?? Infinity;
    if (Number.isFinite(branchLengthCap) && branchLengthCap <= 0) {
        throw new Error(`maxBranchLength must be > 0; got ${branchLengthCap}`);
    }
    const respectsLengthCap = (h: History): boolean => {
        if (Number.isFinite(absSeqCap)) {
            for (const L of h.seqLen.values()) if (L > absSeqCap) return false;
        }
        if (Number.isFinite(branchLengthCap)) {
            for (const t of h.branchLength.values()) if (t > branchLengthCap) return false;
        }
        if (!Number.isFinite(lengthCap)) return true;
        for (const [n, len] of h.seqLen.entries()) {
            if (len > lengthCap && degree(n, h.tree) !== 1) return false;
        }
        return true;
    };

    // Wall-clock cap.
    const wallClockCapMs = (config.maxWallClockSeconds ?? 1800) * 1000;
    const wallClockStartMs = Date.now();

    type MoveSelection =
        | { kind: 'builtin'; type: MoveType }
        | { kind: 'termOp'; index: Integer };
    function selectMove(u: number): MoveSelection {
        let acc = 0;
        acc += wAS;   if (u < acc) return { kind: 'builtin', type: 'alignSubtree' };
        acc += wAB;   if (u < acc) return { kind: 'builtin', type: 'alignBranch' };
        acc += wAN;   if (u < acc) return { kind: 'builtin', type: 'alignNode' };
        acc += wABF;  if (u < acc) return { kind: 'builtin', type: 'alignBranchFull' };
        acc += wANF;  if (u < acc) return { kind: 'builtin', type: 'alignNodeFull' };
        acc += wPGA;  if (u < acc) return { kind: 'builtin', type: 'pruneGraftAlign' };
        acc += wPG;   if (u < acc) return { kind: 'builtin', type: 'pruneGraft' };
        acc += wGSPR; if (u < acc) return { kind: 'builtin', type: 'gibbsSPR' };
        acc += wNNIA; if (u < acc) return { kind: 'builtin', type: 'nniAlign' };
        acc += wNNI;  if (u < acc) return { kind: 'builtin', type: 'nni' };
        acc += wTS;   if (u < acc) return { kind: 'builtin', type: 'treeScale' };
        acc += wBS;   if (u < acc) return { kind: 'builtin', type: 'branchSlide' };
        acc += wSB;   if (u < acc) return { kind: 'builtin', type: 'sliceBranch' };
        acc += wSN;   if (u < acc) return { kind: 'builtin', type: 'slideNode' };
        acc += wSNA;  if (u < acc) return { kind: 'builtin', type: 'slideNodeAlign' };
        acc += wSSN;  if (u < acc) return { kind: 'builtin', type: 'slicedSlideNode' };
        acc += wSSNA; if (u < acc) return { kind: 'builtin', type: 'slicedSlideNodeAlign' };
        acc += wSPM;  if (u < acc) return { kind: 'builtin', type: 'spraPendantMtm' };
        acc += wTVSM; if (u < acc) return { kind: 'builtin', type: 'timeValidSlideMtm' };
        acc += wTVS;  if (u < acc) return { kind: 'builtin', type: 'timeValidSlide' };
        acc += wTVSR; if (u < acc) return { kind: 'builtin', type: 'timeValidSlideReattachMtm' };
        // F5.5 Stage 2B — term-provided operator.  Cumulative pass through
        // termOps in declaration order; numerical rounding at the tail end
        // safely falls into the last termOp (or branchSlide if termOps is
        // empty, since wBS + wTermOps == 0 means we never reach this branch).
        for (let i = 0; i < termOps.length; i++) {
            acc += termOps[i].weight;
            if (u < acc) return { kind: 'termOp', index: i };
        }
        // Numerical fallback (rounding at the right edge of totalWeight).
        return termOps.length > 0
            ? { kind: 'termOp', index: termOps.length - 1 }
            : { kind: 'builtin', type: 'branchSlide' };
    }

    // Snapshot writer.
    const writeSnapshotAsync = (iter: Integer, failed?: boolean, error?: Error) => {
        const path = failed ? config.errorSnapshotPath! : config.snapshotPath!;
        const snapshot: MCMCSnapshot = {
            iter,
            history: historyToCigarTree(current, undefined, config.alphabet!),
            currentLogLikelihood: currentLL,
            rngSeed: config.seed,
            rngCallCount: rng.getCallCount(),
            acceptanceCounts: Object.fromEntries(
                Object.entries(result.acceptanceCounts),
            ),
            errorCounts: {},
            burnInRecords: result.burnInRecords,
            alphabet: [...config.alphabet!],
            failedIter: failed,
            errorMessage: error?.message,
            errorStack: error?.stack,
            timestampMs: Date.now(),
            // F5.5 Stage 2: persist `ChainState.extra` iff any term has
            // populated it (avoids a no-op field on every legacy snapshot).
            // F3.2 Stage A — system-managed `tree.*` slots are ephemeral
            // runtime mirrors regenerable from history.branchLength on resume;
            // exclude them from snapshot to preserve back-compat with legacy
            // snapshots (no spurious `extra` field on chains without
            // term-introduced sampled state).
            extra: (() => {
                const persisted = new Map<string, StateSlot>();
                for (const [k, v] of currentExtra) {
                    if (k.startsWith('tree.')) continue;
                    persisted.set(k, v);
                }
                return persisted.size > 0 ? serializeExtra(persisted) : undefined;
            })(),
        };
        fs.writeFileSync(path, JSON.stringify(snapshot));
    };

    let currentIter = startIter;
    // #174: linear-space SMIDE Forward for this run when a finite budget is set.
    const prevForwardMemoryBudget = getForwardMemoryBudget();
    setForwardMemoryBudget(config.forwardMemoryBudget ?? Infinity);
    // Program-wide GPU policy for this run (swarm workloads typically pin the
    // Forward to CPU via 'felsenstein'/'neither').  Run-scoped: restored below.
    const prevGpuPolicy = getGpuPolicyRaw();
    if (config.gpuPolicy) setGpuPolicy(config.gpuPolicy);
    try {
    for (let iter = startIter; iter < config.numIterations; iter++) {
        currentIter = iter;
        if (Number.isFinite(wallClockCapMs)
            && Date.now() - wallClockStartMs > wallClockCapMs) {
            result.wallClockHit = true;
            result.stoppedReason = 'wallClock';
            break;
        }

        const h_pre = current;
        const rngCallCountBefore = rng.getCallCount() + resumeRngCallCount;
        // Re-derive live TKF92Params from currentExtra at the top of each
        // iter (object-identity fast path when no canonical slot is set —
        // zero overhead for legacy chains).  Used by every move-kernel call
        // below; the accept block re-derives independently via evalLL when
        // the move's proposedExtra changes currentExtra.
        const iterParams = tkf92ParamsFromState(currentExtra, config.params);
        const sel = selectMove(rng() * totalWeight);
        // For wall-clock + perIterMoveType + onProposal callbacks, lumped
        // term-ops report as `'termOperator'`; per-op detail goes into
        // `result.termOpAcceptanceCounts` keyed by `${termName}.${opName}`.
        const moveType: MoveType = sel.kind === 'builtin' ? sel.type : 'termOperator';
        if (config.onIterStart) config.onIterStart(iter, moveType, current);
        result.acceptanceCounts[moveType].proposed++;
        const _moveT0 = Date.now();
        // #71: snapshot the log-target BEFORE the move so we can score its
        // squared jump (ESJD).  Pure local read of the chain's current
        // {LL, prior} — no RNG/state touched ⇒ safe to compute unconditionally.
        const _targetBefore = currentLL + currentPrior;

        let outcome: MoveOutcome;
        try {
        if (sel.kind === 'termOp') {
            // F5.5 Stage 2B — term-provided operator dispatch.  The operator
            // returns a fresh ChainState + log-Hastings ratio.  M-H accept
            // adds the target delta:
            //    logAccept = op.logHR
            //              + (newLL - currentLL)
            //              + (newPrior - currentPrior).
            // newLL re-evaluates with newParams = assembleParams(proposed.extra)
            // — so an op that changes a paramsOverlay slot (e.g. GTR Q matrix
            // entries) sees its likelihood change correctly.
            const { termName, op } = termOps[sel.index];
            const opKey = `${termName}.${op.name}`;
            if (!result.termOpAcceptanceCounts.has(opKey)) {
                result.termOpAcceptanceCounts.set(opKey, { accepted: 0, proposed: 0 });
            }
            result.termOpAcceptanceCounts.get(opKey)!.proposed++;

            const { proposed: proposedState, logHR: opLogHR } =
                op.propose({ history: current, extra: currentExtra }, rng);
            // Derive params from the PROPOSED extra so an op that changes
            // a canonical sampled-param slot (e.g. GTR exchangeabilities)
            // scores its proposal under the changed Q matrix.  Identity
            // fast path when nothing canonical changed.
            const newParams = tkf92ParamsFromState(proposedState.extra, config.params);
            const newLogLikelihood = newParams === iterParams
                ? makeTKFLogLikelihood(iterParams)  // same factory either way; cached identity
                : makeTKFLogLikelihood(newParams);
            const newLL = await (betaPower === 1
                ? newLogLikelihood(proposedState.history)
                : betaPower === 0
                    ? Promise.resolve(0)
                    : (async () => betaPower * await newLogLikelihood(proposedState.history))());
            const newPrior = sumTermLogProbs(terms, proposedState);
            const logAccept = opLogHR + (newLL - currentLL) + (newPrior - currentPrior);
            // F5.5 framework extension E: Gibbs operators accept
            // deterministically — their `propose` returns a draw from
            // the exact conditional posterior, so `logAccept` is
            // ignored (and `opLogHR` was conventionally set to 0 or
            // ignored by the operator author).  NaN logAccept on a
            // Gibbs path is still an error (signals a bug in the
            // op's likelihood/prior contributions even though we
            // don't test acceptance).
            if (Number.isNaN(logAccept)) {
                throw new Error(`Term operator '${opKey}' produced NaN logAccept.`);
            }
            const isGibbs = op.kind === 'gibbs';
            const accepted = isGibbs ? true : (Math.log(rng()) < logAccept);
            // F5.5 extension F: per-op window bookkeeping for the
            // adapt hook.  Only updates when this op declared `adapt`.
            const windowEntry = adaptWindow.get(sel.index);
            if (windowEntry !== undefined) {
                windowEntry.proposed += 1;
                if (accepted) windowEntry.accepted += 1;
            }
            if (accepted) {
                outcome = {
                    h_prime: proposedState.history,
                    accepted: true,
                    proposed: proposedState.history,
                    logHR: logAccept,
                    proposedExtra: proposedState.extra,
                };
                result.termOpAcceptanceCounts.get(opKey)!.accepted++;
            } else {
                outcome = {
                    h_prime: current,
                    accepted: false,
                    proposed: proposedState.history,
                    logHR: logAccept,
                };
            }
        } else if (moveType === 'alignSubtree') {
            outcome = await tryAlignSubtree(
                rng, current, iterParams, config.subtreeExpansionProb, config.bandWidth,
                priorLogProb,
                config.proposeEnvCoords, config.logEnvCoordsProposalProb,
                currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'alignBranch') {
            outcome = await tryAlignBranch(
                rng, current, iterParams, config.bandWidth, priorLogProb, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'alignNode') {
            outcome = await tryAlignNode(
                rng, current, iterParams, config.bandWidth, priorLogProb, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'alignBranchFull') {
            // Unbanded (full-envelope) Holmes-Bruno: forces Infinity regardless of
            // config.bandWidth, so it's a true Gibbs move (~100% accept) that
            // resamples the whole alignment, not just a +-band excursion.
            outcome = await tryAlignBranch(
                rng, current, iterParams, Infinity, priorLogProb, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'alignNodeFull') {
            outcome = await tryAlignNode(
                rng, current, iterParams, Infinity, priorLogProb, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'pruneGraftAlign') {
            outcome = await tryPruneGraftMove(
                rng, current, iterParams, config.bandWidth, true, priorLogProb, false, terms, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'pruneGraft') {
            outcome = await tryPruneGraftMove(
                rng, current, iterParams, config.bandWidth, false, priorLogProb, false, terms, currentExtra,
            );
        } else if (moveType === 'gibbsSPR') {
            // Multiple-try prune-and-regraft (\secref{gibbsspr}).  Returns the full
            // MTM acceptance as logHR; the runner applies it like PGA.
            outcome = await gibbsSPRMove(
                rng, current, iterParams, config.bandWidth, priorLogProb, proposalSeqCap,
            );
        } else if (moveType === 'sliceBranch') {
            // \slicebranch — Gibbs slice-sample one branch length (\secref{slicesample}).
            outcome = sliceBranchMove(
                rng, current, iterParams, priorLogProb, sliceWidth, sliceSteps, currentExtra,
            );
        } else if (moveType === 'slideNode') {
            // PruneGraft under the distance-weighted (local) attachment proposal.
            outcome = await slideNodeMove(
                rng, current, iterParams, config.bandWidth, false, priorLogProb,
                { reach: slideReach, decay: slideDecay }, terms, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'slideNodeAlign') {
            outcome = await slideNodeMove(
                rng, current, iterParams, config.bandWidth, true, priorLogProb,
                { reach: slideReach, decay: slideDecay }, terms, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'slicedSlideNode') {
            // Fixed-MSA Gibbs slide (SliceSampleMulti); pure Gibbs, no Forward.
            outcome = slicedSlideNodeMove(
                rng, current, iterParams, priorLogProb, sliceWidth, sliceSteps, numSliceSamples, currentExtra,
            );
        } else if (moveType === 'slicedSlideNodeAlign') {
            // Reach-d gibbsSPR — local realign-marginal MTM (\secref{slidenode}).
            outcome = await slicedSlideNodeAlignMove(
                rng, current, iterParams, config.bandWidth, priorLogProb, slideReach, proposalSeqCap,
            );
        } else if (moveType === 'spraPendantMtm') {
            // Single-target SPRA that RESAMPLES the pendant ℓ_mx via a K-try LLW
            // MTM over (offset, pendant) pairs (\secref{spraPendantMTM}, #103).
            outcome = await spraPendantMTMMove(
                rng, current, iterParams, config.bandWidth, priorLogProb, proposalSeqCap, pendantTries, pendantRate,
            );
        } else if (moveType === 'timeValidSlideMtm') {
            // Mode-2 time-valid subtree-slide, MULTIPLE-TRY — gibbsSPR-in-Mode-2 over
            // the time-valid attachment edges, selecting (age, rates) ∝ realign-
            // marginal weight (\secref{timevalidspr}, #111).  `uclnHyper` is the
            // created-rate marginal (validated present above when wTVSM > 0).
            outcome = await tryTimeValidSlideMTM(
                rng, current, iterParams, config.bandWidth, terms, currentExtra, uclnHyper!, proposalSeqCap, slideReach,
            );
        } else if (moveType === 'timeValidSlide') {
            // Mode-2 SINGLE-TRY time-valid subtree-slide — ONE realignment DP at one
            // drawn time-valid edge, single-MH accept (the bali-phy-shaped move);
            // lengths/rates are optimised by the cheap time/rate slice moves, not by
            // re-DPing per candidate (\secref{timevalidspr}).
            outcome = await tryTimeValidSlideMove(
                rng, current, iterParams, config.bandWidth, terms, currentExtra, uclnHyper!, proposalSeqCap,
            );
        } else if (moveType === 'timeValidSlideReattachMtm') {
            // Mode-2 reattachment-parameter multiple-try (\secref{timevalidreattach}):
            // sample a_mx once, multiple-try θ=(t_m,ρ_mn,ρ_mx) conditional on it,
            // accept on ΣW_F/ΣW_R · Q_R/Q_F · attachment — the length-bottleneck cure.
            outcome = await tryTimeValidSlideReattachMTM(
                rng, current, iterParams, config.bandWidth, terms, currentExtra, uclnHyper!, proposalSeqCap,
            );
        } else if (moveType === 'nniAlign') {
            outcome = await tryPruneGraftMove(
                rng, current, iterParams, config.bandWidth, true, priorLogProb, true, terms, currentExtra, proposalSeqCap,
            );
        } else if (moveType === 'nni') {
            outcome = await tryPruneGraftMove(
                rng, current, iterParams, config.bandWidth, false, priorLogProb, true, terms, currentExtra,
            );
        } else if (moveType === 'treeScale') {
            // F3.2 Stage B — TreeScaling returns the new branch lengths
            // via `proposedBranchLengths`; wrap in an extraPatch with the
            // `'tree.branchLengths'` canonical slot.  h_prime.branchLength
            // is also populated for downstream compatibility.
            const { h_prime, proposedBranchLengths, logHastingsRatio: hr } = TreeScaling(rng, current, logScaleBound);
            const newLL = await evalLL(h_prime);
            const newPrior = priorLogProb(h_prime);
            const logAccept = hr + (newLL - currentLL) + (newPrior - currentPrior);
            if (Number.isNaN(logAccept)) throw new Error(`TreeScaling returned NaN logAccept.`);
            if (Math.log(rng()) < logAccept) {
                const patchedExtra = new Map(currentExtra);
                patchedExtra.set('tree.branchLengths', branchLengthsStateSlot(proposedBranchLengths));
                outcome = { h_prime, accepted: true, proposed: h_prime, logHR: logAccept, proposedExtra: patchedExtra };
                currentLL = newLL;
                currentPrior = newPrior;
            } else {
                outcome = { h_prime: current, accepted: false, proposed: h_prime, logHR: logAccept };
            }
        } else {
            // F3.2 Stage B — BranchSliding returns the new branch lengths
            // via `proposedBranchLengths`; wrap in an extraPatch.
            const bsResult = BranchSliding(rng, current);
            if (!bsResult) {
                throw new Error(`BranchSliding returned null (kernel/state invariant violation).`);
            }
            const newLL = await evalLL(bsResult.h_prime);
            const newPrior = priorLogProb(bsResult.h_prime);
            const logAccept = bsResult.logHastingsRatio + (newLL - currentLL) + (newPrior - currentPrior);
            if (Number.isNaN(logAccept)) throw new Error(`BranchSliding returned NaN logAccept.`);
            if (Math.log(rng()) < logAccept) {
                const patchedExtra = new Map(currentExtra);
                patchedExtra.set('tree.branchLengths', branchLengthsStateSlot(bsResult.proposedBranchLengths));
                outcome = { h_prime: bsResult.h_prime, accepted: true, proposed: bsResult.h_prime, logHR: logAccept, proposedExtra: patchedExtra };
                currentLL = newLL;
                currentPrior = newPrior;
            } else {
                outcome = { h_prime: current, accepted: false, proposed: bsResult.h_prime, logHR: logAccept };
            }
        }
        } catch (e) {
            // DB-safe (user-confirmed 2026-06-06): a kernel exception is a bug,
            // not a legitimate rejection — swallowing it as a rejection would
            // break detailed balance (see mcmc-runner.ts:1035).  So PROPAGATE
            // it, annotated with iter+moveType for diagnosis; the outer catch
            // writes the error snapshot, and the SBC harness isolates per
            // replicate so one bad chain doesn't kill the whole shard.
            const err = e instanceof Error ? e : new Error(String(e));
            err.message = `[runMCMC iter ${iter} move ${moveType}] ${err.message}`;
            throw err;
        }

        // Per-move wall-clock tally (sync-API trace parity).
        const _moveDt = Date.now() - _moveT0;
        const _ws = wallByMove.get(moveType) ?? { sumMs: 0, sumMsSq: 0, count: 0 };
        _ws.sumMs += _moveDt; _ws.sumMsSq += _moveDt * _moveDt; _ws.count += 1;
        wallByMove.set(moveType, _ws);

        // Length cap as post-acceptance reversion (mirrors mcmc-runner.ts:1126-1129).
        if (outcome.accepted && !respectsLengthCap(outcome.h_prime)) {
            outcome.accepted = false;
            result.lengthCapRejections++;
        }
        // F5.5 framework extension G: post-acceptance topology-validity
        // check across all terms.  When any term declares an
        // `isValidHistory` predicate, we run it on the proposed (now
        // accepted) history; if it rejects, force-reject the move.  The
        // common case (no terms declare the hook) is a fast `null`
        // return from `checkAllTermsValidHistory`, so existing chains
        // pay nothing for the surface.  See the F5.5 extension G doc-
        // comment for the perf trade-off (cost of LL/prior delta still
        // paid; future optimisation can move the check earlier inside
        // each try* move kernel).
        if (outcome.accepted) {
            const violation = checkAllTermsValidHistory(terms, outcome.h_prime);
            if (violation !== null) {
                outcome.accepted = false;
            }
        }

        if (outcome.logHR !== undefined) result.logHRs.push(outcome.logHR);
        if (outcome.accepted) {
            // Observability: topology displacement (RF) for accepted topology
            // moves, attributed to the move type.  Computed pre-reassignment
            // (`current` is still the old tree).  Skips when names are absent
            // (RF matches leaves by name); root choice is RF-invariant.
            if (TOPOLOGY_MOVES.has(moveType) && current.nodeName && outcome.h_prime.nodeName) {
                const r1 = GetTreeNodes(current.tree).values().next().value as Node;
                const r2 = GetTreeNodes(outcome.h_prime.tree).values().next().value as Node;
                const rf = robinsonFouldsDistance(
                    current.tree, r1, current.nodeName.nodeToName,
                    outcome.h_prime.tree, r2, outcome.h_prime.nodeName.nodeToName);
                const _mo = moveObs.get(moveType)!;
                _mo.sumRfJump += rf;
                if (rf > 0) _mo.topoChanges += 1;
            }
            current = outcome.h_prime;
            // F5.5 Stage 2: adopt the term-hook's patched extra-state, IF the
            // move returned one (only PG/PGA + term-ops do today, and only
            // when a registered term defined `onHistoryProposed` or owns
            // sampled state).  Assignment BEFORE the prior refresh below so
            // the new `currentPrior` reads the post-patch extra.  Phase 3a
            // (registry version): no `currentParams` cache to maintain —
            // tkf92ParamsFromState re-derives from `currentExtra` inside
            // evalLL + at the top of the next iter, automatically.
            if (outcome.proposedExtra !== undefined) {
                currentExtra = outcome.proposedExtra;
            }
            // F3.2 Stage A (Mode 1 only) — mirror the post-move branch lengths
            // into the canonical `'tree.branchLengths'` slot.  Operators still
            // mutate `history.branchLength` directly today; this mirror keeps
            // the slot in sync so consumers reading via the factory see the
            // same values.  In Mode 2 the branch lengths are DERIVED from the
            // node-time / clock-rate slots (which the time-tree moves patch via
            // proposedExtra), so seeding tree.branchLengths here would create a
            // Mode-1/Mode-2 slot conflict — skip it.
            if (treeMode === 'mode1') {
                currentExtra.set('tree.branchLengths', branchLengthsStateSlot(current.branchLength));
            }
            // TS/BS update {LL, prior} inline above.  AS/PGA/PG: refresh
            // both caches here.
            if (moveType !== 'treeScale' && moveType !== 'branchSlide') {
                currentLL = await evalLL(current);
                currentPrior = priorLogProb(current);
            }
            result.acceptanceCounts[moveType].accepted++;
        }
        // #71: accumulate the windowed ESJD for the chosen built-in move.  By
        // here `currentLL`/`currentPrior` reflect the post-move state for ALL
        // move types (TS/BS update inline on accept; AS/PGA/PG refresh just
        // above; every type leaves them unchanged on reject).  A rejected move
        // contributes (0)² but still counts as a proposal, so the windowed mean
        // is a true expected squared jump.
        if (adaptMoveWeights && sel.kind === 'builtin' && mwCur.has(moveType)) {
            const dT = (currentLL + currentPrior) - _targetBefore;
            mwEsjd.set(moveType, mwEsjd.get(moveType)! + dT * dT);
            mwProp.set(moveType, mwProp.get(moveType)! + 1);
        }
        // Always-on observability ESJD (independent of --adapt-weights): Σ
        // (Δlog-target)² over every proposal of this move (rejects contribute 0).
        {
            const _dT = (currentLL + currentPrior) - _targetBefore;
            const _mo = moveObs.get(moveType);
            if (_mo !== undefined) _mo.sumEsjd += _dT * _dT;
        }
        result.logLikelihoods.push(currentLL);
        result.logPriors.push(currentPrior);

        if (recordPerIter) {
            result.perIterMoveType!.push(moveType);
            result.perIterAccepted!.push(outcome.accepted);
        }

        // Thinning + burn-in: emit a thinned record every `thinning`
        // iterations; discard the first `burnIn` thinned records.
        let essStop = false;
        if ((iter + 1) % thinning === 0) {
            if (iter < burnIn) {
                result.burnInRecords++;
            } else {
                result.logLikelihoodThinned.push(currentLL);
                result.logPriorThinned.push(currentPrior);
                if (recordSampled) result.sampledHistories.push(current);

                // Hands-free: live auto-burn-in + ESS check on a coarse cadence
                // so the per-iter overhead is negligible.  The `targetESS` stop
                // tracks `essMetric`: logL (lugsail ESS) by default, or the
                // alignment-trace ESS of the post-burn-in histories (the right
                // signal for MSA-consensus runs — see MCMCConfig.essMetric).
                if (config.targetESS !== undefined || config.onDiagnostic) {
                    const n = result.logLikelihoodThinned.length;
                    const cadence = config.essCheckIntervalSamples ?? 50;
                    const minN = config.essMinSamples ?? 50;
                    if (n >= minN && n % cadence === 0) {
                        const trace = result.logLikelihoodThinned;
                        const ab = autoBurnIn(trace);
                        const cut = Math.min(ab.burnIn, Math.max(0, trace.length - 8));
                        const post = trace.slice(cut);
                        const essLL = post.length >= 8 ? lugsailESS([post]) : 0;
                        const rHatLL = post.length >= 8 ? vatsKnudsonRHat([post]) : NaN;
                        const metric = config.essMetric ?? 'logL';
                        // Alignment-trace ESS only when needed (it's the more
                        // expensive estimate); maxLag-bounded so per-check cost
                        // stays flat as the trace grows.
                        let essAlignment = NaN;
                        const histPost = recordSampled ? result.sampledHistories.slice(cut) : [];
                        if ((metric === 'alignment' || config.onDiagnostic) && histPost.length >= 8) {
                            essAlignment = alignmentTraceESS(histPost, { maxLag: 200 });
                        }
                        const essTarget = metric === 'alignment' ? essAlignment : essLL;
                        if (config.onDiagnostic) {
                            config.onDiagnostic({
                                iter: iter + 1, samples: n, postBurnIn: post.length,
                                burnIn: cut, essLL, essAlignment, essMetric: metric, rHatLL,
                            });
                        }
                        if (config.targetESS !== undefined && Number.isFinite(essTarget)
                            && essTarget >= config.targetESS) {
                            result.stoppedReason = 'targetESS';
                            essStop = true;
                        }
                    }
                }
            }
        }
        if (essStop) break;

        if (config.onProposal) {
            config.onProposal(h_pre, outcome.proposed, iter, moveType, outcome.accepted, outcome.breakdown, rngCallCountBefore);
        }
        if (config.onSample) {
            config.onSample(current, iter, moveType, outcome.accepted);
        }
        if (config.onSampleState) {
            config.onSampleState(current, currentExtra, iter, moveType, outcome.accepted);
        }

        if (config.progressInterval && config.onProgress
            && (iter + 1) % config.progressInterval === 0) {
            const acc = result.acceptanceCounts;
            const totalAccepted =
                acc.alignSubtree.accepted + acc.pruneGraftAlign.accepted + acc.pruneGraft.accepted
                + acc.treeScale.accepted + acc.branchSlide.accepted;
            const totalProposed =
                acc.alignSubtree.proposed + acc.pruneGraftAlign.proposed + acc.pruneGraft.proposed
                + acc.treeScale.proposed + acc.branchSlide.proposed;
            config.onProgress(iter + 1, totalAccepted, totalProposed);
        }

        // F5.5 extension F: periodic adapt during burn-in.  Skipped
        // entirely when no op declared `adapt` (the common case for
        // today's terms).  Adaptation stops at burn-in end to preserve
        // detailed balance — the op's state is frozen for the sampling
        // phase.
        if (adaptiveOps.length > 0 && (iter + 1) % ADAPT_INTERVAL_ITERS === 0) {
            const isBurnIn = iter < burnIn;
            // Allow one post-burn-in call so the op can finalise.
            const isFirstPostBurnIn = !isBurnIn && iter < burnIn + ADAPT_INTERVAL_ITERS;
            if (isBurnIn || isFirstPostBurnIn) {
                for (let i = 0; i < termOps.length; i++) {
                    const adaptFn = termOps[i].op.adapt;
                    if (adaptFn === undefined) continue;
                    const w = adaptWindow.get(i)!;
                    if (w.proposed === 0) continue;
                    adaptFn({
                        acceptanceRate: w.accepted / w.proposed,
                        iter: iter + 1,
                        isBurnIn,
                    });
                    w.accepted = 0;
                    w.proposed = 0;
                }
            }
        }

        // #71 — auto-adjusting kernel (move-mix) weights.  Every
        // `mwAdaptInterval` iters, nudge each active built-in move's weight
        // toward its windowed mean ESJD (squared jump in log-target) via
        // diminishing adaptation (Roberts & Rosenthal 2007).  Validity does
        // NOT require freezing: the per-step gain decays as `gain0/(1+0.1·k)`,
        // so Σ_k gain_k diverges only logarithmically while the per-step
        // perturbation → 0 (diminishing adaptation + bounded, continuous
        // update ⇒ ergodic).  An ergodicity floor keeps every active move at
        // ≥10% of its equal share, and the active-builtin total is held
        // constant so `totalWeight` (and the built-in/term-op balance) is
        // invariant.  Runs in the sampling phase too (unlike the ext-F op
        // adapt, which must freeze because those ops change the *target*-
        // neutral proposal step but are validated only under burn-in freeze).
        if (adaptMoveWeights && (iter + 1) % mwAdaptInterval === 0) {
            const gain = mwGain0 / (1 + 0.1 * mwAdaptCount);
            const changed = reweightMovesByESJD(mwActive, mwCur, mwEsjd, mwProp, mwActiveTotal, gain);
            if (changed) {
                mwAdaptCount++;
                // Write the retuned weights back to the closure scalars
                // `selectMove` reads (inactive moves keep their value via `??`).
                wAS = mwCur.get('alignSubtree') ?? wAS;
                wAB = mwCur.get('alignBranch') ?? wAB;
                wAN = mwCur.get('alignNode') ?? wAN;
                wABF = mwCur.get('alignBranchFull') ?? wABF;
                wANF = mwCur.get('alignNodeFull') ?? wANF;
                wPGA = mwCur.get('pruneGraftAlign') ?? wPGA;
                wPG = mwCur.get('pruneGraft') ?? wPG;
                wGSPR = mwCur.get('gibbsSPR') ?? wGSPR;
                wNNIA = mwCur.get('nniAlign') ?? wNNIA;
                wNNI = mwCur.get('nni') ?? wNNI;
                wTS = mwCur.get('treeScale') ?? wTS;
                wBS = mwCur.get('branchSlide') ?? wBS;
                wSB = mwCur.get('sliceBranch') ?? wSB;
                wSN = mwCur.get('slideNode') ?? wSN;
                wSNA = mwCur.get('slideNodeAlign') ?? wSNA;
                wSSN = mwCur.get('slicedSlideNode') ?? wSSN;
                wSSNA = mwCur.get('slicedSlideNodeAlign') ?? wSSNA;
                wSPM = mwCur.get('spraPendantMtm') ?? wSPM;
                wTVSM = mwCur.get('timeValidSlideMtm') ?? wTVSM;
                wTVS = mwCur.get('timeValidSlide') ?? wTVS;
                wTVSR = mwCur.get('timeValidSlideReattachMtm') ?? wTVSR;
                totalWeight = wAS + wAB + wAN + wABF + wANF + wPGA + wPG + wGSPR + wNNIA + wNNI + wTS + wBS + wSB + wSN + wSNA + wSSN + wSSNA + wSPM + wTVSM + wTVS + wTVSR + wTermOps;
            }
            // Reset the window every interval (even on a dead/zero window) so
            // stale counts don't leak into the next regime.
            for (const m of mwActive) { mwEsjd.set(m, 0); mwProp.set(m, 0); }
        }

        // Periodic snapshot (#150).
        if (config.snapshotPath && snapshotInterval > 0
            && (iter + 1) % snapshotInterval === 0) {
            writeSnapshotAsync(iter);
        }
    }
    } catch (e) {
        if (config.errorSnapshotPath) {
            writeSnapshotAsync(currentIter, true, e as Error);
        }
        throw e;
    } finally {
        setForwardMemoryBudget(prevForwardMemoryBudget);
        if (config.gpuPolicy) setGpuPolicy(prevGpuPolicy);
    }

    result.finalHistory = current;
    // Sync-API-compatible trace projection (a superset view of the flat arrays).
    const moveKeys = Object.keys(result.acceptanceCounts) as MoveType[];
    const seqLenSum = (h: History): number => { let s = 0; for (const v of h.seqLen.values()) s += v; return s; };
    const seqLenMax = (h: History): number => { let m = 0; for (const v of h.seqLen.values()) if (v > m) m = v; return m; };
    result.trace = {
        logLikelihood: result.logLikelihoodThinned,
        acceptanceRates: new Map(moveKeys.map((k) => [k, result.acceptanceCounts[k]])),
        errorCounts: new Map(moveKeys.map((k) => [k, 0])),
        wallClockByMoveType: wallByMove,
        sampledHistories: result.sampledHistories,
        // Populated from config.referenceHistory in a follow-up (the recovery /
        // tree-mixing harness currently computes these externally); cheap to add.
        treeDistance: [],
        alignmentDistance: [],
        totalSeqLength: result.sampledHistories.map(seqLenSum),
        maxSeqLength: result.sampledHistories.map(seqLenMax),
        wallClockMs: result.logLikelihoodThinned.map(() => 0),
        perIterMoveType: result.perIterMoveType,
        perIterAccepted: result.perIterAccepted,
        burnInRecords: result.burnInRecords,
        lengthCapRejections: result.lengthCapRejections,
    };
    result.tierUsage = getTierUsage();
    // #71: surface the final adapted move-mix so callers (CLI report,
    // campaign drivers) can see where the chain steered its proposal budget.
    // `moveWeightAdaptCount` lets a multi-block caller continue the gain decay.
    if (adaptMoveWeights) {
        result.finalMoveWeights = new Map(mwCur);
        result.moveWeightAdaptCount = mwAdaptCount;
    }
    return result;
}

/** Resume an MCMC chain from a snapshot written by `runMCMC`
 *  (either a periodic checkpoint or an `errorSnapshotPath` death
 *  snapshot).  Mirrors `resumeMCMC` in mcmc-runner.ts:279. */
export async function resumeMCMC(
    snapshotPath: string,
    config: MCMCConfig,
): Promise<MCMCResult> {
    const raw = fs.readFileSync(snapshotPath, 'utf-8');
    const snapshot: MCMCSnapshot = JSON.parse(raw);
    const alphabet = config.alphabet ?? snapshot.alphabet;
    if (!alphabet) {
        throw new Error('resumeMCMC: alphabet not provided and not present in snapshot');
    }
    const history = cigarTreeToHistory(snapshot.history as Record<string, any>, alphabet);
    // On error snapshot, resume AT the failing iter; on periodic
    // checkpoint, resume at iter+1.
    const startIter = snapshot.failedIter ? snapshot.iter : snapshot.iter + 1;
    const resumeConfig: MCMCConfig = {
        ...config,
        seed: snapshot.rngSeed,
        resumeIter: startIter,
        resumeRngCallCount: snapshot.rngCallCount,
        // F5.5 Stage 2: restore `ChainState.extra`.  Legacy snapshots without
        // an `extra` field fall through (runMCMC will re-walk `term.sampleInitial`
        // for the active terms, matching pre-Stage-2 behaviour).
        resumeExtra: snapshot.extra !== undefined
            ? deserializeExtra(snapshot.extra)
            : undefined,
        alphabet,
    };
    return runMCMC(history, resumeConfig);
}
