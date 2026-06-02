/**
 * Configurable MCMC kernel runner.
 *
 * Provides a high-level interface for running MCMC chains on evolutionary histories,
 * with configurable move weights, diagnostics tracing, and deterministic seeding.
 */

import { Integer, Real, RandomNumberGenerator } from './mathutil';
import { seededRNG, withCallCount, CountedRNG } from './rng';
import { Node, Tree, BranchKey, BranchLength, GetTreeNodes, Children, Parent, parseBranch, makeBranchKey, degree, Descendants } from './tree';
import { History, BuildMSA, isValidHistory } from './history';
import { TKF92Params } from './tkf';
import { SampleSubtree, AlignSubtree, PruneGraftAlign, PruneGraft, makeTKFLogLikelihood } from './mcmc';
import { NoTracebackPathError } from './smide';
import { robinsonFouldsDistance, alignmentDistance, branchLengthDistance, treeHeight, totalTreeLength, totalAlignmentLength } from './diagnostics';

// ============================================================
// Types
// ============================================================

export type MoveType = 'alignSubtree' | 'pruneGraftAlign' | 'pruneGraft' | 'treeScale' | 'branchSlide';

export type MCMCMoveWeights = {
    alignSubtree: number;
    pruneGraftAlign: number;
    pruneGraft: number;
    treeScale: number;
    branchSlide: number;
};

export type MCMCConfig = {
    seed: number;
    numIterations: number;
    params: TKF92Params;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: number;
    bandWidth: Integer;
    thinning: number;
    logScaleBound: number;           // A parameter for tree-scaling move
    referenceHistory?: History;      // for distance tracking
    /** Number of initial iterations to discard from the trace.  Acceptance
     *  counters tally pre- and post-burn-in proposals separately. */
    burnIn?: number;
    /** @deprecated No-op since 2026-05-24: kernel exceptions are now
     *  always propagated.  Retained as an accepted (but ignored) field
     *  so existing callers that pass `strictMoves: true` continue to
     *  type-check. */
    strictMoves?: boolean;
    /** When true, record per-iteration move type and accept flag into
     *  `trace.perIterMoveType` / `trace.perIterAccepted`.  Defaults to false
     *  to avoid memory overhead in long runs. */
    recordPerIter?: boolean;
    /** Optional callback fired *before* each move kernel runs, with the
     *  selected move type.  Useful for tracking which move is in flight
     *  when the chain stalls or hangs. */
    onIterStart?: (iter: number, moveType: MoveType, h: History) => void;
    /** Optional streaming callback invoked after every iteration (after
     *  the accept/reject decision is made and any per-iter recording).
     *  Receives the current History *by reference* — the consumer must not
     *  retain it across iterations.  Fires for every iter, including
     *  burn-in; the consumer can compare `iter` to `config.burnIn` if it
     *  needs to discard burn-in samples.  Intended for diagnostics that
     *  would otherwise require storing all sampled Histories (which is
     *  O(N × |H|) memory and triggers GC thrash on long chains). */
    onSample?: (h: History, iter: number, moveType: MoveType, accepted: boolean) => void;
    /** Diagnostic callback fired AFTER the move kernel computes its
     *  H-R and the accept/reject decision is made, BEFORE `current` is
     *  updated.  Receives the pre-iter `current`, the kernel's proposed
     *  `h_proposed`, the per-component H-R breakdown (only the
     *  AlignSubtree breakdown is plumbed currently; other move types
     *  pass undefined), the M-H acceptance flag, and the iter index.
     *  Intended for targeted diagnostics that need to inspect the H-R
     *  numerator/denominator/forward/reverse/source/target terms
     *  separately — e.g., to localise which factor is responsible for
     *  a wrong-stationary chain on a known-bimodal fixture.  Off by
     *  default for speed; threading the breakdown adds a small per-iter
     *  cost. */
    onProposal?: (h_pre: History, h_proposed: History, iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown, rngCallCountBefore?: number) => void;
    /** When true, suppress the per-thinning-interval `trace.sampledHistories.push`.
     *  Useful with `onSample` when the consumer does its own streaming
     *  bookkeeping and does not need the History array.  Defaults to false
     *  (preserves existing behaviour). */
    skipSampledHistoriesStorage?: boolean;
    /** Optional proposer for AlignSubtree's local-envelope coordinates.
     *  When both `proposeEnvCoords` and `logEnvCoordsProposalProb` are
     *  supplied, `tryAlignSubtree` forwards them to `AlignSubtree`,
     *  enabling the LocalAlignmentEnvelope code path.  When unset, the
     *  global (bandWidth-banded or full) envelope is used.  See LaTeX
     *  `\alignsubtree` paragraph "Default form of $\proposal_\envcoords$"
     *  for the canonical uniform default in `ts/envelope.ts`. */
    proposeEnvCoords?: (rng: RandomNumberGenerator, msa: import('./msa').MSA, nodeset: Set<import('./tree').Node>) => import('./history').EnvelopeCoordinates;
    /** Companion to `proposeEnvCoords`: log proposal density of the
     *  envelope coordinates produced.  Required for the H-R correction
     *  in `\alignsubtree`.  See `uniformAdmissibleLogEnvCoordsProposalProb`
     *  in `ts/envelope.ts` for the canonical default. */
    logEnvCoordsProposalProb?: (msa: import('./msa').MSA, nodeset: Set<import('./tree').Node>, envCoords: import('./history').EnvelopeCoordinates) => Real;
};

export type MCMCTrace = {
    logLikelihood: number[];
    treeDistance: number[];
    alignmentDistance: number[];
    treeHeight: number[];
    totalTreeLength: number[];
    alignmentLength: number[];
    acceptanceRates: Map<string, { accepted: number; proposed: number }>;
    /** Per-move-type count of proposals that raised an exception inside the
     *  proposal kernel.  Distinct from "proposed but rejected": a non-zero
     *  count usually points at a structural bug in the move. */
    errorCounts: Map<string, number>;
    wallClockMs: number[];
    sampledHistories: History[];
    /** Index of the first post-burn-in entry in the trace arrays.  When
     *  burnIn is 0 this is 0; otherwise it equals the number of thinned
     *  records that were discarded. */
    burnInRecords: number;
    /** Per-iteration move type that was attempted.  Length = number of
     *  iterations (not thinned). Useful for per-move-type DB diagnostics. */
    perIterMoveType?: string[];
    /** Per-iteration accept/reject flag, parallel to perIterMoveType. */
    perIterAccepted?: boolean[];
};

export type MCMCResult = {
    trace: MCMCTrace;
    finalHistory: History;
    config: MCMCConfig;
    elapsedMs: number;
};

// ============================================================
// Tree-scaling move
// ============================================================

/**
 * Tree-scaling move: scale all branch lengths by a factor alpha.
 *
 * Samples log(alpha) ~ uniform(-A, A), then sets B'_e = alpha * B_e for all branches.
 * The Hastings ratio (log) is (6 - 2*nBranches) * log(alpha).
 *
 * @param rng Random number generator
 * @param history Current history
 * @param logScaleBound The bound A for log(alpha) ~ uniform(-A, A)
 * @returns New history and log Hastings ratio
 */
export function TreeScaling(
    rng: RandomNumberGenerator,
    history: History,
    logScaleBound: number
): { h_prime: History; logHastingsRatio: Real } {
    const logAlpha = (rng() * 2 - 1) * logScaleBound;
    const alpha = Math.exp(logAlpha);

    const newBranchLengths = new Map(history.branchLength);
    for (const [bk, len] of newBranchLengths) {
        newBranchLengths.set(bk, len * alpha);
    }

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    // nBranches = |T| = nSeqs - 2 for a binary tree,
    // but use the actual branch count for generality
    const nBranches = history.tree.size;
    const logHastingsRatio = (6 - 2 * nBranches) * logAlpha;

    return { h_prime, logHastingsRatio };
}

// ============================================================
// Branch-sliding move
// ============================================================

/**
 * Sample u ~ Beta(2, 2) via rejection sampling.
 *
 * Density f(u) = 6 u (1 - u) on (0, 1).  Peaks at u = 0.5 with f(0.5) = 1.5;
 * vanishes quadratically at u = 0 and u = 1.  Acceptance rate 2/3 (so ≈ 1.5
 * uniform draws per Beta(2, 2) draw).
 */
function sampleBeta22(rng: RandomNumberGenerator): Real {
    while (true) {
        const u = rng();
        // Acceptance ratio: f(u) / max_u f(u) = 6 u (1 - u) / 1.5 = 4 u (1 - u).
        if (rng() < 4 * u * (1 - u)) return u;
    }
}

/**
 * Branch-sliding move: redistribute branch lengths between two adjacent branches
 * sharing an internal node.
 *
 * Samples internal node j, picks two neighbors i, k, samples u ~ Beta(2, 2)
 * (which vanishes at the endpoints u = 0 and u = 1), then sets
 * B'_{ij} = u * (B_{ij} + B_{jk}), B'_{jk} = (1 - u) * (B_{ij} + B_{jk}).
 *
 * Using Beta(2, 2) instead of Uniform(0, 1) keeps the chain away from the
 * endpoint regime where one branch becomes so small (e.g. < 10⁻¹³) that the
 * downstream substitution / alignment DP underflows to log -∞ on all cells
 * and the chain gets stuck (or, before fix, threw).  The proposal density
 * vanishes there, so we propose pathological splits much less often.
 *
 * The proposal is symmetric in (i, k) (Beta(α, α) is invariant under u↔1-u),
 * but the proposal density depends on u, so the Hastings ratio is no longer
 * zero.  The forward density is f(u_new) = 6 u_new (1 - u_new) and the
 * reverse density (from H' back to H) is f(u_orig) = 6 u_orig (1 - u_orig)
 * where u_orig = l_ij / totalLen.  The Jacobian (totalLen) cancels.
 *
 * Reform date: 2026-06-02 (replaces Uniform proposal; LaTeX/spec update
 * pending — see task #89).
 *
 * @param rng Random number generator
 * @param history Current history
 * @returns New history and log Hastings ratio
 */
export function BranchSliding(
    rng: RandomNumberGenerator,
    history: History
): { h_prime: History; logHastingsRatio: Real } | null {
    const nodes = GetTreeNodes(history.tree);
    // Find internal nodes (degree >= 2)
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 2) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length === 0) return null;

    // Pick a random internal node j
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // Get all neighbors of j
    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 2) return null;

    // Pick two distinct neighbors i, k
    const idx1 = Math.floor(rng() * neighbors.length);
    let idx2 = Math.floor(rng() * (neighbors.length - 1));
    if (idx2 >= idx1) idx2++;
    const i = neighbors[idx1];
    const k = neighbors[idx2];

    const bk_ij = makeBranchKey(i, j);
    const bk_jk = makeBranchKey(j, k);
    const l_ij = history.branchLength.get(bk_ij);
    const l_jk = history.branchLength.get(bk_jk);
    if (l_ij === undefined || l_jk === undefined) return null;

    const totalLen = l_ij + l_jk;
    const u_orig = l_ij / totalLen;
    const u_new = sampleBeta22(rng);

    const newBranchLengths = new Map(history.branchLength);
    newBranchLengths.set(bk_ij, u_new * totalLen);
    newBranchLengths.set(bk_jk, (1 - u_new) * totalLen);

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    // logHR = log(p(u_orig) / p(u_new))
    //       = log[ u_orig (1 - u_orig) / (u_new (1 - u_new)) ]
    // (the 6 and the Jacobian cancel between numerator and denominator).
    const logHastingsRatio =
        Math.log(u_orig) + Math.log(1 - u_orig)
      - Math.log(u_new)  - Math.log(1 - u_new);

    return { h_prime, logHastingsRatio };
}

// ============================================================
// Move selection and execution
// ============================================================

function selectMove(rng: RandomNumberGenerator, weights: MCMCMoveWeights): MoveType {
    const total = weights.alignSubtree + weights.pruneGraftAlign + weights.pruneGraft
        + weights.treeScale + weights.branchSlide;
    const r = rng() * total;
    let cumulative = 0;
    cumulative += weights.alignSubtree;
    if (r < cumulative) return 'alignSubtree';
    cumulative += weights.pruneGraftAlign;
    if (r < cumulative) return 'pruneGraftAlign';
    cumulative += weights.pruneGraft;
    if (r < cumulative) return 'pruneGraft';
    cumulative += weights.treeScale;
    if (r < cumulative) return 'treeScale';
    return 'branchSlide';
}

/**
 * Attempt an AlignSubtree move.  Throws on structural errors; the caller
 * decides whether to swallow.
 */
function tryAlignSubtree(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    expansionProb: number,
    bandWidth: Integer,
    logLikelihood: (h: History) => Real,
    proposeEnvCoords?: MCMCConfig['proposeEnvCoords'],
    logEnvCoordsProposalProb?: MCMCConfig['logEnvCoordsProposalProb'],
): { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, history.tree, expansionProb);
    if (leaves.length < 2) return { h_prime: history, accepted: false };

    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { h_prime: history, accepted: false };

    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);

    let proposed: History, logHR: Real, breakdown: unknown;
    try {
        [proposed, logHR, breakdown] = AlignSubtree(
            rng, nodes, rootNode, filteredLeaves, history, bandWidth, params,
            proposeEnvCoords, logEnvCoordsProposalProb,
        );
    } catch (e) {
        if (e instanceof NoTracebackPathError) {
            // The proposal sampler underflowed (e.g., a branch is so short
            // that no alignment has positive probability under the model).
            // Q(h'|h) = 0 → reject.  Detailed balance is preserved: the
            // reverse direction would also have Q = 0 from the same state.
            return { h_prime: history, accepted: false, logHR: -Infinity };
        }
        throw e;
    }

    // A kernel returning an invalid history is a bug — silently rejecting
    // it produces asymmetric flux that breaks detailed balance and masks
    // the underlying kernel bug.  Per the runner's invariant (no silent
    // move-rejection except for causes explicitly on our radar), surface
    // it immediately.
    if (!isValidHistory(proposed)) {
        throw new Error(`AlignSubtree returned an invalid history (kernel bug); silent reject would break detailed balance.`);
    }

    // NaN logHR silently auto-rejects (any NaN comparison is false), which
    // would cause the chain to stick at certain states.  Throw on NaN to
    // surface kernel bugs immediately.
    if (Number.isNaN(logHR)) {
        throw new Error(`AlignSubtree returned NaN logHR (proposed valid history); kernel bug.`);
    }
    // AlignSubtree returns the full M-H log acceptance ratio
    // (proposal Q-ratio + target log-likelihood ratio), matching the
    // LaTeX `\alignsubtree` algorithm at doc/tex/main.tex:2701-2704.
    // No further target-ratio addition is applied here.
    if (Math.log(rng()) < logHR) {
        return { h_prime: proposed, accepted: true, proposed, breakdown, logHR };
    }
    return { h_prime: history, accepted: false, proposed, breakdown, logHR };
}

/** Reachable nodes from `start` in `tree`, NOT using edges that pass through
 *  `excludedEdge`.  Used to determine which side of an edge a node sits on. */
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

/**
 * Attempt a PruneGraft or PruneGraftAlign move.
 *
 * Implements the LaTeX `\prunegraftalign` / `\prunegraft` node selection
 * Per the LaTeX `\prunegraftalign` and `\prunegraft` Conventions (doc/tex/main.tex
 * §"Subtree prune and regraft with alignment" / §"…without alignment"):
 *
 *   - `j` is the internal node from which `x` is pruned.
 *   - `(l, n)` is the target branch, located in the connected component of
 *     `tree \ {(j, x)}` that contains `j` (i.e. on the opposite side of `j` from `x`).
 *   - `i` is the neighbor of `j` on the path from `j` to `(l, n)`.  Purely geometric;
 *     no choice of root node ρ is involved.  In particular, ρ does NOT appear in
 *     `\prunegraftalign` or `\prunegraft` and does not affect the Hastings ratio:
 *     by TKF92 reversibility (LaTeX §"The likelihood function"), the joint pair
 *     HMM and the marginal likelihood are root-independent, so any auxiliary
 *     "root" needed internally for path orientation in `\samplepaths` carries
 *     a proposal density of 1 (uniform over a state-invariant candidate set in
 *     forward and reverse), and the corresponding term in the H-R cancels.
 *   - `k` is the third neighbor of `j` (the sibling of `x` when `i` plays the
 *     role of parent).
 *   - `l` is the endpoint of `(l, n)` reachable from `j` without crossing `(l, n)`;
 *     `n` is the other.
 *
 * Sampling procedure (LaTeX §"Subtree prune and regraft with alignment", line ~3087):
 *   1. Draw `j` uniformly from internal nodes of degree ≥ 3 (probability 1/|internal|).
 *   2. Draw `x` uniformly from `j`'s three neighbors (probability 1/3).
 *   3. Compute the (i, k)-subtree (branches reachable from `j` without crossing
 *      `(j, x)`); draw the target branch uniformly from it (probability 1/|T_{ik}|).
 *   4. Identify `i` and `l` geometrically from `(j, x, target)` (deterministic).
 *
 * Length correction (LaTeX line ~3097): the Hastings ratio returned by
 * `PruneGraftAlign`/`PruneGraft` is multiplied by `l_ik / l_ln`, where `l_ik`
 * is the merged-branch length in the forward direction (= `l_ij + l_jk`).
 * This is the Jacobian of the uniform-`u` parameterisation of the new midpoint
 * position `l_lm = u * l_ln`.
 */
function tryPruneGraftMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    logLikelihood: (h: History) => Real,
    withAlignment: boolean
): { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } {
    const nodes = GetTreeNodes(history.tree);

    // Step 1: pick j uniformly from internal nodes (degree ≥ 3).
    // No root-node filter — j-eligibility is purely degree-based.
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 3) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length < 1) return { h_prime: history, accepted: false };
    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    // Get j's three neighbors.
    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return { h_prime: history, accepted: false };

    // Step 2: pick x uniformly from j's three neighbors.
    const xIdx = Math.floor(rng() * neighbors.length);
    const x = neighbors[xIdx];

    // Step 3: target branch must be in the (i, k)-subtree, i.e. reachable
    // from j without crossing (j, x).  Build candidate set.
    const reachableFromJSansX = reachableFromExcludingEdge(history.tree, j, makeBranchKey(j, x));
    const candidateBranches: BranchKey[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        // Exclude branches adjacent to j and branches in the x-subtree.
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        candidateBranches.push(bk);
    }
    if (candidateBranches.length === 0) return { h_prime: history, accepted: false };
    const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];

    // Step 4: identify i geometrically.  i = the neighbor of j on the path from
    // j to the target branch.  Equivalently, the unique non-x neighbor of j
    // whose "without-(j,nb)" reachable set intersects the target branch.
    const [tEndA, tEndB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbors) {
        if (nb === x) continue;
        const reachable = reachableFromExcludingEdge(history.tree, nb, makeBranchKey(j, nb));
        if (reachable.has(tEndA) || reachable.has(tEndB)) {
            i = nb;
            break;
        }
    }
    if (i === null) return { h_prime: history, accepted: false };
    // k is the remaining neighbor (not i, not x).
    const k = neighbors.find(nb => nb !== i && nb !== x)!;

    // Identify l, n: l is the endpoint of targetBranch reachable from j
    // without crossing targetBranch.
    const reachableFromJ = reachableFromExcludingEdge(history.tree, j, targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(tEndA)) {
        l = tEndA; n = tEndB;
    } else if (reachableFromJ.has(tEndB)) {
        l = tEndB; n = tEndA;
    } else {
        // Both endpoints reachable only via targetBranch — shouldn't happen for a tree.
        return { h_prime: history, accepted: false };
    }

    // Sample graft position: l_lm = u * l_ln (uniform u ∈ [0, 1]).
    const l_ln = history.branchLength.get(targetBranch)!;
    const u = rng();
    const l_lm = u * l_ln;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;
    const l_mx = l_jx; // Keep x's branch length the same.

    // Length correction factor: l_ln / l_ik per the RJMCMC Jacobian
    // derivation (LaTeX §"Subtree prune and regraft" / line ~3185).
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    const logLengthCorrection = Math.log(l_ln) - Math.log(l_ij + l_jk);

    // PruneGraftAlign and PruneGraft both return the full M-H log
    // acceptance ratio (matching the LaTeX `\prunegraftalign` and
    // `\prunegraft` algorithms).  We only fold in the topology-
    // selection length-correction here; no extra target-ratio.
    if (withAlignment) {
        let result;
        try {
            result = PruneGraftAlign(
                rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params
            );
        } catch (e) {
            if (e instanceof NoTracebackPathError) {
                // Q(h'|h) = 0 (sampler underflowed) → reject.
                return { h_prime: history, accepted: false, logHR: -Infinity };
            }
            throw e;
        }
        if (!isValidHistory(result.h_prime)) {
            throw new Error(`PruneGraftAlign returned an invalid history (kernel bug); silent reject would break detailed balance.`);
        }
        const logAccept = result.logHastingsRatio + logLengthCorrection;
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraftAlign returned NaN logHR (proposed valid history); kernel bug.`);
        }
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true, proposed: result.h_prime, logHR: logAccept };
        }
        return { h_prime: history, accepted: false, proposed: result.h_prime, logHR: logAccept };
    } else {
        const result = PruneGraft(
            rng, i, j, x, l, n, history, l_lm, l_mx, params
        );
        if (!isValidHistory(result.h_prime)) {
            throw new Error(`PruneGraft returned an invalid history (kernel bug); silent reject would break detailed balance.`);
        }
        const logAccept = result.logHastingsRatio + logLengthCorrection;
        if (Number.isNaN(logAccept)) {
            throw new Error(`PruneGraft returned NaN logHR (proposed valid history); kernel bug.`);
        }
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true, proposed: result.h_prime, logHR: logAccept };
        }
        return { h_prime: history, accepted: false, proposed: result.h_prime, logHR: logAccept };
    }
}

// ============================================================
// Main runner
// ============================================================

/**
 * Run an MCMC chain on an evolutionary history.
 *
 * @param initialHistory Starting history
 * @param config MCMC configuration
 * @returns MCMC result with trace, final history, and timing
 */
export function runMCMC(initialHistory: History, config: MCMCConfig): MCMCResult {
    const rng: CountedRNG = withCallCount(seededRNG(config.seed));
    const logLikelihood = makeTKFLogLikelihood(config.params);
    const burnIn = Math.max(0, config.burnIn ?? 0);
    void config.strictMoves;  // accepted but ignored; see MCMCConfig.strictMoves

    const moveTypes: MoveType[] = [
        'alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide',
    ];
    const trace: MCMCTrace = {
        logLikelihood: [],
        treeDistance: [],
        alignmentDistance: [],
        treeHeight: [],
        totalTreeLength: [],
        alignmentLength: [],
        acceptanceRates: new Map(moveTypes.map(m => [m, { accepted: 0, proposed: 0 }])),
        errorCounts: new Map(moveTypes.map(m => [m, 0])),
        wallClockMs: [],
        sampledHistories: [],
        burnInRecords: 0,
        perIterMoveType: config.recordPerIter ? [] : undefined,
        perIterAccepted: config.recordPerIter ? [] : undefined,
    };

    let current = initialHistory;
    let currentLL = logLikelihood(current);
    const startTime = Date.now();

    // Reference history root for RF distance
    const refRoot = config.referenceHistory
        ? Math.max(...Array.from(GetTreeNodes(config.referenceHistory.tree)))
        : undefined;
    const refNames = config.referenceHistory?.nodeName.nodeToName;

    for (let iter = 0; iter < config.numIterations; iter++) {
        // Capture rng call count BEFORE move-selection draw, so that
        // fastForwardRNG(seed, rngCallCountBefore) replays the exact
        // RNG state at the start of this proposal (move-type draw + kernel).
        const rngCallCountBefore = rng.getCallCount();
        const moveType = selectMove(rng, config.moveWeights);
        const stats = trace.acceptanceRates.get(moveType)!;
        stats.proposed++;

        if (config.onIterStart) {
            config.onIterStart(iter, moveType, current);
        }

        // Move kernel exceptions are always propagated.  A move kernel
        // detecting a violation of its input contract or invariants is a
        // bug (in the kernel, or in the chain state it received), not a
        // legitimate rejection — silently turning it into a rejection
        // produces asymmetric flux that breaks detailed balance.  The
        // previous strictMoves: false silent-swallow path has been
        // removed; any kernel-internal throw escapes the runner.
        const h_pre = current;
        let result: { h_prime: History; accepted: boolean; proposed?: History; breakdown?: unknown; logHR?: Real } | null = null;
        switch (moveType) {
            case 'alignSubtree':
                result = tryAlignSubtree(
                    rng, current, config.params,
                    config.subtreeExpansionProb, config.bandWidth, logLikelihood,
                    config.proposeEnvCoords, config.logEnvCoordsProposalProb,
                );
                break;

            case 'pruneGraftAlign':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, true
                );
                break;

            case 'pruneGraft':
                result = tryPruneGraftMove(
                    rng, current, config.params,
                    config.bandWidth, logLikelihood, false
                );
                break;

            case 'treeScale': {
                const tsResult = TreeScaling(rng, current, config.logScaleBound);
                const newLL = logLikelihood(tsResult.h_prime);
                const logAccept = tsResult.logHastingsRatio + newLL - currentLL;
                if (Number.isNaN(logAccept)) {
                    throw new Error(`TreeScaling returned NaN logAccept; kernel bug.`);
                }
                if (Math.log(rng()) < logAccept) {
                    result = { h_prime: tsResult.h_prime, accepted: true };
                    currentLL = newLL;
                } else {
                    result = { h_prime: current, accepted: false };
                }
                break;
            }

            case 'branchSlide': {
                const bsResult = BranchSliding(rng, current);
                // BranchSliding returns null only when the tree has no
                // internal nodes (degree ≥ 2).  Such topologies cannot
                // arise mid-chain from any of our move kernels, since
                // they preserve binary-tree structure.  If null fires,
                // it's a kernel/tree-state invariant violation — surface
                // it rather than silently rejecting (per the runner's
                // no-silent-reject invariant).
                if (!bsResult) {
                    throw new Error(`BranchSliding returned null on a tree that should have internal nodes (kernel/state invariant violation); silent reject would break detailed balance.`);
                }
                const newLL = logLikelihood(bsResult.h_prime);
                const logAccept = bsResult.logHastingsRatio + newLL - currentLL;
                if (Number.isNaN(logAccept)) {
                    throw new Error(`BranchSliding returned NaN logAccept; kernel bug.`);
                }
                if (Math.log(rng()) < logAccept) {
                    result = { h_prime: bsResult.h_prime, accepted: true };
                    currentLL = newLL;
                } else {
                    result = { h_prime: current, accepted: false };
                }
                break;
            }
        }

        if (result) {
            if (result.accepted) {
                stats.accepted++;
                current = result.h_prime;
                // Update cached log-likelihood for alignment/topology moves.
                if (moveType !== 'treeScale' && moveType !== 'branchSlide') {
                    currentLL = logLikelihood(current);
                }
            }
        }

        if (config.recordPerIter) {
            trace.perIterMoveType!.push(moveType);
            trace.perIterAccepted!.push(result?.accepted ?? false);
        }

        if (config.onProposal && result?.proposed !== undefined) {
            config.onProposal(h_pre, result.proposed, iter, moveType, result.accepted, result.breakdown, rngCallCountBefore);
        }

        if (config.onSample) {
            config.onSample(current, iter, moveType, result?.accepted ?? false);
        }

        // Record trace at thinning intervals
        if ((iter + 1) % config.thinning === 0) {
            if (iter < burnIn) {
                // During burn-in, count records but do not append to the trace.
                trace.burnInRecords++;
                continue;
            }
            trace.logLikelihood.push(currentLL);
            trace.wallClockMs.push(Date.now() - startTime);

            // Per-parameter summaries
            trace.treeHeight.push(treeHeight(current));
            trace.totalTreeLength.push(totalTreeLength(current));
            trace.alignmentLength.push(totalAlignmentLength(current));

            // Store sampled history for split-frequency diagnostics
            if (!config.skipSampledHistoriesStorage) {
                trace.sampledHistories.push(current);
            }

            if (config.referenceHistory && refRoot !== undefined && refNames) {
                const curRoot = Math.max(...Array.from(GetTreeNodes(current.tree)));
                const curNames = current.nodeName.nodeToName;
                trace.treeDistance.push(
                    robinsonFouldsDistance(
                        config.referenceHistory.tree, refRoot, refNames,
                        current.tree, curRoot, curNames
                    )
                );
                trace.alignmentDistance.push(
                    alignmentDistance(config.referenceHistory, current)
                );
            } else {
                trace.treeDistance.push(0);
                trace.alignmentDistance.push(0);
            }
        }
    }

    return {
        trace,
        finalHistory: current,
        config,
        elapsedMs: Date.now() - startTime,
    };
}
