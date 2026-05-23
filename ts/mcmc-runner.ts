/**
 * Configurable MCMC kernel runner.
 *
 * Provides a high-level interface for running MCMC chains on evolutionary histories,
 * with configurable move weights, diagnostics tracing, and deterministic seeding.
 */

import { Integer, Real, RandomNumberGenerator } from './mathutil';
import { seededRNG } from './rng';
import { Node, Tree, BranchKey, BranchLength, GetTreeNodes, Children, Parent, parseBranch, makeBranchKey, degree, Descendants } from './tree';
import { History, BuildMSA, isValidHistory } from './history';
import { TKF92Params } from './tkf';
import { SampleSubtree, AlignSubtree, PruneGraftAlign, PruneGraft, makeTKFLogLikelihood } from './mcmc';
import { robinsonFouldsDistance, alignmentDistance, branchLengthDistance, treeHeight, totalTreeLength, totalAlignmentLength } from './diagnostics';

// ============================================================
// Types
// ============================================================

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
    /** When true, re-throw errors raised inside move proposals instead of
     *  swallowing them as silent rejections.  Use in tests to surface bugs;
     *  in production, leave false and inspect `errorCounts`. */
    strictMoves?: boolean;
    /** When true, record per-iteration move type and accept flag into
     *  `trace.perIterMoveType` / `trace.perIterAccepted`.  Defaults to false
     *  to avoid memory overhead in long runs. */
    recordPerIter?: boolean;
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
 * Branch-sliding move: redistribute branch lengths between two adjacent branches
 * sharing an internal node.
 *
 * Samples internal node j, picks two neighbors i,k, samples u ~ uniform(0,1),
 * then sets B'_{ij} = u * (B_{ij} + B_{jk}), B'_{jk} = (1-u) * (B_{ij} + B_{jk}).
 * The proposal is symmetric, so the Hastings ratio is just P(H')/P(H).
 *
 * @param rng Random number generator
 * @param history Current history
 * @returns New history and log Hastings ratio (0, since proposal is symmetric)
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
    const u = rng();

    const newBranchLengths = new Map(history.branchLength);
    newBranchLengths.set(bk_ij, u * totalLen);
    newBranchLengths.set(bk_jk, (1 - u) * totalLen);

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    // Symmetric proposal: log Hastings ratio = 0
    return { h_prime, logHastingsRatio: 0 };
}

// ============================================================
// Move selection and execution
// ============================================================

type MoveType = 'alignSubtree' | 'pruneGraftAlign' | 'pruneGraft' | 'treeScale' | 'branchSlide';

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
    logLikelihood: (h: History) => Real
): { h_prime: History; accepted: boolean } {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, history.tree, expansionProb);
    if (leaves.length < 2) return { h_prime: history, accepted: false };

    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { h_prime: history, accepted: false };

    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);

    const [proposed, logHR] = AlignSubtree(
        rng, nodes, rootNode, filteredLeaves, history, bandWidth, params
    );

    if (!isValidHistory(proposed)) return { h_prime: history, accepted: false };

    // AlignSubtree returns the full M-H log acceptance ratio
    // (proposal Q-ratio + target log-likelihood ratio), matching the
    // LaTeX `\alignsubtree` algorithm at doc/tex/main.tex:2701-2704.
    // No further target-ratio addition is applied here.
    if (Math.log(rng()) < logHR) {
        return { h_prime: proposed, accepted: true };
    }
    return { h_prime: history, accepted: false };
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
 * with the convention that `i` is the neighbor of `j` closer to `rootNode`
 * and `l` is the endpoint of the target branch closer to `j`.  This
 * convention is required by the algorithms (see `\prunegraft` line 2940:
 * the composition $(a_{jl} \compose a_{lm})^T$ requires `l` to be on the
 * tree path from `j` to the new midpoint `m`).
 */
function tryPruneGraftMove(
    rng: RandomNumberGenerator,
    history: History,
    params: TKF92Params,
    bandWidth: Integer,
    logLikelihood: (h: History) => Real,
    withAlignment: boolean
): { h_prime: History; accepted: boolean } {
    const nodes = GetTreeNodes(history.tree);
    // Find internal nodes with degree >= 3 (have parent + 2 children)
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 3) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length < 1) return { h_prime: history, accepted: false };

    // Find root (convention: highest node index)
    const allNodes = Array.from(nodes);
    const rootNode = allNodes[allNodes.length - 1];

    // Pick random internal node j; must not equal rootNode for the
    // "i closer to root than j" convention to be well-defined.
    const eligibleJ = internalNodes.filter(n => n !== rootNode);
    if (eligibleJ.length < 1) return { h_prime: history, accepted: false };
    const j = eligibleJ[Math.floor(rng() * eligibleJ.length)];

    // Get neighbors of j
    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return { h_prime: history, accepted: false };

    // LaTeX convention: `i` is the neighbor of `j` on the path to `rootNode`
    // (= the neighbor of `j` such that `rootNode` is reachable from it
    // without crossing the (j, neighbor) edge).
    let i: Node | null = null;
    for (const nb of neighbors) {
        const reachable = reachableFromExcludingEdge(history.tree, nb, makeBranchKey(j, nb));
        if (reachable.has(rootNode)) {
            i = nb;
            break;
        }
    }
    if (i === null) return { h_prime: history, accepted: false };

    // Remaining two neighbors are `x` (to be pruned) and `k` (its sibling).
    // Randomly choose which is x.
    const remainingNeighbors = neighbors.filter(nb => nb !== i);
    const xIdx = Math.floor(rng() * remainingNeighbors.length);
    const x = remainingNeighbors[xIdx];
    const k = remainingNeighbors[1 - xIdx];

    // Pick a target branch (l,n) from the candidate set: branches not
    // adjacent to j.
    const candidateBranches: BranchKey[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u !== j && v !== j) {
            candidateBranches.push(bk);
        }
    }
    if (candidateBranches.length === 0) return { h_prime: history, accepted: false };

    const targetBranch = candidateBranches[Math.floor(rng() * candidateBranches.length)];

    // LaTeX convention: `l` is the endpoint of `targetBranch` on `j`'s side
    // (= reachable from `j` without crossing `targetBranch`).  `n` is the other.
    const reachableFromJ = reachableFromExcludingEdge(history.tree, j, targetBranch);
    const [uEnd, vEnd] = parseBranch(targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(uEnd)) {
        l = uEnd; n = vEnd;
    } else if (reachableFromJ.has(vEnd)) {
        l = vEnd; n = uEnd;
    } else {
        // Both endpoints reachable only via targetBranch — shouldn't happen for a tree
        return { h_prime: history, accepted: false };
    }

    // Sample graft position: l_lm = u * l_ln
    const l_ln = history.branchLength.get(targetBranch)!;
    const u = rng();
    const l_lm = u * l_ln;
    const l_jx = history.branchLength.get(makeBranchKey(j, x))!;
    const l_mx = l_jx; // Keep same branch length for x

    // Length correction factor: l_ik / l_ln
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    const logLengthCorrection = Math.log(l_ij + l_jk) - Math.log(l_ln);

    // PruneGraftAlign and PruneGraft both return the full M-H log
    // acceptance ratio (matching the LaTeX `\prunegraftalign` and
    // `\prunegraft` algorithms).  We only fold in the topology-
    // selection length-correction here; no extra target-ratio.
    if (withAlignment) {
        const result = PruneGraftAlign(
            rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params
        );
        if (!isValidHistory(result.h_prime)) return { h_prime: history, accepted: false };
        const logAccept = result.logHastingsRatio + logLengthCorrection;
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true };
        }
    } else {
        const result = PruneGraft(
            rng, i, j, x, l, n, history, l_lm, l_mx, params
        );
        if (!isValidHistory(result.h_prime)) return { h_prime: history, accepted: false };
        const logAccept = result.logHastingsRatio + logLengthCorrection;
        if (Math.log(rng()) < logAccept) {
            return { h_prime: result.h_prime, accepted: true };
        }
    }
    return { h_prime: history, accepted: false };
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
    const rng = seededRNG(config.seed);
    const logLikelihood = makeTKFLogLikelihood(config.params);
    const burnIn = Math.max(0, config.burnIn ?? 0);
    const strictMoves = config.strictMoves ?? false;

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
        const moveType = selectMove(rng, config.moveWeights);
        const stats = trace.acceptanceRates.get(moveType)!;
        stats.proposed++;

        let result: { h_prime: History; accepted: boolean } | null = null;

        try {
            switch (moveType) {
                case 'alignSubtree':
                    result = tryAlignSubtree(
                        rng, current, config.params,
                        config.subtreeExpansionProb, config.bandWidth, logLikelihood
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
                    if (bsResult) {
                        const newLL = logLikelihood(bsResult.h_prime);
                        const logAccept = bsResult.logHastingsRatio + newLL - currentLL;
                        if (Math.log(rng()) < logAccept) {
                            result = { h_prime: bsResult.h_prime, accepted: true };
                            currentLL = newLL;
                        } else {
                            result = { h_prime: current, accepted: false };
                        }
                    } else {
                        result = { h_prime: current, accepted: false };
                    }
                    break;
                }
            }
        } catch (err) {
            if (strictMoves) throw err;
            trace.errorCounts.set(moveType, (trace.errorCounts.get(moveType) ?? 0) + 1);
            result = { h_prime: current, accepted: false };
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
            trace.sampledHistories.push(current);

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
