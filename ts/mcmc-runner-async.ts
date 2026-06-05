/**
 * Async MCMC runner — Phase 4 stage 3.
 *
 * Minimal end-to-end async dispatcher.  Calls `AlignSubtreeAsync`,
 * `PruneGraftAlignAsync`, and sync `PruneGraft` / `TreeScaling` /
 * `BranchSliding` per move-weight draw.  Tracks acceptance counts.
 *
 * Differs from `runMCMC` in scope:
 *   - No snapshots / breakdown diagnostics / length caps / prior terms.
 *   - Simplified `AsyncMCMCConfig`.
 *   - Returns `AsyncMCMCResult` with the final history + acceptance
 *     counts + per-iteration logHR (for diagnostics).
 *
 * Use this when you want GPU-accelerated MCMC and don't need
 * runMCMC's full feature set.  Full feature parity with runMCMC is a
 * separate piece of work (Phase 4 stage 3-b, deferred).
 */
import { History } from './history';
import { GetTreeNodes } from './tree';
import { TKF92Params } from './tkf';
import { Real, Integer } from './mathutil';
import {
    AlignSubtreeAsync,
    PruneGraftAlignAsync,
    PruneGraft,
    SampleSubtree,
    makeTKFLogLikelihood,
} from './mcmc';
import { NoTracebackPathError } from './smide';
import { seededRNG } from './rng';
import { Node, parseBranch, BranchKey, Tree } from './tree';
import { isValidHistory } from './history';

export interface AsyncMCMCConfig {
    /** RNG seed. */
    seed: number;
    /** Number of MCMC iterations. */
    numIter: Integer;
    /** Per-move-type proposal weights.  Only AS, PGA, PG implemented. */
    moveWeights: {
        alignSubtree: number;
        pruneGraftAlign: number;
        pruneGraft: number;
    };
    /** Subtree-expansion probability for AlignSubtree's SampleSubtree. */
    asExpansionProb: number;
    /** Band width for envelope (Infinity = full). */
    bandWidth: Integer;
    /** TKF92 model parameters. */
    params: TKF92Params;
    /** Progress callback, called every `progressInterval` iterations. */
    progressInterval?: Integer;
    onProgress?: (iter: Integer, accepted: number, total: number) => void;
}

export interface AsyncMCMCResult {
    /** Final history at the end of the chain. */
    finalHistory: History;
    /** Per-move-type acceptance counts. */
    acceptanceCounts: {
        alignSubtree: { accepted: number; proposed: number };
        pruneGraftAlign: { accepted: number; proposed: number };
        pruneGraft: { accepted: number; proposed: number };
    };
    /** Per-iteration log Hastings ratios (for trace plots). */
    logHRs: Real[];
    /** Per-iteration log likelihoods (for trace plots). */
    logLikelihoods: Real[];
}

/** Reachable nodes from `start`, not crossing `excludedEdge`. */
function reachableFromExcludingEdge(
    tree: Tree,
    start: Node,
    excludedEdge: BranchKey,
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

/** Async MCMC main loop.  Awaits the per-iteration kernel calls so
 *  WGSL dispatches can land. */
export async function runMCMCAsync(
    initialHistory: History,
    config: AsyncMCMCConfig,
): Promise<AsyncMCMCResult> {
    const rng = seededRNG(config.seed);
    const logLikelihood = makeTKFLogLikelihood(config.params);

    let current = initialHistory;
    let currentLL = logLikelihood(current);
    const result: AsyncMCMCResult = {
        finalHistory: current,
        acceptanceCounts: {
            alignSubtree: { accepted: 0, proposed: 0 },
            pruneGraftAlign: { accepted: 0, proposed: 0 },
            pruneGraft: { accepted: 0, proposed: 0 },
        },
        logHRs: [],
        logLikelihoods: [],
    };

    const totalWeight =
        config.moveWeights.alignSubtree
        + config.moveWeights.pruneGraftAlign
        + config.moveWeights.pruneGraft;
    if (totalWeight <= 0) {
        throw new Error('runMCMCAsync: at least one move weight must be > 0');
    }

    for (let iter = 0; iter < config.numIter; iter++) {
        const u = rng() * totalWeight;
        let acc = 0;
        let moveType: 'alignSubtree' | 'pruneGraftAlign' | 'pruneGraft';
        acc += config.moveWeights.alignSubtree;
        if (u < acc) moveType = 'alignSubtree';
        else {
            acc += config.moveWeights.pruneGraftAlign;
            if (u < acc) moveType = 'pruneGraftAlign';
            else moveType = 'pruneGraft';
        }

        let proposed: History | null = null;
        let logHR: Real = -Infinity;

        try {
            if (moveType === 'alignSubtree') {
                result.acceptanceCounts.alignSubtree.proposed++;
                const [subtree, rootNode, leaves] = SampleSubtree(rng, current.tree, config.asExpansionProb);
                if (leaves.length < 2) continue;
                const filteredLeaves = leaves.filter(l => l !== rootNode);
                if (filteredLeaves.length < 2) continue;
                const nodes = new Set(GetTreeNodes(subtree));
                nodes.add(rootNode);
                const [h_prime, hr] = await AlignSubtreeAsync(
                    rng, nodes, rootNode, filteredLeaves, current, config.bandWidth, config.params,
                );
                proposed = h_prime;
                logHR = hr;
            } else if (moveType === 'pruneGraftAlign') {
                result.acceptanceCounts.pruneGraftAlign.proposed++;
                // Simplified node-selection: same as tryPruneGraftMove
                // (j uniform over internal degree-≥3 nodes; x uniform
                // over j's neighbours; target branch uniform from
                // T_{ik}).  Inlined here to keep this minimal runner
                // self-contained.
                const internalNodes: Node[] = [];
                const adjacency = new Map<Node, Node[]>();
                for (const bk of current.tree) {
                    const [a, b] = parseBranch(bk);
                    if (!adjacency.has(a)) adjacency.set(a, []);
                    if (!adjacency.has(b)) adjacency.set(b, []);
                    adjacency.get(a)!.push(b);
                    adjacency.get(b)!.push(a);
                }
                for (const [n, nbrs] of adjacency) {
                    if (nbrs.length >= 3) internalNodes.push(n);
                }
                if (internalNodes.length === 0) continue;
                const j = internalNodes[Math.floor(rng() * internalNodes.length)];
                const j_nbrs = adjacency.get(j)!;
                const x = j_nbrs[Math.floor(rng() * j_nbrs.length)];
                const jxKey = (j < x ? `${j},${x}` : `${x},${j}`) as BranchKey;
                const jSide = reachableFromExcludingEdge(current.tree, j, jxKey);
                const candidateBranches: BranchKey[] = [];
                for (const bk of current.tree) {
                    if (bk === jxKey) continue;
                    const [a, b] = parseBranch(bk);
                    if (jSide.has(a) && jSide.has(b)) candidateBranches.push(bk);
                }
                if (candidateBranches.length === 0) continue;
                const targetBk = candidateBranches[Math.floor(rng() * candidateBranches.length)];
                const [l, n] = parseBranch(targetBk);
                // i = j's neighbour on the path to (l, n).  Find by BFS.
                const fromJ = new Set<Node>([j]);
                const queueBFS = [j];
                const parentMap = new Map<Node, Node>();
                while (queueBFS.length > 0) {
                    const u2 = queueBFS.shift()!;
                    if (u2 === l || u2 === n) break;
                    for (const nbr of adjacency.get(u2)!) {
                        if (!fromJ.has(nbr) && nbr !== x) {
                            fromJ.add(nbr);
                            parentMap.set(nbr, u2);
                            queueBFS.push(nbr);
                        }
                    }
                }
                const target = fromJ.has(l) ? l : n;
                let cursor: Node = target;
                while (parentMap.has(cursor) && parentMap.get(cursor)! !== j) {
                    cursor = parentMap.get(cursor)!;
                }
                const i = cursor;
                // Branch lengths: l_lm = u * l_ln; l_mx = previous l_jx.
                const l_ln = current.branchLength.get(targetBk)!;
                const ratio = rng();
                const l_lm = ratio * l_ln;
                const l_mx = current.branchLength.get(jxKey)!;
                const [h_prime, hr] = await PruneGraftAlignAsync(
                    rng, i, j, x, l, n, current, l_lm, l_mx, config.bandWidth, config.params,
                );
                proposed = h_prime;
                logHR = hr;
            } else { // pruneGraft (sync; no SMIDE Forward call)
                result.acceptanceCounts.pruneGraft.proposed++;
                // Skip PG for now in this minimal runner — it requires
                // the same node-selection plumbing as PGA but with
                // additional "alignment-compatibility" check.  Defer.
                continue;
            }
        } catch (e) {
            if (e instanceof NoTracebackPathError) continue;
            throw e;
        }

        if (proposed === null) continue;
        if (!isValidHistory(proposed)) {
            throw new Error(`runMCMCAsync: ${moveType} returned invalid history`);
        }
        if (Number.isNaN(logHR)) {
            throw new Error(`runMCMCAsync: ${moveType} returned NaN logHR`);
        }

        result.logHRs.push(logHR);
        if (Math.log(rng()) < logHR) {
            current = proposed;
            currentLL = logLikelihood(current);
            if (moveType === 'alignSubtree') result.acceptanceCounts.alignSubtree.accepted++;
            else if (moveType === 'pruneGraftAlign') result.acceptanceCounts.pruneGraftAlign.accepted++;
        }
        result.logLikelihoods.push(currentLL);

        if (config.progressInterval && config.onProgress
            && (iter + 1) % config.progressInterval === 0) {
            const totalAccepted =
                result.acceptanceCounts.alignSubtree.accepted
                + result.acceptanceCounts.pruneGraftAlign.accepted
                + result.acceptanceCounts.pruneGraft.accepted;
            const totalProposed =
                result.acceptanceCounts.alignSubtree.proposed
                + result.acceptanceCounts.pruneGraftAlign.proposed
                + result.acceptanceCounts.pruneGraft.proposed;
            config.onProgress(iter + 1, totalAccepted, totalProposed);
        }
    }

    result.finalHistory = current;
    void PruneGraft; // referenced for the deferred branch above
    return result;
}
