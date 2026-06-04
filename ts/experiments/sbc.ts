/**
 * Simulation-based calibration (SBC) for the TKF92 MCMC kernel.
 *
 * Draws `R` synthetic problems from the prior, runs MCMC on each, and
 * tallies the rank of the truth in the marginal posterior for a set of
 * scalar parameters.  Under exact sampling the pooled rank histogram is
 * uniform on `[0, posteriorSize]` (Talts et al. 2018); systematic
 * deviations point at sampler bias.
 *
 * Spec: doc/plans/experimental-plan.md §2.6.
 *
 * Per-replicate flow:
 *   1. SimulateHistory(truthRNG, tree, branch, root, names, params)
 *      → `historyTrue` (drawn from the prior).
 *   2. runMCMC(historyTrue, mcmcConfig) starting from the truth.
 *      Post-burn-in samples are draws from `P(history|leaves)`.
 *   3. For each scalar `s`, rank = #{ posteriorSample : s(post) < s(true) }
 *      + 0.5 × #{ posteriorSample : s(post) == s(true) }.
 *      Rank is normalised to `[0, 1]` by dividing by `posteriorSize`.
 *
 * Tree topology and branch lengths are held fixed; SBC here checks
 * calibration of the alignment-sampling parts of the kernel.  Adding
 * tree-topology and branch-length moves to the calibration sweep is
 * future work (the rank machinery is move-agnostic; just enable the
 * relevant moves and ranking scalars).
 */

import { Integer, Real, RandomNumberGenerator, sampleUniformSimplex } from '../mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, degree, GetTreeNodes, Parent, makeBranchKey } from '../tree';
import { NodeNameMap } from '../msa';
import { History, BuildMSA } from '../history';
import { TKF92Params } from '../tkf';
import { makeTKFLogLikelihood } from '../mcmc';
import {
    MCMCConfig, MCMCMoveWeights, MCMCResult, runMCMC,
} from '../mcmc-runner';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';
import { LogTargetTerm } from '../priors';
import { runReplicaMCMC, ReplicaMCMCConfig } from '../replica-mcmc';

/**
 * A topology + root + node-name bundle.  Used when SBC draws a
 * topology per replicate from a finite set; each topology must be a
 * complete labeling of the SAME leaf set so the chain's per-topology
 * sub-marginals can be compared via topology-invariant scalars (logL,
 * tree height, total length, alignment length).
 */
export interface TopologyChoice {
    tree: Tree;
    rootNode: Node;
    nodeName: NodeNameMap;
}

/**
 * A scalar function of the History — anything we want to compute a
 * rank for.  Closures over `params` (e.g. the log-likelihood) are
 * captured in the entries of `SCALARS_FACTORY` below.
 */
export type Scalar = (h: History) => Real;

/**
 * Default scalar set: just the joint log-likelihood at the true
 * params.  Discrete scalars (sequence length, MSA column count) and
 * even ratio-based "continuous" scalars (e.g.\ pairwise identity)
 * are ineffective on tiny fixtures where the prior produces few
 * indels and the rank computation's tie-handling forces ranks into
 * one bin.  Log-likelihood is a real-valued sum over many
 * log-probability terms and stays continuous across the small-indel
 * regime, so it is the one robust default.
 *
 * Use `richScalars` instead on a larger fixture (longer branches,
 * higher indel rates) where pairwise identity is genuinely
 * informative.
 */
export function defaultScalars(params: TKF92Params): Record<string, Scalar> {
    const logL = makeTKFLogLikelihood(params);
    return { logLikelihood: logL };
}

/**
 * Richer scalar set including mean pairwise identity across leaf
 * pairs (column-co-occupancy ratio: #columns where both leaves
 * present / #columns where either is present).  Continuous-valued
 * in [0, 1] but only informative when the prior produces alignments
 * with enough indels to avoid saturation at 1.0.  Returns NaN when
 * no leaf pair has any shared column (SBC then filters that
 * replicate).
 */
/**
 * Topology-invariant scalars for full Tier-1.6 SBC where each
 * replicate samples its own topology + branch lengths from the prior.
 * Augments `richScalars` with three structural scalars that have
 * meaningful ranks regardless of which topology the truth was drawn
 * from:
 *   - `treeHeight`: longest root-to-leaf branch-length sum
 *   - `totalBranchLength`: Σ branch lengths in the tree
 *   - `alignmentLength`: number of MSA columns
 *
 * The first two probe `TreeScaling` and `BranchSliding` correctness;
 * the third probes the indel kernel + the alignment-sampling moves.
 */
export function fullSBCScalars(params: TKF92Params): Record<string, Scalar> {
    const rich = richScalars(params);
    return {
        ...rich,
        treeHeight: (h: History) => {
            // Root convention (matches isValidHistory): root = max node.
            const allNodes = Array.from(GetTreeNodes(h.tree));
            if (allNodes.length === 0) return 0;
            const root = Math.max(...allNodes);
            // Max root-to-leaf distance via DFS, summing branchLength.
            let best = 0;
            const stack: Array<[Node, Real]> = [[root, 0]];
            while (stack.length > 0) {
                const [n, depth] = stack.pop()!;
                // Children = neighbours other than parent.  Use Parent() to
                // identify direction.
                let isLeaf = true;
                for (const m of allNodes) {
                    if (m === n) continue;
                    if (Parent(m, h.tree, root) === n) {
                        isLeaf = false;
                        const bk = makeBranchKey(m, n);
                        const ell = h.branchLength.get(bk) ?? 0;
                        stack.push([m, depth + ell]);
                    }
                }
                if (isLeaf && depth > best) best = depth;
            }
            return best;
        },
        totalBranchLength: (h: History) => {
            let total = 0;
            for (const ell of h.branchLength.values()) total += ell;
            return total;
        },
        alignmentLength: (h: History) => BuildMSA(h).length,
    };
}

export function richScalars(params: TKF92Params): Record<string, Scalar> {
    const logL = makeTKFLogLikelihood(params);
    return {
        logLikelihood: logL,
        meanPairwiseIdentity: (h: History) => {
            const msa = BuildMSA(h);
            const leaves: Node[] = [];
            for (const n of GetTreeNodes(h.tree)) {
                if (degree(n, h.tree) === 1) leaves.push(n);
            }
            let totalRatioSum = 0;
            let pairsCounted = 0;
            for (let i = 0; i < leaves.length; i++) {
                for (let j = i + 1; j < leaves.length; j++) {
                    let bothPresent = 0;
                    let eitherPresent = 0;
                    for (const col of msa) {
                        const iHere = col.has(leaves[i]);
                        const jHere = col.has(leaves[j]);
                        if (iHere && jHere) bothPresent++;
                        if (iHere || jHere) eitherPresent++;
                    }
                    if (eitherPresent > 0) {
                        totalRatioSum += bothPresent / eitherPresent;
                        pairsCounted++;
                    }
                }
            }
            if (pairsCounted === 0) return NaN;
            return totalRatioSum / pairsCounted;
        },
    };
}

export interface SBCConfig {
    /** Number of synthetic replicates. */
    R: Integer;
    /** MCMC iterations per replicate (pre-thinning). */
    numIterations: Integer;
    /** Burn-in iterations to discard. */
    burnIn: Integer;
    /** Thinning factor: keep every `thinning`-th iteration. */
    thinning: Integer;
    /** Fixed tree topology used for every replicate. */
    tree: Tree;
    /** Fixed branch lengths used for every replicate. */
    branchLength: BranchLengthMap;
    /** Node-name map matching the tree. */
    nodeName: NodeNameMap;
    /** Root node for simulation traversal. */
    rootNode: Node;
    /** TKF92 parameters used for both simulation and MCMC target. */
    params: TKF92Params;
    /** Move weights for the MCMC kernel. */
    moveWeights: MCMCMoveWeights;
    /** Subtree-expansion probability for AlignSubtree etc. */
    subtreeExpansionProb: Real;
    /** Envelope band width for alignment proposals. */
    bandWidth: Integer;
    /** Log-scale bound for the TreeScaling move (unused if weight=0). */
    logScaleBound: Real;
    /** Seed offset.  Replicate `r` uses seeds `seedBase + 2r` (truth)
     *  and `seedBase + 2r + 1` (MCMC). */
    seedBase: Integer;
    /** Optional scalar set; defaults to `defaultScalars(params)`. */
    scalars?: Record<string, Scalar>;
    /**
     * Per-replicate branch-length resampling.  When `true`, each
     * replicate draws fresh branch lengths from the uniform simplex
     * with total `Σ config.branchLength` (the "sum-preserving simplex"
     * test prior implied by PGA/PG: both moves exactly preserve the
     * total tree branch length, so the chain's stationary marginal
     * over `BranchLengthMap` lives on that simplex).
     *
     * Required when the mixed-move SBC includes `pruneGraftAlign` or
     * `pruneGraft` — otherwise the truth sits at a fixed corner of the
     * simplex while the chain wanders the whole simplex, giving a
     * manifold mismatch that fails SBC even when the kernel is
     * detailed-balance correct.
     */
    sampleBranchLengthsPerReplicate?: boolean;
    /**
     * Per-replicate topology resampling.  When provided as a non-empty
     * list, each replicate draws a topology uniformly from this list.
     * Each entry is a `{tree, rootNode, nodeName}` triple — all entries
     * MUST share the same leaf set (same leaf names) so the chain's
     * per-topology sub-marginals can be compared via topology-invariant
     * scalars (logL, tree height, total length, alignment length).
     *
     * If unset or empty, the single fixed `tree`+`rootNode`+`nodeName`
     * at the top level of this config is used for every replicate
     * (backward-compatible with pre-Tier-1.6 SBC tests).
     *
     * Branch-length resampling (controlled by
     * `sampleBranchLengthsPerReplicate`) draws fresh bls per replicate
     * regardless of topology; combine with this for the full §2.6
     * Tier-1.6 SBC.
     */
    topologies?: TopologyChoice[];
    /**
     * Optional list of `LogTargetTerm`s for the chain target (e.g. tree
     * priors).  When provided, each replicate:
     *   - draws branch lengths via `term.sampleHistoryComponents`
     *     (composed in order across all terms that provide it),
     *     overriding the `sampleBranchLengthsPerReplicate` simplex path
     *   - the chain MCMC includes the same `terms` so the target is
     *     `likelihood(h) + Σ_t term[t].logProb(state)`
     * This is the full Tier-1.6 SBC path: the SBC truth-draw and the
     * chain target use the same priors, so chain marginal = SBC prior
     * marginal at convergence.
     */
    terms?: LogTargetTerm[];
    /**
     * Optional replica-exchange ladder for MCMC chains.  When provided,
     * each replicate runs `runReplicaMCMC` with this ladder instead of
     * a single-chain `runMCMC`.  The cold (T=1) chain's trace supplies
     * the posterior samples.  Required at high-κ fixtures (≥0.95) where
     * single-chain MCMC fails to bridge modes — see memory
     * `feedback_apply_replica_exchange_lesson` and the Phase B / E
     * survey results that established this empirically.
     */
    replicaLadder?: { temperatures: Real[] | { sub: Real[]; indel: Real[] }; swapInterval: Integer };
}

export interface SBCRankRecord {
    replicate: Integer;
    scalarName: string;
    truth: Real;
    /** SBC rank: count of posterior samples strictly less than truth
     *  plus 0.5 × count of ties.  Range: `[0, posteriorSize]`. */
    rank: Real;
    posteriorSize: Integer;
    /** Index into `SBCConfig.topologies` for this replicate's truth
     *  topology, or `-1` if topologies were not resampled. */
    topologyIndex: Integer;
}

export interface SBCResult {
    config: SBCConfig;
    records: SBCRankRecord[];
    /** Sum of MCMC wall-clock times across all replicates. */
    elapsedMs: Real;
}

/**
 * Run the SBC harness.  See module header for the protocol.
 */
export function runSBC(config: SBCConfig): SBCResult {
    const scalars = config.scalars ?? defaultScalars(config.params);
    const scalarNames = Object.keys(scalars);
    const records: SBCRankRecord[] = [];
    let elapsedMs = 0;

    // Precompute total tree length once; the simplex draws preserve
    // this total exactly across replicates and topologies.
    const totalBranchLength = Array.from(config.branchLength.values())
        .reduce((s, ell) => s + ell, 0);
    const topologies = config.topologies && config.topologies.length > 0
        ? config.topologies
        : null;

    for (let r = 0; r < config.R; r++) {
        const truthSeed = config.seedBase + 2 * r;
        const mcmcSeed = config.seedBase + 2 * r + 1;

        // 1. Sample truth from prior.
        const truthRng = seededRNG(truthSeed);

        // 1a. Topology choice (uniform if topologies provided).
        let topologyIndex = -1;
        let treeThisRep = config.tree;
        let rootNodeThisRep = config.rootNode;
        let nodeNameThisRep = config.nodeName;
        if (topologies !== null) {
            topologyIndex = Math.floor(truthRng() * topologies.length);
            if (topologyIndex >= topologies.length) topologyIndex = topologies.length - 1;
            const choice = topologies[topologyIndex];
            treeThisRep = choice.tree;
            rootNodeThisRep = choice.rootNode;
            nodeNameThisRep = choice.nodeName;
        }

        // 1b. Branch-length choice.  Priority order:
        //   (i) If any term in `config.terms` provides
        //       `sampleHistoryComponents`, compose them in order to
        //       produce the truth's branchLength map.  The chain uses
        //       the SAME terms, so chain marginal = SBC prior marginal.
        //  (ii) Else if `sampleBranchLengthsPerReplicate` or topologies
        //       were resampled, draw uniformly on the simplex with the
        //       same total length as `config.branchLength` (legacy
        //       Tier-1.6-without-terms path; PG/PGA preserve this).
        // (iii) Else use the fixed `config.branchLength`.
        let branchLengthThisRep: BranchLengthMap;
        const termsWithBL = (config.terms ?? []).filter(t => t.sampleHistoryComponents);
        if (termsWithBL.length > 0) {
            // Compose contributions from each term in order; the last
            // term to set a given key wins.
            branchLengthThisRep = new Map();
            for (const t of termsWithBL) {
                const partial = t.sampleHistoryComponents!(truthRng, treeThisRep, new Map());
                if (partial.branchLength) {
                    for (const [bk, ell] of partial.branchLength) {
                        branchLengthThisRep.set(bk, ell);
                    }
                }
            }
        } else if (config.sampleBranchLengthsPerReplicate || topologies !== null) {
            const branchKeysThisRep: BranchKey[] = topologies !== null
                ? Array.from(treeThisRep)
                : Array.from(config.branchLength.keys());
            const draw = sampleUniformSimplex(
                truthRng, branchKeysThisRep.length, totalBranchLength,
            );
            branchLengthThisRep = new Map();
            for (let i = 0; i < branchKeysThisRep.length; i++) {
                branchLengthThisRep.set(branchKeysThisRep[i], draw[i]);
            }
        } else {
            branchLengthThisRep = config.branchLength;
        }
        const historyTrue = SimulateHistory(
            truthRng, treeThisRep, branchLengthThisRep,
            rootNodeThisRep, nodeNameThisRep, config.params,
        );

        // 2. Compute truth scalars.
        const truthScalars: Record<string, Real> = {};
        for (const name of scalarNames) {
            truthScalars[name] = scalars[name](historyTrue);
        }

        // 3. Run MCMC starting from truth.  When `config.terms` is set,
        //    the runner adds `Σ_t term[t].logProb(state)` to the chain
        //    target.  When `config.replicaLadder` is set, runs as a
        //    replica-exchange chain and uses the cold-chain trace —
        //    required at κ≥0.95 fixtures where single-chain mixing fails.
        let posteriorHistories: History[];
        let elapsedMsThisRep: Real;
        if (config.replicaLadder) {
            const replicaConfig: ReplicaMCMCConfig = {
                seed: mcmcSeed,
                numIterations: config.numIterations,
                params: config.params,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                burnIn: config.burnIn,
                temperatures: config.replicaLadder.temperatures,
                swapInterval: config.replicaLadder.swapInterval,
                terms: config.terms,
            };
            const result = runReplicaMCMC(historyTrue, replicaConfig);
            posteriorHistories = result.coldTrace.sampledHistories;
            elapsedMsThisRep = result.elapsedMs;
        } else {
            const mcmcConfig: MCMCConfig = {
                seed: mcmcSeed,
                numIterations: config.numIterations,
                params: config.params,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                burnIn: config.burnIn,
                terms: config.terms,
            };
            const mcmcResult: MCMCResult = runMCMC(historyTrue, mcmcConfig);
            posteriorHistories = mcmcResult.trace.sampledHistories;
            elapsedMsThisRep = mcmcResult.elapsedMs;
        }
        elapsedMs += elapsedMsThisRep;

        const posteriorSize = posteriorHistories.length;

        // 4. Rank truth in posterior for each scalar.
        for (const name of scalarNames) {
            const truthValue = truthScalars[name];
            if (!Number.isFinite(truthValue)) continue;  // undefined truth (e.g. NaN identity on empty alignment)
            let rank = 0;
            let countedSamples = 0;
            for (const h of posteriorHistories) {
                const v = scalars[name](h);
                if (!Number.isFinite(v)) continue;
                countedSamples++;
                if (v < truthValue) rank += 1;
                else if (v === truthValue) rank += 0.5;
            }
            if (countedSamples === 0) continue;
            records.push({
                replicate: r,
                scalarName: name,
                truth: truthValue,
                rank,
                posteriorSize: countedSamples,
                topologyIndex,
            });
        }
    }

    return { config, records, elapsedMs };
}

/**
 * Group SBC records by scalar name and return per-scalar normalised
 * ranks in `[0, 1]`.
 */
export function ranksByScalar(result: SBCResult): Map<string, Real[]> {
    const out = new Map<string, Real[]>();
    for (const rec of result.records) {
        if (rec.posteriorSize === 0) continue;
        const normalised = rec.rank / rec.posteriorSize;
        const arr = out.get(rec.scalarName) ?? [];
        arr.push(normalised);
        out.set(rec.scalarName, arr);
    }
    return out;
}

/**
 * Bin ranks into `K` bins of equal width on `[0, 1]` and return the
 * counts.  Bin assignment: `floor(rank * K)`, clamped to `K-1`.
 */
export function histogramRanks(ranks: Real[], K: Integer): Integer[] {
    const counts = new Array<Integer>(K).fill(0);
    for (const r of ranks) {
        let bin = Math.floor(r * K);
        if (bin < 0) bin = 0;
        if (bin >= K) bin = K - 1;
        counts[bin] += 1;
    }
    return counts;
}

/**
 * Chi-squared statistic for uniformity of `counts` (sum N, K bins),
 * compared to the expected count `N/K` per bin.  Degrees of freedom
 * = K - 1.
 */
export function chiSquaredUniformity(counts: Integer[]): Real {
    const N = counts.reduce((s, c) => s + c, 0);
    const K = counts.length;
    const expected = N / K;
    let chi2 = 0;
    for (const c of counts) {
        const d = c - expected;
        chi2 += (d * d) / expected;
    }
    return chi2;
}
