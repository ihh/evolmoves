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

import { Integer, Real, RandomNumberGenerator } from '../mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, degree, GetTreeNodes } from '../tree';
import { NodeNameMap } from '../msa';
import { History, BuildMSA } from '../history';
import { TKF92Params } from '../tkf';
import { makeTKFLogLikelihood } from '../mcmc';
import {
    MCMCConfig, MCMCMoveWeights, MCMCResult, runMCMC,
} from '../mcmc-runner';
import { runReplicaMCMC, ReplicaMCMCConfig } from '../replica-mcmc';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';

/**
 * A scalar function of the History — anything we want to compute a
 * rank for.  Closures over `params` (e.g. the log-likelihood) are
 * captured in the entries of `SCALARS_FACTORY` below.
 */
export type Scalar = (h: History) => Real;

/**
 * Set of named scalar extractors, factory-built so log-likelihood-style
 * scalars can capture the run's `params`.
 */
export function defaultScalars(params: TKF92Params): Record<string, Scalar> {
    const logL = makeTKFLogLikelihood(params);
    return {
        // Sum of internal-node sequence lengths.  Leaves are observed,
        // so their lengths are fixed across the chain; this isolates
        // the alignment-driven length variation.
        totalInternalSeqLength: (h: History) => {
            let total = 0;
            for (const n of GetTreeNodes(h.tree)) {
                if (degree(n, h.tree) === 1) continue;
                total += h.seqLen.get(n)!;
            }
            return total;
        },
        // Number of columns in the implied MSA.  Direct read on the
        // alignment-length parameter highlighted in the §2.6 spec.
        msaColumnCount: (h: History) => BuildMSA(h).length,
        // Joint log-likelihood at the true params.  A common SBC
        // scalar; flat rank histogram on this implies the chain
        // probes the energy landscape correctly.
        logLikelihood: logL,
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
    /** If provided, use replica-tempered MCMC with this temperature ladder
     *  (must start at T=1).  Required to break the empty-internal-state
     *  trap on prior draws with `L_root = 0`; see
     *  `doc/plans/kernel-mixing-investigation.md` for details. */
    temperatures?: Real[];
    /** Iterations between replica-swap attempts.  Defaults to 50; ignored
     *  if `temperatures` is unset. */
    swapInterval?: Integer;
}

export interface SBCRankRecord {
    replicate: Integer;
    scalarName: string;
    truth: Real;
    /** SBC rank: count of posterior samples strictly less than truth
     *  plus 0.5 × count of ties.  Range: `[0, posteriorSize]`. */
    rank: Real;
    posteriorSize: Integer;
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

    for (let r = 0; r < config.R; r++) {
        const truthSeed = config.seedBase + 2 * r;
        const mcmcSeed = config.seedBase + 2 * r + 1;

        // 1. Sample truth from prior.
        const truthRng = seededRNG(truthSeed);
        const historyTrue = SimulateHistory(
            truthRng, config.tree, config.branchLength,
            config.rootNode, config.nodeName, config.params,
        );

        // 2. Compute truth scalars.
        const truthScalars: Record<string, Real> = {};
        for (const name of scalarNames) {
            truthScalars[name] = scalars[name](historyTrue);
        }

        // 3. Run MCMC starting from truth.  Use replica-tempered MCMC
        // if a temperature ladder was provided (needed for empty-state
        // trap relief on small problems); otherwise plain runMCMC.
        let posteriorHistories: History[];
        let perReplicaElapsed: Real;
        if (config.temperatures && config.temperatures.length > 1) {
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
                temperatures: config.temperatures,
                swapInterval: config.swapInterval ?? 50,
            };
            const replicaResult = runReplicaMCMC(historyTrue, replicaConfig);
            posteriorHistories = replicaResult.coldTrace.sampledHistories;
            perReplicaElapsed = replicaResult.elapsedMs;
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
            };
            const mcmcResult: MCMCResult = runMCMC(historyTrue, mcmcConfig);
            posteriorHistories = mcmcResult.trace.sampledHistories;
            perReplicaElapsed = mcmcResult.elapsedMs;
        }
        elapsedMs += perReplicaElapsed;

        const posteriorSize = posteriorHistories.length;

        // 4. Rank truth in posterior for each scalar.
        for (const name of scalarNames) {
            const truthValue = truthScalars[name];
            let rank = 0;
            for (const h of posteriorHistories) {
                const v = scalars[name](h);
                if (v < truthValue) rank += 1;
                else if (v === truthValue) rank += 0.5;
            }
            records.push({
                replicate: r,
                scalarName: name,
                truth: truthValue,
                rank,
                posteriorSize,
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
