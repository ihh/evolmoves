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
import { Node, Tree, BranchKey, BranchLengthMap, degree, GetTreeNodes } from '../tree';
import { NodeNameMap } from '../msa';
import { History, BuildMSA } from '../history';
import { TKF92Params } from '../tkf';
import { makeTKFLogLikelihood } from '../mcmc';
import {
    MCMCConfig, MCMCMoveWeights, MCMCResult, runMCMC,
} from '../mcmc-runner';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';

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

    // Precompute total tree length once if per-replicate bl resampling
    // is enabled; the simplex draws preserve this total exactly.
    const totalBranchLength = Array.from(config.branchLength.values())
        .reduce((s, ell) => s + ell, 0);
    const branchKeys = Array.from(config.branchLength.keys());

    for (let r = 0; r < config.R; r++) {
        const truthSeed = config.seedBase + 2 * r;
        const mcmcSeed = config.seedBase + 2 * r + 1;

        // 1. Sample truth from prior.
        const truthRng = seededRNG(truthSeed);
        const branchLengthThisRep: BranchLengthMap = config.sampleBranchLengthsPerReplicate
            ? (() => {
                const draw = sampleUniformSimplex(truthRng, branchKeys.length, totalBranchLength);
                const m: BranchLengthMap = new Map();
                for (let i = 0; i < branchKeys.length; i++) m.set(branchKeys[i], draw[i]);
                return m;
            })()
            : config.branchLength;
        const historyTrue = SimulateHistory(
            truthRng, config.tree, branchLengthThisRep,
            config.rootNode, config.nodeName, config.params,
        );

        // 2. Compute truth scalars.
        const truthScalars: Record<string, Real> = {};
        for (const name of scalarNames) {
            truthScalars[name] = scalars[name](historyTrue);
        }

        // 3. Run MCMC starting from truth.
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
        const posteriorHistories = mcmcResult.trace.sampledHistories;
        elapsedMs += mcmcResult.elapsedMs;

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
