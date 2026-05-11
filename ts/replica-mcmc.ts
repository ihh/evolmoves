/**
 * Replica-tempered MCMC (Metropolis-Coupled MCMC, "MC³"; parallel
 * tempering).
 *
 * Runs N chains in parallel at temperatures `T_1, T_2, ..., T_N` (with
 * `T_1 = 1` being the "cold" target chain), each targeting
 * `P(history|leaves, params)^{1/T_i}` via a tempered copy of
 * `TKF92Params`.  Every `swapInterval` iterations, attempts adjacent
 * swaps `(c, c+1)` using the standard MC³ acceptance criterion:
 *
 *   log α_swap = (1/T_c − 1/T_{c+1}) × (logP(h_{c+1}) − logP(h_c))
 *
 * where `logP` is the *untempered* (T=1) target log-likelihood evaluated
 * on each chain's current state.  This is symmetric in the swap
 * proposal, so detailed balance only requires the inverse-temperature
 * cross-product of untempered targets.
 *
 * The cold chain's trace is the result.  Hot chains explore freely
 * (their indel HMMs are flatter, so they routinely visit regions like
 * non-empty internal sequences that the cold chain can't reach
 * unaided); accepted swaps inject those samples into the cold chain.
 *
 * Implementation: this orchestrator calls `runMCMC` once per chain per
 * inter-swap block (of length `swapInterval`), then attempts swaps,
 * then loops.  Trace fields are concatenated across blocks per chain.
 * The per-chain `MCMCResult.trace` accumulates exactly the same things
 * `runMCMC` would record in a single uninterrupted run, minus any
 * trace records that fell on iterations exactly at block boundaries
 * (none lost here because block boundaries are integer multiples of
 * `thinning` whenever `swapInterval % thinning === 0`).
 */
import { Integer, Real, RandomNumberGenerator } from './mathutil';
import { Node, BranchLengthMap } from './tree';
import { History } from './history';
import { TKF92Params } from './tkf';
import { makeTKFLogLikelihood } from './mcmc';
import {
    MCMCConfig, MCMCMoveWeights, MCMCResult, MCMCTrace, runMCMC,
} from './mcmc-runner';
import { seededRNG } from './rng';

export interface ReplicaMCMCConfig {
    seed: number;
    numIterations: Integer;
    /** Base parameters; per-chain temperature is overlaid on top of these. */
    params: TKF92Params;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: number;
    bandWidth: Integer;
    thinning: number;
    logScaleBound: number;
    referenceHistory?: History;
    burnIn?: number;
    strictMoves?: boolean;
    /**
     * Temperature ladder.  `temperatures[0]` must equal 1 (the cold /
     * target chain).  Recommended geometric, e.g. `[1, 2, 4, 8]`.  The
     * cost is linear in `temperatures.length`.
     */
    temperatures: Real[];
    /** Iterations between swap attempts.  Should divide `numIterations`
     *  and ideally also `thinning` to avoid losing trace records at
     *  block boundaries. */
    swapInterval: Integer;
}

export interface ReplicaSwapStats {
    /** Index of the lower (colder) chain in the swap pair. */
    i: number;
    accepted: number;
    proposed: number;
}

export interface ReplicaMCMCResult {
    /** Trace from the T=1 chain — this is "the answer". */
    coldTrace: MCMCTrace;
    /** All chains' traces, for diagnostics. */
    allTraces: MCMCTrace[];
    /** Final histories per chain. */
    finalHistories: History[];
    config: ReplicaMCMCConfig;
    elapsedMs: Real;
    /** Swap acceptance counts per adjacent pair. */
    swapStats: ReplicaSwapStats[];
}

function makeEmptyTrace(numMoveTypes: number): MCMCTrace {
    return {
        logLikelihood: [],
        treeDistance: [],
        alignmentDistance: [],
        treeHeight: [],
        totalTreeLength: [],
        alignmentLength: [],
        acceptanceRates: new Map(),
        errorCounts: new Map(),
        wallClockMs: [],
        sampledHistories: [],
        burnInRecords: 0,
    };
}

function appendTrace(dst: MCMCTrace, src: MCMCTrace): void {
    dst.logLikelihood.push(...src.logLikelihood);
    dst.treeDistance.push(...src.treeDistance);
    dst.alignmentDistance.push(...src.alignmentDistance);
    dst.treeHeight.push(...src.treeHeight);
    dst.totalTreeLength.push(...src.totalTreeLength);
    dst.alignmentLength.push(...src.alignmentLength);
    dst.wallClockMs.push(...src.wallClockMs);
    dst.sampledHistories.push(...src.sampledHistories);
    for (const [moveType, rate] of src.acceptanceRates) {
        const existing = dst.acceptanceRates.get(moveType) ?? { accepted: 0, proposed: 0 };
        existing.accepted += rate.accepted;
        existing.proposed += rate.proposed;
        dst.acceptanceRates.set(moveType, existing);
    }
    for (const [moveType, count] of src.errorCounts) {
        dst.errorCounts.set(moveType, (dst.errorCounts.get(moveType) ?? 0) + count);
    }
}

function applyBurnIn(trace: MCMCTrace, burnInIterations: Integer, thinning: Integer): void {
    if (burnInIterations <= 0) return;
    const burnSamples = Math.floor(burnInIterations / thinning);
    if (burnSamples >= trace.logLikelihood.length) {
        // All samples are burned; clear.
        trace.logLikelihood = [];
        trace.treeDistance = [];
        trace.alignmentDistance = [];
        trace.treeHeight = [];
        trace.totalTreeLength = [];
        trace.alignmentLength = [];
        trace.wallClockMs = [];
        trace.sampledHistories = [];
        trace.burnInRecords = trace.logLikelihood.length;
        return;
    }
    trace.burnInRecords = burnSamples;
    trace.logLikelihood = trace.logLikelihood.slice(burnSamples);
    trace.treeDistance = trace.treeDistance.slice(burnSamples);
    trace.alignmentDistance = trace.alignmentDistance.slice(burnSamples);
    trace.treeHeight = trace.treeHeight.slice(burnSamples);
    trace.totalTreeLength = trace.totalTreeLength.slice(burnSamples);
    trace.alignmentLength = trace.alignmentLength.slice(burnSamples);
    trace.wallClockMs = trace.wallClockMs.slice(burnSamples);
    trace.sampledHistories = trace.sampledHistories.slice(burnSamples);
}

export function runReplicaMCMC(
    initialHistory: History, config: ReplicaMCMCConfig,
): ReplicaMCMCResult {
    const N = config.temperatures.length;
    if (N < 1) {
        throw new Error('runReplicaMCMC: temperatures must be non-empty');
    }
    if (config.temperatures[0] !== 1) {
        throw new Error(
            `runReplicaMCMC: temperatures[0] must equal 1 (the cold chain); got ${config.temperatures[0]}`,
        );
    }
    if (config.swapInterval <= 0) {
        throw new Error(`runReplicaMCMC: swapInterval must be positive; got ${config.swapInterval}`);
    }

    const swapRng = seededRNG(config.seed + 0x99999);
    const startTime = Date.now();

    const chainHistories: History[] = new Array(N).fill(initialHistory);
    const accumulatedTraces: MCMCTrace[] = new Array(N).fill(null).map(() => makeEmptyTrace(5));
    const swapStats: ReplicaSwapStats[] = [];
    for (let i = 0; i < N - 1; i++) swapStats.push({ i, accepted: 0, proposed: 0 });

    // Untempered logP target, used for swap-acceptance calculation only.
    const untemperedLogTarget = makeTKFLogLikelihood({ ...config.params, temperature: 1 });

    let totalIterDone = 0;
    while (totalIterDone < config.numIterations) {
        const block = Math.min(config.swapInterval, config.numIterations - totalIterDone);

        // Run each chain for `block` iterations at its temperature.
        for (let c = 0; c < N; c++) {
            const chainParams: TKF92Params = {
                ...config.params,
                temperature: config.temperatures[c],
            };
            const subConfig: MCMCConfig = {
                seed: config.seed + c * 1_000_003 + totalIterDone * 31,
                numIterations: block,
                params: chainParams,
                moveWeights: config.moveWeights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
                referenceHistory: config.referenceHistory,
                burnIn: 0,  // burn-in is applied at the end across the accumulated trace
                strictMoves: config.strictMoves,
            };
            const result = runMCMC(chainHistories[c], subConfig);
            chainHistories[c] = result.finalHistory;
            appendTrace(accumulatedTraces[c], result.trace);
        }

        totalIterDone += block;

        // Attempt adjacent swaps.  Skip if we've finished all iterations.
        if (totalIterDone < config.numIterations + block) {
            const untempered: Real[] = chainHistories.map(h => untemperedLogTarget(h));
            for (let c = 0; c < N - 1; c++) {
                const Tc = config.temperatures[c];
                const Tnext = config.temperatures[c + 1];
                const logHR = (1 / Tc - 1 / Tnext) * (untempered[c + 1] - untempered[c]);
                swapStats[c].proposed += 1;
                if (Math.log(swapRng()) < logHR) {
                    [chainHistories[c], chainHistories[c + 1]] = [chainHistories[c + 1], chainHistories[c]];
                    [untempered[c], untempered[c + 1]] = [untempered[c + 1], untempered[c]];
                    swapStats[c].accepted += 1;
                }
            }
        }
    }

    // Apply burn-in (in iterations) to the accumulated traces.
    if (config.burnIn && config.burnIn > 0) {
        for (const t of accumulatedTraces) {
            applyBurnIn(t, config.burnIn, config.thinning);
        }
    }

    return {
        coldTrace: accumulatedTraces[0],
        allTraces: accumulatedTraces,
        finalHistories: chainHistories,
        config,
        elapsedMs: Date.now() - startTime,
        swapStats,
    };
}
