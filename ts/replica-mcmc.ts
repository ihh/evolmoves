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
import * as fs from 'fs';
import { Integer, Real } from './mathutil';
import { History } from './history';
import { TKF92Params } from './tkf';
import { makeTKFLogLikelihoodComponents } from './mcmc';
import {
    MCMCConfig, MCMCMoveWeights, MCMCTrace, runMCMC,
} from './mcmc-runner';
import { seededRNG, withCallCount } from './rng';
import { Alphabet } from './sequence';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';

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
     *
     * Legacy "model-wide" form: a single `number[]` applies the same
     * temperature to both substitution and indel sides on each chain
     * (equivalent to `T_sub = T_indel = temperatures[c]` per LaTeX
     * §"Tempered MCMC and replica exchange").  Use this only when you
     * want exact backward compatibility with the pre-separable scheme.
     *
     * Separable form: an object `{ sub, indel }` where each is a length-N
     * array giving the substitution-side and indel-side temperatures
     * independently per chain.  Both arrays must start with 1 (cold
     * chain at the target).  Holding `indel: [1, ..., 1]` and ramping
     * `sub` only is the recommended setup for diverged-substitution
     * targets with bounded ancestral sequence length.
     */
    temperatures: Real[] | { sub: Real[]; indel: Real[] };
    /** Iterations between swap attempts.  Should divide `numIterations`
     *  and ideally also `thinning` to avoid losing trace records at
     *  block boundaries. */
    swapInterval: Integer;
    /** Periodic snapshot (paired with `snapshotInterval` and `alphabet`).
     *  See `resumeReplicaMCMC`.  When set, a JSON snapshot of the full
     *  multi-chain state is written every `snapshotInterval` iterations.
     *  `snapshotInterval` should be a multiple of `swapInterval` (snapshots
     *  fire only at swap-block boundaries). */
    snapshotPath?: string;
    snapshotInterval?: Integer;
    /** Alphabet for cigartree-encoding histories in snapshots.  Required
     *  when `snapshotPath` is set. */
    alphabet?: Alphabet;
    /** Optional internal-sequence-length cap.  Forwarded to each chain's
     *  `runMCMC` config.  See `MCMCConfig.maxInternalSeqLenRatio`. */
    maxInternalSeqLenRatio?: number;
    /** Optional hard absolute cap on every node's sequence length
     *  (leaves AND internals).  Forwarded to each chain.  See
     *  `MCMCConfig.maxSeqLength`. */
    maxSeqLength?: number;
    /** Optional per-chain wall-clock cap (seconds).  Forwarded to each
     *  chain's `runMCMC` config.  See `MCMCConfig.maxWallClockSeconds`. */
    maxWallClockSeconds?: number;
    /** #174: SMIDE Forward memory budget, forwarded to each chain's `runMCMC`.
     *  See `MCMCConfig.forwardMemoryBudget`. */
    forwardMemoryBudget?: number;
    /** Resume offset (set internally by `resumeReplicaMCMC`; not normally
     *  set by callers).  When set, the loop starts at iter `resumeIter`,
     *  the swap RNG is fast-forwarded by `resumeSwapRngCallCount`, and
     *  per-chain accumulators are seeded with the snapshot's traces. */
    resumeIter?: Integer;
    resumeSwapRngCallCount?: number;
    resumeChainHistories?: History[];
    resumeAccumulatedTraces?: MCMCTrace[];
    resumeSwapStats?: ReplicaSwapStats[];
    /**
     * Optional additive log-target terms (priors).  Same semantics as
     * `MCMCConfig.terms`: forwarded to each chain's `runMCMC` so the
     * accept ratio at every move includes the prior.  The swap
     * criterion is unchanged — it tempers likelihood only (prior is
     * not tempered), matching the LaTeX `\jointpairmatrix` /
     * `\rootlengthprob` temperature convention.
     */
    terms?: import('./priors').LogTargetTerm[];
}

/** Self-contained snapshot of a replica-MC³ chain at a swap-block boundary. */
export interface ReplicaMCMCSnapshot {
    iter: number;
    /** chainHistories[c] as cigartrees, one per temperature. */
    chainHistoriesCigar: Record<string, unknown>[];
    /** Accumulated traces per chain — numeric fields and cigartree-encoded
     *  sampledHistories.  burnIn is applied at the end so we don't need to
     *  persist burnInRecords mid-run; it's recomputed from config.burnIn. */
    accumulatedTraces: {
        logLikelihood: number[];
        treeDistance: number[];
        alignmentDistance: number[];
        treeHeight: number[];
        totalTreeLength: number[];
        alignmentLength: number[];
        totalSeqLength: number[];
        maxSeqLength: number[];
        wallClockMs: number[];
        sampledHistoriesCigar: Record<string, unknown>[];
        acceptanceRates: Record<string, { accepted: number; proposed: number }>;
        errorCounts: Record<string, number>;
        wallClockByMoveType: Record<string, { sumMs: number; sumMsSq: number; count: number }>;
    }[];
    swapStats: ReplicaSwapStats[];
    swapRngCallCount: number;
    alphabet: Alphabet;
    timestampMs: number;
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
        totalSeqLength: [],
        maxSeqLength: [],
        acceptanceRates: new Map(),
        errorCounts: new Map(),
        wallClockByMoveType: new Map(),
        wallClockMs: [],
        sampledHistories: [],
        burnInRecords: 0,
        lengthCapRejections: 0,
        wallClockHit: false,
    };
}

function appendTrace(dst: MCMCTrace, src: MCMCTrace): void {
    dst.logLikelihood.push(...src.logLikelihood);
    dst.treeDistance.push(...src.treeDistance);
    dst.alignmentDistance.push(...src.alignmentDistance);
    dst.treeHeight.push(...src.treeHeight);
    dst.totalTreeLength.push(...src.totalTreeLength);
    dst.alignmentLength.push(...src.alignmentLength);
    dst.totalSeqLength.push(...src.totalSeqLength);
    dst.maxSeqLength.push(...src.maxSeqLength);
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
    for (const [moveType, w] of src.wallClockByMoveType) {
        const existing = dst.wallClockByMoveType.get(moveType) ?? { sumMs: 0, sumMsSq: 0, count: 0 };
        existing.sumMs += w.sumMs;
        existing.sumMsSq += w.sumMsSq;
        existing.count += w.count;
        dst.wallClockByMoveType.set(moveType, existing);
    }
    dst.lengthCapRejections += src.lengthCapRejections;
    dst.wallClockHit = dst.wallClockHit || src.wallClockHit;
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
        trace.totalSeqLength = [];
        trace.maxSeqLength = [];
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
    trace.totalSeqLength = trace.totalSeqLength.slice(burnSamples);
    trace.maxSeqLength = trace.maxSeqLength.slice(burnSamples);
    trace.wallClockMs = trace.wallClockMs.slice(burnSamples);
    trace.sampledHistories = trace.sampledHistories.slice(burnSamples);
}

/** Normalises the union-typed `temperatures` field to two parallel arrays. */
function resolveTemperatures(t: Real[] | { sub: Real[]; indel: Real[] }): { sub: Real[]; indel: Real[] } {
    if (Array.isArray(t)) {
        // Legacy form: same temperature applies to both sides.
        return { sub: [...t], indel: [...t] };
    }
    return { sub: [...t.sub], indel: [...t.indel] };
}

/**
 * @deprecated Prefer `runReplicaMCMCAsync` (ts/replica-mcmc-async.ts).
 * SBC harness migrated 2026-06-05; remaining callers are diagnostic /
 * exploratory scripts that haven't been migrated yet.
 */
export function runReplicaMCMC(
    initialHistory: History, config: ReplicaMCMCConfig,
): ReplicaMCMCResult {
    const { sub: Tsub, indel: Tind } = resolveTemperatures(config.temperatures);
    if (Tsub.length !== Tind.length) {
        throw new Error(`runReplicaMCMC: temperatures.sub and temperatures.indel must have equal length; got ${Tsub.length} vs ${Tind.length}`);
    }
    const N = Tsub.length;
    if (N < 1) {
        throw new Error('runReplicaMCMC: temperatures must be non-empty');
    }
    if (Tsub[0] !== 1 || Tind[0] !== 1) {
        throw new Error(
            `runReplicaMCMC: cold chain must have T_sub = T_indel = 1; got (${Tsub[0]}, ${Tind[0]})`,
        );
    }
    if (config.swapInterval <= 0) {
        throw new Error(`runReplicaMCMC: swapInterval must be positive; got ${config.swapInterval}`);
    }
    if (config.snapshotPath !== undefined) {
        if (!config.alphabet) {
            throw new Error('runReplicaMCMC: snapshotPath requires alphabet');
        }
        if (!config.snapshotInterval || config.snapshotInterval <= 0) {
            throw new Error('runReplicaMCMC: snapshotPath requires snapshotInterval > 0');
        }
    }

    const swapRngBase = seededRNG(config.seed + 0x99999);
    const swapRng = withCallCount(swapRngBase);
    if (config.resumeSwapRngCallCount && config.resumeSwapRngCallCount > 0) {
        for (let i = 0; i < config.resumeSwapRngCallCount; i++) swapRng();
    }
    const startTime = Date.now();

    const chainHistories: History[] = config.resumeChainHistories
        ? [...config.resumeChainHistories]
        : new Array(N).fill(initialHistory);
    const accumulatedTraces: MCMCTrace[] = config.resumeAccumulatedTraces
        ? config.resumeAccumulatedTraces.map(cloneTrace)
        : new Array(N).fill(null).map(() => makeEmptyTrace(5));
    const swapStats: ReplicaSwapStats[] = config.resumeSwapStats
        ? config.resumeSwapStats.map(s => ({ ...s }))
        : [];
    if (!config.resumeSwapStats) {
        for (let i = 0; i < N - 1; i++) swapStats.push({ i, accepted: 0, proposed: 0 });
    }

    // Untempered indel and sub likelihood components, used for the two-term
    // swap acceptance criterion (LaTeX §"Tempered MCMC and replica exchange").
    const untemperedComponents = makeTKFLogLikelihoodComponents({ ...config.params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 });

    let totalIterDone = config.resumeIter ?? 0;
    while (totalIterDone < config.numIterations) {
        const block = Math.min(config.swapInterval, config.numIterations - totalIterDone);

        // Run each chain for `block` iterations at its (T_sub, T_indel) pair.
        for (let c = 0; c < N; c++) {
            const chainParams: TKF92Params = {
                ...config.params,
                temperature: undefined,  // override any legacy field
                temperatureSub: Tsub[c],
                temperatureIndel: Tind[c],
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
                maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
                maxSeqLength: config.maxSeqLength,
                maxWallClockSeconds: config.maxWallClockSeconds,
                terms: config.terms,
                forwardMemoryBudget: config.forwardMemoryBudget,
            };
            const result = runMCMC(chainHistories[c], subConfig);
            chainHistories[c] = result.finalHistory;
            appendTrace(accumulatedTraces[c], result.trace);
        }

        totalIterDone += block;

        // Attempt adjacent swaps.  Skip if we've finished all iterations.
        if (totalIterDone < config.numIterations + block) {
            const fInd: Real[] = new Array(N);
            const fSub: Real[] = new Array(N);
            for (let c = 0; c < N; c++) {
                const { logIndel, logSub } = untemperedComponents(chainHistories[c]);
                fInd[c] = logIndel;
                fSub[c] = logSub;
            }
            for (let c = 0; c < N - 1; c++) {
                // Two-term swap criterion: separate cross-products for indel
                // and sub components (LaTeX §"Tempered MCMC and replica exchange").
                const logHR_ind = (1 / Tind[c] - 1 / Tind[c + 1]) * (fInd[c + 1] - fInd[c]);
                const logHR_sub = (1 / Tsub[c] - 1 / Tsub[c + 1]) * (fSub[c + 1] - fSub[c]);
                const logHR = logHR_ind + logHR_sub;
                swapStats[c].proposed += 1;
                if (Math.log(swapRng()) < logHR) {
                    [chainHistories[c], chainHistories[c + 1]] = [chainHistories[c + 1], chainHistories[c]];
                    [fInd[c], fInd[c + 1]] = [fInd[c + 1], fInd[c]];
                    [fSub[c], fSub[c + 1]] = [fSub[c + 1], fSub[c]];
                    swapStats[c].accepted += 1;
                }
            }
        }

        // Periodic snapshot for mid-run resume.
        if (config.snapshotPath && config.snapshotInterval
            && totalIterDone % config.snapshotInterval === 0
            && totalIterDone < config.numIterations) {
            writeReplicaSnapshot(
                config.snapshotPath, totalIterDone, chainHistories,
                accumulatedTraces, swapStats, swapRng.getCallCount(), config.alphabet!,
            );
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

function cloneTrace(t: MCMCTrace): MCMCTrace {
    return {
        logLikelihood: [...t.logLikelihood],
        treeDistance: [...t.treeDistance],
        alignmentDistance: [...t.alignmentDistance],
        treeHeight: [...t.treeHeight],
        totalTreeLength: [...t.totalTreeLength],
        alignmentLength: [...t.alignmentLength],
        totalSeqLength: [...t.totalSeqLength],
        maxSeqLength: [...t.maxSeqLength],
        acceptanceRates: new Map([...t.acceptanceRates].map(([k, v]) => [k, { ...v }])),
        errorCounts: new Map(t.errorCounts),
        wallClockByMoveType: new Map([...t.wallClockByMoveType].map(([k, v]) => [k, { ...v }])),
        wallClockMs: [...t.wallClockMs],
        sampledHistories: [...t.sampledHistories],
        burnInRecords: t.burnInRecords,
        lengthCapRejections: t.lengthCapRejections,
        wallClockHit: t.wallClockHit,
    };
}

function writeReplicaSnapshot(
    snapshotPath: string,
    iter: number,
    chainHistories: History[],
    accumulatedTraces: MCMCTrace[],
    swapStats: ReplicaSwapStats[],
    swapRngCallCount: number,
    alphabet: Alphabet,
): void {
    const snapshot: ReplicaMCMCSnapshot = {
        iter,
        chainHistoriesCigar: chainHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
        accumulatedTraces: accumulatedTraces.map(t => ({
            logLikelihood: t.logLikelihood,
            treeDistance: t.treeDistance,
            alignmentDistance: t.alignmentDistance,
            treeHeight: t.treeHeight,
            totalTreeLength: t.totalTreeLength,
            alignmentLength: t.alignmentLength,
            totalSeqLength: t.totalSeqLength,
            maxSeqLength: t.maxSeqLength,
            wallClockMs: t.wallClockMs,
            sampledHistoriesCigar: t.sampledHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
            acceptanceRates: Object.fromEntries(t.acceptanceRates),
            errorCounts: Object.fromEntries(t.errorCounts),
            wallClockByMoveType: Object.fromEntries(t.wallClockByMoveType),
        })),
        swapStats: swapStats.map(s => ({ ...s })),
        swapRngCallCount,
        alphabet: [...alphabet],
        timestampMs: Date.now(),
    };
    fs.writeFileSync(snapshotPath, JSON.stringify(snapshot));
}

/**
 * Resume a replica-MC³ chain from a snapshot written by `runReplicaMCMC`.
 *
 * The resumed chain restores all N chain states, accumulated traces (including
 * per-chain sampledHistories), swap statistics, and swap-RNG call count, then
 * continues iterating from `snapshot.iter` to `config.numIterations`.  Per-block
 * inner-chain RNG seeds are deterministic in `(seed, c, totalIterDone)`, so no
 * per-chain RNG state needs to be persisted.
 *
 * @deprecated Prefer `resumeReplicaMCMCAsync` (ts/replica-mcmc-async.ts).
 */
export function resumeReplicaMCMC(
    snapshotPath: string,
    config: ReplicaMCMCConfig,
): ReplicaMCMCResult {
    const raw = fs.readFileSync(snapshotPath, 'utf-8');
    const snap: ReplicaMCMCSnapshot = JSON.parse(raw);
    const alphabet = config.alphabet ?? snap.alphabet;
    if (!alphabet) {
        throw new Error('resumeReplicaMCMC: alphabet not provided and not present in snapshot');
    }
    const chainHistories = snap.chainHistoriesCigar.map(
        c => cigarTreeToHistory(c as Record<string, any>, alphabet));
    const accumulatedTraces: MCMCTrace[] = snap.accumulatedTraces.map(s => ({
        logLikelihood: [...s.logLikelihood],
        treeDistance: [...s.treeDistance],
        alignmentDistance: [...s.alignmentDistance],
        treeHeight: [...s.treeHeight],
        totalTreeLength: [...s.totalTreeLength],
        alignmentLength: [...s.alignmentLength],
        totalSeqLength: [...(s.totalSeqLength ?? [])],
        maxSeqLength: [...(s.maxSeqLength ?? [])],
        acceptanceRates: new Map(Object.entries(s.acceptanceRates).map(([k, v]) => [k, { ...v }])),
        errorCounts: new Map(Object.entries(s.errorCounts)),
        wallClockByMoveType: new Map(Object.entries(s.wallClockByMoveType ?? {}).map(([k, v]) => [k, { ...v }])),
        wallClockMs: [...s.wallClockMs],
        sampledHistories: s.sampledHistoriesCigar.map(
            c => cigarTreeToHistory(c as Record<string, any>, alphabet)),
        burnInRecords: 0,  // re-applied at end via config.burnIn
        lengthCapRejections: 0,
        wallClockHit: false,  // not persisted in snapshot; resets on resume
    }));
    return runReplicaMCMC(chainHistories[0], {
        ...config,
        alphabet,
        resumeIter: snap.iter,
        resumeSwapRngCallCount: snap.swapRngCallCount,
        resumeChainHistories: chainHistories,
        resumeAccumulatedTraces: accumulatedTraces,
        resumeSwapStats: snap.swapStats,
    });
}
