/**
 * Async replica-tempered MCMC ("MC³"; parallel tempering) — Phase 4
 * stage 5j.  Mirrors `runReplicaMCMC` (replica-mcmc.ts) but each
 * per-chain block uses `runMCMCAsync` so WGSL/GPU dispatches land
 * between iterations.
 *
 * Differences from sync runReplicaMCMC, by design:
 *   - The accumulated per-chain "trace" is the streamlined
 *     `AsyncMCMCResult` shape (logLikelihoodThinned, sampledHistories,
 *     logPriorThinned, acceptanceCounts, length-cap & wall-clock
 *     fields).  Distance fields (treeDistance, alignmentDistance,
 *     ...) are NOT computed in the async path — they live in the
 *     sync `MCMCTrace` because `referenceHistory` plumbing is sync-
 *     only.  When you need those, run the sync orchestrator.
 *   - Move kernels are the seven that `runMCMCAsync` supports
 *     (AS/PGA/PG/NNIAlign/NNI/TS/BS).  NNI/NNIA, prior terms, length
 *     caps, snapshot/resume etc. are all forwarded.
 */
import * as fs from 'fs';
import { Integer, Real } from './mathutil';
import { History } from './history';
import { TKF92Params } from './tkf';
import { makeTKFLogLikelihoodComponents } from './mcmc';
import {
    runMCMCAsync, AsyncMCMCConfig, AsyncMCMCResult,
} from './mcmc-runner-async';
import { seededRNG, withCallCount } from './rng';
import { Alphabet } from './sequence';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';

export interface ReplicaMCMCAsyncConfig {
    seed: number;
    numIter: Integer;
    params: TKF92Params;
    moveWeights: AsyncMCMCConfig['moveWeights'];
    asExpansionProb: number;
    bandWidth: Integer;
    thinning?: Integer;
    burnIn?: Integer;
    logScaleBound?: number;
    priorTerms?: AsyncMCMCConfig['priorTerms'];
    maxInternalSeqLenRatio?: number;
    maxSeqLength?: number;
    maxWallClockSeconds?: number;
    /** #174: SMIDE Forward memory budget, forwarded to each chain. See
     *  `AsyncMCMCConfig.forwardMemoryBudget`. */
    forwardMemoryBudget?: number;
    /** Force the SMIDE Forward onto the CPU for every rung (swarm workloads).
     *  Forwarded to each rung's `runMCMCAsync`.  See
     *  `AsyncMCMCConfig.forceCpuForward`. */
    forceCpuForward?: boolean;
    proposeEnvCoords?: AsyncMCMCConfig['proposeEnvCoords'];
    logEnvCoordsProposalProb?: AsyncMCMCConfig['logEnvCoordsProposalProb'];
    /** Temperature ladder.  Same union form as sync ReplicaMCMCConfig:
     *  either a single `Real[]` (legacy: same T for sub + indel) or
     *  `{ sub, indel }` separable form.  Both arrays start with 1. */
    temperatures: Real[] | { sub: Real[]; indel: Real[] };
    /** Iterations between swap attempts.  Should divide `numIter`. */
    swapInterval: Integer;
    /** Periodic snapshot path (cigartree-encoded per-chain state). */
    snapshotPath?: string;
    snapshotInterval?: Integer;
    alphabet?: Alphabet;
    /** Resume offsets (set internally by `resumeReplicaMCMCAsync`). */
    resumeIter?: Integer;
    resumeSwapRngCallCount?: number;
    resumeChainHistories?: History[];
    resumeAccumulatedResults?: AccumulatedAsyncResult[];
    resumeSwapStats?: ReplicaSwapStats[];
}

/** Per-chain accumulator across swap-block boundaries.  Each chain has
 *  one of these; trace fields are pushed at the end of every block. */
export interface AccumulatedAsyncResult {
    acceptanceCounts: AsyncMCMCResult['acceptanceCounts'];
    logHRs: Real[];
    logLikelihoods: Real[];
    logPriors: Real[];
    sampledHistories: History[];
    logLikelihoodThinned: Real[];
    logPriorThinned: Real[];
    lengthCapRejections: Integer;
    wallClockHit: boolean;
}

export interface ReplicaSwapStats {
    /** Index of the lower (colder) chain in the swap pair. */
    i: number;
    accepted: number;
    proposed: number;
}

export interface ReplicaMCMCAsyncResult {
    /** Trace from the T=1 chain. */
    coldResult: AccumulatedAsyncResult;
    /** All N chains' accumulated traces. */
    allResults: AccumulatedAsyncResult[];
    /** Final history per chain. */
    finalHistories: History[];
    config: ReplicaMCMCAsyncConfig;
    elapsedMs: Real;
    /** Swap acceptance counts per adjacent pair. */
    swapStats: ReplicaSwapStats[];
}

interface ReplicaMCMCAsyncSnapshot {
    iter: number;
    chainHistoriesCigar: Record<string, unknown>[];
    accumulatedResults: {
        acceptanceCounts: AsyncMCMCResult['acceptanceCounts'];
        logHRs: Real[];
        logLikelihoods: Real[];
        logPriors: Real[];
        sampledHistoriesCigar: Record<string, unknown>[];
        logLikelihoodThinned: Real[];
        logPriorThinned: Real[];
        lengthCapRejections: Integer;
        wallClockHit: boolean;
    }[];
    swapStats: ReplicaSwapStats[];
    swapRngCallCount: number;
    alphabet: Alphabet;
    timestampMs: number;
}

function makeEmptyAccumulated(): AccumulatedAsyncResult {
    return {
        acceptanceCounts: {
            alignSubtree: { accepted: 0, proposed: 0 },
            pruneGraftAlign: { accepted: 0, proposed: 0 },
            pruneGraft: { accepted: 0, proposed: 0 },
            nniAlign: { accepted: 0, proposed: 0 },
            nni: { accepted: 0, proposed: 0 },
            treeScale: { accepted: 0, proposed: 0 },
            branchSlide: { accepted: 0, proposed: 0 },
        },
        logHRs: [],
        logLikelihoods: [],
        logPriors: [],
        sampledHistories: [],
        logLikelihoodThinned: [],
        logPriorThinned: [],
        lengthCapRejections: 0,
        wallClockHit: false,
    };
}

function appendAcceptance(
    dst: AsyncMCMCResult['acceptanceCounts'],
    src: AsyncMCMCResult['acceptanceCounts'],
): void {
    for (const k of Object.keys(dst) as Array<keyof typeof dst>) {
        dst[k].accepted += src[k].accepted;
        dst[k].proposed += src[k].proposed;
    }
}

function appendResult(dst: AccumulatedAsyncResult, src: AsyncMCMCResult): void {
    appendAcceptance(dst.acceptanceCounts, src.acceptanceCounts);
    dst.logHRs.push(...src.logHRs);
    dst.logLikelihoods.push(...src.logLikelihoods);
    dst.logPriors.push(...src.logPriors);
    dst.sampledHistories.push(...src.sampledHistories);
    dst.logLikelihoodThinned.push(...src.logLikelihoodThinned);
    dst.logPriorThinned.push(...src.logPriorThinned);
    dst.lengthCapRejections += src.lengthCapRejections;
    dst.wallClockHit = dst.wallClockHit || src.wallClockHit;
}

function resolveTemperatures(t: Real[] | { sub: Real[]; indel: Real[] }): { sub: Real[]; indel: Real[] } {
    if (Array.isArray(t)) return { sub: [...t], indel: [...t] };
    return { sub: [...t.sub], indel: [...t.indel] };
}

function writeReplicaSnapshotAsync(
    snapshotPath: string,
    iter: number,
    chainHistories: History[],
    accumulated: AccumulatedAsyncResult[],
    swapStats: ReplicaSwapStats[],
    swapRngCallCount: number,
    alphabet: Alphabet,
): void {
    const snapshot: ReplicaMCMCAsyncSnapshot = {
        iter,
        chainHistoriesCigar: chainHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
        accumulatedResults: accumulated.map(a => ({
            acceptanceCounts: a.acceptanceCounts,
            logHRs: a.logHRs,
            logLikelihoods: a.logLikelihoods,
            logPriors: a.logPriors,
            sampledHistoriesCigar: a.sampledHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
            logLikelihoodThinned: a.logLikelihoodThinned,
            logPriorThinned: a.logPriorThinned,
            lengthCapRejections: a.lengthCapRejections,
            wallClockHit: a.wallClockHit,
        })),
        swapStats: swapStats.map(s => ({ ...s })),
        swapRngCallCount,
        alphabet: [...alphabet],
        timestampMs: Date.now(),
    };
    fs.writeFileSync(snapshotPath, JSON.stringify(snapshot));
}

export async function runReplicaMCMCAsync(
    initialHistory: History,
    config: ReplicaMCMCAsyncConfig,
): Promise<ReplicaMCMCAsyncResult> {
    const { sub: Tsub, indel: Tind } = resolveTemperatures(config.temperatures);
    if (Tsub.length !== Tind.length) {
        throw new Error(`runReplicaMCMCAsync: temperatures.sub and .indel must have equal length`);
    }
    const N = Tsub.length;
    if (N < 1) throw new Error('runReplicaMCMCAsync: temperatures must be non-empty');
    if (Tsub[0] !== 1 || Tind[0] !== 1) {
        throw new Error(`runReplicaMCMCAsync: cold chain must have T_sub = T_indel = 1`);
    }
    if (config.swapInterval <= 0) {
        throw new Error(`runReplicaMCMCAsync: swapInterval must be positive`);
    }
    if (config.snapshotPath !== undefined) {
        if (!config.alphabet) {
            throw new Error('runReplicaMCMCAsync: snapshotPath requires alphabet');
        }
        if (!config.snapshotInterval || config.snapshotInterval <= 0) {
            throw new Error('runReplicaMCMCAsync: snapshotPath requires snapshotInterval > 0');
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
    const accumulated: AccumulatedAsyncResult[] = config.resumeAccumulatedResults
        ? config.resumeAccumulatedResults.map(a => ({
            ...a,
            logHRs: [...a.logHRs],
            logLikelihoods: [...a.logLikelihoods],
            logPriors: [...a.logPriors],
            sampledHistories: [...a.sampledHistories],
            logLikelihoodThinned: [...a.logLikelihoodThinned],
            logPriorThinned: [...a.logPriorThinned],
            acceptanceCounts: { ...a.acceptanceCounts },
        }))
        : new Array(N).fill(null).map(() => makeEmptyAccumulated());
    const swapStats: ReplicaSwapStats[] = config.resumeSwapStats
        ? config.resumeSwapStats.map(s => ({ ...s }))
        : [];
    if (!config.resumeSwapStats) {
        for (let i = 0; i < N - 1; i++) swapStats.push({ i, accepted: 0, proposed: 0 });
    }

    // Untempered indel + sub likelihood components for the two-term swap
    // acceptance criterion (LaTeX §"Tempered MCMC and replica exchange").
    const untemperedComponents = makeTKFLogLikelihoodComponents({
        ...config.params, temperature: 1, temperatureSub: 1, temperatureIndel: 1,
    });

    let totalIterDone = config.resumeIter ?? 0;
    while (totalIterDone < config.numIter) {
        const block = Math.min(config.swapInterval, config.numIter - totalIterDone);

        // Run each chain `block` iters at its (T_sub, T_indel) pair.
        for (let c = 0; c < N; c++) {
            const chainParams: TKF92Params = {
                ...config.params,
                temperature: undefined,
                temperatureSub: Tsub[c],
                temperatureIndel: Tind[c],
            };
            const subConfig: AsyncMCMCConfig = {
                seed: config.seed + c * 1_000_003 + totalIterDone * 31,
                numIter: block,
                params: chainParams,
                moveWeights: config.moveWeights,
                asExpansionProb: config.asExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                burnIn: 0,  // burn-in applied at the end across accumulated trace
                logScaleBound: config.logScaleBound,
                priorTerms: config.priorTerms,
                maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
                maxSeqLength: config.maxSeqLength,
                maxWallClockSeconds: config.maxWallClockSeconds,
                proposeEnvCoords: config.proposeEnvCoords,
                logEnvCoordsProposalProb: config.logEnvCoordsProposalProb,
                forwardMemoryBudget: config.forwardMemoryBudget,
                forceCpuForward: config.forceCpuForward,
            };
            const blockResult = await runMCMCAsync(chainHistories[c], subConfig);
            chainHistories[c] = blockResult.finalHistory;
            appendResult(accumulated[c], blockResult);
        }

        totalIterDone += block;

        // Swap attempts (skip if final block).
        if (totalIterDone < config.numIter + block) {
            const fInd: Real[] = new Array(N);
            const fSub: Real[] = new Array(N);
            for (let c = 0; c < N; c++) {
                const { logIndel, logSub } = untemperedComponents(chainHistories[c]);
                fInd[c] = logIndel;
                fSub[c] = logSub;
            }
            for (let c = 0; c < N - 1; c++) {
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

        // Periodic snapshot.
        if (config.snapshotPath && config.snapshotInterval
            && totalIterDone % config.snapshotInterval === 0
            && totalIterDone < config.numIter) {
            writeReplicaSnapshotAsync(
                config.snapshotPath, totalIterDone, chainHistories,
                accumulated, swapStats, swapRng.getCallCount(), config.alphabet!,
            );
        }
    }

    // Apply burn-in (iter-based) to accumulated traces.
    if (config.burnIn && config.burnIn > 0) {
        const thinning = config.thinning ?? 1;
        const burnSamples = Math.floor(config.burnIn / thinning);
        for (const a of accumulated) {
            if (burnSamples >= a.logLikelihoodThinned.length) {
                a.sampledHistories = [];
                a.logLikelihoodThinned = [];
                a.logPriorThinned = [];
            } else {
                a.sampledHistories = a.sampledHistories.slice(burnSamples);
                a.logLikelihoodThinned = a.logLikelihoodThinned.slice(burnSamples);
                a.logPriorThinned = a.logPriorThinned.slice(burnSamples);
            }
        }
    }

    return {
        coldResult: accumulated[0],
        allResults: accumulated,
        finalHistories: chainHistories,
        config,
        elapsedMs: Date.now() - startTime,
        swapStats,
    };
}

/** Resume a replica-MC³ chain from a snapshot. */
export async function resumeReplicaMCMCAsync(
    snapshotPath: string,
    config: ReplicaMCMCAsyncConfig,
): Promise<ReplicaMCMCAsyncResult> {
    const raw = fs.readFileSync(snapshotPath, 'utf-8');
    const snap: ReplicaMCMCAsyncSnapshot = JSON.parse(raw);
    const alphabet = config.alphabet ?? snap.alphabet;
    if (!alphabet) {
        throw new Error('resumeReplicaMCMCAsync: alphabet not provided and not present in snapshot');
    }
    const chainHistories = snap.chainHistoriesCigar.map(
        c => cigarTreeToHistory(c as Record<string, any>, alphabet));
    const accumulated: AccumulatedAsyncResult[] = snap.accumulatedResults.map(s => ({
        acceptanceCounts: s.acceptanceCounts,
        logHRs: [...s.logHRs],
        logLikelihoods: [...s.logLikelihoods],
        logPriors: [...s.logPriors],
        sampledHistories: s.sampledHistoriesCigar.map(
            c => cigarTreeToHistory(c as Record<string, any>, alphabet)),
        logLikelihoodThinned: [...s.logLikelihoodThinned],
        logPriorThinned: [...s.logPriorThinned],
        lengthCapRejections: s.lengthCapRejections,
        wallClockHit: false,
    }));
    return runReplicaMCMCAsync(chainHistories[0], {
        ...config,
        alphabet,
        resumeIter: snap.iter,
        resumeSwapRngCallCount: snap.swapRngCallCount,
        resumeChainHistories: chainHistories,
        resumeAccumulatedResults: accumulated,
        resumeSwapStats: snap.swapStats,
    });
}
