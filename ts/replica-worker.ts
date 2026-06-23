/**
 * Persistent rung worker for the parallel replica ladder (#21, model (b)).
 *
 * One worker = one chain "particle".  It OWNS its `History` state across the
 * whole run (the state never leaves the worker), which is what makes the
 * parallel ladder bit-identical to the serial one: a cigar round-trip permutes
 * node IDs on topology-changing moves, so re-transporting state every block
 * (model (a)) would diverge.  Here the only thing that changes between blocks is
 * the worker's POSITION LABEL — supplied per block by the main thread — which
 * sets the temperature and the positional RNG seed.  A swap on the main thread
 * is just a relabeling; no state crosses the wire.
 *
 * Loaded by `replica-worker-boot.mjs` (which registers the tsx loader so this
 * `.ts` module resolves inside the worker thread).  See
 * `ts/replica-worker-pool.ts` for the main-thread side and
 * `doc/plans/replica-ladder-parallelization.md` for the design.
 *
 * Protocol (main -> worker): { cmd:'block', seq, label, totalIterDone, block }
 *   | { cmd:'getState', seq } | { cmd:'shutdown' }.
 * Replies (worker -> main): { type:'ready', workerId }
 *   | { type:'block', seq, workerId, label, result, untempered }
 *   | { type:'state', seq, workerId, historyCigar }
 *   | { type:'error', seq, workerId, message, stack }.
 *
 * The worker always forces CPU forward (N rungs share cores; one GPU can't
 * serve them all — see the force-CPU flag in `mcmc-runner.ts`).
 */
import { parentPort, workerData } from 'worker_threads';
import { History } from './history';
import { Alphabet } from './sequence';
import { TKF92Params } from './tkf';
import { Real } from './mathutil';
import { runMCMC, MCMCConfig, MCMCResult } from './mcmc-runner';
import { makeTKFLogLikelihoodComponents } from './mcmc';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { TKF92ParamsSpec, deserializeTKF92Params } from './tkf-params-codec';

/** The JSON-safe subset of MCMCConfig the worker needs to run a block.
 *  Function-valued fields (priorTerms, proposeEnvCoords) are intentionally
 *  absent — they cannot cross the boundary and are rejected by the pool. */
export interface ReplicaWorkerBlockConfig {
    paramsSpec: TKF92ParamsSpec;
    moveWeights: MCMCConfig['moveWeights'];
    subtreeExpansionProb: number;
    bandWidth: number;
    thinning?: number;
    logScaleBound?: number;
    maxInternalSeqLenRatio?: number;
    maxSeqLength?: number;
    maxWallClockSeconds?: number;
    forwardMemoryBudget?: number;
    // Prune-regraft / slide / slice tunables (all scalar ⇒ cloneable across the
    // worker boundary), so a parallel ladder uses the SAME attachment policy etc.
    // as serial — bit-identical.  Mirrors `buildRungSubConfig`.
    reattachAttach?: MCMCConfig['reattachAttach'];
    reattachAttachBeta?: MCMCConfig['reattachAttachBeta'];
    reattachRealign?: MCMCConfig['reattachRealign'];
    pendantTries?: MCMCConfig['pendantTries'];
    pendantRate?: MCMCConfig['pendantRate'];
    slideReach?: MCMCConfig['slideReach'];
    slideDecay?: MCMCConfig['slideDecay'];
    sliceWidth?: MCMCConfig['sliceWidth'];
    sliceSteps?: MCMCConfig['sliceSteps'];
}

export interface ReplicaWorkerData {
    workerId: number;
    alphabet: string[];
    initialHistoryCigar: Record<string, unknown>;
    baseSeed: number;
    Tsub: number[];
    Tind: number[];
    blockConfig: ReplicaWorkerBlockConfig;
}

/** MCMCResult with the History objects cigar-encoded for transport. */
export interface SerializedBlockResult {
    acceptanceCounts: MCMCResult['acceptanceCounts'];
    logHRs: Real[];
    logLikelihoods: Real[];
    logPriors: Real[];
    logLikelihoodThinned: Real[];
    logPriorThinned: Real[];
    sampledHistoriesCigar: Record<string, unknown>[];
    lengthCapRejections: number;
    wallClockHit: boolean;
}

export type ReplicaWorkerMsg =
    | { cmd: 'block'; seq: number; label: number; totalIterDone: number; block: number }
    | { cmd: 'getState'; seq: number }
    | { cmd: 'shutdown' };

export type ReplicaWorkerReply =
    | { type: 'ready'; workerId: number }
    | {
        type: 'block'; seq: number; workerId: number; label: number;
        result: SerializedBlockResult; untempered: { logIndel: Real; logSub: Real };
    }
    | { type: 'state'; seq: number; workerId: number; historyCigar: Record<string, unknown> }
    | { type: 'error'; seq: number; workerId: number; message: string; stack?: string };

if (!parentPort) {
    throw new Error('replica-worker: must be run as a worker_threads worker (no parentPort)');
}
const port = parentPort;
const data = workerData as ReplicaWorkerData;

const alphabet: Alphabet = data.alphabet as Alphabet;
// Decode the initial state ONCE.  All subsequent evolution happens in-worker;
// node IDs never get re-permuted by a cigar round-trip (the model-(b) invariant).
let myState: History = cigarTreeToHistory(data.initialHistoryCigar as Record<string, any>, alphabet);
// Base (untempered) params, rebuilt from the spec.  Per-block temperatures are
// applied on top from the worker's current label.
const baseParams: TKF92Params = deserializeTKF92Params(data.blockConfig.paramsSpec);
// Untempered indel + sub likelihood components for the main-thread swap test
// (LaTeX §"Tempered MCMC and replica exchange") — computed in-worker since the
// state lives here.
const untemperedComponents = makeTKFLogLikelihoodComponents({
    ...baseParams, temperature: 1, temperatureSub: 1, temperatureIndel: 1,
});

function buildSubConfig(label: number, totalIterDone: number, block: number): MCMCConfig {
    const bc = data.blockConfig;
    const params: TKF92Params = {
        ...baseParams,
        temperature: undefined,
        temperatureSub: data.Tsub[label],
        temperatureIndel: data.Tind[label],
    };
    return {
        // POSITIONAL seed — identical to the serial path's
        // `config.seed + c*1_000_003 + totalIterDone*31`.
        seed: data.baseSeed + label * 1_000_003 + totalIterDone * 31,
        numIterations: block,
        params,
        moveWeights: bc.moveWeights,
        subtreeExpansionProb: bc.subtreeExpansionProb,
        bandWidth: bc.bandWidth,
        thinning: bc.thinning,
        burnIn: 0,
        logScaleBound: bc.logScaleBound,
        maxInternalSeqLenRatio: bc.maxInternalSeqLenRatio,
        maxSeqLength: bc.maxSeqLength,
        maxWallClockSeconds: bc.maxWallClockSeconds,
        forwardMemoryBudget: bc.forwardMemoryBudget,
        gpuPolicy: 'neither',  // N rungs share cores; never the GPU
        reattachAttach: bc.reattachAttach,
        reattachAttachBeta: bc.reattachAttachBeta,
        reattachRealign: bc.reattachRealign,
        pendantTries: bc.pendantTries,
        pendantRate: bc.pendantRate,
        slideReach: bc.slideReach,
        slideDecay: bc.slideDecay,
        sliceWidth: bc.sliceWidth,
        sliceSteps: bc.sliceSteps,
    };
}

function serializeResult(r: MCMCResult): SerializedBlockResult {
    return {
        acceptanceCounts: r.acceptanceCounts,
        logHRs: r.logHRs,
        logLikelihoods: r.logLikelihoods,
        logPriors: r.logPriors,
        logLikelihoodThinned: r.logLikelihoodThinned,
        logPriorThinned: r.logPriorThinned,
        sampledHistoriesCigar: r.sampledHistories.map(h => historyToCigarTree(h, undefined, alphabet)),
        lengthCapRejections: r.lengthCapRejections,
        wallClockHit: r.wallClockHit,
    };
}

port.on('message', async (msg: ReplicaWorkerMsg) => {
    try {
        if (msg.cmd === 'block') {
            const result = await runMCMC(myState, buildSubConfig(msg.label, msg.totalIterDone, msg.block));
            myState = result.finalHistory;
            const untempered = untemperedComponents(myState);
            const reply: ReplicaWorkerReply = {
                type: 'block', seq: msg.seq, workerId: data.workerId, label: msg.label,
                result: serializeResult(result), untempered,
            };
            port.postMessage(reply);
        } else if (msg.cmd === 'getState') {
            const reply: ReplicaWorkerReply = {
                type: 'state', seq: msg.seq, workerId: data.workerId,
                historyCigar: historyToCigarTree(myState, undefined, alphabet),
            };
            port.postMessage(reply);
        } else if (msg.cmd === 'shutdown') {
            port.close();
        }
    } catch (e) {
        const err = e instanceof Error ? e : new Error(String(e));
        const reply: ReplicaWorkerReply = {
            type: 'error', seq: (msg as { seq?: number }).seq ?? -1,
            workerId: data.workerId, message: err.message, stack: err.stack,
        };
        port.postMessage(reply);
    }
});

// Announce readiness so the pool can await all workers before the first block.
const ready: ReplicaWorkerReply = { type: 'ready', workerId: data.workerId };
port.postMessage(ready);
