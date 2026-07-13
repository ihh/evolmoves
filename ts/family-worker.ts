/**
 * F2.8 parallel `FamilyWorkerPool` — the per-family MCMC worker.
 *
 * One worker processes a QUEUE of independent family chains (a work-stealing
 * pool, unlike the replica ladder's one-worker-per-rung ownership model).  Each
 * `runFamily` message carries EVERYTHING that family's chain needs — its initial
 * history (cigar-encoded), its resume `extra`, and its OWN deterministic seed
 * (derived on the main thread from the base seed + family index, NOT from
 * scheduling order) — so a family's trajectory is a pure function of its seed +
 * config and is BYTE-IDENTICAL to the serial path regardless of which worker
 * runs it or when (the F2.8 reproducibility-firewall invariant).
 *
 * Firewall-clean: the worker reads NO wall-clock / env / `Math.random` into the
 * kernel moves.  The only clock is the boundary wall-clock cap (a fresh
 * per-family `wallClockShouldStop`, the same `?? 1800` default the serial path's
 * caller supplies) — the kernel owns no clock, exactly as `replica-worker.ts`.
 *
 * Loaded by `family-worker-boot.mjs` (registers the tsx loader so this `.ts`
 * module resolves inside the worker thread).  Main-thread side:
 * `ts/family-worker-pool.ts`.
 *
 * Protocol (main -> worker): { cmd:'runFamily', seq, familyIndex, historyCigar,
 *   extraSnap, seed } | { cmd:'shutdown' }.
 * Replies (worker -> main): { type:'ready', workerId }
 *   | { type:'family', seq, workerId, familyIndex, result }
 *   | { type:'error', seq, workerId, message, stack }.
 */
import { parentPort, workerData } from 'worker_threads';
import { History } from './history';
import { Alphabet } from './sequence';
import { TKF92Params } from './tkf';
import { TKF92ParamsSpec, deserializeTKF92Params } from './tkf-params-codec';
import { runMCMC, MCMCConfig, MCMCResult } from './mcmc-runner';
import { wallClockShouldStop } from './run-controls';
import {
    StateSlot, LogTargetTerm, serializeExtra, deserializeExtra,
} from './priors';
import { buildTerm, LogTargetTermSpec } from './term-codec';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { FamilyScalarConfig } from './family-pool-config';

export interface FamilyWorkerData {
    workerId: number;
    alphabet: string[];
    paramsSpec: TKF92ParamsSpec;
    /** Plain-data specs for parameter-sampling prior terms (rebuilt via
     *  {@link buildTerm}).  Absent ⇒ base TKF92 (no prior terms). */
    termSpecs?: LogTargetTermSpec[];
    /** The structured-clone-safe scalar/object config subset. */
    scalarConfig: FamilyScalarConfig;
    /** Fresh per-family wall-clock cap (seconds); the kernel owns no clock. */
    maxWallClockSeconds?: number;
}

/** MCMCResult with the History-valued fields cigar-encoded and `extra`
 *  serialized for transport; all other fields (numbers, arrays, plain objects,
 *  Maps) cross the boundary directly via structured clone. */
export interface SerializedFamilyResult {
    familyIndex: number;
    finalHistoryCigar: Record<string, unknown>;
    finalExtra: Record<string, { kind: string; value: unknown }>;
    sampledHistoriesCigar: Record<string, unknown>[];
    /** Everything else of MCMCResult, minus the History-valued + extra fields and
     *  minus `trace.sampledHistories` (reattached on decode from the shared
     *  decoded array).  Structured-clone-safe. */
    rest: Record<string, unknown>;
}

export type FamilyWorkerMsg =
    | {
        cmd: 'runFamily'; seq: number; familyIndex: number;
        historyCigar: Record<string, unknown>;
        extraSnap: Record<string, { kind: string; value: unknown }> | null;
        seed: number;
    }
    | { cmd: 'shutdown' };

export type FamilyWorkerReply =
    | { type: 'ready'; workerId: number }
    | { type: 'family'; seq: number; workerId: number; familyIndex: number; result: SerializedFamilyResult }
    | { type: 'error'; seq: number; workerId: number; message: string; stack?: string };

if (!parentPort) {
    throw new Error('family-worker: must be run as a worker_threads worker (no parentPort)');
}
const port = parentPort;
const data = workerData as FamilyWorkerData;

const alphabet: Alphabet = data.alphabet as Alphabet;
const baseParams: TKF92Params = deserializeTKF92Params(data.paramsSpec);
// Each worker holds its OWN term instances — functionally identical to the serial
// path's shared terms (same factory + opts + initial adaptive state), the
// established replica-worker Phase-1 argument.
const priorTerms: LogTargetTerm[] =
    (data.termSpecs ?? []).map((s) => buildTerm(s, { base: baseParams }));

function buildFamilyConfig(
    historyCigar: Record<string, unknown>,
    extraSnap: Record<string, { kind: string; value: unknown }> | null,
    seed: number,
): { history: History; config: MCMCConfig } {
    const history = cigarTreeToHistory(historyCigar as Record<string, any>, alphabet);
    const resumeExtra: Map<string, StateSlot> | undefined =
        extraSnap ? deserializeExtra(extraSnap) : undefined;
    const config: MCMCConfig = {
        // The transported scalar/object config subset (numIterations, moveWeights,
        // bandWidth, thinning, caps, reattach/slide/bmtr tunables, gpuPolicy, …).
        ...(data.scalarConfig as Partial<MCMCConfig>),
        params: baseParams,
        priorTerms: priorTerms.length > 0 ? priorTerms : undefined,
        seed,
        resumeExtra,
        alphabet,
        // Fresh per-family boundary wall-clock cap (the kernel owns no clock; the
        // main thread's serial path caps the same way).  Global run cap is the
        // pool caller's own elapsed check.
        shouldStop: wallClockShouldStop(data.maxWallClockSeconds ?? Infinity),  // no default wall cap (Ian 2026-07-12)
        // Force CPU in every worker (exactly as the replica ladder's rung worker):
        // N families share cores and one GPU cannot serve them all — AND the native
        // WebGPU/Dawn addon fatally faults when workers spawn while it is loaded on
        // the main thread.  This makes the pool DETERMINISTIC (f64 CPU) and its
        // byte-identical claim is against the CPU serial path (`gpuPolicy:'neither'`).
        gpuPolicy: 'neither',
    } as MCMCConfig;
    return { history, config };
}

function serializeResult(familyIndex: number, r: MCMCResult): SerializedFamilyResult {
    // Strip the History-valued + extra fields out of `rest`; everything else
    // (numbers, number[], plain acceptanceCounts, Maps, tierUsage, …) is
    // structured-clone-safe and rides along untouched.
    const {
        finalHistory: _fh, finalExtra: _fe, sampledHistories: _sh, trace,
        ...restRaw
    } = r;
    // `trace` duplicates sampledHistories (History[]); transport its other fields
    // and reattach the decoded histories on the main thread.
    const { sampledHistories: _tsh, ...traceRest } = trace;
    const rest: Record<string, unknown> = { ...restRaw, trace: traceRest };
    return {
        familyIndex,
        finalHistoryCigar: historyToCigarTree(r.finalHistory, undefined, alphabet),
        finalExtra: serializeExtra(r.finalExtra),
        sampledHistoriesCigar: r.sampledHistories.map((h) => historyToCigarTree(h, undefined, alphabet)),
        rest,
    };
}

port.on('message', async (msg: FamilyWorkerMsg) => {
    if (msg.cmd === 'shutdown') { port.close(); return; }
    try {
        const { history, config } = buildFamilyConfig(msg.historyCigar, msg.extraSnap, msg.seed);
        const result = await runMCMC(history, config);
        const reply: FamilyWorkerReply = {
            type: 'family', seq: msg.seq, workerId: data.workerId, familyIndex: msg.familyIndex,
            result: serializeResult(msg.familyIndex, result),
        };
        port.postMessage(reply);
    } catch (e) {
        const err = e instanceof Error ? e : new Error(String(e));
        const reply: FamilyWorkerReply = {
            type: 'error', seq: msg.seq, workerId: data.workerId,
            message: err.message, stack: err.stack,
        };
        port.postMessage(reply);
    }
});

// Announce readiness so the pool can await all workers before dispatching.
const ready: FamilyWorkerReply = { type: 'ready', workerId: data.workerId };
port.postMessage(ready);
