/**
 * F2.8 parallel `FamilyWorkerPool` — main-thread side.
 *
 * Runs a COLLECTION of INDEPENDENT family chains concurrently across a bounded
 * pool of `worker_threads` (a work-stealing queue: at most `concurrency` chains
 * compute at once; a free worker pulls the next queued family).  This is the
 * parallel counterpart of `runMultiFamilyMCMC`'s serial uncoupled loop; the two
 * are BYTE-IDENTICAL because
 *
 *   1. each family's seed is derived on the MAIN thread from the base seed +
 *      family INDEX (not scheduling order), so the seed a family runs under is
 *      independent of which worker takes it or when (the tasks below carry the
 *      precomputed seed);
 *   2. a single-`History` chain is a pure function of (history, config, seed) —
 *      no shared mutable state between families — and each worker has its OWN
 *      module/global state (its own GPU-policy, WASM instance, caches), so
 *      concurrent families cannot race each other's process-global state (the
 *      reason a same-thread async pool would NOT be byte-identical);
 *   3. the initial history round-trips through the SAME canonical cigar encoding
 *      the serial path's inputs already satisfy (verified identity-preserving),
 *      so the worker's `runMCMC` sees the exact History the serial call would.
 *
 * Why worker threads, not an async pool: the per-family MCMC work is CPU-bound
 * and runs synchronously (WASM / TS Forward + Felsenstein), so an `await`-based
 * same-thread pool yields NO real parallelism AND would interleave the runner's
 * process-global `setGpuPolicy`/restore across families (a reentrancy hazard that
 * breaks determinism).  Worker threads give true parallelism with per-worker
 * isolation — the same reasoning as the replica ladder (`replica-worker*.ts`).
 *
 * Loaded LAZILY (dynamic import) by `runMultiFamilyMCMC` only when
 * `familyWorkers > 1`, so jest / plain single-family runs never parse this
 * module's `worker_threads` / `import.meta`.  Requires the tsx loader.
 */
import { Worker } from 'worker_threads';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { History } from './history';
import { Alphabet } from './sequence';
import { MCMCConfig, MCMCResult } from './mcmc-runner';
import { StateSlot, serializeExtra, deserializeExtra } from './priors';
import { serializeTKF92Params } from './tkf-params-codec';
import { LogTargetTermSpec } from './term-codec';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import {
    FamilyWorkerData, FamilyWorkerMsg, FamilyWorkerReply,
    SerializedFamilyResult,
} from './family-worker';
import { FamilyScalarConfig } from './family-pool-config';

export { familyPoolIncompatibility, cloneableFamilyConfig } from './family-pool-config';

/** One family's independent-chain task.  `seed` + `resumeExtra` are computed on
 *  the main thread (matching the serial uncoupled loop exactly), so the task is a
 *  schedule-independent specification of that family's chain. */
export interface FamilyTask {
    familyIndex: number;
    history: History;
    resumeExtra?: Map<string, StateSlot>;
    seed: number;
}

export interface FamilyPoolConfig {
    /** Max families computing concurrently. */
    concurrency: number;
    alphabet: Alphabet;
    /** Fixed model params shared by all families (uncoupled ⇒ the base -m params). */
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- TKF92Params, kept loose to avoid a hard import cycle
    params: any;
    /** Optional plain-data specs for per-family prior terms (rebuilt in-worker). */
    termSpecs?: LogTargetTermSpec[];
    /** The structured-clone-safe scalar config subset (from {@link cloneableFamilyConfig}). */
    scalarConfig: FamilyScalarConfig;
    /** Fresh per-family boundary wall-clock cap (seconds). */
    maxWallClockSeconds?: number;
}

type Resolver = (reply: FamilyWorkerReply) => void;

export class FamilyWorkerPool {
    private readonly concurrency: number;
    private readonly alphabet: Alphabet;
    private workers: Worker[] = [];
    private resolvers = new Map<number, Resolver>();
    private nextSeq = 0;
    private poolError: Error | null = null;
    private shuttingDown = false;

    constructor(private readonly config: FamilyPoolConfig) {
        this.concurrency = Math.max(1, config.concurrency);
        this.alphabet = config.alphabet;
    }

    async init(): Promise<void> {
        const here = path.dirname(fileURLToPath(import.meta.url));
        const bootPath = path.join(here, 'family-worker-boot.mjs');
        const nWorkers = this.concurrency;
        let readyCount = 0;
        const readyPromise = new Promise<void>((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error(
                `family-worker-pool: only ${readyCount}/${nWorkers} workers became ready `
                + `within 60s (worker startup hang?)`)), 60_000);
            if (typeof (timer as { unref?: () => void }).unref === 'function') {
                (timer as { unref: () => void }).unref();
            }
            const settleResolve = () => { clearTimeout(timer); resolve(); };
            const settleReject = (e: Error) => { clearTimeout(timer); reject(e); };
            for (let w = 0; w < nWorkers; w++) {
                const workerData: FamilyWorkerData = {
                    workerId: w,
                    alphabet: [...this.alphabet],
                    paramsSpec: serializeTKF92Params(this.config.params),
                    termSpecs: this.config.termSpecs,
                    scalarConfig: this.config.scalarConfig,
                    maxWallClockSeconds: this.config.maxWallClockSeconds,
                };
                const worker = new Worker(bootPath, { workerData });
                worker.on('message', (reply: FamilyWorkerReply) => {
                    if (reply.type === 'ready') {
                        if (++readyCount === nWorkers) settleResolve();
                        return;
                    }
                    this.onReply(reply);
                });
                worker.on('error', (err: Error) => { this.fail(err); settleReject(err); });
                worker.on('exit', (code: number) => {
                    if (!this.shuttingDown && code !== 0) {
                        const e = new Error(`family worker ${w} exited with code ${code}`);
                        this.fail(e); settleReject(e);
                    }
                });
                this.workers.push(worker);
            }
        });
        try {
            await readyPromise;
        } catch (e) {
            this.shuttingDown = true;
            await Promise.all(this.workers.map((w) => w.terminate().catch(() => undefined)));
            this.workers = [];
            throw e;
        }
    }

    private fail(err: Error): void {
        this.poolError = err;
        for (const [, resolve] of this.resolvers) {
            resolve({ type: 'error', seq: -1, workerId: -1, message: err.message, stack: err.stack });
        }
        this.resolvers.clear();
    }

    private onReply(reply: FamilyWorkerReply): void {
        if (reply.type === 'ready') return;
        const seq = (reply as { seq: number }).seq;
        const resolver = this.resolvers.get(seq);
        if (resolver) { this.resolvers.delete(seq); resolver(reply); }
    }

    private send(workerIdx: number, build: (seq: number) => FamilyWorkerMsg): Promise<FamilyWorkerReply> {
        return new Promise((resolve, reject) => {
            if (this.poolError) { reject(this.poolError); return; }
            const seq = this.nextSeq++;
            this.resolvers.set(seq, (reply) => {
                if (reply.type === 'error') {
                    reject(new Error(
                        `family worker ${reply.workerId} (seq ${reply.seq}): ${reply.message}`
                        + (reply.stack ? `\n${reply.stack}` : '')));
                } else { resolve(reply); }
            });
            this.workers[workerIdx].postMessage(build(seq));
        });
    }

    /** Run every family task; return the decoded per-family results in the
     *  ORIGINAL family order (indexed by `task.familyIndex`), independent of
     *  completion order.  At most `concurrency` families compute at once. */
    async runFamilies(tasks: FamilyTask[]): Promise<MCMCResult[]> {
        if (this.poolError) throw this.poolError;
        const results: MCMCResult[] = new Array(tasks.length);
        let nextTask = 0;
        let completed = 0;
        await new Promise<void>((resolve, reject) => {
            const dispatch = (workerIdx: number) => {
                if (nextTask >= tasks.length) return;
                const task = tasks[nextTask++];
                const extraSnap = task.resumeExtra && task.resumeExtra.size > 0
                    ? serializeExtra(task.resumeExtra) : null;
                const historyCigar = historyToCigarTree(task.history, undefined, this.alphabet);
                this.send(workerIdx, (seq) => ({
                    cmd: 'runFamily', seq, familyIndex: task.familyIndex,
                    historyCigar, extraSnap, seed: task.seed,
                }))
                    .then((reply) => {
                        if (reply.type !== 'family') {
                            reject(new Error(`runFamilies: unexpected reply ${reply.type}`));
                            return;
                        }
                        results[reply.familyIndex] = this.decodeResult(reply.result);
                        completed++;
                        if (completed === tasks.length) { resolve(); return; }
                        dispatch(workerIdx);  // this worker pulls the next queued family
                    })
                    .catch(reject);
            };
            const initial = Math.min(this.concurrency, tasks.length);
            for (let w = 0; w < initial; w++) dispatch(w);
        });
        return results;
    }

    private decodeResult(s: SerializedFamilyResult): MCMCResult {
        const sampledHistories: History[] = s.sampledHistoriesCigar.map(
            (c) => cigarTreeToHistory(c as Record<string, any>, this.alphabet));
        const rest = s.rest as Record<string, unknown>;
        const traceRest = (rest.trace ?? {}) as Record<string, unknown>;
        // Reassemble MCMCResult: re-key the History-valued + extra fields decoded
        // from cigar; reattach the SAME decoded `sampledHistories` array into the
        // trace projection (the runner shares that reference).
        const result = {
            ...rest,
            trace: { ...traceRest, sampledHistories },
            finalHistory: cigarTreeToHistory(s.finalHistoryCigar as Record<string, any>, this.alphabet),
            finalExtra: deserializeExtra(s.finalExtra),
            sampledHistories,
        } as unknown as MCMCResult;
        return result;
    }

    async shutdown(): Promise<void> {
        this.shuttingDown = true;
        await Promise.all(this.workers.map((w) => w.terminate()));
        this.workers = [];
        this.resolvers.clear();
    }
}

/** Construct + initialize a pool (spawns `concurrency` workers, awaits ready). */
export async function createFamilyWorkerPool(config: FamilyPoolConfig): Promise<FamilyWorkerPool> {
    const pool = new FamilyWorkerPool(config);
    await pool.init();
    return pool;
}

/** One-shot: run all family tasks across a fresh pool and shut it down.  The
 *  results are byte-identical to running each `runMCMC(task.history, {...config,
 *  seed: task.seed, resumeExtra: task.resumeExtra})` serially. */
export async function runFamiliesInPool(
    tasks: FamilyTask[],
    config: FamilyPoolConfig,
): Promise<MCMCResult[]> {
    const pool = await createFamilyWorkerPool(config);
    try {
        return await pool.runFamilies(tasks);
    } finally {
        await pool.shutdown();
    }
}
