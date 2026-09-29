/**
 * Main-thread side of the parallel replica ladder (#21, model (b)).
 *
 * Spawns N persistent `worker_threads` rung workers (one per chain particle),
 * each owning its `History` state for the whole run (see `ts/replica-worker.ts`).
 * The pool tracks the position↔worker permutation; a swap is a relabeling
 * (`applySwap`), so NO chain state crosses the wire on a swap — only the small
 * label + the per-block scalar trace + untempered (logIndel, logSub).  This is
 * what makes the parallel ladder bit-identical to the serial one.
 *
 * Loaded LAZILY (dynamic import) by `runReplicaMCMC` only when
 * `rungConcurrency > 1`, so jest (which never sets that) never parses this
 * module's `import.meta` / `worker_threads`.  Requires the tsx loader (the
 * campaign + the determinism script run under tsx); a plain-Node consumer would
 * need a prebuilt JS worker.  See `doc/archive/replica-ladder-parallelization.md`.
 */
import { Worker } from 'worker_threads';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { History } from './history';
import { Alphabet } from './sequence';
import { Real } from './mathutil';
import { StateSlot, serializeExtra, deserializeExtra } from './priors';
import { historyToCigarTree, cigarTreeToHistory } from './cigartree';
import { AppendableResult } from './replica-mcmc';
import {
    ReplicaWorkerData, ReplicaWorkerMsg, ReplicaWorkerReply,
    ReplicaWorkerBlockConfig, SerializedBlockResult,
} from './replica-worker';

export interface ReplicaWorkerPoolConfig {
    /** Number of ladder positions = number of workers. */
    N: number;
    /** Max workers computing concurrently (throttle to avoid oversubscription). */
    rungConcurrency: number;
    initialHistory: History;
    alphabet: Alphabet;
    baseSeed: number;
    Tsub: Real[];
    Tind: Real[];
    /** JSON-safe per-block config (paramsSpec built by the caller). */
    blockConfig: ReplicaWorkerBlockConfig;
    /** Mode-2 (dated time-tree) initial `extra` — the warm-start tree state (tree.nodeTimes /
     *  tree.clockRates / tree.root + tree-prior param slots).  Serialized once and structuredCloned
     *  into each worker at spawn (giving each an independent copy, matching the serial per-rung deep
     *  clone).  Absent ⇒ Mode-1 (workers seed via `sampleInitial`). */
    initialExtra?: Map<string, StateSlot>;
}

/** One position's block outcome handed back to the runner. */
export interface RungBlockOutcome {
    blockResult: AppendableResult;            // sampledHistories decoded
    untempered: { logIndel: Real; logSub: Real };
}

type Resolver = (reply: ReplicaWorkerReply) => void;

export class ReplicaWorkerPool {
    private readonly N: number;
    private readonly rungConcurrency: number;
    private readonly alphabet: Alphabet;
    private workers: Worker[] = [];
    /** labelOfWorker[w] = current ladder position of worker w. */
    private labelOfWorker: number[];
    /** workerAtLabel[c] = index of the worker currently at position c. */
    private workerAtLabel: number[];
    private resolvers = new Map<number, Resolver>();
    private nextSeq = 0;
    private poolError: Error | null = null;
    private shuttingDown = false;

    constructor(private readonly config: ReplicaWorkerPoolConfig) {
        this.N = config.N;
        this.rungConcurrency = Math.max(1, Math.min(config.rungConcurrency, config.N));
        this.alphabet = config.alphabet;
        this.labelOfWorker = Array.from({ length: this.N }, (_, w) => w);
        this.workerAtLabel = Array.from({ length: this.N }, (_, c) => c);
    }

    /** Spawn the workers and resolve once all report ready. */
    async init(): Promise<void> {
        // The tsx bootstrap that registers the loader in the worker thread, then
        // imports replica-worker.ts.  Project files run as ESM under tsx
        // ("type":"module"), so resolve via import.meta.url + fileURLToPath —
        // the established pattern (cf. ts/experiments/benchmarks/recovery.ts:45).
        // (tsc flags import.meta as TS1343 under module:commonjs; that warning
        // is pre-existing project-wide and benign — the runtime is always tsx.)
        const here = path.dirname(fileURLToPath(import.meta.url));
        const bootPath = path.join(here, 'replica-worker-boot.mjs');
        const initialHistoryCigar = historyToCigarTree(
            this.config.initialHistory, undefined, this.alphabet);
        // Mode-2 pre-seed: serialize the warm-start `extra` ONCE; each `new Worker` structuredClones
        // its own independent copy (matches the serial path's per-rung `deserializeExtra(serializeExtra)`).
        const initialExtraSnap = this.config.initialExtra ? serializeExtra(this.config.initialExtra) : undefined;
        // NAME-keyed leaf annotations for annotation-reading terms (structured priors / trait-CTMC): the
        // cigar boundary drops them, so transport {kind: {leafName: value}} (name-keyed, not Node-keyed) and
        // re-attach worker-side.  Derived here from the initial history's Node-keyed map via nodeToName.
        let leafAnnotationsByName: Record<string, Record<string, unknown>> | undefined;
        const la = this.config.initialHistory.leafAnnotations;
        const nodeToName = this.config.initialHistory.nodeName?.nodeToName;
        if (la && la.size > 0 && nodeToName) {
            leafAnnotationsByName = {};
            for (const [kind, byNode] of la) {
                const byName: Record<string, unknown> = {};
                for (const [node, value] of byNode) {
                    const name = nodeToName.get(node);
                    if (name !== undefined) byName[name] = value;
                }
                leafAnnotationsByName[kind] = byName;
            }
        }
        let readyCount = 0;
        const readyPromise = new Promise<void>((resolve, reject) => {
            // Convert a silent worker-startup hang into a loud error.  Startup
            // (tsx register + WASM load) is run-length-independent and takes a
            // few seconds even loaded; 60 s is a generous ceiling.  unref() so
            // the timer itself never keeps the process alive.
            const timer = setTimeout(() => reject(new Error(
                `replica-worker-pool: only ${readyCount}/${this.N} workers became ready `
                + `within 60s (worker startup hang?)`)), 60_000);
            if (typeof (timer as { unref?: () => void }).unref === 'function') {
                (timer as { unref: () => void }).unref();
            }
            const settleResolve = () => { clearTimeout(timer); resolve(); };
            const settleReject = (e: Error) => { clearTimeout(timer); reject(e); };
            for (let w = 0; w < this.N; w++) {
                const workerData: ReplicaWorkerData = {
                    workerId: w,
                    alphabet: [...this.alphabet],
                    initialHistoryCigar,
                    baseSeed: this.config.baseSeed,
                    Tsub: [...this.config.Tsub],
                    Tind: [...this.config.Tind],
                    blockConfig: this.config.blockConfig,
                    initialExtraSnap,
                    leafAnnotationsByName,
                };
                const worker = new Worker(bootPath, { workerData });
                worker.on('message', (reply: ReplicaWorkerReply) => {
                    if (reply.type === 'ready') {
                        if (++readyCount === this.N) settleResolve();
                        return;
                    }
                    this.onReply(reply);
                });
                worker.on('error', (err: Error) => {
                    this.fail(err);
                    settleReject(err);  // no-op once readyPromise has settled
                });
                worker.on('exit', (code: number) => {
                    if (!this.shuttingDown && code !== 0) {
                        const e = new Error(`rung worker ${w} exited with code ${code}`);
                        this.fail(e);
                        settleReject(e);  // unblocks init if a worker dies during startup
                    }
                });
                this.workers.push(worker);
            }
        });
        try {
            await readyPromise;
        } catch (e) {
            // Pool creation is outside the caller's try/finally, so terminate any
            // workers spawned before the failure here — otherwise they leak and
            // keep the event loop alive (process won't exit).
            this.shuttingDown = true;
            await Promise.all(this.workers.map(w => w.terminate().catch(() => undefined)));
            this.workers = [];
            throw e;
        }
    }

    private fail(err: Error): void {
        this.poolError = err;
        // Reject every outstanding request so awaiting callers surface the error
        // loudly (a silent stall would be worse).
        for (const [, resolve] of this.resolvers) {
            resolve({ type: 'error', seq: -1, workerId: -1, message: err.message, stack: err.stack });
        }
        this.resolvers.clear();
    }

    private onReply(reply: ReplicaWorkerReply): void {
        if (reply.type === 'ready') return;
        const seq = (reply as { seq: number }).seq;
        const resolver = this.resolvers.get(seq);
        if (resolver) {
            this.resolvers.delete(seq);
            resolver(reply);
        }
    }

    private send(workerIdx: number, build: (seq: number) => ReplicaWorkerMsg): Promise<ReplicaWorkerReply> {
        return new Promise((resolve, reject) => {
            if (this.poolError) { reject(this.poolError); return; }
            const seq = this.nextSeq++;
            this.resolvers.set(seq, (reply) => {
                if (reply.type === 'error') {
                    reject(new Error(
                        `rung worker ${reply.workerId} (seq ${reply.seq}): ${reply.message}`
                        + (reply.stack ? `\n${reply.stack}` : '')));
                } else {
                    resolve(reply);
                }
            });
            this.workers[workerIdx].postMessage(build(seq));
        });
    }

    private decodeResult(r: SerializedBlockResult): AppendableResult {
        return {
            acceptanceCounts: r.acceptanceCounts,
            logHRs: r.logHRs,
            logLikelihoods: r.logLikelihoods,
            logPriors: r.logPriors,
            sampledHistories: r.sampledHistoriesCigar.map(
                c => cigarTreeToHistory(c as Record<string, any>, this.alphabet)),
            logLikelihoodThinned: r.logLikelihoodThinned,
            logPriorThinned: r.logPriorThinned,
            lengthCapRejections: r.lengthCapRejections,
            // Phase 1: parameter-sampling terms now run on the parallel path, so the
            // worker reports per-operator acceptance — decode the entries back to a Map.
            termOpAcceptanceCounts: new Map(r.termOpAcceptanceCounts),
        };
    }

    /** Run one inter-swap block on every rung; return outcomes indexed by
     *  ladder position.  At most `rungConcurrency` workers compute at once. */
    async runBlock(totalIterDone: number, block: number): Promise<RungBlockOutcome[]> {
        if (this.poolError) throw this.poolError;
        const outcomes: RungBlockOutcome[] = new Array(this.N);
        const order = Array.from({ length: this.N }, (_, w) => w);  // worker indices
        let nextIdx = 0;
        let completed = 0;
        await new Promise<void>((resolve, reject) => {
            const launch = (w: number) => {
                const label = this.labelOfWorker[w];
                this.send(w, (seq) => ({ cmd: 'block', seq, label, totalIterDone, block }))
                    .then((reply) => {
                        if (reply.type !== 'block') {
                            reject(new Error(`runBlock: unexpected reply ${reply.type}`));
                            return;
                        }
                        // Index by the position (label) the block ran at — the
                        // worker echoes it back so a concurrent swap can't race it.
                        outcomes[reply.label] = {
                            blockResult: this.decodeResult(reply.result),
                            untempered: reply.untempered,
                        };
                        completed++;
                        if (nextIdx < order.length) launch(order[nextIdx++]);
                        else if (completed === this.N) resolve();
                    })
                    .catch(reject);
            };
            const initial = Math.min(this.rungConcurrency, this.N);
            for (nextIdx = 0; nextIdx < initial; nextIdx++) launch(order[nextIdx]);
        });
        return outcomes;
    }

    /** Exchange the position labels of the workers at positions c and c+1 (an
     *  accepted swap).  No state moves — only the label bookkeeping. */
    applySwap(c: number): void {
        const a = this.workerAtLabel[c];
        const b = this.workerAtLabel[c + 1];
        this.workerAtLabel[c] = b;
        this.workerAtLabel[c + 1] = a;
        this.labelOfWorker[a] = c + 1;
        this.labelOfWorker[b] = c;
    }

    /** Pull every worker's current state (history + sampled `extra`), ordered by
     *  ladder position.  `extras[c]` is `undefined` when that rung carries no
     *  sampled param state. */
    async getStates(): Promise<{ histories: History[]; extras: (Map<string, StateSlot> | undefined)[] }> {
        if (this.poolError) throw this.poolError;
        const histories: History[] = new Array(this.N);
        const extras: (Map<string, StateSlot> | undefined)[] = new Array(this.N).fill(undefined);
        await Promise.all(this.workers.map(async (_, w) => {
            const reply = await this.send(w, (seq) => ({ cmd: 'getState', seq }));
            if (reply.type !== 'state') throw new Error(`getStates: unexpected reply ${reply.type}`);
            const pos = this.labelOfWorker[w];
            histories[pos] = cigarTreeToHistory(reply.historyCigar as Record<string, any>, this.alphabet);
            extras[pos] = reply.extraSnap ? deserializeExtra(reply.extraSnap) : undefined;
        }));
        return { histories, extras };
    }

    async shutdown(): Promise<void> {
        this.shuttingDown = true;
        await Promise.all(this.workers.map(w => w.terminate()));
        this.workers = [];
        this.resolvers.clear();
    }
}

/** Construct and initialize a pool (spawns + awaits ready). */
export async function createReplicaWorkerPool(
    config: ReplicaWorkerPoolConfig,
): Promise<ReplicaWorkerPool> {
    const pool = new ReplicaWorkerPool(config);
    await pool.init();
    return pool;
}
