/**
 * worker-run-host — the BROWSER-side {@link RunHost} for the agentic run-lifecycle tools
 * (Host B increment 1; `doc/archive/evolbrew-agentic-interface.md` §10).  It implements the SAME
 * host-agnostic `RunHost` interface as the Node-only `ts/mcp/run-host.ts:NodeRunHost`, but drives
 * the in-browser WASM MCMC kernel through the existing Web Worker (`web/src/sampler.worker.ts`)
 * instead of an in-process `runMCMC`.  Wiring this in lets the agent tools (`launch`/`get_diagnostics`/
 * `stop`/`summarize_results`) run IN THE BROWSER against the user's own compute.
 *
 * It MIRRORS the proven message-handling of the app's React hook (`web/src/useSampler.ts`):
 *   - `launch`   → spawn a fresh worker, post `{type:'start', manifest}`, fold `setup`/`progress`/
 *                  `results`/`done`/`error` messages into a per-run {@link RunRecord} (like the hook's
 *                  `w.onmessage` switch);
 *   - `stop`     → post `{type:'cancel'}` then `terminate()` (the hook's cancel + teardown);
 *   - summarize  → map the worker's consensus (`results` msg) + `done.summary` into the agent
 *                  {@link RunSummary} shape.
 *
 * SAFETY (§6/§10): launch/stop are AUTONOMOUS — a browser run is the user's own compute.  The hard
 * human gate is reserved for ledger POSTING, and there are no ledger tools here.  Run ids are a plain
 * incrementing counter (no `Date.now`/`Math.random`), matching `NodeRunHost`.
 *
 * AgentPanel owns this host and disposes it on unmount. Completed runs retain their summaries,
 * but their workers are released: the agent host exposes no continuation operation.
 *
 * TODO (deferred convergence): `useSampler` and `WorkerRunHost` both own a worker and fold the same
 * `FromWorker` protocol.  A future increment can extract a shared framework-agnostic controller
 * (the message-folding state machine) that both the React hook and this host consume, so the two can
 * never drift.  Kept separate for v1 to avoid touching the proven live-app hook.
 */

import type { RunHost, RunDiagnostics, RunStatus, RunSummary, RunOutputArtifact } from '../../../ts/agent/tools';
import type { BuilderConfig } from '../../../ts/evolbrew/manifest-builder';
import { buildRunManifest } from '../../../ts/evolbrew/manifest-builder';
import { allPlugins } from '../../../ts/plugin-registry-index';
import type { FromWorker, ResultsMsg, MsaSnapshot, RunSummary as WorkerRunSummary } from '../sampler-protocol';

/**
 * The minimal structural interface over the parts of a Web `Worker` this host uses.  The real
 * `Worker` satisfies it (it has `postMessage`/`onmessage`/`terminate`), AND a test mock can implement
 * it — so the host is unit-testable with no real Worker/WASM.  Kept deliberately loose (`data: any`)
 * because the mock plays the discriminated `FromWorker` protocol.
 */
export interface WorkerLike {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the message payload is the discriminated FromWorker union
    postMessage(message: any): void;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the real Worker's onmessage event carries `data`
    onmessage: ((e: { data: any }) => void) | null;
    onerror: ((e: { message?: string }) => void) | null;
    onmessageerror: (() => void) | null;
    terminate(): void;
}

/** The live, in-memory record of one launched run — mutated as `FromWorker` messages fold in. */
interface RunRecord {
    /** The worker driving this run (retained so `stop` can cancel + terminate it). */
    worker: WorkerLike | null;
    status: RunStatus;
    /** Iterations committed so far (from `progress`/`done`). */
    iter: number;
    /** The configured iteration budget (from `setup`). */
    totalIters: number;
    /** Overall move acceptance rate in [0,1] — known only once `done.summary.acceptance` arrives. */
    acceptRate?: number;
    /** Latest thinned log-likelihood (from `sample`; finalised by `done.summary.finalLogL`). */
    finalLogL?: number;
    /** The worker's `done.summary` (iterations/samples/finalLogL/…); present ⇒ the run finished. */
    summary?: WorkerRunSummary;
    /** The worker's `results` consensus message (MEA alignment + MCC tree); posted before `done`. */
    results?: ResultsMsg;
    /** Failure message when `status === 'error'`. */
    error?: string;
}

/** The default worker factory: the real ES-module Web Worker (matches `useSampler`'s spawn).  Kept in
 *  the constructor's default param ONLY, so the module stays importable in a test that injects a mock. */
function defaultMakeWorker(): WorkerLike {
    return new Worker(new URL('../sampler.worker.ts', import.meta.url), { type: 'module' }) as unknown as WorkerLike;
}

/**
 * In-browser, single-chain {@link RunHost} over the sampler Web Worker.  One instance owns a
 * `Map<runId, RunRecord>`; each `launch` spawns a fresh worker and folds its messages into a record.
 */
export class WorkerRunHost implements RunHost {
    private readonly runs = new Map<string, RunRecord>();
    private counter = 0;
    private disposed = false;

    /**
     * @param makeWorker injectable worker factory (defaults to the real Web Worker); a test injects a
     *   mock {@link WorkerLike} that plays the `FromWorker` protocol, so no real Worker/WASM is needed.
     */
    constructor(private readonly makeWorker: () => WorkerLike = defaultMakeWorker) {}

    /**
     * Build the run manifest from a {@link BuilderConfig}, spawn a fresh worker, post `start`, and
     * register the message handler that folds progress/consensus/completion into the record.  Returns
     * immediately with the new run id (never blocks — the chain runs in the worker).
     */
    async launch(config: BuilderConfig): Promise<{ runId: string }> {
        if (this.disposed) throw new Error('worker run-host: host is disposed.');
        // Compose + build the self-contained manifest exactly as build_run does; buildRunManifest
        // throws on an illegal/incomplete config (surfaced to the caller as the tool error).
        const manifest = buildRunManifest(config, allPlugins());

        const runId = `run-${++this.counter}`;
        const worker = this.makeWorker();
        const rec: RunRecord = { worker, status: 'running', iter: 0, totalIters: 0 };
        this.runs.set(runId, rec);

        worker.onmessage = (e: { data: FromWorker }) => {
            if (rec.worker !== worker || rec.status !== 'running') return;
            const msg = e.data;
            switch (msg.type) {
                case 'setup':
                    rec.totalIters = msg.totalIterations;
                    break;
                case 'progress':
                    rec.iter = msg.iter;
                    rec.totalIters = msg.total || rec.totalIters;
                    break;
                case 'sample':
                    rec.iter = msg.iter;
                    rec.finalLogL = msg.logL;
                    break;
                case 'results':
                    rec.results = msg;
                    break;
                case 'done':
                    rec.status = 'done';
                    rec.summary = msg.summary;
                    rec.iter = msg.summary.iterations;
                    rec.totalIters = rec.totalIters || msg.summary.iterations;
                    rec.finalLogL = msg.summary.finalLogL;
                    rec.acceptRate = overallAcceptRate(msg.summary.acceptance);
                    this.release(rec);
                    break;
                case 'error':
                    rec.status = 'error';
                    rec.error = msg.message;
                    this.release(rec);
                    break;
                // 'msg'/'diag' carry live UI detail the host does not surface — ignored.
                default:
                    break;
            }
        };

        const fail = (message: string) => {
            if (rec.worker !== worker || rec.status !== 'running') return;
            rec.status = 'error';
            rec.error = message;
            this.release(rec);
        };
        worker.onerror = (e) => fail(e.message || 'Worker failed to load or run.');
        worker.onmessageerror = () => fail('Worker message could not be deserialised.');
        try {
            worker.postMessage({ type: 'start', manifest });
        } catch (e) {
            this.release(rec);
            this.runs.delete(runId);
            throw e;
        }
        return { runId };
    }

    /** A non-blocking snapshot of the run's progress (reads the live record; never awaits the worker). */
    getDiagnostics(runId: string): RunDiagnostics {
        const rec = this.record(runId);
        const diag: RunDiagnostics = {
            runId,
            status: rec.status,
            iter: rec.iter,
            totalIters: rec.totalIters,
            // acceptRate is known only once `done.summary.acceptance` arrives; 0 while running (the
            // worker does not surface a live per-move accept tally in its progress messages).
            acceptRate: rec.acceptRate ?? 0,
        };
        // ess / asdsf: the worker does not surface these over the protocol, so they are OMITTED
        // (the `RunDiagnostics` fields are optional; a caller distinguishes absent from a real value).
        if (rec.error !== undefined) diag.error = rec.error;
        return diag;
    }

    /** Cooperatively cancel then hard-terminate the worker (mirrors `useSampler`'s cancel + teardown). */
    stop(runId: string): void {
        const rec = this.record(runId);
        if (rec.status !== 'running') return;
        // A terminated worker will not post its `done` consensus, so mark the run cancelled.  (Unlike
        // the app hook, which waits ~8 s for a cooperative `done` before force-terminating, v1 stops
        // hard — summarize then reports "run not finished".)
        rec.status = 'cancelled';
        try { rec.worker?.postMessage({ type: 'cancel' }); }
        finally { this.release(rec); }
    }

    /** Release all owned workers and records when the assistant session ends. */
    dispose(): void {
        this.disposed = true;
        for (const rec of this.runs.values()) this.release(rec);
        this.runs.clear();
    }

    private release(rec: RunRecord): void {
        const worker = rec.worker;
        rec.worker = null;
        if (!worker) return;
        worker.onmessage = null;
        worker.onerror = null;
        worker.onmessageerror = null;
        worker.terminate();
    }

    /**
     * Map the worker's consensus (`results` msg) + `done.summary` into the agent {@link RunSummary}.
     * THROWS a clear "run not finished" until the run has posted its `done` message.
     */
    summarize(runId: string): RunSummary {
        const rec = this.record(runId);
        if (rec.status !== 'done' || !rec.summary) {
            throw new Error(`summarize: run '${runId}' is not finished (status: ${rec.status}); poll get_diagnostics until it is 'done'.`);
        }
        const summary = rec.summary;
        // The two RunSummary shapes DIFFER: the worker's carries chain/ledger metadata but NOT the
        // consensus (that arrives separately in the `results` message).  Map explicitly.
        const consensusNewick = rec.results?.consensusNewick ?? '';
        const consensusAlignment = rec.results ? msaSnapshotToFasta(rec.results.consensusMsa) : '';
        const artifacts: RunOutputArtifact[] = [];
        if (consensusNewick) artifacts.push({ type: 'tree', name: 'consensus.nwk', content: consensusNewick });
        if (consensusAlignment) artifacts.push({ type: 'alignment', name: 'consensus.fasta', content: consensusAlignment });
        return {
            runId,
            iterations: summary.iterations,
            samples: summary.samples,
            finalLogL: summary.finalLogL,
            consensusNewick,
            consensusAlignment,
            artifacts,
        };
    }

    /** Look up a run record or throw a clear "unknown run" error (matches `NodeRunHost`). */
    private record(runId: string): RunRecord {
        const rec = this.runs.get(runId);
        if (!rec) throw new Error(`worker run-host: unknown run '${runId}'.`);
        return rec;
    }
}

/** Overall acceptance rate from the worker summary's per-move `{accepted, proposed}` tallies. */
function overallAcceptRate(acceptance: Record<string, { accepted: number; proposed: number }>): number {
    let accepted = 0;
    let proposed = 0;
    for (const v of Object.values(acceptance)) { accepted += v.accepted; proposed += v.proposed; }
    return proposed > 0 ? accepted / proposed : 0;
}

/**
 * Render an {@link MsaSnapshot} (rows × columns of residue codes) as FASTA text: one `>name` +
 * row per leaf, `-` for a gap (code < 0), else `symbols[code]`.  Mirrors the app's consensus MSA
 * rendering so the agent summary matches the browser Results view.
 */
function msaSnapshotToFasta(msa: MsaSnapshot): string {
    const { names, symbols, matrix } = msa;
    const lines: string[] = [];
    names.forEach((name, r) => {
        const row = matrix[r] ?? [];
        let seq = '';
        for (const code of row) seq += code < 0 ? '-' : (symbols[code] ?? '?');
        lines.push(`>${name}`, seq);
    });
    return lines.join('\n') + '\n';
}
