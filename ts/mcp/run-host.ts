/**
 * mcp/run-host — the Node-only, IN-PROCESS {@link RunHost} for the agentic run-lifecycle tools
 * (MCP increment 2; `doc/archive/evolbrew-agentic-interface.md` §4 tool table, §6/§10 safety rails).
 *
 * This is the Node counterpart of the browser's in-process run host
 * (`web/src/sampler.worker.ts`): it drives `runMCMC` (via `runSingleChainAnalysis`) inside the MCP
 * server process itself — NOT a spawned `evolmoves` subprocess — and MIRRORS the worker exactly:
 *   - onProgress → the worker's `onSampleState` iter/accept bookkeeping updates a {@link RunRecord};
 *   - cancel     → a per-run `cancelled` flag behind `shouldStop` (the worker's `cancelled = true`);
 *   - yield      → a cooperative macrotask yield (`setImmediate`), the Node analogue of the worker's
 *                  MessageChannel round-trip, so the event loop stays live and a `stop` is honoured;
 *   - samples    → the thinned trace (logL via `onThinnedSample`; histories from the `MCMCResult`)
 *                  feed the `summarize` consensus, exactly as the worker feeds `computeConsensus`.
 * Consistency with the worker is a correctness goal.
 *
 * SAFETY (§6/§10): launch/stop are AUTONOMOUS — a local run is the user's own compute.  The hard
 * human gate is reserved for ledger POSTING, and there are no ledger tools here.
 *
 * NODE-ONLY: this module is NOT in `ts/browser.ts`'s barrel — it reaches the fs-tainted run
 * assembly (`buildRunFromConfig`) + the runner.  Its own source is ambient-input-free (no
 * `Date.now`/`Math.random`/`fs`/`process.env`): run ids are a simple incrementing counter (stable
 * in tests) and the cooperative yield uses `setImmediate`, so it passes the kernel firewall lint
 * with no allow-list change.
 */

import type {
    RunHost, RunDiagnostics, RunStatus, RunSummary, RunOutputArtifact,
} from '../agent/tools';
import type { BuilderConfig, RunManifest } from '../evolbrew/manifest-builder';
import { buildRunManifest } from '../evolbrew/manifest-builder';
import { allPlugins } from '../plugin-registry-index';
import { buildRunFromConfig } from '../evolbrew/build-run';
import { runSingleChainAnalysis, type AnalysisHooks } from '../run-analysis';
import { fsFileResolver, type FileResolver } from '../io/file-resolver';
import type { MCMCResult } from '../mcmc-runner';
import { convergenceReport } from '../diagnostics';
import { decodeMEA } from '../consensus';
import { maxCladeCredibilityTree } from '../tree-consensus';
import { BuildMSA, type History } from '../history';
import { GetTreeNodes, degree, type Node } from '../tree';
import type { MSA, MSAColumn } from '../msa';
import type { Alphabet } from '../sequence';

/** Synthetic resolver paths for inline (browser-entered) alignment/model content in a manifest. */
const INLINE_INPUT_PATH = '<inline-input>';
const INLINE_MODEL_PATH = '<inline-model>';

/** The live, in-memory record of one launched run (mutated by the run's hooks + on completion). */
interface RunRecord {
    runId: string;
    status: RunStatus;
    /** Iterations committed so far (driven by `onSampleState`, like the worker). */
    iter: number;
    /** The configured iteration budget. */
    totalIters: number;
    /** Move accept/propose tallies (overall acceptance rate). */
    accepted: number;
    proposed: number;
    /** Thinned log-likelihood trace (from `onThinnedSample`) — feeds the live ESS. */
    logLTrace: number[];
    /** Cooperative-cancel flag: `stop()` sets it; the run's `shouldStop` reads it. */
    cancelled: boolean;
    /** The model alphabet (for rendering the consensus alignment). */
    alphabet: Alphabet;
    /** Final result once the chain resolves (present ⇒ finished; feeds `summarize`). */
    result?: MCMCResult;
    /** Failure message when `status === 'error'`. */
    error?: string;
    /** The in-flight run promise (retained; not awaited by `launch`). */
    promise?: Promise<void>;
}

/**
 * In-process, single-chain {@link RunHost}.  One instance owns a `Map<runId, RunRecord>`; each
 * `launch` kicks off a chain that runs concurrently on the event loop and updates its record.
 */
export class NodeRunHost implements RunHost {
    private readonly runs = new Map<string, RunRecord>();
    private counter = 0;

    /**
     * Build the run inputs + config from a {@link BuilderConfig} and start the chain WITHOUT
     * awaiting it (store the promise; update the record on resolve/reject).  Returns the new run id.
     */
    async launch(config: BuilderConfig): Promise<{ runId: string }> {
        const plugins = allPlugins();
        // Compose + legality-check exactly as build_run does; buildRunManifest throws on an illegal
        // composition (surfaced to the caller as the tool error).
        const manifest: RunManifest = buildRunManifest(config, plugins);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any -- coerced options bag, mirrors the CLI handler
        const opts: any = { ...manifest.options };

        // Resolve inputs: file paths read off disk; inline (browser-entered) content served from a
        // synthetic-path resolver so a self-contained manifest runs without materialising temp files.
        const inline = new Map<string, string>();
        if (manifest.inputs.inputData !== undefined) { opts.input = INLINE_INPUT_PATH; inline.set(INLINE_INPUT_PATH, manifest.inputs.inputData); }
        if (manifest.inputs.modelData !== undefined) { opts.model = INLINE_MODEL_PATH; inline.set(INLINE_MODEL_PATH, manifest.inputs.modelData); }
        const resolver: FileResolver = inline.size > 0
            ? (p) => (inline.has(p) ? inline.get(p)! : fsFileResolver(p))
            : fsFileResolver;

        const built = await buildRunFromConfig(opts, resolver, {
            log: () => { /* swallow announce lines */ },
            fail: () => { throw new Error('launch: run configuration failed option validation.'); },
        });

        const runId = `run-${++this.counter}`;
        const rec: RunRecord = {
            runId, status: 'running', iter: 0,
            totalIters: Number(opts.iterations) || 0,
            accepted: 0, proposed: 0, logLTrace: [],
            cancelled: false, alphabet: built.alphabet,
        };
        this.runs.set(runId, rec);

        // Hooks mirror the worker: iter/accept from the per-iteration state sink, logL from the
        // thinned sink, cancel behind shouldStop, and a setImmediate cooperative yield so a `stop`
        // arriving on the event loop is honoured mid-run (the Node analogue of the worker's yield).
        const hooks: AnalysisHooks = {
            log: () => {},
            fail: () => { throw new Error('launch: run configuration failed option validation.'); },
            shouldStop: () => rec.cancelled,
            cooperativeYield: () => new Promise<void>((resolve) => { setImmediate(resolve); }),
            onSampleState: (_h, _extra, iter, _moveType, accepted) => {
                rec.iter = iter + 1;
                rec.proposed++;
                if (accepted) rec.accepted++;
            },
            onThinnedSample: (_h, logL) => { rec.logLTrace.push(logL); },
        };

        rec.promise = runSingleChainAnalysis(built.initialHistory, built.params, built.alphabet, opts, { finalTarget: built.finalTarget }, hooks)
            .then((result) => {
                rec.result = result;
                rec.status = result.stoppedReason === 'cancelled' ? 'cancelled' : 'done';
            })
            .catch((err: unknown) => {
                rec.status = 'error';
                rec.error = err instanceof Error ? err.message : String(err);
            });

        return { runId };
    }

    /** A non-blocking snapshot of the run (never awaits the chain). */
    getDiagnostics(runId: string): RunDiagnostics {
        const rec = this.record(runId);
        const diag: RunDiagnostics = {
            runId,
            status: rec.status,
            iter: rec.iter,
            totalIters: rec.totalIters,
            acceptRate: rec.proposed > 0 ? rec.accepted / rec.proposed : 0,
        };
        // ESS(logL) once there are enough thinned samples (convergenceReport skips < 8 internally).
        if (rec.logLTrace.length >= 8) {
            const rep = convergenceReport({ logLikelihood: [rec.logLTrace] });
            const ess = rep.logLikelihood?.essLugsail;
            if (ess !== undefined && Number.isFinite(ess)) diag.ess = ess;
        }
        // asdsf is multi-chain only (single-chain runs have no cross-chain split frequencies).
        if (rec.error !== undefined) diag.error = rec.error;
        return diag;
    }

    /** Cooperatively cancel the run — its `shouldStop` returns true and the chain ends 'cancelled'. */
    stop(runId: string): void {
        this.record(runId).cancelled = true;
    }

    /** Decode the consensus tree + alignment + artifacts; throws until the run has finished. */
    summarize(runId: string): RunSummary {
        const rec = this.record(runId);
        if (!rec.result) {
            throw new Error(`summarize: run '${runId}' is not finished (status: ${rec.status}); poll get_diagnostics until it is 'done'.`);
        }
        const result = rec.result;
        const histories = result.sampledHistories;
        if (histories.length === 0) {
            throw new Error(`summarize: run '${runId}' recorded no samples (increase --iterations or lower --thinning/--burn-in).`);
        }
        const consensusNewick = maxCladeCredibilityTree(histories).rootedNewick;
        const consensusAlignment = consensusAlignmentFasta(histories, rec.alphabet, result.logLikelihoodThinned);
        const finalLogL = result.logLikelihoods.length > 0
            ? result.logLikelihoods[result.logLikelihoods.length - 1]
            : (result.logLikelihoodThinned[result.logLikelihoodThinned.length - 1] ?? Number.NaN);
        const artifacts: RunOutputArtifact[] = [
            { type: 'tree', name: 'consensus.nwk', content: consensusNewick },
            { type: 'alignment', name: 'consensus.fasta', content: consensusAlignment },
        ];
        return {
            runId,
            iterations: result.iterations,
            samples: histories.length,
            finalLogL,
            consensusNewick,
            consensusAlignment,
            artifacts,
        };
    }

    /** Look up a run record or throw a clear "unknown run" error. */
    private record(runId: string): RunRecord {
        const rec = this.runs.get(runId);
        if (!rec) throw new Error(`agent run-host: unknown run '${runId}'.`);
        return rec;
    }
}

/**
 * Decode the MEA consensus alignment over the sampled histories' LEAF sequences and render it as
 * FASTA.  Mirrors `web/src/data-input.ts:computeConsensus` (leaves matched by NAME, internal
 * ancestral nodes dropped) so a Node summary matches the browser results view.
 */
function consensusAlignmentFasta(histories: History[], alphabet: Alphabet, sampleScores: number[]): string {
    const first = histories[0];
    const leafNodes = (h: History): Node[] => Array.from(GetTreeNodes(h.tree)).filter((n) => degree(n, h.tree) === 1);
    const leafNames = leafNodes(first).map((n) => first.nodeName.nodeToName.get(n) ?? `Node${n}`).sort();
    const canonId = new Map<string, number>();
    leafNames.forEach((nm, i) => canonId.set(nm, i));
    // Residue sequence per canonical leaf (the observed input; identical across samples).
    const seqOfCanon: (number[] | undefined)[] = leafNames.map(() => undefined);
    for (const n of leafNodes(first)) {
        const nm = first.nodeName.nodeToName.get(n);
        if (nm !== undefined && canonId.has(nm)) seqOfCanon[canonId.get(nm)!] = first.seqs.get(n);
    }
    // Relabel each sample's MSA to canonical leaf ids, dropping internal/ancestral columns.
    const relabel = (h: History): MSA =>
        BuildMSA(h).map((c) => {
            const lc: MSAColumn = new Map<number, number>();
            for (const [n, p] of c.entries()) {
                const nm = h.nodeName.nodeToName.get(n);
                const cid = nm !== undefined ? canonId.get(nm) : undefined;
                if (cid !== undefined && degree(n, h.tree) === 1) lc.set(cid, p);
            }
            return lc;
        }).filter((c) => c.size > 0);
    const msas = histories.map(relabel);
    const useScores = sampleScores.length === histories.length;
    const { consensus } = decodeMEA(msas, 'tcs', useScores ? { sampleScores } : undefined);
    // Render rows: gap '-' where the leaf is absent from a consensus column, else its residue token.
    const nCols = consensus.length;
    const lines: string[] = [];
    leafNames.forEach((nm, cid) => {
        const seq = seqOfCanon[cid] ?? [];
        let row = '';
        for (let c = 0; c < nCols; c++) {
            const pos = consensus[c].get(cid);
            const sym = pos === undefined ? -1 : (seq[pos] ?? -1);
            row += sym < 0 ? '-' : String(alphabet[sym] ?? '?');
        }
        lines.push(`>${nm}`, row);
    });
    return lines.join('\n') + '\n';
}
