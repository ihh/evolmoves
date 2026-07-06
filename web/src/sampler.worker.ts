/**
 * sampler.worker.ts — the in-browser MCMC Web Worker (EvolBrew Phase-2).
 *
 * On a `start` message it initialises the browser WASM kernel, reconstructs the run inputs
 * from the app's built `RunManifest`, and runs ONE single-chain MCMC via
 * `runSingleChainAnalysis`, streaming setup / per-sample scalars / a periodic MSA snapshot /
 * a final summary back to the main thread through the `sampler-protocol` messages.  A `cancel`
 * message sets a cooperative flag (the hook also `terminate()`s the worker, which is authoritative).
 *
 * fs-free by construction: `runSingleChainAnalysis`'s static import closure is node-builtin-free
 * (checkpoint-store / leaf-annotations fs use is behind lazy `require`s never reached here — no
 * snapshotPath, no annotation file load), and `initBrowserWasm`/`resolveRunInputs`/`overviewMatrix`
 * all use only browser-safe modules.
 */
import { initBrowserWasm } from '../../ts/wasm/wasm-loader';
import { runSingleChainAnalysis, type AnalysisSetup } from '../../ts/run-analysis';
import { BuildMSA, type History } from '../../ts/history';
import { GetTreeNodes } from '../../ts/tree';
import { sampleAncestralSequences } from '../../ts/ancestral';
import { seededRNG } from '../../ts/rng';
import type { NodeSeqMap } from '../../ts/sequence';
import type { StateSlot } from '../../ts/priors';
import { resolveRunInputs } from './sampler-inputs';
import { computeConsensus, liveSnapshot } from './data-input';
import type { ToWorker, FromWorker } from './sampler-protocol';

let cancelled = false;
const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);
const diag = (text: string) => { console.log('[EvolBrew worker]', text); post({ type: 'diag', text }); };

const BOIL_K = 4;                // ancestral "boil": independent exact posterior draws shipped per snapshot
const BOIL_CELL_CAP = 300_000;   // skip the boil (K→1) above ~this many node×col×K cells (data volume)

// Large / structural slots we never surface as a scalar trace series.
const SKIP_SLOTS = new Set(['tree.branchLengths']);
// Friendly component labels for a few well-known small RealArray slots.  A `null` entry hides
// that component (none here, but the mechanism is used by the length-1/length-N fallback below).
const FRIENDLY: Record<string, (string | null)[]> = {
    'indel.rates': ['λ', 'μ', 'r'],
    'codon.omega': ['ω'],
};

/**
 * Discover small numeric scalars to plot from the current history + the latest `ChainState.extra`.
 * Always includes two history-derived structural scalars (tree length, MSA width); then surfaces any
 * `extra` slot whose value is a number or a short (≤6) numeric array — so sampled term parameters
 * (indel rates, ω, bd.diversification, yule.lambda, growth rates, …) appear with NO per-plugin code.
 * Long arrays (profiles, per-branch vectors, node-time vectors) are skipped.
 */
function scalarsFromExtra(extra: Map<string, StateSlot> | undefined, h: History): Record<string, number> {
    const out: Record<string, number> = {
        'tree length': [...h.branchLength.values()].reduce((a, b) => a + b, 0),
        'MSA width': BuildMSA(h).length,
    };
    if (!extra) return out;
    for (const [name, slot] of extra) {
        if (SKIP_SLOTS.has(name)) continue;
        const v = slot.value as unknown;
        if (typeof v === 'number') { out[name] = v; continue; }
        if (Array.isArray(v) && v.length >= 1 && v.length <= 6 && v.every((x) => typeof x === 'number')) {
            const labels = FRIENDLY[name];
            v.forEach((x: number, i: number) => {
                const lbl = labels?.[i];
                if (lbl === null) return;                       // explicitly hidden component
                const key = lbl ?? (v.length === 1 ? name : `${name}[${i}]`);
                out[key] = x;
            });
        }
    }
    return out;
}

/** The always-on series (params appear lazily as they show up in `sample` messages). */
function baseSeriesNames(_setup: AnalysisSetup): string[] {
    return ['logL', 'logPrior', 'tree length', 'MSA width'];
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
    const msg = e.data;
    if (msg.type === 'cancel') { cancelled = true; return; }
    if (msg.type !== 'start') return;
    try {
        diag(`worker start · ${navigator.userAgent}`);
        // Probe the WASM asset BEFORE init: on the deployed base path / iOS WebKit, a 404 or a wrong
        // Content-Type (not application/wasm) makes instantiateStreaming fail — this reports which.
        try {
            const wasmUrl = new URL('../../rust/pkg-web/evolmoves_bg.wasm', import.meta.url).href;
            const r = await fetch(wasmUrl, { method: 'GET' });
            diag(`wasm probe: HTTP ${r.status} · type=${r.headers.get('content-type')} · ${wasmUrl}`);
        } catch (pe) { diag(`wasm probe FAILED: ${(pe as Error)?.message}`); }
        diag('initBrowserWasm: start');
        try { await initBrowserWasm(); diag('initBrowserWasm: OK'); }     // MUST precede the first MCMC step
        catch (ie) { diag(`initBrowserWasm: FAILED — ${(ie as Error)?.message}`); throw ie; }
        // Compute-backend probe (WGSL/WebGPU vs WASM): report WHY. The MCMC runs in THIS Worker, so WebGPU
        // needs navigator.gpu exposed in the WORKER context — not just the main thread (iOS Safari has
        // historically differed). tryGetHost() is exactly what makeSmideForwardAsync uses to pick WGSL.
        try {
            const gpu = (globalThis as unknown as { navigator?: { gpu?: unknown } }).navigator?.gpu;
            if (!gpu) { diag('compute backend: WASM (navigator.gpu ABSENT in this Worker ⇒ no WebGPU)'); }
            else {
                const { tryGetHost } = await import('../../ts/webgpu/host');
                const host = await tryGetHost();
                diag(`compute backend: ${host ? 'WebGPU / WGSL (GPU host acquired)' : 'WASM (navigator.gpu present but adapter/host init failed)'}`);
            }
        } catch (ge) { diag(`compute backend: WASM (WebGPU probe error: ${(ge as Error)?.message})`); }
        const { initialHistory, params, alphabet, opts } = resolveRunInputs(msg.manifest);
        diag('resolveRunInputs: OK');
        const total = Number(opts.iterations);
        let latestExtra: Map<string, StateSlot> | undefined;
        let sampleCount = 0;
        let lastProgress = 0;
        const MSA_EVERY = 10;
        const PROGRESS_EVERY = 200;

        diag(`runSingleChainAnalysis: starting (${total} iters)`);
        let firstStep = true;
        const result = await runSingleChainAnalysis(initialHistory, params, alphabet, opts, {}, {
            log: () => { /* browser: swallow stderr-style announces */ },
            fail: () => { throw new Error('This configuration failed option validation and cannot run in the browser.'); },
            onSetup: (setup) => {
                diag('onSetup: reached (initial likelihood computed)');
                post({
                    type: 'setup',
                    totalIterations: total,
                    seriesNames: baseSeriesNames(setup),
                    seedInfo: `seed ${opts.seed}`,
                });
            },
            // Cache the latest extra-state every iteration so onThinnedSample can read sampled scalars.
            onSampleState: (_h, extra) => { latestExtra = extra; if (firstStep) { diag('first onSampleState: reached'); firstStep = false; } },
            onThinnedSample: (h, logL, logPrior, iter) => {
                if (cancelled) return;
                post({ type: 'sample', iter, logL, logPrior, params: scalarsFromExtra(latestExtra, h) });
                if (iter > lastProgress + PROGRESS_EVERY) { post({ type: 'progress', iter, total }); lastProgress = iter; }
                // Periodic history snapshot for the live view: leaves + ancestral rows in one shared
                // row order (LiveHistoryView renders the tree + alignment against it, in lockstep).
                if (sampleCount % MSA_EVERY === 0) {
                    // Ancestral rows: K EXACT posterior draws (Felsenstein peeling + stochastic traceback).
                    // draws[0] fills the alignment's internal rows; all K feed the client "boil" (uncertain
                    // positions shimmer among the draws). Deterministic seeds ⇒ stable given the history.
                    // Capped by size (K→1 for huge alignments); approximate under mixtures (collapsed
                    // params.sub); soft-fails to no ancestral rows on error.
                    let draws: NodeSeqMap[] = [];
                    try {
                        const root = Math.max(...GetTreeNodes(h.tree));
                        const K = GetTreeNodes(h.tree).size * BuildMSA(h).length * BOIL_K <= BOIL_CELL_CAP ? BOIL_K : 1;
                        for (let k = 0; k < K; k++) draws.push(sampleAncestralSequences(h, params.sub, root, seededRNG(0x5eed + k * 7919)));
                    } catch { draws = []; }
                    const snapshot = liveSnapshot(h, alphabet, draws[0], draws.length > 1 ? draws : undefined);
                    post({ type: 'msa', iter, snapshot });
                }
                sampleCount++;
            },
            // Cooperative Stop: the main thread posts {type:'cancel'} → the runner breaks + RETURNS NORMALLY,
            // so the consensus block below still runs on the partial trace (vs a hard terminate that discards it).
            shouldStop: () => cancelled,
        });

        const logLs = result.logLikelihoods ?? [];

        // Post-run analysis: decode the posterior consensus (MEA alignment + MCC tree) from the
        // retained sampled histories, and post it BEFORE the terminal `done`.  Guarded: needs ≥ 2
        // samples; a decode failure is soft (the run still finishes) — never crash a completed run.
        const histories = result.sampledHistories ?? [];
        if (histories.length >= 2) {
            try {
                const scores = result.logLikelihoodThinned;
                const sampleScores = scores && scores.length === histories.length ? scores : undefined;
                const c = computeConsensus(histories, alphabet, sampleScores);
                post({
                    type: 'results',
                    consensusMsa: c.consensusMsa,
                    consensusNewick: c.consensusNewick,
                    meaScore: c.meaScore,
                    mccScore: c.mccScore,
                    nSamples: c.nSamples,
                    columnReliabilities: c.columnReliabilities,
                });
            } catch (err) {
                // soft: consensus decode failed on this trace — skip results, still finish the run.
                console.warn('EvolBrew: consensus decode skipped:', err);
            }
        }

        post({
            type: 'done',
            summary: {
                iterations: logLs.length || total,
                samples: sampleCount,
                finalLogL: logLs.length > 0 ? logLs[logLs.length - 1] : Number.NaN,
                acceptance: Object.fromEntries(result.trace.acceptanceRates),
                stoppedReason: result.stoppedReason,
            },
        });
    } catch (err) {
        post({ type: 'error', message: String((err as Error)?.message ?? err), stack: (err as Error)?.stack });
    }
};
