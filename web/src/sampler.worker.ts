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
import { setGpuPolicy, forwardGpuEnabled } from '../../ts/gpu-policy';
import { enablePerfCounters, resetPerfCounters, getPerfBreakdown } from '../../ts/perf-counters';
import { resetTierUsage, summarizeTierUsage } from '../../ts/tier-usage';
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
        setGpuPolicy(msg.gpuPolicy ?? 'both');   // compute-backend A/B: 'both'=GPU(WGSL), 'neither'=CPU(WASM)
        enablePerfCounters(true); resetPerfCounters(); resetTierUsage();   // phase-timing + which backend (gpu/wasm/ts) for the perf diag
        diag(`worker start · gpuPolicy=${msg.gpuPolicy ?? 'both'} · ${navigator.userAgent}`);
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
            if (!forwardGpuEnabled()) { diag('compute backend: WASM/CPU (GPU disabled by policy)'); }
            else {
                const gpu = (globalThis as unknown as { navigator?: { gpu?: unknown } }).navigator?.gpu;
                if (!gpu) { diag('compute backend: WASM (navigator.gpu ABSENT in this Worker ⇒ no WebGPU)'); }
                else {
                    const { tryGetHost } = await import('../../ts/webgpu/host');
                    const host = await tryGetHost();
                    diag(`compute backend: ${host ? 'WebGPU / WGSL (GPU host acquired)' : 'WASM (navigator.gpu present but adapter/host init failed)'}`);
                }
            }
        } catch (ge) { diag(`compute backend: WASM (WebGPU probe error: ${(ge as Error)?.message})`); }
        const { initialHistory, params, alphabet, opts } = resolveRunInputs(msg.manifest);
        diag('resolveRunInputs: OK');
        const total = Number(opts.iterations);
        diag(`forwardMemoryBudget = ${JSON.stringify((opts as Record<string, unknown>).forwardMemoryBudget)}`);   // finite ⇒ forwards forced to (slow) linear-space
        let latestExtra: Map<string, StateSlot> | undefined;
        let sampleCount = 0, iterCount = 0;
        // TIME-based update cadence (NOT iteration counts): a slow device does few iters/sec, so
        // count-gated updates (old: progress every 200 iters, snapshot every 10 thinned samples ≈ 100
        // iters) look frozen — iter count stuck, MSA + tree not moving. Progress + the live snapshot now
        // fire on a wall-clock schedule from the per-iteration `onSampleState` hook, decoupled from thinning.
        let lastProgressMs = 0, lastSnapshotMs = 0, snapshotFloorMs = 700;
        let runStartMs = 0, totalSnapMs = 0, lastPerfMs = 0;
        const PROGRESS_MS = 200, PERF_MS = 5000;

        // Build the live snapshot (leaves + K ancestral-boil draws + tree layout) from the CURRENT state.
        const buildSnapshot = (h: History) => {
            let draws: NodeSeqMap[] = [];
            try {
                const root = Math.max(...GetTreeNodes(h.tree));
                const K = GetTreeNodes(h.tree).size * BuildMSA(h).length * BOIL_K <= BOIL_CELL_CAP ? BOIL_K : 1;
                for (let k = 0; k < K; k++) draws.push(sampleAncestralSequences(h, params.sub, root, seededRNG(0x5eed + k * 7919)));
            } catch { draws = []; }
            return liveSnapshot(h, alphabet, draws[0], draws.length > 1 ? draws : undefined);
        };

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
            // Per-iteration hook: cache extra + drive the iter count AND the live snapshot on a wall-clock
            // schedule (so they track the state at ~1-5 Hz regardless of how slow iterations are).
            onSampleState: (h, extra) => {
                latestExtra = extra;
                iterCount++;
                if (firstStep) { diag('first onSampleState: reached'); firstStep = false; }
                if (cancelled) return;
                const now = performance.now();
                if (!runStartMs) runStartMs = now;
                if (now - lastProgressMs > PROGRESS_MS) { post({ type: 'progress', iter: iterCount, total }); lastProgressMs = now; }
                if (now - lastSnapshotMs > snapshotFloorMs) {
                    const t0 = performance.now();
                    post({ type: 'msa', iter: iterCount, snapshot: buildSnapshot(h) });
                    // adaptive floor: keep snapshot-building (ancestral peels) from eating >~25% of the
                    // worker — it competes with the actual sampling on a slow device.
                    const buildMs = performance.now() - t0;
                    totalSnapMs += buildMs;
                    snapshotFloorMs = Math.max(700, buildMs * 3);
                    lastSnapshotMs = performance.now();
                }
                // periodic perf report: iters/sec + how much of the worker the live-snapshot build is eating
                // (so we can tell the live-view overhead from the raw MCMC cost).
                if (now - lastPerfMs > PERF_MS) {
                    const runMs = now - runStartMs;
                    diag(`perf: ${iterCount} iters · ${(1000 * iterCount / Math.max(1, runMs)).toFixed(2)} iters/s · snapshot-build = ${(100 * totalSnapMs / Math.max(1, runMs)).toFixed(0)}% of worker`);
                    // Phase breakdown (% of wall time) so a phone shows WHERE the per-iteration time goes —
                    // notably fels-secondary (the TS Felsenstein the alignment moves run) vs fels-primary (WASM).
                    const phases = getPerfBreakdown().map(p => `${p.label} ${(100 * p.ms / Math.max(1, runMs)).toFixed(0)}% (${p.n})`).join(' · ');
                    if (phases) diag(`phases: ${phases}`);
                    diag(`tiers: ${summarizeTierUsage()}`);   // which engine ran each kernel (gpu = WGSL, wasm, ts)

                    lastPerfMs = now;
                }
            },
            // Thinned samples feed the trace plots (the recorded, statistically-thinned samples).
            onThinnedSample: (h, logL, logPrior, iter) => {
                if (cancelled) return;
                post({ type: 'sample', iter, logL, logPrior, params: scalarsFromExtra(latestExtra, h) });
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
