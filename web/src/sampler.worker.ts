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
import { GetTreeNodes, treeToNewick } from '../../ts/tree';
import type { StateSlot } from '../../ts/priors';
import { resolveRunInputs } from './sampler-inputs';
import { overviewMatrix, computeConsensus } from './data-input';
import { updateActivity, ACTIVITY_DECAY } from './msa-fisheye';
import type { ToWorker, FromWorker } from './sampler-protocol';

let cancelled = false;
const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

// Run-scoped MSA-fisheye activity state (RESET at the top of every 'start' — no stale carry-over
// between runs).  `prevOverview` is the last thinned sample's residue matrix (for cell-change
// detection); `colActivity`/`rowActivity` are the exponentially-decaying per-column / per-row
// recency-of-change that drive the geometric magnification in `MsaOverview`.
let prevOverview: { matrix: number[][] } | null = null;
let colActivity: number[] = [];
let rowActivity: number[] = [];

/** The current sampled tree as a Newick string (for the dashboard's live tree glyph) — mirrors the
 *  `historyToStockholm` #=GF NH construction (root = max node id; Node<i> fallback names). */
function historyNewick(h: History): string {
    const rootNode = Math.max(...GetTreeNodes(h.tree));
    const names = Array.from({ length: rootNode + 1 }, (_, i) => `Node${i}`);
    for (const [node, name] of h.nodeName.nodeToName.entries()) if (node < names.length) names[node] = name;
    return treeToNewick(h.tree, h.branchLength, names, rootNode);
}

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
    // Reset the fisheye activity state for this fresh run (critical — no carry-over from a prior run).
    prevOverview = null;
    colActivity = [];
    rowActivity = [];
    try {
        await initBrowserWasm();                                     // MUST precede the first MCMC step
        const { initialHistory, params, alphabet, opts } = resolveRunInputs(msg.manifest);
        const total = Number(opts.iterations);
        let latestExtra: Map<string, StateSlot> | undefined;
        let sampleCount = 0;
        let lastProgress = 0;
        const MSA_EVERY = 10;
        const PROGRESS_EVERY = 200;

        const result = await runSingleChainAnalysis(initialHistory, params, alphabet, opts, {}, {
            log: () => { /* browser: swallow stderr-style announces */ },
            fail: () => { throw new Error('This configuration failed option validation and cannot run in the browser.'); },
            onSetup: (setup) => {
                post({
                    type: 'setup',
                    totalIterations: total,
                    seriesNames: baseSeriesNames(setup),
                    seedInfo: `seed ${opts.seed}`,
                });
            },
            // Cache the latest extra-state every iteration so onThinnedSample can read sampled scalars.
            onSampleState: (_h, extra) => { latestExtra = extra; },
            onThinnedSample: (h, logL, logPrior, iter) => {
                if (cancelled) return;
                post({ type: 'sample', iter, logL, logPrior, params: scalarsFromExtra(latestExtra, h) });
                if (iter > lastProgress + PROGRESS_EVERY) { post({ type: 'progress', iter, total }); lastProgress = iter; }
                // Update the fisheye activity EVERY thinned sample (a single move touches only a cell or
                // two, so we must diff every sample or the change is missed between MSA posts).  Cheap for
                // the small in-browser alignments; a per-column/row hash is the later optimisation.
                const cur = overviewMatrix(h, alphabet);
                ({ colActivity, rowActivity } = updateActivity(prevOverview?.matrix ?? null, cur.matrix, colActivity, rowActivity, ACTIVITY_DECAY));
                prevOverview = { matrix: cur.matrix };
                if (sampleCount % MSA_EVERY === 0) {
                    post({ type: 'msa', iter, msa: cur, newick: historyNewick(h), colActivity: colActivity.slice(), rowActivity: rowActivity.slice() });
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
        post({ type: 'error', message: String((err as Error)?.message ?? err) });
    }
};
