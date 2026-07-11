/**
 * sampler.worker.ts — the in-browser MCMC Web Worker (EvolBrew Phase-2), EPOCH edition.
 *
 * A run is a CHAIN of fixed-size EPOCHS (`ts/ledger/epoch.ts`).  On `start` the worker initialises
 * the browser WASM kernel, reconstructs the run inputs + the base MCMC config from the app's built
 * `RunManifest`, builds a GENESIS checkpoint, and runs ONE epoch of N iterations — streaming setup /
 * per-sample scalars / a periodic MSA snapshot / consensus / a summary back to the main thread.  It
 * then RETAINS the checkpoint.  A `runMore` message runs ANOTHER epoch of N from that exact
 * `{ state, rngState }` position and APPENDS to the compounding trace — bit-exactly resumable, each
 * epoch a signed ledger block.  A `cancel` sets a cooperative flag (the hook also `terminate()`s).
 *
 * fs-free by construction: `buildAnalysisConfig` + `runEpoch`'s static import closure is
 * node-builtin-free (the checkpoint-store / leaf-annotations fs use is behind lazy `require`s never
 * reached here — no snapshotPath, no annotation file load).
 */
import { initBrowserWasm } from '../../ts/wasm/wasm-loader';
import { buildAnalysisConfig } from '../../ts/run-analysis';
import { wallClockShouldStop, combineShouldStop } from '../../ts/run-controls';
import { BuildMSA, type History } from '../../ts/history';
import { GetTreeNodes } from '../../ts/tree';
import { effectiveSampleSize, alignmentTraceESS, topologyTraceESSGuarded, distinctAlignmentCount } from '../../ts/diagnostics';
import { moveRegistry } from '../../ts/moves/move-registry';
import { moveClassOf, type MoveClass } from '../../ts/moves/move-descriptor';
import { sampleAncestralSequences } from '../../ts/ancestral';
import { seededRNG } from '../../ts/rng';
import { setGpuPolicy, forwardGpuEnabled } from '../../ts/gpu-policy';
import { setBrowserShaderSources } from '../../ts/webgpu/host';
import { wgslBundle, wgslBundleCount } from './wgsl-bundle';
import { enablePerfCounters, resetPerfCounters, getPerfBreakdown } from '../../ts/perf-counters';
import { resetTierUsage, summarizeTierUsage } from '../../ts/tier-usage';
import type { NodeSeqMap, Alphabet } from '../../ts/sequence';
import type { StateSlot } from '../../ts/priors';
import type { TKF92Params } from '../../ts/tkf';
import type { MCMCConfig } from '../../ts/mcmc-runner';
import { genesisCheckpoint, runEpoch, type LedgerCheckpoint } from '../../ts/ledger/epoch';
import type { LedgerTier } from '../../ts/ledger/block';
import { resolveRunInputs } from './sampler-inputs';
import { computeConsensus, liveSnapshot } from './data-input';
import type { ToWorker, FromWorker } from './sampler-protocol';

let cancelled = false;
const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);
const diag = (text: string) => { console.log('[EvolBrew worker]', text); post({ type: 'diag', text }); };

// ---- cooperative macrotask yield (Stop responsiveness) ----
// The runner's per-iteration loop is all-microtask (each move `await`s only WASM / resolved Promises),
// so it NEVER drains this worker's task queue — a Stop message posted from the main thread would sit
// undelivered until the whole epoch finished (making Stop feel "stuck" for thousands of iterations).
// `config.cooperativeYield` (wired below) does a MessageChannel round-trip that returns control to the
// event loop, letting the pending `cancel` task run (`cancelled = true`) so the runner's `shouldStop`
// breaks within a few iterations.  Throttled so the sample loop keeps its throughput between yields.
const YIELD_EVERY = 8;
let yieldTick = 0;
const yieldChannel = new MessageChannel();
let yieldResolve: (() => void) | null = null;
yieldChannel.port1.onmessage = () => { const r = yieldResolve; yieldResolve = null; r?.(); };
function macrotaskYield(): Promise<void> {
    return new Promise<void>((resolve) => { yieldResolve = resolve; yieldChannel.port2.postMessage(0); });
}
function cooperativeYield(): Promise<void> | void {
    if (cancelled) return;                              // already stopping — shouldStop will break now
    if (++yieldTick % YIELD_EVERY !== 0) return;        // most iters: no event-loop turn (keep throughput)
    return macrotaskYield();                            // drain the task queue → deliver a pending Stop
}

const BOIL_K = 4;                // ancestral "boil": independent exact posterior draws shipped per snapshot
const BOIL_CELL_CAP = 300_000;   // skip the boil (K→1) above ~this many node×col×K cells (data volume)

// Large / structural slots we never surface as a scalar trace series.
const SKIP_SLOTS = new Set(['tree.branchLengths']);
const FRIENDLY: Record<string, (string | null)[]> = {
    'indel.rates': ['λ', 'μ', 'r'],
    'codon.omega': ['ω'],
};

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
                if (lbl === null) return;
                const key = lbl ?? (v.length === 1 ? name : `${name}[${i}]`);
                out[key] = x;
            });
        }
    }
    return out;
}

// ---- persistent run state (survives across epochs so "Run N more" compounds the same chain) ----
let inited = false;
let checkpoint: LedgerCheckpoint | null = null;
let baseConfig: MCMCConfig | null = null;
let alphabet: Alphabet | null = null;
let params: TKF92Params | null = null;
let epochSize = 0;
/** The compounding thinned trace (sampled histories accumulated across every epoch) — fed to the
 *  posterior consensus, so "Run N more" refines the SAME consensus rather than resetting it. */
let accumHistories: History[] = [];
let accumScores: number[] = [];
/** Compounding per-series scalar trace (tree length + sampled model params), for the per-class
 *  ESS-per-second diagnostic (sampler-intent-redesign inc-4).  Parallel to `accumHistories`. */
let accumScalars: Record<string, number[]> = {};
/** Compounding wall-clock (ms) per move-type across epochs — the denominator of ESS-per-second. */
let accumWallMsByMove: Map<string, number> = new Map();
let latestExtra: Map<string, StateSlot> | undefined;
let cumulativeIter = 0;
let sampleCount = 0;
let lastLogL = Number.NaN;
// live-snapshot cadence (wall-clock, not iteration count — a slow device stays responsive).
let lastProgressMs = 0, lastSnapshotMs = 0, snapshotFloorMs = 700;
let runStartMs = 0, totalSnapMs = 0, lastPerfMs = 0;
const PROGRESS_MS = 200, PERF_MS = 5000;

/** Build the live snapshot (leaves + K ancestral-boil draws + tree layout) from the CURRENT state. */
function buildSnapshot(h: History): ReturnType<typeof liveSnapshot> {
    let draws: NodeSeqMap[] = [];
    try {
        const root = Math.max(...GetTreeNodes(h.tree));
        const K = GetTreeNodes(h.tree).size * BuildMSA(h).length * BOIL_K <= BOIL_CELL_CAP ? BOIL_K : 1;
        for (let k = 0; k < K; k++) draws.push(sampleAncestralSequences(h, params!.sub, root, seededRNG(0x5eed + k * 7919)));
    } catch { draws = []; }
    return liveSnapshot(h, alphabet!, draws[0], draws.length > 1 ? draws : undefined);
}

/** Per-iteration hook: cache extra + drive iter count AND the live snapshot on a wall-clock schedule. */
function onSampleState(h: History, extra: Map<string, StateSlot> | undefined): void {
    latestExtra = extra;
    cumulativeIter++;
    if (cancelled) return;
    const now = performance.now();
    if (!runStartMs) runStartMs = now;
    if (now - lastProgressMs > PROGRESS_MS) {
        post({ type: 'progress', iter: cumulativeIter, total: (checkpoint ? checkpoint.height + 1 : 1) * epochSize });
        lastProgressMs = now;
    }
    if (now - lastSnapshotMs > snapshotFloorMs) {
        const t0 = performance.now();
        post({ type: 'msa', iter: cumulativeIter, snapshot: buildSnapshot(h) });
        const buildMs = performance.now() - t0;
        totalSnapMs += buildMs;
        snapshotFloorMs = Math.max(700, buildMs * 3);
        lastSnapshotMs = performance.now();
    }
    if (now - lastPerfMs > PERF_MS) {
        const runMs = now - runStartMs;
        diag(`perf: ${cumulativeIter} iters · ${(1000 * cumulativeIter / Math.max(1, runMs)).toFixed(2)} iters/s · snapshot-build = ${(100 * totalSnapMs / Math.max(1, runMs)).toFixed(0)}% of worker`);
        const phases = getPerfBreakdown().map(p => `${p.label} ${(100 * p.ms / Math.max(1, runMs)).toFixed(0)}% (${p.n})`).join(' · ');
        if (phases) diag(`phases: ${phases}`);
        diag(`tiers: ${summarizeTierUsage()}`);
        lastPerfMs = now;
    }
}

/** Thinned samples feed the trace plots (recorded, statistically-thinned samples). */
function onThinnedSample(h: History, logL: number, logPrior: number, iter: number): void {
    if (cancelled) return;
    const scalars = scalarsFromExtra(latestExtra, h);
    post({ type: 'sample', iter: cumulativeIter, logL, logPrior, params: scalars });
    // Compound the scalar trace for the per-class ESS-per-second diagnostic (inc-4).
    for (const [name, v] of Object.entries(scalars)) (accumScalars[name] ??= []).push(v);
    sampleCount++;
    lastLogL = logL;
}

// Series that are NOT model parameters (they belong to other move classes / are structural).
const NON_PARAM_SCALARS = new Set(['tree length', 'MSA width']);

/**
 * Per-move-class ESS-per-second diagnostic (sampler-intent-redesign inc-4).  Combines the ALREADY-tracked
 * structure/scalar ESS on the compounding trace with the wall-clock spent per move class — purely a READOUT
 * (the sampler is untouched; the run is byte-identical whether or not this runs).  Structure classes use the
 * trace-ESS estimators; branch-length uses the tree-length scalar ESS; param uses the BOTTLENECK (min) ESS
 * over the sampled model-param scalars.  A class with no measurable ESS (frozen / too few samples) or no
 * wall-clock is simply omitted (the dashboard shows only the classes it can rate).
 */
function computeClassEss(): NonNullable<import('./sampler-protocol').RunSummary['classEss']> {
    const ess: Partial<Record<MoveClass, number>> = {};
    const wallSeconds: Partial<Record<MoveClass, number>> = {};
    // --- structure ESS (needs enough samples + a non-frozen quantity) ---
    if (accumHistories.length >= 4) {
        if (distinctAlignmentCount(accumHistories) > 1) {
            const a = alignmentTraceESS(accumHistories);
            if (Number.isFinite(a)) ess.alignment = a;
        }
        const t = topologyTraceESSGuarded(accumHistories);
        if (!t.frozen && Number.isFinite(t.ess)) ess.topology = t.ess;
    }
    // --- scalar ESS: branch-length (tree length) + param (bottleneck over sampled model params) ---
    const tl = accumScalars['tree length'];
    if (tl && tl.length >= 4) ess.branchLength = effectiveSampleSize(tl);
    const paramEss = Object.entries(accumScalars)
        .filter(([k, v]) => !NON_PARAM_SCALARS.has(k) && v.length >= 4)
        .map(([, v]) => effectiveSampleSize(v));
    if (paramEss.length > 0) ess.param = Math.min(...paramEss);
    // --- wall-clock per class (sum every move's cost into its class) ---
    for (const [move, ms] of accumWallMsByMove) {
        const d = moveRegistry[move];
        const cls: MoveClass | undefined = d ? moveClassOf(d) : (move === 'termOperator' ? 'param' : undefined);
        if (cls === undefined) continue;
        wallSeconds[cls] = (wallSeconds[cls] ?? 0) + ms / 1000;
    }
    return { ess, wallSeconds };
}

/** Decode + post the posterior consensus from the compounding trace (guarded: needs ≥ 2 samples). */
function postConsensus(): void {
    if (accumHistories.length < 2) return;
    try {
        const scores = accumScores.length === accumHistories.length ? accumScores : undefined;
        const c = computeConsensus(accumHistories, alphabet!, scores);
        post({
            type: 'results',
            consensusMsa: c.consensusMsa, consensusNewick: c.consensusNewick,
            annotatedNewick: c.annotatedNewick,
            sampledNewicks: c.sampledNewicks, sampledTreesTruncated: c.sampledTreesTruncated,
            meaScore: c.meaScore, mccScore: c.mccScore, nSamples: c.nSamples,
            columnReliabilities: c.columnReliabilities,
        });
    } catch (err) {
        console.warn('EvolBrew: consensus decode skipped:', err);
    }
}

/** Run ONE epoch from the retained checkpoint, compound the trace, post consensus + done. */
async function runOneEpoch(): Promise<void> {
    if (!checkpoint || !baseConfig || !alphabet) throw new Error('runOneEpoch: no checkpoint (start first).');
    diag(`epoch ${checkpoint.height + 1}: ${epochSize} iters from height ${checkpoint.height}`);
    const { checkpoint: next, result } = await runEpoch(checkpoint, baseConfig, alphabet);
    checkpoint = next;
    // Compound the thinned trace across epochs (the consensus refines rather than resets).
    for (const s of result.sampledHistories) accumHistories.push(s);
    for (const s of result.logLikelihoodThinned) accumScores.push(s);
    if (result.logLikelihoods.length > 0) lastLogL = result.logLikelihoods[result.logLikelihoods.length - 1];
    // Compound the per-move wall-clock (ms) across epochs — the ESS-per-second denominator (inc-4).
    for (const [move, w] of result.trace.wallClockByMoveType) {
        accumWallMsByMove.set(move, (accumWallMsByMove.get(move) ?? 0) + w.sumMs);
    }

    postConsensus();
    post({
        type: 'done',
        summary: {
            iterations: cumulativeIter,
            samples: sampleCount,
            finalLogL: lastLogL,
            acceptance: Object.fromEntries(result.trace.acceptanceRates),
            stoppedReason: result.stoppedReason,
            epochSize,
            epochIter: checkpoint.epochIter ?? 0,   // progress into the current epoch (0 at a boundary) → drives
                                                    // the "Run (N − epochIter) more" label after a mid-epoch stop
            chainHeight: checkpoint.height,
            blockHash: checkpoint.blockHash,
            chainId: checkpoint.chainId,
            tier: checkpoint.tier,
            latestBlock: checkpoint.blocks[checkpoint.blocks.length - 1],   // newest epoch's claim → main thread signs + posts
            classEss: computeClassEss(),                                    // per-class ESS-per-second diagnostic (inc-4)
        },
    });
}

/** One-time WASM init + backend probe (idempotent — subsequent epochs skip it). */
async function ensureInit(gpuPolicy: string | undefined): Promise<void> {
    if (inited) return;
    // Inject the bundled WGSL sources BEFORE any GPU dispatch — the browser has no
    // filesystem and must not fetch shaders at runtime (base-path-fragile under /evolmoves/).
    setBrowserShaderSources(wgslBundle);
    setGpuPolicy((gpuPolicy as 'both' | 'neither') ?? 'both');
    enablePerfCounters(true); resetPerfCounters(); resetTierUsage();
    diag(`worker start · gpuPolicy=${gpuPolicy ?? 'both'} · wgsl=${wgslBundleCount} shaders · ${navigator.userAgent}`);
    try {
        const wasmUrl = new URL('../../rust/pkg-web/evolmoves_bg.wasm', import.meta.url).href;
        const r = await fetch(wasmUrl, { method: 'GET' });
        diag(`wasm probe: HTTP ${r.status} · type=${r.headers.get('content-type')} · ${wasmUrl}`);
    } catch (pe) { diag(`wasm probe FAILED: ${(pe as Error)?.message}`); }
    diag('initBrowserWasm: start');
    try { await initBrowserWasm(); diag('initBrowserWasm: OK'); }
    catch (ie) { diag(`initBrowserWasm: FAILED — ${(ie as Error)?.message}`); throw ie; }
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
    inited = true;
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
    const msg = e.data;
    if (msg.type === 'cancel') { cancelled = true; return; }

    if (msg.type === 'runMore') {
        // Resume the SAME chain: run one more epoch of N, appending to the compounding trace.
        try {
            if (!checkpoint) { post({ type: 'error', message: 'No checkpoint to resume — start a run first.' }); return; }
            cancelled = false;   // a fresh user-initiated epoch (clears any prior cooperative stop)
            await runOneEpoch();
        } catch (err) {
            post({ type: 'error', message: String((err as Error)?.message ?? err), stack: (err as Error)?.stack });
        }
        return;
    }

    if (msg.type !== 'start') return;
    try {
        const gpuPolicy = msg.gpuPolicy ?? 'both';
        await ensureInit(gpuPolicy);

        // Fresh chain — reset the compounding state.
        cancelled = false;
        checkpoint = null; accumHistories = []; accumScores = [];
        accumScalars = {}; accumWallMsByMove = new Map();
        cumulativeIter = 0; sampleCount = 0; lastLogL = Number.NaN;
        lastProgressMs = 0; lastSnapshotMs = 0; snapshotFloorMs = 700; runStartMs = 0; totalSnapMs = 0; lastPerfMs = 0;

        const inputs = resolveRunInputs(msg.manifest);
        diag('resolveRunInputs: OK');
        alphabet = inputs.alphabet;
        params = inputs.params;
        const opts = inputs.opts;
        epochSize = Number(opts.iterations);
        const seed = Number(opts.seed);
        // Bit-exact audit tier only on the deterministic CPU/WASM backend; GPU (f32) is statistical.
        const tier: LedgerTier = gpuPolicy === 'neither' ? 'wasm-f64' : 'gpu-f32';
        diag(`forwardMemoryBudget = ${JSON.stringify((opts as Record<string, unknown>).forwardMemoryBudget)}`);

        // Build the base MCMC config (registers terms, seeds owned state, computes the initial LL).
        const setup = await buildAnalysisConfig(inputs.initialHistory, params, alphabet, opts, {}, {
            log: () => { /* browser: swallow stderr-style announces */ },
            fail: () => { throw new Error('This configuration failed option validation and cannot run in the browser.'); },
            onSetup: () => {
                diag('onSetup: reached (initial likelihood computed)');
                post({ type: 'setup', totalIterations: epochSize, seriesNames: ['logL', 'logPrior', 'tree length', 'MSA width'], seedInfo: `seed ${seed}` });
            },
            onSampleState,
            onThinnedSample,
            // The kernel owns no clock (ts/run-controls.ts): the Stop button (cancel) AND the
            // wall-clock cap both arrive through `shouldStop`.  Honour the panel's `maxSeconds`
            // field, defaulting to the old 1800s safety cap when unset.
            shouldStop: combineShouldStop(
                () => cancelled,
                wallClockShouldStop(Number((opts as Record<string, unknown>).maxSeconds) || 1800),
            ),
            // Makes the Stop button responsive: yields to the event loop so the `cancel` message is
            // delivered mid-run (an all-microtask loop otherwise starves it).  See the note at top.
            cooperativeYield,
        });
        baseConfig = setup.config;

        // Genesis checkpoint anchors on H(M) (the manifest) + H(genesis state); each epoch is a block.
        checkpoint = genesisCheckpoint({
            manifest: msg.manifest, epochSize, seed, tier,
            initialHistory: setup.initialHistory,
            initialExtra: setup.resumeExtra as Map<string, StateSlot> | undefined,
            chainId: String(seed),
        });

        diag(`runEpoch: starting (epoch size ${epochSize})`);
        await runOneEpoch();
    } catch (err) {
        post({ type: 'error', message: String((err as Error)?.message ?? err), stack: (err as Error)?.stack });
    }
};
