/**
 * useSampler.ts — the React hook that owns the in-browser MCMC Web Worker and accumulates the
 * live dashboard state.  `start(manifest)` spawns a fresh worker (terminating any prior one),
 * posts the built `RunManifest`, and folds each `FromWorker` message in; `cancel()` posts a
 * cooperative cancel then hard-terminates.  The worker is terminated on unmount / done / error.
 *
 * PERF (why the live trace is O(N), not O(N²)): the naive `series[name] = [...series[name], v]`
 * spread-copies the whole growing array every sample (Σk = O(S²)), and a React render per sample
 * makes every TracePlot re-sort its full history.  Instead we keep each series in a REF as a
 * bounded, strided buffer — appended in place (O(1)) and halved (drop every other point, double the
 * stride) once it hits {@link MAX_POINTS}, so both memory and per-render work stay flat regardless of
 * run length — and coalesce renders with requestAnimationFrame so the plot repaints per frame, not
 * per sample.  Terminal/rare messages (setup/done/error) use immediate state; the high-rate ones
 * (sample/progress/msa) mutate refs + schedule a frame.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import type { RunManifest } from '../../ts/evolbrew/manifest-builder';
import type { GpuPolicy } from '../../ts/gpu-policy';
import type { FromWorker, LiveSnapshot, RunSummary, ResultsMsg, TraceRecord } from './sampler-protocol';
import { postEpochToLedger } from './ledger/post-epoch';
import { contributorPublicKeyHex } from './ledger/contributor-key';
import { recordOwnedChain } from './ledger/owned-chains';
import { initLedgerState, applyEpochResult, applyEpochError, type LedgerRunState } from './ledger/ledger-state';

export type SamplerStatus = 'idle' | 'running' | 'done' | 'error';

/** Per-series display budget: at most this many plotted points; beyond it the buffer is halved
 *  (every other point dropped, stride doubled), so a 10-iteration or a 10-million-iteration run both
 *  plot ≤ MAX_POINTS points. */
const MAX_POINTS = 1500;

/** Cap on the FULL (unstrided) trace kept for the Results view's faithful diagnostics + `.log` export.
 *  Past this the oldest records are dropped (a running window) and `traceTruncated` is set, so the
 *  Results view labels the export honestly rather than growing memory without bound on a very long run. */
const MAX_TRACE_RECORDS = 200_000;

export interface SamplerState {
    status: SamplerStatus;
    /** True when the worker had to be terminated without returning a checkpoint. */
    hardStopped?: boolean;
    /** series name -> recorded values (logL, logPrior, tree length, MSA width, sampled params…),
     *  strided-downsampled to ≤ MAX_POINTS points. */
    series: Record<string, number[]>;
    /** The FULL (unstrided) thinned trace — one record per emitted sample, compounding across epochs.
     *  Distinct from `series` (which is strided for the live plots): the Results view reads this so ESS,
     *  burn-in and the Tracer `.log` are faithful.  Windowed at {@link MAX_TRACE_RECORDS}. */
    trace: TraceRecord[];
    /** true iff `trace` dropped its oldest records (exceeded the window) — a truncated `.log`. */
    traceTruncated: boolean;
    /** latest live history snapshot (leaves + ancestral rows + shared tree layout), replaced each `msa` message. */
    snapshot: LiveSnapshot | null;
    progress: { iter: number; total: number };
    summary: RunSummary | null;
    /** post-run consensus (MEA alignment + MCC tree); null until a completed/stopped run decodes it. */
    results: ResultsMsg | null;
    error: string | null;
    /** worker error stack, if any (copyable prod diagnostics). */
    errorStack: string | null;
    /** worker debug breadcrumbs since the run started (copyable prod diagnostics). */
    diagnostics: string[];
    seedInfo: string | null;
    /** live crowdsourcing-ledger status when this run is contributing (opt-in); null otherwise. */
    ledger: LedgerRunState | null;
}

interface Series { points: number[]; stride: number; seen: number; }
function pushStrided(s: Series, v: number): void {
    s.seen++;
    if (s.seen % s.stride !== 0) return;                 // keep only every stride-th sample
    s.points.push(v);
    if (s.points.length >= MAX_POINTS) {                 // full: drop every other point, halve the rate
        s.points = s.points.filter((_, i) => i % 2 === 0);
        s.stride *= 2;
    }
}

export function useSampler() {
    const workerRef = useRef<Worker | null>(null);
    const rafRef = useRef<number | null>(null);
    // Live, high-rate state lives in refs (mutated in place) and is surfaced via a throttled tick.
    const seriesRef = useRef<Record<string, Series>>({});
    // The full unstrided trace (Results-view diagnostics + `.log` export), windowed at MAX_TRACE_RECORDS.
    const traceRef = useRef<TraceRecord[]>([]);
    const traceTruncatedRef = useRef(false);
    const progressRef = useRef<{ iter: number; total: number }>({ iter: 0, total: 0 });
    const snapshotRef = useRef<LiveSnapshot | null>(null);
    const stopFallbackRef = useRef<number | null>(null);
    const hardStoppedRef = useRef(false);
    const diagRef = useRef<string[]>([]);
    // Optional ledger posting: when a ledger URL is configured, each completed epoch's block is signed +
    // posted to the crowdsourcing ledger (fire-and-forget; failures never touch the local trace).
    const manifestRef = useRef<RunManifest | null>(null);
    const ledgerUrlRef = useRef<string | undefined>(undefined);
    // Rare/terminal state is ordinary React state.
    const [meta, setMeta] = useState<{ status: SamplerStatus; summary: RunSummary | null; results: ResultsMsg | null; error: string | null; errorStack: string | null; seedInfo: string | null; epochSize: number }>(
        { status: 'idle', summary: null, results: null, error: null, errorStack: null, seedInfo: null, epochSize: 0 });
    // Opt-in crowdsourcing-ledger status (null unless this run is contributing).
    const [ledger, setLedger] = useState<LedgerRunState | null>(null);
    const [, setTick] = useState(0);

    const scheduleRender = useCallback(() => {
        if (rafRef.current != null) return;
        rafRef.current = requestAnimationFrame(() => { rafRef.current = null; setTick((t) => t + 1); });
    }, []);

    const teardown = useCallback(() => {
        workerRef.current?.terminate();
        workerRef.current = null;
        if (rafRef.current != null) { cancelAnimationFrame(rafRef.current); rafRef.current = null; }
        if (stopFallbackRef.current != null) { clearTimeout(stopFallbackRef.current); stopFallbackRef.current = null; }
    }, []);

    const resetLive = useCallback(() => {
        seriesRef.current = {};
        traceRef.current = [];
        traceTruncatedRef.current = false;
        progressRef.current = { iter: 0, total: 0 };
        snapshotRef.current = null;
        diagRef.current = [];
        hardStoppedRef.current = false;
    }, []);

    // Stop (do NOT discard): a partially-completed run is still a valid, shorter sample.  Ask the worker to
    // halt COOPERATIVELY — its runner breaks + RETURNS NORMALLY, decodes the posterior consensus on the
    // partial trace, and posts 'results' + 'done' (which tears down here + keeps the trace on screen).  Do
    // NOT hard-terminate now — that would discard the trace before the consensus decode.  Fallback: if the
    // worker doesn't respond in ~8 s (stuck in one long uninterruptible WASM call), force it so the UI never
    // hangs.  A fresh start() resets everything.
    const stop = useCallback(() => {
        const w = workerRef.current;
        if (!w) return;
        w.postMessage({ type: 'cancel' });
        if (stopFallbackRef.current == null) {
            stopFallbackRef.current = window.setTimeout(() => {
                stopFallbackRef.current = null;
                if (workerRef.current === w) {
                    hardStoppedRef.current = true;
                    teardown();
                    setMeta((m) => (m.status === 'running' ? { ...m, status: 'done' } : m));
                    setTick((t) => t + 1);
                }
            }, 8000);
        }
    }, [teardown]);

    // "Run N more": resume the SAME chain by running one more epoch of N from the worker's retained
    // checkpoint (the trace compounds).  Only valid on a live worker that has already finished a run.
    const runMore = useCallback(() => {
        const w = workerRef.current;
        if (!w) return;                                      // no live worker (hard-stopped / never started)
        setMeta((m) => ({ ...m, status: 'running' }));
        setTick((t) => t + 1);
        w.postMessage({ type: 'runMore' });
    }, []);

    // "Reset": return to the pre-run config state.  Tears down the (retained) worker, clears the live
    // trace, and drops status back to 'idle' — so the config inputs unfreeze, the dashboard/results
    // disappear, and the Reset control itself (only shown while 'done') goes away.  Does NOT re-run.
    const reset = useCallback(() => {
        teardown();
        resetLive();
        setLedger(null);
        setMeta({ status: 'idle', summary: null, results: null, error: null, errorStack: null, seedInfo: null, epochSize: 0 });
        setTick((t) => t + 1);
    }, [teardown, resetLive]);

    const start = useCallback((manifest: RunManifest, gpuPolicy?: GpuPolicy, ledgerUrl?: string) => {
        teardown();                                           // re-run: kill any prior worker + pending frame first
        resetLive();
        manifestRef.current = manifest;
        ledgerUrlRef.current = ledgerUrl;
        // Contributing run: seed the ledger status (contributor id known immediately; chain/URLs fill in
        // as epochs post).  Non-contributing runs clear it (null ⇒ no ledger panel, byte-identical run).
        setLedger(ledgerUrl ? initLedgerState(ledgerUrl, contributorPublicKeyHex()) : null);
        setMeta({ status: 'running', summary: null, results: null, error: null, errorStack: null, seedInfo: null, epochSize: 0 });
        setTick((t) => t + 1);
        const w = new Worker(new URL('./sampler.worker.ts', import.meta.url), { type: 'module' });
        workerRef.current = w;
        w.onmessage = (e: MessageEvent<FromWorker>) => {
            if (workerRef.current !== w) return;              // stale message from a terminated prior run — ignore
            const msg = e.data;
            switch (msg.type) {
                case 'setup':
                    for (const n of msg.seriesNames) seriesRef.current[n] = { points: [], stride: 1, seen: 0 };
                    progressRef.current = { iter: 0, total: msg.totalIterations };
                    // `epochSize` (= configured chain length N) is captured HERE so the "Run N more" label is
                    // always correct — even on the hard-stop fallback path, which never delivers a summary.
                    setMeta((m) => ({ ...m, status: 'running', seedInfo: msg.seedInfo, epochSize: msg.totalIterations }));
                    scheduleRender();
                    break;
                case 'progress':
                    progressRef.current = { iter: msg.iter, total: msg.total };
                    scheduleRender();
                    break;
                case 'sample': {
                    const s = seriesRef.current;
                    const put = (name: string, v: number) => pushStrided((s[name] ??= { points: [], stride: 1, seen: 0 }), v);
                    put('logL', msg.logL);
                    put('logPrior', msg.logPrior);
                    for (const [name, v] of Object.entries(msg.params)) put(name, v);
                    // Keep the FULL record for the Results view (unstrided): ESS / burn-in / `.log` need it.
                    const t = traceRef.current;
                    t.push({ sample: msg.iter, logL: msg.logL, logPrior: msg.logPrior, params: msg.params });
                    if (t.length > MAX_TRACE_RECORDS) { t.shift(); traceTruncatedRef.current = true; }
                    scheduleRender();
                    break;
                }
                case 'msa':
                    snapshotRef.current = msg.snapshot;
                    scheduleRender();
                    break;
                case 'results':
                    setMeta((m) => ({ ...m, results: msg }));
                    setTick((t) => t + 1);
                    break;
                case 'done':
                    progressRef.current = { iter: msg.summary.iterations, total: progressRef.current.total || msg.summary.iterations };
                    // Epoch model: KEEP the worker alive so "Run N more" can resume the SAME chain from
                    // its retained checkpoint (bit-exactly).  The worker is freed on a fresh start /
                    // restart / unmount / error instead.  (It holds the whole kernel graph — the cost of
                    // resumability.)
                    if (stopFallbackRef.current != null) { clearTimeout(stopFallbackRef.current); stopFallbackRef.current = null; }
                    setMeta((m) => ({ ...m, status: 'done', summary: msg.summary }));
                    setTick((t) => t + 1);
                    // Post this epoch's block to the ledger (opt-in, fire-and-forget).  Purely a sink:
                    // the sampling trajectory is untouched, and any ledger failure only updates status.
                    if (ledgerUrlRef.current && manifestRef.current && msg.summary.latestBlock) {
                        const m = manifestRef.current;
                        const summary = msg.summary;
                        postEpochToLedger(ledgerUrlRef.current, JSON.stringify(m), m.options, summary.latestBlock!)
                            .then((r) => {
                                // Track this as a chain we own (our key submitted its manifest), so the Admin
                                // view can list + administer it across sessions on this device. Keyed by the
                                // manifest hash; refreshes the capability URLs as they come back.
                                if (r.posted && summary.latestBlock) {
                                    recordOwnedChain({ manifestId: summary.latestBlock.manifestHash, dataUrl: r.dataUrl, boardUrl: r.boardUrl, createdAt: Date.now() });
                                }
                                setLedger((prev) => (prev ? applyEpochResult(prev, summary.chainId, summary.chainHeight, r) : prev));
                                diagRef.current.push(`[ledger] epoch ${summary.chainHeight}: ${r.declined ? 'declined' : r.status}`);
                                setTick((t) => t + 1);
                            })
                            .catch((e) => {
                                setLedger((prev) => (prev ? applyEpochError(prev, e) : prev));
                                diagRef.current.push(`[ledger] post failed: ${String(e)}`);
                                setTick((t) => t + 1);
                            });
                    }
                    break;
                case 'diag':
                    diagRef.current.push(msg.text);
                    scheduleRender();
                    break;
                case 'error':
                    teardown();
                    setMeta((m) => ({ ...m, status: 'error', error: msg.message, errorStack: msg.stack ?? null }));
                    setTick((t) => t + 1);
                    break;
            }
        };
        w.onerror = (e) => {
            if (workerRef.current !== w) return;
            teardown();
            // A worker MODULE-LOAD failure (a bad import / bundle error) fires onerror with NO useful detail on
            // iOS WebKit — empty message, undefined filename/lineno.  Distinguish it from a run error and surface
            // whatever IS available: `e.error` sometimes carries the real Error (with a stack); `e.filename:lineno`
            // when it's a runtime throw.  (0 breadcrumbs + this branch ⇒ the worker never ran = a load failure.)
            const err = (e as ErrorEvent).error as Error | undefined;
            const loc = e.filename ? `${e.filename}:${e.lineno}:${e.colno}` : '';
            const msg = e.message || err?.message
                || 'Worker failed to LOAD (a bundle/deploy error, not a run error). See the browser console for the failing import/module.';
            setMeta((m) => ({ ...m, status: 'error', error: msg, errorStack: err?.stack || loc || null }));
            setTick((t) => t + 1);
        };
        w.onmessageerror = () => {
            if (workerRef.current !== w) return;
            teardown();
            setMeta((m) => ({ ...m, status: 'error', error: 'Worker message could not be deserialised.', errorStack: null }));
            setTick((t) => t + 1);
        };
        w.postMessage({ type: 'start', manifest, gpuPolicy });
    }, [teardown, resetLive, scheduleRender]);

    useEffect(() => teardown, [teardown]);                    // cleanup on unmount

    const series: Record<string, number[]> = {};
    for (const [k, s] of Object.entries(seriesRef.current)) series[k] = s.points;
    return {
        status: meta.status, series, trace: traceRef.current, traceTruncated: traceTruncatedRef.current,
        snapshot: snapshotRef.current,
        progress: progressRef.current, diagnostics: diagRef.current, errorStack: meta.errorStack,
        summary: meta.summary, results: meta.results, error: meta.error, seedInfo: meta.seedInfo, ledger,
        // Configured chain length N (captured at setup) — the "Run N more" label reads this so it is
        // always correct, even on the hard-stop fallback (which posts no summary).
        epochSize: meta.summary?.epochSize ?? meta.epochSize,
        canContinue: meta.status === 'done' && workerRef.current !== null,
        hardStopped: hardStoppedRef.current,
        start, stop, runMore, reset,
    };
}

/** The full return shape of {@link useSampler} — the object App threads to the dashboard + Results view. */
export type Sampler = ReturnType<typeof useSampler>;
