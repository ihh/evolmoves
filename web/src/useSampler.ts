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
import type { FromWorker, MsaSnapshot, RunSummary, ResultsMsg } from './sampler-protocol';

export type SamplerStatus = 'idle' | 'running' | 'done' | 'error';

/** Per-series display budget: at most this many plotted points; beyond it the buffer is halved
 *  (every other point dropped, stride doubled), so a 10-iteration or a 10-million-iteration run both
 *  plot ≤ MAX_POINTS points. */
const MAX_POINTS = 1500;

export interface SamplerState {
    status: SamplerStatus;
    /** series name -> recorded values (logL, logPrior, tree length, MSA width, sampled params…),
     *  strided-downsampled to ≤ MAX_POINTS points. */
    series: Record<string, number[]>;
    /** latest MSA snapshot (a single O(1) snapshot, replaced each `msa` message). */
    msa: MsaSnapshot | null;
    /** per-column recency-of-change activity for the live MSA fisheye (replaced each `msa` message). */
    colActivity: number[] | null;
    /** per-row recency-of-change activity for the live MSA fisheye (replaced each `msa` message). */
    rowActivity: number[] | null;
    /** latest sampled tree as Newick (for the live tree glyph), replaced each `msa` message. */
    newick: string | null;
    progress: { iter: number; total: number };
    summary: RunSummary | null;
    /** post-run consensus (MEA alignment + MCC tree); null until a completed/stopped run decodes it. */
    results: ResultsMsg | null;
    error: string | null;
    seedInfo: string | null;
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
    const progressRef = useRef<{ iter: number; total: number }>({ iter: 0, total: 0 });
    const msaRef = useRef<MsaSnapshot | null>(null);
    const colActivityRef = useRef<number[] | null>(null);
    const rowActivityRef = useRef<number[] | null>(null);
    const newickRef = useRef<string | null>(null);
    const stopFallbackRef = useRef<number | null>(null);
    // Rare/terminal state is ordinary React state.
    const [meta, setMeta] = useState<{ status: SamplerStatus; summary: RunSummary | null; results: ResultsMsg | null; error: string | null; seedInfo: string | null }>(
        { status: 'idle', summary: null, results: null, error: null, seedInfo: null });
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
        progressRef.current = { iter: 0, total: 0 };
        msaRef.current = null;
        colActivityRef.current = null;
        rowActivityRef.current = null;
        newickRef.current = null;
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
                    teardown();
                    setMeta((m) => (m.status === 'running' ? { ...m, status: 'done' } : m));
                    setTick((t) => t + 1);
                }
            }, 8000);
        }
    }, [teardown]);

    const start = useCallback((manifest: RunManifest) => {
        teardown();                                           // re-run: kill any prior worker + pending frame first
        resetLive();
        setMeta({ status: 'running', summary: null, results: null, error: null, seedInfo: null });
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
                    setMeta((m) => ({ ...m, status: 'running', seedInfo: msg.seedInfo }));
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
                    scheduleRender();
                    break;
                }
                case 'msa':
                    msaRef.current = msg.msa;
                    colActivityRef.current = msg.colActivity;
                    rowActivityRef.current = msg.rowActivity;
                    newickRef.current = msg.newick;
                    scheduleRender();
                    break;
                case 'results':
                    setMeta((m) => ({ ...m, results: msg }));
                    setTick((t) => t + 1);
                    break;
                case 'done':
                    progressRef.current = { iter: msg.summary.iterations, total: progressRef.current.total || msg.summary.iterations };
                    teardown();                               // finished — free the worker (holds the whole kernel graph)
                    setMeta((m) => ({ ...m, status: 'done', summary: msg.summary }));
                    setTick((t) => t + 1);
                    break;
                case 'error':
                    teardown();
                    setMeta((m) => ({ ...m, status: 'error', error: msg.message }));
                    setTick((t) => t + 1);
                    break;
            }
        };
        w.onerror = (e) => {
            if (workerRef.current !== w) return;
            teardown();
            setMeta((m) => ({ ...m, status: 'error', error: e.message || 'Worker error.' }));
            setTick((t) => t + 1);
        };
        w.postMessage({ type: 'start', manifest });
    }, [teardown, resetLive, scheduleRender]);

    useEffect(() => teardown, [teardown]);                    // cleanup on unmount

    const series: Record<string, number[]> = {};
    for (const [k, s] of Object.entries(seriesRef.current)) series[k] = s.points;
    return {
        status: meta.status, series, msa: msaRef.current, colActivity: colActivityRef.current, rowActivity: rowActivityRef.current,
        newick: newickRef.current, progress: progressRef.current,
        summary: meta.summary, results: meta.results, error: meta.error, seedInfo: meta.seedInfo, start, stop,
    };
}
