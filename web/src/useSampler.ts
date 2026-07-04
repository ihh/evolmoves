/**
 * useSampler.ts — the React hook that owns the in-browser MCMC Web Worker and accumulates the
 * live dashboard state.  `start(manifest)` spawns a fresh worker (terminating any prior one),
 * posts the built `RunManifest`, and folds each `FromWorker` message into `SamplerState`;
 * `cancel()` hard-terminates the worker and resets.  The worker is terminated on unmount.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import type { RunManifest } from '../../ts/evolbrew/manifest-builder';
import type { FromWorker, MsaSnapshot, RunSummary } from './sampler-protocol';

export type SamplerStatus = 'idle' | 'running' | 'done' | 'error';

export interface SamplerState {
    status: SamplerStatus;
    /** series name -> recorded values (logL, logPrior, tree length, MSA width, sampled params…). */
    series: Record<string, number[]>;
    /** latest MSA snapshot (a single O(1) snapshot, replaced each `msa` message). */
    msa: MsaSnapshot | null;
    progress: { iter: number; total: number };
    summary: RunSummary | null;
    error: string | null;
    seedInfo: string | null;
}

function initial(): SamplerState {
    return { status: 'idle', series: {}, msa: null, progress: { iter: 0, total: 0 }, summary: null, error: null, seedInfo: null };
}

/** Fold one worker message into the accumulated state (pure). */
function reduce(s: SamplerState, msg: FromWorker): SamplerState {
    switch (msg.type) {
        case 'setup': {
            const series: Record<string, number[]> = {};
            for (const n of msg.seriesNames) series[n] = [];
            return { ...s, status: 'running', series, progress: { iter: 0, total: msg.totalIterations }, seedInfo: msg.seedInfo };
        }
        case 'progress':
            return { ...s, progress: { iter: msg.iter, total: msg.total } };
        case 'sample': {
            const series = { ...s.series };
            const push = (name: string, v: number) => { series[name] = [...(series[name] ?? []), v]; };
            push('logL', msg.logL);
            push('logPrior', msg.logPrior);
            for (const [name, v] of Object.entries(msg.params)) push(name, v);
            return { ...s, series };
        }
        case 'msa':
            return { ...s, msa: msg.msa };
        case 'done':
            return { ...s, status: 'done', summary: msg.summary, progress: { iter: msg.summary.iterations, total: s.progress.total || msg.summary.iterations } };
        case 'error':
            return { ...s, status: 'error', error: msg.message };
        default:
            return s;
    }
}

export function useSampler() {
    const workerRef = useRef<Worker | null>(null);
    const [state, setState] = useState<SamplerState>(initial());

    const cancel = useCallback(() => {
        workerRef.current?.terminate();
        workerRef.current = null;
        setState(initial());
    }, []);

    const start = useCallback((manifest: RunManifest) => {
        workerRef.current?.terminate();                                  // re-run: kill any prior worker first
        setState({ ...initial(), status: 'running' });
        const w = new Worker(new URL('./sampler.worker.ts', import.meta.url), { type: 'module' });
        workerRef.current = w;
        w.onmessage = (e: MessageEvent<FromWorker>) => setState((s) => reduce(s, e.data));
        w.onerror = (e) => setState((s) => ({ ...s, status: 'error', error: e.message || 'Worker error.' }));
        w.postMessage({ type: 'start', manifest });
    }, []);

    useEffect(() => () => workerRef.current?.terminate(), []);          // cleanup on unmount
    return { ...state, start, cancel };
}
