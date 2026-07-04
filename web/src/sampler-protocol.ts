/**
 * sampler-protocol.ts — the message types shared by the in-browser MCMC Worker
 * (`sampler.worker.ts`) and the hook that owns it (`useSampler.ts`).  ONE source
 * of truth so the two sides can never drift.  All messages are discriminated on
 * `type` and are structured-cloneable (they cross the Worker boundary).
 *
 * `RunManifest` is the app's `built.manifest` — the same self-contained manifest
 * `evolmoves launch` runs, carrying inline `inputData` (prepared Stockholm) so the
 * browser needs no filesystem.
 */
import type { RunManifest } from '../../ts/evolbrew/manifest-builder';

// ---- main -> worker ----
export type ToWorker =
    | { type: 'start'; manifest: RunManifest }   // the app's built.manifest (JSON, structured-cloneable)
    | { type: 'cancel' };                         // best-effort; the hook also terminate()s

// ---- worker -> main ----

/** MsaOverview props (== web/src/panels/MsaOverview.tsx): rows = leaves, cols = alignment
 *  columns, `matrix[r][c]` = residue code (≥0) or -1 for a gap; `symbols[code]` = char. */
export interface MsaSnapshot {
    names: string[];
    symbols: string[];
    matrix: number[][];
}

/** One thinned sample's scalar values.  `logL`/`logPrior` are always present; the rest
 *  are auto-discovered small RealArray/number extra slots (see the worker's `scalarsFromExtra`).
 *  Keyed by display-series name (e.g. "λ", "tree length"). */
export interface SampleMsg {
    type: 'sample';
    iter: number;                     // runner iteration index of this thinned record
    logL: number;
    logPrior: number;
    params: Record<string, number>;   // e.g. { "λ": .., "tree length": .., "MSA width": .. }
}

export type FromWorker =
    | { type: 'setup'; totalIterations: number; seriesNames: string[]; seedInfo: string; initialLogL?: number }
    | { type: 'progress'; iter: number; total: number }
    | SampleMsg
    | { type: 'msa'; iter: number; msa: MsaSnapshot; newick: string }
    | { type: 'done'; summary: RunSummary }
    | { type: 'error'; message: string };

export interface RunSummary {
    iterations: number;              // iterations actually run (may be < total on ESS auto-stop / cancel)
    samples: number;                 // thinned post-burn-in records emitted
    finalLogL: number;
    acceptance: Record<string, { accepted: number; proposed: number }>; // from MCMCResult.trace.acceptanceRates
    stoppedReason?: string;          // MCMCResult.stoppedReason if any
}
