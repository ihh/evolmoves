/**
 * Tool-adapter contract (F4.5) — one adapter per phylogenetics tool.
 *
 * An adapter turns the shared `BenchmarkCase` into that tool's concrete inputs (config files + a run
 * command) and declares which of its trace-log columns carry the shared quantities.  The harness owns
 * everything else — running the command (timed), parsing the Tracer-format log, and computing ESS/s +
 * consistency — so adding a tool is exactly: implement this interface + drop a fixture log for the tests.
 */

import type { BenchmarkCase, SharedQuantity } from './spec';

export interface EmitResult {
    /** Files to write into the run directory, keyed by RELATIVE filename → contents. */
    files: Record<string, string>;
    /** Shell command(s) to run IN the run directory, in order (the last produces `logFile`). */
    commands: string[];
    /** The Tracer-format trace log the run writes, relative to the run directory. */
    logFile: string;
    /** shared quantity → this tool's column name in `logFile` (only the ones the tool reports). */
    columnMap: Partial<Record<SharedQuantity, string>>;
    /** Human notes surfaced in the report (e.g. "GY94 ω not logged by this tool"). */
    notes?: string[];
}

export interface ToolAdapter {
    /** Stable tool id — the report/row key (`evolmoves` | `beast2` | `revbayes` | `baliphy`). */
    readonly name: string;
    /** Display name for reports. */
    readonly displayName: string;
    /**
     * What ONE of this tool's MCMC "iterations" is.  Tools disagree wildly (a single proposal vs a full
     * sweep over every move), so per-iteration figures are NOT comparable across tools without this — the
     * report prints it next to every per-iteration number.  See
     * doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md.
     */
    readonly iterationUnit: string;
    /**
     * Whether this tool CAN run the case at all (independent of whether the binary is installed).
     * BEAST2/RevBayes cannot co-sample the alignment, so they return false for `fixedAlignment:false`.
     */
    appliesTo(c: BenchmarkCase): boolean;
    /** Detect the installed binary (name/path) — used by the runner to run-vs-emit-only. */
    binaryCandidates(): string[];
    /** Render the case into this tool's inputs. Throws if the case uses a feature the adapter can't emit. */
    emit(c: BenchmarkCase, ctx: EmitContext): EmitResult;
}

export interface EmitContext {
    /** Absolute path to the input alignment (resolved from the case's `data`). */
    dataAbsPath: string;
    /** Basename to use for outputs (== case name). */
    runName: string;
    /** The alignment rows (name → gapped sequence string) — for tools that EMBED the alignment in their
     *  config (BEAST2 XML `<sequence>` blocks). Tools that read the file directly (RevBayes, BAli-Phy,
     *  EvolMoves) ignore this and use `dataAbsPath`. */
    sequences: Array<{ name: string; seq: string }>;
}

/** The shared quantities we ATTEMPT to compare — a tool need not report all of them. */
export const COMPARED_QUANTITIES: SharedQuantity[] = [
    'posterior', 'likelihood', 'prior', 'treeLength', 'treeHeight', 'kappa', 'gammaShape', 'omega',
];
