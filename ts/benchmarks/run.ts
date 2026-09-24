/**
 * Cross-tool benchmark runner (F4.5) — the driver that ties spec → adapters → metrics → report.
 *
 * For a `BenchmarkCase` and a set of `ToolAdapter`s it: emits each tool's config into a run directory,
 * runs the tools whose binary is installed (timing the wall clock), parses each Tracer-format log, and
 * computes the two comparisons — ESS/second (performance) and pairwise posterior consistency.  A tool
 * that doesn't apply (BEAST on a joint-alignment case) or isn't installed gets its config emitted and is
 * reported as SKIPPED, so the same case can be prepared on this box and run on another.
 *
 * The command-runner is INJECTED (`RunCommand`) so tests drive EvolMoves for real (via the tsx CLI) while
 * treating absent tools as skipped, with no global installs.
 */

import * as fs from 'fs';
import * as path from 'path';
import type { BenchmarkCase } from './spec';
import { validateCase } from './spec';
import type { ToolAdapter, EmitResult, EmitContext } from './adapter';
import { COMPARED_QUANTITIES } from './adapter';
import { parseTracerLog, burnedInValues } from './tracer-log';
import { columnStats, essPerSecond, consistencyAcrossTools, type ConsistencyPair } from './metrics';

/** Minimal FASTA reader (name → gapped sequence) — the harness embeds these for tools that need them
 *  (BEAST2 XML). Stockholm/other formats are out of scope for v1; convert to FASTA first. */
export function readFastaRows(text: string): Array<{ name: string; seq: string }> {
    const rows: Array<{ name: string; seq: string }> = [];
    let cur: { name: string; seq: string } | undefined;
    for (const line of text.split(/\r?\n/)) {
        if (line.startsWith('>')) { cur = { name: line.slice(1).trim().split(/\s+/)[0], seq: '' }; rows.push(cur); }
        else if (cur) cur.seq += line.trim();
    }
    return rows.filter((r) => r.seq.length > 0);
}

/** Run one tool's commands in `dir`; resolve wall-clock seconds, or throw on non-zero exit. */
export type RunCommand = (dir: string, commands: string[]) => Promise<{ wallSeconds: number }>;

/** How the runner obtains a runnable invocation for a tool's `{PLACEHOLDER}` command, or null if absent. */
export type ResolveInvocation = (adapter: ToolAdapter) => string | null;

export interface ToolRun {
    tool: string;
    displayName: string;
    /** What one of this tool's iterations is (see ToolAdapter.iterationUnit). */
    iterationUnit: string;
    status: 'ran' | 'skipped-not-applicable' | 'skipped-not-installed' | 'error';
    message?: string;
    wallSeconds?: number;
    /** per compared quantity: ESS/second + ESS/iteration (move quality) + the post-burn-in stats. */
    perQuantity?: Record<string, { essPerSecond: number; essPerIteration: number; iterations: number; mean: number; ess: number; mcse: number; n: number }>;
    /** post-burn-in samples per compared quantity (kept for the cross-tool consistency pass). */
    samples?: Record<string, number[]>;
    emit: EmitResult;
}

export interface BenchmarkResult {
    case: BenchmarkCase;
    runDir: string;
    tools: ToolRun[];
    /** pairwise posterior-consistency verdicts, per compared quantity, among the tools that RAN. */
    consistency: ConsistencyPair[];
}

/** Emit a tool's files into `dir` and substitute its invocation into the commands. */
function emitInto(adapter: ToolAdapter, c: BenchmarkCase, ctx: EmitContext, dir: string, invocation: string): EmitResult {
    const emit = adapter.emit(c, ctx);
    for (const [rel, contents] of Object.entries(emit.files)) {
        fs.writeFileSync(path.join(dir, rel), contents);
    }
    // Substitute the `{TOOL}` placeholder in commands with the resolved invocation.
    const placeholder = `{${adapter.name.toUpperCase()}}`;
    emit.commands = emit.commands.map((cmd) => cmd.split(placeholder).join(invocation));
    return emit;
}

/**
 * Run a case across adapters.  `resolve` returns each tool's invocation (or null ⇒ not installed ⇒ config
 * emitted + skipped).  `runCmd` executes + times a tool's commands.
 */
export async function runBenchmark(
    c: BenchmarkCase,
    adapters: ToolAdapter[],
    opts: { runDir: string; resolve: ResolveInvocation; runCmd: RunCommand; dataAbsPath: string },
): Promise<BenchmarkResult> {
    validateCase(c);
    fs.mkdirSync(opts.runDir, { recursive: true });
    const sequences = readFastaRows(fs.readFileSync(opts.dataAbsPath, 'utf8'));
    const ctx = { dataAbsPath: opts.dataAbsPath, runName: c.name, sequences };
    const tools: ToolRun[] = [];

    for (const adapter of adapters) {
        if (!adapter.appliesTo(c)) {
            tools.push({ tool: adapter.name, displayName: adapter.displayName, iterationUnit: adapter.iterationUnit, status: 'skipped-not-applicable', emit: adapter.emit(c, ctx), message: c.fixedAlignment ? 'n/a' : 'cannot co-sample the alignment' });
            continue;
        }
        const invocation = opts.resolve(adapter);
        if (invocation === null) {
            const emit = emitInto(adapter, c, ctx, opts.runDir, `{${adapter.name.toUpperCase()}}`);
            tools.push({ tool: adapter.name, displayName: adapter.displayName, iterationUnit: adapter.iterationUnit, status: 'skipped-not-installed', emit, message: `not installed (tried: ${adapter.binaryCandidates().join(', ')}) — config emitted` });
            continue;
        }
        const emit = emitInto(adapter, c, ctx, opts.runDir, invocation);
        try {
            const { wallSeconds } = await opts.runCmd(opts.runDir, emit.commands);
            const logText = fs.readFileSync(path.join(opts.runDir, emit.logFile), 'utf8');
            const log = parseTracerLog(logText);
            // Post-burn-in MCMC-iteration span (from the trace's index column).  ESS/iteration (move
            // quality) — unlike ESS/second — isolates statistical efficiency from code speed, and
            // fairly handles a tool that ran fewer iterations (e.g. an early stop): it divides by the
            // iterations ACTUALLY run, not the requested chain length.
            const nAll = log.states.length;
            const cut = Math.floor(nAll * c.burnInFraction);
            const lastIt = nAll > 0 ? log.states[nAll - 1] : 0;
            const cutIt = cut < nAll ? log.states[cut] : lastIt;
            const iterSpan = Math.max(1, lastIt - cutIt);
            const perQuantity: NonNullable<ToolRun['perQuantity']> = {};
            const samples: NonNullable<ToolRun['samples']> = {};
            for (const qy of COMPARED_QUANTITIES) {
                const col = emit.columnMap[qy];
                if (!col || !log.columns.has(col)) continue;
                const vals = burnedInValues(log, col, c.burnInFraction);
                if (vals.length === 0) continue;
                const st = columnStats(vals);
                perQuantity[qy] = { essPerSecond: essPerSecond(vals, wallSeconds), essPerIteration: st.ess / iterSpan, iterations: iterSpan, mean: st.mean, ess: st.ess, mcse: st.mcse, n: st.n };
                samples[qy] = vals;
            }
            tools.push({ tool: adapter.name, displayName: adapter.displayName, iterationUnit: adapter.iterationUnit, status: 'ran', wallSeconds, perQuantity, samples, emit });
        } catch (e) {
            tools.push({ tool: adapter.name, displayName: adapter.displayName, iterationUnit: adapter.iterationUnit, status: 'error', message: String((e as Error).message ?? e), emit });
        }
    }

    // Cross-tool consistency: for each compared quantity, all pairwise verdicts among tools that ran + reported it.
    const consistency: ConsistencyPair[] = [];
    const ran = tools.filter((t) => t.status === 'ran' && t.samples);
    for (const qy of COMPARED_QUANTITIES) {
        const byTool = ran.filter((t) => t.samples![qy]).map((t) => ({ tool: t.tool, values: t.samples![qy] }));
        if (byTool.length >= 2) consistency.push(...consistencyAcrossTools(qy, byTool));
    }
    return { case: c, runDir: opts.runDir, tools, consistency };
}
