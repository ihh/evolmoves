/**
 * Cross-tool benchmark CLI (F4.5).
 *
 *   npx tsx ts/benchmarks/index.ts benchmarks/cases/globins-fixed-lg.json [--out report.md]
 *
 * Emits every tool's config into a run directory, runs the tools whose binary is on PATH (EvolMoves via
 * the in-repo tsx CLI even without a global install), and writes a Markdown report (ESS/second +
 * posterior consistency).  Absent tools have their configs emitted and are reported as skipped, so a case
 * can be prepared here and run on a box that has BEAST/RevBayes/BAli-Phy.
 */

import '../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import * as fs from 'fs';
import * as path from 'path';
import { execSync, spawnSync } from 'child_process';
import * as os from 'os';
import type { BenchmarkCase } from './spec';
import type { ToolAdapter } from './adapter';
import { runBenchmark, type ResolveInvocation, type RunCommand } from './run';
import { renderReport, type MachineTag } from './report';
import { evolmovesAdapter } from './adapters/evolmoves';
import { beastAdapter } from './adapters/beast';
import { revbayesAdapter } from './adapters/revbayes';
import { baliphyAdapter } from './adapters/baliphy';

export const ADAPTERS: ToolAdapter[] = [evolmovesAdapter, beastAdapter, revbayesAdapter, baliphyAdapter];

/** In-repo EvolMoves invocation (works without a global install); tsx runs the CLI directly. */
export function evolmovesInvocation(repoRoot: string): string {
    return `npx tsx ${path.join(repoRoot, 'ts/cli/evolmoves.ts')}`;
}

function onPath(bin: string): boolean {
    const r = spawnSync(process.platform === 'win32' ? 'where' : 'which', [bin], { stdio: 'ignore' });
    return r.status === 0;
}

/** Default invocation resolver: EvolMoves → the in-repo tsx CLI; others → the first binary on PATH, or null. */
export function defaultResolve(repoRoot: string): ResolveInvocation {
    return (adapter) => {
        if (adapter.name === 'evolmoves') return evolmovesInvocation(repoRoot);
        const bin = adapter.binaryCandidates().find(onPath);
        return bin ?? null;
    };
}

/** Default command runner: run each command in `dir` via the shell, timing total wall-clock. */
export const shellRunCmd: RunCommand = async (dir, commands) => {
    const t0 = process.hrtime.bigint();
    for (const cmd of commands) {
        execSync(cmd, { cwd: dir, stdio: 'inherit' });
    }
    const t1 = process.hrtime.bigint();
    return { wallSeconds: Number(t1 - t0) / 1e9 };
};

export function machineTag(): MachineTag {
    return { os: `${os.type()} ${os.release()}`, cpu: `${os.cpus()[0]?.model ?? 'unknown'} ×${os.cpus().length}` };
}

async function main() {
    const args = process.argv.slice(2);
    const casePath = args.find((a) => !a.startsWith('--'));
    if (!casePath) { console.error('usage: tsx ts/benchmarks/index.ts <case.json> [--out report.md]'); process.exit(1); }
    const outIdx = args.indexOf('--out');
    const outPath = outIdx >= 0 ? args[outIdx + 1] : undefined;

    const repoRoot = process.cwd();   // `npm run bench` / `tsx ts/benchmarks/index.ts` run from the repo root
    const c: BenchmarkCase = JSON.parse(fs.readFileSync(casePath, 'utf8'));
    const dataAbsPath = path.resolve(path.dirname(casePath), c.data);
    const runDir = path.resolve(repoRoot, 'benchmarks/results', c.name);

    const result = await runBenchmark(c, ADAPTERS, {
        runDir, dataAbsPath,
        resolve: defaultResolve(repoRoot),
        runCmd: shellRunCmd,
    });
    const md = renderReport(result, machineTag());
    if (outPath) { fs.writeFileSync(outPath, md); console.error(`report → ${outPath}`); }
    else process.stdout.write(md);
}

// Run main() only when executed as a script — CJS/ESM-agnostic (this file is also IMPORTED by
// benchmarks.test.ts, so `require.main`/`import.meta` are unusable; key off argv[1] instead).
if (/benchmarks[/\\]index\.[tj]s$/.test(process.argv[1] ?? '')) main().catch((e) => { console.error(e); process.exit(1); });
