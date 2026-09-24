/**
 * Regression: the Node CLI must run on the WASM kernel under ESM (`"type": "module"` + tsx), on EVERY
 * Node version.
 *
 * History: the lazy WASM loader used a bare `require`, which is undefined under ESM, so the CLI silently
 * ran all-TS (with `detmath` on native `Math.*`) while printing the wasm-f64 banner.  The first fix used
 * `process.getBuiltinModule`, which only exists on Node >= 20.16 — so on older Node the CLI refused every
 * run with a misleading "rebuild WASM" message.  Jest transpiles to CJS (where `require` exists), so no
 * in-process test can see this: the test must SPAWN the real ESM CLI.
 *
 * The second case deletes `process.getBuiltinModule` before tsx loads the CLI, forcing the
 * `ts/wasm/node-preload.ts` path regardless of the Node version running the suite.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const ROOT = path.resolve(__dirname, '..', '..');
const CLI = path.join(ROOT, 'ts', 'cli', 'evolmoves.ts');
const OLD_NODE = path.join(__dirname, '__data__', 'simulate-old-node.mjs');
const INPUT = path.join(ROOT, 'benchmarks', 'datasets', 'globins.fasta');
const MODEL = path.join(__dirname, '__data__', 'lg.json');
const HAVE_WASM = fs.existsSync(path.join(ROOT, 'rust', 'pkg', 'evolmoves.js'));

function runCli(preloads: string[]): { status: number | null; stderr: string } {
    const out = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'cli-wasm-load-')), 'out.sto');
    const args = [...preloads.flatMap(p => ['--import', p]), '--import', 'tsx', CLI,
        'mcmc', '-i', INPUT, '-m', MODEL, '-n', '2', '-s', '1', '-o', out, '-q'];
    const r = spawnSync(process.execPath, args, { cwd: ROOT, encoding: 'utf-8', timeout: 180_000 });
    return { status: r.status, stderr: r.stderr ?? '' };
}

(HAVE_WASM ? describe : describe.skip)('CLI loads the WASM kernel under ESM (no --allow-ts-fallback)', () => {
    test('current Node: runs, no fallback warning', () => {
        const r = runCli([]);
        expect(r.stderr).not.toMatch(/SLOW 'ts' tier|WASM-accelerated kernel is unavailable|Math\.\* fallback/);
        expect(r.status).toBe(0);
    }, 200_000);

    test('simulated Node < 20.16 (no process.getBuiltinModule): the node-preload path loads WASM + det-math', () => {
        const r = runCli([OLD_NODE]);
        expect(r.stderr).not.toMatch(/SLOW 'ts' tier|WASM-accelerated kernel is unavailable|Math\.\* fallback/);
        expect(r.status).toBe(0);
    }, 200_000);
});
