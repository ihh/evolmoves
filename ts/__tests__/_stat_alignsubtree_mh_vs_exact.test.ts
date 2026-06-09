/**
 * Tier 1.5 — AlignSubtree-only chain vs. exact alignment posterior.
 *
 * Thin jest wrapper around `ts/experiments/stat-alignsubtree-mh-vs-exact.ts`:
 * the actual chain + analysis runs in a tsx child process so jest's
 * per-iter overhead (const-enum de-inlining, cross-module getter
 * wrappers, source-map machinery) stays out of the chain inner loop.
 * Measured: ~4× speedup over the inline-jest version of the same test.
 *
 * Jest's role is purely orchestration + assertion: spawn the child,
 * stream stderr (progress), parse the JSON result line emitted on
 * stdout, and run expect() on it.
 *
 * Why this matters: the test exercises proposal × M-H acceptance vs
 * the exact target posterior — the strongest single-fixture
 * correctness check we have.  Catches bugs that DB (reversibility)
 * and per-move H-R (proposal density) tests miss, e.g. a wrong
 * target-likelihood evaluation paired with a self-consistent kernel.
 *
 * See the standalone driver's header for design details.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-alignsubtree-mh-vs-exact.ts');

interface StatResult {
    numIter: number;
    burnIn: number;
    thinning: number;
    seed: number;
    samples: number;
    acceptedCount: number;
    acceptRate: number;
    cellsVisited: number;
    cellsTargetReliable: number;
    tv: number;
    maxDevOnReliable: number;
    topDevs: Array<{ key: string; emp: number; ref: number; diff: number }>;
    totalMs: number;
}

describe('AlignSubtree M-H chain converges to exact alignment posterior', () => {
    it('TV(empirical, exact) and max single-cell deviation are within MC-noise tolerance', async () => {
        const stdout = execFileSync('npx', ['tsx', SCRIPT], {
            cwd: REPO_ROOT,
            encoding: 'utf8',
            stdio: ['ignore', 'pipe', 'inherit'],
            maxBuffer: 64 * 1024 * 1024,
        });

        const marker = '---STAT-RESULT--- ';
        const idx = stdout.indexOf(marker);
        if (idx < 0) {
            throw new Error(`Did not find stat-result marker in stdout; raw stdout:\n${stdout}`);
        }
        const jsonStart = idx + marker.length;
        const jsonEnd = stdout.indexOf('\n', jsonStart);
        const json = stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd);
        const result: StatResult = JSON.parse(json);

        // eslint-disable-next-line no-console
        console.log(`StatResult: TV=${result.tv.toFixed(4)}, maxDev=${result.maxDevOnReliable.toFixed(4)}, ` +
                    `samples=${result.samples}, cells=${result.cellsVisited}, ` +
                    `accept=${(result.acceptRate*100).toFixed(1)}%, runtime=${(result.totalMs/1000).toFixed(0)}s`);

        expect(result.tv).toBeLessThan(0.10);
        expect(result.maxDevOnReliable).toBeLessThan(0.03);
    }, 1800000);
});
