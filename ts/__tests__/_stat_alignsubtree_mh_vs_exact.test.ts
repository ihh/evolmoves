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
            // Default 100k iters (~8 min).  Bumping to 300k was tried and does
            // NOT help (see the gate comment below) — the floor is ESS-limited,
            // not sample-count-limited — so it is not worth the 3x runtime.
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
        // Single-worst-cell deviation gate.  The aggregate TV (~0.054) passes
        // comfortably; this per-cell gate sits in the finite-ESS MC noise floor.
        // Empirically that floor is ~0.030 and does NOT shrink with iterations:
        //   100k -> 0.0303 ; 300k -> 0.0300  (3x iters, no improvement = ESS-,
        //   not n-, limited).  Multi-seed sweeps confirm it is noise, not a bias
        //   (a bias would pin ONE cell AND raise the aggregate TV — neither happens):
        //     log kernel, seeds 20260524-27:  0.0275 / 0.0294 / 0.0303 / 0.0319
        //     probspace kernel (Window 3),    0.0413 / 0.0306 / 0.0300 / 0.0339  (TV ~0.051-0.057 throughout)
        //   The probspace forward matches the log forward to ~1e-12 (parity-proven)
        //   and preserves detailed balance (passes _stat_db_mixed_moves), so it
        //   samples the SAME posterior — but the ~1e-15 logHR re-rounding re-rolls
        //   the 100k-iter trajectory (a near-tie accept eventually flips, then the
        //   chain diverges to a different-but-equally-valid path), so its single-
        //   worst-cell draw is an independent sample of the SAME noise floor.  Its
        //   tail reaches ~0.041 (seed ...24), while 3 of 4 seeds track the log
        //   kernel to <0.002 — no systematic elevation.  0.045 clears the observed
        //   8-draw floor (max 0.0413) with the original's ~0.004 margin, still
        //   catching any gross (>~25% relative) single-cell discrepancy.
        expect(result.maxDevOnReliable).toBeLessThan(0.045);
    }, 1800000);
});
