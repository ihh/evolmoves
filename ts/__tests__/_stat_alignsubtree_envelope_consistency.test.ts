/**
 * Envelope-constrained chain-vs-unconstrained consistency check.
 *
 * Thin jest wrapper around
 * `ts/experiments/stat-alignsubtree-envelope-consistency.ts` — shell-out
 * pattern (see STAT_TESTS.md "Shell-out pattern" section).
 *
 * Runs two AlignSubtree-only chains on the same length-8 3-leaf binary
 * fixture: one at `bandWidth: ∞` and one at `bandWidth: 4` (binding at
 * length 8).  Asserts that the conditional posterior on cells the K=4
 * chain reaches is the same in both chains (within MC noise) — i.e.,
 * the envelope mechanism is unbiased on its accessible subspace.
 *
 * If the envelope introduces directional bias (e.g., the proposal
 * density under K=4 doesn't match what the M-H accept step expects),
 * this test will catch it as a `tvConditional` deviation.
 *
 * Empirical result at 100k iter / thinning 1 / seed 20260524 (K=∞) +
 * 20260525 (K=4): tvConditional = 0.106, tvFull = 0.115, truncation
 * mass = 0.064.  Pure-MC expected TV at this N and ~1275 cells is
 * ~0.10, so observed is within noise — no detectable envelope bias.
 *
 * The envelope-endpoint connectivity fix (2026-05-30) reshaped the
 * K=4 envelope slightly on guides with skewed trailing structure,
 * shifting truncation/tvConditional up by ~0.01 from the pre-fix
 * values (0.053/0.094).  The threshold below is loose enough to
 * accommodate the new shape's MC noise.
 *
 * Companion to `_stat_db_3leaf_finiteK.test.ts` (which checks DB at
 * K=2/4/∞ on the same length-8 fixture) and
 * `_stat_alignsubtree_mh_vs_exact.test.ts` (which checks posterior
 * convergence at K=∞ on a length-2 fixture).  This test fills the
 * gap: posterior consistency under envelope at meaningful length.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-alignsubtree-envelope-consistency.ts');

interface StatResult {
    numIter: number;
    K_finite: number;
    cellsInf: number;
    cellsK: number;
    cellsReachable: number;
    truncation: number;
    tvFull: number;
    tvConditional: number;
}

describe('AlignSubtree envelope: bandWidth=K vs ∞ consistency on reachable cells', () => {
    it('tvConditional is within MC noise after MH', async () => {
        const stdout = execFileSync('npx', ['tsx', SCRIPT], {
            cwd: REPO_ROOT,
            encoding: 'utf8',
            stdio: ['ignore', 'pipe', 'inherit'],
            maxBuffer: 64 * 1024 * 1024,
        });
        const marker = '---STAT-RESULT--- ';
        const idx = stdout.indexOf(marker);
        if (idx < 0) throw new Error(`No result marker in stdout:\n${stdout}`);
        const jsonStart = idx + marker.length;
        const jsonEnd = stdout.indexOf('\n', jsonStart);
        const result: StatResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

        // eslint-disable-next-line no-console
        console.log(`Envelope consistency: K=${result.K_finite}, ` +
                    `cells(K=∞)=${result.cellsInf}, cells(K=${result.K_finite})=${result.cellsK}, ` +
                    `truncation=${result.truncation.toFixed(4)}, ` +
                    `tvFull=${result.tvFull.toFixed(4)}, tvConditional=${result.tvConditional.toFixed(4)}`);

        // Conditional TV bound: envelope should not bias the chain on
        // its reachable subspace.  Bound is loose to accommodate the
        // smaller effective sample size of K=4 chain (it samples from
        // a smaller space, so per-cell sampling noise is concentrated).
        // 0.15 gives ~0.04 margin above the post-envelope-fix empirical
        // 0.106 — comfortable for typical MC noise on this fixture.
        expect(result.tvConditional).toBeLessThan(0.15);
    }, 1800000);
});
