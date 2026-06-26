/**
 * DP-6a correctness gate (statistical) — the column-changing realign's
 * DETAILED BALANCE on the JOINT (alignment, partition) posterior
 * (LaTeX `\secref{tkfdp-column-changing}`, eq tkfdp-column-changing-accept).
 *
 * Thin jest wrapper around `ts/experiments/stat-tkfdp-column-changing-db.ts` (run in a
 * tsx child process to keep jest's per-iter overhead out of the chain).  That driver
 * runs a TKF-DP chain whose alignment is moved by the repair-aware
 * alignSubtree/alignBranch/alignNode (Potts/α_z fixed; reassign mixes C|A) and applies
 * the visit-ratio detailed-balance test of `_stat_alignsubtree_db_visit_ratio` to the
 * JOINT state: for the top-visited (alignment, partition) states, `visit_ratio /
 * exp(Δlogπ)` must be 1 under DB, with autocorrelation-adjusted 95% CIs.  Visit ratios
 * cancel Z, so only the unnormalised joint target per visited state is needed — no
 * enumeration of alignments / internal-node homologies.
 *
 * Why this is the gate the end-to-end smoke can't be: the smoke only checks the move
 * runs + accepts; a wrong acceptance ratio (sign error in the coupling-excess
 * correction or the repair proposal ratio) still "runs + accepts" but biases the
 * stationary distribution — which pins a state's CI off zero here.  The bimodal
 * direct-repeat fixture keeps several alignment modes (and, via the 2 all-present
 * columns, COUPLED partitions) competitive, so the coupling-excess correction is
 * actually exercised (`pairStatesTested ≥ 1`), not just the singleton path.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-tkfdp-column-changing-db.ts');

interface StatResult {
    numIter: number; samples: number; seed: number; acceptRate: number;
    statesVisited: number; tau: number; topNTested: number; pairStatesTested: number;
    violations: number; maxAbsLogErr: number; totalMs: number;
}

describe('TKF-DP column-changing move is detailed-balance-correct on the joint posterior', () => {
    it('no top-state visit-ratio CI excludes 0, with coupled states exercised', () => {
        const stdout = execFileSync('npx', ['tsx', SCRIPT], {
            cwd: REPO_ROOT,
            encoding: 'utf8',
            stdio: ['ignore', 'pipe', 'inherit'],
            maxBuffer: 64 * 1024 * 1024,
            env: { ...process.env, STAT_NUM_ITER: '80000', STAT_BURN_IN: '3000' },
        });
        const marker = '---STAT-RESULT--- ';
        const idx = stdout.indexOf(marker);
        if (idx < 0) throw new Error(`No stat-result marker in stdout:\n${stdout}`);
        const jsonEnd = stdout.indexOf('\n', idx + marker.length);
        const result: StatResult = JSON.parse(
            stdout.substring(idx + marker.length, jsonEnd < 0 ? undefined : jsonEnd));

        // eslint-disable-next-line no-console
        console.log(`DB(col-changing): violations=${result.violations}/${result.topNTested}, ` +
            `pairStates=${result.pairStatesTested}, maxAbsLogErr=${result.maxAbsLogErr.toFixed(4)}, ` +
            `tau=${result.tau.toFixed(1)}, accept=${(result.acceptRate * 100).toFixed(1)}%, ` +
            `states=${result.statesVisited}, runtime=${(result.totalMs / 1000).toFixed(0)}s`);

        // Core DB assertion: every sufficiently-visited top state's autocorr-adjusted
        // 95% CI on log(visit_ratio / target_ratio) includes 0.
        expect(result.violations).toBe(0);
        // Non-vacuity: enough top states tested, and at least one COUPLED (pair) state,
        // so the coupling-excess correction — the genuinely new physics — is exercised.
        expect(result.topNTested).toBeGreaterThanOrEqual(4);
        expect(result.pairStatesTested).toBeGreaterThanOrEqual(1);
        // Mixing sanity (informational gate): the chain must actually mix for the CIs to
        // have power.  6.7 measured at 30k; the bimodal fixture is looser — 100 is a
        // generous ceiling that still flags a seized chain.
        expect(result.tau).toBeLessThan(100);
    }, 1800000);
});
