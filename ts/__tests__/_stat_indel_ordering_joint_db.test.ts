/**
 * Tier 1.5 — indel-ordering plugin end-to-end joint-(H,ψ) detailed balance (#237).
 *
 * The isolated pieces are validated elsewhere (`indel-ordering.test.ts`): `resampleOrdering` is a
 * DB-exact independence sampler, `reconcileOrdering` produces the exact rjMCMC dimension-matching
 * `logHR`.  This gate checks the COMPOSITION through `runMCMC`: an alignment move (`alignBranch`,
 * scored DECOUPLED + `onHistoryProposed` correction) interleaved with the `resampleOrdering`
 * operator must jointly sample the intended order-sensitive target.
 *
 * Thin wrapper around `ts/experiments/diag-indel-ordering-joint-db.ts` (run in a tsx child so jest's
 * per-iter overhead stays out of the chain), mirroring `_stat_alignsubtree_mh_vs_exact.test.ts`.
 * The driver drives a 2-leaf chain under a toy order-sensitive target wrapped in `withIndelOrdering`
 * (orderedLogLik = base TKF92 indel + θ·#D-before-I adjacencies, owning 'indel-pairhmm'), bins the
 * visited (H,ψ) states, and reports TV to two candidate steady states:
 *   - π_full  = base TKF92 + θ·count   (INTENDED — the order-sensitive ℓ REPLACES the owned base indel)
 *   - π_buggy = base TKF92 + ℓ         (the no-base-subtraction correction → double-counts the indel)
 *
 * It is the regression guard for the joint-(H,ψ) DB fix in `withIndelOrdering` (the owned-factor base
 * subtraction): without that fix the chain samples π_buggy, so we assert the empirical is CLOSE to
 * π_full AND FAR from π_buggy (the latter makes the test fail loudly if the fix is reverted).
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-indel-ordering-joint-db.ts');

interface DiagResult {
  numIter: number; seed: number; theta: number; samples: number; states: number;
  tvFull: number; tvBase: number;
}

describe('indel-ordering plugin: joint (H,ψ) chain converges to the intended order-sensitive target', () => {
  it('TV(empirical, π_full) is at the MC floor and FAR from the double-indel π_buggy', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, STAT_NUM_ITER: '400000', STAT_SEED: '20260628', STAT_THETA: '0.7', STAT_BIN_THIN: '4' },
    });

    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`Did not find diag-result marker in stdout; raw stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: DiagResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`indel-ordering joint DB: tvFull=${result.tvFull.toFixed(4)} (intended), ` +
                `tvBuggy=${result.tvBase.toFixed(4)} (double-indel), ` +
                `states=${result.states}, samples=${result.samples}`);

    // Floor over seeds {20260628, 12345, 99999} @ 400k: tvFull ∈ {0.035, 0.072, 0.078} (MC noise;
    // ~480-540 (H,ψ) states, dominant ~0.78), tvBuggy ∈ {0.22, 0.27, 0.27}.  The fixed chain sits at
    // the floor and far from the double-indel target; the BUGGY (no-base-subtraction) chain would
    // instead give tvFull ≈ 0.22-0.27 (it samples π_buggy) and tvBuggy ≈ floor.  So `tvFull < 0.12`
    // (above the 0.078 floor, well below the 0.22 buggy distance) passes the fix and fails the bug;
    // `tvBase > 0.15` confirms the empirical is NOT the double-indel target (and that the two targets
    // are genuinely distinguishable on this fixture, so the test isn't vacuous).
    expect(result.tvFull).toBeLessThan(0.12);
    expect(result.tvBase).toBeGreaterThan(0.15);
  }, 1800000);
});
