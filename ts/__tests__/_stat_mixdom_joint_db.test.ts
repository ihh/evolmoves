/**
 * Tier 1.5 — MixDom generalised Phylo-HMM end-to-end joint-(H,ψ) detailed balance (#243).
 *
 * The MixDom-specific companion to `_stat_indel_ordering_joint_db.test.ts` (#237).  That gate validated
 * `withIndelOrdering` when the order-sensitive ℓ owns ONLY the indel factor (`ownsIndel=true,
 * ownsSub=false`).  MixDom's `mixdomOrderedTarget` owns BOTH factors (`orderedFactorKey=
 * 'substitution-felsenstein'`, `ownedZeroFactors=['indel-pairhmm']`), so the joint steady state is
 * `exp(mixdom)` ALONE — exercising the `ownsSub=true` branch of the `withIndelOrdering` owned-factor
 * base subtraction (`baseOwnedLL` subtracts BOTH logSub and logIndel), with ℓ = the real,
 * f64-JAX-validated `mixdomForwardLogZForOrdering`.
 *
 * Thin wrapper around `ts/experiments/stat-mixdom-joint-db.ts` (run in a tsx child so jest's per-iter
 * overhead stays out of the chain).  The driver runs a 2-leaf protein chain under
 * `mixdomOrderedTarget` (d3f1 model), interleaves an alignment move (`alignBranch`, scored DECOUPLED +
 * onHistoryProposed correction) with the `mixdom.resampleOrdering` operator, bins the visited (H,ψ)
 * states, and reports TV to two candidate steady states:
 *   - π_full  = exp(mixdom)                         (INTENDED — ℓ replaces BOTH owned base factors)
 *   - π_buggy = exp(base TKF92 + mixdom)            (no base subtraction → base sub+indel double-counted)
 *
 * It is the regression guard for the both-factors-owned (`ownsSub=true`) base subtraction: without it
 * the chain samples π_buggy, so we assert the empirical is CLOSE to π_full AND FAR from π_buggy.
 *
 * SLOW: the d3f1 partition Forward (3 domains × 20×20 per-column Felsenstein) is ~6 ms/iter, so this
 * is a `_stat_` (long-suite) test — ~6 min at the default 60k iterations.
 *
 * CALIBRATION (original fixture, seeds 20260628/12345 @ 60k, 28.5k samples): tvFull ∈ {0.0035, 0.0016}
 * (the chain matches exp(mixdom) to the MC floor); tvBuggy ∈ {0.0153, 0.0126} (the double-counted
 * target).  d3f1's low domain indel rates make the 2-leaf posterior peaked on the gapless diagonal
 * (~0.985), so the two candidate targets differ mostly on the minor gapped states — the gate
 * discriminates by the RELATIVE distance (tvFull ≪ tvBuggy, ~4× margin).  Reverting the ownsSub base
 * subtraction makes the chain sample π_buggy instead, flipping the inequality (tvFull → ~0.015,
 * tvBuggy → floor), so all three assertions fire.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-mixdom-joint-db.ts');

interface DiagResult {
  numIter: number; seed: number; samples: number; states: number;
  tvFull: number; tvBuggy: number;
}

describe('MixDom: joint (H,ψ) chain converges to exp(mixdom) (both-factor-owned base subtraction)', () => {
  it('TV(empirical, π_full) is at the MC floor and FAR from the double-counted π_buggy', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, STAT_NUM_ITER: '60000', STAT_SEED: '20260628', STAT_BIN_THIN: '2' },
    });

    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`Did not find diag-result marker in stdout; raw stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: DiagResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`MixDom joint DB: tvFull=${result.tvFull.toFixed(4)} (intended exp(mixdom)), ` +
                `tvBuggy=${result.tvBuggy.toFixed(4)} (base double-counted), ` +
                `states=${result.states}, samples=${result.samples}`);

    // THRESHOLDS (calibrated above; comfortable margins over the observed floor/spread): the fixed
    // (ownsSub=true) chain matches exp(mixdom) (tvFull ~0.002-0.005 ≪ 0.010), the two candidate
    // targets are genuinely distinguishable (tvBuggy ~0.013-0.017 > 0.008), and the empirical is
    // closer to exp(mixdom) than to the double-counted target (tvFull < tvBuggy with ~4× margin).
    // Reverting the base subtraction flips all three (the chain would sample π_buggy: tvFull → ~0.015,
    // tvBuggy → floor).
    expect(result.tvFull).toBeLessThan(TV_FULL_MAX);
    expect(result.tvBuggy).toBeGreaterThan(TV_BUGGY_MIN);
    expect(result.tvFull).toBeLessThan(result.tvBuggy);
  }, 30 * 60 * 1000);
});

const TV_FULL_MAX = 0.010;
const TV_BUGGY_MIN = 0.008;
