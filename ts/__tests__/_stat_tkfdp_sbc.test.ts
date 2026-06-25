/**
 * DP-4b — Simulation-Based Calibration of the cap-2 TKF-DP fixed-alignment
 * sampler: the joint (partition B, Potts H, concentration α_z) recovers under its
 * own prior (Talts et al. 2018).  The gold joint check for the DP-4 moves.
 *
 * Thin jest wrapper around `ts/experiments/stat-tkfdp-sbc.ts` (STAT_TESTS.md
 * shell-out pattern).  Per-statistic χ² of the rank histogram vs uniform must
 * clear the χ²_{K-1}(0.995) critical value; the forward simulator self-check must
 * match the model stationary.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-tkfdp-sbc.ts');

interface StatResult {
  R: number; chainN: number; L: number; K: number;
  simSelfCheckDev: number;
  cap2AcceptFrac: number;
  chi2: { alphaZ: number; h00: number; h01: number; p: number };
  chi2Crit995_df5: number;
  totalMs: number;
}

describe('TKF-DP fixed-alignment sampler is calibrated (SBC, DP-4b)', () => {
  it('rank histograms of α_z, H00, H01, P are uniform (χ² < χ²_5(0.995))', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT, '80', '6000', '20260625'], {
      cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], maxBuffer: 64 * 1024 * 1024,
    });
    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`No stat-result marker in stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const r: StatResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`DP-4b SBC (R=${r.R}, chainN=${r.chainN}, L=${r.L}): simSelfCheckDev=${r.simSelfCheckDev.toFixed(4)}, ` +
      `cap2AcceptFrac=${r.cap2AcceptFrac.toFixed(2)}; ` +
      `χ² αz=${r.chi2.alphaZ.toFixed(1)} H00=${r.chi2.h00.toFixed(1)} H01=${r.chi2.h01.toFixed(1)} P=${r.chi2.p.toFixed(1)} ` +
      `(crit ${r.chi2Crit995_df5}); runtime=${(r.totalMs / 1000).toFixed(0)}s`);

    expect(r.simSelfCheckDev).toBeLessThan(0.02);   // forward simulator matches the model stationary
    const crit = r.chi2Crit995_df5;
    expect(r.chi2.alphaZ).toBeLessThan(crit);
    expect(r.chi2.h00).toBeLessThan(crit);
    expect(r.chi2.h01).toBeLessThan(crit);
    expect(r.chi2.p).toBeLessThan(crit);
  }, 1200000);
});
