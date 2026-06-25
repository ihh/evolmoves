/**
 * DP-3 — the GOLD DB check for the `cluster.reassignColumns` Gibbs sweep
 * (`\algoref{tkfdp-reassign}`): repeated full sweeps on a fixed gap-free 5-column
 * MSA + tree reproduce the EXACT enumerable cap-2 partition posterior.
 *
 * Thin jest wrapper around `ts/experiments/stat-column-crp-gibbs-invariance.ts`
 * (the STAT_TESTS.md shell-out pattern — the 140k-sweep MC runs in a tsx child so
 * jest's per-iter overhead stays out of the hot loop).  The fast-suite mechanism +
 * bookkeeping checks live in `column-crp-reassign.test.ts`.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-column-crp-gibbs-invariance.ts');

interface StatResult {
  M: number; alphaZ: number; Ngold: number; Noff: number;
  goldMaxDev: number; goldInvalidKeys: number;
  couplingInvariantDev: number;
  couplingOffMaxDev: number; couplingOffInvalidKeys: number;
  totalMs: number;
}

describe('reassignColumns Gibbs sweep converges to the exact cap-2 partition posterior', () => {
  it('empirical sweep frequencies match the exact posterior (H≠0) and the CRP prior (H≡0)', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], maxBuffer: 64 * 1024 * 1024,
    });
    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`No stat-result marker in stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: StatResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`DP-3 gibbs-invariance: goldMaxDev=${result.goldMaxDev.toFixed(4)}, ` +
      `couplingOffMaxDev=${result.couplingOffMaxDev.toFixed(4)}, invariantDev=${result.couplingInvariantDev.toExponential(2)}, ` +
      `runtime=${(result.totalMs / 1000).toFixed(0)}s`);

    // No sweep ever produced a non-cap-2 partition.
    expect(result.goldInvalidKeys).toBe(0);
    expect(result.couplingOffInvalidKeys).toBe(0);
    // At H≡0 the likelihood is exactly partition-invariant (factorable null).
    expect(result.couplingInvariantDev).toBeLessThan(1e-9);
    // Empirical-vs-exact single-cell deviation, within the finite-ESS MC floor.
    expect(result.goldMaxDev).toBeLessThan(0.015);
    expect(result.couplingOffMaxDev).toBeLessThan(0.015);
  }, 600000);
});
