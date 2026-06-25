/**
 * DP-4 — the Potts entry slide + CRP-concentration slice (`\secref{tkfdp-other-moves}`)
 * each sample their EXACT target, checked against a brute-force grid.
 *
 * Thin jest wrapper around `ts/experiments/stat-cluster-moves.ts` (STAT_TESTS.md
 * shell-out pattern).  Fast mechanism checks live in `column-crp-moves.test.ts`;
 * the generative joint SBC is DP-4b.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-cluster-moves.ts');

interface StatResult {
  alphaZMaxDev: number;
  pottsBinnedMaxDevMax: number;
  pottsMeanDevMax: number;
  pottsStdDevMax: number;
  pottsBinnedMaxDev: number[];
  pottsMean: number[];
  refMean: number[];
  pottsStd: number[];
  refStd: number[];
  pottsAccept: number;
  refAccept: number;
  totalMs: number;
}

describe('Potts slide + α_z slice sample their exact targets (DP-4)', () => {
  it('α_z matches its 1-D grid; the Potts slide and an independent RW share a stationary', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'], maxBuffer: 64 * 1024 * 1024,
    });
    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`No stat-result marker in stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const r: StatResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`DP-4 moves: alphaZMaxDev=${r.alphaZMaxDev.toFixed(4)}; ` +
      `Potts vs reference-RW: binnedMaxDev=${r.pottsBinnedMaxDevMax.toFixed(4)} meanDevMax=${r.pottsMeanDevMax.toFixed(4)} stdDevMax=${r.pottsStdDevMax.toFixed(4)} ` +
      `(mean ${r.pottsMean.map((m) => m.toFixed(2)).join('/')} vs RW ${r.refMean.map((m) => m.toFixed(2)).join('/')}); ` +
      `accept ${(r.pottsAccept * 100).toFixed(0)}%/${(r.refAccept * 100).toFixed(0)}%, runtime=${(r.totalMs / 1000).toFixed(0)}s`);

    // α_z slice: 1-D grid (no additive ridge) is an exact reference.
    expect(r.alphaZMaxDev).toBeLessThan(0.02);
    // Potts slide: the component-wise operator chain and an independent all-entry RW
    // are two M-H samplers of the SAME target with different proposals → identical
    // stationary iff the move is unbiased (binned marginals + moments agree).
    expect(r.pottsBinnedMaxDevMax).toBeLessThan(0.025);
    expect(r.pottsMeanDevMax).toBeLessThan(0.03);
    expect(r.pottsStdDevMax).toBeLessThan(0.03);
  }, 600000);
});
