/**
 * CAT TOPOLOGY co-sampling DETAILED-BALANCE gate (statistical, flux) — `\secref{cat-topology}`.
 *
 * The `tkfdpTopology` move samples the TREE jointly with the alignment and the per-column CAT class
 * assignment (a symmetric NNI + decoupled realign routed through the CAT born-only column repair,
 * `catColumnChangingRepair`).  Validated by REVERSIBILITY (flux), the method that DB-validated PG/NNI
 * (`_stat_db_prunegraftalign`) and TKF-DP topology (`_stat_db_tkfdp_topology`): the move resamples
 * branch lengths continuously (it routes through PruneGraftAlign) so each accepted state has fresh
 * lengths and is never revisited — no exact-oracle power.  The exact reverse-density identity
 * (`cat-repair.test.ts`, the topology cases) is the PRIMARY proof; this is the statistical backstop.
 *
 * Thin jest wrapper around `ts/experiments/stat-cat-topology-flux-db.ts` (run in a tsx child to keep
 * jest's per-iter overhead out of the chain).  That driver runs a CAT chain whose tree is moved by
 * `tkfdpTopology` (+ alignBranch + the CAT class-reassignment operator), bins the trajectory by a
 * deterministic CANONICAL joint state key (topology bipartitions ⊕ canonical column set ⊕ CAT class
 * partition; branch lengths excluded — a lumping, valid since detailed balance is preserved under any
 * deterministic lumping), and checks adjacent topology-move flux balance `N(i→j) ≈ N(j→i)` over well-visited pairs.
 * A wrong cross-topology accept ratio (a broken born-seat re-key or reverse density) would pin a
 * well-sampled pair's |log(N_ij/N_ji)| far from 0 (large maxZ).
 *
 * Short smoke runs establish execution and exploration; the statistical assertions
 * require the full default workload. Ordered Gibbs-sweep transitions are excluded
 * because stationarity alone does not imply their reversibility.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-cat-topology-flux-db.ts');

interface FluxResult {
  samples: number; statesVisited: number; topoAcceptPct: number;
  nPairsTested: number; reliablePairs: number; minPair: number;
  pilotSamples: number; validationSamples: number;
  maxDev: number | null; maxZ: number; totalMs: number;
}

describe('CAT topology co-sampling (tkfdpTopology) is detailed-balance-correct (flux)', () => {
  it('per-pair flux balances over well-sampled (topology⊕alignment⊕partition) states', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: {
        ...process.env,
        STAT_NUM_ITER: process.env.STAT_NUM_ITER ?? '260000',
        STAT_BURN_IN: process.env.STAT_BURN_IN ?? '20000',
        STAT_MIN_PAIR: process.env.STAT_MIN_PAIR ?? '100',
      },
    });
    const marker = '---CAT-TOPO-FLUX-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`No flux-result marker in stdout:\n${stdout}`);
    const end = stdout.indexOf('\n', idx + marker.length);
    const r: FluxResult = JSON.parse(stdout.substring(idx + marker.length, end < 0 ? undefined : end));

    // eslint-disable-next-line no-console
    console.log(`DB(cat topology, flux): maxDev=${r.maxDev?.toFixed(3) ?? '∞'}, maxZ=${r.maxZ.toFixed(2)}, ` +
      `reliablePairs=${r.reliablePairs} (≥${r.minPair}), states=${r.statesVisited}, ` +
      `topoAccept=${r.topoAcceptPct.toFixed(2)}%, samples=${r.samples}`);

    // Pilot selection fixes <=20 undirected pairs; validation counts only
    // adjacent topology moves. Signed-current variance is conservatively bounded
    // by activity under the stationary reversible-channel null (STAT_TESTS.md).
    // z = Phi^-1(1 - .05/(2*20)): approximate/asymptotic simultaneous 95% gate,
    // not a finite-sample coverage guarantee. Raw log-ratios remain diagnostic.
    expect(r.nPairsTested).toBeLessThanOrEqual(20);
    expect(r.pilotSamples).toBeGreaterThan(0);
    expect(r.validationSamples).toBeGreaterThan(r.pilotSamples);
    expect(r.maxZ).toBeLessThan(3.023341439739154);
    // Non-vacuity: the topology move fired/accepted and the chain explored several reversible pairs.
    expect(r.topoAcceptPct).toBeGreaterThan(1);
    expect(r.reliablePairs).toBeGreaterThanOrEqual(3);
    expect(r.statesVisited).toBeGreaterThan(10);
  }, 1800000);
});
