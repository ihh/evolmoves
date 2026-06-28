/**
 * DP-6 #230 correctness gate (statistical) — TKF-DP TOPOLOGY co-sampling DETAILED BALANCE.
 *
 * The third leg: the `tkfdpTopology` move samples the TREE jointly with the alignment and the
 * cap-2 coevolution partition (`mcmc-runner.ts: tryTkfdpTopology` — a symmetric NNI + decoupled
 * realign routed through the born-only column-changing repair).  Validated by REVERSIBILITY (flux),
 * the same method that DB-validated PG/NNI (`_stat_db_prunegraftalign`): the exact-oracle (DP-6a/b)
 * needs a discrete, revisitable joint state, but this move resamples branch lengths continuously
 * (it routes through PruneGraftAlign), so each accepted state has fresh lengths and is never
 * revisited — no exact-oracle power (decided with IHH 2026-06-27).
 *
 * Thin jest wrapper around `ts/experiments/stat-tkfdp-topology-flux-db.ts` (run in a tsx child to
 * keep jest's per-iter overhead out of the chain).  That driver runs a TKF-DP chain whose tree is
 * moved by `tkfdpTopology` (+ a reassign sweep + alignBranch), bins the trajectory by a
 * deterministic CANONICAL joint state key (topology bipartitions ⊕ canonical column set ⊕ partition;
 * branch lengths excluded — a coarsening, valid because detailed balance is preserved under any
 * deterministic lumping), and checks per-pair flux balance `N(i→j) ≈ N(j→i)` over well-visited
 * pairs.  Potts-ON so the tree-induced coupling change (the new physics) is exercised.
 *
 * STAT_SHORT=1 uses 2-char leaves so the FINE state key EQUILIBRATES at this iteration count (on
 * the 4-char fixture the full-alignment d.o.f. mixes too slowly and the lumped flux shows transient
 * non-stationarity even though the move is DB-correct — confirmed by the coarse-key lumping being
 * balanced there).  A wrong topology accept ratio (e.g. a born-only repair that mishandles the
 * tree-induced coupling change, or a broken cross-topology reverse density) would break reversibility
 * and pin a well-sampled pair's |log(N(i→j)/N(j→i))| far from 0 (large maxZ).
 *
 * Validated 2026-06-27: maxDev 0.059, every reliable pair |z| < 1 (well-sampled pairs up to ~6900
 * transitions at dev 0.003–0.008), topoAccept ~12%.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-tkfdp-topology-flux-db.ts');

interface FluxResult {
  samples: number; statesVisited: number; topoAcceptPct: number;
  nPairsTested: number; reliablePairs: number; minPair: number;
  maxDev: number; maxZ: number; totalMs: number;
}

describe('TKF-DP topology co-sampling (tkfdpTopology) is detailed-balance-correct (flux)', () => {
  it('per-pair flux balances over well-sampled (topology⊕alignment⊕partition) states', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, STAT_SHORT: '1', STAT_NUM_ITER: '160000', STAT_BURN_IN: '20000', STAT_MIN_PAIR: '100' },
    });
    const marker = '---TOPO-FLUX-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`No flux-result marker in stdout:\n${stdout}`);
    const end = stdout.indexOf('\n', idx + marker.length);
    const r: FluxResult = JSON.parse(stdout.substring(idx + marker.length, end < 0 ? undefined : end));

    // eslint-disable-next-line no-console
    console.log(`DB(tkfdpTopology, flux): maxDev=${r.maxDev.toFixed(3)}, maxZ=${r.maxZ.toFixed(2)}, ` +
      `reliablePairs=${r.reliablePairs} (≥${r.minPair}), states=${r.statesVisited}, ` +
      `topoAccept=${r.topoAcceptPct.toFixed(2)}%, samples=${r.samples}`);

    // Core DB assertion: no well-sampled ordered pair's flux is meaningfully unbalanced.  maxZ is the
    // worst |log(N_ij/N_ba)| in (naive, autocorr-unadjusted ⇒ OVER-stated) noise-SD units; a real
    // fixed bias grows it with N, noise does not.  Observed maxZ < 1; 4 is a generous ceiling that
    // still flags a true imbalance (the non-DB direction would pin a high-count pair at maxZ ≫ 10).
    expect(r.maxZ).toBeLessThan(4);
    expect(r.maxDev).toBeLessThan(0.25);                 // observed 0.059; |log| ceiling backstop
    // Non-vacuity: the topology move actually fired/accepted and the chain explored several states
    // with enough well-sampled reversible pairs for the test to have power.
    expect(r.topoAcceptPct).toBeGreaterThan(1);
    expect(r.reliablePairs).toBeGreaterThanOrEqual(4);
    expect(r.statesVisited).toBeGreaterThan(20);
  }, 1800000);
});
