/**
 * Dynfield COLUMN-CHANGING repair — EXACT-ORACLE detailed-balance gate (heavy; `npm run test:stat`).
 *
 * Runs `stat-dynfield-column-changing-exact.ts` (a single chain with the dynfield term + alignment
 * moves, field params fixed ⇒ discrete revisitable state, the per-column site-class in the joint
 * key) and checks TV(empirical, exact-π̂) over the well-visited states.
 *
 * The repair restores the FULL latent-field substitution from the decoupled (base-TKF92) realign:
 * the COUPLING (`coupNew−coupOld`) AND — unlike cap-2, whose singleton equals base — a
 * SINGLETON-DIFFERENCE (`fSub_LF−base`, the covarion-like latent-field singleton), plus a site-class
 * born/destroyed proposal ratio.  A correct-vs-broken comparison pinned this: dropping the
 * singleton-difference + the destroyed-class term (the design-agent's incomplete form,
 * `DYNFIELD_REPAIR_AGENT_VERSION=1`) drives the TV from ~0.06 to ~0.10 (+58%) with the
 * over-accept / over-explore signature of a biased sampler.  The threshold below passes the correct
 * repair (single-chain TV ~0.043 @120k, ~0.061 @60k — decreasing with N) and fails the broken one.
 * (A tighter floor ~0.014 needs the cap-2 8-chain across-chain method; this single-chain gate is the
 * regression guard.)
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const DRIVER = path.join('ts', 'experiments', 'stat-dynfield-column-changing-exact.ts');

describe('dynfield column-changing repair — exact-oracle DB', () => {
  test('TV(empirical, exact) is at the single-chain floor (discriminates the singleton-diff + class corrections)', () => {
    const out = execFileSync('npx', ['tsx', DRIVER], {
      cwd: REPO_ROOT,
      env: { ...process.env, STAT_NUM_ITER: process.env.STAT_NUM_ITER ?? '60000', STAT_BURN_IN: '6000', STAT_MIN_VISITS: '80', STAT_SEED: '7' },
      stdio: ['ignore', 'pipe', 'inherit'], maxBuffer: 64 * 1024 * 1024,
    }).toString();
    const line = out.split('\n').find((l) => l.startsWith('---STAT-RESULT---'))!;
    const r = JSON.parse(line.slice('---STAT-RESULT---'.length).trim());
    // eslint-disable-next-line no-console
    console.log(`dynfield column-changing DB: tv=${r.tv.toFixed(4)} reliable=${r.reliable} accept=${r.acceptAlignPct.toFixed(1)}%`);
    expect(r.reliable).toBeGreaterThanOrEqual(50);     // non-vacuous support
    expect(r.acceptAlignPct).toBeGreaterThan(1);        // alignment moves actually fired ⇒ repair exercised
    expect(r.tv).toBeLessThan(0.085);                   // correct ~0.061; broken (agent form) ~0.096 fails
  }, 1200000);
});
