/**
 * ★★ **W6.B `--adapt-ladder` — a D-C capability gap CLOSED (2026-12-21).**
 *
 * Every `ladderAdaptInterval` swap blocks the INTERIOR replica temperatures are re-spaced so the
 * adjacent-pair swap acceptances converge on a common value: a pair that swaps too often (its rungs
 * are too close) gets its spacing WIDENED, one that swaps too rarely gets it NARROWED.  The reference
 * runs it; the native refused it by name.
 *
 * ⛔ WHY ADAPTING A LADDER IS LEGITIMATE AT ALL, and what the port had to preserve: the ENDPOINTS ARE
 * PINNED (`T_0 = 1`, `T_{k-1} = hot`) and the spacings are renormalised to preserve `[1, T_hot]`.  So
 * the COLD chain's target never moves and its samples stay valid throughout an adapting run — which is
 * the whole argument.  A scheme that let `T_0` drift would be sampling a law that changes under it.
 * The gain DECAYS (`g0 / (1 + 0.15·count)`), the diminishing-adaptation argument every adaptive
 * operator in this estate rests on, and each spacing is clamped to ±40 % so one noisy window cannot
 * run a spacing away into a degenerate ladder.
 *
 * ⚠ IT IS INERT AT SHORT CHAIN LENGTHS, which is a non-vacuity trap this cell is built around.
 * ✔ MEASURED: at `-n 40` the flag changes NOTHING on either tier (4 blocks of 10 never reach the
 * adaptation interval), and only at `-n 200` does it move the chain.  A gate written at the usual
 * 40-iteration scale would have been green against a completely unimplemented flag.
 *
 * ⚠ AND IT IS INERT AT `--rungs 2` BY DESIGN — the reference guards on `N >= 3`, since a two-rung
 * ladder has no INTERIOR temperature to move.  ✔ Confirmed inert on BOTH tiers, and pinned, so the
 * guard cannot quietly disappear on one tier only.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

function run(tier: 'native' | 'ts', extra: string[], out: string) {
  const args = ['-i', FIX, '-m', LG, '--replica', ...extra, '-o', out];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_200_000, cwd: REPO });
  if (r.status !== 0) throw new Error(`${tier} exited ${r.status}: ${r.stderr}`);
  return fs.readFileSync(out);
}

/** ⚠ Every cut is `-n >= 200`: see the header — the flag is MEASURED inert below that. */
const CUTS = [
  { n: 200, rungs: 4, si: 10, seed: 3 },
  { n: 200, rungs: 4, si: 10, seed: 7 },
  { n: 300, rungs: 5, si: 10, seed: 3 },
  { n: 200, rungs: 3, si: 20, seed: 11 },
];

(ready ? describe : describe.skip)('--replica --adapt-ladder matches the reference', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'adlad-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  for (const c of CUTS) {
    test(`n=${c.n} rungs=${c.rungs} swap-interval=${c.si} seed=${c.seed}: byte-identical`, () => {
      const extra = ['-n', String(c.n), '-s', String(c.seed), '--rungs', String(c.rungs),
        '--swap-interval', String(c.si), '--adapt-ladder'];
      const n = run('native', extra, path.join(dir, `n-${c.n}-${c.rungs}-${c.seed}.sto`));
      const t = run('ts', extra, path.join(dir, `t-${c.n}-${c.rungs}-${c.seed}.sto`));
      expect(n.equals(t)).toBe(true);
    }, 2_400_000);
  }

  test('NON-VACUITY: the flag CHANGES the chain on BOTH tiers at this scale', () => {
    const base = ['-n', '200', '-s', '3', '--rungs', '4', '--swap-interval', '10'];
    const nOff = run('native', base, path.join(dir, 'nv-n-off.sto'));
    const nOn = run('native', [...base, '--adapt-ladder'], path.join(dir, 'nv-n-on.sto'));
    expect(nOff.equals(nOn)).toBe(false);
    const tOff = run('ts', base, path.join(dir, 'nv-t-off.sto'));
    const tOn = run('ts', [...base, '--adapt-ladder'], path.join(dir, 'nv-t-on.sto'));
    expect(tOff.equals(tOn)).toBe(false);
    // ...and the two tiers agree with the flag OFF too, so the equality above is about the ladder
    // adaptation and not about --replica in general.
    expect(nOff.equals(tOff)).toBe(true);
  }, 2_400_000);

  test('the N>=3 guard holds on BOTH tiers: at --rungs 2 the flag is inert', () => {
    // ⛔ A two-rung ladder has no INTERIOR temperature to move, so the reference guards on N >= 3.
    //    Pinned cross-tier so the guard cannot quietly disappear on one tier only — which would be a
    //    silent re-baseline of every two-rung run rather than a visible failure.
    const base = ['-n', '200', '-s', '3', '--rungs', '2'];
    expect(run('native', base, path.join(dir, 'k2-n-off.sto'))
      .equals(run('native', [...base, '--adapt-ladder'], path.join(dir, 'k2-n-on.sto')))).toBe(true);
    expect(run('ts', base, path.join(dir, 'k2-t-off.sto'))
      .equals(run('ts', [...base, '--adapt-ladder'], path.join(dir, 'k2-t-on.sto')))).toBe(true);
  }, 2_400_000);

  test('--adapt-ladder without --replica is refused BY NAME', () => {
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '-m', LG, '-n', '20', '-s', '3',
      '--adapt-ladder', '-o', path.join(dir, 'noreplica.sto')], { encoding: 'utf8', timeout: 300_000 });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('--adapt-ladder');
    expect(r.stderr).toContain('--replica');
  }, 300_000);
});
