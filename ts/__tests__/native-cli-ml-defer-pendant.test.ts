/**
 * ⛔⛔ **A REFERENCE DEFECT, refused rather than matched — GitHub issue #72 (2026-12-21).**
 *
 * `marginal-likelihood --bmtr-defer-pendant` is declared in the reference's option spec for this
 * subcommand with **`manifestRole: "binding"`** — i.e. part of the run's IDENTITY — and the action
 * never reads it.  ✔ MEASURED: the reference's `log p(D)` is **bit-identical with and without the
 * flag** (`-72.92024808735172`), while the native engine (wired experimentally) moves it to
 * `-64.72578190898832` on the same inputs.  So two runs recorded as different runs are the same run.
 *
 * ★ WHY THE NATIVE REFUSES instead of matching: wiring it makes the native DIVERGE from the
 * reference; matching the reference means PROPAGATING a silent drop (the issue-#159 class, with the
 * identity claim making it worse).  ⇒ refuse by name, and say which.
 *
 * ★ THE LOAD-BEARING CELL is the CONTROL: without the flag the two tiers agree BIT-FOR-BIT, which is
 * what makes this a refusal on ONE FLAG rather than a divergence in the subcommand.  Without it, a
 * reader could not tell the two apart.
 *
 * ⚠ The refusal LIFTS when #72 is fixed — at which point the first cell goes red deliberately.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

/** ⚠ The two tiers spell the per-rung iteration flag DIFFERENTLY — native `--iters-per-rung`,
 *  reference `--num-iter-per-rung`.  Getting that wrong gives a clap/commander abort that reads
 *  like a refusal; it cost a measurement here before it was noticed. */
function ml(tier: 'native' | 'ts', extra: string[]) {
  const common = ['-i', FIX, '-m', LG, '-K', '3', '-s', '3', '--json'];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['marginal-likelihood', '--reproducible', ...common, '--iters-per-rung', '20', ...extra],
        { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'marginal-likelihood', ...common, '--num-iter-per-rung', '20', ...extra],
        { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  return r;
}
const logML = (r: { stdout: string }) => JSON.parse(r.stdout).logMarginalLikelihood as number;

(ready ? describe : describe.skip)('marginal-likelihood x --bmtr-defer-pendant (reference defect #72)', () => {
  test('the REFERENCE silently drops it — identical log p(D) with and without', () => {
    const without = ml('ts', ['--weight-batch-reattach', '2']);
    const withFlag = ml('ts', ['--weight-batch-reattach', '2', '--bmtr-defer-pendant']);
    expect(without.status).toBe(0);
    expect(withFlag.status).toBe(0);
    // ⛔ This is the DEFECT being pinned, not a property being endorsed: it goes red when #72 is
    //    fixed, which is exactly when the native refusal should be lifted.
    expect(logML(withFlag)).toBe(logML(without));
  }, 1_800_000);

  test('the native REFUSES it by name, saying the reference drops it', () => {
    const r = ml('native', ['--weight-batch-reattach', '2', '--bmtr-defer-pendant']);
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('--bmtr-defer-pendant');
    expect(r.stderr).toContain('SILENTLY DROPS');
    expect(r.stderr).toContain('binding');
  }, 900_000);

  test('CONTROL: WITHOUT the flag the two tiers are bit-identical', () => {
    // ★ The load-bearing cell — it is what makes this a refusal on one flag rather than a
    //   divergence in the subcommand.
    const n = ml('native', ['--weight-batch-reattach', '2']);
    const t = ml('ts', ['--weight-batch-reattach', '2']);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(logML(n)).toBe(logML(t));
    // NON-VACUITY: a degenerate estimate (0, NaN, -Infinity) would compare equal for a reason that
    // has nothing to do with the chain.
    expect(Number.isFinite(logML(n))).toBe(true);
    expect(logML(n)).toBeLessThan(-1);
  }, 1_800_000);
});
