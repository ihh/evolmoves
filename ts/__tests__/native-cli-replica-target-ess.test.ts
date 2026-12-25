/**
 * ★★ **W6.B `--replica` × `--target-ess` (+ `--auto-burn-in`) — TWO refusals lifted, and BOTH of their
 * stated reasons were measurably false (2026-12-25).**
 *
 * ⛔⛔ **THE REGISTER ROW'S BLOCKER WAS FALSE, and the reference refutes it in its own stderr.**  It
 * read: *"the ESS stop has to interrupt a run mid-flight, but the replica driver advances in
 * `--swap-interval` blocks, so stopping inside one leaves the rungs un-swapped"*.
 * ✔ MEASURED: `ts/replica-mcmc.ts` puts the check in the OUTER swap loop, AFTER the swap attempts and
 * after the ladder adapt; its own comment says *"Checked after each swap block on a coarse cold-sample
 * cadence"*; and the CLI prints that to the user verbatim —
 * *"(checked after each swap block; still capped by -n / --max-seconds)"*.  A reference run at
 * `--swap-interval 10 --target-ess 20 --ess-metric logL` stops at iteration **60**, i.e. 6 × the swap
 * interval: a BLOCK BOUNDARY.  There is no half-finished block whose meaning anyone has to decide.
 *
 * ⛔ **AND THE SECOND REFUSAL WAS HIDING BEHIND THE FIRST.**  `--target-ess` IMPLIES `--auto-burn-in`
 * (TS `autoBurn = (cfg.autoBurnIn || autoMode) && !useAsdsf`, ported natively as
 * `auto_burn_in || target_ess.is_some()`), and `--auto-burn-in` was in the native's *"NATIVE-ONLY
 * readouts with no reference behaviour under `--replica`"* refusal list.  So lifting the first alone
 * would have made every `--target-ess` replica run die on the second.  ✔ That classing is itself
 * measurably false: the reference HONOURS `--replica --auto-burn-in`, printing *"Auto burn-in:
 * discarding first 3 of 60 thinned records (post-cut chain starts at iteration 4)"* and writing 57
 * trace rows from iteration 4, against the no-flag control's 60 rows from iteration 1.
 *
 * ⛔⛔ **THE CADENCE RULE IS NOT THE SINGLE-CHAIN ONE, and copying that one is a SILENT NO-OP.**
 * `engine/run.rs`'s single-chain stop fires at `nthin % ess_check_interval == 0`, which is sound there
 * because the thinned count advances by ONE per recorded sample.  Under `--replica` it advances by a
 * whole BLOCK's worth at a time, so an exact multiple can be stepped clean over and the stop simply
 * never fires at the right place.  TS uses `coldN - lastColdEssCheck >= cadence`.  The
 * `MISALIGNED CADENCE` cell below is the one that separates them — see its own comment for the
 * arithmetic.
 *
 * ★ The gate asserts PARITY (trace + samples + `-o` byte-identical cross-tier), which pins the STOP
 * ITERATION for free: a native run that stopped at a different block writes a different number of
 * records.  Non-vacuity is asserted separately, because a stop that never fires is byte-identical to a
 * run that was never asked to stop.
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

/** `-n` is an UPPER bound: every stopping cut is measured to stop far below it, and the bound is what
 *  keeps a cell whose stop silently never fires from running for minutes instead of failing. */
const N = 400;
const SWAP = 10;

type Cut = { tag: string; extra: string[]; seed: number; n?: number };

function run(tier: 'native' | 'ts', c: Cut, dir: string) {
  const tag = `${tier}-${c.tag}`;
  const trace = path.join(dir, `${tag}.tsv`);
  const samples = path.join(dir, `${tag}.samples.sto`);
  const out = path.join(dir, `${tag}.sto`);
  const args = ['-i', FIX, '-m', LG, '-n', String(c.n ?? N), '-s', String(c.seed), '--replica', '--rungs', '3',
    '--swap-interval', String(SWAP), '--thinning', '1',
    ...c.extra, '--trace', trace, '--samples', samples, '-o', out];
  const res = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  if (res.status !== 0) throw new Error(`${tier} ${tag} exited ${res.status}: ${res.stderr}`);
  const traceBuf = fs.readFileSync(trace);
  const rows = traceBuf.toString().trim().split('\n').slice(1);
  return {
    trace: traceBuf, samples: fs.readFileSync(samples), out: fs.readFileSync(out),
    stderr: res.stderr ?? '', rows,
    firstIter: rows.length ? Number(rows[0].split('\t')[0]) : NaN,
    lastIter: rows.length ? Number(rows[rows.length - 1].split('\t')[0]) : NaN,
  };
}

/** Every `--target-ess` metric the CLI accepts.  ⚠ `alignment` is the DEFAULT and is the one that
 *  needs the per-record structure SIGNATURES — if the cold rung's `sampled_histories` were not
 *  plumbed, `trace_stop_ess` would see `sigs.len() != logl.len()`, score `essTarget = NaN`, and the
 *  stop would SILENTLY never fire.  So this cell's non-vacuity leg is what proves that wiring. */
const METRICS: Array<{ m: string; target: string; seed: number }> = [
  { m: 'logL', target: '20', seed: 42 },
  { m: 'alignment', target: '8', seed: 42 },
  { m: 'topology', target: '8', seed: 42 },
  { m: 'mixed', target: '6', seed: 42 },
];

(ready ? describe : describe.skip)('--replica × --target-ess: the ESS stop is a BLOCK-BOUNDARY stop', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'reptess-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  // ────────────────────────────────────────────────────────────────────────────
  // THE PREMISE.  This is the cell that refutes the retired refusal, so it asserts a fact about the
  // REFERENCE and nothing about the port.  If the reference is ever changed to stop mid-block, this
  // goes RED and the native driver's block-boundary stop must be revisited rather than the assertion
  // loosened.
  // ────────────────────────────────────────────────────────────────────────────
  test('PREMISE: the reference stops at a BLOCK BOUNDARY and says so in its own stderr', () => {
    const t = run('ts', { tag: 'premise', seed: 42,
      extra: ['--target-ess', '20', '--ess-metric', 'logL', '--diagnostic-interval', '8'] }, dir);
    expect(t.stderr).toContain('checked after each swap block');
    const m = /reached target ESS\(logL\)=20 at iteration (\d+)/.exec(t.stderr);
    expect(m).not.toBeNull();
    const stopIter = Number(m![1]);
    // ⛔ THE ASSERTION THE RETIRED REFUSAL CLAIMED WAS IMPOSSIBLE.
    expect(stopIter % SWAP).toBe(0);
    // NON-VACUITY: it must have stopped EARLY, or "stopped at a multiple of the swap interval" is
    // satisfied trivially by running the full N (which is itself a multiple here).
    expect(stopIter).toBeLessThan(N);
    expect(stopIter).toBeGreaterThan(0);
  }, 900_000);

  for (const { m, target, seed } of METRICS) {
    test(`--ess-metric ${m}: trace, samples and -o byte-identical, and the stop FIRES`, () => {
      const cut: Cut = { tag: `m-${m}`, seed,
        extra: ['--target-ess', target, '--ess-metric', m, '--diagnostic-interval', '8'] };
      const n = run('native', cut, dir);
      const t = run('ts', cut, dir);
      expect(n.trace.equals(t.trace)).toBe(true);
      expect(n.samples.equals(t.samples)).toBe(true);
      expect(n.out.equals(t.out)).toBe(true);

      // NON-VACUITY 1 — the stop FIRED.  Without this the cell passes against a native binary that
      // ignored --target-ess entirely, since both tiers would then run the full N.
      expect(t.stderr).toContain('stopped early');
      expect(n.rows.length).toBeLessThan(N);
      expect(n.rows.length).toBeGreaterThan(0);
      // NON-VACUITY 2 — the chain MOVED.  Two frozen chains compare equal for a reason that has
      // nothing to do with the ESS stop.
      expect(new Set(n.rows.map((r) => r.split('\t')[1])).size).toBeGreaterThan(3);
      // NON-VACUITY 3 — `--target-ess` IMPLIES the burn-in cut, so the first kept row is NOT
      // iteration 1 and its label is the record's ORIGINAL index (never a renumbered 1..k).
      expect(n.firstIter).toBeGreaterThan(1);
      expect(n.lastIter - n.firstIter + 1).toBe(n.rows.length);
    }, 1_800_000);
  }

  // ────────────────────────────────────────────────────────────────────────────
  // ⛔ THE CADENCE CELL.  At `--swap-interval 10 --thinning 1` the cold sample count advances a whole
  //    BLOCK at a time: 10, 20, …, 50, 60, 70.  Under the REFERENCE's `coldN - lastCheck >= cadence`
  //    rule, a cadence of 7 checks at 50 (the `essMinSamples` floor) and again at 60.  Under the
  //    single-chain `coldN % cadence == 0` rule it checks at NEITHER — 50%7=1, 60%7=4 — and waits for
  //    70, a different stop block, hence a different record count and a different `-o`.
  //    ⚠ **The two rules coincide only when the cadence DIVIDES the per-block sample count** (here 10),
  //    so cadence 8 discriminates too (its `%` rule would first fire at 80).  An earlier version of this
  //    comment called cadence 8 non-discriminating; that was arithmetic I had not done.  Both cells are
  //    kept — cadence 7 because a prime cadence makes the coincidence condition impossible to satisfy
  //    by accident if the block size ever changes.
  // ────────────────────────────────────────────────────────────────────────────
  test('⛔ MISALIGNED CADENCE (7): the `>= cadence` rule, not the single-chain `% cadence == 0`', () => {
    const cut: Cut = { tag: 'cadence7', seed: 42,
      extra: ['--target-ess', '20', '--ess-metric', 'logL', '--diagnostic-interval', '7'] };
    const n = run('native', cut, dir);
    const t = run('ts', cut, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);
    expect(t.stderr).toContain('stopped early');
    expect(n.rows.length).toBeLessThan(N);
    // The stop block is a multiple of the swap interval, and the cadence-7 stop must land where the
    // `>=` rule puts it — which, measured, is EARLIER than the `%` rule's first eligible check at 70.
    expect(n.lastIter % SWAP).toBe(0);
    expect(n.lastIter).toBeLessThan(70);
  }, 1_800_000);

  // ────────────────────────────────────────────────────────────────────────────
  // THE ANTI-SPURIOUS-STOP CONTROL.  Everything above asserts the stop fires; nothing yet asserts it
  // does NOT fire when it should not.  An unreachable target must run the full N.
  // ────────────────────────────────────────────────────────────────────────────
  test('an unreachable --target-ess runs the FULL -n (the stop does not fire spuriously)', () => {
    const cut: Cut = { tag: 'unreachable', seed: 42,
      extra: ['--target-ess', '1e9', '--ess-metric', 'logL', '--diagnostic-interval', '8'] };
    const n = run('native', { ...cut, tag: 'unreachable-n' }, dir);
    const t = run('ts', { ...cut, tag: 'unreachable-t' }, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);
    expect(t.stderr).not.toContain('stopped early');
    // The run reached N; the trace is shorter only by the implied burn-in cut.
    expect(n.lastIter).toBe(N);
  }, 1_800_000);

  // ────────────────────────────────────────────────────────────────────────────
  // `--auto-burn-in` ON ITS OWN under `--replica` — the second lifted refusal, which the native used
  // to class a NATIVE-ONLY readout "with no reference behaviour under --replica".
  // ────────────────────────────────────────────────────────────────────────────
  //
  // ⛔⛔ **`-n 60` IS LOAD-BEARING, AND A LONGER CHAIN WOULD HAVE MADE THIS CELL GREEN AND VACUOUS.**
  //    The Geweke cut is DATA-dependent and is legitimately ZERO when the trace is already stationary.
  //    ✔ MEASURED on this fixture at seed 42: `-n 60` cuts **3**, while `-n 100 / 200 / 400` all cut
  //    **0**.  With a zero cut BOTH tiers write the full trace, so the byte comparison passes — against
  //    a native binary that ignores `--auto-burn-in` entirely.  My first version of this cell used the
  //    suite's `-n 400` and failed its own non-vacuity leg, which is the leg working.
  //    ⚠ It is seed-dependent too: at `-n 60` the cut is 0 / 6 / 9 / 3 for seeds 3 / 7 / 11 / 42, so
  //    seed 3 would be vacuous at the SAME length.  The cell therefore PINS the cut as a precondition
  //    rather than assuming the flag always bites.
  test('--auto-burn-in alone: honoured under --replica, byte-identical, labels preserved', () => {
    const on: Cut = { tag: 'ab-on', seed: 42, n: 60, extra: ['--auto-burn-in'] };
    const off: Cut = { tag: 'ab-off', seed: 42, n: 60, extra: [] };
    const n = run('native', on, dir);
    const t = run('ts', on, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.samples.equals(t.samples)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);

    // NON-VACUITY: the flag must CUT something, or this compares two identical full traces and the
    // "honoured" claim is empty.
    const base = run('native', off, dir);
    // PRECONDITION: the cut must BITE at this (fixture, seed, -n), or everything below is vacuous.
    expect(base.rows.length).toBe(60);
    expect(n.rows.length).toBeLessThan(base.rows.length);
    expect(base.firstIter).toBe(1);
    expect(n.firstIter).toBeGreaterThan(1);
    // ⚠ The kept rows keep their ORIGINAL iteration labels — a cut of k at thinning 1 yields rows
    //    numbered k+1..N, NOT a renumbered 1..(N−k).  Measured on the reference.
    expect(n.lastIter).toBe(base.lastIter);
    expect(n.firstIter).toBe(base.rows.length - n.rows.length + 1);
    // ⛔ And the chain is UNTOUCHED by the cut — `-o` is the final history, which a post-run slice
    //    cannot move.  This is what makes the cut a readout slice rather than a shorter run.
    expect(n.out.equals(base.out)).toBe(true);
  }, 1_800_000);

  // ────────────────────────────────────────────────────────────────────────────
  // THE SURVIVING REFUSALS.  Lifting two members of a shared refusal list must not lift the others.
  // ────────────────────────────────────────────────────────────────────────────
  for (const flag of ['--sample-histories', '--move-stats', '--trajectory-hash']) {
    test(`${flag} is STILL refused by name under --replica`, () => {
      const o = path.join(dir, `still-${flag.replace(/-/g, '')}.sto`);
      const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '-m', LG, '-n', '40', '-s', '3',
        '--replica', '--rungs', '3', flag, path.join(dir, 'x.txt'), '-o', o],
        { encoding: 'utf8', timeout: 300_000 });
      expect(r.status).toBe(1);
      // ⛔ Pinned on the MESSAGE, never the exit code — an exit code cannot say WHICH guard fired.
      expect(r.stderr).toContain(flag);
      expect(r.stderr).toContain('NATIVE-ONLY readouts');
      // And the message must now name the two that were lifted, so a reader is not sent to work that
      // is already done.
      expect(r.stderr).toContain('--target-ess and --auto-burn-in ARE supported');
    }, 300_000);
  }
});
