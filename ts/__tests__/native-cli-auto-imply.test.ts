/**
 * A1 — the "implies --time-tree" AUTO-IMPLIES: a Mode-2-only flag passed WITHOUT `--time-tree` must turn
 * Mode-2 ON (the TS CLI's `opts.timeTree = true` branches, ts/cli/evolmoves.ts ~:888/:894/:940), NOT be
 * refused and — the bug this gate closes — NOT be silently ignored.
 *
 * Before the fix the native binary:
 *   - `--calibrate` without `--time-tree`  → SILENTLY ran a plain Mode-1 chain (the calibration was read
 *     only inside the `if time_tree` block), i.e. a WRONG RESULT with exit 0;
 *   - `--strict-clock` / `--constraint`    → exited 1 ("requires --time-tree"), where TS runs.
 *
 * Each case asserts BOTH halves:
 *   (1) FAITHFUL  — native (no `--time-tree`) is BYTE-IDENTICAL to `tsx ts/cli/evolmoves.ts mcmc` with the
 *       same flags (also no `--time-tree`), so the implied Mode-2 chain matches the reference tier.
 *   (2) NON-VACUOUS — that output DIFFERS from a plain Mode-1 run without the flag, proving the implied
 *       dated mode actually took effect (a silently-ignored flag would make the two identical).
 * Plus: the implied run equals the run with `--time-tree` spelled out (the implies is exactly that), and
 * `--date-uncertainty` is confirmed NOT to auto-imply (TS does not — faithfully reproduced).
 *
 * Skips if the native binary isn't built (`cargo build --release --features cli`).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];
const DATES = 'A\t2020\nB\t2019\nC\t2018\nD\t2021\n';

// The three TS auto-implies, each with the stderr note TS writes (empty ⇒ TS implies silently; the
// tree-prior note lives in the plugin-descriptor registry, which the native side does not read yet).
const CASES: Array<{ tag: string; flags: string[]; note: string }> = [
  { tag: '--calibrate', flags: ['--calibrate', 'A,B:lognormal:0,0.5'], note: '--calibrate / --constraint imply --time-tree.' },
  { tag: '--constraint', flags: ['--constraint', 'A,B'], note: '--calibrate / --constraint imply --time-tree.' },
  { tag: '--strict-clock', flags: ['--strict-clock'], note: '--strict-clock implies --time-tree.' },
  { tag: '--yule (tree prior)', flags: ['--yule'], note: '' },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`A1 auto-implies --time-tree: native == TS [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string; let datesF: string;
  let mode1: string;  // the plain Mode-1 reference output (no implying flag, no --time-tree)
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-autoimply-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    datesF = path.join(dir, 'dates.tsv');
    fs.writeFileSync(datesF, DATES);
    const p = path.join(dir, 'mode1.sto');
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--dates', datesF, '--seed', '42',
      '--iterations', '80', '-o', p]);
    expect(r.status).toBe(0);
    mode1 = fs.readFileSync(p, 'utf-8');
  });

  for (const c of CASES) {
    test(`${c.tag} without --time-tree: native == TS, and != a plain Mode-1 run`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      // NOTE: no --time-tree anywhere — the flag must imply it on BOTH tiers.
      const common = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--dates', datesF,
        '--seed', '42', '--iterations', '80', '-o', o, ...c.flags];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[a1 native ${c.tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[a1 TS ${c.tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[a1 ${c.tag}] native==ts: ${nB === tB}  nonVacuous(!=mode1): ${nB !== mode1}`);
      expect(nB).toBe(tB);
      // NON-VACUOUS: the implied dated chain must differ from the plain Mode-1 chain.  (If the flag were
      // silently ignored — the pre-fix native bug — these would be identical.)
      expect(nB).not.toBe(mode1);
      if (c.note) expect(n.stderr ?? '').toContain(c.note);
    });

    test(`${c.tag}: the implied run == the run with --time-tree spelled out`, () => {
      const tag = c.tag.replace(/\W+/g, '_');
      const impl = path.join(dir, `i-${tag}.sto`); const expl = path.join(dir, `e-${tag}.sto`);
      const base = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--dates', datesF,
        '--seed', '42', '--iterations', '80', '-o', o, ...c.flags];
      expect(runNative(base(impl)).status).toBe(0);
      expect(runNative([...base(expl), '--time-tree']).status).toBe(0);
      expect(fs.readFileSync(impl, 'utf-8')).toBe(fs.readFileSync(expl, 'utf-8'));
    });
  }

  // TS does NOT auto-imply --time-tree for --date-uncertainty (its consumption sits inside
  // run-analysis.ts's `if (opts.timeTree)` block), so it is faithfully NOT in the rule table: both tiers
  // run a plain Mode-1 chain, identical to the no-flag Mode-1 run.
  test('--date-uncertainty does NOT auto-imply --time-tree (matches TS: silently Mode-1)', () => {
    const nOut = path.join(dir, 'n-du.sto'); const tOut = path.join(dir, 't-du.sto');
    const common = (o: string) => ['--input', stoIn, '--alphabet', 'dna', '--dates', datesF,
      '--seed', '42', '--iterations', '80', '-o', o, '--date-uncertainty', 'A:uniform:0.5'];
    const n = runNative(common(nOut)); const t = runTS(common(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nB = fs.readFileSync(nOut, 'utf-8');
    expect(nB).toBe(fs.readFileSync(tOut, 'utf-8'));
    expect(nB).toBe(mode1);   // Mode-1, flag inert on both tiers
  });
});
