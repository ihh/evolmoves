/**
 * ★★ PORT-DEBT **E-9 CLOSED BY RE-MEASUREMENT (2026-12-21)** — and converted into the gate it
 * never had, so the residual cannot come back silently.
 *
 * ✔ WHAT E-9 RECORDED (2026-12-06, W5-39).  Dumping both tiers' thinned `logL` for the
 * `_stat_m1_fixture_validation` chain — 4 taxa × 12 gapped DNA columns, λ/μ/r = 0.0098/0.01/0.5,
 * `moveWeights {alignSubtree 4, pruneGraftAlign 1, pruneGraft 1, treeScale 2, branchSlide 2}`,
 * `thinning 4`, 100 records — gave a **~5e-13 residual on six of seven chains**, and the seventh
 * (the ×10 transient at seed 22) **separated by an accept flip at record 5**, 12.5 nats.  Six of
 * seven being the SAME chain meant the residual was in the reported `logL`, not the sampler.
 *
 * ✔ RE-MEASURED 2026-12-21 at full precision: **all seven chains are BYTE-IDENTICAL**, trace and
 * output alike, including the ×10 seed-22 transient.  The native writes f64 with Rust's `{}`
 * (shortest round-trip, 17 significant digits) and the reference's rows match character for
 * character, so this is bit equality and not a rounding of it.
 *
 * ⚠⚠ THE TRAP THAT NEARLY MADE THIS A FALSE CLOSURE, recorded because it is reusable: my first
 * comparison parsed the TSV into floats and printed `|Δ| = 0.0` for every record — but a ~5e-13
 * difference on a value of ~44 sits at the 13th decimal, and I had not checked how many digits the
 * writers emit.  A parse-and-subtract that reads a truncated rendering reports agreement it never
 * measured.  ⇒ this cell compares the two files as BYTES, which cannot be blind that way.
 *
 * ⛔ WHICH FIX CLOSED IT IS **NOT ESTABLISHED**, and is stated as a candidate rather than a finding.
 * The most likely is the 2026-12-17 §X1/§X2 repair (port-debt I-4): its `wHome` defect turned a
 * `+inf` home weight into weight ZERO inside a membership guard that — by that landmark's own words
 * — "fires on a FINITE BAND with no minimal envelope at all", and this chain's movers are exactly
 * `alignSubtree` + `pruneGraftAlign`.  That would produce a small density residual plus an occasional
 * accept flip, which is the shape E-9 measured.  Bisecting it needs builds of intervening commits
 * and was not done.
 *
 * ★ WHAT THIS CELL IS FOR, now that the residual is gone: it is a CROSS-TIER byte gate on the
 * per-iteration `logL` READOUT — the quantity `engine-logsub-parity` cannot see, because that
 * backstop pins `logHR`, a DIFFERENCE, while the trace carries the carried ABSOLUTE `cur_ll`.  Two
 * tiers can agree on every `logHR` and still drift in the carried value if one accumulates a delta
 * where the other re-assigns.  ⛔ It DIES with the TypeScript reference (D-M), like every
 * differential gate; until then it is the only instrument for that class.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const MODEL = path.join(D, 'm1-fixture-jc69.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(MODEL);

/** The reference suite's own move mix.  ⛔ Every one of these lies inside the engine's bit-identical
 *  surface (`engine-logsub-parity` §I1), which is WHY byte equality is the right assertion here and
 *  a tolerance would be a number nobody measured. */
const WEIGHTS = [
  '--weight-align', '4', '--weight-spra', '1', '--weight-spr', '1',
  '--weight-scale', '2', '--weight-slide', '2',
  '--weight-branch', '0', '--weight-node', '0', '--weight-nni', '0',
  '--weight-nnia', '0', '--weight-spra-pendant-mtm', '0',
];

/** E-9's seven chains: three seeds at the reference scale, three frozen scales, one transient. */
const CHAINS: Array<{ name: string; scale: string; seed: string }> = [
  { name: 'converged 1x seed 1', scale: '1x', seed: '1' },
  { name: 'converged 1x seed 2', scale: '1x', seed: '2' },
  { name: 'converged 1x seed 3', scale: '1x', seed: '3' },
  { name: 'frozen 0.05x', scale: '0.05x', seed: '1' },
  { name: 'frozen 0.2x', scale: '0.2x', seed: '1' },
  { name: 'frozen 8x', scale: '8x', seed: '1' },
  { name: 'transient 10x seed 22', scale: '10x', seed: '22' },
];

function run(tier: 'native' | 'ts', scale: string, seed: string, dir: string) {
  const fix = path.join(D, `m1-fixture-${scale}.stk`);
  const trace = path.join(dir, `${tier}-${scale}-${seed}.tsv`);
  const out = path.join(dir, `${tier}-${scale}-${seed}.sto`);
  const args = ['-i', fix, '-m', MODEL, '-n', '400', '-s', seed,
    ...WEIGHTS, '--trace', trace, '--thinning', '4', '-o', out];
  const res = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 600_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 600_000, cwd: REPO });
  if (res.status !== 0) throw new Error(`${tier} ${scale}/${seed} exited ${res.status}: ${res.stderr}`);
  return { trace: fs.readFileSync(trace), out: fs.readFileSync(out) };
}

(ready ? describe : describe.skip)('port-debt E-9: the per-iteration logL readout agrees cross-tier', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'e9-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  for (const c of CHAINS) {
    test(`${c.name}: the whole trace is byte-identical`, () => {
      const n = run('native', c.scale, c.seed, dir);
      const t = run('ts', c.scale, c.seed, dir);

      // ⛔ BYTES, not parsed floats — see the header's blindness note.
      expect(n.trace.equals(t.trace)).toBe(true);
      expect(n.out.equals(t.out)).toBe(true);

      // NON-VACUITY: a frozen chain would be byte-identical for a reason that has nothing to do
      // with the readout, so require the logL column to actually move.
      const rows = n.trace.toString().trim().split('\n').slice(1);
      expect(rows.length).toBe(100);
      const distinct = new Set(rows.map((r) => r.split('\t')[1]));
      expect(distinct.size).toBeGreaterThan(20);

      // The writers must emit FULL precision, or a byte comparison is weaker than it looks.
      const digits = rows[0].split('\t')[1].replace('-', '').replace('.', '').length;
      expect(digits).toBeGreaterThanOrEqual(15);
    }, 900_000);
  }

  test('CONTROL: the comparison can tell two chains apart', () => {
    // Same tier, different seed — if this passed, every cell above would be vacuous.
    const a = run('native', '1x', '1', dir);
    const b = run('native', '1x', '2', dir);
    expect(a.trace.equals(b.trace)).toBe(false);
  }, 900_000);

  test('CONTROL: the transient chain is a genuinely different regime', () => {
    // E-9's seventh chain is the one that used to flip an accept; if the x10 start scored the same
    // as the 1x one, it would not be exercising the regime the row was about.
    const one = run('native', '1x', '1', dir).trace.toString().trim().split('\n')[1];
    const ten = run('native', '10x', '22', dir).trace.toString().trim().split('\n')[1];
    expect(Number(ten.split('\t')[1])).toBeLessThan(Number(one.split('\t')[1]) - 10);
  }, 900_000);
});
