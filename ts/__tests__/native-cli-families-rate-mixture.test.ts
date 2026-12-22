/**
 * ⛔⛔ **A MEASURED SILENT WRONG ANSWER, refused by name (2026-12-21).**
 *
 * `--families --gamma 4` printed *"No shared sampling terms"* natively and ran **N INDEPENDENT
 * families**, each sampling its OWN `rates.gammaAlpha` — i.e. targeting `prior^F` instead of `prior`:
 * a **DIFFERENT STATIONARY LAW**, not a slower chain, at exit 0 with a plausible output file.
 * ✔ The reference POOLS them, and says so in its own `Shared (global) parameters` line:
 * ```text
 *   --gamma 4               -> rates.gammaAlpha, rates.gammaK
 *   --invariable            -> rates.invariantFraction
 *   --gamma 4 --invariable  -> all three
 *   --gtr --gamma 4         -> gtr.{exchangeabilities,frequencies,normalize} + the two rate slots
 * ```
 * ★ Same class as the `--gtr --families` defect F-5 fixed (*"the dispatch keyed on `sample_indel`
 * alone"*) and the two F-7 found — a fifth and sixth owner.  ⛔ The pre-existing guard was
 * `gtr && (gamma || invariable)`, so a mixture WITHOUT `--gtr` fell straight through: the owner is
 * the RATE MIXTURE itself, not its combination with `--gtr`.
 *
 * ★ THE GATE PINS THE MEASUREMENT, NOT MERELY THE REFUSAL.  Asserting only *"the native exits 1"*
 * would keep passing if the reference ever stopped pooling — i.e. if the refusal became unnecessary —
 * and would say nothing about why.  So each cell ALSO requires the reference to pool that owner BY
 * NAME.  ⇒ when the coupled rate-mixture sampler lands, the gate goes red at the refusal leg and the
 * row is lifted deliberately rather than drifting.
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

const CASES: Array<{ flags: string[]; slots: string[] }> = [
  { flags: ['--gamma', '4'], slots: ['rates.gammaAlpha', 'rates.gammaK'] },
  { flags: ['--invariable'], slots: ['rates.invariantFraction'] },
  { flags: ['--gamma', '4', '--invariable'], slots: ['rates.gammaAlpha', 'rates.gammaK', 'rates.invariantFraction'] },
  { flags: ['--gtr', '--gamma', '4'], slots: ['gtr.frequencies', 'rates.gammaAlpha', 'rates.gammaK'] },
];

(ready ? describe : describe.skip)('--families x a rate mixture is refused, and the reference pools it', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'famrm-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  for (const c of CASES) {
    const label = c.flags.join(' ');
    test(`${label}: the native refuses, and the reference pools ${c.slots.join(', ')}`, () => {
      const out = path.join(dir, `o-${label.replace(/[^a-z0-9]/gi, '')}.sto`);
      const n = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '--families', FIX, '-m', LG,
        '-n', '10', '-s', '3', ...c.flags, '-o', out], { encoding: 'utf8', timeout: 600_000 });
      expect(n.status).toBe(1);
      // ⛔ Pinned on the MESSAGE, never the exit code: an exit code cannot say WHICH guard fired, and
      //    this binary has several that could refuse this command line.
      expect(n.stderr).toContain('--families with a rate mixture is not ported');
      for (const s of c.slots.filter((x) => x.startsWith('rates.'))) expect(n.stderr).toContain(s);
      // ...and it must explain the CONSEQUENCE, not just decline.
      expect(n.stderr).toContain('prior^F');

      // ★ THE LOAD-BEARING HALF: the reference must actually POOL these, or the refusal guards nothing.
      const t = spawnSync('npx', ['tsx', CLI, 'mcmc', '-i', FIX, '--families', FIX, '-m', LG,
        '-n', '10', '-s', '3', ...c.flags, '-o', path.join(dir, `t-${c.slots.length}.sto`)],
        { encoding: 'utf8', timeout: 900_000 });
      expect(t.status).toBe(0);
      const shared = `${t.stdout}${t.stderr}`.split('\n').find((l) => l.includes('Shared (global) parameters'));
      expect(shared).toBeDefined();
      for (const s of c.slots) expect(shared).toContain(s);
    }, 1_800_000);
  }

  test('CONTROL: --families with NO mixture still runs natively — the refusal is narrow', () => {
    // ⛔ Without this, a blanket "refuse every --families run" would satisfy every cell above while
    //    deleting a shipped capability.  The uncoupled cut must keep working.
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '--families', FIX, '-m', LG,
      '-n', '10', '-s', '3', '-o', path.join(dir, 'ctl.sto')], { encoding: 'utf8', timeout: 600_000 });
    expect(r.status).toBe(0);
    // ⚠ The families driver writes PER-FAMILY sinks (`<stem>.fam<N>.<ext>`), not the `-o` path
    //    itself — my first version of this cell stat'd `ctl.sto` and failed on a run that had
    //    succeeded.  Assert on what is actually written.
    const written = fs.readdirSync(dir).filter((f) => f.startsWith('ctl.fam'));
    expect(written.length).toBeGreaterThanOrEqual(1);
    for (const f of written) expect(fs.statSync(path.join(dir, f)).size).toBeGreaterThan(100);
  }, 600_000);
});
