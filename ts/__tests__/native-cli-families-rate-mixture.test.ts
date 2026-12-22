/**
 * ★★ **THE COUPLED RATE MIXTURE — `--families` × `--gamma` / `--invariable` (ported 2026-12-22).**
 *
 * ⛔⛔ WHAT THIS REPLACED.  Until 2026-12-21 `--families --gamma 4` printed *"No shared sampling
 * terms"* natively and ran **N INDEPENDENT families**, each sampling its OWN `rates.gammaAlpha` —
 * targeting `prior^F` instead of `prior`, a **DIFFERENT STATIONARY LAW** rather than a slower chain,
 * at exit 0 with a plausible output file.  It was refused by name that day and PORTED this one; the
 * cells below are the re-base of that refusal, not a loosening of it.
 *
 * ★ THE DESIGN DECISION THESE CELLS PIN, because it is MEASURED and counter-intuitive: the reference
 * decides sharing by SLOT (the flag), **not** by mover weight.  ✔ `--families --gamma 4
 * --weight-gamma-alpha 0` still prints `Shared (global) parameters: rates.gammaAlpha, rates.gammaK`
 * and then THROWS *"every global/collection operator has weight 0"*.  ⇒ a fixed shared mixture is
 * still SHARED; it is not a per-family constant.  ⚠ That is the OPPOSITE of `--mixfrag`, where the
 * fixed mixture is a different object and the predicate reads the `sample` field — so the two
 * owners' predicates genuinely differ and neither can be inferred from the other.
 *
 * ⚠ TWO INSTRUMENTS, and the second is not decoration.  `-o` is written PER FAMILY
 * (`<stem>.fam<N>.<ext>`), and a shared-parameter accept can flip without moving any family's
 * bytes — so every cell asserts the cross-tier **acceptance TALLY** as well as the files.  ⛔ And
 * the files are compared only after BOTH tiers are confirmed to have written them: the first
 * version of this measurement compared `ts.sto` to `rs.sto`, neither of which the driver ever
 * writes, and `cmp` duly reported them "different" — an invalid probe that reads as a result.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(LG);

/** ⚠ Two DIFFERENT families, deliberately: with one file used twice a driver that scored every
 *  family at family 0's data would be byte-identical to a correct one. */
const F0 = ['# STOCKHOLM 1.0', '#=GF NH ((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.2)R;',
  'A ARNDCQEG', 'B ARNDCQEG', 'C ARNECQEG', 'D ARNDCQEH', '//'].join('\n') + '\n';
const F1 = ['# STOCKHOLM 1.0', '#=GF NH ((W:0.25,X:0.35)P:0.15,(Y:0.45,Z:0.55)Q:0.25)R;',
  'W GQCDNRAE', 'X GQCDNRAE', 'Y GQCENRAE', 'Z GQCDNRAH', '//'].join('\n') + '\n';

const CASES: Array<{ flags: string[]; slots: string[] }> = [
  { flags: ['--gamma', '4'], slots: ['rates.gammaAlpha', 'rates.gammaK'] },
  { flags: ['--invariable'], slots: ['rates.invariantFraction'] },
  { flags: ['--gamma', '4', '--invariable'], slots: ['rates.gammaAlpha', 'rates.gammaK', 'rates.invariantFraction'] },
];

/** ⛔ NOT a parity case — see the `--gtr` cell below.  Kept as data so the refusal and the
 *  reference's own pooling are asserted against the SAME flag set the parity cases use. */
const GTR_CASE = { flags: ['--gtr', '--gamma', '4'], slots: ['gtr.frequencies', 'rates.gammaAlpha', 'rates.gammaK'] };

const TALLY = /Shared-parameter moves: (\d+)\/(\d+)/;

(ready ? describe : describe.skip)('--families x a rate mixture: the coupled cut', () => {
  let dir = '', f0 = '', f1 = '';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'famrm-'));
    f0 = path.join(dir, 'f0.stk'); fs.writeFileSync(f0, F0);
    f1 = path.join(dir, 'f1.stk'); fs.writeFileSync(f1, F1);
  });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const runBoth = (flags: string[], tag: string, n: string, seed: string) => {
    const tOut = path.join(dir, `t-${tag}.sto`), rOut = path.join(dir, `r-${tag}.sto`);
    const args = ['-i', f0, '--families', f1, '-m', LG, '-n', n, '-s', seed, ...flags];
    const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...args, '-o', tOut], { encoding: 'utf8', timeout: 1_200_000 });
    const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', ...args, '-o', rOut], { encoding: 'utf8', timeout: 900_000 });
    return { t, r, tOut, rOut };
  };

  for (const c of CASES) {
    const label = c.flags.join(' ');
    const tag = label.replace(/[^a-z0-9]/gi, '');
    test(`${label}: byte-identical per family, and the same shared-parameter tally`, () => {
      const { t, r, tOut, rOut } = runBoth(c.flags, tag, '120', '3');
      expect(t.status).toBe(0);
      expect(r.status).toBe(0);

      // ★ THE PREMISE: the reference must actually POOL these slots, or "coupled" means nothing and
      //   the byte comparison below would be comparing two uncoupled runs that happen to agree.
      const shared = `${t.stdout}${t.stderr}`.split('\n').find((l) => l.includes('Shared (global) parameters'));
      expect(shared).toBeDefined();
      for (const s of c.slots) expect(shared).toContain(s);

      // INSTRUMENT 1 — the per-family bytes.  ⛔ Existence is asserted FIRST: comparing two files
      // that were never written reports "different" and reads exactly like a real divergence.
      const base = (p: string) => path.basename(p, '.sto');
      const fams = fs.readdirSync(dir).filter((f) => f.startsWith(`${base(tOut)}.fam`));
      expect(fams.length).toBe(2);
      for (const f of fams) {
        const rf = f.replace(base(tOut), base(rOut));
        expect(fs.existsSync(path.join(dir, rf))).toBe(true);
        expect(fs.readFileSync(path.join(dir, rf))).toEqual(fs.readFileSync(path.join(dir, f)));
      }

      // INSTRUMENT 2 — the acceptance tally, which `-o` cannot see: a shared-parameter accept can
      // flip without moving any family's output bytes.
      const tm = `${t.stdout}${t.stderr}`.match(TALLY);
      const rm = `${r.stdout}${r.stderr}`.match(TALLY);
      expect(tm).not.toBeNull();
      expect(rm).not.toBeNull();
      expect(rm![0]).toBe(tm![0]);
      // NON-VACUITY: a sweep that proposed nothing, or accepted nothing, would match trivially.
      expect(Number(tm![2])).toBeGreaterThan(0);
      expect(Number(tm![1])).toBeGreaterThan(0);
    }, 2_400_000);
  }

  test('--gtr x a rate mixture is REFUSED, and the reference still pools it — issue #73', () => {
    // ⛔⛔ A MEASURED REFERENCE DEFECT, refused rather than matched.  `ts/substmodels/gtr-pooled.ts`
    //    hands the mixture-FOLDED blocky generator to `pooledHolmesRubinStats`, which runs the
    //    SINGLE-CLASS `holmesRubinEStepAuto`, then indexes both the statistic and the matrix at BASE
    //    alphabet positions — so under +Γ/+I its pooled conditional comes from RATE CLASS 0 alone.
    //    Its single-family sibling routes a mixture through the pooled-across-rate-classes E-step
    //    (`\secref{gtrmixgibbs}`); the collection operator never got that fix.
    // ⚠ MIXING, not correctness: the Hastings uses the same statistic forward and reverse, so the
    //    reverse-E-step firewall keeps DB exact.  ⇒ the two tiers would sample the SAME law by
    //    different proposals and could not be byte-compared, which is why this is refused and not
    //    "ported with a tolerance".
    const { t, r } = runBoth(GTR_CASE.flags, 'gtrmix', '8', '3');
    // ★ THE PREMISE: the reference still POOLS these, so the refusal guards a real composition.
    const shared = `${t.stdout}${t.stderr}`.split('\n').find((l) => l.includes('Shared (global) parameters'));
    expect(shared).toBeDefined();
    for (const s of GTR_CASE.slots) expect(shared).toContain(s);
    expect(t.status).toBe(0);                                  // the reference RUNS it

    expect(r.status).toBe(1);
    // Pinned on the MESSAGE: an exit code cannot say which guard fired, and it must name the CAUSE
    // (not merely decline) or the next reader cannot tell a defect from an unported feature.
    expect(r.stderr).toContain('POOLED collection operator');
    expect(r.stderr).toContain('rate class');
    // ...and it must point at the composition that DOES work, so the refusal is not read as "the
    // coupled mixture is unported".
    expect(r.stderr).toContain('--gtr IS ported and byte-identical');
    // ...and it names the issue, so the defect has a durable home rather than living in a message.
    expect(r.stderr).toContain('issue #73');
  }, 2_400_000);

  test('the reference pools on the FLAG, not the mover weight — and refuses a collection with no mover', () => {
    // ★ THE MEASUREMENT THAT DECIDED THE PREDICATE.  Were sharing keyed on the weight, a zero-weight
    //   mixture would be a per-family constant; it is not — it stays pooled and the run is REFUSED.
    const args = ['-i', f0, '--families', f1, '-m', LG, '-n', '8', '-s', '3', '--gamma', '4',
      '--weight-gamma-alpha', '0'];
    const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...args, '-o', path.join(dir, 'zw-t.sto')],
      { encoding: 'utf8', timeout: 1_200_000 });
    const shared = `${t.stdout}${t.stderr}`.split('\n').find((l) => l.includes('Shared (global) parameters'));
    expect(shared).toContain('rates.gammaAlpha');          // pooled DESPITE the zero weight
    expect(t.status).not.toBe(0);                           // ...and then refused
    expect(`${t.stdout}${t.stderr}`).toContain('weight 0');

    // The native mirrors it BY NAME rather than panicking — an exit code cannot say which guard fired,
    // and a backtrace is the wrong tier of diagnosis for an ordinary argument mistake.
    const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', ...args, '-o', path.join(dir, 'zw-r.sto')],
      { encoding: 'utf8', timeout: 900_000 });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('every global/collection operator has weight 0');
    expect(r.stderr).not.toContain('panicked');
  }, 2_400_000);

  test('CONTROL: --families with NO mixture still runs natively — the port did not narrow the uncoupled cut', () => {
    const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', f0, '--families', f1, '-m', LG,
      '-n', '10', '-s', '3', '-o', path.join(dir, 'ctl.sto')], { encoding: 'utf8', timeout: 900_000 });
    expect(r.status).toBe(0);
    // ⚠ The families driver writes PER-FAMILY sinks (`<stem>.fam<N>.<ext>`), not the `-o` path itself.
    const written = fs.readdirSync(dir).filter((f) => f.startsWith('ctl.fam'));
    expect(written.length).toBe(2);
    for (const f of written) expect(fs.statSync(path.join(dir, f)).size).toBeGreaterThan(100);
  }, 900_000);
});
