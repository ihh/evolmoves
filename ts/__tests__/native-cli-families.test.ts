/**
 * `--families` (F2.8 multi-family linkage) — the native port's UNCOUPLED cut (F-1).
 *
 * `-i` plus each `--families` file is a COLLECTION of families that SHARE the canonical
 * substitution+indel parameters, each sampling its OWN tree + alignment.  This gate covers the cut
 * the native ports first: NO shared sampling terms, so the families are genuinely independent and
 * each runs on the FIXED `-m` parameters.
 *
 * ★★ THE MASTER REDUCTION, and it is the cell with teeth: **family 0 of an N-family run must be
 * BYTE-IDENTICAL to a SOLO run on that same file.**  ✔ The reference guarantees it by construction —
 * `familySeed(0)` returns the base seed unchanged (*"family 0 keeps the original seed so N=1 stays
 * bit-identical"*) — so this is the one assertion that fails if the per-family seeding is wrong in
 * either direction.  ⛔ Paired with a NON-VACUITY cell requiring family 1 to be a DIFFERENT chain:
 * without it, a stride that collapsed to 0 would make every family run the SAME chain and the
 * reduction would still pass.
 *
 * ⚠ The REFUSALS are pinned on their MESSAGE, never on `status !== 0` — an exit code cannot say which
 * guard fired, and four of the five are the reference's own wording, so a drift here means the two
 * tiers have stopped refusing the same thing.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const REPO = path.join(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const LG = path.join(__dirname, '__data__', 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(LG);

const F0 = ['# STOCKHOLM 1.0', '#=GF NH ((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.2)R;',
  'A ARNDCQEG', 'B ARNDCQEG', 'C ARNECQEG', 'D ARNDCQEH', '//'].join('\n') + '\n';
const F1 = ['# STOCKHOLM 1.0', '#=GF NH ((W:0.25,X:0.35)P:0.15,(Y:0.45,Z:0.55)Q:0.25)R;',
  'W GQCDNRAE', 'X GQCDNRAE', 'Y GQCENRAE', 'Z GQCDNRAH', '//'].join('\n') + '\n';

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

(ready ? describe : describe.skip)(`--families, uncoupled cut [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir!: string;
  let f0!: string;
  let f1!: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'families-'));
    f0 = path.join(dir, 'f0.stk'); fs.writeFileSync(f0, F0);
    f1 = path.join(dir, 'f1.stk'); fs.writeFileSync(f1, F1);
  });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const p = (n: string) => path.join(dir, n);
  const base = (o: string) => ['-m', LG, '--seed', '42', '--iterations', '20', '-o', o];

  test('MASTER REDUCTION: family 0 == a SOLO run on the same file, and family 1 differs', () => {
    expect(runNative(['-i', f0, '--families', f1, ...base(p('multi.sto'))]).status).toBe(0);
    expect(runNative(['-i', f0, ...base(p('solo.sto'))]).status).toBe(0);

    const fam0 = fs.readFileSync(p('multi.fam0.sto'), 'utf-8');
    const fam1 = fs.readFileSync(p('multi.fam1.sto'), 'utf-8');
    // THE reduction — family 0 keeps the base seed, so its chain IS the solo chain.
    expect(fam0).toBe(fs.readFileSync(p('solo.sto'), 'utf-8'));
    // ⛔ NON-VACUITY: a stride that collapsed to 0 would satisfy the line above for every family.
    expect(fam1).not.toBe(fam0);
  });

  test('N=3: every family runs, all three are DISTINCT chains, and family 0 still reduces', () => {
    const f2 = path.join(dir, 'f2.stk');
    fs.writeFileSync(f2, ['# STOCKHOLM 1.0', '#=GF NH ((K:0.2,L:0.3)P:0.2,(M:0.4,N:0.5)Q:0.3)R;',
      'K NRQEGCAD', 'L NRQEGCAD', 'M NRQDGCAD', 'N NRQEGCAH', '//'].join('\n') + '\n');
    expect(runNative(['-i', f0, '--families', f1, f2, ...base(p('n3.sto'))]).status).toBe(0);
    const out = [0, 1, 2].map((f) => fs.readFileSync(p(`n3.fam${f}.sto`), 'utf-8'));
    // The reduction holds at every N — `familySeed(0)` is the base seed regardless of how many
    // families follow it, so family 0's chain never depends on the collection's size.
    expect(out[0]).toBe(fs.readFileSync(p('solo.sto'), 'utf-8'));
    // ⛔ NON-VACUITY at N=3: all three must be DISTINCT, not merely "not equal to family 0" — a
    //    stride that aliased families 1 and 2 would pass a pairwise check against family 0 alone.
    expect(new Set(out).size).toBe(3);
  });

  test('the per-family outputs use the reference\'s `<base>.fam<f>.sto` naming', () => {
    expect(fs.existsSync(p('multi.fam0.sto'))).toBe(true);
    expect(fs.existsSync(p('multi.fam1.sto'))).toBe(true);
    // ⚠ and NOT the single-family path's `-o` file, which this mode never writes.
    expect(fs.existsSync(p('multi.sto'))).toBe(false);
  });

  test('both reference stderr notes are reproduced, including the UNCOUPLED discriminator', () => {
    const r = runNative(['-i', f0, '--families', f1, ...base(p('notes.sto'))]);
    expect(r.status).toBe(0);
    expect(r.stderr).toContain('Multi-family: 2 families (1 primary + 1 via --families).');
    // ★ This note is what says the run took the UNCOUPLED path; its absence would mean the families
    //   silently shared parameters (or silently did not).
    expect(r.stderr).toContain('No shared sampling terms — families share the FIXED -m parameters');
  });

  // ───────────────────────── F-4: the COUPLED path (shared indel rates) ─────────────────────────
  //
  // ⛔⛔ THE ACCEPTANCE COUNTS ARE THE DISCRIMINATING ASSERTION, NOT THE BYTES.  ✔ MEASURED: a build
  //    whose shared-parameter sweep accepted NOTHING (0/24 against the reference's 18/24, because a
  //    NaN `logAccept` does not reject reliably — `x < NaN` is false) produced `-o` output
  //    BYTE-IDENTICAL to the reference on every family.  The histories simply do not depend on the
  //    shared rates at this length, so a byte-only gate is GREEN against a completely inert sweep.
  //    The byte cell is kept — it is the faithfulness claim — but it is the WEAKER of the two.
  describe('coupled (--sample-indel): the shared-parameter sweep', () => {
    const coupledArgs = (o: string) =>
      ['-i', f0, '--families', f1, '-m', LG, '--seed', '42', '--iterations', '40', '--sample-indel', '-o', o];

    test('the sweep RUNS and accepts — the counts, not the bytes, are what proves it', () => {
      const r = runNative(coupledArgs(p('coupled.sto')));
      expect(r.status).toBe(0);
      const m = /Shared-parameter moves: (\d+)\/(\d+) accepted/.exec(r.stderr);
      expect(m).not.toBeNull();
      const [, acc, prop] = m!.map(Number);
      // 8 rounds x 3 movers (the reference's `rounds ?? 8` and its three indel axes).
      expect(prop).toBe(24);
      // ⛔ NON-VACUITY, and it is the cell that catches a silently-inert sweep: a coupling that
      //    accepts nothing is exactly what the NaN defect produced, and it looked like a pass.
      expect(acc).toBeGreaterThan(0);
    });

    test('the coupled run DIFFERS from the uncoupled one (the shared rates actually move)', () => {
      expect(runNative(coupledArgs(p('c-diff.sto'))).status).toBe(0);
      expect(runNative(['-i', f0, '--families', f1, ...base(p('u-diff.sto'))]).status).toBe(0);
      expect(fs.readFileSync(p('c-diff.fam0.sto'), 'utf-8'))
        .not.toBe(fs.readFileSync(p('u-diff.fam0.sto'), 'utf-8'));
    });

    test('the discriminating stderr note names the SHARED slot', () => {
      const r = runNative(coupledArgs(p('c-note.sto')));
      expect(r.stderr).toContain('Shared (global) parameters: indel.rates');
      expect(r.stderr).not.toContain('No shared sampling terms');
    });
  });

  test.each([
    ['--replica', ['--replica', '--rungs', '2'], '--families is single-chain only (not --replica).'],
    ['--time-tree', ['--time-tree'], '--families does not support --time-tree'],
    ['--target-ess', ['--target-ess', '50'], '--families does not support --auto / --target-ess'],
  ])('%s is refused with the REFERENCE\'s own wording', (_n, extra, needle) => {
    const r = runNative(['-i', f0, '--families', f1, ...base(p('refused.sto')), ...extra]);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.status).toBe(1);
    expect(r.stderr).toContain(needle);
  });

  // ★ RE-BASELINED by F-4: `--sample-indel` is no longer refused — its coupled path is PORTED and
  //   is covered by the `coupled` describe above.  The pin narrows to what IS still unported, and
  //   the reason is NOT effort: the reference samples shared GTR frequencies through a POOLED
  //   collection operator whose Holmes-Rubin statistics are summed over EVERY family, so reproducing
  //   it needs that operator rather than the per-family move.  This cell retires when F-5 lands.
  test.each([['--gtr']])(
    '%s is still the COUPLED path, refused BY NAME (not approximated)', (flag) => {
      // ⛔ The shared ('global') slots are exactly the canonical TKF92 parameter slots present in the
      //    prior terms, so sampling any of them couples the families.  Running them as independent
      //    would silently sample a DIFFERENT model than the one asked for — hence a refusal, not an
      //    approximation.  This cell RETIRES the day F-4 lands, which is the designed signal.
      const r = runNative(['-i', f0, '--families', f1, ...base(p('coupled.sto')), flag]);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.status).toBe(1);
      expect(r.stderr).toContain('is the COUPLED path');
      // The refusal must give the REAL reason — a reader told only "not ported" would try the
      // per-family move, which is the thing that does not reproduce the reference.
      expect(r.stderr).toContain('POOLED collection operator');
    });

  test('a family file with no `#=GF NH` tree is refused by name (the reference loads one too)', () => {
    const bad = path.join(dir, 'notree.stk');
    fs.writeFileSync(bad, '# STOCKHOLM 1.0\nW GQCDNRAE\nX GQCDNRAE\n//\n');
    const r = runNative(['-i', f0, '--families', bad, ...base(p('notree.sto'))]);
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('has no `#=GF NH` tree');
  });
});
