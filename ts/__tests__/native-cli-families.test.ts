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

/**
 * The SAME shape as `F1`, differing in exactly ONE character: `Z`'s last residue is an IUPAC `X`
 * (the fully-degenerate wildcard).  ⛔ That one character is the whole fixture — it makes the family
 * decode to an EXTENDED-alphabet index, which is the property the primary input does NOT have.
 * ⚠ Note `F1` already uses `X` as a TAXON NAME; the pre-existing fixtures carry no degenerate
 * RESIDUE anywhere, which is why none of them could express this.
 */
const F1_DEGENERATE = ['# STOCKHOLM 1.0', '#=GF NH ((W:0.25,X:0.35)P:0.15,(Y:0.45,Z:0.55)Q:0.25)R;',
  'W GQCDNRAE', 'X GQCDNRAE', 'Y GQCENRAE', 'Z GQCDNRAX', '//'].join('\n') + '\n';

/**
 * ★★ THE MIXDOM (F-7) FIXTURES — and they are SEPARATE from `F0`/`F1` for a MEASURED reason, not for
 * tidiness.  ψ is the WITHIN-GAP indel ordering, so a GAPLESS alignment gives it no freedom at all:
 * ✔ on `F0`/`F1` BOTH of the defects the F-7 port fixed are INVISIBLE — reverting either one leaves
 * the shared-parameter tally identical on all four cuts tried.  These three carry real gap structure,
 * and each perturbation is measured to bite on a named cell below.
 * ⚠ `MD_TRIAD` additionally has a DIFFERENT TREE SHAPE (3 taxa, one cherry + a leaf), so its branch
 * set is not a subset of `MD_QUAD`'s — which is what lets a collection distinguish a PER-FAMILY ψ
 * from a borrowed one (`mixdomColumnOrder` THROWS on a branch ψ lacks).
 */
const MD_QUAD = ['# STOCKHOLM 1.0', '#=GF NH ((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.2)R;',
  'A ARNDCQEGHI', 'B ARND--EGHI', 'C ARNECQEGHL', 'D ARNDCQ-GHI', '//'].join('\n') + '\n';
const MD_TRIAD = ['# STOCKHOLM 1.0', '#=GF NH ((W:0.25,X:0.35)P:0.15,Y:0.45)R;',
  'W GQCDNRAEKL', 'X GQ--NRAEKL', 'Y GQCDNRAEKM', '//'].join('\n') + '\n';
const MD_SIX = ['# STOCKHOLM 1.0',
  '#=GF NH (((M:0.2,N:0.3)P:0.1,(O:0.4,Q:0.2)S:0.2)T:0.15,(U:0.3,V:0.25)W:0.3)R;',
  'M MKWVTFISLLFLFSSAYS', 'N MKWVT--SLLFLFSSAYS', 'O MKWVTFISLLFL-SSAYS',
  'Q MKWVTFISLLFLFSSAYT', 'U MRWVTFISLLFLFSSAYS', 'V MKWVTFIS--FLFSSAYS', '//'].join('\n') + '\n';

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

/** The REFERENCE tier, spawned the same way — the only oracle for a coupled run's chain. */
const runReference = (a: string[]) =>
  spawnSync('npx', ['tsx', 'ts/cli/evolmoves.ts', 'mcmc', ...a],
    { encoding: 'utf-8', timeout: 600000, cwd: REPO });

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

  // ───────────────── F-5: the coupled GTR path (both movers) ─────────────────
  //
  // ⛔⛔ EVERY CELL HERE RUNS AT n=400, AND THE LENGTH IS LOAD-BEARING.  ✔ MEASURED: at n=40 the
  //    combined `--gtr --sample-indel` run was BYTE-IDENTICAL to the reference with the mover order
  //    WRONG — the per-family blocks are too short for a divergence in the shared parameters to
  //    reach the written histories.  At n=400 the same build DIFFERS.  A short-chain byte gate on a
  //    coupled sampler is a FALSE PASS; do not "speed this up" by lowering n.
  //
  // ⚠ And the acceptance counts are asserted BESIDE the bytes because the two fail differently: the
  //   counts caught a sweep that accepted nothing and a run that silently took the UNCOUPLED path,
  //   neither of which the bytes could see; the bytes caught a wrong mover ORDER that the counts
  //   could not (30/40 against 29/40 reads as near-agreement across genuinely different chains).
  // ★★ THE SHARED PRIOR IS COUNTED ONCE, AND THE BYTE CELLS BELOW ARE WHAT ENFORCE IT.
  //
  // `doc/proposals/rust-slot-scope-for-families.md` §6 increment 4 asks for "a gate that FAILS when
  // the shared prior is summed F times" — counting it per family targets `globalPrior^F` and skews
  // the stationary law, and it is the one property distinguishing a SHARED parameter from F
  // independent copies.  ✔ MEASURED 2026-12-20 by perturbing the accept to `d_prior * n`: the
  // `--sample-indel` and `--gtr + --sample-indel` cells BOTH go red.  So the property is enforced
  // here rather than by a dedicated cell.
  //
  // ⚠ A DECLARED NON-BITE, because the third cell does NOT move under that perturbation and a
  //   reader would otherwise read it as a hole: a `--gtr`-ONLY coupled run has `a_pi = 1.0`, a FLAT
  //   Dirichlet on the frequencies, and both GTR movers leave the exchangeabilities fixed — so
  //   `global_log_prior` is CONSTANT across the move, `d_prior` is exactly 0, and `0 * F` is 0.
  //   The perturbation is structurally unable to bite there; it is not that the cell is weak.
  describe('coupled --gtr (F-5)', () => {
    const LONG = '400';
    const cases: Array<{ name: string; extra: string[]; moves: string }> = [
      { name: '--gtr alone',            extra: ['--gtr'],                   moves: '11/16' },
      { name: '--sample-indel alone',   extra: ['--sample-indel'],          moves: '24/24' },
      { name: '--gtr + --sample-indel', extra: ['--gtr', '--sample-indel'], moves: '29/40' },
    ];
    test.each(cases)('$name: native == reference on BOTH instruments', ({ extra, moves }) => {
      const out = p(`f5-${extra.join('')}.sto`);
      const r = runNative(['-i', f0, '--families', f1, '-m', LG, '--seed', '42',
                           '--iterations', LONG, ...extra, '-o', out]);
      expect(r.status).toBe(0);
      // (a) the sweep's own acceptance, verbatim — this is the reference's line, tie convention included.
      expect(r.stderr).toContain(`Shared-parameter moves: ${moves} accepted`);
      // (b) and the chains themselves.
      const ref = runReference(['-i', f0, '--families', f1, '-m', LG, '--seed', '42',
                                '--iterations', LONG, ...extra, '-o', p('f5-ref.sto')]);
      expect(ref.status).toBe(0);
      for (const fam of [0, 1]) {
        expect(fs.readFileSync(out.replace(/\.sto$/, `.fam${fam}.sto`))).toEqual(
          fs.readFileSync(p('f5-ref.sto').replace(/\.sto$/, `.fam${fam}.sto`)));
      }
    }, 600_000);

    test('a rate mixture on a coupled --gtr run is refused BY NAME, naming the reference defect', () => {
      const r = runNative(['-i', f0, '--families', f1, '-m', LG, '--seed', '42',
                           '--iterations', '10', '--gtr', '--gamma', '4', '-o', p('f5-mix.sto')]);
      expect(r.status).not.toBe(0);
      // ⛔⛔ RE-BASED 2026-12-21, and STRICTLY STRONGER rather than loosened — the designed signal of a
      //    refusal pin going red when its refusal is deliberately replaced.  The old cell pinned a
      //    `--gtr`-SPECIFIC message, and that guard was keyed `gtr && (gamma || invariable)`.
      //    ✔ MEASURED: the owner is the RATE MIXTURE itself — a `--families --gamma 4` run with NO
      //    `--gtr` fell straight through that guard and ran N INDEPENDENT families, each sampling its
      //    OWN `rates.gammaAlpha`, i.e. targeting `prior^F` instead of `prior`.  The reference POOLS
      //    `rates.gammaAlpha` + `rates.gammaK` (its own "Shared (global) parameters" line).  So the
      //    broader guard now fires FIRST here, and this cell asserts the stronger fact: the refusal
      //    must NAME the pooled slots and the CONSEQUENCE, not merely decline.
      // ⛔⛔ RE-BASED AGAIN 2026-12-22, and STRICTLY STRONGER for the SECOND time — the designed
      //    signal firing on its own increment.  The coupled rate mixture is now PORTED (48 cuts
      //    byte-identical with the tally equal), so the broad "not ported" refusal is GONE and what
      //    survives is narrower AND better founded: `--gtr` × a mixture is refused because the
      //    REFERENCE's pooled collection operator runs the SINGLE-CLASS Holmes-Rubin E-step over the
      //    mixture-FOLDED blocky generator and reads it at base-alphabet indices, so its pooled
      //    conditional comes from RATE CLASS 0 alone (issue #73).  ⇒ this cell now requires the
      //    message to name the CAUSE, which a "not ported" wording could never do.
      expect(r.stderr).toContain('POOLED collection operator');
      expect(r.stderr).toContain('rate class 0 alone');
      expect(r.stderr).toContain('issue #73');
      // ...and it must point at the composition that DOES work, so a reader cannot mistake this for
      // "the coupled mixture is unported".
      expect(r.stderr).toContain('--gtr IS ported and byte-identical');
      // ...and the mixture-free coupled --gtr cut must STILL run, so the broader guard did not eat a
      // shipped capability — the anti-over-refusal control this estate requires beside every widening.
      const ok = runNative(['-i', f0, '--families', f1, '-m', LG, '--seed', '42',
                            '--iterations', '10', '--gtr', '-o', p('f5-nomix.sto')]);
      expect(ok.status).toBe(0);
    });
  });

  // ★ RE-BASELINED TWICE, by F-4 then F-5: `--sample-indel` and `--gtr` are both PORTED now (see the
  //   coupled describes above).  The pin narrows each time to what is STILL unported rather than
  //   being loosened — a refusal pin SHOULD go red the day its refusal is deliberately retired.
  //   ⚠ The probe is valid on this fixture: ✔ checked that `--sample-cmixture` with a plain `-m` hits
  //   the COUPLED refusal FIRST, not a "requires a mixture model" error, so the cell fails for the
  //   reason it claims.  Retires when the C-mixture coupled path lands.
  test.each([['--sample-cmixture']])(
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
      // The real reason — a reader told only "not ported" would reach for the GTR shape, and the
      // C-mixture's shared state is a different object entirely.
      expect(r.stderr).toContain('per-class profile set');
    });

  // ──────────────────────────────────────────────────────────────────────────────────────────────
  // F-6 — `extended_obs` IS A PROPERTY OF THE COLLECTION, and reading it off the PRIMARY was a
  // reachable CAPABILITY LOSS.
  //
  // ✔ MEASURED on the shipped binary BEFORE the fix: a clean primary plus one `--families` member
  // whose only unusual character is an IUPAC `X` PANICKED — `NaN logAccept`, exit **101** — where
  // the reference runs the same input at exit 0 and writes both families.  The primary's
  // `uses_extended = false` installed `ObsTable::legacy()` (the identity broadcast) while the
  // family's own parse emitted an EXTENDED index, so the Felsenstein leaf fill addressed a row that
  // table has no entry for.
  //
  // ★ The ASYMMETRY is what identified the mechanism, and it is why all FOUR combinations are cells
  // rather than only the failing one: with the files SWAPPED the run was already clean, because
  // `ObsTable::iupac` is a strict WIDENING of the identity table.  A "fix" that simply installed the
  // IUPAC table unconditionally would pass the failing cell too; these four pin that neither
  // same-kind control moved.
  // ──────────────────────────────────────────────────────────────────────────────────────────────
  describe('F-6: the obs table is the COLLECTION\'s, not the primary\'s', () => {
    let fDeg!: string;
    beforeAll(() => { fDeg = path.join(dir, 'f1deg.stk'); fs.writeFileSync(fDeg, F1_DEGENERATE); });

    test.each([
      ['clean(-i) + clean(--families)', () => [f0, f1], 'cc'],
      ['clean(-i) + X(--families)     ', () => [f0, fDeg], 'cx'],  // ← the defect
      ['X(-i)     + clean(--families) ', () => [fDeg, f1], 'xc'],
      ['X(-i)     + X(--families)     ', () => [fDeg, fDeg], 'xx'],
    ])('%s runs clean', (_label, files, tag) => {
      const [a, b] = files();
      const r = runNative(['-i', a, '--families', b, ...base(p(`${tag}.sto`))]);
      // ⛔ Pinned on the PANIC's own message as well as the exit code: an exit code cannot say which
      //    guard fired, and this one has a very specific tell.
      expect(r.stderr).not.toContain('NaN logAccept');
      expect(r.stderr).not.toContain('panicked at');
      expect(r.status).toBe(0);
      expect(fs.existsSync(p(`${tag}.fam0.sto`))).toBe(true);
      expect(fs.existsSync(p(`${tag}.fam1.sto`))).toBe(true);
    });

    test('NON-VACUITY: the degenerate residue survives to the output as an `X`', () => {
      // Without this the four cells above are satisfied by a run that silently DROPPED the
      // degenerate row — which is exactly what the pre-2026-10-28 ingest did (a zero-homology MSA
      // at exit 0).  The native renders against the EXTENDED observed alphabet, so a decoded `X`
      // prints as `X` rather than the generic `*` placeholder.
      expect(runNative(['-i', f0, '--families', fDeg, ...base(p('nv.sto'))]).status).toBe(0);
      const fam1 = fs.readFileSync(p('nv.fam1.sto'), 'utf-8');
      const residueRows = fam1.split('\n').filter((l) => /^Z\s/.test(l));
      expect(residueRows.length).toBeGreaterThan(0);
      expect(residueRows.join('')).toContain('X');
    });

    test('⛔ CAPABILITY: a degenerate family makes the extended-obs owner refusal fire for the COLLECTION', () => {
      // ★★ THE LOAD-BEARING CELL, and the reason the fix is UPSTREAM of `NativeRunConfig` rather
      //    than inside the families driver.  `cfg.extended_obs` also drives
      //    `extended_leaf_obs_uncomposed_owner`; `--sample-raser`'s peel runs over the m*A COMPOUND
      //    alphabet while the observation table is built over the BASE one, so it cannot index it.
      //    Widening only the driver's own table would have turned the panic into an exit-0 run
      //    against that owner — a plausible wrong answer, strictly worse than the crash it replaced.
      const r = runNative(['-i', f0, '--families', fDeg, ...base(p('cap.sto')), '--sample-raser']);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.status).toBe(1);
      expect(r.stderr).toContain('EXTENDED observed residue');
      expect(r.stderr).toContain('--sample-raser');
    });

    test('NON-VACUITY: the same owner on an ALL-CANONICAL collection still RUNS', () => {
      // Without this, the refusal above is satisfied by a binary that refuses `--sample-raser` with
      // `--families` for any reason at all — so it would not be evidence about the degenerate
      // family.  ⇒ the refusal is caused by the COLLECTION's alphabet, nothing else.
      const r = runNative(['-i', f0, '--families', f1, ...base(p('capok.sto')), '--sample-raser']);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.status).toBe(0);
    });
  });

  test('a family file with no `#=GF NH` tree is refused by name (the reference loads one too)', () => {
    const bad = path.join(dir, 'notree.stk');
    fs.writeFileSync(bad, '# STOCKHOLM 1.0\nW GQCDNRAE\nX GQCDNRAE\n//\n');
    const r = runNative(['-i', f0, '--families', bad, ...base(p('notree.sto'))]);
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('has no `#=GF NH` tree');
  });
});

/**
 * ⛔⛔ THE TWO COUPLED OWNERS THAT WERE SILENTLY RUNNING UNCOUPLED (2026-12-21).
 *
 * The reference POOLS five slot families across a `--families` collection; the native coupled driver
 * knows two of them.  ✔ MEASURED on this very fixture, reading the reference's own
 * `Shared (global) parameters:` line:
 *
 *   --sample-indel   → indel.rates                                    ported (F-4)
 *   --gtr            → gtr.{exchangeabilities,frequencies,normalize}   ported (F-5)
 *   --sample-mixfrag → mixfrag.mixture                                 ⛔ NOT ported
 *   --sample-mixdom  → mixdom.{sub.frequencies,sub.exchangeabilities,indel,top.kappa,top.nu}  ⛔
 *   --sample-raser / --sample-cat → NOTHING (genuinely per-family)
 *
 * Before this the native printed `No shared sampling terms` for all four and ran N INDEPENDENT
 * families at exit 0, so each family walked its OWN copy of a shared parameter — targeting
 * `prior^F` instead of `prior`, a DIFFERENT STATIONARY LAW rather than a slower chain, with every
 * output file looking normal.  Same defect class as the `--gtr --families` one F-5 fixed.
 *
 * ★ THE GATE PINS THE MEASUREMENT, NOT JUST THE REFUSAL.  Asserting only "the native exits 1" would
 * keep passing if the reference ever stopped pooling, i.e. if the refusal became unnecessary; and it
 * would say nothing about WHY.  So each cell also requires the reference to pool that owner by name.
 * ⇒ when the coupled samplers are ported, this goes red at the refusal leg and the row is lifted
 * deliberately — the designed signal, not a loosened assertion.
 */
(ready ? describe : describe.skip)('--families, the coupled owners that are NOT ported', () => {
  let dir!: string;
  let f0!: string;
  let f1!: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fam-coupled-'));
    f0 = path.join(dir, 'f0.stk'); fs.writeFileSync(f0, F0);
    f1 = path.join(dir, 'f1.stk'); fs.writeFileSync(f1, F1);
  });
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

  const argv = (flag: string, out: string) =>
    ['-i', f0, '--families', f1, '-m', LG, '-n', '16', '-s', '3', '-o', path.join(dir, out), flag];

  /**
   * ★ THE `--sample-mixdom` ROW IS GONE because the sampler LANDED (F-7) — re-based onto byte
   * identity in the describe below, not loosened.  That is the signal this gate was built to give:
   * its own header says *"when the coupled samplers are ported, this goes red at the refusal leg and
   * the row is lifted deliberately"*.  It did, and it was.
   */

  /**
   * ★ THE CONTROL, and it is what keeps the two refusals narrow.  `--sample-raser` pools NOTHING on
   * the reference, so the native's uncoupled handling of it is CORRECT — a blanket "refuse every
   * sampled owner under --families" would have deleted a configuration that agrees.
   */
  test('--sample-raser pools nothing on the reference, so the native runs it uncoupled', () => {
    const ref = runReference(argv('--sample-raser', 'ref-raser.sto'));
    expect(ref.status).toBe(0);
    expect(ref.stderr ?? '').not.toContain('Shared (global) parameters');

    const nat = runNative(argv('--sample-raser', 'nat-raser.sto'));
    expect(nat.status).toBe(0);
    expect(nat.stderr).toContain('No shared sampling terms');
  }, 900000);

  /** `--sample-mixfrag` WITHOUT a collection is untouched — the refusal is about the composition. */
  test('--sample-mixfrag alone is unaffected', () => {
    const r = runNative(['-i', f0, '-m', LG, '-n', '16', '-s', '3',
      '-o', path.join(dir, 'solo.sto'), '--sample-mixfrag']);
    expect(r.status).toBe(0);
  }, 600000);
});

/**
 * ★ `--sample-mixfrag` IS PORTED (F-6) — the cell its refusal row became.
 *
 * ⛔ The refusal gate above went red the day the sampler landed, which is the signal it was built to
 * give; it is RE-BASED onto byte identity here rather than loosened.  ⚠ The byte comparison is NOT
 * the load-bearing half on this fixture: ✔ MEASURED, a `--sample-mixfrag` collection and a
 * `--sample-indel` one produce the SAME `-o` bytes at n=120, because the per-family blocks are
 * seeded independently of the sweep and no accept decision flipped.  What IS config-sensitive is the
 * SHARED-PARAMETER TALLY (14/16, 15/16, 16/16, 24/24, 28/32, 37/40 across the cuts measured), so the
 * gate asserts the tally cross-tier as well as the bytes — the lesson this estate recorded when a
 * `--gtr --families` byte gate stayed green against a dead sampler.
 */
(ready ? describe : describe.skip)('--families, the COUPLED mixfrag cut (F-6)', () => {
  let dir!: string;
  let f0!: string;
  let f1!: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fam-mixfrag-'));
    f0 = path.join(dir, 'f0.stk'); fs.writeFileSync(f0, F0);
    f1 = path.join(dir, 'f1.stk'); fs.writeFileSync(f1, F1);
  });
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

  const tally = (s: string) => /Shared-parameter moves: (\d+)\/(\d+)/.exec(s ?? '')?.[0];

  test.each([
    ['seed 3, n=40', ['-n', '40', '-s', '3'], ['--sample-mixfrag']],
    ['seed 11, n=120', ['-n', '120', '-s', '11'], ['--sample-mixfrag']],
    // ★ The two MULTI-OWNER cuts: five movers and four, so the sweep's weighted pick indexes a
    //   list whose ORDER is the reference's term order.
    ['mixfrag + indel', ['-n', '120', '-s', '5'], ['--sample-mixfrag', '--sample-indel']],
    ['mixfrag + gtr', ['-n', '120', '-s', '5'], ['--sample-mixfrag', '--gtr']],
  ])('%s: byte-identical to the reference, with the same shared-parameter tally', (_lbl, run, flags) => {
    const out = (tag: string) => path.join(dir, `${tag}.sto`);
    const argv = (tag: string) =>
      ['-i', f0, '--families', f1, '-m', LG, ...run, '-o', out(tag), ...flags];

    const nat = runNative(argv('nat'));
    const ref = runReference(argv('ref'));
    expect(nat.status).toBe(0);
    expect(ref.status).toBe(0);

    // (1) The sweep RAN and both tiers accepted the same shared-parameter moves — the instrument
    //     with power here, and the one a dead sampler cannot fake.
    const t = tally(nat.stderr);
    expect(t).toBeDefined();
    expect(t).toBe(tally(ref.stderr));
    expect(nat.stderr).toContain('mixfrag.mixture');

    // (2) …and every family's history is byte-identical.
    for (const f of [0, 1]) {
      expect(fs.readFileSync(out('nat').replace(/\.sto$/, `.fam${f}.sto`), 'utf-8'))
        .toBe(fs.readFileSync(out('ref').replace(/\.sto$/, `.fam${f}.sto`), 'utf-8'));
    }
  }, 1200000);

  /** A FIXED `--mixfrag` mixture is shared as CONFIGURATION, so it stays the UNCOUPLED cut. */
  test('a FIXED --mixfrag mixture is not a coupled owner', () => {
    const r = runNative(['-i', f0, '--families', f1, '-m', LG, '-n', '40', '-s', '3',
      '-o', path.join(dir, 'fixed.sto'), '--mixfrag']);
    expect(r.status).toBe(0);
    expect(r.stderr).toContain('No shared sampling terms');
  }, 600000);
});

/**
 * ★★ `--sample-mixdom` IS PORTED (F-7) — the fifth `GLOBAL_SLOTS_*` family, and the cell its refusal
 * row became.  The reference pools five slots (`mixdom.{sub.frequencies,sub.exchangeabilities,indel,
 * top.kappa,top.nu}`) while each family keeps its own tree, alignment and within-gap ordering ψ.
 *
 * ⛔⛔ THE SHARED-PARAMETER TALLY IS THE LOAD-BEARING ASSERTION AND THE BYTES ARE NOT — measured.
 * ✔ Under this owner the final alignment COINCIDES WITH THE INPUT on every fixture tried, at n up to
 * 200, while the sampler works hard: a single-family run reports `alignBranch 30/30`,
 * `alignNode 19/27`, `alignSubtree 6/36` accepted (the premise cell below).  alignBranch is a
 * full-envelope GIBBS move, so accepting it every time and landing back on the same alignment is
 * ordinary.  ⇒ a byte comparison here largely compares two files that both equal the input, and
 * would stay green against a dead sweep.  ✔ BOTH divergences this port closed were in fact first
 * seen as a TALLY with every output file byte-identical (native 40/48 vs the reference's 38/48).
 * ⚠ The tally is also the ONLY acceptance instrument either tier exposes under `--families`:
 * `--move-stats` writes no file there and the reference prints one line (port-debt I-10).
 *
 * ★ EACH CELL NAMES THE PERTURBATION IT IS MEASURED TO CATCH, so none can be "simplified" away:
 *   · `psi-seed`     — revert the up-front ψ seeding (every block seeds its own ψ from its own rng)
 *   · `psi-proposal` — hand ψ to the data-informed proposals instead of the plain column order
 * ⛔⛔ AND THE FIXTURES ARE `MD_*`, NOT `F0`/`F1`, FOR EXACTLY THIS REASON: ✔ on the gapless `F0`/`F1`
 * BOTH perturbations leave the tally IDENTICAL on all four cuts — ψ is a WITHIN-GAP ordering, so a
 * gapless fixture cannot express either defect.  A gate written on them would have been vacuous.
 */
(ready ? describe : describe.skip)('--families, the COUPLED MixDom cut (F-7)', () => {
  let dir!: string;
  let quad!: string;
  let triad!: string;
  let six!: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fam-mixdom-'));
    quad = path.join(dir, 'quad.stk'); fs.writeFileSync(quad, MD_QUAD);
    triad = path.join(dir, 'triad.stk'); fs.writeFileSync(triad, MD_TRIAD);
    six = path.join(dir, 'six.stk'); fs.writeFileSync(six, MD_SIX);
  });
  afterAll(() => fs.rmSync(dir, { recursive: true, force: true }));

  const tally = (x: string) => /Shared-parameter moves: (\d+)\/(\d+)/.exec(x ?? '');

  test.each([
    // label                        primary   extra                 n      seed   catches
    ['3 families, n=32 (BOTH)',     () => six,   () => ['quad', 'triad'], '32',  '23'],
    ['3 families, n=24 (proposal)', () => six,   () => ['quad', 'triad'], '24',  '23'],
    ['2 families, n=120 (seed)',    () => quad,  () => ['triad'],         '120', '3'],
    ['3 families, n=120 (seed)',    () => six,   () => ['quad', 'triad'], '120', '5'],
  ])('%s: same shared-parameter tally, byte-identical families', (_lbl, prim, extraNames, n, seed) => {
    const byName: Record<string, string> = { quad, triad, six };
    const extra = extraNames().map((k) => byName[k]);
    const out = (tag: string) => path.join(dir, `${tag}-${n}-${seed}.sto`);
    const argv = (tag: string) =>
      ['-i', prim(), '--families', ...extra, '-m', LG, '-n', n, '-s', seed,
        '-o', out(tag), '--sample-mixdom'];

    const nat = runNative(argv('nat'));
    const ref = runReference(argv('ref'));
    expect(nat.status).toBe(0);
    expect(ref.status).toBe(0);

    // (1) THE LOAD-BEARING ONE.
    const t = tally(nat.stderr);
    expect(t).not.toBeNull();
    expect(t![0]).toBe(tally(ref.stderr)?.[0]);
    // …and NON-VACUOUS: all six movers ran every round, and the sweep neither rejected nor
    // accepted everything (a dead sweep and a degenerate one both look like agreement otherwise).
    expect(Number(t![2])).toBe(48);
    expect(Number(t![1])).toBeGreaterThan(0);
    expect(Number(t![1])).toBeLessThan(48);

    // (2) …pooling the five slots the reference names, on BOTH tiers.
    for (const slot of ['mixdom.sub.frequencies', 'mixdom.sub.exchangeabilities', 'mixdom.indel',
      'mixdom.top.kappa', 'mixdom.top.nu']) {
      expect(nat.stderr).toContain(slot);
      expect(ref.stderr).toContain(slot);
    }

    // (3) …and every family byte-identical cross-tier (the cheap half — see the header).
    for (let f = 0; f < 1 + extra.length; f++) {
      expect(fs.readFileSync(out('nat').replace(/\.sto$/, `.fam${f}.sto`), 'utf-8'))
        .toBe(fs.readFileSync(out('ref').replace(/\.sto$/, `.fam${f}.sto`), 'utf-8'));
    }
  }, 1800000);

  /**
   * ★ THE PREMISE the byte half rests on: the per-family block genuinely SAMPLES, not frozen.
   * ⛔ Measured in a SINGLE-family run because `--move-stats` writes no file under `--families`
   * (port-debt I-10) — the one configuration where the instrument exists.  Without it, "the families
   * came back byte-identical" is satisfied by a sweep that does nothing.
   */
  test('the per-family block really samples under this owner (align moves fire and accept)', () => {
    const stats = path.join(dir, 'solo-stats.tsv');
    const r = runNative(['-i', quad, '-m', LG, '-n', '200', '-s', '3',
      '-o', path.join(dir, 'solo-md.sto'), '--sample-mixdom', '--move-stats', stats]);
    expect(r.status).toBe(0);
    const rows = new Map(fs.readFileSync(stats, 'utf-8').split('\n').slice(1)
      .filter(Boolean).map((l) => { const [m, a, p] = l.split('\t'); return [m, [Number(a), Number(p)]] as const; }));
    for (const mv of ['alignBranch', 'alignNode', 'alignSubtree']) {
      const row = rows.get(mv);
      expect(row).toBeDefined();
      expect(row![1]).toBeGreaterThan(0);   // proposed
      expect(row![0]).toBeGreaterThan(0);   // …and accepted
    }
  }, 900000);

  /**
   * ★ ψ IS PER-FAMILY, pinned as a precondition rather than inferred.  `mixdomColumnOrder` THROWS
   * when ψ lacks a path for a branch, so a collection of DIFFERENT TREE SHAPES completing at exit 0
   * is positive evidence that each family seeds its own ψ — on BOTH tiers.  ⛔ This is the cell that
   * refutes the F-7 refusal's recorded root cause (*"ψ is a global slot frozen at family 0's draw"*),
   * so it asserts the REFERENCE's behaviour too: if the reference ever did freeze ψ, it goes red there.
   */
  test('a collection of different tree shapes runs on BOTH tiers (ψ is per-family)', () => {
    const argv = (tag: string) => ['-i', quad, '--families', triad, '-m', LG, '-n', '24', '-s', '13',
      '-o', path.join(dir, `${tag}-shape.sto`), '--sample-mixdom'];
    const nat = runNative(argv('nat'));
    const ref = runReference(argv('ref'));
    expect(ref.status).toBe(0);
    expect(nat.status).toBe(0);
    expect(nat.stderr).not.toContain('has no path for branch');
    expect(ref.stderr).not.toContain('has no path for branch');
  }, 900000);
});
