/**
 * ★★ **W6.B `--checkpoint`/`--resume` MODEL COVERAGE — the row re-measured, SEVEN refused members
 * narrowed to FOUR.**
 *
 * The refusal's recorded blocker was *"its latent state is not captured in the checkpoint snapshot"*.
 * ✔ Re-measured 2026-12-26 with the guard lifted, that blocker had been DISCHARGED for three of the
 * seven by the generic slot + adaptation channels (`Snapshot.extra` / `Snapshot.adapt`), and the
 * message's own hand-written SUPPORTED LIST had gone stale in the other direction — it named
 * `--partition` and C-mixture as unsupported days after phase 3 lifted them.  The message is now
 * DERIVED from the conjunct that fires, so there is no second list left to drift.
 *
 * ⛔⛔ **THE CUT POINT IS THE FINDING, and it is why every cell here uses 150 + 250 rather than the
 * obvious 100 + 100.**  ✔ MEASURED on 2026-12-26, while `--sample-mixfrag` STILL had no checkpoint
 * resident and its sampled fragtype mixture was absent from the snapshot entirely: it was
 * **byte-identical** on `-o` AND on the whole checkpoint at straight-200 vs 100+100, and **DIFFERED
 * on both** at straight-400 vs 150+250.  At the earlier cut the mixture has not moved far enough for
 * the missing transport to express itself.  ⇒ a resume gate written at ONE arbitrary cut can be
 * GREEN against a completely absent carry — the [[check-the-move-actually-fired]] trap relocated
 * from the move WEIGHT to the CUT POINT.  Do not "simplify" these cells back to a shorter chain.
 *
 * ★ That member is now a LIFTED row rather than a refused one (`MixFragResident` closed the gap the
 * same day), so its cell is the one place this suite's cut point is pinned by the member it was
 * derived from: at 150 + 250 it passes, and the measurement above records that at 100 + 100 it would
 * have passed with the carry entirely missing.
 *
 * ⚠ **AND A FLAG CAN BE INERT ON THE FIXTURE.**  ✔ MEASURED: a bare `--mixfrag` (the bundled F=2
 * mixture) produces output BYTE-IDENTICAL to a run with no flag at all on this 4-taxon protein
 * fixture, so a straight-vs-resume comparison under it would be comparing two base-TKF92 chains.
 * Every lifted member therefore carries a LIVENESS precondition — the flag must MOVE the chain
 * against a no-flag control — and `--mixfrag` is passed an explicit mixture that does.
 *
 * ★ Two of the three lifted members make the native a deliberate SUPERSET, which is the disposition
 * this repo already records for `--checkpoint × --time-tree`.  ✔ MEASURED on the reference: it
 * ACCEPTS `--trait-ctmc` and `--electric-monk` with `--checkpoint`, writes a checkpoint, exits 0 —
 * and then DIES on `--resume` with an uncaught Node exception (`traitCTMCTerm: no
 * 'phylogeography.deme' leaf annotations on this history`; `CIGAR for child 0 (id A): child length 11
 * ≠ stored 10`).  Writing an unresumable checkpoint at exit 0 is worse than refusing, so the native
 * is the better tier and there is no cross-tier leg to compare against — these cells are
 * native-only straight-vs-resume by necessity, not by preference.
 *
 * ⚠ The surviving refusals are pinned on the MESSAGE, never on `status !== 0`: an exit code cannot
 * say which guard fired.
 *
 * ★ The refusal message ENUMERATES the models that DO resume, and every name in it is pinned
 * somewhere rather than taken on trust — `--mixfrag` / `--trait-ctmc` / `--electric-monk` /
 * `--partition` / `--sample-cmixture` here; `--sample-tkfdp` and `--sample-raser-persite` in
 * `native-cli-latent-state-refusals.test.ts`; `--time-tree` with a simple tree prior in
 * `native-cli-resume-mode2.test.ts`.  ⛔ A sentence in a refusal is the one part a reader cannot
 * check against the code, which is exactly how the retired message came to name `--partition` and
 * C-mixture as unsupported days after they were lifted.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const LG = path.join(__dirname, '__data__', 'lg.json');
const C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(LG) && fs.existsSync(C10);

const NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

// ⛔ The DISCRIMINATING cut.  See the header: 100 + 100 is measured VACUOUS for the one member whose
//    carry is genuinely absent, so a shorter chain here would certify nothing.
const TOTAL = 400;
const CUT = 150;

(ready ? describe : describe.skip)(
  `native --checkpoint/--resume model coverage [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir!: string;
    let input!: string;
    let demes!: string;
    let dates!: string;
    let mixf!: string;
    const p = (n: string) => path.join(dir, n);
    const run = (a: string[]) =>
      spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-s', '42', ...a],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
    /** The same argv on the REFERENCE tier — used only to assert the MIRROR claim, never for parity. */
    const runTs = (a: string[]) =>
      spawnSync('npx', ['tsx', path.join(REPO, 'ts/cli/evolmoves.ts'), 'mcmc',
        '-i', input, '-m', LG, '-s', '42', ...a],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });

    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-resume-cov-'));
      input = p('in.sto');
      fs.writeFileSync(input, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
      demes = p('demes.tsv');
      fs.writeFileSync(demes, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
      dates = p('dates.tsv');
      fs.writeFileSync(dates, 'A\t2020.0\nB\t2020.5\nC\t2021.0\nD\t2021.5\n');
      mixf = p('mixf.json');
      // ⚠ An EXPLICIT mixture, because the bundled default is measured INERT on this fixture.
      fs.writeFileSync(mixf, '{"exts":[0.05,0.92],"weights":[0.35,0.65]}');
    });
    afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

    // ── the three members this row LIFTED ──────────────────────────────────────────────────────────
    const LIFTED: Array<{ tag: string; flags: () => string[] }> = [
      { tag: 'mixfrag (FIXED mixture)', flags: () => ['--mixfrag', mixf] },
      { tag: 'trait-ctmc', flags: () => ['--trait-ctmc', 'x,y', '--trait-data', demes] },
      // ⚠ BSSVS is the CONDITIONAL slot: `trait.indicators` is declared only when it is on, and
      //    `restore_slots` refuses a present/absent mismatch by name.  An IntegerArray that silently
      //    restored as all-zero would be a trait model with no reachable transitions, so the
      //    conditional arm gets its own cell rather than riding on the unconditional one.
      { tag: 'trait-ctmc + bssvs', flags: () => ['--trait-ctmc', 'x,y', '--trait-data', demes, '--trait-bssvs'] },
      { tag: 'electric-monk', flags: () => ['--electric-monk'] },
      // ★ LIFTED 2026-12-26 — the LAST member of this suite's refusal list, and the one this file's
      //   own header names as the member whose cut point is the whole finding.  The gap was
      //   STRUCTURAL rather than arithmetic: MixFrag's state lived as FOUR loose `EngineState`
      //   fields, so there was no resident for `declare_checkpoint_residents!` to NAME, the generic
      //   `capture_sampled_slots()` channel carried NOTHING for it, and a resume restarted the
      //   mixture from the start value while the rng stream continued.
      //   ⛔ This cell runs at the suite's 150+250 cut DELIBERATELY: ✔ MEASURED, the obvious
      //   100+100 agreed even with the carry COMPLETELY ABSENT, because the mixture has not moved
      //   far enough by then for the missing transport to express itself.
      { tag: 'sample-mixfrag', flags: () => ['--sample-mixfrag', mixf] },
    ];

    for (const c of LIFTED) {
      const tag = c.tag.replace(/\W+/g, '_');
      test(`${c.tag}: the flag MOVES the chain against a no-flag control (liveness precondition)`, () => {
        const a = run(['-n', String(TOTAL), '-o', p(`${tag}-noflag.sto`)]);
        const b = run(['-n', String(TOTAL), '-o', p(`${tag}-flag.sto`), ...c.flags()]);
        expect(a.status).toBe(0);
        expect(b.status).toBe(0);
        expect(fs.readFileSync(p(`${tag}-noflag.sto`), 'utf-8'))
          .not.toBe(fs.readFileSync(p(`${tag}-flag.sto`), 'utf-8'));
      });

      test(`${c.tag}: straight-${TOTAL} == ${CUT}+${TOTAL - CUT} resume, on -o AND the whole checkpoint`, () => {
        const s = run(['-n', String(TOTAL), '-o', p(`${tag}-s.sto`), '--checkpoint', p(`${tag}-s.json`), ...c.flags()]);
        const a = run(['-n', String(CUT), '-o', p(`${tag}-a.sto`), '--checkpoint', p(`${tag}-cut.json`), ...c.flags()]);
        const r = run(['-n', String(TOTAL - CUT), '-o', p(`${tag}-r.sto`), '--resume', p(`${tag}-cut.json`),
          '--checkpoint', p(`${tag}-r.json`), ...c.flags()]);
        for (const [leg, res] of [['straight', s], ['cut', a], ['resume', r]] as const) {
          if (res.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[${c.tag} ${leg}]`, res.stderr); }
          expect(res.status).toBe(0);
          expect(res.stderr).not.toContain('panicked at');
          expect(res.stderr).not.toContain('--checkpoint/--resume is refused');
        }
        // ⛔ NON-VACUITY FIRST: the two legs must be a real cut, or everything below is trivial.
        expect(fs.readFileSync(p(`${tag}-a.sto`), 'utf-8'))
          .not.toBe(fs.readFileSync(p(`${tag}-s.sto`), 'utf-8'));
        // THE assertion, on both layers — `-o` is the known-blind one, so the checkpoint is also compared.
        expect(fs.readFileSync(p(`${tag}-r.sto`), 'utf-8'))
          .toBe(fs.readFileSync(p(`${tag}-s.sto`), 'utf-8'));
        expect(fs.readFileSync(p(`${tag}-r.json`), 'utf-8'))
          .toBe(fs.readFileSync(p(`${tag}-s.json`), 'utf-8'));
      });
    }

    // ── the four members that SURVIVE, each pinned on its own named reason ──────────────────────────
    const REFUSED: Array<{ tag: string; flags: () => string[]; needle: string }> = [
      { tag: '--summed-out-msa', flags: () => ['--summed-out-msa'], needle: 'not captured in the checkpoint snapshot' },
      { tag: '--masco', flags: () => ['--masco', '--masco-deme-data', demes, '--dates', dates], needle: 'STRUCTURED dated tree prior' },
      { tag: '--bdmm', flags: () => ['--bdmm', '--bdmm-deme-data', demes, '--dates', dates], needle: 'VACUOUS' },
      { tag: '--seir-phydyn', flags: () => ['--seir-phydyn', '--seir-phydyn-deme-data', demes, '--dates', dates], needle: 'STRUCTURED dated tree prior' },
    ];

    for (const c of REFUSED) {
      test(`${c.tag} × --checkpoint: refused BY NAME, with its own measured reason`, () => {
        const r = run(['-n', '10', '-o', p('x.sto'), '--checkpoint', p('x.json'), ...c.flags()]);
        expect(r.status).toBe(1);
        expect(r.stderr).not.toContain('panicked at');
        expect(r.stderr).toContain(`--checkpoint/--resume is refused for ${c.tag}`);
        expect(r.stderr).toContain(c.needle);
        // ★ THE ROW IS A **MIRROR** AS OF 2026-12-26, and the message must say so.  With
        //   `--sample-mixfrag` ported, every surviving member is one the REFERENCE also refuses, so
        //   the register row moved `Port` → `MirroredRefusal` and the shared message gained the
        //   reference's own sentence.  ⛔ Pinned here because a refusal that reads as a PORT GAP
        //   sends the next reader to work that was measured not to exist.
        expect(r.stderr).toContain('THE REFERENCE REFUSES IT TOO');
      });

      // ⛔⛔ THE MIRROR CLAIM IS ASSERTED AGAINST THE REFERENCE, never merely inferred from the
      //   native message — the row-14 discipline.  Two non-zero exits are NOT evidence of a mirror:
      //   on this fixture a dated owner can fail for its own precondition, so the cell requires the
      //   reference's OWN refusal sentence.  If the reference ever gains dated resume, this goes red
      //   and the row must be re-classed back to `Port` deliberately.
      //
      // ⚠⚠ AND THE TWO MEMBERS FAIL ON DIFFERENT LEGS, which is why this cell runs BOTH.  The three
      //   DATED members are refused at `--checkpoint`, up front.  `--summed-out-msa` is NOT: ✔
      //   MEASURED, the reference ACCEPTS `--checkpoint`, exits 0 and writes a snapshot, then DIES on
      //   `--resume` with `unknown StateSlot kind: 'AncestralSeqs'` (GitHub issue #69) — i.e. it
      //   leaves an UNRESUMABLE file behind and a user who believes they have a resumable run.  A
      //   cell that only probed the checkpoint leg would report it as a port gap; this one caught
      //   exactly that and is why the leg is per-member rather than shared.
      test(`${c.tag}: the REFERENCE fails too, on its own leg and by its own name`, () => {
        const ck = p(`ts-${c.tag.replace(/\W+/g, '_')}.json`);
        const r1 = runTs(['-n', '10', '-o', p('ts-x.sto'), '--checkpoint', ck, ...c.flags()]);
        if (c.tag === '--summed-out-msa') {
          // The checkpoint leg SUCCEEDS on the reference — that is the defect, so it is pinned.
          expect(r1.status).toBe(0);
          const r2 = runTs(['-n', '10', '-o', p('ts-y.sto'), '--resume', ck, ...c.flags()]);
          expect(r2.status).not.toBe(0);
          expect(r2.stderr).toMatch(/unknown StateSlot kind: 'AncestralSeqs'/);
        } else {
          expect(r1.status).not.toBe(0);
          expect(r1.stderr).toMatch(/--checkpoint \/ --resume does not yet support --time-tree/);
        }
      }, 600_000);
    }

    // ── the STALE-SENTENCE regression ──────────────────────────────────────────────────────────────
    // The retired message named these two as unsupported for days after phase 3's adaptation channel
    // lifted them.  ⛔ A message is the one part of a refusal a reader cannot check against the code,
    // so the fact it asserted is pinned here rather than trusted.
    test('--partition x --checkpoint RUNS (the retired message claimed it did not)', () => {
      const r = run(['-n', '10', '-o', p('part.sto'), '--checkpoint', p('part.json'),
        '--partition', '1-6:A,7-12:B']);
      if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[--partition]', r.stderr); }
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('--checkpoint/--resume is refused');
      expect(fs.existsSync(p('part.json'))).toBe(true);
    });

    test('--sample-cmixture x --checkpoint RUNS (the retired message claimed it did not)', () => {
      // The C-mixture owner needs its own profile-mixture model and a matching lowercase fixture.
      const mixIn = p('mix.sto');
      fs.writeFileSync(mixIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\nA arndcqeghi\nB ar-dcqeghi\nC arnd-qeghi\nD arndcqe-hi\n//\n`);
      const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', mixIn, '-m', C10, '-s', '42',
        '-n', '10', '-o', p('cmix.sto'), '--checkpoint', p('cmix.json'), '--sample-cmixture'],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
      if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[--sample-cmixture]', r.stderr); }
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('--checkpoint/--resume is refused');
      expect(fs.existsSync(p('cmix.json'))).toBe(true);
    });
  },
);
