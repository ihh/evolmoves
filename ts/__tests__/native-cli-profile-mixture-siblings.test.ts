/**
 * The SIBLING model-resolution paths of `native-cli-latent-state-refusals.test.ts` case 1.
 *
 * That batch routed the three `model_spec` / `resolve_model_with_rates` callers (`mcmc -m`,
 * `mcmc --final-target`, `marginal-likelihood -m`) through `require_profile_mixture_owner`, so a
 * C-mixture PROFILE-MIXTURE model file reaching an owner that cannot express per-class `(Q_c, π_c)`
 * is a named refusal.  But FIVE analytics subcommands resolve `-m` through a DIFFERENT door —
 * `evolmoves::io::load_model_dense_json` — and were never audited:
 *
 *     init · calibrate-weights · posterior-predictive · consensus-tree · consensus-alignment
 *
 * None of them silently mis-scored (that part of the class was already closed): a profile-mixture
 * file keeps its `subrate`/`rootprob` PER CLASS inside `mixture[]`, with none at the top level, so
 * all five happened to exit 1 from `load_model_dense_json`.  The defect is that they did it with
 *
 *     Error: loadModel: model JSON missing 'subrate'/'submat'
 *
 * — a MISDIAGNOSIS.  The keys are not missing, they are per-class, and the message reads as a
 * malformed file rather than an unported configuration.  Worse, **the TS CLI SUCCEEDS on all five**
 * (`loadModel` branches to `blockyRateMatrixFromJSON` for a `mixture` file), so each was an
 * unannounced native NARROWING.  Verified against the live TS CLI while writing this gate.
 *
 * The split follows what each subcommand actually CONSUMES:
 *
 *   - `init` / `calibrate-weights` / `posterior-predictive` consume the dense `(Q, π, λ, μ, r)` —
 *     the FSA distances, the calibration fixtures' chains, the forward simulator — so they need a
 *     real block-diagonal generator, i.e. the same unported seam.  They now REFUSE BY NAME, in the
 *     wording of `require_profile_mixture_owner` (`refuse_profile_mixture_dense_only`).
 *   - `consensus-tree` / `consensus-alignment` only ever needed the ALPHABET (the former discards
 *     the model entirely; the latter uses it to tokenize + render trace rows).  They are FIXED, not
 *     refused: `model_file_alphabet` reads the alphabet from a mixture file, so they now match TS.
 *
 * Pins are on the MESSAGE, never on `status !== 0` alone — an exit code cannot say which guard
 * fired, and the misdiagnosing message these replace was itself a clean exit 1.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const LG = path.join(__dirname, '__data__', 'lg.json');
const LG_C10 = path.join(__dirname, '__data__', 'lg-c10.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

// lg-c10's alphabet is the LOWERCASE 20 amino acids (`arndcqeghilkmfpstwyv`).
const NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const ROWS = ['A arndcqeghi', 'B ar-dcqeghi', 'C arnd-qeghi', 'D arndcqe-hi'].join('\n');

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG) && fs.existsSync(LG_C10);

(ready ? describe : describe.skip)(
  `native-CLI profile-mixture sibling paths [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    let sto: string;
    let fa: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mixsib-'));
      sto = path.join(dir, 'mix.sto');
      fa = path.join(dir, 'un.fa');
      fs.writeFileSync(sto, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
      fs.writeFileSync(fa, '>A\narndcqeghi\n>B\nardcqeghi\n>C\narndqeghi\n>D\narndcqehi\n');
    });
    afterAll(() => {
      try {
        fs.rmSync(dir, { recursive: true, force: true });
      } catch {
        /* best effort */
      }
    });

    // ── the DENSE-GENERATOR consumers that are STILL refused (`init` was lifted 2026-12-29) ───────────────
    // Same opening clause as `require_profile_mixture_owner`, so one substring covers the family.
    const MIX_MSG = 'is a C-mixture profile-mixture model';
    const MISDIAGNOSIS = "missing 'subrate'/'submat'";

    // ★★ `init` WAS THE FIRST ROW OF THIS TABLE AND IS NOW PORTED (2026-12-29) — its cell moved to
    //    `native-cli-init-profile-mixture.test.ts`, which asserts it RUNS and is byte-identical to the
    //    reference on a DISCRIMINATING fixture.  ⛔ It is not deleted from this file silently: the row
    //    below replaces it and asserts the opposite, so the lift is visible HERE too rather than only in
    //    the suite that took the question over.
    const denseCases: Array<{ sub: string; args: string[] }> = [
      { sub: 'calibrate-weights', args: ['calibrate-weights', '-m', '@M', '--input', '@STO', '--iterations', '5', '--reps', '1', '--grid', '1', '--seed', '1'] },
      { sub: 'posterior-predictive', args: ['posterior-predictive', '--observed', '@STO', '--posterior', '@STO', '-m', '@M', '-o', '@DIR/p.sto', '--num-samples', '1', '--seed', '1'] },
    ];
    for (const c of denseCases) {
      test(`${c.sub} -m <profile-mixture>: named refusal, not the misdiagnosing dense-loader error`, () => {
        const args = c.args.map((a) =>
          a.replace('@FA', fa).replace('@STO', sto).replace('@M', LG_C10).replace('@DIR', dir));
        const r = runNative(args);
        expect(r.status).toBe(1); // a clean die(), not the engine's 101
        expect(r.stderr).not.toContain('panicked at');
        expect(r.stderr).toContain(MIX_MSG);
        expect(r.stderr).toContain('Deferred-by-name');
        expect(r.stderr).toContain(c.sub); // the message names the subcommand that cannot run it
        expect(r.stderr).not.toContain(MISDIAGNOSIS);
      });
    }

    // ── `init`: PORTED, so it must now SUCCEED ─────────────────────────────────────────────
    test('init -m <profile-mixture>: PORTED — runs via the representative dense, no longer refuses', () => {
      const out = path.join(dir, 'i-mix.sto');
      const r = runNative(['init', '--input', fa, '-m', LG_C10, '-o', out, '--seed', '1']);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.stderr).not.toContain(MISDIAGNOSIS);
      expect(r.status).toBe(0);
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
      // ⚠ The PARITY claim belongs to `native-cli-init-profile-mixture.test.ts`, which compares against
      //    the reference on a fixture where the mixture's representative differs from single-class LG.
      //    This row only asserts that the refusal is gone.
    });

    // ── the two ALPHABET-ONLY consumers: they must now SUCCEED (TS does) ──────────────────────────
    test('consensus-tree -m <profile-mixture>: runs (the model is only loaded for its alphabet)', () => {
      const out = path.join(dir, 'ct');
      const r = runNative(['consensus-tree', '--input', sto, '-m', LG_C10, '-o', out]);
      expect(r.stderr).not.toContain(MISDIAGNOSIS);
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.status).toBe(0);
      expect(fs.readFileSync(`${out}.nwk`, 'utf-8')).toContain('A');
    });

    test('consensus-alignment -m <profile-mixture>: runs and renders the mixture alphabet', () => {
      const out = path.join(dir, 'ca');
      const r = runNative(['consensus-alignment', '--input', sto, '-m', LG_C10, '-o', out]);
      expect(r.stderr).not.toContain(MISDIAGNOSIS);
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.status).toBe(0);
      const fasta = fs.readFileSync(`${out}.fasta`, 'utf-8');
      expect(fasta).toContain('>A');
      // lg-c10's alphabet is lowercase — a wrong alphabet would render the wrong residues.
      expect(fasta).toMatch(/\n[a-z-]+/);
    });

    // ── SCOPING: a dense single-class model must be untouched on every one of the five ────────────
    test('a DENSE single-class -m is unaffected on the alphabet-only consumers', () => {
      const protSto = path.join(dir, 'prot.sto');
      fs.writeFileSync(protSto,
        `# STOCKHOLM 1.0\n#=GF NH ${NWK}\nA ACDEFG-HIK\nB AD-EFGAIKL\nC ACDEWGHI-K\nD ACNEFG-HIK\n//\n`);
      for (const sub of ['consensus-tree', 'consensus-alignment']) {
        const r = runNative([sub, '--input', protSto, '-m', LG, '-o', path.join(dir, `${sub}-lg`)]);
        expect([sub, r.status]).toEqual([sub, 0]);
      }
    });

    test('a MALFORMED model (no mixture, no subrate) still gets the dense-loader error', () => {
      // The refusal must not swallow the genuine "this file really is missing subrate" case.
      const bad = path.join(dir, 'bad.json');
      fs.writeFileSync(bad, JSON.stringify({ alphabet: 'acgt', rootprob: { a: 0.25, c: 0.25, g: 0.25, t: 0.25 } }));
      const r = runNative(['consensus-tree', '--input', sto, '-m', bad, '-o', path.join(dir, 'bad')]);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain(MISDIAGNOSIS);
      expect(r.stderr).not.toContain(MIX_MSG);
    });
  },
);
