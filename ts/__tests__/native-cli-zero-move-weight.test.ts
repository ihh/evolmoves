/**
 * Task #188 — a move-weight total of zero / NaN / negative must FAIL BY NAME on the native tier, as it
 * already does on the TS tier.
 *
 * `ts/mcmc-runner.ts`:4318-4323 guards the move-selection normalizer before the loop:
 *
 *     if (!(totalWeight > 0)) throw new Error(`runMCMC: total move weight must be a positive finite
 *       number (got ${totalWeight}); at least one move weight must be > 0 and none may be NaN`);
 *
 * and its own comment records why the predicate is `!(>0)` rather than `<= 0`: it "catches NaN (an
 * explicit NaN weight) as well as ≤0, instead of the old `<= 0` which let NaN through to silently break
 * move selection".  The native engine had NO such guard, and `sel = rng.random() * total` then failed in
 * three MEASURED ways — two of which did not fail at all:
 *
 *   | invocation                               | native BEFORE                      | TS            |
 *   |------------------------------------------|------------------------------------|---------------|
 *   | the six nonzero-default builtins at 0    | exit 101, `Option::unwrap()` None  | exit 1, named |
 *   | `--class-weight-* 0` (×4), no other flag | exit 101, `Option::unwrap()` None  | exit 1, named |
 *   | `--weight-scale nan --sample-indel`      | **exit 0**, 40/40 on `termOperator`| exit 1, named |
 *   | `--weight-scale=-100`                    | **exit 0**, 40/40 on alignSubtree  | exit 1, named |
 *
 * The two exit-0 rows are the serious half: a plausible output file from a sampler that is not the one
 * the user asked for.  A NaN `total` makes every `sel < acc_w` prefix test false, so the dispatch falls
 * through to "the last pooled term-op" — and when a term family IS active that fall-through has a value
 * to return, so the `unwrap` succeeds and nothing complains.  A negative `total` makes `sel` negative, so
 * the FIRST arm wins unconditionally.
 *
 * ⛔ Every cell pins the stderr MESSAGE, never `status !== 0`.  An exit code cannot say which guard fired,
 * and in this repo that exact circularity is how the retracted "codon-model slideNode defect" survived a
 * release.  Where TS refuses too, the TS message is pinned IN THE SAME TEST, so a TS-side change to the
 * predicate breaks this gate instead of silently diverging the tiers.
 *
 * NOTE ON WHICH TIER REFUSES WHAT.  The authoritative native guard is the engine `assert!` at the one
 * site that computes `total` (`rust/src/engine/state.rs`, the `let total` binding) — `total` is
 * `builtins + Σ(term-op pool)` and only the engine holds the pool, so a second copy of that sum in the
 * CLI would be the hand-maintained-list drift class (and would go wrong in the UNSOUND direction,
 * refusing runs the engine accepts).  The CLI mirrors gracefully (exit 1, `evolmoves: …`) only the half
 * it can decide with certainty and without the pool — NON-FINITENESS, since one NaN addend poisons the
 * sum whatever the pool holds.  So: NaN on a builtin/class weight ⇒ exit 1 by name; a zero or negative
 * total ⇒ exit 101 with the engine's named assert.  Both are pinned below on their message.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');

const PROT = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;',
  'A ACDEFG-HIKL',
  'B AD-EFGAIKL-',
  'C ACDEWGHI-KM',
  'D ACNEFG-HIKL',
  '//',
  '',
].join('\n');

/** The six builtins with a nonzero CLI default — zeroing exactly these empties the builtin fold. */
const ZERO_ALL_BUILTINS = [
  '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0',
  '--weight-node', '0', '--weight-align', '0', '--weight-spra-pendant-mtm', '0',
];
/** The four cross-class shares: every effective weight is `C_class · m_i`, so all-zero zeroes the total. */
const ZERO_ALL_CLASSES = [
  '--class-weight-alignment', '0', '--class-weight-topology', '0',
  '--class-weight-branch-length', '0', '--class-weight-param', '0',
];

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG);

(ready ? describe : describe.skip)(`#188 zero/NaN/negative move-weight total [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let input: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-188-'));
    input = path.join(dir, 'prot.sto');
    fs.writeFileSync(input, PROT);
  });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* noop */ } });

  const base = (tag: string) => ['-i', input, '-m', LG, '-n', '10', '--seed', '42', '-o', path.join(dir, `${tag}.sto`)];
  const native = (tag: string, flags: string[]) =>
    spawnSync(NATIVE, ['--reproducible', 'mcmc', ...base(`n-${tag}`), ...flags], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
  const ts = (tag: string, flags: string[]) =>
    spawnSync('npx', ['tsx', CLI, 'mcmc', ...base(`t-${tag}`), ...flags], { encoding: 'utf-8', timeout: 600000, cwd: REPO });

  /** TS's refusal, pinned so a TS-side predicate change breaks this gate rather than diverging silently. */
  const expectTsRefusal = (tag: string, flags: string[], got: string) => {
    const r = ts(tag, flags);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('total move weight must be a positive finite number');
    expect(r.stderr).toContain(`(got ${got})`);
    expect(r.stderr).toContain('at least one move weight must be > 0 and none may be NaN');
  };

  describe('the engine assert (zero / negative total — the CLI cannot mirror these without restating the term-op pool)', () => {
    test('every nonzero-default builtin at 0 and no term family active', () => {
      const r = native('zero-builtins', ZERO_ALL_BUILTINS);
      // The named engine assert, NOT the bare `called \`Option::unwrap()\` on a \`None\` value`.
      expect(r.stderr).toContain('engine selectMove: total move weight must be a positive finite number (got 0)');
      expect(r.stderr).not.toContain('Option::unwrap()');
      expectTsRefusal('zero-builtins', ZERO_ALL_BUILTINS, '0');
    });

    test('all four --class-weight-* shares at 0, with every move weight left at its default', () => {
      // The most reachable route: not one `--weight-*` flag is touched.
      const r = native('zero-classes', ZERO_ALL_CLASSES);
      expect(r.stderr).toContain('engine selectMove: total move weight must be a positive finite number (got 0)');
      expect(r.stderr).not.toContain('Option::unwrap()');
      expectTsRefusal('zero-classes', ZERO_ALL_CLASSES, '0');
    });

    test('a negative total — was exit 0 running alignSubtree every iteration', () => {
      const flags = ['--weight-scale=-100'];
      const r = native('neg', flags);
      expect(r.status).not.toBe(0);
      expect(r.stderr).toContain('engine selectMove: total move weight must be a positive finite number (got -74');
      expectTsRefusal('neg', flags, '-74');
    });
  });

  describe('the graceful CLI mirror (NaN — the route that used to produce a plausible file from the wrong sampler)', () => {
    test('a NaN builtin weight WITH a term family active is refused by name, exit 1', () => {
      // Pre-fix: exit 0, `--move-stats` showed 40/40 iterations on `termOperator` and zero builtins
      // proposed.  The term family is what made it survive — a non-empty pool gave the fall-through
      // `unwrap` a value to return.
      const flags = ['--weight-scale', 'nan', '--sample-indel'];
      const r = native('nan-termops', flags);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain('evolmoves: --weight-scale is NaN');
      expect(r.stderr).toContain('no move weight may be NaN');
      expect(r.stderr).not.toContain('panicked');
      expectTsRefusal('nan-termops', flags, 'NaN');
    });

    test('a NaN cross-class share is NOT refused — it falls back to C=1, exactly as TS does', () => {
      // ★ THE REFERENCE IS ASYMMETRIC, and this cell is the one that caught it.  TS REFUSES a non-finite
      // MOVE weight but SILENTLY NORMALISES a non-finite CLASS share: `run-analysis.ts`:1636-1638 builds
      // `classWeights` through `if (typeof v === 'number' && Number.isFinite(v) && v !== 1)`, so a NaN is
      // DROPPED and `classWeightOf` falls back to 1.  MEASURED on the TS CLI: exit 0, a normal 20-iteration
      // chain.  A native refusal here would be stricter than the reference, so the native normalises too.
      //
      // Note the consequence of TS's `??` ordering, pinned below: a non-finite --class-weight-topology
      // drops to **1**, NOT to its 3 default (`cfg.classWeightTopology ?? DEFAULT` sees NaN, which is not
      // nullish, and the finiteness filter then discards it).  So `--class-weight-topology nan` must be
      // byte-identical to `--class-weight-topology 1`, and DIFFERENT from the default run.
      const flags = ['--class-weight-topology', 'nan'];
      const r = native('nan-class', flags);
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('panicked');
      expect(r.stderr).not.toContain('is NaN');
      expect(r.stderr).not.toContain('total move weight');
      // TS runs it too — pinned so a TS-side change to that filter breaks this gate.
      const t = ts('nan-class', flags);
      expect(t.status).toBe(0);
      expect(t.stderr).not.toContain('total move weight must be a positive finite number');

      // ⚠ Same `-n` as the cell's own run above (`base()` uses 10): a different iteration count makes
      // the comparison meaningless, which is exactly how this cell first failed.
      const one = path.join(dir, 'cw-one.sto');
      const def = path.join(dir, 'cw-def.sto');
      const run = (out: string, extra: string[]) => spawnSync(NATIVE,
        ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-n', '10', '--seed', '42', '-o', out, ...extra],
        { encoding: 'utf-8', timeout: 300000, cwd: REPO });
      expect(run(one, ['--class-weight-topology', '1']).status).toBe(0);
      expect(run(def, []).status).toBe(0);
      const nanOut = fs.readFileSync(path.join(dir, 'n-nan-class.sto'), 'utf-8');
      expect(nanOut).toBe(fs.readFileSync(one, 'utf-8'));          // NaN ⇒ C = 1
      expect(nanOut).not.toBe(fs.readFileSync(def, 'utf-8'));      // and NOT the C = 3 default
    });

    test('an INFINITE cross-class share also falls back to C=1 (TS drops it with the same filter)', () => {
      // `Number.isFinite(Infinity)` is false, so TS drops +∞ exactly as it drops NaN.
      const r = native('inf-class', ['--class-weight-topology', 'inf']);
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('panicked');
      const one = path.join(dir, 'cw-one2.sto');   // same `-n` as `base()` above — see the note there
      expect(spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-n', '10', '--seed', '42',
        '-o', one, '--class-weight-topology', '1'], { encoding: 'utf-8', timeout: 300000, cwd: REPO }).status).toBe(0);
      expect(fs.readFileSync(path.join(dir, 'n-inf-class.sto'), 'utf-8')).toBe(fs.readFileSync(one, 'utf-8'));
    });
  });

  describe('ANTI-OVER-REFUSAL controls — the guard must not reject what the tiers already run', () => {
    test('the default run is unaffected (exit 0, silent, an output file)', () => {
      const out = path.join(dir, 'ok.sto');
      const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-n', '20', '--seed', '42', '-o', out],
        { encoding: 'utf-8', timeout: 300000, cwd: REPO });
      expect(r.status).toBe(0);
      expect(r.stderr).toBe('');
      expect(fs.statSync(out).size).toBeGreaterThan(0);
    });

    test('ZERO BUILTIN mass with a positive TERM-OP pool is LEGAL and must still run', () => {
      // This is the shape of the four `native-cli-parity` "dated chain" cells (`--time-tree` zeroes every
      // Mode-1 builtin; the dated movers live in the term-op pool), so a guard written on the BUILTIN sum
      // instead of on `total` would break live, passing gates.  Reproduced here WITHOUT Mode-2: all six
      // builtins zeroed, `--sample-indel` supplying the only positive weight.
      const out = path.join(dir, 'termonly.sto');
      const stats = path.join(dir, 'termonly.stats');
      const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', input, '-m', LG, '-n', '20', '--seed', '42',
        '-o', out, ...ZERO_ALL_BUILTINS, '--sample-indel', '--move-stats', stats],
        { encoding: 'utf-8', timeout: 300000, cwd: REPO });
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('panicked');
      expect(r.stderr).not.toContain('total move weight');
      // NON-VACUITY: the chain really did propose, and only term-ops.
      const tbl = fs.readFileSync(stats, 'utf-8');
      expect(tbl).toMatch(/^termOperator\t\d+\t([1-9]\d*)$/m);
      expect(tbl).not.toMatch(/^(treeScale|branchSlide|alignSubtree|alignBranch|alignNode|reattachMtm)\t/m);
    });

    test('+Infinity is NOT refused — TS runs it, so refusing would narrow the reference', () => {
      // TS's predicate is `!(totalWeight > 0)`, which is FALSE for +∞ ⇒ TS does NOT throw, and
      // `selectMove(rng()*∞)` then falls off the end into TS's OWN numerical fallback
      // (`mcmc-runner.ts`:4457-4460 — the last termOp, else `branchSlide`).  So +∞ must NOT be refused
      // here: the engine predicate is `total > 0.0` for exactly that reason, and this cell pins that it
      // is not quietly widened to `is_finite()`, which WOULD narrow the reference.
      //
      // ⚠ DECLARED, NOT FIXED: the two tiers then diverge on what they DO with an infinite total.  TS
      // silently runs `branchSlide`; the native cannot jump back to a builtin from the term-op
      // fall-through, so it hits the located `.expect()`.  That divergence is PRE-EXISTING (pre-fix the
      // same input hit the bare `Option::unwrap()` at the same site), it is a loud failure rather than a
      // wrong answer, and refusing `--weight-* inf` by name is a separate decision.  What this cell pins
      // is that NEITHER guard fires and that the failure, if any, is NAMED.
      const flags = ['--weight-scale', 'inf'];
      const r = native('inf', flags);
      expect(r.stderr).not.toContain('total move weight must be a positive finite number');
      expect(r.stderr).not.toContain('is NaN');
      expect(r.stderr).not.toContain('Option::unwrap()');
      if (r.status !== 0) {
        expect(r.stderr).toContain('engine selectMove: term-op fall-through reached with an EMPTY term_axes pool');
      }
    });
  });
});
