/**
 * Tranche 0 — the native-vs-TS gate for the guard-audit fixes
 * (`doc/findings/tranche-0-guard-audit-2026-11-01.md`).
 *
 * THE AUDIT FOUND 20 DANGEROUS GUARDS, AND EVERY ONE OF THEM WAS INVISIBLE TO A PASSING GATE.  Four
 * distinct blindness modes, each repaired by a cell below rather than by one more assertion on an
 * already-covered cell:
 *
 *  1. **A COUNT FLAG WAS ONLY EVER EXERCISED AT A TYPICAL VALUE.**  Thirteen `native-cli-*` suites pass
 *     `--gamma`, and `grep "'--gamma', *'[01]'"` over all of them returned NOTHING — every one uses
 *     K = 4 (or 2).  So `has_gamma = gamma >= 2` silently dropping `--gamma 1` and `--gamma 0` could not
 *     be seen.  REPAIR: the boundary/degenerate values of a count flag are now cells in their own right.
 *  2. **A FILE-VALUED FLAG WAS ONLY EVER EXERCISED AT ITS BUNDLED DEFAULT.**  No suite passed
 *     `--mixfrag <file.json>` for a RUN (the one occurrence is a `--checkpoint` refusal), and the bundled
 *     default mixture is hardcoded-valid — so `MixFragMixture::validate()` having ZERO callers was
 *     unobservable.  REPAIR: four invalid-file cells, one per rejection condition.
 *  3. **A CLASS-WEIGHT LEVER WAS PINNED TO ITS NEUTRAL VALUE BY CONSTRUCTION.**
 *     `native-cli-move-weights.test.ts` is a TWO-HOP (native `out.sto` == `engine_run_mcmc_native`, both
 *     the same Rust fn) and passes `--class-weight-{alignment,topology,branch-length,param} 1`
 *     explicitly, so C_param reaching only 3 of ~87 term-op wires was doubly hidden.  REPAIR: non-unit
 *     C cells, native vs **TS**.
 *  4. **A CROSS-PRODUCT CELL WAS MISSING.**  `native-cli-timevalid-slide.test.ts` IS a true native-vs-TS
 *     gate, but only under a plain `--time-tree`; it never crossed `--electric-monk`, which is the one
 *     owner whose TS disable set deliberately KEEPS `timeValidSlide`.  REPAIR: the crossed cell.
 *
 * ⛔ `-o` ALONE IS THE WRONG INSTRUMENT (measured: a 51-of-60 trace divergence under a byte-identical
 * `-o`), so every parity cell compares the full `--trace --thinning 1` AS WELL AS `-o`, at 400 iterations
 * (a null at 200 was a window artefact that proved false at 400).  DEFAULT move weights throughout,
 * except where the cell IS about weights.  Native is spawned with `--reproducible` (the Audit tier).
 *
 * ⛔ Every refusal is pinned on its stderr MESSAGE, never on `status !== 0` — an exit code cannot say
 * WHICH guard fired, and that circularity is how the retracted "codon-model slideNode defect" survived.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');
const LG = path.join(DATA, 'lg.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 900000, cwd: REPO });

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

const SEED = '42';
const N = '400';

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG);

(ready ? describe : describe.skip)(`Tranche-0 guard fixes [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let input: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-t0-'));
    input = path.join(dir, 'prot.sto');
    fs.writeFileSync(input, PROT);
  });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* noop */ } });

  /** A parity cell: native == TS on `-o` AND on every row of `--trace --thinning 1`. */
  const parity = (tag: string, flags: string[], iters = N) => {
    const nSto = path.join(dir, `${tag}-n.sto`);
    const tSto = path.join(dir, `${tag}-t.sto`);
    const nTr = path.join(dir, `${tag}-n.tsv`);
    const tTr = path.join(dir, `${tag}-t.tsv`);
    const common = (o: string, tr: string) => [
      '--input', input, '-m', LG, '--seed', SEED, '--iterations', iters,
      '--thinning', '1', '--trace', tr, '-o', o, ...flags,
    ];
    const n = runNative(common(nSto, nTr));
    const t = runTS(common(tSto, tTr));
    // The native prints INFORMATIONAL notes on some configs (`note: …`, the `imply --time-tree` line),
    // so the contract is "exit 0 and no `evolmoves: ` error line" — `die()` is the only producer of that
    // prefix.  Asserting an EMPTY stderr would be wrong, not stricter.
    expect({ tag, native: n.status, err: /^evolmoves: /m.test(n.stderr ?? '') ? n.stderr : '' })
      .toEqual({ tag, native: 0, err: '' });
    expect({ tag, ts: t.status }).toEqual({ tag, ts: 0 });
    // The trace FIRST (the sharper instrument), then -o.
    expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
    expect(fs.readFileSync(nSto)).toEqual(fs.readFileSync(tSto));
    return { n, t };
  };

  /** A both-tiers-refuse cell, pinned on the MESSAGE (a substring both stderrs must carry). */
  const bothRefuse = (tag: string, flags: string[], msg: string | RegExp) => {
    const common = (o: string) => ['--input', input, '-m', LG, '--seed', SEED,
      '--iterations', '20', '-o', o, ...flags];
    const n = runNative(common(path.join(dir, `r-${tag}-n.sto`)));
    const t = runTS(common(path.join(dir, `r-${tag}-t.sto`)));
    expect({ tag, native: n.status }).toEqual({ tag, native: 1 });
    expect(t.status).not.toBe(0);
    const re = typeof msg === 'string'
      ? new RegExp(msg.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')) : msg;
    expect(n.stderr).toMatch(re);
    expect(t.stderr).toMatch(re);
  };

  // ───────────────────────────── mechanism A: flag PRESENCE vs flag VALUE ─────────────────────────────
  // `has_gamma = gamma >= 2` / `mss_on = sample_mutsel_sites >= 1` conflated "the user passed the flag"
  // with "the feature is on", so a degenerate-but-parseable value made the flag VANISH: the run exited 0
  // having ignored a model flag.  `Option<usize>` + a VALUE guard splits the two.

  describe('A. the degenerate value of a count flag', () => {
    // ★ THE HEADLINE CELL, and a PLAN CORRECTION over the first fix attempt, which REFUSED `--gamma 1`.
    // TS SUPPORTS K=1 (`ts/substmodels/gamma.ts:320` validates `K >= 1`; `tkf92ParamsFromState` then
    // SHORT-CIRCUITS the mixture fold at `isPureGammaK1`, returning the base dense Q), and the native's
    // `MixtureCfg{gamma_k:1,p_inv:0}.is_trivial()` takes the matching single-class peel — so the right
    // end-state is IMPLEMENT, not refuse.  Measured BEFORE: `-o` DIFFERENT, 400 of 401 trace rows
    // differing, first divergence at trace iteration 1.  AFTER: both instruments identical.
    it('--gamma 1 RUNS and is byte-identical native == TS (was: 400/401 trace rows differing)', () => {
      const { t } = parity('gamma1', ['--gamma', '1']);
      // NON-VACUITY, read off the TS stderr (the native prints nothing on success): the K=1 mixture is
      // not inert — it registers a LIVE alphaSlide that consumes rng and shifts the selectMove normaliser.
      expect(t.stderr).toMatch(/gammaIidRateMixture\.alphaSlide\s+\d+\s*\/\s*\d+/);
    }, 1_200_000);

    it('--gamma 0 is REFUSED by both tiers with the reference message', () => {
      bothRefuse('gamma0', ['--gamma', '0'], 'gammaIidRateMixture: K must be an integer ≥ 1, got 0');
    }, 600_000);

    it('--sample-mutsel-sites 0 is REFUSED by both tiers with the reference message', () => {
      bothRefuse('mss0', ['--sample-mutsel-sites', '0'],
        "--sample-mutsel-sites requires a positive integer number of profiles K, got '0'.");
    }, 600_000);

    // The census consequence of the SAME bit: `c.gamma = has_gamma` made the whole
    // `findDeclaredOptsConflict` census blind to `--gamma 1`, so ONE wrong bit bypassed FOUR independent
    // guards (every `conflictsWith` owner row + the `--sample-tkfdp` / `--summed-out-msa` /
    // `--final-target` mixture refusals).  It now reads the FLAG.
    it('--sample-cat --gamma 1 is REFUSED by both tiers (the census reads the flag, not the mixture bit)', () => {
      bothRefuse('cat-gamma1', ['--sample-cat', '--gamma', '1'],
        '--sample-cat and --gamma are mutually exclusive');
    }, 600_000);

    it('--sample-tkfdp --gamma 1 is REFUSED by both tiers with the same message', () => {
      bothRefuse('tkfdp-gamma1', ['--sample-tkfdp', '--gamma', '1'],
        '--sample-tkfdp and --gamma are mutually exclusive');
    }, 600_000);

    // ★ THE TWO CELLS WHERE THE FIX CONVERTS A SILENT MIS-SCORE INTO A *DECLARED* NARROWING, which is
    // the required direction and worth pinning as such.  `--summed-out-msa` and `--final-target` already
    // refused `× --gamma 4` by name (the summed-out per-branch factorisation is single-class v1; the
    // final-target resident sub is deferred), but both keyed the EFFECTIVE `has_gamma`, so at K=1 they
    // ran with the flag SILENTLY DROPPED while TS ran it with a live `alphaSlide`.  They now refuse.
    //
    // Implementing K=1 for these two is NOT just a predicate widening: the engine's
    // `mix_structurally_present` deliberately keys off the STRUCTURE flag `has_gamma`, not off
    // `is_trivial()` (the 2026-10-28 Pattern-5 fix — `--invariable` SEEDS `p_inv = 0`, so "a mixture was
    // requested" and "the mixture is numerically trivial right now" disagree in the construction
    // window), so `--summed-out-msa --gamma 1` would trip the owner's `needs_trivial_mix` row and PANIC.
    // A named refusal is therefore the correct end-state, and these cells say so out loud.
    // ⛔⛔ `--final-target` LEFT THIS LIST on 2026-12-28 — its refusal was PORTED on 2026-12-27 and this
    //    cell was still asserting it.  ★ It was RED AT HEAD and nobody knew, because the `native-cli` tier
    //    had NEVER COMPLETED ON MAIN (240 min serial against `cancel-in-progress`); the first sharded run
    //    surfaced it immediately.  ⇒ it is RE-BASELINED STRICTLY STRONGER below as a PARITY cell, not
    //    deleted — the recorded rule being *a commit that lifts a refusal owes the tier that pins it*.
    it.each([
      ['--summed-out-msa', ['--summed-out-msa'], /--summed-out-msa × --gamma is refused by name/],
    ])('%s x --gamma 1: the native refuses BY NAME (it used to drop the flag silently)', (_n, extra, msg) => {
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '2',
        '-o', '/dev/null', ...(extra as string[]), '--gamma', '1']);
      expect(r.status).toBe(1);
      expect(r.stderr).toMatch(msg as RegExp);
      // The declared-narrowing direction: TS RUNS this composition, so the refusal is a named gap, not
      // a shared refusal.  If TS ever starts refusing it, this assertion is the signal to re-read it.
      const t = runTS(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '2',
        '-o', path.join(dir, `dn-${(extra as string[])[0].replace(/\W+/g, '_')}.sto`),
        ...(extra as string[]), '--gamma', '1']);
      expect(t.status).toBe(0);
    }, 600_000);

    /**
     * ★★ THE RE-BASELINE of `--final-target × --gamma 1`, and it is STRICTLY STRONGER than the refusal
     * pin it replaces.
     *
     * ⛔ A bare exit-0 check would be satisfied BY THE DEFECT this cell exists to catch: a port that
     * ACCEPTED `--gamma 1` and silently DROPPED it also exits 0.  ✔ MEASURED that the flag is NOT inert,
     * which is what makes the parity assertion non-vacuous — on the native, `--final-target LG --gamma 1`
     * differs from `--final-target LG` alone on BOTH `-o` and the full `--trace --thinning 1` (K=1 gives
     * the base Q, but `--gamma` registers the alphaSlide mover, so the proposal stream shifts).
     *
     * ⇒ the assertion is cross-tier BYTE-IDENTITY on both layers, which a silent drop cannot satisfy:
     * it would reproduce the NO-gamma output, which we measured differs.
     */
    it('--final-target x --gamma 1: PORTED 2026-12-27, now byte-identical cross-tier on -o AND the trace',
      () => {
        const nSto = path.join(dir, 'ftg1-n.sto');
        const nTsv = path.join(dir, 'ftg1-n.tsv');
        const tSto = path.join(dir, 'ftg1-t.sto');
        const tTsv = path.join(dir, 'ftg1-t.tsv');
        const argv = (o: string, tr: string) => ['--input', input, '-m', LG, '--seed', SEED,
          '--iterations', '2', '-o', o, '--trace', tr, '--thinning', '1', '--final-target', LG,
          '--gamma', '1'];
        const r = runNative(argv(nSto, nTsv));
        expect(r.status).toBe(0);
        const t = runTS(argv(tSto, tTsv));
        expect(t.status).toBe(0);
        // ⛔ NON-VACUITY: both runs must have WRITTEN something before the comparison means anything —
        //    `cmp` on two missing files is the invalid-probe trap this estate has recorded four times.
        for (const f of [nSto, nTsv, tSto, tTsv]) {
          expect(fs.existsSync(f)).toBe(true);
          expect(fs.statSync(f).size).toBeGreaterThan(0);
        }
        expect(fs.readFileSync(nSto, 'utf-8')).toBe(fs.readFileSync(tSto, 'utf-8'));
        expect(fs.readFileSync(nTsv, 'utf-8')).toBe(fs.readFileSync(tTsv, 'utf-8'));
      }, 600_000);
  });

  // ───────────────────────────── mechanism B: a validator with ZERO callers ─────────────────────────────
  // `MixFragMixture::validate()` was a faithful, complete port of TS `validateMixFragMixture` carrying
  // `#[allow(dead_code)]` and called from nowhere in the crate, while the `--mixfrag` file reader checked
  // only that `exts`/`weights` were numeric arrays.  An uncalled validator is a dead guard.

  describe('B. the MixFrag mixture validator is now CALLED (4 rejection conditions)', () => {
    const write = (name: string, body: string) => {
      const f = path.join(dir, name);
      fs.writeFileSync(f, body);
      return f;
    };
    // The messages are digit-for-digit TS's, so these pin the FORMAT as well as the rejection.
    it('weights that do not sum to 1', () => {
      const f = write('mf-sum.json', '{"exts":[0.4139631,0.8603085],"weights":[0.5,0.2]}');
      bothRefuse('mf-sum', ['--mixfrag', f], 'MixFrag: weights sum to 0.7, not 1');
    }, 600_000);
    it('an extension probability outside [0,1)', () => {
      const f = write('mf-ext.json', '{"exts":[0.4139631,1.5],"weights":[0.5,0.5]}');
      bothRefuse('mf-ext', ['--mixfrag', f], 'MixFrag: ext r_1=1.5 not in [0,1)');
    }, 600_000);
    // ⚠ VACUITY TRAP recorded by the audit: this mixture happens to be `-o`-IDENTICAL to the valid one at
    // these settings, so a gate built on the OUTPUT of this case would prove nothing — only the refusal does.
    it('a negative weight', () => {
      const f = write('mf-neg.json', '{"exts":[0.4139631,0.8603085],"weights":[1.3,-0.3]}');
      bothRefuse('mf-neg', ['--mixfrag', f], 'MixFrag: weight w_1=-0.3 < 0');
    }, 600_000);
    // This one used to PANIC (exit 101, `index out of bounds` at `models/mixfrag.rs:90`) rather than mis-score.
    it('an exts/weights length mismatch (formerly a panic)', () => {
      const f = write('mf-len.json', '{"exts":[0.4,0.5,0.6],"weights":[0.5,0.5]}');
      bothRefuse('mf-len', ['--mixfrag', f], 'MixFrag: exts/weights length mismatch (3 vs 2)');
    }, 600_000);
    it('a VALID mixture file still runs, byte-identical native == TS', () => {
      const f = write('mf-ok.json', '{"exts":[0.4139631,0.8603085],"weights":[0.5,0.5]}');
      parity('mf-ok', ['--mixfrag', f]);
    }, 1_200_000);
  });

  // ───────────── mechanism C: one bool standing in for two DIFFERENT reference move sets ─────────────
  // TS has THREE disable sets and `ELECTRIC_MONK_DISABLED_MOVES` is deliberately NARROWER than
  // `FIXED_ALIGNMENT_DISABLED_MOVES`: it contains `timeValidSlideMtm` but NOT `timeValidSlide`, because
  // "a BEAST-style run searches topology".  The native derived BOTH dated weights from one
  // `fixed_topology || fixed_alignment` bool with electric-monk folded in, so the flag was SILENTLY INERT.

  it('C. --time-tree --electric-monk --weight-timevalid-slide is LIVE and byte-identical native == TS', () => {
    const { t } = parity('em-tvs', ['--time-tree', '--electric-monk', '--weight-timevalid-slide', '4']);
    // NON-VACUITY: TS must actually PROPOSE the move.  Before the fix the native was byte-identical to
    // the same run with the flag omitted, while TS proposed it hundreds of times.
    expect(t.stderr).toMatch(/Time-valid subtree-slide[^\n]*\d+\s*\/\s*\d+/);
  }, 1_200_000);

  // ───────────── mechanism D: a cross-class scalar applied at 3 of ~87 term-op wires ─────────────
  // TS `termOpClassWeight` scales EVERY term operator by `classWeights[op.effectClass[0]]`.  The native
  // applied C_param at exactly the three indel slides and C_branchLength at three builtin movers that
  // `--time-tree` forces to zero — so both levers were PARTIAL no-ops.  The four scalars are now bound
  // before the first owner wire and applied per the class map there.

  describe('D. the cross-class effort scalars reach every term-op wire', () => {
    it('--gtr --class-weight-param 2 (was: divergent at trace row 1)', () => {
      const { t } = parity('cwp-gtr', ['--gtr', '--class-weight-param', '2']);
      expect(t.stderr).toMatch(/freqBlockGibbs\s+\d+\s*\/\s*\d+/);
    }, 1_200_000);
    it('--gamma 4 --class-weight-param 2 (was: 396/400 rows, first divergence row 5)', () => {
      const { t } = parity('cwp-g4', ['--gamma', '4', '--class-weight-param', '2']);
      expect(t.stderr).toMatch(/alphaSlide\s+\d+\s*\/\s*\d+/);
    }, 1_200_000);
    // The `branchLength` census is EXACTLY the seven Mode-2 movers + the three builtins, and under
    // `--time-tree` the three builtins are zeroed — so before the fix this lever was a COMPLETE no-op on
    // one tier.  Measured: 398/400 rows differing, first divergence row 3.
    it('--time-tree --class-weight-branch-length 2 (was: 398/400 rows, first divergence row 3)', () => {
      const { t } = parity('tt-cwbl', ['--time-tree', '--class-weight-branch-length', '2']);
      // All six dated branchLength movers must be live, else the cell proves nothing.
      for (const op of ['nodeHeightSlide', 'timesScaling', 'rootHeightSlide', 'upDown',
        'clockRateSlide', 'clockRateSwap']) {
        expect(t.stderr).toMatch(new RegExp(`${op}\\s+\\d+\\s*/\\s*\\d+`));
      }
    }, 1_200_000);
  });

  // ───────────── mechanism E: a readout contract the reference IMPLIES and the native did not ─────────────
  // TS `ts/cli/evolmoves.ts`: `autoMode = cfg.auto || targetESS !== undefined` and
  // `autoBurn = (cfg.autoBurnIn || autoMode) && !useAsdsf`, so `--target-ess` always turns the Geweke cut
  // ON.  The native cut only `if auto_burn_in`, so `--target-ess --trace` wrote 401 rows where TS wrote
  // 381, and `--target-ess --samples` the same — which propagates into consensus-* / posterior-predictive.

  it('E. --target-ess implies --auto-burn-in: the trace is byte-identical AND the same length', () => {
    const nTr = path.join(dir, 'te-n.tsv');
    const tTr = path.join(dir, 'te-t.tsv');
    const common = (o: string, tr: string) => ['--input', input, '-m', LG, '--seed', SEED,
      '--iterations', N, '--thinning', '1', '--target-ess', '40', '--ess-metric', 'logL',
      '--trace', tr, '-o', o];
    const n = runNative(common(path.join(dir, 'te-n.sto'), nTr));
    const t = runTS(common(path.join(dir, 'te-t.sto'), tTr));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nRows = fs.readFileSync(nTr, 'utf-8').trimEnd().split('\n');
    const tRows = fs.readFileSync(tTr, 'utf-8').trimEnd().split('\n');
    // The ROW COUNT is the assertion no existing gate made — the reason this was invisible.
    expect(nRows.length).toBe(tRows.length);
    expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
    expect(fs.readFileSync(path.join(dir, 'te-n.sto'))).toEqual(fs.readFileSync(path.join(dir, 'te-t.sto')));
    // NON-VACUITY: the cut must actually discard records, else the implication is untested.
    expect(t.stderr).toMatch(/Auto burn-in: discarding first [1-9]\d* of \d+ thinned records/);
    expect(nRows.length).toBeLessThan(Number(N) + 1);
  }, 1_200_000);

  // ───────────── mechanism F: a missing arity check, now STRUCTURAL inside the resolver ─────────────
  // `--calibrate "A:…"` scored the density at the "MRCA" of a ONE-element set and FROZE the chain
  // (4 distinct logL over 400 iterations, against 92 for the same fixture without it).  The check lives
  // inside `resolve` itself, so a taxon set cannot reach `monophyly_clades` or `calibration_specs`
  // without one — a future third consumer can choose the wording but not omit the check.

  describe('F. the ≥2-taxon arity check', () => {
    it('a single-taxon --calibrate is REFUSED by both tiers', () => {
      bothRefuse('cal1', ['--calibrate', 'A:lognormal:0.5,0.3'],
        'nodeAgeCalibrationTerm: a calibration needs ≥2 taxa (its MRCA)');
    }, 600_000);
    it('a single-taxon --constraint is REFUSED by both tiers', () => {
      bothRefuse('con1', ['--constraint', 'A'], "--constraint clade 'A' needs ≥2 taxa");
    }, 600_000);
    it('the legal 2-taxon forms still run, byte-identical native == TS', () => {
      parity('cal2', ['--calibrate', 'A,B:lognormal:0.5,0.3']);
    }, 1_200_000);
  });

  // ───────────── mechanism G: DECLARED narrowings (refusals, not silence) ─────────────
  // Two families the native genuinely cannot reproduce yet.  Both used to be ACCEPTED and then silently
  // ignored; they are now refused BY NAME.  The refusal message is the contract, so these cells pin it.

  describe('G. declared narrowings refuse by name instead of being ignored', () => {
    const nativeOnlyRefuse = (tag: string, flags: string[], msg: RegExp) => {
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '20',
        '-o', path.join(dir, `g-${tag}.sto`), ...flags]);
      expect({ tag, status: r.status }).toEqual({ tag, status: 1 });
      expect(r.stderr).toMatch(msg);
    };
    // The native adapt table tracks 9 move codes; TS's `mwInitial` lists NINETEEN and renormalises
    // WITHIN EACH CLASS over the full active membership, so a nonzero weight on an untracked move makes
    // the per-class denominators diverge at the FIRST adapt interval (measured: first differing trace row
    // 101-127 across four moves).  The refusal predicate is DERIVED from the same `tracked` table, so
    // adding a code there removes it from the refusal list — the two cannot drift.
    // ★★ RE-BASELINED 2026-12-26, and the red was the DESIGNED SIGNAL: these four were REFUSAL pins,
    //    and the 2026-12-25 `--adapt-weights` increment extended the native adapt table from 9 move
    //    codes to 15 of the 17 reachable ones — so all four now RUN.  A refusal pin SHOULD fail the day
    //    its refusal is deliberately retired; the fix is to move the row, never to loosen it.
    //    ⛔ The replacement is STRICTLY STRONGER than deletion: each cell requires exit 0 AND silent
    //    stderr AND an output file, so a future regression that re-introduced the refusal — or that
    //    accepted the flag and silently dropped it (the issue-#159 class) — fails here.
    //    ⚠ The two DATED movers (`timeValidSlide`, `timeValidSlideMtm`) are still outside the table and
    //    are covered by `native-cli-adapt-dated-movers.test.ts`, which is why this list is not the
    //    whole `mwInitial` set.
    it.each([
      ['slide-node', ['--adapt-weights', '--weight-slide-node', '2']],
      ['spra', ['--adapt-weights', '--weight-spra', '2']],
      ['slice-branch', ['--adapt-weights', '--weight-slice-branch', '2']],
      ['batch-reattach', ['--adapt-weights', '--weight-batch-reattach', '2']],
    ])('--adapt-weights x a now-TRACKED move (%s) RUNS (the refusal was retired)', (tag, flags) => {
      const out = path.join(dir, `aw-${tag}.sto`);
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '200',
        ...(flags as string[]), '-o', out]);
      expect({ status: r.status, stderr: r.stderr }).toEqual({ status: 0, stderr: '' });
      expect(fs.existsSync(out)).toBe(true);
      expect(fs.readFileSync(out, 'utf-8').length).toBeGreaterThan(0);
    }, 300_000);
    it('--adapt-weights at DEFAULT move weights still RUNS (every untracked move defaults to 0)', () => {
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '200',
        '--adapt-weights', '-o', path.join(dir, 'aw-ok.sto')]);
      expect({ status: r.status, stderr: r.stderr }).toEqual({ status: 0, stderr: '' });
    }, 300_000);
    // `--replica` writes `-o` and RETURNS before every readout writer, so these vanished with no
    // diagnostic.  TS DOES honour `--samples` under `--replica` (from the cold rung).
    // ★ `--samples` SPLIT OFF 2026-12-26, the same designed signal: the 2026-12-21 `--replica ×
    //   readouts` increment PORTED `--trace` and `--samples` from the cold rung, so that pin had to
    //   fail.  It is re-based to a RUNS-AND-WRITES pin rather than deleted — a bare exit 0 would be
    //   satisfied by a binary that accepted the flag and wrote nothing, which is the defect the
    //   original refusal existed to prevent.
    it('--replica x --samples RUNS and WRITES (the refusal was retired)', () => {
      const out = path.join(dir, 'rp-samples.out');
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '100',
        '--replica', '--rungs', '2', '--swap-interval', '20', '--samples', out,
        '-o', path.join(dir, 'rp-samples.sto')]);
      expect(r.status).toBe(0);
      expect(fs.existsSync(out)).toBe(true);
      expect(fs.readFileSync(out, 'utf-8').length).toBeGreaterThan(0);
    }, 300_000);
    // ⚠ The NATIVE-ONLY readouts are still refused, and that is a different claim: they have no
    //   reference behaviour under `--replica` at all, so porting them would ADD capability rather than
    //   restore it.
    it.each([
      ['move-stats', ['--move-stats']],
      ['sample-histories', ['--sample-histories']],
      ['trajectory-hash', ['--trajectory-hash']],
    ])('--replica x a NATIVE-ONLY readout (%s) still refuses by name', (tag, flags) => {
      nativeOnlyRefuse(`rp-${tag}`, ['--replica', '--rungs', '2', '--swap-interval', '20',
        ...(flags as string[]), path.join(dir, `rp-${tag}.out`)], /--replica does not support/);
    }, 300_000);
    it('--replica without a readout flag still RUNS', () => {
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '100',
        '--replica', '--rungs', '2', '--swap-interval', '20', '-o', path.join(dir, 'rp-ok.sto')]);
      expect(r.status).toBe(0);
    }, 300_000);
  });

  // ───────── mechanism H: a hand-maintained ALLOW-LIST where a DENY list was needed ─────────
  // The run-identity fingerprint was a `format!` string naming 121 of the `Cmd::Mcmc` variant's 382
  // fields, so a resume silently continued a DIFFERENT chain whenever a chain-defining flag the string
  // had never been taught about changed.  It is now DERIVED from `serde_json::to_value(&cmd)` minus a
  // 19-key DENY list (TS's own 17 + the three native-only output sinks), so a NEW flag is covered by
  // default.  Three cargo tests in `commands/mcmc.rs` carry the field-level drift guard; these cells
  // prove the end-to-end behaviour, including that a LEGITIMATE resume is still byte-identical.
  //
  // ⛔ WHAT MADE THE EXISTING GATE BLIND: `native-cli-resume-mode2.test.ts`'s fingerprint cell only ever
  // flips a tree-prior BOOLEAN (`--time-tree` → `--yule`), which the allow-list DID carry — so it passed
  // while every parameter-level mismatch sailed through.  A guard test must vary something the guard
  // does NOT already know about.

  describe('H. the resume run-identity fingerprint is derived, not hand-listed', () => {
    const base = () => ['--input', input, '-m', LG, '--seed', SEED];
    let cp: string;
    beforeAll(() => {
      cp = path.join(dir, 'fp-cp.json');
      const s = runNative([...base(), '--iterations', '200', '-o', path.join(dir, 'fp-straight.sto')]);
      expect(s.status).toBe(0);
      const c = runNative([...base(), '--iterations', '100', '--checkpoint', cp,
        '-o', path.join(dir, 'fp-cp.sto')]);
      expect(c.status).toBe(0);
    }, 600_000);

    it('a LEGITIMATE resume is still byte-identical to the straight run (no over-refusal)', () => {
      const r = runNative([...base(), '--iterations', '100', '--resume', cp,
        '-o', path.join(dir, 'fp-res.sto')]);
      expect({ status: r.status, stderr: r.stderr }).toEqual({ status: 0, stderr: '' });
      expect(fs.readFileSync(path.join(dir, 'fp-res.sto')))
        .toEqual(fs.readFileSync(path.join(dir, 'fp-straight.sto')));
    }, 600_000);

    // Each of these changes the sampled chain and was ACCEPTED before.  `--pendant-sigma` and
    // `--weight-batch-reattach` were measured to produce a DIFFERENT resumed `-o`, i.e. the resume
    // continued a chain the checkpoint did not describe.
    it.each([
      ['--pendant-sigma', ['--pendant-sigma', '0.5']],
      ['--weight-batch-reattach', ['--weight-batch-reattach', '3']],
      ['--thinning', ['--thinning', '7']],
      ['--burn-in', ['--burn-in', '50']],
      ['--band-width', ['--band-width', '5']],
    ])('a changed %s is now REFUSED on resume', (_name, extra) => {
      const r = runNative([...base(), '--iterations', '100', '--resume', cp, '-o', '/dev/null',
        ...(extra as string[])]);
      expect(r.status).toBe(1);
      expect(r.stderr).toMatch(/run-identity fingerprint mismatch/);
    }, 300_000);

    it('a DIFFERENT input alignment is now REFUSED on resume (the fingerprint omitted `input` entirely)', () => {
      const other = path.join(dir, 'prot2.sto');
      fs.writeFileSync(other, PROT.replace('ACDEFG-HIKL', 'ACDEFGHHIKL'));
      const r = runNative(['--input', other, '-m', LG, '--seed', SEED, '--iterations', '100',
        '--resume', cp, '-o', '/dev/null']);
      expect(r.status).toBe(1);
      expect(r.stderr).toMatch(/run-identity fingerprint mismatch/);
    }, 300_000);

    // The native Mode-2 resume is a deliberate, tested SUPERSET of TS (TS refuses
    // `--checkpoint/--resume × --time-tree` outright), which makes the fingerprint the ONLY protection
    // there — and it carried `tt=`/`sclk=` plus the tree-prior booleans and not ONE Mode-2 numeric
    // hyperparameter, sidecar, constraint or dated move weight.
    describe('Mode-2 parameters (the fingerprint carried none of them)', () => {
      let mcp: string;
      const mbase = () => ['--input', input, '-m', LG, '--seed', SEED, '--yule'];
      beforeAll(() => {
        mcp = path.join(dir, 'fp-m-cp.json');
        const c = runNative([...mbase(), '--iterations', '40', '--checkpoint', mcp,
          '-o', path.join(dir, 'fp-m-cp.sto')]);
        expect(c.status).toBe(0);
      }, 600_000);
      it('an unchanged Mode-2 resume still succeeds', () => {
        const r = runNative([...mbase(), '--iterations', '40', '--resume', mcp,
          '-o', path.join(dir, 'fp-m-res.sto')]);
        expect(r.status).toBe(0);
      }, 300_000);
      it.each([
        ['--yule-lambda-prior', ['--yule-lambda-prior', '50']],
        ['--yule-root-prior', ['--yule-root-prior', '40']],
        ['--coalescent-ne', ['--coalescent-ne', '10']],
        ['--clock-sd', ['--clock-sd', '2.0']],
        ['--weight-timevalid-slide (ADDS a dated topology mover)', ['--weight-timevalid-slide', '5']],
        ['--constraint', ['--constraint', 'A,B']],
      ])('a changed %s is now REFUSED on resume', (_name, extra) => {
        const r = runNative([...mbase(), '--iterations', '40', '--resume', mcp, '-o', '/dev/null',
          ...(extra as string[])]);
        expect(r.status).toBe(1);
        expect(r.stderr).toMatch(/run-identity fingerprint mismatch/);
      }, 300_000);
    });

    // TS refuses `--checkpoint/--resume × --target-ess` because an early-stop criterion makes the run
    // length non-deterministic.  The native had the `--adapt-weights` sibling of this refusal but not
    // this one, so it exited 0 where TS exits 1.
    it('--checkpoint x --target-ess is REFUSED, matching the reference', () => {
      const r = runNative([...base(), '--iterations', '100', '--checkpoint', path.join(dir, 'x.json'),
        '--target-ess', '50', '-o', '/dev/null']);
      expect(r.status).toBe(1);
      expect(r.stderr).toMatch(/not compatible with --auto \/ --target-ess/);
    }, 300_000);
  });

  // ───────── mechanism I: the Mode-2 unset-slot TS-throw class, third instance ─────────
  // `--time-tree × --mixdom` and `× --summed-out-msa` were already refused BY NAME on the grounds that
  // the TS reference throws, so a native run could not be reproduced.  `× --trait-ctmc` is the SAME
  // defect (the Mode-2 arm of the #164 initial-logL block adopts `resumeExtra` verbatim, which carries
  // only `tree.*`, so the trait term's `trait.rate` slot is unset) and was NOT refused: the native ran
  // 400 dated trait iterations and wrote a 401-row trace while TS exits 1.
  //
  // It was missed because its symptom is a bare `TypeError`, not a thrown "the '<slot>' slot is unset"
  // message, so the grep that found its two siblings did not find it.  That is also why this cell PINS
  // THE TS THROW: the moment TS is fixed, this test fails, which is the signal to lift the refusal
  // (after the second, independent blocker named in the refusal message — the engine's trait term-op
  // push order relative to the Mode-2 block — is also fixed).

  describe('I. the dated trait composition, refused by name + the TS throw PINNED', () => {
    let traitTsv: string;
    let demeTsv: string;
    beforeAll(() => {
      traitTsv = path.join(dir, 'trait.tsv');
      demeTsv = path.join(dir, 'deme.tsv');
      fs.writeFileSync(traitTsv, 'A\tus\nB\tuk\nC\tus\nD\tuk\n');
      fs.writeFileSync(demeTsv, 'A\td1\nB\td2\nC\td1\nD\td2\n');
    });
    const traitFlags = () => ['--trait-ctmc', 'us,uk', '--trait-data', traitTsv];

    it.each([
      ['--time-tree', ['--time-tree']],
      ['--yule', ['--yule']],
    ])('%s x --trait-ctmc: native refuses BY NAME and TS still throws the TypeError', (_n, dated) => {
      const args = (o: string) => ['--input', input, '-m', LG, '--seed', SEED, '--iterations', '40',
        '-o', o, ...traitFlags(), ...(dated as string[])];
      const n = runNative(args('/dev/null'));
      expect(n.status).toBe(1);
      expect(n.stderr).toMatch(/--time-tree × --trait-ctmc: the TypeScript reference currently CRASHES/);
      const t = runTS(args('/dev/null'));
      expect(t.status).not.toBe(0);
      // ★ THE PIN.  When TS stops throwing this, the refusal can and must be re-evaluated.
      expect(t.stderr).toMatch(/TypeError: Cannot read properties of undefined \(reading 'value'\)/);
      expect(t.stderr).toMatch(/trait-ctmc\.ts/);
    }, 600_000);

    // The leaf-annotation COLLISION, ported from `ts/cli/evolmoves.ts:883`.  Placed BEFORE the dated
    // refusal in `commands/mcmc.rs` because TS places its check before the block that implies
    // `--time-tree`, so a `--masco --trait-ctmc` command line reports the message TS reports.
    it('--masco x --trait-ctmc at the default --trait-kind: both tiers refuse with the SAME message', () => {
      bothRefuse('masco-trait', ['--masco', '--masco-deme-data', demeTsv, ...traitFlags()],
        "--masco and --trait-ctmc both default to the 'phylogeography.deme' leaf annotation.");
    }, 600_000);

    // The guard must not over-reach: Mode-1 trait is a shipped, gated, bit-identical composition.
    it('Mode-1 --trait-ctmc still runs, byte-identical native == TS', () => {
      parity('trait-mode1', traitFlags());
    }, 1_200_000);
  });

  // ───────── mechanism J: two REFERENCE defects — one fixed in TS, one refused + pinned ─────────

  describe('J1. the Rate4Site column cache (a TS defect, FIXED in TS — a readout, so DB-neutral)', () => {
    // ROOT CAUSE (the audit explicitly did not diagnose it): `Rate4SiteLLCache`'s signature is
    // `branchLengthSignature | rateGrid`, which covers the branch lengths and — since the signature
    // emits `${branchKey}:${len}` pairs — the TOPOLOGY, but NOT the ALIGNMENT.  An accepted alignment
    // move changes the COLUMN SET while leaving every branch length untouched, so the signature matched,
    // the stale table was returned, and a BORN column's `table.get(key)` was `undefined`.
    //
    // ★ PLAN CORRECTION: the audit recorded this as "--rate4site --thinning 1".  It is NOT
    // thinning-1-specific — MEASURED crashing at `--thinning` 1, 2, 3 AND 5.  The default `--thinning
    // 10` survives only because consecutive thinned samples almost never share a branch-length
    // signature.  (The audit's `--thinning 10` "second failure mode" was a harness artefact: `-o
    // /dev/null` makes the renderer open `/dev/null.rate4site.tsv` ⇒ EACCES.)  And `--rate4site` is NOT
    // fixed-alignment, contra the module header: its run reports realign acceptances of 4/10, 7/7, 9/10.
    //
    // THE FIX is the issue-#43 shape already in `branch-site-omega.ts`: on a signature HIT, fill any
    // MISSING column key lazily from the retained prefels.  Applied to all THREE unguarded instances
    // (`rate4site`, `codon-site-omega`, `raser-persite`); the latter two are fixed-alignment owners, so
    // LATENT, and are guarded pre-emptively.  Reusing an entry is EXACT (equal coord key ⇒ equal column
    // ⇒ equal f given the signature's lengths + topology), hence byte-neutral where it already worked.
    it.each([['1'], ['5']])('--rate4site --thinning %s: TS no longer crashes AND native == TS', (th) => {
      const run = (o: string) => ['--input', input, '-m', LG, '--seed', SEED, '--iterations', N,
        '--thinning', th, '--rate4site', '-o', o];
      const nOut = path.join(dir, `r4-n${th}.sto`);
      const tOut = path.join(dir, `r4-t${th}.sto`);
      const n = runNative(run(nOut));
      const t = runTS(run(tOut));
      expect({ native: n.status }).toEqual({ native: 0 });
      // ★ THE PIN THAT INVERTS: before the fix this was exit 1 with
      // `TypeError: Cannot read properties of undefined (reading 'map')` at `rate4SitePosterior`.
      expect({ ts: t.status, crashed: /Cannot read properties of undefined/.test(t.stderr ?? '') })
        .toEqual({ ts: 0, crashed: false });
      for (const s of ['rate4site', 'rate4site-lo', 'rate4site-hi']) {
        expect(fs.readFileSync(`${nOut}.${s}.tsv`, 'utf-8')).toBe(fs.readFileSync(`${tOut}.${s}.tsv`, 'utf-8'));
      }
    }, 1_800_000);

    // BYTE-NEUTRALITY of a TS-side fix: the configuration that already worked must be unchanged.
    it('--rate4site at the DEFAULT thinning is still native == TS', () => {
      const run = (o: string) => ['--input', input, '-m', LG, '--seed', SEED, '--iterations', N,
        '--rate4site', '-o', o];
      const nOut = path.join(dir, 'r4-nd.sto');
      const tOut = path.join(dir, 'r4-td.sto');
      expect(runNative(run(nOut)).status).toBe(0);
      expect(runTS(run(tOut)).status).toBe(0);
      expect(fs.readFileSync(`${nOut}.rate4site.tsv`, 'utf-8'))
        .toBe(fs.readFileSync(`${tOut}.rate4site.tsv`, 'utf-8'));
    }, 1_800_000);
  });

  describe('J2. the length-cap carried-likelihood defect — FIXED at the source, now a PARITY cell', () => {
    // ★★ HISTORY, kept because the gap between what this cell asserted and what it asserts now IS the
    // finding.  `ts/mcmc-runner.ts` adopted a `treeScale`/`branchSlide` proposal's recomputed `newLL`
    // INLINE on accept, while the length cap is a POST-acceptance reversion that flipped `accepted`
    // back WITHOUT rolling `currentLL`/`currentPrior` back — so after a cap-reverted accept the
    // reference carried a likelihood belonging to a state it had DISCARDED, and every later accept
    // ratio used it.  The native restores both the lengths and `cur_ll`, so it was the CORRECT tier,
    // and a finite `--max-branch-length` was REFUSED by name rather than port a reference bug.
    //
    // ✔ FIXED 2026-12-07 (owner decision — *"fix and re-baseline"*): the runner snapshots {LL, prior}
    // before the move and RESTORES them on ANY post-acceptance reversion, the `isValidHistory` hook
    // included.  This cell previously asserted the DEFECT and was written to FAIL the day it was
    // repaired.  It failed.  So it is RE-BASELINED to the repaired behaviour rather than deleted — the
    // same discipline the `--gtr` summed-out row took when its refusal was lifted.
    const BRANCH_SLIDE_ONLY = ['--weight-scale', '0', '--weight-branch', '0', '--weight-node', '0',
      '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0',
      '--weight-nni', '0', '--weight-nnia', '0', '--weight-slide', '1'];

    it('a finite --max-branch-length now RUNS natively (the refusal is lifted)', () => {
      const r = runNative(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '20',
        '-o', path.join(dir, 'mbl-lifted.sto'), '--max-branch-length', '1.5']);
      expect(r.status).toBe(0);
      expect(r.stderr ?? '').not.toMatch(/MIS-CARRIES/);
    }, 300_000);

    // ★ THE DISCRIMINATING EXPERIMENT, inverted.  At cap 0.3 EVERY initial branch already violates, so
    // every accept is reverted.  BEFORE the fix TS reported the UNREVERTED initial `tree_height`
    // together with a logL BIT-IDENTICAL to the cap-999 run where the same move was genuinely
    // ACCEPTED — the signature of keeping a discarded state's score.  Now the height still shows the
    // rollback AND the logL is the reverted state's own.  ⚠ The `not.toBe` is the load-bearing half:
    // it is exactly the equality that used to hold, so this cell fails if the defect ever returns.
    it('TS now reports the REVERTED state likelihood after a cap reversion', () => {
      const tsRow1 = (cap: string) => {
        const tr = path.join(dir, `cap-${cap}.tsv`);
        const r = runTS(['--input', input, '-m', LG, '--seed', SEED, '--iterations', '3',
          '--thinning', '1', '--trace', tr, '-o', path.join(dir, `cap-${cap}.sto`),
          '--max-branch-length', cap, ...BRANCH_SLIDE_ONLY]);
        expect(r.status).toBe(0);
        const cols = fs.readFileSync(tr, 'utf-8').trimEnd().split('\n')[1].split('\t');
        return { logL: cols[1], height: cols[2], capRejections: /Length-cap rejections: ([1-9]\d*)/.exec(r.stderr ?? '')?.[1] };
      };
      const capped = tsRow1('0.3');
      const free = tsRow1('999');
      // NON-VACUITY: the cap must actually have reverted accepts, or this cell asserts nothing.
      expect(capped.capRejections).toBeDefined();
      // The state WAS rolled back (the initial height) — true before AND after the fix …
      expect(capped.height).not.toBe(free.height);
      // … and NOW the likelihood is rolled back with it.  This inequality is the repair.
      expect(capped.logL).not.toBe(free.logL);
    }, 600_000);

    // ★★ THE CELL THE REFUSAL WAS BLOCKING: with the cap BINDING, the two tiers agree byte-for-byte.
    // ⚠ The rejection-count floor is what stops this going vacuous — at a cap the chain never reaches,
    // this would be the no-cap cell wearing a flag.
    it.each([['0.3', 294], ['1.5', 66]])(
      'native == TS byte-for-byte at a BINDING --max-branch-length %s', (cap, minRej) => {
      const run = (o: string, tr: string) => ['--input', input, '-m', LG, '--seed', SEED,
        '--iterations', N, '--thinning', '1', '--trace', tr, '-o', o,
        '--max-branch-length', cap, ...BRANCH_SLIDE_ONLY];
      const nTr = path.join(dir, `bind-n-${cap}.tsv`);
      const tTr = path.join(dir, `bind-t-${cap}.tsv`);
      expect(runNative(run(path.join(dir, `bind-n-${cap}.sto`), nTr)).status).toBe(0);
      const t = runTS(run(path.join(dir, `bind-t-${cap}.sto`), tTr));
      expect(t.status).toBe(0);
      // MEASURED 2026-12-07: 294 reversions at cap 0.3, 66 at cap 1.5 over 400 iterations.
      const rej = Number(/Length-cap rejections: (\d+)/.exec(t.stderr ?? '')?.[1] ?? '0');
      expect(rej).toBeGreaterThanOrEqual(minRej);
      expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
      expect(fs.readFileSync(path.join(dir, `bind-n-${cap}.sto`)))
        .toEqual(fs.readFileSync(path.join(dir, `bind-t-${cap}.sto`)));
    }, 1_200_000);

    // THE SCOPE BOUND, asserted rather than argued: the no-cap chain was byte-identical native == TS
    // BEFORE the fix too, so nothing about the branch-length mover itself was ever in question — only
    // the reversion path was.  Retained as the control that keeps the cells above interpretable.
    it('with NO cap the same branchSlide-only chain is byte-identical native == TS', () => {
      const run = (o: string, tr: string) => ['--input', input, '-m', LG, '--seed', SEED,
        '--iterations', N, '--thinning', '1', '--trace', tr, '-o', o, ...BRANCH_SLIDE_ONLY];
      const nTr = path.join(dir, 'ncap-n.tsv');
      const tTr = path.join(dir, 'ncap-t.tsv');
      expect(runNative(run(path.join(dir, 'ncap-n.sto'), nTr)).status).toBe(0);
      expect(runTS(run(path.join(dir, 'ncap-t.sto'), tTr)).status).toBe(0);
      expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
      expect(fs.readFileSync(path.join(dir, 'ncap-n.sto')))
        .toEqual(fs.readFileSync(path.join(dir, 'ncap-t.sto')));    }, 1_200_000);
  });
});
