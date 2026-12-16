/**
 * ⛔ The twelve owner-gated prior guards, pinned BEHAVIOURALLY — by spawning the binary.
 *
 * The cargo-side `rate_guard_census` is a SOURCE SCRAPE: it proves a ROW EXISTS in the table. It
 * cannot see whether the guard RUNS, and this project has now been bitten by that gap twice in one
 * day, in opposite directions:
 *
 *   ✔ the rows sat inside `if time_tree`, a block that had not run for a Mode-1 owner, so
 *     `--sample-cat --cat-alpha 0` exited 0 with a FROZEN CHAIN while the census was green;
 *   ✔ moving them out WITHOUT a predicate made them run always, so `--cat-alpha 0` with NO
 *     `--sample-cat` refused at exit 1 where the reference exits 0.
 *
 * Only spawning the binary separates those three states. Each row is therefore checked THREE ways:
 *   owner ON  + bad value  ⇒ exit 1, naming its own term and parameter
 *   owner ON  + good value ⇒ exit 0        (the guard is not refusing everything)
 *   owner OFF + bad value  ⇒ exit 0        (the reference's behaviour; a value that cannot reach a
 *                                           sampler is inert, and refusing it is a NARROWING)
 *
 * ⚠ The owner-OFF leg is the one that would be dropped as "obviously fine". It is the leg that
 * caught the narrowing.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const D = __dirname + '/__data__';
const PROT = path.join(D, 'protein-x4.stk');
/** ⛔ A CLEAN protein fixture (no IUPAC code).  `raser` and `site-nu` declare
 *  `composes_with_extended_leaf_obs: false` and correctly REFUSE the `X` fixture, so using it for
 *  their rows measured that refusal rather than the guard under test. */
const CLEAN = path.join(D, 'protein-clean4.stk');
const CODON = path.join(D, 'codon-x4.stk');
const DEMES = path.join(D, 'bdmm-demes-x4.tsv');
const ready = fs.existsSync(NATIVE) && fs.existsSync(PROT) && fs.existsSync(CODON) && fs.existsSync(DEMES)
  && fs.existsSync(CLEAN)
  && ['lg.json', 'ecm-rest.json', 'lg-c10.json'].every(f => fs.existsSync(path.join(D, f)));

/**
 * [flag, bad, good, owner argv, model, fixture, expected `term: param`, OWNER-OFF argv]
 *
 * ⛔ The last column exists because "drop the owner flag" is NOT always a valid configuration, and
 * assuming it was made four rows fail for a reason that had nothing to do with their guard:
 * ✔ MEASURED, a codon model with NO substitution owner is refused by a PRE-EXISTING guard
 * ("a codon model (-m <codon.json>) requires a codon substitution factor"). So a codon row's
 * owner-off leg substitutes a DIFFERENT codon owner — the flag's own owner is off, which is the
 * property under test, while the config stays legal.
 */
const ROWS: ReadonlyArray<readonly [string, string, string, string[], string, string, string, string[], string?]> = [
  ['--cat-alpha',               '0', '1', ['--sample-cat'],             'lg.json',       CLEAN, 'catPoissonPrior: alphaZ', []],
  ['--partition-conc',          '0', '1', ['--partition', 'codon'],     'lg.json',       CLEAN, 'partitionRatePrior: dirichletConc', []],
  ['--partition-exch-conc',     '0', '1', ['--partition', 'codon'],     'lg.json',       CLEAN, 'partitionRatePrior: exchConc', []],
  ['--partition-freq-conc',     '0', '1', ['--partition', 'codon'],     'lg.json',       CLEAN, 'partitionRatePrior: freqConc', []],
  ['--site-omega-conc',         '0', '1', ['--sample-site-omega'],      'ecm-rest.json', CODON, 'codonSiteOmegaPrior: dirichletConc', ['--sample-gy-omega']],
  ['--raser-alpha',             '0', '1', ['--sample-raser'],           'lg.json',       CLEAN, 'raserPrior: gammaAlpha', []],
  ['--raser-persite-conc',      '0', '1', ['--sample-raser-persite'],   'lg.json',       CLEAN, 'buildRaserPerSiteConfig: dirichletConc', []],
  ['--mutsel-sites-conc',       '0', '1', ['--sample-mutsel-sites', '2'], 'ecm-rest.json', CODON, 'mutSelSitesPrior: dirichletConc', ['--sample-gy-omega']],
  ['--rate4site-alpha',         '0', '1', ['--rate4site'],              'lg.json',       CLEAN, 'buildRate4SiteConfig: gammaAlpha', []],
  ['--mutsel-fitness-sd',       '0', '1', ['--sample-mutsel'],          'ecm-rest.json', CODON, 'mutSelPrior: fitnessPriorSd', ['--sample-gy-omega']],
  ['--mutsel-sites-fitness-sd', '0', '1', ['--sample-mutsel-sites', '2'], 'ecm-rest.json', CODON, 'mutSelSitesPrior: fitnessPriorSd', ['--sample-gy-omega']],
  ['--bdmm-origin-freq-alpha',  '0', '1', ['--bdmm', '--bdmm-deme-data', DEMES, '--bdmm-origin-freq'], 'lg.json', CLEAN, 'bdmmTerm: originFreqPriorAlpha', ['--bdmm', '--bdmm-deme-data', DEMES]],
  // ⛔ 2026-12-16 — the two `Option<f64>` scales.  The cargo census was blind to them BY TYPE (it
  // matched `: f64,` only), so a prior behind an `Option` could not enter its population whatever
  // it was called.  ✔ `--indel-rate-prior-mean 0` is the sharper of the two: native exit 0 with
  // TWO distinct logL over 20 iterations and EMPTY stderr — a frozen chain writing a plausible file.
  ['--coalescent-ne',           '0', '1', ['--time-tree'],              'lg.json',       CLEAN, 'constantCoalescentTermFixedNe: Ne', []],
  ['--indel-rate-prior-mean',   '0', '1', ['--sample-indel'],           'lg.json',       CLEAN, 'indelRatesPrior: priorMean', []],
  // ⚠ The one row whose BAD value is out of RANGE rather than zero — a probability above 1.  ✔ It
  // sat beside four guarded sampling fractions in the Mode-2 table and was not one of them:
  // measured, `--fbd --fbd-removal-prob 2` ran natively at exit 0.
  ['--fbd-removal-prob',        '2', '1', ['--fbd'],                    'lg.json',       CLEAN, 'fbdTerm: removalProb', []],
  // ⚠ These two need the C-MIXTURE model (`--sample-tkfdp` refuses a plain one), and their
  // owner-off leg must therefore keep `-m lg-c10.json` legal — a bare profile-mixture model with no
  // owner is refused by a PRE-EXISTING guard, so the off leg substitutes the SIBLING owner
  // `--sample-cmixture`: the flag's own owner is off, which is the property under test, while the
  // configuration stays legal.  (Same shape as the codon rows above.)
  ['--tkfdp-sigma-h',           '0', '1', ['--sample-tkfdp'],           'lg-c10.json',   CLEAN, 'columnCRPCap2Prior: sigmaH', ['--sample-cmixture'], '2'],
  ['--tkfdp-alphaz',            '0', '1', ['--sample-tkfdp'],           'lg-c10.json',   CLEAN, 'columnCRPCap2Prior: alphaZ', ['--sample-cmixture'], '2'],
];

/**
 * The COUNT guards — `[flag, bad, good, owner argv, expected `term: param`, OWNER-OFF argv]`.
 *
 * ⛔ A SEPARATE table because the domain is different (an integer count, `>= 1`) and because four of
 * these six were LIVE GAPS: ✔ measured 2026-12-16, `--bdsky-intervals 0` / `--bdsir-intervals 0` /
 * `--bdmm-intervals 0` / `--masco-ne-intervals 0` each ran natively at exit 0 (3-4 distinct logL)
 * where the reference refuses by name.  Zero intervals is not a coarse skyline, it is NO skyline.
 *
 * ⚠ The two raser rows were already shipped as standalone `if`s and are folded into the same table
 * UNCHANGED; they are here so the coverage check below can compare the table to this list as SETS.
 */
const COUNT_ROWS: ReadonlyArray<readonly [string, string, string, string[], string, string[]]> = [
  ['--raser-classes',      '0', '4', ['--sample-raser'],         'raserPrior: gammaK', []],
  ['--raser-classes',      '0', '4', ['--sample-raser-persite'], 'buildRaserPerSiteConfig: gammaK', []],
  ['--bdsky-intervals',    '0', '2', ['--bdsky'],                'bdskyTerm: intervals', []],
  ['--bdsir-intervals',    '0', '2', ['--bdsir'],                'bdsirTerm: intervals', []],
  ['--bdmm-intervals',     '0', '2', ['--bdmm', '--bdmm-deme-data', DEMES],   'bdmmTerm: intervals', []],
  ['--masco-ne-intervals', '0', '2', ['--masco', '--masco-deme-data', DEMES], 'mascotTerm: neIntervals', []],
];

/** ⚠ `iters` is a PARAMETER, not something a row can append to `extra`: this helper already passes
 *  `-n`, and a second copy is a clap duplicate-argument error (exit 2) — the artifact that hid two
 *  of today's gaps.  The TKF-DP rows need a smaller count because a C-mixture chain is expensive
 *  (✔ measured: `--sample-tkfdp` at `-n 20` exceeded 300 s, at `-n 3` it completes). */
const run = (model: string, fixture: string, extra: string[], iters = '6') =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', fixture, '-m', path.join(D, model),
                     '-n', iters, '-s', '42', ...extra, '-o', path.join(REPO, 'rust', 'target', 'guard-probe.sto')],
            { encoding: 'utf-8', timeout: 300000, cwd: REPO });

describe('owner-gated prior guards refuse the degenerate value, and ONLY when the owner is on', () => {
  for (const [flag, bad, good, owner, model, fixture, needle, offOwner, iters] of ROWS) {
    (ready ? it : it.skip)(`${flag}`, () => {
      // (1) owner ON + bad ⇒ refuses, naming its OWN term and parameter.  ⛔ Pinning the MESSAGE,
      //     not the exit code: an exit code cannot say WHICH guard fired, and a row that refuses
      //     for a neighbouring reason would pass an exit-code check.
      const on = run(model, fixture, [...owner, flag, bad], iters);
      expect(`${flag} :: ${(on.stderr ?? '').includes(needle) ? needle : (on.stderr ?? '').slice(0, 90)}`)
        .toBe(`${flag} :: ${needle}`);
      expect(on.status).toBe(1);
      expect(on.signal ?? 'none').toBe('none');   // a timeout must not pass as a refusal

      // (2) owner ON + good ⇒ runs.  Without this the guard could refuse everything.
      const ok = run(model, fixture, [...owner, flag, good], iters);
      expect(`${flag} good :: exit ${ok.status}`).toBe(`${flag} good :: exit 0`);

      // (3) owner OFF + bad ⇒ runs, because the reference never reaches its guard.  ⛔ THE LEG THAT
      //     CAUGHT THE NARROWING: `--cat-alpha 0` alone refused at exit 1 natively while the
      //     reference exits 0.
      const off = run(model, fixture, [...offOwner, flag, bad], iters);
      expect(`${flag} owner-off :: exit ${off.status}`).toBe(`${flag} owner-off :: exit 0`);
    }, 300000);
  }

  (ready ? it : it.skip)('every table row is covered here', () => {
    // ⛔ NON-VACUITY: the cargo census proves the rows EXIST; this proves each one is EXERCISED.
    // A row added to the table without a case here would otherwise be pinned by nothing behavioural.
    const src = fs.readFileSync(path.join(REPO, 'rust/src/bin/evolmoves/commands/mcmc.rs'), 'utf-8');
    const block = src.slice(src.indexOf('for (term, param, flag, v, dom, owner_on) in ['));
    const flags = [...block.slice(0, block.indexOf('\n    ] {')).matchAll(/"(--[a-z0-9-]+)"/g)].map(m => m[1]);
    expect(flags.length).toBeGreaterThanOrEqual(17);
    expect([...flags].sort()).toEqual([...ROWS.map(r => r[0])].sort());
  });
});

describe('the Mode-2 hyperparameter guards are OWNER-GATED, not just --time-tree-gated', () => {
  /**
   * ⛔ That loop used to fire for ANY `--time-tree` run, so a flag only ONE tree prior reads refused
   * a configuration the reference RUNS.  ✔ MEASURED 2026-12-16, three of them, each `--time-tree`
   * with NO owner flag: native exit 1 against the reference's exit 0.  Forty-two rows shared the
   * defect; the predicate is now DERIVED from the term name each row already carries, so a row added
   * for a new prior cannot forget its gate.
   *
   * ⚠ The owner-ON leg is here too, because a gate that only checked the OFF leg would pass on a
   * table whose guard had been deleted outright — which is the other way to make the OFF leg green.
   */
  for (const [flag, bad, owner, needle] of [
    ['--bdsky-rho', '2', ['--bdsky'], 'bdskyTerm: samplingFraction'],
    ['--fbd-sampling-fraction', '2', ['--fbd'], 'fbdTerm: samplingFraction'],
    ['--bdmm-rho', '2', ['--bdmm', '--bdmm-deme-data', DEMES], 'bdmmTerm: samplingFraction'],
    ['--yule-lambda-prior', '0', ['--yule'], 'yuleTerm: lambdaPriorRate'],
  ] as ReadonlyArray<readonly [string, string, string[], string]>) {
    (ready ? it : it.skip)(`${flag} refuses under its owner and is INERT under a bare --time-tree`, () => {
      const on = run('lg.json', CLEAN, [...owner, flag, bad]);
      expect(`${flag} :: ${(on.stderr ?? '').includes(needle) ? needle : (on.stderr ?? '').slice(0, 90)}`)
        .toBe(`${flag} :: ${needle}`);
      expect(on.status).toBe(1);
      // ⛔ THE LEG THAT CAUGHT IT: a bare `--time-tree` builds a DIFFERENT tree prior, so this flag
      // reaches no term at all and the reference exits 0.
      const off = run('lg.json', CLEAN, ['--time-tree', flag, bad]);
      expect(`${flag} no-owner :: exit ${off.status}`).toBe(`${flag} no-owner :: exit 0`);
    }, 300000);
  }

  (ready ? it : it.skip)('every Mode-2 term in the table has an owner flag mapped', () => {
    // ⛔ The match arm panics on an unmapped term, which is a RUNTIME failure only on a run that
    // reaches it.  This compares the table's TERM set to the match's arms as SETS, so a row added
    // for a prior nobody mapped is caught without having to spawn that prior's chain.
    const src = fs.readFileSync(path.join(REPO, 'rust/src/bin/evolmoves/commands/mcmc.rs'), 'utf-8');
    const block = src.slice(src.indexOf('for (term, param, flag, v, dom) in ['));
    const table = block.slice(0, block.indexOf('\n        ] {'));
    const terms = new Set([...table.matchAll(/\("([A-Za-z]+Term)"/g)].map(m => m[1]));
    const matchBlock = block.slice(block.indexOf('let owner_on = match term {'));
    const mapped = new Set([...matchBlock.slice(0, matchBlock.indexOf('other =>')).matchAll(/"([A-Za-z]+Term)" =>/g)].map(m => m[1]));
    expect(terms.size).toBeGreaterThanOrEqual(10);   // non-vacuity: the scrape must find the table
    expect([...terms].sort()).toEqual([...mapped].sort());
  });
});

describe('owner-gated COUNT guards refuse zero, and ONLY when the owner is on', () => {
  for (const [flag, bad, good, owner, needle, offOwner] of COUNT_ROWS) {
    (ready ? it : it.skip)(`${flag} (${needle.split(':')[0]})`, () => {
      const on = run('lg.json', CLEAN, [...owner, flag, bad]);
      expect(`${needle} :: ${(on.stderr ?? '').includes(needle) ? needle : (on.stderr ?? '').slice(0, 90)}`)
        .toBe(`${needle} :: ${needle}`);
      expect(on.status).toBe(1);
      expect(on.signal ?? 'none').toBe('none');

      const ok = run('lg.json', CLEAN, [...owner, flag, good]);
      expect(`${needle} good :: exit ${ok.status}`).toBe(`${needle} good :: exit 0`);

      // ⛔ The owner-OFF leg, for the same reason as the table above: a count that cannot reach a
      // term is inert, and refusing it would be a NARROWING the reference does not have.
      const off = run('lg.json', CLEAN, [...offOwner, flag, bad]);
      expect(`${needle} owner-off :: exit ${off.status}`).toBe(`${needle} owner-off :: exit 0`);
    }, 300000);
  }

  (ready ? it : it.skip)('--adapt-weights-interval 0 PANICKED; it now refuses by name', () => {
    // ✔ MEASURED 2026-12-16: exit **101** before the guard — a panic on an ordinary command line,
    // not a wrong answer.  The reference refuses with `moveWeightAdaptInterval must be >= 1; got 0`
    // (a SEMICOLON, and no `term:` prefix), so the native keeps that wording verbatim rather than
    // bending it into the table's `{term}: {param}` format string.
    const bad = run('lg.json', CLEAN, ['--adapt-weights', '--adapt-weights-interval', '0']);
    expect(`exit ${bad.status}`).toBe('exit 1');
    expect(bad.stderr ?? '').toContain('moveWeightAdaptInterval must be >= 1');
    const ok = run('lg.json', CLEAN, ['--adapt-weights', '--adapt-weights-interval', '100']);
    expect(`good :: exit ${ok.status}`).toBe('good :: exit 0');
    // owner OFF: the interval is inert without --adapt-weights.
    const off = run('lg.json', CLEAN, ['--adapt-weights-interval', '0']);
    expect(`owner-off :: exit ${off.status}`).toBe('owner-off :: exit 0');
  }, 300000);

  // ⛔ THE RUN-CONTROL PAIR — not owner-gated, and both ran SILENTLY.  ✔ MEASURED: `-n 0` exited 0
  // and WROTE AN OUTPUT FILE from a chain that never executed; `--thinning 0` likewise.  The
  // reference refuses both by name.  ⚠ Both were first probed as already-refused, because the probe
  // argv already carried the flag and clap's DUPLICATE-ARGUMENT error is exit 2 — which reads like a
  // refusal until the message is read.  These cells therefore pin the MESSAGE, never the exit code
  // alone, and pass the flag exactly once.
  for (const [flag, bad, good, other, needle] of [
    ['-n', '0', '6', ['--thinning', '1'], '--iterations must be a positive finite integer.'],
    ['--thinning', '0', '1', ['-n', '6'], '--thinning must be positive'],
  ] as ReadonlyArray<readonly [string, string, string, string[], string]>) {
    (ready ? it : it.skip)(`${flag} ${bad} refuses by name (it ran at exit 0 before)`, () => {
      // ⚠ `other` supplies the OTHER run-control flag explicitly — the row under test is passed
      // EXACTLY ONCE (a second copy is clap exit 2, the artifact that hid both of these), and the
      // chain stays 6 iterations rather than falling through to the multi-thousand default.
      const probe = (v: string) => spawnSync(
        NATIVE, ['--reproducible', 'mcmc', '-i', CLEAN, '-m', path.join(D, 'lg.json'),
                 flag, v, ...other, '-s', '42', '-o', path.join(REPO, 'rust', 'target', 'guard-probe.sto')],
        { encoding: 'utf-8', timeout: 300000, cwd: REPO });
      const r = probe(bad);
      expect(`${flag} :: ${(r.stderr ?? '').includes(needle) ? needle : (r.stderr ?? '').slice(0, 90)}`)
        .toBe(`${flag} :: ${needle}`);
      expect(r.status).toBe(1);        // ⛔ 1, not 2: a clap parse error would mean the probe is wrong.
      const ok = probe(good);
      expect(`${flag} good :: exit ${ok.status}`).toBe(`${flag} good :: exit 0`);
    }, 300000);
  }

  (ready ? it : it.skip)('every COUNT table row is covered here', () => {
    const src = fs.readFileSync(path.join(REPO, 'rust/src/bin/evolmoves/commands/mcmc.rs'), 'utf-8');
    const block = src.slice(src.indexOf('for (term, param, flag, v, owner_on) in ['));
    const rows = [...block.slice(0, block.indexOf('\n    ] {')).matchAll(/\("([A-Za-z0-9]+)", "([A-Za-z]+)", "(--[a-z0-9-]+)"/g)]
      .map(m => `${m[1]}: ${m[2]}|${m[3]}`);
    expect(rows.length).toBeGreaterThanOrEqual(6);
    expect([...rows].sort()).toEqual([...COUNT_ROWS.map(r => `${r[4]}|${r[0]}`)].sort());
  });

  // ⛔ THE ANTI-OVER-REFUSAL CONTROL, and it is why the count guard is a TABLE and not a rule.
  // ✔ MEASURED, every one of these runs at exit 0 on BOTH tiers with the count at ZERO.  A blanket
  // "every count must be >= 1" would delete four shipped configurations.
  for (const [label, argv] of [
    ['--site-omega-classes 0', ['--sample-site-omega', '--site-omega-classes', '0']],
    ['--raser-persite-grid 0', ['--sample-raser-persite', '--raser-persite-grid', '0']],
    ['--cat-aux-classes 0',    ['--sample-cat', '--cat-aux-classes', '0']],
    ['--slice-steps 0',        ['--weight-slice-branch', '1', '--slice-steps', '0']],
  ] as ReadonlyArray<readonly [string, string[]]>) {
    (ready ? it : it.skip)(`${label} is LEGAL — the count guard must not swallow it`, () => {
      const model = label.startsWith('--site-omega') ? 'ecm-rest.json' : 'lg.json';
      const fixture = label.startsWith('--site-omega') ? CODON : CLEAN;
      const r = run(model, fixture, argv);
      expect(`${label} :: exit ${r.status}`).toBe(`${label} :: exit 0`);
    }, 300000);
  }
});
