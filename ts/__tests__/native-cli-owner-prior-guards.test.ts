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
  && ['lg.json', 'ecm-rest.json'].every(f => fs.existsSync(path.join(D, f)));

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
const ROWS: ReadonlyArray<readonly [string, string, string, string[], string, string, string, string[]]> = [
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
];

const run = (model: string, fixture: string, extra: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', fixture, '-m', path.join(D, model),
                     '-n', '6', '-s', '42', ...extra, '-o', path.join(REPO, 'rust', 'target', 'guard-probe.sto')],
            { encoding: 'utf-8', timeout: 300000, cwd: REPO });

describe('owner-gated prior guards refuse the degenerate value, and ONLY when the owner is on', () => {
  for (const [flag, bad, good, owner, model, fixture, needle, offOwner] of ROWS) {
    (ready ? it : it.skip)(`${flag}`, () => {
      // (1) owner ON + bad ⇒ refuses, naming its OWN term and parameter.  ⛔ Pinning the MESSAGE,
      //     not the exit code: an exit code cannot say WHICH guard fired, and a row that refuses
      //     for a neighbouring reason would pass an exit-code check.
      const on = run(model, fixture, [...owner, flag, bad]);
      expect(`${flag} :: ${(on.stderr ?? '').includes(needle) ? needle : (on.stderr ?? '').slice(0, 90)}`)
        .toBe(`${flag} :: ${needle}`);
      expect(on.status).toBe(1);
      expect(on.signal ?? 'none').toBe('none');   // a timeout must not pass as a refusal

      // (2) owner ON + good ⇒ runs.  Without this the guard could refuse everything.
      const ok = run(model, fixture, [...owner, flag, good]);
      expect(`${flag} good :: exit ${ok.status}`).toBe(`${flag} good :: exit 0`);

      // (3) owner OFF + bad ⇒ runs, because the reference never reaches its guard.  ⛔ THE LEG THAT
      //     CAUGHT THE NARROWING: `--cat-alpha 0` alone refused at exit 1 natively while the
      //     reference exits 0.
      const off = run(model, fixture, [...offOwner, flag, bad]);
      expect(`${flag} owner-off :: exit ${off.status}`).toBe(`${flag} owner-off :: exit 0`);
    }, 300000);
  }

  (ready ? it : it.skip)('every table row is covered here', () => {
    // ⛔ NON-VACUITY: the cargo census proves the rows EXIST; this proves each one is EXERCISED.
    // A row added to the table without a case here would otherwise be pinned by nothing behavioural.
    const src = fs.readFileSync(path.join(REPO, 'rust/src/bin/evolmoves/commands/mcmc.rs'), 'utf-8');
    const block = src.slice(src.indexOf('for (term, param, flag, v, dom, owner_on) in ['));
    const flags = [...block.slice(0, block.indexOf('\n    ] {')).matchAll(/"(--[a-z0-9-]+)"/g)].map(m => m[1]);
    expect(flags.length).toBeGreaterThanOrEqual(12);
    expect([...flags].sort()).toEqual([...ROWS.map(r => r[0])].sort());
  });
});
