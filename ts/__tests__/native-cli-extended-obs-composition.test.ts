/**
 * ⛔ `OwnerCaps::composes_with_extended_leaf_obs` is a HAND-SET boolean, and two of fifteen rows
 * said the opposite of what the code did.
 *
 * ✔ MEASURED 2026-12-16, both on a protein alignment whose ONLY unusual character is one IUPAC `X`
 * (the standard "any amino acid" code, so this is ordinary input, not a corner case):
 *
 *   cmixture    declared `true`, PANICKED at exit 101 — fixed by repairing the PEEL
 *               (`canonical_peel_blocks`), after which the bit became true.
 *   summed-out  declared `true`, PANICKED at exit 101 (`summed_out.rs` "index out of bounds: the
 *               len is 20 but the index is 25") — flipped to `false`, since the reference also
 *               fails here, only more legibly (exit 1 blaming a NaN three steps from the cause).
 *
 * The ENFORCEMENT was never the problem: one scan at `move_classes.rs` finds the first active owner
 * declaring `false`.  What was wrong is a DECLARATION nothing verified — the shape this estate keeps
 * paying for.  The remaining `true` rows have never been measured, which is exactly the state the
 * two wrong ones were in.
 *
 * ⛔ WHAT THIS ASSERTS, stated narrowly on purpose.  The field's own doc is about the Felsenstein
 * leaf fill INDEXING OUTSIDE the observation table — i.e. a PANIC.  An owner that refuses an
 * extended residue for an unrelated reason (a composition guard, a missing codon model) is not
 * violating it.  So the assertion is NO PANIC, not exit 0; a stricter-looking check would fail for
 * the wrong reason and get loosened.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const D = __dirname + '/__data__';
const PROT_X = path.join(D, 'protein-x4.stk');   // one IUPAC `X`
const CODON_X = path.join(D, 'codon-x4.stk');    // one IUPAC `N` inside a codon
const ready = ['lg.json', 'lg-c10.json', 'ecm-rest.json'].every(f => fs.existsSync(path.join(D, f)))
  && fs.existsSync(NATIVE) && fs.existsSync(PROT_X) && fs.existsSync(CODON_X);

/** Owners whose row declares `composes_with_extended_leaf_obs: true`, with the argv that activates each. */
const COMPOSING: ReadonlyArray<readonly [string, string[], string, string]> = [
  ['cat',           ['--sample-cat'],              'lg.json',      PROT_X],
  ['partition',     ['--partition', 'codon'],      'lg.json',      PROT_X],
  ['mixdom',        ['--mixdom'],                  'lg.json',      PROT_X],
  ['cmixture',      ['--sample-cmixture'],         'lg-c10.json',  PROT_X],
  // ⚠ tkfdp runs at n=3, not 6.  ✔ MEASURED (pre-existing, present in its BASELINE too, so not
  // caused by the extended residue): it completes 3 iterations in 0.03 s but does not finish 6 in
  // 120 s — a per-iteration cliff recorded by the capability audit and not this gate's subject.
  // The leaf fill runs on iteration 0, so 3 exercises the claim this test makes.
  ['tkfdp',         ['--sample-tkfdp', '-n', '3'],  'lg-c10.json',  PROT_X],
  ['gy94',          ['--sample-gy-omega'],         'ecm-rest.json', CODON_X],
  ['mutsel',        ['--sample-mutsel'],           'ecm-rest.json', CODON_X],
  ['site-omega',    ['--sample-site-omega'],       'ecm-rest.json', CODON_X],
];

/** Owners declaring `false` — they must REFUSE BY NAME, never crash. */
const REFUSING: ReadonlyArray<readonly [string, string[]]> = [
  ['summed-out', ['--summed-out-msa']],
  ['raser',      ['--sample-raser']],
  ['site-nu',    ['--sample-raser-persite']],
];

const run = (model: string, fixture: string, extra: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', fixture, '-m', path.join(D, model),
                     '-s', '42', '-n', '6', ...extra, '-o', '/dev/null'],
            { encoding: 'utf-8', timeout: 300000, cwd: REPO });

describe('extended observed residues compose as each owner declares', () => {
  for (const [tag, flags, model, fixture] of COMPOSING) {
    (ready ? it : it.skip)(`${tag} declares it composes — and does not panic`, () => {
      const r = run(model, fixture, flags);
      // ⛔ A TIMEOUT MUST NOT PASS.  ✔ MEASURED: `tkfdp` consumed the full 300 s budget and went
      // GREEN, because a killed process has empty stderr and "no panic" is satisfied by silence —
      // a vacuous pass inside a green run, which is the exact failure class this file exists for.
      // `spawnSync` reports a timeout as `signal: 'SIGTERM'` with a null status.
      expect(`${tag}: signal ${r.signal ?? 'none'}`).toBe(`${tag}: signal none`);
      // ⛔ exit 101 + "panicked at" is the declared-true-but-crashes defect, twice measured.
      expect(`${tag}: ${(r.stderr ?? '').match(/panicked at [^\n]*/)?.[0] ?? 'no panic'}`).toBe(`${tag}: no panic`);
      expect(r.status).not.toBe(101);
    }, 300000);
  }

  for (const [tag, flags] of REFUSING) {
    (ready ? it : it.skip)(`${tag} declares it does NOT compose — refuses by name, never crashes`, () => {
      const r = run('lg.json', PROT_X, flags);
      expect(r.status).toBe(1);
      expect(r.stderr ?? '').toMatch(/EXTENDED observed residue/);
      expect(r.stderr ?? '').not.toMatch(/panicked at/);
    }, 300000);
  }

  (ready ? it : it.skip)('the fixtures really carry an extended residue', () => {
    // ⛔ NON-VACUITY: a fixture "tidied" into canonical residues would make every case above pass
    // while testing nothing — which is precisely how the cmixture gate stayed blind to B1.
    expect(fs.readFileSync(PROT_X, 'utf-8')).toMatch(/^B .*X$/m);
    expect(fs.readFileSync(CODON_X, 'utf-8')).toMatch(/^B .*N$/m);
  });
});
