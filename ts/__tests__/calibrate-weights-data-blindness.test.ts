/**
 * ⛔⛔ **`calibrate-weights`' topology statistics depend ONLY on the taxon count — on BOTH tiers.**
 * GitHub #79, port-debt I-42, measured 2026-12-29.
 *
 * The alignment content, the sequence length, the input tree and the alphabet are all ignored: four
 * unrelated 6-taxon inputs — including a 6×300 alignment built as three near-identical clades, where the
 * likelihood must overwhelmingly prefer one topology — return the identical `topoESS / esjd / accept% /
 * frozen%` row.  The subcommand's purpose is to calibrate the topology weight *for the user's data*.
 *
 * ★ **THIS IS A PIN ON A DEFECT, NOT A PARITY CELL.**  It asserts the CURRENT behaviour so that fixing #79
 * turns it RED deliberately — the `golden`-tier declared-narrowing discipline, applied to a shared defect.
 * ⛔ It must NOT be "fixed" by loosening: when #79 lands, DELETE the blindness assertions and replace them
 * with the opposite (different data ⇒ different statistics).
 *
 * ⛔ **WHY NO EXISTING GATE CAUGHT THIS.**  Every cross-tier gate here is DIFFERENTIAL and both tiers agree
 * exactly, so a differential comparison is blind to it by construction.  This suite is deliberately an
 * ABSOLUTE check — it asks what the number MEANS, not whether two tiers agree on it.
 *
 * ⚠ The STRONG-SIGNAL fixture is load-bearing and is the only reason this is a finding rather than a
 * reading: without it, "weak data, so everything accepts" is the obvious counter-explanation.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');
const LG = path.join(DATA, 'lg.json');
/** 6 taxa × 300 residues, three near-identical clades: the likelihood MUST prefer one topology. */
const STRONG = path.join(DATA, 'strong-clades6.stk');
/** 6 taxa × 12 codons (36 nt), stop-free — a NUCLEOTIDE file, i.e. a different alphabet entirely. */
const CODON6 = path.join(DATA, 'codon6.stk');
const ready = [CLI, LG, STRONG, CODON6].every((f) => fs.existsSync(f));

/** The reference's one-line grid row, as four numbers. */
function stats(input: string, extra: string[]): string | null {
  const r = spawnSync('npx', ['tsx', CLI, 'calibrate-weights', '--input', input, ...extra,
    '--grid', '1', '--iterations', '60', '--seed', '1'],
    { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  if (r.status !== 0) return null;
  const m = /topoESS=([\d.]+)\s+\(esjd=([\d.]+)\s+accept=([\d.]+)%\s+frozen=(\d+)%\)/.exec(r.stderr ?? '');
  return m ? `${m[1]}/${m[2]}/${m[3]}/${m[4]}` : null;
}

(ready ? describe : describe.skip)('calibrate-weights is blind to its input data (GitHub #79)', () => {
  jest.setTimeout(900_000);

  test('a STRONG-SIGNAL 6x300 alignment scores identically to a 6-taxon NUCLEOTIDE file', () => {
    const strong = stats(STRONG, ['-m', LG]);
    const codon = stats(CODON6, ['-m', LG]);
    expect(strong).not.toBeNull();
    expect(codon).not.toBeNull();
    // ⛔ PINNING A DEFECT: these two inputs share nothing but their taxon count.  When #79 is fixed this
    //    assertion FAILS, which is the point — replace it with `not.toBe` then, do not loosen it.
    expect(codon).toBe(strong);
  });

  test('the row is the one measured on 2026-12-29 for n=6, so a change in EITHER direction is visible', () => {
    // ⚠ A pure equality-between-inputs check would still pass if both inputs started producing some NEW
    //    shared value.  Pinning the VALUE is what makes "the defect changed" distinguishable from
    //    "the defect persists".
    expect(stats(STRONG, ['-m', LG])).toBe('4.1/1.076/48.1/0');
  });

  test('a mismatched PROTEIN model on a nucleotide file scores the same as the right model', () => {
    // The I-33 probe that started this, now on a 105-topology space rather than a 3-topology one.
    const right = stats(CODON6, ['-m', path.join(DATA, 'ecm-rest.json')]);
    const wrong = stats(CODON6, ['-m', LG]);
    const none = stats(CODON6, ['--alphabet', 'codon']);
    expect(right).not.toBeNull();
    expect([wrong, none]).toEqual([right, right]);
  });

  test('CONTROL: the ordinary chain on the SAME fixture IS data-sensitive, so the defect is in the pilot', () => {
    // ⛔ Without this the suite would be consistent with "the engine ignores data", which is false and
    //    would send the next reader to the wrong half of the codebase.
    const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
    if (!fs.existsSync(NATIVE)) return;
    const out = path.join(REPO, 'rust', 'target', 'tmp-i42.sto');
    const trace = `${out}.tsv`;
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '--input', STRONG, '-m', LG, '--seed', '1',
      '--iterations', '60', '-o', out, '--trace', trace, '--thinning', '1'],
      { encoding: 'utf8', timeout: 900_000, cwd: REPO });
    expect(r.status).toBe(0);
    const logls = new Set(fs.readFileSync(trace, 'utf8').trim().split('\n').slice(1).map((l) => l.split('\t')[1]));
    expect(logls.size).toBeGreaterThan(5);     // the chain MOVES on this data
    try { fs.rmSync(out); fs.rmSync(trace); } catch { /* best effort */ }
  });
});
