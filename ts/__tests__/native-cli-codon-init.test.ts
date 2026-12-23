/**
 * W6.B — `init` on a MULTI-CHAR (codon) alphabet, PORTED 2026-12-22.  Native → TS-CLI, both spawned.
 *
 * ⛔ THIS WAS A DECLARED CAPABILITY NARROWING, not a missing feature: ✔ MEASURED, the reference RUNS
 *    `init -i <codon.fa> -m ecm-rest.json` (exit 0, 12 codon columns from 36 nucleotides) while the
 *    native refused by name.  It was one of the TWO narrowings the old `die()`-only refusal scanner
 *    could not see — both used the `eprintln!; exit(1)` idiom — which is why the Rust register scans
 *    both idioms.
 *
 * ★ The blocker was the warm-start INGEST and nothing else: the aligners index `a = pi.len()`, already
 *   61 and alphabet-agnostic, and the full ECM Q was already loaded.  Only `encode_with_gaps_tolerant`
 *   walked CHARACTERS where the reference's `tolerantInput` walks fixed-width TOKENS.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM = path.join(REPO, 'ts', '__tests__', '__data__', 'ecm-rest.json');
const STK = path.join(REPO, 'ts', '__tests__', '__data__', 'codon-x4.stk');

// 4 taxa × 12 codons (36 nt).  Deliberately NOT aligned-with-gaps: `init` is the warm start.
const FASTA = [
  '>A', 'ATGGCTAAGTTCCATGGTCTGAATCCAGCGTTAACCGGT',
  '>B', 'ATGGCTAAGTTCCATGGTCTGAATCCAGCGTTAACCGGA',
  '>C', 'ATGGCGAAGTTCCATGGTCTGAATCCAGCGTTAACCGGT',
  '>D', 'ATGGCTAAGTTCCATGGTCTGAAGCCAGCGTTAACCGGT',
].join('\n') + '\n';

const have = fs.existsSync(NATIVE);
const d = have ? describe : describe.skip;

d('init on a codon alphabet: native == TS', () => {
  let dir: string; let fa: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'codon-init-'));
    fa = path.join(dir, 'codon.fa');
    fs.writeFileSync(fa, FASTA);
  });

  const run = (bin: 'native' | 'ts', input: string) => bin === 'native'
    ? spawnSync(NATIVE, ['init', '-i', input, '-m', ECM], { encoding: 'utf-8', timeout: 240000, cwd: REPO })
    : spawnSync('npx', ['tsx', CLI, 'init', '-i', input, '-m', ECM], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

  test('a codon FASTA warm start is byte-identical, and the tokenisation is non-vacuous', () => {
    const n = run('native', fa);
    const t = run('ts', fa);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(n.stdout).toBe(t.stdout);

    // ⛔ NON-VACUITY, DERIVED rather than hardcoded: the input is N nucleotides, so a CODON warm start
    //    must report N/3 columns.  Without this the cell would pass on a binary that tokenised by
    //    CHARACTER (N columns) as long as both tiers did the same — and they would not, but a byte
    //    compare alone does not say WHAT was compared.
    //    ⚠ Written as a derivation because my first version asserted a literal 36 against a 39-nt
    //    fixture and failed for a reason that had nothing to do with the port.
    const nt = FASTA.split('\n').find(l => /^[ACGT]/.test(l))!.length;
    expect(nt % 3).toBe(0);
    const rows = n.stdout.split('\n').filter(l => /^[ABCD] /.test(l));
    expect(rows.length).toBe(4);
    for (const r of rows) expect(r.split(/\s+/)[1].length).toBe(nt);
    expect((n.stderr ?? '') + (t.stderr ?? '')).toContain(`${nt / 3} columns`);
  });

  test('a row that is not a whole number of codons is refused by name, not mis-tokenised', () => {
    const ragged = path.join(dir, 'ragged.fa');
    fs.writeFileSync(ragged, FASTA.replace('ATGGCTAAGTTCCATGGTCTGAATCCAGCGTTAACCGGT\n>B', 'ATGGCTAAGTTCCATGGTCTGAATCCAGCGTTAACCGG\n>B'));
    const n = run('native', ragged);
    expect(n.status).not.toBe(0);
    expect(n.stderr ?? '').toMatch(/whole number of 3-character tokens|not aligned|unequal/i);
  });

  test('calibrate-weights on a codon model is still refused — for the MEASURED reason', () => {
    // ⛔ The ingest is ported, so the old "codon alphabet is deferred" reason is retired.  What remains
    //    is the STANDALONE fixed-codon-Q chain, which `mcmc -m <codon.json>` refuses by its own guard:
    //    ✔ lifting this gave topology trace-ESS 6.9 against the reference's 9.4, while a PROTEIN control
    //    agreed on every statistic.  The message must name that, not the ingest.
    const r = spawnSync(NATIVE, ['calibrate-weights', '-m', ECM, '--input', STK, '--iterations', '20', '--grid', '1'],
      { encoding: 'utf-8', timeout: 240000, cwd: REPO });
    expect(r.status).toBe(1);
    expect(r.stderr ?? '').toContain('fixed-codon-Q chain');
    expect(r.stderr ?? '').toContain('byte-identical');
    expect(r.stderr ?? '').not.toContain('DEFERRED-BY-NAME');
  });
});
