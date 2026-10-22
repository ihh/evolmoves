/**
 * §I7 score-msa — the native `evolmoves score-msa` subcommand reproduces the TS CLI BYTE-FOR-BYTE.
 *
 * score-msa is a pure function of its two input files (no engine run, no RNG), so this is the DIRECT
 * native-vs-TS-CLI parity gate: spawn BOTH the native binary and the TS CLI (npx tsx) on the SAME
 * test+reference alignments and diff stdout (and, for the error cases, stderr + exit code). Covers the
 * --tsv and human-readable forms on perfect / partial / core-blocks / mismatched-taxa cases, and the
 * missing-file / empty-parse / no-common-taxa / residue-count-mismatch error contract. Skips if the
 * native binary isn't built.
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const TS_CLI = resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ready = existsSync(BIN);

function runNative(args: string[]): { stdout: string; stderr: string; status: number } {
  const r = spawnSync(BIN, ['--reproducible', ...args], { encoding: 'utf8' });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status ?? -1 };
}
function runTS(args: string[]): { stdout: string; stderr: string; status: number } {
  const r = spawnSync('npx', ['tsx', TS_CLI, ...args], { encoding: 'utf8' });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status ?? -1 };
}

(ready ? describe : describe.skip)(`§I7 native score-msa == TS CLI (${ready ? 'bin ok' : 'NO BIN'})`, () => {
  const dir = mkdtempSync(join(tmpdir(), 'evm-scoremsa-'));
  // DNA: a reference + a test with a couple of mis-placed gaps (partial recovery).
  const refDna = join(dir, 'ref.fa');
  const testDna = join(dir, 'test.fa');
  writeFileSync(refDna, '>A\nACGTACGT\n>B\nACTGACGT\n>C\nACGTGACT\n>D\nACGTACGT\n');
  writeFileSync(testDna, '>A\nACGT-ACGT\n>B\nAC-TGACGT\n>C\nACGTGAC-T\n>D\nACGTAC-GT\n');
  // Perfect: test == reference (SPS/precision/TCS all 1).
  const perfect = join(dir, 'perfect.fa');
  writeFileSync(perfect, '>A\nACGTACGT\n>B\nACTGACGT\n>C\nACGTGACT\n>D\nACGTACGT\n');
  // Core-blocks reference (mixed case: lower-case = non-core, excluded under --core-blocks).
  const refCore = join(dir, 'refcore.fa');
  writeFileSync(refCore, '>A\nACgtACGT\n>B\nACtgACGT\n>C\nACgtGACT\n>D\nACgtACGT\n');
  // Mismatched taxa: test has an extra taxon E, reference has an extra taxon F (both ignored).
  const testExtra = join(dir, 'test_extra.fa');
  const refExtra = join(dir, 'ref_extra.fa');
  writeFileSync(testExtra, '>A\nACGT-ACGT\n>B\nAC-TGACGT\n>E\nACGTACGTA\n');
  writeFileSync(refExtra, '>A\nACGTACGT\n>B\nACTGACGT\n>F\nACGTACGT\n');
  // Protein (gapped), partial.
  const refPro = join(dir, 'ref_pro.sto');
  const testPro = join(dir, 'test_pro.sto');
  writeFileSync(refPro, 'A ARNDCQEG\nB ARNDCQEG\nC ARNDCQEG\n');
  writeFileSync(testPro, 'A ARND-CQEG\nB AR-NDCQEG\nC ARNDCQ-EG\n');

  const CASES: { name: string; args: string[] }[] = [
    { name: 'perfect human', args: ['score-msa', '--test', perfect, '--reference', refDna] },
    { name: 'perfect tsv', args: ['score-msa', '--test', perfect, '--reference', refDna, '--tsv'] },
    { name: 'partial human', args: ['score-msa', '--test', testDna, '--reference', refDna] },
    { name: 'partial tsv', args: ['score-msa', '--test', testDna, '--reference', refDna, '--tsv'] },
    { name: 'core-blocks human', args: ['score-msa', '--test', testDna, '--reference', refCore, '--core-blocks'] },
    { name: 'core-blocks tsv', args: ['score-msa', '--test', testDna, '--reference', refCore, '--core-blocks', '--tsv'] },
    { name: 'mismatched-taxa human', args: ['score-msa', '--test', testExtra, '--reference', refExtra] },
    { name: 'mismatched-taxa quiet human', args: ['score-msa', '--test', testExtra, '--reference', refExtra, '--quiet'] },
    { name: 'protein partial human', args: ['score-msa', '--test', testPro, '--reference', refPro] },
    { name: 'protein partial tsv', args: ['score-msa', '--test', testPro, '--reference', refPro, '--tsv'] },
  ];
  for (const c of CASES) {
    test(`${c.name}: native stdout == TS stdout byte-for-byte`, () => {
      const n = runNative(c.args);
      const t = runTS(c.args);
      expect(t.status).toBe(0);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
    }, 60000);
  }

  // Error contract: same stderr + exit 1.
  const missing = join(dir, 'does-not-exist.fa');
  const empty = join(dir, 'empty.fa');
  writeFileSync(empty, '# just a comment\n\n');
  // residue-count mismatch (A has 8 residues in ref, 7 in test).
  const testBadLen = join(dir, 'badlen.fa');
  writeFileSync(testBadLen, '>A\nACGTACG\n>B\nACTGACGT\n>C\nACGTGACT\n>D\nACGTACGT\n');
  // no common taxa.
  const refNoCommon = join(dir, 'ref_nc.fa');
  writeFileSync(refNoCommon, '>X\nACGTACGT\n>Y\nACTGACGT\n');
  const ERR: { name: string; args: string[] }[] = [
    { name: 'missing test file', args: ['score-msa', '--test', missing, '--reference', refDna] },
    { name: 'missing reference file', args: ['score-msa', '--test', refDna, '--reference', missing] },
    { name: 'empty test parse', args: ['score-msa', '--test', empty, '--reference', refDna] },
    { name: 'residue-count mismatch', args: ['score-msa', '--test', testBadLen, '--reference', refDna] },
    { name: 'no common taxa', args: ['score-msa', '--test', testDna, '--reference', refNoCommon] },
  ];
  for (const c of ERR) {
    test(`error: ${c.name} — same stderr + exit 1`, () => {
      const n = runNative(c.args);
      const t = runTS(c.args);
      expect(t.status).not.toBe(0);
      expect(n.status).not.toBe(0);
      expect(n.stderr).toBe(t.stderr);
    }, 60000);
  }
});
