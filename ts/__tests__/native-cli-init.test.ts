/**
 * `init` warm-start pipeline — native binary == TS CLI byte-for-byte.
 *
 * Spawns BOTH the native `evolmoves init` and `npx tsx ts/cli/evolmoves.ts init` on the SAME
 * input FASTA + dense DNA model (fixed --seed) and asserts the output Stockholm (`-o` file) is
 * byte-for-byte equal, for:
 *   - the `fsa` aligner (pair_posteriors → sequence_annealing),
 *   - the `viterbi-sl` aligner (Viterbi @ t_ML + single-linkage; the DEFAULT),
 *   - a PRE-ALIGNED input (skip-annealing path),
 *   - a `--newick`-supplied tree (skip BioNJ),
 *   - the missing-file error contract.
 *
 * The pipeline's only RNG is `select_pairs`; with ≤16 seqs + `auto` strategy it takes
 * `select_pairs_full` (no RNG), so the result is deterministic.  Sequences are WELL-CONDITIONED
 * (moderate divergence) so the pre-existing ≤1-ULP joint-distance residual (see
 * fsa-distance-expm-shared-pade) can't flip a BioNJ near-tie — robust whether the TS CLI runs the
 * wasm FSA backend (= the same Rust kernels the native binary calls) or the pure-TS reference.
 *
 * DEFERRED-BY-NAME (native init): `profile-nj` aligner; codon/multi-char-alphabet init; the
 * IUPAC-collapse tolerant decode; the mixture `getRepresentativeDense` model path.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync(NATIVE, ['--reproducible', 'init', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function runTS(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync('npx', ['tsx', CLI, 'init', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}

// Dense DNA model (ts/submat loadModel format): full off-diagonal subrate + rootprob + indel.
// A ts/tv-biased GTR-ish Q so the warm-start distances are non-trivial.
const A = ['A', 'C', 'G', 'T'];
function dnaSubrate(): Record<string, Record<string, number>> {
  const off: Record<string, number> = { AC: 0.6, AG: 1.8, AT: 0.5, CA: 0.6, CG: 0.7, CT: 1.9, GA: 1.8, GC: 0.7, GT: 0.6, TA: 0.5, TC: 1.9, TG: 0.6 };
  const m: Record<string, Record<string, number>> = {};
  for (const i of A) { m[i] = {}; for (const j of A) if (i !== j) m[i][j] = off[`${i}${j}`]; }
  return m;
}
const MODEL = {
  alphabet: 'ACGT',
  subrate: dnaSubrate(),
  rootprob: { A: 0.3, C: 0.2, G: 0.25, T: 0.25 },
  insrate: 0.03, delrate: 0.035, insextprob: 0.5,
};

// Well-conditioned UNALIGNED DNA (moderate divergence, two clear groups).
const FASTA_UNALIGNED = [
  '>A', 'ACGTACAGTTGCACGTACGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>B', 'ACGTACAGTTGCACGTTCGATCGATCGCATGCATGCAACGTAGCATCGA',
  '>C', 'ACGTACAGTTGCACGTACGATCGATCCATGCATTCAACGTTAGCATGGA',
  '>D', 'ACGTACAGTAGCACGTACGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '',
].join('\n');

// Pre-aligned (equal length + gaps).
const FASTA_ALIGNED = [
  '>A', 'ACGTACAGTTGCACGT-CGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>B', 'ACGTACAGTTGCACGTTCGATCGATCGCATGCATGCAACGT-AGCATCGA',
  '>C', 'ACGTACAGTTGCACGT-CGATCGATCCATGCATTCAACGTTAGCATGGA-',
  '>D', 'ACGTACAGTAGCACGT-CGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '',
].join('\n');

// A 4-leaf Newick (names match the FASTA) for the --newick path.
const NEWICK = '((A:0.1,B:0.12)P:0.05,(C:0.15,D:0.11)Q:0.06)R;\n';

function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `init-native-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('native init == TS CLI (byte-for-byte)', () => {
  for (const aligner of ['viterbi-sl', 'fsa', 'profile-nj']) {
    test(`unaligned DNA, --aligner ${aligner}, byte-identical Stockholm`, () => {
      const model = tmp('model', JSON.stringify(MODEL));
      const fasta = tmp('unaligned', FASTA_UNALIGNED);
      const on = tmp('on', '');
      const ot = tmp('ot', '');
      try {
        const args = (o: string) => ['-i', fasta, '-m', model, '--aligner', aligner, '-s', '42', '-o', o, '-q'];
        const n = runNative(args(on));
        const t = runTS(args(ot));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
      } finally {
        [model, fasta, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
      }
    }, 120000);
  }

  test('pre-aligned input (skip annealing) byte-identical', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    const fasta = tmp('aligned', FASTA_ALIGNED);
    const on = tmp('on', '');
    const ot = tmp('ot', '');
    try {
      const args = (o: string) => ['-i', fasta, '-m', model, '-s', '42', '-o', o, '-q'];
      const n = runNative(args(on));
      const t = runTS(args(ot));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
    } finally {
      [model, fasta, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
    }
  }, 120000);

  test('--newick supplied tree (skip BioNJ) byte-identical', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    const fasta = tmp('unaligned', FASTA_UNALIGNED);
    const nwk = tmp('nwk', NEWICK);
    const on = tmp('on', '');
    const ot = tmp('ot', '');
    try {
      const args = (o: string) => ['-i', fasta, '-m', model, '--newick', nwk, '--aligner', 'viterbi-sl', '-s', '42', '-o', o, '-q'];
      const n = runNative(args(on));
      const t = runTS(args(ot));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
    } finally {
      [model, fasta, nwk, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
    }
  }, 120000);

  test('error contract: missing input FASTA (exit 1)', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    try {
      const n = runNative(['-i', '/no/such/input.fasta', '-m', model]);
      expect(n.status).toBe(1);
      expect(String(n.stderr).toLowerCase()).toContain('not found');
    } finally {
      try { fs.unlinkSync(model); } catch { /* */ }
    }
  }, 60000);
});
