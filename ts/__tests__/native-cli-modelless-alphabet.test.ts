/**
 * A3: the native `mcmc --alphabet <spec>` MODELLESS path (no `-m` file) must byte-match `tsx
 * ts/cli/evolmoves.ts mcmc --alphabet <spec>` — the TS `buildModellessParams` path.  Both auto-pick the
 * proposal matrix by alphabet kind — the FULL TS `autoPickProposalModel` classification: dna/rna →
 * HKY85(κ=2, uniform π), protein → LG08 (for ANY 20 single-char tokens, PAML-ordered or not — TS's
 * `empiricalProteinModel.buildProposalQ` ignores `ctx.alphabet`, so a custom set is scored POSITIONALLY
 * against LG), codon → GY94 M0(ω=0.4, κ=2, uniform π over the 61 sense codons), custom 'other' → GTR
 * warm-init (= F81/Poisson: uniform exchangeabilities + the supplied π, unit-rate normalised) — with the
 * modelless TKF92 indel defaults {0.01, 0.011, 0.5}, through the full A1 default config (suppressDegree2 +
 * classWeights{topology:3} + reattach-attach likelihood 0.1).  The native `-m` default (jc69, a built-in
 * NAME) is overridden by `--alphabet` (TS precedence: a `-m` FILE wins; otherwise `--alphabet` wins over a
 * `-m` NAME).  Skips cleanly if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

const runNative = (args: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
const runTS = (args: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });

// A rooted-binary (degree-2-root) tree so the modelless path also exercises suppressDegree2.
const DNA_NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const DNA_ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');
const PROT_NWK = '((A:0.8,B:1.0):0.7,(C:0.6,D:0.9):0.5);';
const PROT_ROWS = ['A ACDEFGHIKL', 'B ADDEFGAIKL', 'C ACDEWGHIKM', 'D ACNEFGHIKL'].join('\n');
// A custom 'other'-kind alphabet: 5 single-char tokens ⇒ neither 4 (dna/rna) nor 20 (protein) ⇒ 'other'
// ⇒ TS autoPick = the GTR warm-init (F81/Poisson Q at uniform π).
const OTHER_ROWS = ['A ACGTXACGTX', 'B ACGTXACGTT', 'C AGGTXACGTX', 'D ACGTXACCTX'].join('\n');
// Codon: ungapped nucleotide rows, width-3 tokenized, NO stop codons (the alphabet is the 61 SENSE codons).
const CODON_ROWS = ['A ATGGCCAAATTT', 'B ATGGCCAAGTTT', 'C ATGGCTAAATTC', 'D ATGGCCAACTTT'].join('\n');

const CASES: Array<{ name: string; alphabet: string; newick: string; rows: string; note: string }> = [
  { name: 'dna preset → HKY85(κ=2,uniform)', alphabet: 'dna', newick: DNA_NWK, rows: DNA_ROWS, note: 'auto-pick HKY85' },
  { name: 'custom ACGT → dna kind → HKY85', alphabet: 'ACGT', newick: DNA_NWK, rows: DNA_ROWS, note: 'custom spec, dna kind' },
  { name: 'protein preset → LG08', alphabet: 'protein', newick: PROT_NWK, rows: PROT_ROWS, note: 'auto-pick LG08' },
  // A3 (this batch): the three formerly-refused modelless kinds.
  { name: 'custom non-PAML 20-char → protein kind → LG08', alphabet: 'ACDEFGHIKLMNPQRSTVWY', newick: PROT_NWK, rows: PROT_ROWS, note: 'LENGTH-only protein classification; Q is LG, positionally' },
  { name: "custom 5-char 'other' → GTR warm-init (F81/Poisson)", alphabet: 'ACGTX', newick: DNA_NWK, rows: OTHER_ROWS, note: "autoPick('other') = gtr" },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`A3 native mcmc --alphabet == TS CLI (modelless) [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-a3-')); });

  for (const c of CASES) {
    test(`--alphabet ${c.alphabet}: native -o == tsx -o byte-for-byte (${c.note})`, () => {
      const tag = c.name.replace(/\W+/g, '_');
      const stoIn = path.join(dir, `in-${tag}.sto`);
      fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${c.newick}\n${c.rows}\n//\n`);
      const nOut = path.join(dir, `n-${tag}.sto`);
      const tOut = path.join(dir, `t-${tag}.sto`);
      // NO -m (modelless): native -m defaults to jc69 (a NAME), which --alphabet overrides.
      const common = (o: string) => ['--input', stoIn, '--alphabet', c.alphabet, '--iterations', '20', '--seed', '42', '-o', o];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nBytes = fs.readFileSync(nOut, 'utf-8');
      const tBytes = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[a3 ${c.alphabet}] native==ts: ${nBytes === tBytes}`);
      expect(nBytes).toBe(tBytes);
      expect(nBytes).toContain('# STOCKHOLM 1.0');
    });
  }

  // A3: `--alphabet codon` modelless now RUNS (was refused): resolveAlphabet('codon') → the 61 sense
  // codons, autoPick('codon') → GY94 M0 at ω=0.4/κ=2/uniform π — a real FIXED codon Q, so the
  // "a codon model requires a codon substitution factor" guard (which is about a `-m <codon.json>` FILE)
  // does not apply.  FULL DEFAULT move set (realigning moves included), 80 iterations.  The rows are
  // UNGAPPED + stop-codon-free: a gapped codon fixture trips the pre-existing shared realign-kernel bug
  // ([[codon-alignment-rewind-bug]]) on BOTH tiers, which is unrelated to this path.
  test('--alphabet codon (modelless GY94 M0): native -o == tsx -o byte-for-byte', () => {
    const stoIn = path.join(dir, 'in-codon.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${CODON_ROWS}\n//\n`);
    const nOut = path.join(dir, 'n-codon.sto'); const tOut = path.join(dir, 't-codon.sto');
    const common = (o: string) => ['--input', stoIn, '--alphabet', 'codon', '--iterations', '80', '--seed', '42', '-o', o];
    const n = runNative(common(nOut)); const t = runTS(common(tOut));
    if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[a3 codon native]', n.stderr); }
    if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[a3 codon TS]', t.stderr); }
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nBytes = fs.readFileSync(nOut, 'utf-8'); const tBytes = fs.readFileSync(tOut, 'utf-8');
    // eslint-disable-next-line no-console
    console.log(`[a3 codon] native==ts: ${nBytes === tBytes}`);
    expect(nBytes).toBe(tBytes);
  });
});
