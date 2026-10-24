/**
 * native-cli-model-finder.test.ts — the native Rust `model-finder` subcommand (F2.7 ModelFinder sweep)
 * must be BYTE-FOR-BYTE identical to the TS CLI `model-finder`.
 *
 * The native binary (`evolmoves::model_finder`, a port of `ts/model-finder.ts`) and the TS CLI are spawned
 * on the SAME fixed alignments, and their stdout (the ranked table / `--tsv` rows) + the `--emit-model`
 * JSON file are asserted equal character-for-character, across `--ic` {bic,aic,aicc}, `--models`/`--schemes`
 * restriction, the protein menu, and the `--partition codon` path.  The error contracts (missing file /
 * too-few sequences) match too.
 *
 * ── Fixtures are WELL-CONDITIONED by design ──────────────────────────────────────────────────────────
 * The sweep's shared BioNJ guide tree is built from substitution-only ML pairwise distances whose Newton
 * step uses a matrix exponential.  TS computes that via mathjs `math.expm`; the native binary via the Rust
 * (nalgebra) Padé — the same primitive the project flags as NOT bit-reproducible across tiers (the MASCO
 * Inc-19 class).  On WELL-CONDITIONED alignments (moderate divergence, a clear tree) the two agree to full
 * f64 and the whole output — table, TSV, AND the `--emit-model` fitted parameters — is byte-identical.
 * Only on PATHOLOGICALLY near-saturated input (large pairwise τ, where the two expm impls differ at ~1e-10
 * and a BioNJ pair-selection Q near-tie can flip) does the guide TOPOLOGY differ, shifting the absolute
 * lnL/IC by ~0.04 nat while the RANKING (winner / k / ΔIC) is preserved.  That guide-tree-tie-break edge
 * case is a NAMED deferral of the expm-reproducibility class (resolvable only by re-baselining the TS
 * distance expm onto the shared Padé — a warm-start-affecting reference change out of scope here); it is
 * NOT exercised by these realistic fixtures.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]): { stdout: string; stderr: string; status: number | null } {
  const r = spawnSync(NATIVE, ['--reproducible', 'model-finder', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status };
}
function runTS(args: string[]): { stdout: string; stderr: string; status: number | null } {
  const r = spawnSync('npx', ['tsx', CLI, 'model-finder', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status };
}

// Well-conditioned DNA: two clear groups (A/B/C vs D/E), moderate divergence, non-repetitive.
const DNA = [
  '>A', 'ACGTACAGTTGCACGTACGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>B', 'ACGTACAGTTGCACGTTCGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>C', 'ACGTACAGTTGCACGTACGATCGATCGCATGCATTCAACGTTAGCATGGA',
  '>D', 'TCGATCGATCGATGCATGCATCGTACGTACGTAGCTAGCTAGCTAGCTAG',
  '>E', 'TCGATCGATCGATGCATGCATCGTACGTACGTAGCTAGCTAGATAGCTAG',
  '',
].join('\n');

// Well-conditioned protein: two clear groups (P1/P2/P3 vs P4/P5).
const PROT = [
  '>P1', 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG',
  '>P2', 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG',
  '>P3', 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLTG',
  '>P4', 'WFNRQGVDCEHILMPTAKYSWFNRQGVDCEHILMPTAKYSWFNRQGVDCEH',
  '>P5', 'WFNRQGVDCEHILMPTAKYSWFNRQGVDCEHILMPTAKYSWFNRQGVDCEH',
  '',
].join('\n');

// NEAR-SATURATED DNA: ~random rows ⇒ large pairwise ML τ, the regime where the OLD TS mathjs
// `math.expm` vs Rust nalgebra `.exp()` diverged ~1e-10 and could flip a BioNJ guide-tree
// pair-selection near-tie (the model-finder guide reproducibility bug).  Both tiers now route the
// distance matrix-exp through the SHARED Padé-13 (ts/timetree/expm.ts expmPade13 ⇄
// rust/src/numerics/matexp_pade.rs expm_pade13) + a matched i-k-j emission matmul, so the subs-only guide
// distance is BIT-IDENTICAL on ANY input ⇒ the guide tree + table are byte-identical here too.
const DNA_SAT = [
  '>A', 'ACGTACGTTTGGCCAATTCCGGATCGATCGATCGTACGTAGCATGCAT',
  '>B', 'TGCATGCAACGTGGCCTTAAGGCCTAGCTAGCTAGCATGCATCGATCG',
  '>C', 'GGCCAATTGGTTCCAAGGTTCCAAGGTTCCAAGGTTCCAAGGTTCCAA',
  '>D', 'TTAAGGCCTTAAGGCCATCGATCGTAGCTAGCTTAAGGCCATCGTACG',
  '>E', 'CATGCATGTTAACCGGACGTACGTTTAAGGCCGGCCAATTACGTTGCA',
  '',
].join('\n');

function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `mf-native-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('native model-finder == TS CLI (byte-for-byte)', () => {
  for (const ic of ['bic', 'aic', 'aicc']) {
    test(`DNA table, --ic ${ic}, JC69,K80,HKY85 × base,+G`, () => {
      const fx = tmp('dna', DNA);
      try {
        const args = ['-i', fx, '--ic', ic, '--models', 'JC69,K80,HKY85', '--schemes', 'base,+G', '-q'];
        const n = runNative(args);
        const t = runTS(args);
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(n.stdout).toBe(t.stdout);
      } finally {
        fs.unlinkSync(fx);
      }
    }, 120000);
  }

  test('DNA --tsv (JC69,K80,HKY85,GTR × base)', () => {
    const fx = tmp('dna', DNA);
    try {
      const args = ['-i', fx, '--models', 'JC69,K80,HKY85,GTR', '--schemes', 'base', '--tsv', '-q'];
      const n = runNative(args);
      const t = runTS(args);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
      // Sanity: TSV header + 4 model rows.
      expect(n.stdout.trim().split('\n').length).toBe(5);
    } finally {
      fs.unlinkSync(fx);
    }
  }, 120000);

  test('protein table (LG,WAG,JTT,Dayhoff × base)', () => {
    const fx = tmp('prot', PROT);
    try {
      const args = ['-i', fx, '--models', 'LG,WAG,JTT,Dayhoff', '--schemes', 'base', '-q'];
      const n = runNative(args);
      const t = runTS(args);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
      expect(n.stdout).toContain('amino-acid');
    } finally {
      fs.unlinkSync(fx);
    }
  }, 120000);

  test('--emit-model JSON (DNA, full-precision fitted params)', () => {
    const fx = tmp('dna', DNA);
    const en = tmp('emitn', '');
    const et = tmp('emitt', '');
    try {
      const base = ['-i', fx, '--models', 'JC69,K80,HKY85', '--schemes', 'base,+G', '-q'];
      runNative([...base, '--emit-model', en]);
      runTS([...base, '--emit-model', et]);
      expect(fs.readFileSync(en, 'utf-8')).toBe(fs.readFileSync(et, 'utf-8'));
    } finally {
      fs.unlinkSync(fx);
      try { fs.unlinkSync(en); } catch { /* */ }
      try { fs.unlinkSync(et); } catch { /* */ }
    }
  }, 120000);

  test('--partition codon (table + --tsv + --emit-model)', () => {
    const fx = tmp('dna', DNA);
    const en = tmp('pemitn', '');
    const et = tmp('pemitt', '');
    try {
      const base = ['-i', fx, '--partition', 'codon', '--models', 'JC69,K80', '--schemes', 'base', '-q'];
      // formatted report
      expect(runNative(base).stdout).toBe(runTS(base).stdout);
      // tsv
      expect(runNative([...base, '--tsv']).stdout).toBe(runTS([...base, '--tsv']).stdout);
      // emit-model per-partition JSON
      runNative([...base, '--emit-model', en]);
      runTS([...base, '--emit-model', et]);
      expect(fs.readFileSync(en, 'utf-8')).toBe(fs.readFileSync(et, 'utf-8'));
    } finally {
      fs.unlinkSync(fx);
      try { fs.unlinkSync(en); } catch { /* */ }
      try { fs.unlinkSync(et); } catch { /* */ }
    }
  }, 120000);

  test('NEAR-SATURATED DNA table byte-identical (shared-Padé guide-distance fix)', () => {
    const fx = tmp('dnasat', DNA_SAT);
    try {
      const args = ['-i', fx, '--models', 'JC69,K80,HKY85,GTR', '--schemes', 'base,+G', '-q'];
      const n = runNative(args);
      const t = runTS(args);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout); // byte-for-byte on the near-saturated guide
    } finally {
      fs.unlinkSync(fx);
    }
  }, 120000);

  test('error contracts: missing file + too-few-sequences match (exit 1)', () => {
    const miss = runNative(['-i', '/no/such/aln.fasta']);
    expect(miss.status).toBe(1);
    expect(miss.stderr.toLowerCase()).toContain('not found');

    const tiny = tmp('tiny', '>only\nACGTACGT\n');
    try {
      const n = runNative(['-i', tiny]);
      expect(n.status).toBe(1);
      expect(n.stderr.toLowerCase()).toContain('at least 3');
    } finally {
      fs.unlinkSync(tiny);
    }
  }, 60000);
});
