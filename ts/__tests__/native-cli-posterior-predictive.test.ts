/**
 * §I7 posterior-predictive — the native `evolmoves posterior-predictive` subcommand reproduces the TS
 * CLI BYTE-FOR-BYTE.  pp draws K samples from a posterior trace, simulates a fresh dataset from each via
 * `SimulateHistory` (seeded MT19937, drawn per-branch in the sample's `#=GF NH` Newick-parse order — the
 * #12-class reproducibility seam), computes 7 summary statistics on the observed data + every simulated
 * history, and reports two-sided Bayesian p-values + posterior median + 95% CI.  Because every draw crosses
 * the same bit-identical simulator (`engine-simulator-parity`) and loadModel (`native-cli-loadmodel`), this
 * is the DIRECT native-vs-TS-CLI gate: spawn BOTH the native binary and the TS CLI (npx tsx) on the SAME
 * observed + posterior + dense-model files and diff the TSV (stdout, and the `-o` prefix `.tsv` + `.html`).
 * Covers seed / -K / --max-leaf-length variants + the missing-file / empty-trace error contract.  Skips if
 * the native binary isn't built.
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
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

(ready ? describe : describe.skip)(`§I7 native posterior-predictive == TS CLI (${ready ? 'bin ok' : 'NO BIN'})`, () => {
  const dir = mkdtempSync(join(tmpdir(), 'evm-pp-'));

  // JC69-like DNA dense model (off-diag 1/3 ⇒ unit-rate, #163 is a no-op) + explicit TKF92 indel rates.
  const model = join(dir, 'model.json');
  writeFileSync(model, JSON.stringify({
    alphabet: 'ACGT',
    subrate: {
      A: { C: 1 / 3, G: 1 / 3, T: 1 / 3 },
      C: { A: 1 / 3, G: 1 / 3, T: 1 / 3 },
      G: { A: 1 / 3, C: 1 / 3, T: 1 / 3 },
      T: { A: 1 / 3, C: 1 / 3, G: 1 / 3 },
    },
    rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
    insrate: 0.05, delrate: 0.06, insextprob: 0.4,
  }));

  // Observed (truth) history — a 4-taxon DNA gapped MSA with a #=GF NH tree.
  const observed = join(dir, 'observed.sto');
  writeFileSync(observed,
    '# STOCKHOLM 1.0\n' +
    '#=GF NH ((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.25)R;\n' +
    'A ACGTACGT\nB ACG-ACGT\nC AC-TACGT\nD ACGTAC-T\n//\n');

  // Posterior trace — 3 records, varying topology + branch lengths + row order (exercises the per-sample
  // Newick-parse branch order that drives the simulate rng).
  const posterior = join(dir, 'posterior.sto');
  writeFileSync(posterior,
    '# STOCKHOLM 1.0\n#=GF NH ((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.25)R;\nA ACGTACGT\nB ACG-ACGT\nC AC-TACGT\nD ACGTAC-T\n//\n' +
    '# STOCKHOLM 1.0\n#=GF NH ((A:0.35,C:0.45)P:0.22,(B:0.5,D:0.55)Q:0.2)R;\nA ACGTACGT\nC AC-TACGT\nB ACG-ACGT\nD ACGTAC-T\n//\n' +
    '# STOCKHOLM 1.0\n#=GF NH ((A:0.3,D:0.4)P:0.25,(B:0.5,C:0.6)Q:0.2)R;\nA ACGTACGT\nD ACGTAC-T\nB ACG-ACGT\nC AC-TACGT\n//\n');

  const BASE = ['posterior-predictive', '--observed', observed, '--posterior', posterior, '-m', model, '-q'];
  const CASES: { name: string; args: string[] }[] = [
    { name: 'seed 42 all samples', args: [...BASE, '-s', '42'] },
    { name: 'seed 7 all samples', args: [...BASE, '-s', '7'] },
    { name: 'seed 42 -K 2', args: [...BASE, '-s', '42', '-K', '2'] },
    { name: 'seed 123 --max-leaf-length 200', args: [...BASE, '-s', '123', '--max-leaf-length', '200'] },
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

  test('--output: native .tsv + .html == TS .tsv + .html byte-for-byte', () => {
    const natOut = join(dir, 'nat_out');
    const tsOut = join(dir, 'ts_out');
    const n = runNative(['posterior-predictive', '--observed', observed, '--posterior', posterior, '-m', model, '-s', '42', '-o', natOut, '-q']);
    const t = runTS(['posterior-predictive', '--observed', observed, '--posterior', posterior, '-m', model, '-s', '42', '-o', tsOut, '-q']);
    expect(t.status).toBe(0);
    expect(n.status).toBe(0);
    expect(readFileSync(`${natOut}.tsv`, 'utf8')).toBe(readFileSync(`${tsOut}.tsv`, 'utf8'));
    expect(readFileSync(`${natOut}.html`, 'utf8')).toBe(readFileSync(`${tsOut}.html`, 'utf8'));
  }, 60000);

  // Error contract: same stderr + nonzero exit.
  const missing = join(dir, 'does-not-exist.sto');
  const emptyTrace = join(dir, 'empty-trace.sto');
  writeFileSync(emptyTrace, '//\n//\n'); // only record-terminators ⇒ 0 non-empty records
  const ERR: { name: string; args: string[]; matchStderr: boolean }[] = [
    { name: 'missing observed file', args: ['posterior-predictive', '--observed', missing, '--posterior', posterior, '-m', model], matchStderr: true },
    { name: 'missing posterior file', args: ['posterior-predictive', '--observed', observed, '--posterior', missing, '-m', model], matchStderr: true },
    { name: 'missing model file', args: ['posterior-predictive', '--observed', observed, '--posterior', posterior, '-m', missing], matchStderr: true },
    { name: 'empty posterior trace', args: ['posterior-predictive', '--observed', observed, '--posterior', emptyTrace, '-m', model, '-q'], matchStderr: true },
  ];
  for (const c of ERR) {
    test(`error: ${c.name} — same stderr + nonzero exit`, () => {
      const n = runNative(c.args);
      const t = runTS(c.args);
      expect(t.status).not.toBe(0);
      expect(n.status).not.toBe(0);
      if (c.matchStderr) expect(n.stderr).toBe(t.stderr);
    }, 60000);
  }
});
