/**
 * native `calibrate-weights` == TS CLI, byte-for-byte.  Tunes the cross-class TOPOLOGY move-weight
 * C_topology by topology trace-ESS over a grid of pilot chains (DEFAULT_PILOT_MOVE_WEIGHTS +
 * classWeights.topology=g, reproduced as the plain product w_i = m_i·C_class), scored via the ported
 * trace_diag topology-ESS + frozen guard; fixtures from a reference alignment (BioNJ warm-start) and/or a
 * forward model simulation (random tree → simulate_history → BioNJ).  The pilot chain itself is
 * bit-identical to TS runMCMC (the §I1 runner + the move-weight wiring landed in 610f23fb), so the grid
 * objective + the ranked table + the --emit-weights JSON are byte-for-byte identical.
 *
 * Gate uses a TINY grid + short iters + 1 rep (pilot chains are slow): --grid 1,2 --iterations 200
 * --reps 1, for a reference MSA (`--input`) AND a small simulated fixture (`--simulate`), + the
 * no-fixtures error contract.  PRIMARY assertion = native stdout + emit-weights JSON == TS CLI.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]) {
  return spawnSync(NATIVE, ['--reproducible', 'calibrate-weights', ...args], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
}
function runTS(args: string[]) {
  return spawnSync('npx', ['tsx', CLI, 'calibrate-weights', ...args], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
}

// JC69-like DNA dense model (unit-rate ⇒ no #163 rescale), explicit indel rates so both tiers read the
// same λ/μ/r.  The SAME JSON feeds TS loadModel + the native load_model_dense_json.
const A = ['A', 'C', 'G', 'T'];
const subrate: Record<string, Record<string, number>> = {};
for (const i of A) { subrate[i] = {}; for (const j of A) if (i !== j) subrate[i][j] = 1 / 3; }
const MODEL = JSON.stringify({
  alphabet: 'ACGT', subrate, rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
  insrate: 0.05, delrate: 0.06, insextprob: 0.4,
});

// A moderately divergent aligned DNA reference (two groups), ≥3 seqs, with a gap column.
const DNA_MSA = [
  '>A', 'ACGTACAGTTGC-CGTACGATCGATCGCATGCAT',
  '>B', 'ACGTACAGTTGC-CGTTCGATCGATCGCATGCAT',
  '>C', 'ACGTACAGTTGCACGTACGATCGATCGCATTCAT',
  '>D', 'TCGATCGATCGATGCATGCATCGTACGTACGTAG',
  '>E', 'TCGATCGATCGATGCATGCATCGTACGTACGTAC',
  '',
].join('\n');

function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `cw-native-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('native calibrate-weights == TS CLI (byte-for-byte)', () => {
  test('reference-alignment fixture: ranked table byte-identical', () => {
    const mf = tmp('model', MODEL);
    const al = tmp('msa', DNA_MSA);
    try {
      const args = ['-m', mf, '--input', al, '--grid', '1,2', '--iterations', '200', '--reps', '1', '-q'];
      const n = runNative(args);
      const t = runTS(args);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
      expect(n.stdout).toContain('C_topology');
      expect(n.stdout).toContain('Best: C_topology');
    } finally {
      fs.unlinkSync(mf); fs.unlinkSync(al);
    }
  }, 180000);

  test('reference fixture + --emit-weights JSON byte-identical', () => {
    const mf = tmp('model', MODEL);
    const al = tmp('msa', DNA_MSA);
    const en = tmp('emitn', '');
    const et = tmp('emitt', '');
    try {
      const base = ['-m', mf, '--input', al, '--grid', '1,2', '--iterations', '200', '--reps', '1', '-q'];
      const n = runNative([...base, '--emit-weights', en]);
      const t = runTS([...base, '--emit-weights', et]);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
      expect(fs.readFileSync(en, 'utf-8')).toBe(fs.readFileSync(et, 'utf-8'));
    } finally {
      fs.unlinkSync(mf); fs.unlinkSync(al);
      try { fs.unlinkSync(en); } catch { /* */ }
      try { fs.unlinkSync(et); } catch { /* */ }
    }
  }, 180000);

  test('--simulate fixture: ranked table byte-identical (RNG-order parity)', () => {
    const mf = tmp('model', MODEL);
    try {
      const args = ['-m', mf, '--simulate', '--sim-leaves', '4', '--sim-fixtures', '1',
        '--grid', '1,2', '--iterations', '200', '--reps', '1', '-q'];
      const n = runNative(args);
      const t = runTS(args);
      expect(n.status).toBe(0);
      expect(n.stdout).toBe(t.stdout);
    } finally {
      fs.unlinkSync(mf);
    }
  }, 180000);

  test('error contract: no fixtures (exit 1)', () => {
    const mf = tmp('model', MODEL);
    try {
      const n = runNative(['-m', mf, '--grid', '1,2', '--iterations', '200', '-q']);
      expect(n.status).toBe(1);
      expect(n.stderr.toLowerCase()).toContain('no fixtures');
    } finally {
      fs.unlinkSync(mf);
    }
  }, 60000);
});
