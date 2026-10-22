/**
 * B6 (Ian 2026-10-17): a MULTIFURCATING input tree (any node of degree > 3) must be REJECTED CLEANLY
 * by BOTH tiers — exit 1 + a one-line message, no Node.js stack trace (TS) and no Rust panic (native) —
 * instead of the old behaviour where TS silently ran the chain and CORRUPTED the tree (dropping leaves)
 * while the native binary panicked (`Option::unwrap()` on None in the reattachMtm K-trial).
 *
 * The reject is at the shared parse point (`parseTreeAndMSA` / `io::parse_tree_and_msa`), so it catches
 * every consumer; degree-2 suppression (Mode-1 un-rooting) only REMOVES degree-2 nodes, never raising a
 * node above degree 3, so checking degree>3 at parse is equivalent and mode-independent.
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
  return spawnSync(NATIVE, ['--reproducible', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function runTS(args: string[]) {
  return spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `mf-b6-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

// A degree-5 internal node X (children A,B,C,D + parent R) — genuinely multifurcating.
const MULTIFURC = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.1,B:0.1,C:0.1,D:0.1)X:0.1,E:0.2,F:0.2)R;',
  'A ACGTACGT', 'B ACGTTCGT', 'C ACGAACGT', 'D TCGTACGT', 'E ACGTACGA', 'F ACGTACGC', '//', '',
].join('\n');
// A valid rooted binary tree over the same 6 taxa (every internal node degree 3, root degree 2).
const BINARY = [
  '# STOCKHOLM 1.0',
  '#=GF NH (((A:0.1,B:0.1)X:0.1,(C:0.1,D:0.1)Y:0.1)Z:0.1,(E:0.1,F:0.1)W:0.2)R;',
  'A ACGTACGT', 'B ACGTTCGT', 'C ACGAACGT', 'D TCGTACGT', 'E ACGTACGA', 'F ACGTACGC', '//', '',
].join('\n');

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('B6: both tiers reject a multifurcating tree cleanly', () => {
  test('native binary rejects (exit 1, clean message, no panic)', () => {
    const fx = tmp('multi', MULTIFURC);
    const out = tmp('out', '');
    try {
      const r = runNative(['mcmc', '-i', fx, '-n', '20', '-s', '42', '-o', out]);
      expect(r.status).toBe(1);
      const err = r.stderr.toLowerCase();
      expect(err).toContain('not binary');
      expect(err).toContain('multifurcation');
      expect(r.stderr).not.toContain('panicked'); // not a Rust panic
    } finally {
      fs.unlinkSync(fx); try { fs.unlinkSync(out); } catch { /* */ }
    }
  }, 120000);

  test('TS CLI rejects (exit 1, clean Error line, no Node stack trace)', () => {
    const fx = tmp('multi', MULTIFURC);
    const out = tmp('out', '');
    try {
      const r = runTS(['-i', fx, '-n', '20', '-s', '42', '-o', out]);
      expect(r.status).toBe(1);
      const err = r.stderr.toLowerCase();
      expect(err).toContain('not binary');
      expect(err).toContain('multifurcation');
      // Clean reject: a one-line `Error: <msg>`, NOT an uncaught Node.js stack trace.
      expect(r.stderr).not.toMatch(/\n\s+at parseTreeAndMSA/);
      expect(r.stderr).not.toContain('Node.js v');
    } finally {
      fs.unlinkSync(fx); try { fs.unlinkSync(out); } catch { /* */ }
    }
  }, 120000);

  test('a VALID binary tree still runs on both (no regression)', () => {
    const fx = tmp('bin', BINARY);
    const on = tmp('on', ''); const ot = tmp('ot', '');
    try {
      expect(runNative(['mcmc', '-i', fx, '-n', '10', '-s', '42', '-o', on]).status).toBe(0);
      expect(runTS(['-i', fx, '-n', '10', '-s', '42', '-o', ot]).status).toBe(0);
    } finally {
      fs.unlinkSync(fx); try { fs.unlinkSync(on); } catch { /* */ } try { fs.unlinkSync(ot); } catch { /* */ }
    }
  }, 120000);
});
