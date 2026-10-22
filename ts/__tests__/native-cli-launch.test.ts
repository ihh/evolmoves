/**
 * `launch <manifest>` — the native binary reads a TS-written run-manifest, reconstructs the mcmc
 * invocation (overrides vs the N5 options-spec defaults → synthetic argv), and replays it through the
 * SAME mcmc handler, bit-identically to a direct `mcmc` run with those flags.
 *
 * GATE SCOPE: native `launch <m>` == native `mcmc <reconstructed flags>` byte-for-byte — launch's
 * actual responsibility (faithful manifest-read + override-reconstruction + replay).  This also
 * exercises cross-tier manifest reading (the manifest is written by the TS CLI; the native binary
 * parses its full 210-key `options` object + N5 defaults to recover the overrides).
 *
 * NOT asserted here: native launch == *TS* launch byte-for-byte.  That requires native mcmc == TS CLI
 * mcmc, which is the capstone (I4) — the native binary does not yet reproduce the TS input-pipeline
 * preprocessing (Mode-1 degree-2 root suppression / reroot / warm-start), so even a direct base-TKF92
 * run diverges native-vs-TS.  `launch` sits correctly on top of whatever the native mcmc run path does;
 * when I4 lands, native launch == TS launch follows for free.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function native(args: string[]) {
  return spawnSync(NATIVE, ['--reproducible', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function ts(args: string[]) {
  return spawnSync('npx', ['tsx', CLI, ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `launch-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const DNA = [
  '# STOCKHOLM 1.0',
  '#=GF NH ((A:0.1,B:0.1)X:0.1,(C:0.1,D:0.1)Y:0.2)R;',
  'A ACGTACGT', 'B ACGTTCGT', 'C ACGAACGT', 'D TCGTACGT', '//', '',
].join('\n');

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('native launch == native mcmc (faithful manifest replay)', () => {
  test('replay of a TS-written manifest == a direct native mcmc run with the reconstructed flags', () => {
    const input = tmp('in', DNA);
    const manifest = tmp('manifest', '');
    const tsOut = tmp('tsout', '');       // the TS run that writes the manifest (output unused here)
    const launchOut = tmp('launchout', ''); // native launch writes here (== manifest.outputs)
    const directOut = tmp('directout', '');
    try {
      // 1. TS mcmc --manifest writes a manifest with WIRED overrides (gtr, gamma, iterations, a non-default seed).
      const w = ts(['mcmc', '-i', input, '--gtr', '--gamma', '4', '-n', '50', '-s', '7', '-o', tsOut, '--manifest', manifest]);
      expect(w.status).toBe(0);
      expect(fs.existsSync(manifest)).toBe(true);
      // Repoint the manifest's output at launchOut so launch doesn't clobber tsOut.
      const m = JSON.parse(fs.readFileSync(manifest, 'utf-8'));
      m.outputs.outputAbsPath = launchOut;
      fs.writeFileSync(manifest, JSON.stringify(m));

      // 2. native launch <manifest>  → launchOut.
      const l = native(['launch', manifest]);
      expect(l.status).toBe(0);

      // 3. native mcmc with the flags launch reconstructs from the overrides (seed 7 is a non-default
      //    override ⇒ emitted; iterations force-emitted; gtr/gamma overrides).  jc69 default model.
      const d = native(['mcmc', '-i', input, '--gtr', '--gamma', '4', '--iterations', '50', '--seed', '7', '-o', directOut]);
      expect(d.status).toBe(0);

      // launch's replay is byte-identical to the direct native run.
      expect(fs.readFileSync(launchOut, 'utf-8')).toBe(fs.readFileSync(directOut, 'utf-8'));
    } finally {
      for (const p of [input, manifest, tsOut, launchOut, directOut]) { try { fs.unlinkSync(p); } catch { /* */ } }
    }
  }, 120000);

  test('missing manifest → exit 1, clean message', () => {
    const r = native(['launch', '/no/such/manifest.json']);
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('manifest');
  }, 60000);

  test('an override on an unwired option → rejected cleanly (not silently dropped)', () => {
    // traceDashboard maps to --trace-dashboard, a TS CLI flag NOT defined in the native mcmc clap set, so
    // build_mcmc_argv must REFUSE (never silently drop the override and run a different analysis).
    // (Was --adapt-objective, which CO-5 S37 wired; this uses an option whose flag is genuinely absent.)
    const input = tmp('in', DNA);
    const manifest = tmp('manifest', JSON.stringify({
      manifestVersion: 1,
      options: { traceDashboard: 'dash.html', iterations: '50', seed: '42' },
      inputs: { inputAbsPath: input, modelAbsPath: null },
      outputs: { outputAbsPath: tmp('o', ''), traceAbsPath: null },
    }));
    try {
      const r = native(['launch', manifest]);
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('not yet supported');
      expect(r.stderr.toLowerCase()).toContain('trace-dashboard');
    } finally {
      try { fs.unlinkSync(input); } catch { /* */ }
      try { fs.unlinkSync(manifest); } catch { /* */ }
    }
  }, 60000);
});
