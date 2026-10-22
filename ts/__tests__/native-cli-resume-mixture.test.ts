/**
 * C1 (I3b slice, cont.): native `mcmc --gamma K` / `--invariable` (the folded rate mixture) checkpoint/resume
 * must be BYTE-IDENTICAL to a straight run of the same total length.  The +Γ α-slide / +I p_inv-slide are
 * NON-adapting (fixed σ ⇒ no window/σ to carry), so the only drifted state is `[p_inv, gamma_alpha]`; the
 * resume restores those AFTER the (rng-drawing, then discarded) sampleInitial phase + re-scores `cur_ll`.
 * Covers +Γ, +I, and +I+Γ, plus the fingerprint-mismatch refusal (changed K on resume).  Native→native.
 * Skips cleanly if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

const MIXTURES: Array<{ name: string; flags: string[] }> = [
  { name: '+Γ (--gamma 4)', flags: ['--gamma', '4'] },
  { name: '+I (--invariable)', flags: ['--invariable'] },
  { name: '+I+Γ (--gamma 4 --invariable)', flags: ['--gamma', '4', '--invariable'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc +Γ/+I resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  const SEED = '42';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1m-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const m of MIXTURES) {
    test(`${m.name}: straight-100 == 40+resume-60 (byte-for-byte)`, () => {
      const tag = m.name.replace(/\W+/g, '_');
      const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...m.flags, ...o];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '100', '-o', straight])).status).toBe(0);

      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '40', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      expect(fs.existsSync(cp)).toBe(true);

      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '60', '--resume', cp, '-o', resumed])).status).toBe(0);

      const straightBytes = fs.readFileSync(straight, 'utf-8');
      const resumedBytes = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 ${m.name}] straight==resume: ${straightBytes === resumedBytes}`);
      expect(resumedBytes).toBe(straightBytes);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(straightBytes); // non-vacuity
    });
  }

  test('fingerprint mismatch (changed --gamma K on resume): clean refusal (exit 1)', () => {
    const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...o];
    const cp = path.join(dir, 'cp-fp.json');
    expect(runNative(base(['--gamma', '4', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'fpm-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--gamma', '6', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'fpm-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
