/**
 * C1 (I3b slice, cont.): native `mcmc --gtr` (GTR substitution, freq/exch block-Gibbs) checkpoint/resume must
 * be BYTE-IDENTICAL to a straight run of the same total length.  GTR OWNS the generator — the resident q/pi are
 * DERIVED from the drifted exch/freq (rebuilt on accept) — and the block-Gibbs has K/S ADAPTATION that fires
 * once at iter 99 (like indel).  So the resume restores exch/freq + the full K/S adaptation state (freq_k/s/
 * n_adapt/last_tput/k_dir/win, exch_k/win), rebuilds `q=build_gtr_q(exch,freq)`/`pi=freq`, and re-scores cur_ll.
 * Covers freq-only (default) AND freq+exch (--weight-gtr-exch 1), split BEFORE iter 99 (the window-carry test),
 * plus the fingerprint-mismatch refusal (changed block size on resume).  Native→native.  Skips cleanly if the
 * native binary is not built.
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

const VARIANTS: Array<{ name: string; flags: string[] }> = [
  { name: 'freq-only (default)', flags: ['--gtr'] },
  { name: 'freq+exch', flags: ['--gtr', '--weight-gtr-exch', '1'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc --gtr resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  const SEED = '42';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1g-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    // split at 50 (< 99) so the K/S adaptation at absolute iter 99 reads the carried freq_win/exch_win.
    test(`${v.name}: straight-200 == 50+resume-150 (byte-for-byte, window-carry across iter-99 adapt)`, () => {
      const tag = v.name.replace(/\W+/g, '_');
      const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...v.flags, ...o];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '200', '-o', straight])).status).toBe(0);

      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      expect(fs.existsSync(cp)).toBe(true);

      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '150', '--resume', cp, '-o', resumed])).status).toBe(0);

      const straightBytes = fs.readFileSync(straight, 'utf-8');
      const resumedBytes = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 gtr ${v.name}] straight==resume: ${straightBytes === resumedBytes}`);
      expect(resumedBytes).toBe(straightBytes);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(straightBytes); // non-vacuity
    });
  }

  test('fingerprint mismatch (changed --gtr-block-size on resume): clean refusal (exit 1)', () => {
    const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, '--gtr', '--weight-gtr-exch', '1', ...o];
    const cp = path.join(dir, 'cp-fp.json');
    expect(runNative(base(['--gtr-block-size', '3', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'fpg-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--gtr-block-size', '5', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'fpg-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
