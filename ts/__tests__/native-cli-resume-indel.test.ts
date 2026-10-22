/**
 * C1 (I3b slice): native `mcmc --sample-indel --checkpoint/--resume` must be BYTE-IDENTICAL to a straight run
 * of the same total length — the resume restores the drifted λ/μ/r AND the per-axis slide adaptation state
 * (step σ + the (proposed, accepted) window), so the iter-99 σ-adapt sees the full 0..iter window.  This is
 * the sampled-param extension of the base-TKF92 I3a resume (which the `native-cli-suppress-degree2` default
 * path exercises).  Two checkpoint points — BEFORE iter 99 (tests the window carry across the adaptation)
 * and AFTER — plus the fingerprint-mismatch refusal.  Native→native (the TS CLI's own resume byte-identity
 * is gated separately in `cli-checkpoint-resume`).  Skips cleanly if the native binary is not built.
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

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc --sample-indel resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  const SEED = '42';
  const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, '--sample-indel', ...o];
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  // N=200 straight vs (split --checkpoint) then (--resume for the rest).  The σ-adapt fires ONCE at absolute
  // iter 99, so a split at 50 (< 99) forces the window-count carry to be load-bearing; a split at 150 (> 99)
  // exercises the post-adaptation σ + window restore.  Both must byte-match the straight run.
  for (const split of [50, 150]) {
    test(`split at ${split} (${split < 99 ? 'pre' : 'post'}-adapt): straight-200 == ${split}+resume-${200 - split}`, () => {
      const straight = path.join(dir, `straight-${split}.sto`);
      const sres = runNative(base(['--iterations', '200', '-o', straight]));
      expect(sres.status).toBe(0);

      const cp = path.join(dir, `cp-${split}.json`);
      const half1 = path.join(dir, `h1-${split}.sto`);
      const r1 = runNative(base(['--iterations', String(split), '--checkpoint', cp, '-o', half1]));
      expect(r1.status).toBe(0);
      expect(fs.existsSync(cp)).toBe(true);

      const resumed = path.join(dir, `resumed-${split}.sto`);
      const r2 = runNative(base(['--iterations', String(200 - split), '--resume', cp, '-o', resumed]));
      expect(r2.status).toBe(0);

      const straightBytes = fs.readFileSync(straight, 'utf-8');
      const resumedBytes = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 split=${split}] straight==resume: ${straightBytes === resumedBytes}`);
      expect(resumedBytes).toBe(straightBytes);
      // NON-VACUITY: the mid-run checkpoint differs from the final (the chain moved past it).
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(straightBytes);
    });
  }

  test('fingerprint mismatch (changed indel weight on resume): clean refusal (exit 1)', () => {
    const cp = path.join(dir, 'cp-fp.json');
    const r1 = runNative(base(['--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'fp-h1.sto')]));
    expect(r1.status).toBe(0);
    // Resume with a DIFFERENT indel-kappa weight ⇒ the run-identity fingerprint differs ⇒ refuse.
    const r2 = runNative(base(['--iterations', '40', '--resume', cp, '--weight-indel-kappa', '7', '-o', path.join(dir, 'fp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
