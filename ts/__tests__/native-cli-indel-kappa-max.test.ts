/**
 * T1.3 (--indel-kappa-max) — native `mcmc --sample-indel --indel-kappa-max <k>` applies the U(0,k) prior
 * bound on the indel ratio κ=λ/μ (TS kappaRange=[0,k]; support κ<k, prior −log(k)), BYTE-IDENTICAL to
 * `npx tsx mcmc --sample-indel --indel-kappa-max <k>` for a VALID config (k > the model's initial κ).
 * At the default k=1.0 the −log(1)=0 normalizer is byte-neutral ⇒ identical to a plain --sample-indel run.
 *
 * The --alphabet dna modelless indel is λ/μ=0.01/0.011 ⇒ κ_init≈0.909.  A valid bound k>0.909 runs; a bound
 * k≤0.909 puts the INITIAL state out of support — TS NaN-crashes there (a pre-existing robustness gap in
 * ts/moves/core-moves.ts branchSlide), so the native REFUSES that inconsistent config cleanly (exit 1),
 * faithful to TS's support-rejection intent and more robust.  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T1.3 --indel-kappa-max: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  const common = (sfx: string) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '7', '--iterations', '150',
    '--sample-indel', '-o', path.join(dir, `${sfx}.sto`)];
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ikm-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  // Valid bounds (κ_init≈0.909 < k): byte-identical to TS.  (The bound is in-support throughout on this
  // fixture, so these also equal the default — the point is native⟷TS parity under the flag.)
  for (const k of ['0.92', '0.95']) {
    test(`--indel-kappa-max ${k} (valid): native == TS`, () => {
      const n = runNative([...common(`n${k}`), '--indel-kappa-max', k]);
      const t = runTS([...common(`t${k}`), '--indel-kappa-max', k]);
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(path.join(dir, `n${k}.sto`), 'utf-8');
      const tB = fs.readFileSync(path.join(dir, `t${k}.sto`), 'utf-8');
      expect(nB).toBe(tB);
    });
  }

  test('default (k=1.0): native == TS AND == a plain --sample-indel run (−log(1)=0 ⇒ byte-neutral)', () => {
    const n1 = runNative([...common('n1'), '--indel-kappa-max', '1.0']);
    const t1 = runTS([...common('t1'), '--indel-kappa-max', '1.0']);
    const nPlain = runNative(common('nplain'));   // no flag at all
    expect(n1.status).toBe(0); expect(t1.status).toBe(0); expect(nPlain.status).toBe(0);
    const a = fs.readFileSync(path.join(dir, 'n1.sto'), 'utf-8');
    const b = fs.readFileSync(path.join(dir, 't1.sto'), 'utf-8');
    const c = fs.readFileSync(path.join(dir, 'nplain.sto'), 'utf-8');
    expect(a).toBe(b);   // native == TS at k=1.0
    expect(a).toBe(c);   // and byte-identical to the no-flag --sample-indel run (no regression)
  });

  // Degenerate config: κ_init≈0.909 ≥ k ⇒ the initial state is out of support.  Native refuses (exit 1,
  // "kappa" in the message); TS NaN-crashes on the same config (a pre-existing TS robustness gap) — the
  // native is the more robust tier here, so there is no valid TS output to match.
  test('k=0.9 ≤ κ_init: native refuses cleanly (exit 1)', () => {
    const n = runNative([...common('ref09'), '--indel-kappa-max', '0.9']);
    expect(n.status).toBe(1);
    expect((n.stderr ?? '').toLowerCase()).toContain('kappa');
  });

  // Out-of-range bound (>1): refused regardless of κ_init (the natural support is κ<1).
  test('k=1.5 (out of (0,1]): native refuses (exit 1)', () => {
    const n = runNative([...common('ref15'), '--indel-kappa-max', '1.5']);
    expect(n.status).toBe(1);
    expect((n.stderr ?? '').toLowerCase()).toContain('kappa');
  });

  // --indel-kappa-max is a BINDING, prior-shaping option (it sets the U(0,k) support + the −log(k)
  // normalizer), so it rides in the resume run-identity fingerprint — a --resume under a CHANGED k is
  // REFUSED (TS refuses it too: indelKappaMax is manifestRole:'binding', in TS's manifestDigest).  A
  // same-k resume proceeds.  (Regression for the adversarial-review finding on commit 5a20c4a5.)
  test('--resume under a CHANGED --indel-kappa-max is refused; same k proceeds', () => {
    const snap = path.join(dir, 'ikm-snap.json');
    const r1 = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '7', '--sample-indel',
      '--iterations', '80', '--indel-kappa-max', '0.95', '-o', path.join(dir, 'ikm-r1.sto'), '--checkpoint', snap]);
    expect(r1.status).toBe(0);
    expect(fs.existsSync(snap)).toBe(true);
    // Resume under a DIFFERENT k ⇒ fingerprint mismatch ⇒ refuse (exit 1).
    const changed = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '7', '--sample-indel',
      '--iterations', '80', '--indel-kappa-max', '0.92', '--resume', snap, '-o', path.join(dir, 'ikm-r2.sto')]);
    expect(changed.status).toBe(1);
    expect((changed.stderr ?? '').toLowerCase()).toContain('fingerprint');
    // Resume under the SAME k ⇒ proceeds.
    const same = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '7', '--sample-indel',
      '--iterations', '80', '--indel-kappa-max', '0.95', '--resume', snap, '-o', path.join(dir, 'ikm-r3.sto')]);
    expect(same.status).toBe(0);
    expect(fs.existsSync(path.join(dir, 'ikm-r3.sto'))).toBe(true);
  });
});
