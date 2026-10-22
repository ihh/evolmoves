/**
 * C1 (I3b slice, cont.): native `mcmc --time-tree` (Mode-2 dated time-tree) checkpoint/resume must be
 * BYTE-IDENTICAL to a straight run.  The drifted state is the WHOLE Mode2State — node ages (node_times) +
 * per-edge clock rates + the tree-prior's sampled params (Ne / yule λ / …) + any K/S adaptation — captured
 * losslessly (the whole Mode2State serializes; `history.branch_length` is a Mode-2 derived quantity, so the
 * resume overwrites the resident Mode2State, RE-DERIVES branch lengths from the restored ages/rates, then
 * re-scores).  Sampled-prior sampleInitial draws from construction are discarded by the snapshot rng overwrite.
 * Covers the constant-coalescent default AND the Yule pure-birth prior (sampled λ).  Native→native.  Skips if
 * the binary is absent.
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
// A rooted-binary (degree-2-root) dated time-tree input.
const NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

const VARIANTS: Array<{ name: string; flags: string[] }> = [
  { name: 'constant coalescent (--time-tree)', flags: ['--time-tree'] },
  { name: 'Yule pure-birth (--yule)', flags: ['--yule'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc --time-tree (Mode-2) resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  const SEED = '42';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1m2-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    test(`${v.name}: straight-120 == 50+resume-70 byte-for-byte (node ages + tree-prior params carried)`, () => {
      const tag = v.name.replace(/\W+/g, '_');
      const base = (x: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...v.flags, ...x];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      // Structural non-vacuity: the snapshot carries a populated node_times map.
      const snap = JSON.parse(fs.readFileSync(cp, 'utf-8')) as { mode2?: { node_times: Record<string, number> } };
      expect(Object.keys(snap.mode2?.node_times ?? {}).length).toBeGreaterThan(0);
      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
      const s = fs.readFileSync(straight, 'utf-8'); const r = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 mode2 ${v.name}] straight==resume: ${s === r}`);
      expect(r).toBe(s);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s); // non-vacuity
    });
  }

  test('fingerprint mismatch (--time-tree checkpoint resumed as --yule): clean refusal (exit 1)', () => {
    const base = (x: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...x];
    const cp = path.join(dir, 'm2-fp.json');
    expect(runNative(base(['--time-tree', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'm2fp-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--yule', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'm2fp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
