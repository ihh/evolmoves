/**
 * C1 (I3b slice, cont.): native `mcmc --sample-cat` (PhyloBayes CAT DP site-profile mixture) checkpoint/resume
 * must be BYTE-IDENTICAL to a straight run of the same total length.  CAT is the first GROWABLE resident-state
 * family: the resume carries the per-class `profiles` (K×A, K varies with the DP), the column→class `z_map`
 * (a StringMap, serialized sorted), the DP concentration `alpha_z`, and (CAT-GTR) the shared `rho` — NOT the
 * lossy flattened `MoveChainOut.final_cat` but a lossless nested `CatResumeState`.  No derived q/pi (the
 * profiles ARE the generator) and no sampleInitial rng; the resume applies the state + re-scores cur_ll
 * through the CAT owner factor (SubFactor::Cat, NOT the folded path).  CAT is NON-adapting.  Fixed-alignment
 * (treeScale+branchSlide + the CAT Gibbs/slide term-ops).  Native→native.  Skips if the binary is absent.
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
const NWK = '((A:0.3,B:0.4):0.2,(C:0.5,D:0.6):0.25);';
// A 24-column alignment with heterogeneous columns so the DP reassignment grows K>1 (non-vacuity).
const ROWS = [
  'A ACGTACGTACGTACGTACGTACGT',
  'B ACGTACGTTCGTACGAACGTTCGT',
  'C AGGTACGTACGTAGGTACCTACGT',
  'D ACGTACCTACGTACGTACGTACGA',
].join('\n');

const VARIANTS: Array<{ name: string; flags: string[] }> = [
  { name: 'CAT-Poisson (--sample-cat)', flags: ['--sample-cat', '--weight-cat-reassign', '1', '--weight-cat-profile', '1', '--weight-cat-alpha', '1'] },
  { name: 'CAT-GTR (--sample-cat --cat-gtr)', flags: ['--sample-cat', '--cat-gtr', '--weight-cat-reassign', '1', '--weight-cat-profile', '1', '--weight-cat-alpha', '1', '--weight-cat-rho', '1'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc --sample-cat resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string;
  const SEED = '42';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1cat-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    test(`${v.name}: straight-200 == 80+resume-120 (byte-for-byte; growable K/profiles/z_map carried)`, () => {
      const tag = v.name.replace(/\W+/g, '_');
      const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, ...v.flags, ...o];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '200', '-o', straight])).status).toBe(0);

      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '80', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      expect(fs.existsSync(cp)).toBe(true);
      // ★ RE-POINTED 2026-12-18 and STRENGTHENED: CAT's run-state moved from a bespoke `cat` field
      //   onto the GENERIC slot channel (`extra`), keyed by the REFERENCE's own slot names, and
      //   `SNAPSHOT_VERSION` bumped 1 -> 2 so an old file is refused rather than silently reset.
      //   ⛔ The primary assertion below (straight == 80+resume, byte-for-byte) is UNCHANGED — only
      //   this non-vacuity probe reads the format. It now also pins that the channel carries CAT by
      //   the reference's names, which the bespoke field could not express.
      const snap = JSON.parse(fs.readFileSync(cp, 'utf-8')) as {
        version?: number;
        extra?: Record<string, { kind: string; value: unknown }>;
      };
      expect(snap.version).toBe(2);
      const extra = snap.extra ?? {};
      // the reference's four CAT slot names, not Rust field names
      expect(Object.keys(extra)).toEqual(expect.arrayContaining(['cat.profiles', 'cat.alphaZ', 'column.catClass']));
      expect(extra['cat.profiles'].kind).toBe('RealArray');
      expect(extra['column.catClass'].kind).toBe('StringMap');
      const profiles = extra['cat.profiles'].value as number[];
      const zmap = extra['column.catClass'].value as Record<string, string>;
      // the DP actually drifted: more than one profile's worth of values, OR a populated z_map
      const kGrew = profiles.length > 4 || Object.keys(zmap).length > 0;
      // eslint-disable-next-line no-console
      console.log(`[c1 cat ${v.name}] flatProfiles=${profiles.length} zmap=${Object.keys(zmap).length} grew=${kGrew}`);
      expect(kGrew).toBe(true);

      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '120', '--resume', cp, '-o', resumed])).status).toBe(0);

      const straightBytes = fs.readFileSync(straight, 'utf-8');
      const resumedBytes = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 cat ${v.name}] straight==resume: ${straightBytes === resumedBytes}`);
      expect(resumedBytes).toBe(straightBytes);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(straightBytes); // non-vacuity (branch lengths + DP drift)
    });
  }

  test('fingerprint mismatch (changed --cat-alpha on resume): clean refusal (exit 1)', () => {
    const base = (o: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', SEED, '--sample-cat', ...o];
    const cp = path.join(dir, 'cp-fp.json');
    expect(runNative(base(['--cat-alpha', '1', '--iterations', '60', '--checkpoint', cp, '-o', path.join(dir, 'fpc-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--cat-alpha', '2', '--iterations', '60', '--resume', cp, '-o', path.join(dir, 'fpc-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
