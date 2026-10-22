/**
 * C1 (I3b slice, cont.): native `mcmc` per-column substitution-mixture owners — site-ω (FUBAR), branch-ω
 * (two-ratio), branch-site-ω (Yang-Nielsen model A), mutsel-sites — checkpoint/resume must be BYTE-IDENTICAL
 * to a straight run.  These are NOT folded owners: the resume restores the drifted z_map/weights/ω's/profiles
 * and re-scores cur_ll through the per-column OWNER factor (recompute_cur_ll_owner via sub_factor_core), NOT
 * the base folded path.  All require a codon model (KGH07 ecm-rest.json); treeScale+branchSlide only (the
 * owners' Gibbs/slide term-ops run regardless) to avoid the codon-realign path.  Native→native.  Skips if the
 * binary / fixture are absent.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
// A 8-codon alignment with per-column variation so the DP/FUBAR reassignment populates z_map (non-vacuity).
const ROWS = [
  'A TTTGGGAAACCCGATTGCACTGTT',
  'B TTCGGAAAGCCCGACTGCACAGTT',
  'C TTAGGGAATCCGGATTGTACTGTA',
  'D CTTGGGAAACCAGAATGCACGGTC',
].join('\n');
const NOREALIGN = ['--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
  '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];

const OWNERS: Array<{ name: string; flags: string[] }> = [
  { name: 'site-ω (--sample-site-omega)', flags: ['--sample-site-omega'] },
  { name: 'mutsel-sites (--sample-mutsel-sites 2)', flags: ['--sample-mutsel-sites', '2'] },
  { name: 'branch-ω (--branch-omega A,B)', flags: ['--branch-omega', 'A,B', '--branch-omega-mode', 'clade'] },
  { name: 'branch-site-ω (--branch-site-omega A,B)', flags: ['--branch-site-omega', 'A,B', '--branch-site-omega-mode', 'clade'] },
];

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM);
(ready ? describe : describe.skip)(`C1 native mcmc per-column mixture resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  const SEED = '91';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1pc-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const o of OWNERS) {
    test(`${o.name}: straight-120 == 50+resume-70 byte-for-byte`, () => {
      const tag = o.name.replace(/\W+/g, '_');
      const base = (x: string[]) => ['--input', stoIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, ...o.flags, ...x];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
      const s = fs.readFileSync(straight, 'utf-8'); const r = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 percolumn ${o.name}] straight==resume: ${s === r}`);
      expect(r).toBe(s);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s); // non-vacuity (branch lengths + owner state drift)
    });
  }

  test('fingerprint mismatch (changed --sample-mutsel-sites K on resume): clean refusal (exit 1)', () => {
    const base = (x: string[]) => ['--input', stoIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, ...x];
    const cp = path.join(dir, 'pc-fp.json');
    expect(runNative(base(['--sample-mutsel-sites', '2', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'pcfp-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--sample-mutsel-sites', '3', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'pcfp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
