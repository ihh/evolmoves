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

  // ★★ site-ν (`--sample-raser-persite`) — THE FIRST RESUME REFUSAL THE GENERIC CHANNEL LIFTED.
  //
  // ⛔ Its `SNAPSHOT_REFUSED` row read: "the per-site RASER ν-class z-map and weights have no
  //    `resume_*` field and no restore block; the generic checkpoint path covers the resident but
  //    is not yet routed here."  ✔ Once the channel existed, routing was the WHOLE job: the
  //    resident is pure-sampled (no `adapt` group), already sits in
  //    `declare_checkpoint_residents!`, and already had `restore_slots` — so lifting it was one
  //    boolean (`OwnerCaps::captured_in_snapshot`) plus deleting the row, with no new transport.
  //
  // ⚠ It needs its OWN fixture rather than a row in the table above: that table is codon (ECM),
  //    and `--sample-raser-persite` is not a codon substitution factor, so the codon model is
  //    refused outright.  The first probe of this missed that and reported "STRAIGHT == RESUME:
  //    NO" from two runs that had BOTH exited 1 — an invalid probe reading as the answer.
  describe('site-ν (--sample-raser-persite) on DNA', () => {
    const NWK_DNA = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
    const ROWS_DNA = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

    test('straight-120 == 50+resume-70 byte-for-byte, and the channel carries its two slots', () => {
      const stoDna = path.join(dir, 'in-dna.sto');
      fs.writeFileSync(stoDna, `# STOCKHOLM 1.0\n#=GF NH ${NWK_DNA}\n${ROWS_DNA}\n//\n`);
      const base = (x: string[]) =>
        ['--input', stoDna, '--alphabet', 'dna', '--seed', '42', '--sample-raser-persite', ...x];
      const straight = path.join(dir, 'sn-straight.sto');
      const half1 = path.join(dir, 'sn-h1.sto');
      const cp = path.join(dir, 'sn-cp.json');
      const resumed = path.join(dir, 'sn-resumed.sto');
      expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
      expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
      const s = fs.readFileSync(straight, 'utf-8');
      expect(fs.readFileSync(resumed, 'utf-8')).toBe(s);
      // non-vacuity: the half-run must differ, else "resume == straight" is trivially true
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s);
      // ⇒ and the state really travels in the GENERIC channel, under the reference's own slot
      //    names — not in a bespoke field, of which site-ν never had one.
      const snap = JSON.parse(fs.readFileSync(cp, 'utf-8')) as {
        version?: number; extra?: Record<string, { kind: string }>;
      };
      expect(snap.version).toBe(2);
      expect(Object.keys(snap.extra ?? {}).sort()).toEqual(['site.nuClass', 'siteNu.weights']);
      expect(snap.extra?.['site.nuClass']?.kind).toBe('StringMap');
      expect(snap.extra?.['siteNu.weights']?.kind).toBe('RealArray');
    });
  });

  test('fingerprint mismatch (changed --sample-mutsel-sites K on resume): clean refusal (exit 1)', () => {
    const base = (x: string[]) => ['--input', stoIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, ...x];
    const cp = path.join(dir, 'pc-fp.json');
    expect(runNative(base(['--sample-mutsel-sites', '2', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'pcfp-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--sample-mutsel-sites', '3', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'pcfp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
