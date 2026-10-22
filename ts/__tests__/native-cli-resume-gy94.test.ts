/**
 * C1 (I3b slice, cont.): native `mcmc -m <codon.json> --sample-gy-omega` (GY94 codon ω/κ) checkpoint/resume
 * must be BYTE-IDENTICAL to a straight run of the same total length.  GY94 owns the generator (resident q
 * DERIVED from ω/κ via build_gy94_rate_matrix, rebuilt on accept) but its ω/κ slides are NON-adapting (fixed
 * σ ⇒ no window), so the only drifted state is the two scalars (ω, κ).  The resume restores (ω, κ) into the
 * resident Gy94Model, rebuilds q=build_gy94_rate_matrix(ω,κ,codon_freqs)/pi=codon_freqs, and re-scores cur_ll.
 * Uses the KGH07 61-codon ecm-rest.json fixture + a treeScale+branchSlide+ωSlide chain (no align/topology —
 * matches the N9-codon parity gate + avoids the known codon-realign-kernel path).  Native→native.  Skips
 * cleanly if the native binary / fixture are not present.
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
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
// treeScale+branchSlide+ω(+κ)Slide ONLY — the N9-codon weight set (no align/topology ⇒ avoids the codon-realign bug).
const NOREALIGN = ['--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
  '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];

const VARIANTS: Array<{ name: string; flags: string[] }> = [
  { name: 'ω only (--sample-gy-omega)', flags: ['--sample-gy-omega'] },
  { name: 'ω+κ (--sample-gy-omega --sample-gy-kappa)', flags: ['--sample-gy-omega', '--sample-gy-kappa'] },
];

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM);
(ready ? describe : describe.skip)(`C1 native mcmc --sample-gy-omega resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  const SEED = '77';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1gy-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${CODON_ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    test(`${v.name}: straight-100 == 40+resume-60 (byte-for-byte)`, () => {
      const tag = v.name.replace(/\W+/g, '_');
      const base = (o: string[]) => ['--input', stoIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, ...v.flags, ...o];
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
      console.log(`[c1 gy94 ${v.name}] straight==resume: ${straightBytes === resumedBytes}`);
      expect(resumedBytes).toBe(straightBytes);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(straightBytes); // non-vacuity (ω/κ + branch lengths drift)
    });
  }

  test('fingerprint mismatch (changed --weight-gy-omega on resume): clean refusal (exit 1)', () => {
    const base = (o: string[]) => ['--input', stoIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, '--sample-gy-omega', ...o];
    const cp = path.join(dir, 'cp-fp.json');
    expect(runNative(base(['--weight-gy-omega', '1', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'fpgy-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--weight-gy-omega', '2', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'fpgy-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
