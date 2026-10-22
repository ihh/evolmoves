/**
 * C1 (I3b slice, cont.): native `mcmc -m lg --mixdom` / `--sample-mixdom` (the contiguous-domain Phylo-HMM
 * mixture, which OWNS BOTH the substitution AND indel factors) checkpoint/resume must be BYTE-IDENTICAL to a
 * straight run.  The drifted state is the ψ indel-ordering auxiliary (variable-size FxHashMap<BranchKey,
 * Vec<u8>>) + the per-domain params + K/S adaptation — carried by a structured MixDomResumeState (the lossy
 * flattened final_mixdom + parity-only final_psi can't drive a byte-identical resume).  q/pi are the FIXED
 * decoupled base (never rebuilt); the resume re-scores via the ORDERED forward (mixdom_forward_logz_ordered),
 * NOT the folded path.  MixDom forces fixed-topology (reattach/pg off) but KEEPS align moves, so ψ drifts via
 * resampleOrdering + alignBranch.  Native→native.  Skips if the binary is absent.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

const NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
// 4-taxon protein (PAML residues; gaps exercise the per-domain TKF92 indel) — the N9-mixdom fixture.
const ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

const VARIANTS: Array<{ name: string; flags: string[] }> = [
  { name: 'ordered-forward (--mixdom)', flags: ['--mixdom'] },
  { name: 'param-training (--sample-mixdom)', flags: ['--sample-mixdom'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`C1 native mcmc --mixdom resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  const SEED = '13';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1md-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
  });

  for (const v of VARIANTS) {
    test(`${v.name}: straight-120 == 50+resume-70 byte-for-byte (ψ + per-domain params carried)`, () => {
      const tag = v.name.replace(/\W+/g, '_');
      const base = (x: string[]) => ['--input', stoIn, '-m', 'lg', '--seed', SEED, ...v.flags, ...x];
      const straight = path.join(dir, `straight-${tag}.sto`);
      expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
      const cp = path.join(dir, `cp-${tag}.json`);
      const half1 = path.join(dir, `h1-${tag}.sto`);
      expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
      // Structural non-vacuity: the snapshot carries a populated ψ.
      const snap = JSON.parse(fs.readFileSync(cp, 'utf-8')) as { mixdom?: { psi: unknown[] } };
      expect((snap.mixdom?.psi.length ?? 0)).toBeGreaterThan(0);
      const resumed = path.join(dir, `resumed-${tag}.sto`);
      expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
      const s = fs.readFileSync(straight, 'utf-8'); const r = fs.readFileSync(resumed, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[c1 mixdom ${v.name}] straight==resume: ${s === r}`);
      expect(r).toBe(s);
      expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s); // non-vacuity
    });
  }

  test('fingerprint mismatch (--mixdom checkpoint resumed as --sample-mixdom): clean refusal (exit 1)', () => {
    const base = (x: string[]) => ['--input', stoIn, '-m', 'lg', '--seed', SEED, ...x];
    const cp = path.join(dir, 'md-fp.json');
    expect(runNative(base(['--mixdom', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'mdfp-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--sample-mixdom', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'mdfp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
