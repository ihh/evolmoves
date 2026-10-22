/**
 * C1 (I3b slice, cont.): native `mcmc --sample-raser` (covarion ν/α) and `--sample-mutsel` (mutation-selection
 * fitness/κ) checkpoint/resume must be BYTE-IDENTICAL to a straight run.  Both are FOLDED derived-generator
 * owners (non-adapting): RASER rebuilds the m·A compound q from (ν,α) [pi ν/α-independent]; MutSel rebuilds
 * BOTH q and pi from (fitness,κ) [pi ∝ π^mut·e^F].  So the resume carries just the drifted scalars/vector,
 * rebuilds the resident generator, and re-scores cur_ll via recompute_cur_ll_folded (like GTR/GY94).  RASER on
 * a DNA model; MutSel on the KGH07 61-codon ecm-rest.json (treeScale+branchSlide only — avoids the codon
 * realign path).  Native→native.  Skips if the binary / fixture are absent.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

const DNA_MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const DNA_NWK = '((A:0.3,B:0.4):0.2,(C:0.5,D:0.6):0.25);';
const DNA_ROWS = ['A ACGTACGTACGT', 'B ACGTACGTTCGT', 'C AGGTACGTACGT', 'D ACGTACCTACGT'].join('\n');
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const NOREALIGN = ['--weight-scale', '1', '--weight-slide', '1', '--weight-branch', '0', '--weight-node', '0',
  '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '0'];

const ready = fs.existsSync(NATIVE) && fs.existsSync(ECM);
(ready ? describe : describe.skip)(`C1 native mcmc --sample-raser/--sample-mutsel resume == straight [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let dnaModel: string; let dnaIn: string; let codonIn: string;
  const SEED = '55';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-c1sc-'));
    dnaModel = path.join(dir, 'dna.json'); fs.writeFileSync(dnaModel, JSON.stringify(DNA_MODEL));
    dnaIn = path.join(dir, 'dna.sto'); fs.writeFileSync(dnaIn, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${DNA_ROWS}\n//\n`);
    codonIn = path.join(dir, 'codon.sto'); fs.writeFileSync(codonIn, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
  });

  test('--sample-raser (ν+α, DNA): straight-120 == 50+resume-70 byte-for-byte', () => {
    const base = (o: string[]) => ['--input', dnaIn, '-m', dnaModel, '--seed', SEED, ...NOREALIGN, '--sample-raser', '--sample-raser-alpha', ...o];
    const straight = path.join(dir, 'raser-straight.sto');
    expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
    const cp = path.join(dir, 'raser-cp.json');
    const half1 = path.join(dir, 'raser-h1.sto');
    expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
    const resumed = path.join(dir, 'raser-resumed.sto');
    expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
    const s = fs.readFileSync(straight, 'utf-8'); const r = fs.readFileSync(resumed, 'utf-8');
    // eslint-disable-next-line no-console
    console.log(`[c1 raser] straight==resume: ${s === r}`);
    expect(r).toBe(s);
    expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s);
  });

  test('--sample-mutsel (fitness+κ, codon): straight-120 == 50+resume-70 byte-for-byte', () => {
    const base = (o: string[]) => ['--input', codonIn, '-m', ECM, '--seed', SEED, ...NOREALIGN, '--sample-mutsel', '--sample-mutsel-kappa', ...o];
    const straight = path.join(dir, 'mutsel-straight.sto');
    expect(runNative(base(['--iterations', '120', '-o', straight])).status).toBe(0);
    const cp = path.join(dir, 'mutsel-cp.json');
    const half1 = path.join(dir, 'mutsel-h1.sto');
    expect(runNative(base(['--iterations', '50', '--checkpoint', cp, '-o', half1])).status).toBe(0);
    const resumed = path.join(dir, 'mutsel-resumed.sto');
    expect(runNative(base(['--iterations', '70', '--resume', cp, '-o', resumed])).status).toBe(0);
    const s = fs.readFileSync(straight, 'utf-8'); const r = fs.readFileSync(resumed, 'utf-8');
    // eslint-disable-next-line no-console
    console.log(`[c1 mutsel] straight==resume: ${s === r}`);
    expect(r).toBe(s);
    expect(fs.readFileSync(half1, 'utf-8')).not.toBe(s);
  });

  test('fingerprint mismatch (changed --raser-classes on resume): clean refusal (exit 1)', () => {
    const base = (o: string[]) => ['--input', dnaIn, '-m', dnaModel, '--seed', SEED, ...NOREALIGN, '--sample-raser', ...o];
    const cp = path.join(dir, 'sc-fp.json');
    expect(runNative(base(['--raser-classes', '2', '--iterations', '40', '--checkpoint', cp, '-o', path.join(dir, 'scfp-h1.sto')])).status).toBe(0);
    const r2 = runNative(base(['--raser-classes', '3', '--iterations', '40', '--resume', cp, '-o', path.join(dir, 'scfp-r.sto')]));
    expect(r2.status).not.toBe(0);
    expect((r2.stderr ?? '').toLowerCase()).toContain('fingerprint');
  });
});
