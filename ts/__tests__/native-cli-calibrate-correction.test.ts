/**
 * T2.1 (--calibrate-correction) — the Heled-Drummond calibrated-tree-prior correction: under the DEFAULT
 * constant-size coalescent, the engine SUBTRACTS the coalescent's own marginal on the calibrated node age
 * (root marginal if the calibrated taxa are all leaves, else the exact monophyly-conditioned clade marginal),
 * so the calibration density is the only prior there.  The engine capability was already ported (#59); this
 * wires the native CLI flag (lifting a stale single-chain refusal) + the coalescent-only guard + is_root.
 *
 * BYTE-IDENTICAL to `npx tsx mcmc --calibrate-correction` for both a ROOT and an internal-CLADE calibration;
 * NON-VACUOUS (the correction changes the trajectory vs the naive calibration); the naive baseline is itself
 * byte-identical (no regression); and --calibrate-correction under a non-coalescent tree prior is refused
 * (TS run-analysis.ts:1458).  Skips if the native binary isn't built.
 *
 * NB: a SEPARATE pre-existing Mode-2 dated+calibrated native-vs-TS ULP residual exists at some (seed,iters)
 * — e.g. seed=11/600 — where the NAIVE (no-HD) chain ALSO diverges; it is NOT the HD correction (verified:
 * the HD marginal is float-identical to TS, and the HD run diverges there only because the underlying naive
 * chain does).  This gate uses seed=42, where the naive chain is byte-identical, so any HD divergence would
 * be the correction's fault.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

const NEWICK = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.4):0.2);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.1 --calibrate-correction: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string; let datesTsv: string;
  const common = (o: string, extra: string[]) => ['--input', stoIn, '--alphabet', 'dna', '--seed', '42',
    '--iterations', '300', '--time-tree', '--dates', datesTsv, '-o', path.join(dir, o), ...extra];
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cc-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    datesTsv = path.join(dir, 'dates.tsv');
    fs.writeFileSync(datesTsv, 'A\t2020.0\nB\t2020.5\nC\t2021.0\nD\t2021.5\n');
  });

  const ROOT = ['--calibrate', 'A,B,C,D:lognormal:1,0.5:0'];
  const CLADE = ['--calibrate', 'A,B:lognormal:0.5,0.3:0'];

  test('ROOT calibration + --calibrate-correction: native == TS; non-vacuous vs naive', () => {
    const nHd = runNative(common('n-root-hd.sto', [...ROOT, '--calibrate-correction']));
    const tHd = runTS(common('t-root-hd.sto', [...ROOT, '--calibrate-correction']));
    const nNaive = runNative(common('n-root-naive.sto', ROOT));
    expect(nHd.status).toBe(0); expect(tHd.status).toBe(0); expect(nNaive.status).toBe(0);
    const hd = fs.readFileSync(path.join(dir, 'n-root-hd.sto'), 'utf-8');
    const ts = fs.readFileSync(path.join(dir, 't-root-hd.sto'), 'utf-8');
    const naive = fs.readFileSync(path.join(dir, 'n-root-naive.sto'), 'utf-8');
    expect(hd).toBe(ts);           // byte-identical HD correction
    expect(hd).not.toBe(naive);    // non-vacuous: the correction changes the trajectory
  });

  test('internal-CLADE calibration + --calibrate-correction: native == TS (exact monophyly-conditioned marginal)', () => {
    const n = runNative(common('n-clade-hd.sto', [...CLADE, '--calibrate-correction']));
    const t = runTS(common('t-clade-hd.sto', [...CLADE, '--calibrate-correction']));
    expect(n.status).toBe(0); expect(t.status).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'n-clade-hd.sto'), 'utf-8'))
      .toBe(fs.readFileSync(path.join(dir, 't-clade-hd.sto'), 'utf-8'));
  });

  test('naive calibration (no correction): native == TS (baseline, no regression)', () => {
    const n = runNative(common('n-base.sto', ROOT));
    const t = runTS(common('t-base.sto', ROOT));
    expect(n.status).toBe(0); expect(t.status).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'n-base.sto'), 'utf-8'))
      .toBe(fs.readFileSync(path.join(dir, 't-base.sto'), 'utf-8'));
  });

  test('--calibrate-correction under a non-coalescent tree prior (--yule) is refused (exit 1)', () => {
    const n = runNative(common('ref.sto', [...ROOT, '--yule', '--calibrate-correction']));
    expect(n.status).toBe(1);
    expect((n.stderr ?? '').toLowerCase()).toContain('coalescent');
  });
});
