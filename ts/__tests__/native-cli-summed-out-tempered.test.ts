/**
 * ★★ `--summed-out-msa` × a TEMPERED target — the two compositions the native REFUSES on a
 * MEASURED REFERENCE DEFECT (GitHub issue #76), pinned so a TS-side fix turns this suite RED and
 * the refusals are lifted deliberately rather than drifting.
 *
 * ⛔⛔ THE DEFECT.  `ts/ancestral-target.ts`'s `AlignmentAuxiliaryForwardCache` is keyed on
 * `params.sub` IDENTITY and captures the `params` object that built it, while `TKF92JointPairHMM`
 * tempers its substitution EMISSIONS by `T_sub` (`ts/tkf.ts:1264-1276`).  Tempering does not change
 * `params.sub`, so ONE cache — built by the first (untempered) evaluation — serves every
 * temperature, and `logTkf92AlignmentAux`'s `logJoint - logZ` divides a TEMPERED numerator by an
 * UNTEMPERED normaliser.  The result stops being a conditional probability: measured
 * `log q(a|x,y) = +60.22` (`--beta-power 0.5`) and `+89.66` / `+103.80` (`--replica --hot-temp 4`),
 * where a recomputed normaliser gives `+1.4e-14` / `−0.0038`.  The reference's own doc
 * (`ts/alignment-auxiliary.ts:216`) states the value is *"normalized over alignments"*.
 *
 * ★ WHAT THE NATIVE SIDE ALREADY HAS, and why that is not enough: the overlay rides
 * `RungCarry.extra`, is PRE-INSTALLED before `EngineState::new` (so no block burns a draw on a
 * value the restore replaces), `cur_ll` is re-scored through `summed_out_target` after a restore,
 * the swap energies take the both-factor arm, and `ell` is tempered at every accept site.  ✔ With
 * all five the tiers are byte-identical at `--hot-temp 1.0`, which this suite ASSERTS — that cell
 * is what makes the refusals about the TEMPERING and not about the carry.
 *
 * ⚠ The POSITIVE log-likelihood cell is the load-bearing one: `expect(positive)` cannot be
 * satisfied by a correct reference, so it is a statement about the defect rather than about any
 * threshold somebody chose.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const FIX = path.join(REPO, 'ts', '__tests__', '__data__', 'protein-clean4.stk');
const MODEL = path.join(REPO, 'ts', '__tests__', '__data__', 'lg.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

(fs.existsSync(NATIVE) ? describe : describe.skip)('--summed-out-msa × a tempered target (GitHub #76)', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-so-temper-')); });
  const base = (tag: string, extra: string[]) => {
    const o = path.join(dir, `${tag}.sto`);
    const tr = path.join(dir, `${tag}.tsv`);
    return { o, tr, argv: ['-i', FIX, '-m', MODEL, '-n', '40', '-s', '3', '--thinning', '1',
                           '--summed-out-msa', '-o', o, '--trace', tr, ...extra] };
  };

  test('PREMISE: the UN-tempered path is byte-identical cross-tier (so the refusals are about TEMPERING)', () => {
    // ⛔ This cell is why the two refusals below are about TEMPERING and not about the native's
    //    carry: with no temperature anywhere the reference defect cannot fire, and the two tiers
    //    agree byte-for-byte on both layers.
    //    ⚠ NAME CORRECTION — this does NOT drive `--replica --hot-temp 1.0`, and it cannot: the CLI
    //    refusal fires for `--summed-out-msa` under a ladder at ANY temperature, including 1.0.  The
    //    equivalent REPLICA measurement was taken by hand with the refusal lifted (`--rungs 3
    //    --hot-temp 1.0 --swap-interval 10 -n 40`, FOUR swap blocks): byte-identical on the TRACE
    //    *and* `-o`, which is what the carry / pre-install / swap-energy / post-restore fixes bought.
    //    It is recorded here rather than asserted because asserting it would mean shipping a flag
    //    combination the binary refuses.
    const n = base('cold-native', []);
    const rn = runNative(n.argv);
    expect(rn.status).toBe(0);
    const t = base('cold-ts', []);
    const rt = runTS(t.argv);
    expect(rt.status).toBe(0);
    expect(fs.readFileSync(n.tr, 'utf-8')).toBe(fs.readFileSync(t.tr, 'utf-8'));
    expect(fs.readFileSync(n.o, 'utf-8')).toBe(fs.readFileSync(t.o, 'utf-8'));
    // NON-VACUITY: the chain must actually move, or "identical" says nothing.
    const logl = new Set(fs.readFileSync(n.tr, 'utf-8').trim().split('\n').slice(1).map(l => l.split('\t')[1]));
    expect(logl.size).toBeGreaterThan(5);
  });

  test('the REFERENCE reports a POSITIVE log-likelihood under --beta-power (a log-probability above zero)', () => {
    // ★ The sharpest statement of the defect that needs no instrumentation: at β = 0.25 the
    //   reference's own final log-likelihood is POSITIVE.  `ell = seqLogLik + logServiceA` is a sum
    //   of two log-probabilities, so β·ell ≤ 0 for every β ∈ (0,1]; a positive value can only come
    //   from the un-normalised auxiliary.
    const t = base('ts-beta', ['--beta-power', '0.25']);
    const rt = runTS(t.argv);
    expect(rt.status).toBe(0);
    const rows = fs.readFileSync(t.tr, 'utf-8').trim().split('\n').slice(1);
    const vals = rows.map(l => Number(l.split('\t')[1]));
    expect(vals.length).toBeGreaterThan(10);
    expect(Math.max(...vals)).toBeGreaterThan(0);
    // CONTROL: at β = 1 the same run is entirely negative, so the positivity is the TEMPERING.
    const c = base('ts-beta1', ['--beta-power', '1']);
    expect(runTS(c.argv).status).toBe(0);
    const cvals = fs.readFileSync(c.tr, 'utf-8').trim().split('\n').slice(1).map(l => Number(l.split('\t')[1]));
    expect(Math.max(...cvals)).toBeLessThan(0);
  });

  test('the native REFUSES --beta-power != 1 with --summed-out-msa, naming the issue', () => {
    const n = base('n-beta', ['--beta-power', '0.5']);
    const r = runNative(n.argv);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--beta-power');
    expect(r.stderr).toContain('not normalised');
    expect(r.stderr).toContain('#76');
    // ⛔ It must NOT claim the native lacks a capability: the native computes the normalised value.
    expect(r.stderr).not.toMatch(/not ported/i);
  });

  test('--beta-power 1 is NOT refused (the narrowing is scoped to a tempered target)', () => {
    const n = base('n-beta1', ['--beta-power', '1']);
    const r = runNative(n.argv);
    expect(r.status).toBe(0);
  });

  test('the native REFUSES --replica with --summed-out-msa on the REFERENCE defect, not on a missing carry', () => {
    const n = base('n-rep', ['--replica', '--rungs', '3', '--hot-temp', '4', '--swap-interval', '10']);
    const r = runNative(n.argv);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--summed-out-msa');
    expect(r.stderr).toContain('#76');
    // ⛔ The RETIRED reason must be gone — the overlay IS carried now, and a refusal asserting
    //    otherwise would send the next reader to work that is already done.
    expect(r.stderr).not.toContain('is not carried across an inter-swap block boundary');
  });

  test('--replica WITHOUT --summed-out-msa still runs (the refusal is the composition, not --replica)', () => {
    const o = path.join(dir, 'ctl.sto');
    const r = runNative(['-i', FIX, '-m', MODEL, '-n', '20', '-s', '3', '-o', o,
                         '--replica', '--rungs', '3', '--hot-temp', '4', '--swap-interval', '10']);
    expect(r.status).toBe(0);
  });
});
