/**
 * N7 Batch-1a (S30 envelopes + S31 move-tuning + S35 BMTR): each newly-wired native `mcmc` config flag must
 * produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc` with the same flag — the engine is
 * already bit-identical-gated for these features (§X1-X3 envelopes, the move caps, BMTR MT=116); this proves
 * the native CLI threads flag → engine config exactly as TS run-analysis does.  Native→TS-CLI (both spawned).
 *
 * Flags covered: --band-width, --scale-bound, --pendant-sigma, --pendant-tries, --max-branch-length,
 * --max-internal-seq-len-ratio, --weight-batch-reattach (+--bmtr-candidates/-external/-reach/-no-realign),
 * --weight-slide-node + --slide-reach/--slide-decay, --weight-slice-branch + --slice-width/--slice-steps,
 * --minimal-realign-envelope + --no-realign-only-when-necessary (via --weight-spra), --local-envelope.
 * Plus the --forward-memory-budget refuse (deferred-by-name).  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

// Each case: extra flags that should change the trajectory (reattachMtm/align moves are default-on, so
// band/pendant/scale/caps all bite). byte-identity native==TS is the claim; nonVacuous flags additionally
// must differ from the default run (proves the flag is not silently ignored).
const CASES: Array<{ name: string; flags: string[]; nonVacuous?: boolean }> = [
  { name: 'band-width 6', flags: ['--band-width', '6'], nonVacuous: true },
  { name: 'scale-bound 0.5', flags: ['--scale-bound', '0.5'], nonVacuous: true },
  { name: 'pendant-sigma 2.0', flags: ['--pendant-sigma', '2.0'], nonVacuous: true },
  { name: 'pendant-tries 2', flags: ['--pendant-tries', '2'], nonVacuous: true },
  { name: 'max-internal-seq-len-ratio 3', flags: ['--max-internal-seq-len-ratio', '3'] },
  { name: 'BMTR weight+candidates', flags: ['--weight-batch-reattach', '2', '--bmtr-candidates', '8'], nonVacuous: true },
  { name: 'BMTR uniform + no-realign + reach', flags: ['--weight-batch-reattach', '2', '--bmtr-external', 'uniform', '--bmtr-no-realign', '--bmtr-reach', '3'], nonVacuous: true },
  { name: 'slideNode + slide-reach/decay', flags: ['--weight-slide-node', '3', '--slide-reach', '2', '--slide-decay', '0.8'], nonVacuous: true },
  { name: 'sliceBranch + slice-width/steps', flags: ['--weight-slice-branch', '3', '--slice-width', '2', '--slice-steps', '5'], nonVacuous: true },
  { name: 'SPRA + minimal-realign-envelope', flags: ['--weight-spra', '3', '--minimal-realign-envelope'], nonVacuous: true },
  { name: 'SPRA + no-realign-only-when-necessary', flags: ['--weight-spra', '3', '--no-realign-only-when-necessary'], nonVacuous: true },
  { name: 'alignSubtree + local-envelope', flags: ['--weight-align', '8', '--local-envelope'], nonVacuous: true },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`N7 Batch-1a tuning flags: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let stoIn: string; let defaultOut: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tuning-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    // Baseline (no extra flags) for the non-vacuity comparison.
    defaultOut = path.join(dir, 'default.sto');
    runNative(['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', defaultOut]);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];

  for (const c of CASES) {
    test(`${c.name}: native == TS byte-for-byte${c.nonVacuous ? ' + non-vacuous' : ''}`, () => {
      const tag = c.name.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const n = runNative(base(nOut, c.flags));
      const t = runTS(base(tOut, c.flags));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[tuning ${c.name}] native==ts: ${nB === tB}${c.nonVacuous ? ` | differs-from-default: ${nB !== fs.readFileSync(defaultOut, 'utf-8')}` : ''}`);
      expect(nB).toBe(tB);
      if (c.nonVacuous) expect(nB).not.toBe(fs.readFileSync(defaultOut, 'utf-8'));
    });
  }

  // ★ 2026-11-01 — THIS CELL USED TO BE A PARITY CLAIM, AND IT WAS VACUOUS BY ITS OWN ADMISSION.
  // It read `{ name: 'max-branch-length 1.5', flags: [...] }` with the comment "the cap may not bind in
  // 60 iters (non-vacuity not asserted)" — i.e. a cell that never fired the feature under test, which is
  // precisely why the reference's cap-reversion defect lived here undetected.  A parity claim whose
  // feature never fires asserts nothing; it is now a REFUSAL cell, pinned on the message.
  //
  // THE DEFECT the refusal names: `ts/mcmc-runner.ts` adopts the proposal's `newLL` at :4679 but applies
  // the length-cap reversion at :4715, which flips `accepted` without rolling `currentLL`/`currentPrior`
  // back — so after a cap-reverted treeScale/branchSlide TS scores every later accept against a state it
  // discarded.  The native restores both the lengths and `cur_ll`, so it is the CORRECT tier and must
  // NOT be changed to match.  The discriminating reproduction + the TS pin live in
  // `native-cli-tranche0-guards.test.ts` (mechanism J), so this file only pins the refusal.
  test('--max-branch-length <finite> is refused by name (the reference mis-carries its likelihood)', () => {
    const r = runNative(base(path.join(dir, 'mbl.sto'), ['--max-branch-length', '1.5']));
    expect(r.status).toBe(1);
    expect(r.stderr ?? '').toMatch(/--max-branch-length <finite>: the TypeScript reference MIS-CARRIES/);
  });

  // The SIBLING caps stay available: `treeScale`/`branchSlide` are the only movers that supply `newLL`,
  // and they change branch lengths not `seqLen`, so a seq cap cannot newly bind for them on a valid
  // initial state.  These two remain parity cells (`max-internal-seq-len-ratio` is already one above).
  test('--max-seq-length <finite> still runs, native == TS byte-for-byte', () => {
    const nOut = path.join(dir, 'n-msl.sto'); const tOut = path.join(dir, 't-msl.sto');
    const n = runNative(base(nOut, ['--max-seq-length', '40']));
    const t = runTS(base(tOut, ['--max-seq-length', '40']));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });

  test('--forward-memory-budget <finite> is refused (exit 1, deferred-by-name)', () => {
    const r = runNative(base(path.join(dir, 'fmb.sto'), ['--forward-memory-budget', '1000']));
    expect(r.status).toBe(1);
    expect((r.stderr ?? '').toLowerCase()).toContain('forward-memory-budget');
  });
});
