/**
 * CO-9 / CO-6 faithfulness nits — flags that were either clap-rejected ("unexpected argument") or silently
 * inert now behave to the project standard:
 *  - --bmtr-defer-pendant  → graceful die (deferred-by-name: the RB deferred-pendant BMTR numeric is unported)
 *  - --weight-cat-topology → graceful die (deferred-by-name: the tkfdpTopology move is unported)
 *  - --snapshot-interval   → a LOUD stderr note (TS honours it; the native writes an end-of-run snapshot only),
 *                            NOT silently inert; the run still succeeds and the end snapshot is resumable.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 120000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-9/CO-6 faithfulness nits — graceful refusals + loud snapshot note', () => {
  let dir: string; let modelPath: string; let stoIn: string; let datesPath: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-nits-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    datesPath = path.join(dir, 'dates.tsv'); fs.writeFileSync(datesPath, 'A\t2020.5\nB\t2020.7\nC\t2021.0\nD\t2021.2\n');
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '20', '-o', o, ...extra];

  // ★★ BOTH RE-BASELINED 2026-12-26, and the red was the DESIGNED SIGNAL.  These were REFUSAL
  //    pins; `--bmtr-defer-pendant` (the M3b Rao-Blackwellised deferred-pendant variant) and the
  //    CAT half of `tkfdpTopology` were BOTH PORTED on 2026-12-20, and that commit did not re-run
  //    this tier, so the pair sat red at HEAD.
  //    ⛔ Moved, never loosened: each cell now requires the run to COMPLETE *and* to DIFFER from the
  //    same chain without the flag.  A port that accepted the flag and silently ignored it — the
  //    issue-#159 class, and the exact failure the ORIGINAL refusals existed to prevent — passes a
  //    bare exit-0 check and fails here.
  //    ⚠ The clap-arity half of the old claim is preserved implicitly: an `unexpected argument`
  //    would exit 2, which is neither 0 nor equal to the no-flag run.
  test('--bmtr-defer-pendant RUNS and MOVES the chain (the refusal was retired)', () => {
    const on = path.join(dir, 'a.sto'); const off = path.join(dir, 'a-off.sto');
    const r = runNative(base(on, ['--weight-batch-reattach', '1', '--bmtr-defer-pendant']));
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
    const b = runNative(base(off, ['--weight-batch-reattach', '1']));
    expect(b.status).toBe(0);
    expect(fs.readFileSync(on, 'utf-8')).not.toBe(fs.readFileSync(off, 'utf-8'));
  }, 300000);

  test('--weight-cat-topology > 0 RUNS and MOVES the chain (the refusal was retired)', () => {
    const on = path.join(dir, 'b.sto'); const off = path.join(dir, 'b-off.sto');
    const r = runNative(base(on, ['--sample-cat', '--weight-cat-topology', '1']));
    expect(r.status).toBe(0);
    expect(r.stderr).not.toContain('panicked at');
    const b = runNative(base(off, ['--sample-cat', '--weight-cat-topology', '0']));
    expect(b.status).toBe(0);
    expect(fs.readFileSync(on, 'utf-8')).not.toBe(fs.readFileSync(off, 'utf-8'));
  }, 300000);

  test('--weight-cat-topology 0 (default) does NOT trip the refusal (a plain --sample-cat run succeeds)', () => {
    const r = runNative(base(path.join(dir, 'c.sto'), ['--sample-cat', '--weight-cat-topology', '0']));
    expect(r.status).toBe(0);
  });

  // FBD sampled-ancestor toggle: the live TS CLI refuses --weight-fbd-sa > 0 under --fbd
  // (fbdSampledAncestorUnsupportedReason) — the dated move does not yet handle clock rates /
  // the removed node's alignment exactly.  The native binary must match (not run what TS refuses).
  test('--weight-fbd-sa > 0 under --fbd is refused (exit 1, TS-exact reason) — not run', () => {
    const r = runNative(['--input', stoIn, '--fbd', '--fbd-removal-prob', '0.5', '--weight-fbd-sa', '1',
      '--dates', datesPath, '--seed', '1', '--iterations', '5', '-o', path.join(dir, 'fbdsa.sto')]);
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('weight-fbd-sa');
    expect(r.stderr.toLowerCase()).toContain('not yet supported from the cli');
  });

  test('--fbd-removal-prob < 1 WITHOUT --weight-fbd-sa is accepted (sampled ancestors simply not proposed)', () => {
    const r = runNative(['--input', stoIn, '--fbd', '--fbd-removal-prob', '0.5',
      '--dates', datesPath, '--seed', '1', '--iterations', '5', '-o', path.join(dir, 'fbdrm.sto')]);
    expect(r.status).toBe(0);
  });

  test('--snapshot-interval < iterations emits a LOUD note (not silently inert) and the run still succeeds + end snapshot resumable', () => {
    const cp = path.join(dir, 'ck.json'); const out = path.join(dir, 'd.sto');
    const r = runNative(base(out, ['--checkpoint', cp, '--snapshot-interval', '5']));
    expect(r.status).toBe(0);                              // a note, NOT a refusal
    expect(r.stderr.toLowerCase()).toContain('snapshot-interval');
    expect(fs.existsSync(cp)).toBe(true);                  // the end-of-run snapshot IS written
    // and it resumes cleanly (continues for more iterations without error)
    const res = runNative(['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '20', '-o', path.join(dir, 'e.sto'), '--resume', cp]);
    expect(res.status).toBe(0);
  });
});
