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
const runNative = (a: string[]) => spawnSync(NATIVE, ['mcmc', ...a], { encoding: 'utf-8', timeout: 120000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-9/CO-6 faithfulness nits — graceful refusals + loud snapshot note', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-nits-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '20', '-o', o, ...extra];

  test('--bmtr-defer-pendant is refused with a graceful deferred-by-name message (exit 1, not a clap error)', () => {
    const r = runNative(base(path.join(dir, 'a.sto'), ['--weight-batch-reattach', '1', '--bmtr-defer-pendant']));
    expect(r.status).toBe(1);                              // exit 1 (graceful die), NOT clap's exit 2
    expect(r.stderr.toLowerCase()).toContain('bmtr-defer-pendant');
    expect(r.stderr.toLowerCase()).toContain('deferred-by-name');
  });

  test('--weight-cat-topology > 0 is refused with a graceful deferred-by-name message (exit 1)', () => {
    const r = runNative(base(path.join(dir, 'b.sto'), ['--sample-cat', '--weight-cat-topology', '1']));
    expect(r.status).toBe(1);
    expect(r.stderr.toLowerCase()).toContain('cat-topology');
    expect(r.stderr.toLowerCase()).toContain('deferred-by-name');
  });

  test('--weight-cat-topology 0 (default) does NOT trip the refusal (a plain --sample-cat run succeeds)', () => {
    const r = runNative(base(path.join(dir, 'c.sto'), ['--sample-cat', '--weight-cat-topology', '0']));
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
