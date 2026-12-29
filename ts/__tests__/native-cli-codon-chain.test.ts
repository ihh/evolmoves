/**
 * ★★★ **`mcmc -m <codon.json>` WITH NO CODON OWNER — the standalone fixed-codon-Q chain, PORTED 2026-12-28.**
 *
 * The native refused this by name until 2026-12-28, claiming *"the standalone fixed-codon-Q native path is
 * not yet ported"*.  ⛔ That was MEASURABLY FALSE: the chain was already there and only the guard stood in
 * front of it.  Two things were already in place —
 *   1. the A3 modelless exemption ran a fixed-codon-Q chain whenever `--alphabet codon` was given with no
 *      `-m` FILE (`build_modelless_params` synthesizes a real GY94 M0 Q), and
 *   2. the codon model loader already resolves a file to the same `(alphabet, q_row_major, pi)` triple the
 *      chain consumes.
 * — so the "missing path" was the predicate, not the code.
 *
 * ⚠ **THE PARITY LEG READS THE TRACE, NOT `-o`.**  A chain that scored a codon model wrongly can still write
 * a plausible alignment; this estate has measured `-o` blind to a 51-of-60-row trace divergence.  Every cell
 * compares the full `--trace --thinning 1` byte-for-byte AND `-o`.
 *
 * ⛔ **THE `calibrate-weights` SIBLING IS DELIBERATELY NOT LIFTED WITH IT**, and the last cell pins that.
 * Its guard cited THIS refusal as its root cause; with both lifted the mcmc chain agrees byte-for-byte while
 * `calibrate-weights` still diverges, so they are different blockers.  Port-debt I-33.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const FIXTURE = path.join(REPO, 'ts', '__tests__', '__data__', 'codon-x4.stk');
const CODON_MODEL = path.join(REPO, 'ts', '__tests__', '__data__', 'ecm-rest.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIXTURE) && fs.existsSync(CODON_MODEL);

(ready ? describe : describe.skip)('native mcmc -m <codon.json>: the standalone fixed-codon-Q chain', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-codon-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const argv = (out: string, seed: string, iters: string, extra: string[]) => [
    '--input', FIXTURE, '-m', CODON_MODEL, '--seed', seed, '--iterations', iters,
    '-o', out, '--trace', `${out}.tsv`, '--thinning', '1', ...extra,
  ];
  const runN = (a: string[]) => spawnSync(NATIVE, ['mcmc', '--reproducible', ...a],
    { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  const runT = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a],
    { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });

  const CASES: Array<[string, string, string, string[]]> = [
    ['plain-s1', '1', '60', []],
    ['plain-s7', '7', '60', []],
    ['long', '3', '200', []],
    ['gamma', '1', '60', ['--gamma', '4']],
    ['invariable', '1', '60', ['--invariable']],
    ['sample-indel', '1', '60', ['--sample-indel']],
    ['time-tree', '1', '60', ['--time-tree']],
    // ⛔ REALIGN-HEAVY, and it is the load-bearing cut: a codon chain whose SUBSTITUTION model were wrong
    //    could still agree while the alignment never moves.  Asserted below to move.
    ['realign', '11', '120', ['--weight-align', '4']],
  ];

  for (const [tag, seed, iters, extra] of CASES) {
    test(`${tag}: trace and -o byte-identical to the reference`, () => {
      const nOut = path.join(dir, `n-${tag}.sto`);
      const tOut = path.join(dir, `t-${tag}.sto`);
      const n = runN(argv(nOut, seed, iters, extra));
      const t = runT(argv(tOut, seed, iters, extra));
      expect([`${tag} native`, n.status]).toEqual([`${tag} native`, 0]);
      expect([`${tag} reference`, t.status]).toEqual([`${tag} reference`, 0]);
      // ⛔ exit-0-and-non-empty BEFORE comparing: `cmp` on two missing files reads as a PASS.
      for (const f of [`${nOut}.tsv`, `${tOut}.tsv`, nOut, tOut]) {
        expect([`${tag} ${path.basename(f)} non-empty`, fs.existsSync(f) && fs.statSync(f).size > 0])
          .toEqual([`${tag} ${path.basename(f)} non-empty`, true]);
      }
      expect([`${tag} trace`, fs.readFileSync(`${nOut}.tsv`, 'utf8')])
        .toEqual([`${tag} trace`, fs.readFileSync(`${tOut}.tsv`, 'utf8')]);
      expect([`${tag} -o`, fs.readFileSync(nOut, 'utf8')])
        .toEqual([`${tag} -o`, fs.readFileSync(tOut, 'utf8')]);
      // ⛔ NON-VACUITY: the chain must actually have moved.
      const rows = fs.readFileSync(`${nOut}.tsv`, 'utf8').trim().split('\n').slice(1);
      const distinctLL = new Set(rows.map((r) => r.split('\t')[1])).size;
      expect([`${tag} distinct logL`, distinctLL > 5]).toEqual([`${tag} distinct logL`, true]);
      if (tag === 'realign') {
        const distinctLen = new Set(rows.map((r) => r.split('\t')[4])).size;
        expect([`${tag} alignment moved`, distinctLen > 1]).toEqual([`${tag} alignment moved`, true]);
      }
    }, 1_800_000);
  }

  // ⛔ THE MODELLESS CONTROL: it ran before this port and must still run, byte-identical.  Without it a
  //    regression that broke the A3 exemption while fixing the `-m` path would pass every cell above.
  test('the MODELLESS codon path still runs and still matches', () => {
    const base = ['--input', FIXTURE, '--alphabet', 'codon', '--seed', '1', '--iterations', '60',
      '--thinning', '1'];
    const nOut = path.join(dir, 'ml-n.sto');
    const tOut = path.join(dir, 'ml-t.sto');
    const n = runN([...base, '-o', nOut, '--trace', `${nOut}.tsv`]);
    const t = runT([...base, '-o', tOut, '--trace', `${tOut}.tsv`]);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(`${nOut}.tsv`, 'utf8')).toEqual(fs.readFileSync(`${tOut}.tsv`, 'utf8'));
  }, 1_800_000);

  // ★★ THE SIBLING THAT IS **NOT** LIFTED.  `calibrate-weights` cited this refusal as its root cause; with
  //    both guards lifted the mcmc chain agrees byte-for-byte while calibrate-weights still diverges, so the
  //    root-causing was wrong and the two are different blockers.  ⛔ This cell exists so that lifting one
  //    does not silently read as licence to lift the other.
  test('calibrate-weights on a codon model is STILL refused, and no longer blames this chain', () => {
    const r = spawnSync(NATIVE, ['calibrate-weights', '--reproducible', '-i', FIXTURE, '-m', CODON_MODEL,
      '--seed', '1', '--grid', '1', '--iterations', '20'], { encoding: 'utf8', timeout: 600_000, cwd: REPO });
    expect(r.status).toBe(1);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain('calibrate-weights on a codon model');
    // ⛔ the RETIRED root-cause must be gone as a CLAIM.  ⚠ The message quotes it in order to retire it, so
    //    the needle is the retraction, not the absence of the phrase.
    expect(r.stderr).toContain('ROOT CAUSE IS NOT THE ONE THIS MESSAGE USED TO GIVE');
    expect(r.stderr).toContain('the codon mcmc CHAIN are both ported');
  }, 600_000);
});
