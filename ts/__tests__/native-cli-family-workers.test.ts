/**
 * ★★ **W6.B `--family-workers` — a D-C gap CLOSED by MEASUREMENT rather than by implementation (2026-12-21).**
 *
 * The flag sizes the reference's multi-family WORKER POOL.  The native driver maps families SERIALLY,
 * and the old refusal concluded there was "no pool to size".
 * ✔ MEASURED: the reference's per-family output is **BYTE-IDENTICAL at `--family-workers` 1, 2 and 3**
 * over a 3-family collection.  `family_seed` fixes each family's stream independently of scheduling,
 * so the flag changes WALL CLOCK and never the answer.  ⇒ refusing it rejected a command line whose
 * ANSWER the native reproduces exactly — a capability loss for no correctness gain.
 *
 * ⛔ **THIS IS NOT THE ISSUE-#159 SILENT-DROP CLASS, and the measurement is what separates them.**  A
 * silent drop is a flag that SHOULD change what happens and is ignored.  Here the flag cannot change
 * the answer on either tier, so honouring it serially is faithful — and the stderr note means a user
 * expecting a speed-up is TOLD, rather than left to infer it from a stopwatch.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

function run(tier: 'native' | 'ts', workers: number | null, stem: string) {
  const args = ['-i', FIX, '--families', FIX, '--families', FIX, '-m', LG, '-n', '20', '-s', '3',
    ...(workers === null ? [] : ['--family-workers', String(workers)]), '-o', stem];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  if (r.status !== 0) throw new Error(`${tier} workers=${workers} exited ${r.status}: ${r.stderr}`);
  // The families driver writes PER-FAMILY sinks `<stem minus ext>.fam<N>.sto`.
  const base = stem.replace(/\.sto$/, '');
  return [0, 1, 2].map((f) => fs.readFileSync(`${base}.fam${f}.sto`));
}

(ready ? describe : describe.skip)('--family-workers is honoured serially and matches the reference', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'famw-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  test('the REFERENCE is worker-count invariant — the premise this port rests on', () => {
    const w1 = run('ts', 1, path.join(dir, 'tw1.sto'));
    for (const w of [2, 3]) {
      const got = run('ts', w, path.join(dir, `tw${w}.sto`));
      for (let f = 0; f < 3; f++) expect(got[f].equals(w1[f])).toBe(true);
    }
    // NON-VACUITY: the three families must not be writing the same bytes, or "identical" is trivial.
    expect(w1[0].equals(w1[1])).toBe(false);
  }, 2_400_000);

  for (const w of [1, 2, 4]) {
    test(`--family-workers ${w}: native == the reference, family by family`, () => {
      const n = run('native', w, path.join(dir, `nw${w}.sto`));
      const t = run('ts', 1, path.join(dir, 'tbase.sto')); // worker-count invariant, proven above
      for (let f = 0; f < 3; f++) expect(n[f].equals(t[f])).toBe(true);
    }, 2_400_000);
  }

  test('a worker count of 0 is refused, and the flag needs --families', () => {
    const bad = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '--families', FIX, '-m', LG,
      '-n', '10', '-s', '3', '--family-workers', '0', '-o', path.join(dir, 'z.sto')],
      { encoding: 'utf8', timeout: 300_000 });
    expect(bad.status).toBe(1);
    expect(bad.stderr).toContain('--family-workers must be >= 1');

    const lone = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '-m', LG, '-n', '10', '-s', '3',
      '--family-workers', '2', '-o', path.join(dir, 'l.sto')], { encoding: 'utf8', timeout: 300_000 });
    expect(lone.status).toBe(1);
    expect(lone.stderr).toContain('no meaning without --families');
  }, 600_000);

  test('the serial-mapping NOTE is printed above 1 worker, and suppressed by -q', () => {
    // ⛔ The note is the whole reason honouring the flag is not a silent drop: a user expecting a
    //    speed-up is told.  If it ever stops printing, this cell says so.
    const argv = ['mcmc', '--reproducible', '-i', FIX, '--families', FIX, '-m', LG, '-n', '10', '-s', '3'];
    const noisy = spawnSync(NATIVE, [...argv, '--family-workers', '2', '-o', path.join(dir, 'n1.sto')],
      { encoding: 'utf8', timeout: 300_000 });
    expect(noisy.stderr).toContain('maps families SERIALLY');
    const one = spawnSync(NATIVE, [...argv, '--family-workers', '1', '-o', path.join(dir, 'n2.sto')],
      { encoding: 'utf8', timeout: 300_000 });
    expect(one.stderr).not.toContain('maps families SERIALLY'); // 1 worker IS serial — nothing to say
    const quiet = spawnSync(NATIVE, [...argv, '--family-workers', '2', '-q', '-o', path.join(dir, 'n3.sto')],
      { encoding: 'utf8', timeout: 300_000 });
    expect(quiet.stderr).not.toContain('maps families SERIALLY');
  }, 900_000);
});
