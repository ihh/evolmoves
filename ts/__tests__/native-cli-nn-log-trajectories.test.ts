/**
 * ★★ **`--nn-log-trajectories` — the EvolBrew-0D attachment-selection JSONL sink, ported
 * (2026-12-25).**
 *
 * The reference writes one versioned JSONL row per recorded FORWARD attachment selection
 * (`ts/nn-trajectory-logger.ts`), banking the training data the neural-proposal programme replays
 * offline.  The native refused it by name.  ✔ It is now byte-identical on three cuts.
 *
 * ⛔ **IT IS A PURE SINK, AND THAT IS MEASURED RATHER THAN ASSERTED** — with and without the flag the
 * full `--trace --thinning 1` AND `-o` are byte-identical on the reference, so the channel reads
 * only what the selection already computed (no rng, no re-scoring).  The cell below pins it on the
 * NATIVE tier too, because a port that perturbed the chain while matching the file would be worse
 * than one that wrote nothing.
 *
 * ★ **TWO DEFECTS THIS COMPARISON CAUGHT THAT READING COULD NOT, both pinned below.**
 *
 * **(1) The `iter` field is the RAW 0-BASED loop index.**  I first wrote `iter + 1`, on the evidence
 * that the reference's first row reads `"iter":1` — an inference that is equally consistent with
 * 1-based indexing and with the first RECORDED proposal simply happening at index 1, which is what
 * it was.  Every row was off by exactly one while `logHR`, `j`, `x`, `logWs` and `chosenIdx` matched
 * to the byte.  ⇒ read the MAPPING, not one value.
 *
 * **(2) A `BranchKey` IS AN INTERNAL ENCODING AND THE TWO TIERS' DIFFER.**  ✔ The same edge `(3,5)`
 * is **`12884901893`** natively (`tree.rs`: `(lo as u64) << 32 | hi`) and **`201326597`** on the
 * reference (`ts/tree.ts`: `lo * 2^26 + hi`, because a JS `number` is an f64 and a 32-bit shift
 * would leave the exact-integer range).  Both are correct; neither is a wire format.  ⛔ Nothing
 * warns — the native number is perfectly well-formed, so an offline replay would silently join on a
 * branch that does not exist.  The writer converts, and the cell below pins the ENCODING rather than
 * only the bytes, so a future tidy cannot quietly emit the native form.
 *
 * ⚠ **The reference's third refusal disjunct is UNREACHABLE here and is not copied blindly.**  It
 * refuses on `cfg.replica || families || useAsdsf`; natively bare `--auto` is already refused, and
 * both `--auto --target-ess` and `--replica --auto` leave `useAsdsf` false, so only the first two
 * can fire.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const PROT = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = [NATIVE, PROT, LG].every((p) => fs.existsSync(p));

type Leg = { rc: number; stderr: string; jsonl: string; trace: string; out: string };

function run(tier: 'native' | 'ts', tag: string, dir: string, n: string, seed: string, extra: string[] = [],
             withLog = true): Leg {
  const out = path.join(dir, `${tier}-${tag}.sto`);
  const trace = path.join(dir, `${tier}-${tag}.trace`);
  const jsonl = path.join(dir, `${tier}-${tag}.jsonl`);
  const args = ['-i', PROT, '-m', LG, '-o', out, '-n', n, '-s', seed, '--thinning', '1',
    '--trace', trace, ...(withLog ? ['--nn-log-trajectories', jsonl] : []), ...extra];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 1_800_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  return { rc: r.status ?? -1, stderr: r.stderr ?? '', jsonl, trace, out };
}
const lines = (p: string) => fs.readFileSync(p, 'utf8').split('\n').filter((l) => l.length > 0);
const same = (a: string, b: string) => fs.readFileSync(a).equals(fs.readFileSync(b));

/** The three cuts, each MEASURED non-vacuous (19 / 29 / 28 recorded selections). */
const CUTS: Array<{ tag: string; n: string; seed: string; extra: string[]; rows: number }> = [
  { tag: 'base', n: '60', seed: '42', extra: [], rows: 19 },
  { tag: 'long', n: '120', seed: '7', extra: [], rows: 29 },
  { tag: 'gtr', n: '80', seed: '11', extra: ['--gtr'], rows: 28 },
];

(ready ? describe : describe.skip)('--nn-log-trajectories: the attachment-selection sink, native == reference', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nnlog-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  for (const c of CUTS) {
    test(`${c.tag}: the JSONL is byte-identical, and non-vacuously so`, () => {
      const n = run('native', c.tag, dir, c.n, c.seed, c.extra);
      const t = run('ts', c.tag, dir, c.n, c.seed, c.extra);
      expect(n.rc).toBe(0);
      expect(t.rc).toBe(0);
      // ⛔ NON-VACUITY FIRST: two empty files compare equal.  The measured row count is pinned so a
      //    silently-empty sink fails here rather than passing the byte comparison below.
      expect(lines(t.jsonl).length).toBe(c.rows);
      expect(lines(n.jsonl).length).toBe(c.rows);
      expect(same(n.jsonl, t.jsonl)).toBe(true);
    }, 1_800_000);
  }

  test('the row carries the REFERENCE’s BranchKey encoding, not the native one', () => {
    const t = run('ts', 'enc', dir, '60', '42');
    const n = run('native', 'enc', dir, '60', '42');
    expect(t.rc).toBe(0);
    expect(n.rc).toBe(0);
    const keys = lines(n.jsonl).flatMap((l) => JSON.parse(l).candBranches as number[]);
    expect(keys.length).toBeGreaterThan(0);
    // The reference packs `lo * 2^26 + hi` with both node ids below 2^26; the native packs
    // `lo << 32 | hi`.  On this 4-taxon fixture every node id is < 16, so the native form is
    // >= 2^32 for any non-trivial edge while the reference form stays far below it.  ⛔ Asserting
    // the ENCODING (not just equality with the reference file) is what stops a future tidy from
    // emitting the native key in BOTH legs of a comparison and still passing.
    for (const k of keys) {
      expect(Number.isSafeInteger(k)).toBe(true);
      expect(k).toBeLessThan(2 ** 32);
      const lo = Math.floor(k / 2 ** 26);
      const hi = k % 2 ** 26;
      expect(lo).toBeLessThan(64);
      expect(hi).toBeLessThan(64);
      expect(lo).toBeLessThanOrEqual(hi);
    }
  }, 1_800_000);

  test('the iteration index agrees with the reference, so no off-by-one survives', () => {
    const t = run('ts', 'iter', dir, '400', '3');
    const n = run('native', 'iter', dir, '400', '3');
    expect(t.rc).toBe(0);
    expect(n.rc).toBe(0);
    const it = (p: string) => lines(p).map((l) => JSON.parse(l).iter as number);
    // ⚠ This cell does NOT claim iteration 0 is present: whether the first iteration records a
    //   selection is a property of the FIXTURE (the reference's own first row reads `"iter":1`), and
    //   an assertion that it is would fail for a reason with nothing to do with the port — I wrote
    //   one and it did.  What IS fixture-independent is that the two tiers agree, which is exactly
    //   what the `+1` I first shipped broke, on every row at once.  The stamp's SENTINEL is tested
    //   directly in `engine::topology::attach::attach_rec_tests`.
    expect(Math.min(...it(n.jsonl))).toBe(Math.min(...it(t.jsonl)));
    expect(Math.max(...it(n.jsonl))).toBe(Math.max(...it(t.jsonl)));
    expect(same(n.jsonl, t.jsonl)).toBe(true);
  }, 1_800_000);

  test('it is a PURE SINK — enabling it moves no bit of the chain, on either tier', () => {
    for (const tier of ['native', 'ts'] as const) {
      const on = run(tier, 'sink-on', dir, '60', '42');
      const off = run(tier, 'sink-off', dir, '60', '42', [], false);
      expect(on.rc).toBe(0);
      expect(off.rc).toBe(0);
      expect(same(on.trace, off.trace)).toBe(true);
      expect(same(on.out, off.out)).toBe(true);
    }
  }, 1_800_000);

  test('the uniform attach policy WARNS rather than refusing, and records nothing', () => {
    const extra = ['--reattach-attach', 'uniform'];
    const n = run('native', 'uni', dir, '60', '42', extra);
    const t = run('ts', 'uni', dir, '60', '42', extra);
    // ⚠ WARN, not refuse: the run is legitimate and simply has no per-candidate selection logits.
    //   Saying so beats a silently empty file, which is why the reference warns and so does this.
    expect(n.rc).toBe(0);
    expect(t.rc).toBe(0);
    expect(n.stderr).toMatch(/records NO rows/);
    expect(t.stderr).toMatch(/records NO rows/);
    expect(lines(n.jsonl).length).toBe(0);
    expect(lines(t.jsonl).length).toBe(0);
  }, 1_800_000);

  test('a multi-chain path is REFUSED by both tiers, on a shared needle', () => {
    const extra = ['--replica', '--rungs', '2'];
    const n = run('native', 'rep', dir, '20', '42', extra);
    const t = run('ts', 'rep', dir, '20', '42', extra);
    expect(n.rc).not.toBe(0);
    expect(t.rc).not.toBe(0);
    expect(n.stderr).toMatch(/single-chain only/);
    expect(t.stderr).toMatch(/single-chain only/);
    // ⛔ The native message must NOT claim the flag is unported — it is, and a reader sent to port
    //    it would be sent to work that is already done.
    expect(n.stderr).not.toMatch(/not ported|deferred-by-name/);
  }, 1_800_000);

  test('the stderr count line matches the reference word for word', () => {
    const n = run('native', 'count', dir, '60', '42');
    const t = run('ts', 'count', dir, '60', '42');
    expect(n.rc).toBe(0);
    expect(t.rc).toBe(0);
    const strip = (s: string) => (s.match(/Wrote \d+ attachment-selection trajectory rows to /) ?? [''])[0];
    expect(strip(n.stderr)).toBe(strip(t.stderr));
    expect(strip(n.stderr)).not.toBe('');
  }, 1_800_000);
});
