/**
 * ⛔⛔ **`js_number_to_string` was NOT JS `Number.toString`, and it reached `-o` (2026-12-25).**
 *
 * `rust/src/io/newick.rs` rendered every branch length with `format!("{}", x)` behind a function
 * NAMED `js_number_to_string`.  Rust's `Display` for f64 never uses exponent notation; JS's
 * `Number.prototype.toString()` switches to it **below 1e-6 and at/above 1e21**.  ✔ MEASURED:
 *
 * ```
 *   x         Rust `{}`                 JS toString()
 *   1e-6      0.000001                  0.000001                  same
 *   1e-7      0.0000001                 1e-7                      DIFFERS
 *   9.99e-8   0.0000000999              9.99e-8                   DIFFERS
 *   1e20      100000000000000000000     100000000000000000000     same
 *   1e21      1000000000000000000000    1e+21                     DIFFERS
 * ```
 *
 * ★ **LIVE, IN THE PRIMARY OUTPUT.**  `tree_to_newick` writes branch lengths through it and
 * `#=GF NH` is part of `-o`.  On `tiny-branch4.stk` a 1-iteration realign-only run gave
 *
 * ```
 *   native  #=GF NH ((A:0.00000001,B:0.3)P:0.2,C:0.25,D:0.4)R;
 *   ts      #=GF NH ((A:1e-8,B:0.3)P:0.2,C:0.25,D:0.4)R;
 * ```
 *
 * — both exit 0, `-o` DIFFERS.  Not a crash, not a refusal: two tiers writing different primary
 * output for the same input.
 *
 * ⚠ **WHY NO EXISTING GATE SAW IT, and the reason is the reusable part:** every cross-tier `-o`
 * fixture in this estate has branch lengths inside `[1e-6, 1e21)`, where the two renderings
 * COINCIDE.  That is the recorded "a nice-π fixture cannot express a π-dependent defect" class, one
 * datatype over — the defect is a function of the VALUE, and every fixture happened to hold values
 * on the agreeing side.  Hence the two committed fixtures here: one just OUTSIDE the window and one
 * exactly ON its inclusive boundary.
 *
 * ⛔ The boundary cell is not decoration.  `1e-6` must render `0.000001` (fixed) and `1e-7` must
 * render `1e-7` (exponent); an off-by-one in the ECMA-262 branch rule moves exactly one of them, and
 * only having both pins which side moved.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const TINY = path.join(D, 'tiny-branch4.stk');
const WINDOW = path.join(D, 'window-branch4.stk');
const LG = path.join(D, 'lg.json');
const ready = [NATIVE, TINY, WINDOW, LG].every((p) => fs.existsSync(p));

/** Realign-only: no mover may touch a branch LENGTH, so the rendered lengths are the fixture's. */
const FROZEN_LENGTHS = [
  '--weight-align', '1', '--weight-branch', '0', '--weight-node', '0',
  '--weight-spra-pendant-mtm', '0', '--weight-scale', '0', '--weight-slide', '0',
  '--weight-spra', '0', '--weight-nni', '0', '--weight-nnia', '0',
];

function run(tier: 'native' | 'ts', input: string, dir: string, tag: string) {
  const out = path.join(dir, `${tier}-${tag}.sto`);
  const args = ['-i', input, '-m', LG, '-o', out, '-n', '1', '-s', '42', ...FROZEN_LENGTHS];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  if (r.status !== 0) throw new Error(`${tier} ${tag} exited ${r.status}: ${r.stderr}`);
  const text = fs.readFileSync(out, 'utf8');
  const nh = text.split('\n').find((l) => l.startsWith('#=GF NH')) ?? '';
  return { out, text, nh };
}

(ready ? describe : describe.skip)('branch lengths outside [1e-6, 1e21) render identically on both tiers', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tinybr-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  test('a 1e-8 branch: native -o == the reference, byte for byte', () => {
    const n = run('native', TINY, dir, 'tiny');
    const t = run('ts', TINY, dir, 'tiny');
    // ⛔ NON-VACUITY FIRST: the reference must actually be in the EXPONENT regime here, or this
    //    cell is comparing two fixed-notation renderings and proves nothing about the defect.
    expect(t.nh).toContain('1e-8');
    expect(t.nh).not.toContain('0.00000001');
    expect(n.nh).toBe(t.nh);
    expect(fs.readFileSync(n.out).equals(fs.readFileSync(t.out))).toBe(true);
  }, 1_800_000);

  test('the BOUNDARY: 1e-6 is INSIDE the window and stays fixed-notation on both tiers', () => {
    const n = run('native', WINDOW, dir, 'win');
    const t = run('ts', WINDOW, dir, 'win');
    // ⛔ The inclusive boundary: 1e-6 renders FIXED on both tiers while 1e-7 renders EXPONENT.
    //    An off-by-one in the ECMA-262 branch rule moves exactly one of the two cells.
    expect(t.nh).toContain('0.000001');
    expect(t.nh).not.toContain('1e-6');
    expect(n.nh).toBe(t.nh);
    expect(fs.readFileSync(n.out).equals(fs.readFileSync(t.out))).toBe(true);
  }, 1_800_000);

  test('CONTROL: the two fixtures differ ONLY in that one branch length', () => {
    // Without this, "both cells pass" is satisfied by two fixtures that are secretly the same file.
    const a = fs.readFileSync(TINY, 'utf8').split('\n');
    const b = fs.readFileSync(WINDOW, 'utf8').split('\n');
    expect(a.length).toBe(b.length);
    const differing = a.map((l, i) => (l === b[i] ? -1 : i)).filter((i) => i >= 0);
    expect(differing.length).toBe(1);
    expect(a[differing[0]]).toContain('#=GF NH');
  });
});
