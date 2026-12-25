/**
 * ★★ **`--auto` / `--chains` / `--asdsf` — a refusal narrowed on a MEASURED inertness matrix
 * (2026-12-25).**
 *
 * The native refused all three outright, on the ground that *"the native binary is single-chain"*.
 * ✔ That is true of the capability they CONFIGURE — the multi-chain ASDSF topology-convergence stop —
 * and false of two of the three configurations they are reachable in.  The reference computes
 *
 * ```
 *   autoMode  = cfg.auto || targetESS !== undefined
 *   useAsdsf  = autoMode && !cfg.replica && targetESS === undefined     // ts/cli/evolmoves.ts
 *   autoBurn  = (cfg.autoBurnIn || autoMode) && !useAsdsf
 * ```
 *
 * so the unported ASDSF arm is taken ONLY by a bare `--auto`.  With `--target-ess` the flag is
 * redundant (`autoMode` is already true); with `--replica` it collapses to `autoBurn`.
 *
 * ✔ **THE MEASURED MATRIX, taken on the reference alone before a line was changed:**
 * ```
 *   --auto --target-ess N          == --target-ess N alone        trace AND -o byte-identical
 *   --replica --auto               == --replica --auto-burn-in    trace byte-identical
 *   --chains 7 --asdsf 0.001 + either path                        byte-identical (both ignored)
 *   --auto alone                   ASDSF across max(2, chains||2) independent chains  → UNPORTED
 * ```
 *
 * ⛔ **THE `--replica` ROW IS THE ONE THAT NEEDED A BITING CUT, and my first probe of it was the
 * zero-cut vacuity trap.**  At `-n 120` the Geweke cut is legitimately **0**, so no-flag, `--auto` and
 * `--auto-burn-in` all produced the same 121-row trace and the honest reading would have been
 * *"`--auto` is inert under `--replica`"* — which is FALSE.  At `-n 40 -s 42` the cut is **19 of 41**
 * and the three separate: no-flag 41 rows, `--auto` 22, `--auto-burn-in` 22 and byte-identical to
 * `--auto`.  Every `--replica` cell here therefore runs at the measured biting cut and ASSERTS it.
 *
 * ⚠ **`--chains` / `--asdsf` STAY REFUSED UNCONDITIONALLY, and that is a posture call, not a gap.**
 * The reference reads `numChains` / `asdsfThreshold` only inside its `else if (useAsdsf)` arm, so
 * outside the ASDSF path it IGNORES them — a user who wrote `--chains 7` asked for seven chains and
 * would get one, on EITHER tier.  That is the shape `--shared-tree`-alone already refuses here:
 * refusing is the louder direction, and matching would mean running a chain whose flag did nothing
 * (issue #159).  The cells below pin BOTH halves — the native refusal, and the reference's inertness
 * that justifies it — so the posture cannot be mistaken for an unmeasured guess.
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

/**
 * The MEASURED biting-cut replica config.  ⛔ Do not "simplify" `n` upward: at n=120 the Geweke cut
 * is 0 and every cell below would pass against a binary that ignores `--auto` entirely.
 */
const REP = ['--replica', '--rungs', '2', '--swap-interval', '10'];
const REP_N = '40';
const REP_SEED = '42';
/** Measured on the reference at (REP, n=40, seed=42): 41 rows uncut, 22 after a cut of 19. */
const REP_ROWS_UNCUT = 41;
const REP_ROWS_CUT = 22;

type Leg = { rc: number; stderr: string; trace: string; out: string };

function run(tier: 'native' | 'ts', tag: string, extra: string[], dir: string, n: string, seed: string): Leg {
  const out = path.join(dir, `${tier}-${tag}.sto`);
  const trace = path.join(dir, `${tier}-${tag}.trace`);
  const args = ['-i', PROT, '-m', LG, '-o', out, '-n', n, '-s', seed, '--thinning', '1',
    '--trace', trace, ...extra];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 1_800_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  return { rc: r.status ?? -1, stderr: r.stderr ?? '', trace, out };
}
const rows = (p: string) => fs.readFileSync(p, 'utf8').split('\n').filter((l) => l.length > 0).length;
const same = (a: string, b: string) => fs.readFileSync(a).equals(fs.readFileSync(b));

(ready ? describe : describe.skip)('--auto: refused only where the ASDSF stop is actually reached', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'autohf-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  test('PREMISE: on the reference, --auto is INERT when --target-ess is given', () => {
    const plain = run('ts', 'p-plain', ['--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    const auto = run('ts', 'p-auto', ['--auto', '--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    expect(plain.rc).toBe(0);
    expect(auto.rc).toBe(0);
    expect(same(plain.trace, auto.trace)).toBe(true);
    expect(same(plain.out, auto.out)).toBe(true);
    // NON-VACUITY: the ESS stop must have FIRED, or this compares two full-length runs.
    expect(rows(plain.trace)).toBeLessThan(400);
  }, 3_600_000);

  test('PREMISE: on the reference, --chains / --asdsf are IGNORED outside the ASDSF path', () => {
    const plain = run('ts', 'c-plain', ['--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    const ck = run('ts', 'c-ck',
      ['--auto', '--chains', '7', '--asdsf', '0.001', '--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    expect(ck.rc).toBe(0);
    expect(same(plain.trace, ck.trace)).toBe(true);
    expect(same(plain.out, ck.out)).toBe(true);
  }, 3_600_000);

  test('PREMISE: under --replica, --auto IS --auto-burn-in — at a BITING cut', () => {
    const none = run('ts', 'r-none', REP, dir, REP_N, REP_SEED);
    const auto = run('ts', 'r-auto', [...REP, '--auto'], dir, REP_N, REP_SEED);
    const ab = run('ts', 'r-ab', [...REP, '--auto-burn-in'], dir, REP_N, REP_SEED);
    for (const l of [none, auto, ab]) expect(l.rc).toBe(0);
    // ⛔ THE PRECONDITION.  Without it all three agree at a zero cut and the test asserts nothing.
    expect(rows(none.trace)).toBe(REP_ROWS_UNCUT);
    expect(rows(auto.trace)).toBe(REP_ROWS_CUT);
    expect(same(auto.trace, ab.trace)).toBe(true);
    expect(same(none.trace, auto.trace)).toBe(false);
  }, 3_600_000);

  test('PARITY: native --auto --target-ess == the reference, byte for byte', () => {
    const n = run('native', 'x-auto', ['--auto', '--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    const t = run('ts', 'x-auto', ['--auto', '--target-ess', '20', '--ess-metric', 'logL'], dir, '400', '42');
    if (n.rc !== 0) throw new Error(`native exited ${n.rc}: ${n.stderr}`);
    expect(t.rc).toBe(0);
    expect(same(n.trace, t.trace)).toBe(true);
    expect(same(n.out, t.out)).toBe(true);
    expect(rows(n.trace)).toBeLessThan(400);
  }, 3_600_000);

  test('PARITY: native --replica --auto == the reference, at the biting cut', () => {
    const n = run('native', 'x-rauto', [...REP, '--auto'], dir, REP_N, REP_SEED);
    const t = run('ts', 'x-rauto', [...REP, '--auto'], dir, REP_N, REP_SEED);
    if (n.rc !== 0) throw new Error(`native exited ${n.rc}: ${n.stderr}`);
    expect(t.rc).toBe(0);
    expect(rows(n.trace)).toBe(REP_ROWS_CUT);
    expect(same(n.trace, t.trace)).toBe(true);
    expect(same(n.out, t.out)).toBe(true);
  }, 3_600_000);

  test('KEPT: a BARE --auto is refused by name, and the message says ASDSF', () => {
    const n = run('native', 'bare', ['--auto'], dir, '40', '42');
    expect(n.rc).toBe(1);
    // ⛔ Pinned on the MESSAGE, never the exit code.
    expect(n.stderr).toContain('ASDSF');
    expect(n.stderr).toContain('independent');
    // It must also say what DOES work, or the reader is sent to port something already ported.
    expect(n.stderr).toContain('--target-ess');
    expect(n.stderr).toContain('--replica');
  }, 600_000);

  test('KEPT: --chains / --asdsf are refused even WITH --target-ess, and say why', () => {
    for (const [flag, val] of [['--chains', '7'], ['--asdsf', '0.001']] as const) {
      const n = run('native', `k${flag}`, [flag, val, '--target-ess', '20'], dir, '40', '42');
      expect(n.rc).toBe(1);
      expect(n.stderr).toContain(flag);
      // ⛔ The refusal must state the measured fact that makes it a POSTURE and not a gap:
      //    the reference ignores the flag on this path too.
      expect(n.stderr).toContain('IGNORES');
    }
  }, 600_000);
});
