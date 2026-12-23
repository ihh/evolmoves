/**
 * F5.10 `--tabulate-time-grid cMin:ratio:K` — the tabulated likelihood, ported 2026-12-23.
 *
 * ★ WHAT THE PORT IS, because it is much smaller than the row implied and a reader should know why.
 * The reference registers a `tabulatedLikelihood` term (`ts/substmodels/tabulated-likelihood.ts`)
 * whose two slots make `tkf92ParamsFromState` wrap `params.sub` in a `TabulatedRateMatrix` AND
 * populate `params.tkfProbsTabulation` on the SAME geometric grid, so both halves of the
 * time-dependent likelihood — substitution `exp(Q·t)` and indel α/β/γ(t) — are read off one
 * quantised `t`.  ⛔ `ts/run-analysis.ts:1232` hardcodes `mode: 'piecewise-constant'`, so the
 * piecewise-LINEAR branch of both tabulations is UNREACHABLE from either CLI; and under
 * piecewise-constant both tabulations return the EXACT value at the nearest grid point.
 * ⇒ the whole feature is "evaluate the time-dependent factors at `snap(t)`", which is why the port
 * is two one-line snaps (`compute_tkf_indel_logs`, `ReversibleExp::exp_at`) rather than two tables.
 *
 * ⚠ THE TIE RULE IS LOAD-BEARING and no byte comparison on a random fixture is likely to exercise
 * it: `nearestIndex` is `dLo <= dHi ? lo : lo + 1`, so an exactly-midway branch length snaps DOWN.
 * It is pinned directly in `numerics::time_grid`'s cargo tests, not here.
 *
 * ★★ THE NON-VACUITY LEG IS THE ONE THAT MATTERS.  A tabulated run that happened to snap every
 * branch length to where it already was would be byte-identical to the untabulated run, and then
 * "native == TS" would be green against a completely unimplemented flag — the shape this estate has
 * recorded for `--forward-memory-budget` (a budget larger than the matrix never binds) and for
 * `--adapt-weights` (inert below its own 100-iteration interval).  So every parity cell here also
 * requires the grid to MOVE the reference's own chain.
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const FIX = path.join(__dirname, '__data__', 'test.stk');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

const sha = (f: string) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);

/** The reference's own documented example spec. */
const SPEC = '1e-4:1.414:30';
const N = '60';
const SEED = '7';

d('--tabulate-time-grid: the F5.10 tabulated likelihood', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ttg-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const runTS = (tag: string, extra: string[]) => {
    const out = path.join(dir, `ts_${tag}.sto`);
    const trc = path.join(dir, `ts_${tag}.tsv`);
    const r = spawnSync('npx', ['tsx', CLI, 'mcmc', '-i', FIX, '-m', LG, '-n', N, '-s', SEED,
      '-o', out, '--trace', trc, '--thinning', '1', ...extra],
      { encoding: 'utf-8', timeout: 420000, cwd: REPO });
    return { r, out, trc };
  };
  const runNative = (tag: string, extra: string[]) => {
    const out = path.join(dir, `rs_${tag}.sto`);
    const trc = path.join(dir, `rs_${tag}.tsv`);
    const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', FIX, '-m', LG, '-n', N, '-s', SEED,
      '-o', out, '--trace', trc, '--thinning', '1', ...extra],
      { encoding: 'utf-8', timeout: 300000, cwd: REPO });
    return { r, out, trc };
  };

  // ── NON-VACUITY: the grid must bite, on the REFERENCE, before any parity cell means anything. ──
  it('the grid MOVES the reference chain (so the parity cells are not vacuous)', () => {
    const base = runTS('base', []);
    const tab = runTS('tab', ['--tabulate-time-grid', SPEC]);
    expect(base.r.status).toBe(0);
    expect(tab.r.status).toBe(0);
    expect(sha(tab.trc)).not.toBe(sha(base.trc));
    // And the reference SAYS it registered the approximator — the "sixth tell": an honoured flag
    // announces itself, so this also separates "tabulated" from "silently ignored".
    expect(tab.r.stderr).toMatch(/tabulated likelihood/i);
  }, 900000);

  // ── PARITY: the ported chain is the reference's chain, byte for byte. ────────────────────────
  it('native == TS byte-for-byte with the grid active', () => {
    const ts = runTS('ptab', ['--tabulate-time-grid', SPEC]);
    const rs = runNative('ptab', ['--tabulate-time-grid', SPEC]);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));
  }, 900000);

  // ── The default path must not move: `None` ⇒ `snap` is the identity. ─────────────────────────
  it('no flag ⇒ native == TS, and the native is unchanged by the port', () => {
    const ts = runTS('pbase', []);
    const rs = runNative('pbase', []);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));
  }, 900000);

  // ── COMPOSITIONS.  The mixture route is a DIFFERENT code path on both tiers — the reference's
  //    `TabulatedRateMatrix.expBlocks` computes the FULL interpolated matrix and SLICES it, where
  //    the native peels PER BLOCK — so "the single-class cell passes" says nothing about these.
  //    (That is this estate's own owner-composition lesson: an owner's own gate passing says
  //    nothing about its compositions.)  ✔ Measured MATCH on all four; pinned so it stays that way.
  it.each([
    ['gamma4', ['--gamma', '4']],
    ['invariable', ['--invariable']],
    ['gamma4-inv', ['--gamma', '4', '--invariable']],
    ['gtr', ['--gtr']],
  ])('native == TS with the grid active × %s', (tag, comp) => {
    const ts = runTS(`c_${tag}`, ['--tabulate-time-grid', SPEC, ...comp]);
    const rs = runNative(`c_${tag}`, ['--tabulate-time-grid', SPEC, ...comp]);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));
    // NON-VACUITY for this composition specifically: the grid must still bite with it active,
    // or the cell is comparing two untabulated chains that agree for an unrelated reason.
    const baseComp = runTS(`cb_${tag}`, comp);
    expect(baseComp.r.status).toBe(0);
    expect(sha(ts.trc)).not.toBe(sha(baseComp.trc));
  }, 900000);

  // ── The format refusal is SHARED, and it is why the row's first measurement misread it. ──────
  it('a malformed spec is refused by BOTH tiers on the same needle', () => {
    const ts = runTS('bad', ['--tabulate-time-grid', '8']);
    const rs = runNative('bad', ['--tabulate-time-grid', '8']);
    expect(ts.r.status).not.toBe(0);
    expect(rs.r.status).toBe(1);
    for (const err of [ts.r.stderr, rs.r.stderr]) {
      expect(err).toMatch(/--tabulate-time-grid expects/);
      expect(err).toMatch(/cMin:ratio:K/);
    }
    // ⛔ NOT a port gap: a value-shaped refusal on BOTH tiers is not a missing capability, and
    // reading one as evidence is exactly what mis-sized this row on its first measurement.
    expect(rs.r.stderr).not.toMatch(/not ported|deferred-by-name/);
  }, 600000);

  // ── The three domain guards.  Both tiers refuse and the MESSAGE is the reference's, but the
  //    SHAPES differ and the native is the better tier: the reference THROWS UNCAUGHT out of
  //    `makeGeometricGrid` (✔ measured: 21 stderr lines, 8 stack frames) where the native dies in
  //    one clean line.  That is the `--weight-timevalid-slide` shape, so the gate pins the shared
  //    needle AND the asymmetry, rather than a whole-stream equality that cannot hold.
  it.each([
    ['0:1.414:30', /makeGeometricGrid: cMin must be > 0/],
    ['1e-4:1:30', /makeGeometricGrid: ratio must be > 1/],
    ['1e-4:1.414:1', /makeGeometricGrid: K must be an integer/],
  ])('%s is refused by BOTH tiers, and only the reference throws', (spec, needle) => {
    const tag = spec.replace(/[^0-9a-z]/gi, '_');
    const ts = runTS(`dom_${tag}`, ['--tabulate-time-grid', spec]);
    const rs = runNative(`dom_${tag}`, ['--tabulate-time-grid', spec]);
    expect(ts.r.status).not.toBe(0);
    expect(rs.r.status).toBe(1);
    expect(ts.r.stderr).toMatch(needle);
    expect(rs.r.stderr).toMatch(needle);
    // ★ The asymmetry, asserted so it cannot be "tidied" into a mirrored throw: the reference
    // carries a Node stack trace here and the native must not.
    expect(ts.r.stderr).toMatch(/^\s+at /m);
    expect(rs.r.stderr).not.toMatch(/^\s+at /m);
  }, 600000);
});
