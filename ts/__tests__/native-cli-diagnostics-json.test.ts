/**
 * ★★ **`--diagnostics-json` — the post-run move profile, ported (2026-12-25).**
 *
 * The reference writes `{samples, iterations, finalLogLikelihood, stopReason, moves[]}`, where
 * `moves[]` joins the acceptance counts with per-move WALL CLOCK and per-move TOPOLOGY JUMP.  The
 * native refused it by name because neither of those two channels existed.
 *
 * ⛔⛔ **THE TWO CHANNELS HAVE DIFFERENT SHAPES, AND THE WALL-CLOCK ONE CANNOT LIVE IN THE ENGINE.**
 * `engine/run.rs` states the kernel-clock firewall as an absolute, and the harder fact underneath is
 * the TARGET: the engine ships as the `wasm32-unknown-unknown` cdylib, where std has no monotonic
 * clock and this repo carries no shim.  So the timing goes through a BOUNDARY observer — the engine
 * calls `f(None)` before each move and `f(Some(code))` after, and the `[[bin]]` holds the clock,
 * exactly the seam `--max-seconds` already uses pointed the other way.  The RF/ESJD channel, which
 * reads no clock, stays in the engine where the pre- and post-move trees are visible.
 *
 * ⚠ **FOUR FIELDS ARE WALL CLOCK AND ARE DELIBERATELY NOT COMPARED**: `totalMs`, `acceptsPerSec`,
 * `esjdPerSec`, `rfJumpPerSec`.  A cross-tier byte comparison of this file is impossible BY
 * CONSTRUCTION, so the cells below compare the DETERMINISTIC fields and assert only the SHAPE of the
 * timing ones — the treatment `marginal-likelihood`'s `elapsedSec` already gets.  A porter aiming at
 * byte identity would be aiming at the wrong target.
 *
 * ★ **THE ROW ORDER IS THE REFERENCE'S HAND-WRITTEN `moveNames` LIST** (`ts/cli/evolmoves.ts:1970`),
 * not move-code order and not alphabetical, and two absences from it are FAITHFUL rather than
 * oversights: `termOperator` is not a builtin, and `tkfdpTopology` is missing from the reference's
 * own list — the REFERENCE DEFECT recorded as port-debt I-7, where a move taking 39 % of a run's
 * iterations is reported nowhere.  Emitting either would be a row the reference cannot produce.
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

/** The fields both tiers must agree on EXACTLY.  The four omitted ones are wall clock. */
const DETERMINISTIC = ['type', 'proposed', 'accepted', 'acceptRate', 'sumEsjd', 'topoChanges', 'sumRfJump'] as const;
const TIMING = ['totalMs', 'acceptsPerSec', 'esjdPerSec', 'rfJumpPerSec'] as const;

type Leg = { rc: number; stderr: string; json: string };

function run(tier: 'native' | 'ts', tag: string, dir: string, n: string, seed: string,
             extra: string[] = [], withFlag = true): Leg {
  const out = path.join(dir, `${tier}-${tag}.sto`);
  const json = path.join(dir, `${tier}-${tag}.json`);
  const args = ['-i', PROT, '-m', LG, '-o', out, '-n', n, '-s', seed,
    ...(withFlag ? ['--diagnostics-json', json] : []), ...extra];
  const r = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 1_800_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  return { rc: r.status ?? -1, stderr: r.stderr ?? '', json };
}
const read = (p: string) => JSON.parse(fs.readFileSync(p, 'utf8'));

/** The four cuts, each MEASURED non-vacuous in BOTH new channels. */
const CUTS: Array<{ tag: string; n: string; seed: string; extra: string[]; topo: number; rf: number }> = [
  { tag: 'base', n: '60', seed: '42', extra: [], topo: 9, rf: 18 },
  { tag: 'long', n: '150', seed: '7', extra: [], topo: 20, rf: 40 },
  { tag: 'gtr', n: '100', seed: '11', extra: ['--gtr'], topo: 19, rf: 38 },
  { tag: 'bmtr', n: '120', seed: '3', extra: ['--weight-batch-reattach', '6'], topo: 31, rf: 62 },
];

(ready ? describe : describe.skip)('--diagnostics-json: the move profile, native == reference', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'diagjson-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  for (const c of CUTS) {
    test(`${c.tag}: every deterministic field agrees, and the RF channel is non-vacuous`, () => {
      const n = run('native', c.tag, dir, c.n, c.seed, c.extra);
      const t = run('ts', c.tag, dir, c.n, c.seed, c.extra);
      expect(n.rc).toBe(0);
      expect(t.rc).toBe(0);
      const a = read(n.json);
      const b = read(t.json);

      expect(Object.keys(a)).toEqual(Object.keys(b));
      for (const k of ['samples', 'iterations', 'stopReason', 'finalLogLikelihood']) {
        expect(a[k]).toEqual(b[k]);
      }
      // The ROW ORDER is the reference's `moveNames`, so compare it as a sequence.
      expect(a.moves.map((m: { type: string }) => m.type))
        .toEqual(b.moves.map((m: { type: string }) => m.type));
      for (let i = 0; i < a.moves.length; i++) {
        for (const f of DETERMINISTIC) expect([f, a.moves[i][f]]).toEqual([f, b.moves[i][f]]);
      }
      // ⛔ NON-VACUITY, and it is the load-bearing leg: sumRfJump / topoChanges are the half the
      //   chain cannot reconstruct post hoc, so a run where no topology move is ACCEPTED would
      //   compare two files full of zeroes and prove nothing about the new channel.
      const topo = a.moves.reduce((s: number, m: { topoChanges: number }) => s + m.topoChanges, 0);
      const rf = a.moves.reduce((s: number, m: { sumRfJump: number }) => s + m.sumRfJump, 0);
      expect(topo).toBe(c.topo);
      expect(rf).toBe(c.rf);
      expect(a.moves.filter((m: { sumEsjd: number }) => m.sumEsjd > 0).length).toBeGreaterThan(2);
    }, 1_800_000);
  }

  test('the WALL-CLOCK fields are present and well-formed, and are not compared', () => {
    const n = run('native', 'shape', dir, '60', '42');
    expect(n.rc).toBe(0);
    const a = read(n.json);
    expect(a.moves.length).toBeGreaterThan(0);
    for (const m of a.moves) {
      for (const f of TIMING) {
        expect(typeof m[f]).toBe('number');
        expect(Number.isFinite(m[f])).toBe(true);
        expect(m[f]).toBeGreaterThanOrEqual(0);
      }
      // ⚠ Milliseconds are INTEGERS: the reference sums `Date.now()` differences, so a
      //   sub-millisecond move legitimately contributes 0 there too.
      expect(Number.isInteger(m.totalMs)).toBe(true);
    }
  }, 1_800_000);

  test('tkfdpTopology and termOperator never appear — the reference cannot emit them', () => {
    const n = run('native', 'rows', dir, '60', '42');
    expect(n.rc).toBe(0);
    const types = read(n.json).moves.map((m: { type: string }) => m.type);
    // ⛔ Port-debt I-7: the reference drives this report from a hand-written list that OMITS
    //   tkfdpTopology, so a run spending most of its iterations there reports nothing.  Emitting it
    //   would be a native-only row.  termOperator is not a builtin and never had one.
    expect(types).not.toContain('tkfdpTopology');
    expect(types).not.toContain('termOperator');
  }, 1_800_000);

  test('-q suppresses the file on BOTH tiers (FAITHFUL-NOT-OPTIMAL, reform row R-8)', () => {
    const n = run('native', 'quiet', dir, '60', '42', ['-q']);
    const t = run('ts', 'quiet', dir, '60', '42', ['-q']);
    expect(n.rc).toBe(0);
    expect(t.rc).toBe(0);
    // ⚠ Matching a behaviour we have MEASURED to be wrong: the reference's write sits inside its
    //   `if (!quiet)` acceptance-report block, so `-q` silently drops a file the user asked for.
    //   Queued for the post-retirement reform sweep; this cell pins the CURRENT agreement so the
    //   day it is fixed, it is fixed deliberately and on both sides of the comparison.
    expect(fs.existsSync(n.json)).toBe(false);
    expect(fs.existsSync(t.json)).toBe(false);
  }, 1_800_000);

  test('absent flag writes nothing and changes nothing', () => {
    const on = run('native', 'on', dir, '60', '42');
    const off = run('native', 'off', dir, '60', '42', [], false);
    expect(on.rc).toBe(0);
    expect(off.rc).toBe(0);
    expect(fs.existsSync(off.json)).toBe(false);
    const a = fs.readFileSync(path.join(dir, 'native-on.sto'));
    const b = fs.readFileSync(path.join(dir, 'native-off.sto'));
    expect(a.equals(b)).toBe(true);
  }, 1_800_000);
});
