/**
 * ★★ **W6.B `--adapt-weights` × the two DATED topology movers — the last members of the reference's
 * adapt membership (2026-12-25).**
 *
 * The 2026-12-23 batch brought `--adapt-weights` from 9 of the reference's 19 `mwInitial` move types
 * to 15, leaving `timeValidSlideMtm` (54) and `timeValidSlide` (55) refused BY NAME.  That refusal
 * stood on a TRUE mechanism, unlike most re-measured this session: their weights really are carried
 * on the `mode2_json` wire and really were absent from the Mode-1 `x5` set `EngineState::new` hands to
 * `parse_adapt`.  The fix is to cross that boundary, not to re-describe it.
 *
 * ⛔⛔ **WHAT MAKES THIS CELL SET WORTH MORE THAN ITS PARITY: ONE DATED MOVER CANNOT EXERCISE THE
 * ADAPTATION AT ALL.**  `reweightMovesByESJD` renormalises WITHIN EACH CLASS, so a class with a single
 * member hands that member the whole class total straight back — a no-op.  ✔ MEASURED on the
 * reference: `--time-tree` DISABLES `reattachMtm` / `treeScale` / `branchSlide`, so with only
 * `--weight-timevalid-slide` the topology class has exactly one member and the adapted mix reads
 * **15.4% → 15.4%**.  With BOTH dated movers it has two and the mix MOVES —
 * **13.3% → 14.6%** (MTM) and **13.3% → 12.1%** (single-MH).
 * ⇒ a gate built on the obvious single-flag config would be GREEN AGAINST A COMPLETELY DEAD
 * write-back, because there is no weight for `set_move_weight` to fail to write.  The both-movers cell
 * is the discriminating one; the single-mover cells are kept for the refusal lift and DECLARE that
 * they do not cover the renormalisation.
 *
 * ★ The port is three coupled sites, and the one that fails SILENTLY is the write-back: the re-tuned
 * weight is handed to `set_move_weight`, which must store it on the `Mode2State` the selection
 * actually reads (`match mode2 { Some(m2) if m2.ucln => (m2.w_time_valid_slide_mtm, …) }`).  Writing
 * anywhere else — or nowhere, the old `_ => {}` — computes the adapted mix and DISCARDS it, so the
 * chain runs a mix that is neither the reference's nor the un-adapted one.  That is the exact defect
 * the 2026-12-23 batch found for `batchReattach` / `tkfdpTopology`.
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

/** ⚠ `-n 500` with `--adapt-weights-interval 100`: the DEFAULT interval is 200, so a shorter chain or
 *  the default cadence would never reach a re-tune and every cell would be vacuous. */
const N = 500;
const MTM = 'Time-valid subtree-slide (time-tree MTM)';
const SMH = 'Time-valid subtree-slide (time-tree single-MH)';

type Cut = { tag: string; extra: string[]; adapt: boolean };

function run(tier: 'native' | 'ts', c: Cut, dir: string) {
  const tag = `${tier}-${c.tag}`;
  const trace = path.join(dir, `${tag}.tsv`);
  const out = path.join(dir, `${tag}.sto`);
  const args = ['-i', FIX, '-m', LG, '-n', String(N), '-s', '42', '--time-tree', '--yule',
    '--thinning', '1', ...c.extra,
    ...(c.adapt ? ['--adapt-weights', '--adapt-weights-interval', '100'] : []),
    '--trace', trace, '-o', out];
  const res = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 1_800_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  if (res.status !== 0) throw new Error(`${tier} ${tag} exited ${res.status}: ${res.stderr}`);
  return { trace: fs.readFileSync(trace), out: fs.readFileSync(out), stderr: res.stderr ?? '' };
}

/** `"  <label>  13.3% →  14.6%"` → `[13.3, 14.6]`, or null when the label is absent from the block. */
function adaptedPct(stderr: string, label: string): [number, number] | null {
  const block = /Adapted move-mix weights[^\n]*\n([\s\S]*?)(\n\n|\n[A-Z]|$)/.exec(stderr);
  if (!block) return null;
  for (const line of block[1].split('\n')) {
    if (!line.includes(label)) continue;
    const m = /([\d.]+)%\s*→\s*([\d.]+)%/.exec(line);
    if (m) return [Number(m[1]), Number(m[2])];
  }
  return null;
}

(ready ? describe : describe.skip)('--adapt-weights covers the two DATED topology movers', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'adaptdated-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  // ──────────────────────────────────────────────────────────────────────────────
  // ⛔ THE DISCRIMINATING CELL — both dated movers, so the topology class has TWO members and the
  //    within-class renormalisation has something to do.
  // ──────────────────────────────────────────────────────────────────────────────
  test('⛔ BOTH dated movers: byte-identical, and the adapted mix actually MOVES', () => {
    const cut: Cut = { tag: 'both', adapt: true,
      extra: ['--weight-timevalid-slide', '2', '--weight-timevalid-slide-mtm', '2'] };
    const n = run('native', cut, dir);
    const t = run('ts', cut, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);

    // NON-VACUITY 1 — the RE-TUNE fired and moved BOTH dated weights.  Without this the cell passes
    // against a write-back that stores nothing, since a discarded weight leaves the chain on the
    // initial mix and both tiers would still agree if the reference also never re-tuned.
    const mtm = adaptedPct(t.stderr, MTM);
    const smh = adaptedPct(t.stderr, SMH);
    expect(mtm).not.toBeNull();
    expect(smh).not.toBeNull();
    expect(mtm![1]).not.toBeCloseTo(mtm![0], 2);
    expect(smh![1]).not.toBeCloseTo(smh![0], 2);
    // They are renormalised WITHIN the class, so one rises as the other falls and the class total is
    // conserved.  ⚠ THE TOLERANCE IS THE RENDERING'S, NOT THE ARITHMETIC'S: these are percentages the
    // reference prints to ONE DECIMAL, so each of the four is already ±0.05 and a two-term sum can
    // drift by 0.1 with the underlying values conserved EXACTLY.  ✔ MEASURED here: 13.3+13.3 = 26.6
    // against 14.6+12.1 = 26.7.  My first version asserted `toBeCloseTo(..., 1)` (which demands
    // < 0.05) and failed on exactly that — the gate was right about the port and wrong about its own
    // arithmetic, which is the easier of the two to mistake for a regression.
    expect(Math.abs((mtm![0] + smh![0]) - (mtm![1] + smh![1]))).toBeLessThanOrEqual(0.11);

    // NON-VACUITY 2 — both movers actually PROPOSED, and the chain moved.
    expect(t.stderr).toContain(MTM);
    expect(t.stderr).toContain(SMH);
    const rows = n.trace.toString().trim().split('\n').slice(1);
    expect(rows.length).toBe(N);
    expect(new Set(rows.map((r) => r.split('\t')[1])).size).toBeGreaterThan(10);
  }, 3_600_000);

  // ──────────────────────────────────────────────────────────────────────────────
  // THE REFUSAL-LIFT CELLS.  Each used to exit 1.  ⚠ They are DECLARED not to cover the
  // renormalisation: with `--time-tree` disabling reattachMtm/treeScale/branchSlide, one dated mover
  // is ALONE in the topology class, and a one-member class renormalises to itself.  The cell PINS
  // that (initial% === final%) so nobody later reads it as covering the write-back.
  // ──────────────────────────────────────────────────────────────────────────────
  for (const [tag, flag, label] of [
    ['slide-only', '--weight-timevalid-slide', SMH],
    ['mtm-only', '--weight-timevalid-slide-mtm', MTM],
  ] as const) {
    test(`${tag}: refusal lifted, byte-identical (and DECLARED not to exercise the re-tune)`, () => {
      const cut: Cut = { tag, adapt: true, extra: [flag, '2'] };
      const n = run('native', cut, dir);
      const t = run('ts', cut, dir);
      expect(n.trace.equals(t.trace)).toBe(true);
      expect(n.out.equals(t.out)).toBe(true);
      expect(t.stderr).toContain(label);
      // ⛔ The DECLARED limit, asserted rather than asserted-about: alone in its class, the dated
      //    mover's share is returned unchanged.  If this ever STOPS holding, a second topology move
      //    has become active under --time-tree and this cell has silently become discriminating —
      //    which is a reason to re-read it, not to delete the assertion.
      const pct = adaptedPct(t.stderr, label);
      expect(pct).not.toBeNull();
      expect(pct![1]).toBeCloseTo(pct![0], 2);
    }, 3_600_000);
  }

  // ──────────────────────────────────────────────────────────────────────────────
  // THE CONTROLS.  (a) the same config WITHOUT --adapt-weights must agree, so any divergence above is
  // attributable to the adaptation and not to the dated movers themselves; (b) --adapt-weights at
  // DEFAULT weights (no dated mover active) must be byte-identical, which is what makes the two new
  // `parse_adapt` array entries provably inert rather than merely believed to be.
  // ──────────────────────────────────────────────────────────────────────────────
  test('CONTROL: both dated movers WITHOUT --adapt-weights are byte-identical', () => {
    const cut: Cut = { tag: 'both-noadapt', adapt: false,
      extra: ['--weight-timevalid-slide', '2', '--weight-timevalid-slide-mtm', '2'] };
    const n = run('native', cut, dir);
    const t = run('ts', cut, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);
    expect(t.stderr).not.toContain('Adapted move-mix weights');
  }, 3_600_000);

  test('CONTROL: --adapt-weights at DEFAULT weights (no dated mover) is byte-identical', () => {
    const cut: Cut = { tag: 'default-adapt', adapt: true, extra: [] };
    const n = run('native', cut, dir);
    const t = run('ts', cut, dir);
    expect(n.trace.equals(t.trace)).toBe(true);
    expect(n.out.equals(t.out)).toBe(true);
    // The dated movers default to weight 0, so they must NOT appear in the adapted block at all —
    // i.e. the new array entries were filtered out by `raw_m > 0.0`, which is the byte-neutrality
    // argument made observable.
    expect(adaptedPct(t.stderr, MTM)).toBeNull();
    expect(adaptedPct(t.stderr, SMH)).toBeNull();
  }, 3_600_000);
});
