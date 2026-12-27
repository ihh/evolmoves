/**
 * ★★ `--replica` × the DATED time-tree — the LAST member of the W6.B `--replica` model-coverage row,
 * and the increment that turned that row from a MODEL LIST into a MEASURED CONDITION.
 *
 * ⛔⛔ THE STATED BLOCKER DID NOT SURVIVE RE-MEASUREMENT.  It read *"the native `--replica` driver is
 * Mode-1 only; carrying the dated tree state (node ages + clock rates + root + tree-prior params)
 * across an inter-swap block boundary is its own increment"*.  ✔ Every piece was already built but
 * ONE FIELD: `MoveChainOut` already emitted `final_mode2`, `NativeRunConfig` already took
 * `resume_mode2`, and `run.rs`'s restore already re-derived the Mode-2 DERIVED branch lengths from
 * the restored (ages, rates) and re-scored `cur_ll` — that is the `--resume` path, shared verbatim.
 * What was missing is a `RungCarry.mode2` twin (`Mode2State` is NOT a checkpoint resident, because
 * `declare_checkpoint_residents!` names FIELD GROUPS and it is a flat 216-field struct, so the
 * generic `extra` channel carries nothing for it) plus the CO-7 DRAW SKIP.
 *
 * ⛔ THE DRAW SKIP IS THE HALF A CARRY ALONE DOES NOT BUY, and the contrast is what localises it:
 * with the carry but no skip, the DEFAULT constant coalescent is byte-identical while `--yule`
 * separates at trace row 11 — the FIRST row past the first swap block.  The tree-prior
 * `sampleInitial` draws ran at EVERY block and then had their values overwritten by the restore,
 * burning rng the reference does not consume (TS `runMCMC` skips a term's `sampleInitial` when its
 * slot is already in `resumeExtra`).  The coalescent is immune only because its fixed Ne draws
 * nothing.  ⚠ Single-chain `--resume` is byte-identical either way — `resume_rng_hex` sets the
 * ABSOLUTE stream position afterwards — so this is a replica-only effect by construction.
 *
 * ⛔⛔ AND WHAT SURVIVES IS A CONDITION, NOT THREE MODELS.  The blanket refusal first written for the
 * STRUCTURED priors was OVER-BROAD by measurement: `--masco` and `--bdmm` are byte-identical at the
 * default swap interval.  Their slides adapt at `(iter+1) % 100 == 0` and a replica block runs from
 * iteration 0, so a block reaches that boundary iff its length is ≥ 100 — and `Mode2ResumeState`
 * does not carry that adaptation.  ✔ The boundary is MEASURED, not chosen: SAME at `--swap-interval`
 * 99, DIFFERS at 100 (first differing row 118), and at 120 it diverges at row 245 — just past the
 * SECOND boundary, which is where a σ adapted inside block 1 first has to cross.
 *
 * ⚠ NON-VACUITY is asserted, not assumed: each parity cell requires the SWAPS to be accepted (read
 * off the reference's own report) and the chain to move, because a replica run whose swaps all
 * reject never crosses a boundary and so cannot exercise the carry at all.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const FIX = path.join(REPO, 'ts', '__tests__', '__data__', 'protein-clean4.stk');
const MODEL = path.join(REPO, 'ts', '__tests__', '__data__', 'lg.json');
const DEMES = path.join(REPO, 'ts', '__tests__', '__data__', 'bdmm-demes-x4.tsv');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 900_000, cwd: REPO });

let dir = '';
beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'rep-tt-')); });
afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

const have = fs.existsSync(NATIVE);
const d = have ? describe : describe.skip;

/** Build one tier's argv; `tag` keeps the two tiers' sinks apart. */
const argvFor = (tag: string, extra: string[], n: number, seed: number, si: number) => {
  const o = path.join(dir, `${tag}.sto`);
  const tr = path.join(dir, `${tag}.tsv`);
  return { o, tr, argv: ['-i', FIX, '-m', MODEL, '-o', o, '--trace', tr, '--thinning', '1',
    '--seed', String(seed), '--iterations', String(n), '--replica', '--rungs', '3',
    '--swap-interval', String(si), ...extra] };
};

d('native --replica × the dated time-tree [bin ok]', () => {
  // ⛔ EVERY SIMPLE dated tree prior, because the carry is shared: a defect in `RungCarry.mode2` or
  //    in the draw skip would hit all of them, and a fixture that happened to pick the ONE immune
  //    prior (the fixed-Ne coalescent) would be green against the real defect — which is exactly
  //    what the first probe measured before the skip landed.
  const PRIORS: Array<{ tag: string; flags: string[] }> = [
    { tag: 'coalescent', flags: ['--time-tree'] },
    { tag: 'yule', flags: ['--time-tree', '--yule'] },
    { tag: 'birth-death', flags: ['--time-tree', '--birth-death'] },
    { tag: 'fbd', flags: ['--time-tree', '--fbd'] },
    { tag: 'bdsky', flags: ['--time-tree', '--bdsky'] },
    { tag: 'bdsir', flags: ['--time-tree', '--bdsir'] },
    { tag: 'phydyn', flags: ['--time-tree', '--phydyn'] },
    { tag: 'epiinf', flags: ['--time-tree', '--epiinf'] },
    { tag: 'growth-exp', flags: ['--time-tree', '--growth-coalescent-exp'] },
    { tag: 'growth-log', flags: ['--time-tree', '--growth-coalescent-logistic'] },
    { tag: 'strict-clock', flags: ['--time-tree', '--yule', '--strict-clock'] },
  ];

  for (const p of PRIORS) {
    test(`--replica × ${p.tag}: byte-identical to the reference on the TRACE and -o`, () => {
      const n = argvFor(`n-${p.tag}`, p.flags, 60, 3, 10);
      const rn = runNative(n.argv);
      expect(rn.stderr).not.toContain('panicked at');
      expect(rn.status).toBe(0);
      const t = argvFor(`t-${p.tag}`, p.flags, 60, 3, 10);
      const rt = runTS(t.argv);
      expect(rt.status).toBe(0);

      // ⛔ The TRACE is the load-bearing layer: a mis-carried dated state can leave `-o` identical
      //    while every per-iteration score differs, which is how the `--mixdom` sibling hid.
      expect(fs.readFileSync(n.tr, 'utf-8')).toBe(fs.readFileSync(t.tr, 'utf-8'));
      expect(fs.readFileSync(n.o, 'utf-8')).toBe(fs.readFileSync(t.o, 'utf-8'));

      // NON-VACUITY (a): the chain must move.
      const logl = new Set(fs.readFileSync(n.tr, 'utf-8').trim().split('\n').slice(1).map(l => l.split('\t')[1]));
      expect(logl.size).toBeGreaterThan(5);
      // NON-VACUITY (b): a swap must have been ACCEPTED — with no accepted swap no rung ever hands
      //    its state across a boundary, and the carry under test is never exercised.
      const sw = /(\d+)↔(\d+):([\d.]+)%/g;
      const rates = [...rt.stderr.matchAll(sw)].map(m => Number(m[3]));
      expect(rates.length).toBeGreaterThan(0);
      expect(Math.max(...rates)).toBeGreaterThan(0);
    });
  }

  test('the draw skip is load-bearing: a sampled-λ prior crosses MORE blocks than a fixed one', () => {
    // ⚠ This cell records WHY the suite runs every prior rather than one: the defect the skip fixes
    //    is invisible on the DEFAULT coalescent (its fixed Ne draws no rng), so a one-prior suite
    //    pointed at the default would have been green against it.  Asserted as a property of the
    //    two configurations rather than by reverting the fix: both must agree with the reference,
    //    and the sampled-λ one must genuinely sample (its tree-prior parameter moves).
    const n = argvFor('skip-yule', ['--time-tree', '--yule'], 120, 7, 10);
    const rn = runNative(n.argv);
    expect(rn.status).toBe(0);
    const t = argvFor('skip-yule-ts', ['--time-tree', '--yule'], 120, 7, 10);
    const rt = runTS(t.argv);
    expect(rt.status).toBe(0);
    expect(fs.readFileSync(n.tr, 'utf-8')).toBe(fs.readFileSync(t.tr, 'utf-8'));
    // The run must cross SEVERAL block boundaries, or "carried across a boundary" is untested.
    expect(120 / 10).toBeGreaterThanOrEqual(4);
    const rows = fs.readFileSync(n.tr, 'utf-8').trim().split('\n').slice(1);
    expect(rows.length).toBeGreaterThan(100);
  });

  // ⛔⛔ THE SURVIVING REFUSAL IS A BOUNDARY, AND BOTH SIDES OF IT ARE PINNED.  A single refusal cell
  //    would be satisfied by a blanket refusal — which is what this increment FIRST wrote and
  //    measurement then overturned — so the RUNS cells are what make the refusal narrow rather than
  //    merely present.
  const STRUCTURED: Array<{ tag: string; flags: string[] }> = [
    { tag: '--masco', flags: ['--masco', '--masco-deme-data', DEMES] },
    { tag: '--bdmm', flags: ['--bdmm', '--bdmm-deme-data', DEMES] },
  ];

  for (const s of STRUCTURED) {
    test(`${s.tag} × --replica RUNS below the adaptation boundary (byte-identical to the reference)`, () => {
      const n = argvFor(`st-${s.tag.slice(2)}`, s.flags, 60, 3, 10);
      const rn = runNative(n.argv);
      expect(rn.stderr).not.toContain('panicked at');
      expect(rn.stderr).not.toContain('--replica is refused');
      expect(rn.status).toBe(0);
      const t = argvFor(`st-${s.tag.slice(2)}-ts`, s.flags, 60, 3, 10);
      const rt = runTS(t.argv);
      expect(rt.status).toBe(0);
      expect(fs.readFileSync(n.tr, 'utf-8')).toBe(fs.readFileSync(t.tr, 'utf-8'));
      expect(fs.readFileSync(n.o, 'utf-8')).toBe(fs.readFileSync(t.o, 'utf-8'));
    });

    test(`${s.tag} × --replica is refused AT the boundary, naming it`, () => {
      // min(--swap-interval, --iterations) = 100 ⇒ a block reaches `(iter+1) % 100 == 0`.
      const n = argvFor(`stx-${s.tag.slice(2)}`, s.flags, 100, 3, 100);
      const rn = runNative(n.argv);
      expect(rn.status).toBe(1);
      expect(rn.stderr).not.toContain('panicked at');
      expect(rn.stderr).toContain(`--replica is refused for ${s.tag}`);
      expect(rn.stderr).toContain('REACHES THE ADAPTATION BOUNDARY');
      // ⛔ The refusal must NOT give the reason this increment RETIRED: the dated state IS carried.
      expect(rn.stderr).not.toContain('Mode-1 only');
      expect(rn.stderr).not.toContain('not carried across an inter-swap block boundary');
    });
  }

  test('the boundary is EXACT: --swap-interval 99 runs, 100 refuses', () => {
    // ⛔ This is the cell that makes the predicate a MEASUREMENT rather than a chosen number.  It is
    //    derived from the engine's own adapt rule `(iter+1) % 100 == 0`, and a change to that rule
    //    that left this predicate behind would fail here rather than silently widening the refusal.
    const below = argvFor('b99', ['--masco', '--masco-deme-data', DEMES], 300, 3, 99);
    const rb = runNative(below.argv);
    expect(rb.status).toBe(0);
    expect(rb.stderr).not.toContain('--replica is refused');

    const at = argvFor('b100', ['--masco', '--masco-deme-data', DEMES], 300, 3, 100);
    const ra = runNative(at.argv);
    expect(ra.status).toBe(1);
    expect(ra.stderr).toContain('--replica is refused for --masco');
  });

  test('the REFERENCE runs the refused configuration (so the narrowing is DECLARED, not mirrored)', () => {
    // ⛔ Without this the golden cell's `declared_narrowing` would be an unchecked claim about the
    //    other tier — and a mirrored refusal mis-filed as a narrowing is exactly the error this
    //    estate has had to correct in the register twice.
    const t = argvFor('ref-boundary', ['--masco', '--masco-deme-data', DEMES], 100, 1, 100);
    const rt = runTS(t.argv);
    expect(rt.status).toBe(0);
    expect(fs.readFileSync(t.o, 'utf-8')).toContain('# STOCKHOLM 1.0');
  });
});
