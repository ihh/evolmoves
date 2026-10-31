/**
 * The C-mixture `mix.weights` SEED — the 2026-10-30 canary, and the gate shape that let it live.
 *
 * THE DEFECT.  `rust/src/bin/evolmoves/model.rs load_cmixture_model_file` pushed the RAW `weight` field of
 * each `-m lg-cN.json` mixture component into the `--sample-cmixture` wire's `mix.weights`.  TS's
 * `mixtureParamsFromRateMatrix` (`ts/substmodels/cmixture.ts`) instead pushes
 * `BlockyRateMatrix.getClassWeight(c)` — the block's RECOMPUTED equilibrium mass `Σ_i eqmProbs[c·A+i]`,
 * where the ctor stored `eqmProbs[c·A+i] = w_c·π^(c)_i`.  Those agree only when a class's `rootprob` sums
 * to exactly 1.0 in f64; `lg-c10.json` sums to 0.9999999999999997…1.0000000000000007, so 8 of its 10
 * classes differed by 1–3 ULP, which propagated
 *   `mix.weights[c]` → `class_w = Σ_i w·π_i` → `logW_c = ln class_w` → `terms_c` → `logZmix` → `γ_c`
 *   → `classMass` → `Dirichlet(α+n)` → the accepted `cur_ll`
 * into a trace divergence of −1.42e-14 at iteration 12 of a DEFAULT `--sample-cmixture` run.
 *
 * ⛔ WHY NO GATE SAW IT.  The output history was BYTE-IDENTICAL in every divergent configuration — a
 * 1-ULP weight perturbs `ln w` by ~1e-16, i.e. ~0.01 ULP of a logL of magnitude ~76, so it flips an
 * accept only when a sum sits on a rounding boundary.  Every pre-existing cmixture gate compares `-o`
 * only (`native-cli-default-weights-parity`, `native-cli-cmixture-moves`), and
 * `native-cli-parity.test.ts`'s N9 case is a TWO-HOP whose both sides take the native loader.  So this
 * file compares the `--trace --thinning 1` TRACE, which is the only surface that can see it.
 *
 * ⛔ WHY THE FIX IS NOT IN THE LOADER.  Two TS conventions share that one loader and must not be
 * conflated (all three independent isolation passes proposed the loader edit; it regresses TKF-DP):
 *   - `--sample-cmixture` SEEDS the `mix.weights` slot via `mixtureParamsFromRateMatrix` ⇒ pre-folded
 *     (`CMixtureLoaded::seed_weights`);
 *   - `--sample-tkfdp` seeds NO slot — `columnCRPCap2Prior` reads `params.sub`, the matrix as loaded —
 *     so its wire weights stay RAW and `tkfdp_class_weight` applies `getClassWeight` once.
 * Pre-folding the TKF-DP path would apply the `Σπ≠1` factor TWICE, so the TKF-DP case below is a
 * REGRESSION GUARD on the raw convention, not decoration.
 *
 * Write-up: `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG_C10 = path.join(__dirname, '__data__', 'lg-c10.json');

/** The 4-taxon protein fixture (the `native-cli-default-weights-parity` one, lowercase-20-aa model). */
const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

/** Native MUST be spawned with `--reproducible`: the binary's DEFAULT is ExecMode::Throughput, whose
 *  reassociated kernels are deliberately NOT cross-tier bit-identical. */
const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });

/** Per-iteration `log_likelihood` column of a `--trace --thinning 1` file, as raw TEXT (never parsed to a
 *  number and re-printed — the comparison must be on the emitted decimal, which round-trips the f64). */
function logLColumn(file: string): string[] {
  const lines = fs.readFileSync(file, 'utf-8').trim().split('\n');
  return lines.slice(1).map((l) => l.split('\t')[1]);
}

/** Rows whose logL text differs, the first such iteration, and max |Δ| over the two columns. */
function traceDelta(natFile: string, tsFile: string) {
  const a = logLColumn(natFile);
  const b = logLColumn(tsFile);
  const n = Math.min(a.length, b.length);
  let rows = 0;
  let first = -1;
  let max = 0;
  for (let i = 0; i < n; i++) {
    if (a[i] !== b[i]) {
      rows++;
      if (first < 0) first = i + 1;
      max = Math.max(max, Math.abs(Number(a[i]) - Number(b[i])));
    }
  }
  return { rows, first, max, lenA: a.length, lenB: b.length };
}

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG_C10);

(ready ? describe : describe.skip)(
  `C-mixture mix.weights seed: native vs TS trace parity [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    let input: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cmixseed-'));
      input = path.join(dir, 'prot.sto');
      fs.writeFileSync(input, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
    });

    /** Run both tiers with the SAME flags; return trace/history comparisons + the TS stderr (the native
     *  prints NOTHING on a successful run, so non-vacuity has to be read off the TS side). */
    const pair = (tag: string, flags: string[]) => {
      const mk = (leg: string) => ({
        o: path.join(dir, `${tag}.${leg}.sto`),
        t: path.join(dir, `${tag}.${leg}.trace`),
      });
      const nat = mk('nat');
      const ts = mk('ts');
      const common = ['-i', input, '-m', LG_C10, '--sample-cmixture', '--thinning', '1', ...flags];
      const rn = runNative([...common, '--trace', nat.t, '-o', nat.o]);
      const rt = runTS([...common, '--trace', ts.t, '-o', ts.o]);
      expect({ tag, status: rn.status, stderr: rn.stderr.slice(0, 400) })
        .toEqual({ tag, status: 0, stderr: '' });
      expect({ tag, status: rt.status }).toEqual({ tag, status: 0 });
      return {
        delta: traceDelta(nat.t, ts.t),
        traceIdentical: fs.readFileSync(nat.t, 'utf-8') === fs.readFileSync(ts.t, 'utf-8'),
        historyIdentical: fs.readFileSync(nat.o, 'utf-8') === fs.readFileSync(ts.o, 'utf-8'),
        tsErr: rt.stderr,
      };
    };

    // ------------------------------------------------------------------ THE CANARY
    // `--sample-cmixture` at DEFAULT move weights (the documented invocation; `--weight-cmixture-weights`
    // and `--weight-cmixture-profiles` BOTH default to 1, so no `--weight-*` override is needed to make
    // the two mixture block-Gibbs movers live).  Pre-fix: 11 differing rows, first at iteration 12,
    // native -114.72678649126301 vs TS -114.72678649126303.
    test('DEFAULT weights, 40 iterations, seed 42 — the whole trace is byte-identical (maxΔlogL = 0.00e+0)', () => {
      const r = pair('canary', ['--iterations', '40', '--seed', '42']);
      expect(r.delta.lenA).toBe(r.delta.lenB);
      expect(r.delta.lenA).toBe(40);
      expect(r.delta.max).toBe(0);           // EXACTLY zero — not a tolerance
      expect(r.delta.rows).toBe(0);
      expect(r.delta.first).toBe(-1);
      expect(r.traceIdentical).toBe(true);   // every column, not just logL
      expect(r.historyIdentical).toBe(true);
      // Non-vacuity, read off TS (the native is silent on success): both mixture movers must have been
      // PROPOSED, else the seed this test exists to pin never reaches the E-step.
      expect(r.tsErr).toMatch(/mixWeightGibbs/);
      expect(r.tsErr).toMatch(/mixProfileGibbs/);
    }, 600000);

    // The canary at 40 iterations accepts 0 profile moves, so it pins the SEED but not the seed's
    // survival once π has moved off the file values.  200 iterations accepts several of each.
    test('DEFAULT weights, 200 iterations, seed 42 — still exactly 0 with ACCEPTED mixture moves', () => {
      const r = pair('long', ['--iterations', '200', '--seed', '42']);
      expect(r.delta.max).toBe(0);
      expect(r.delta.rows).toBe(0);
      expect(r.traceIdentical).toBe(true);
      expect(r.historyIdentical).toBe(true);
      // Non-vacuous in the way that matters: at least one mixture move was ACCEPTED (`n / m` with n > 0).
      const acc = /mixWeightGibbs\s+(\d+)\s*\/\s*(\d+)/.exec(r.tsErr);
      expect(acc).not.toBeNull();
      expect(Number(acc![1])).toBeGreaterThan(0);
    }, 600000);

    // The two movers in isolation.  `mixWeightGibbs` is the arm the canary's accepted move at iteration
    // 12 came from; `mixProfileGibbs` was the worst pre-fix case (121 differing rows over 200 iters).
    for (const [tag, w, p] of [
      ['weights-only', '1', '0'],
      ['profiles-only', '0', '1'],
    ] as const) {
      test(`${tag} block-Gibbs, 200 iterations — exactly 0`, () => {
        const r = pair(tag, ['--iterations', '200', '--seed', '42',
          '--weight-cmixture-weights', w, '--weight-cmixture-profiles', p]);
        expect(r.delta.max).toBe(0);
        expect(r.delta.rows).toBe(0);
        expect(r.traceIdentical).toBe(true);
      }, 600000);
    }
  },
);

/**
 * REGRESSION GUARD for the OTHER convention.  `--sample-tkfdp` reuses `load_cmixture_model_file` but must
 * receive the RAW file weights: TS `columnCRPCap2Prior` reads `params.sub` (the blocky as loaded) and
 * applies `getClassWeight` itself inside the native's `tkfdp_class_weight`.  Seeding the pre-folded
 * `seed_weights()` here would apply the `Σ_i π_i ≠ 1` factor TWICE.  This case is exactly 0 BEFORE and
 * AFTER the cmixture fix, and it is what makes the fix's scoping load-bearing rather than cosmetic.
 *
 * 4 iterations only: the cap-2 Potts partition peel costs ~1 s/iteration on this fixture at C=10.
 */
(ready ? describe : describe.skip)('TKF-DP keeps the RAW class-weight convention', () => {
  let dir: string;
  let input: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tkfdpseed-'));
    input = path.join(dir, 'prot.sto');
    fs.writeFileSync(input, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  test('--sample-tkfdp on the same lg-c10 model — trace byte-identical native vs TS', () => {
    const common = ['-i', input, '-m', LG_C10, '--sample-tkfdp', '--iterations', '4', '--seed', '42',
      '--thinning', '1'];
    const nt = path.join(dir, 'nat.trace');
    const no = path.join(dir, 'nat.sto');
    const tt = path.join(dir, 'ts.trace');
    const to = path.join(dir, 'ts.sto');
    const rn = runNative([...common, '--trace', nt, '-o', no]);
    const rt = runTS([...common, '--trace', tt, '-o', to]);
    // The native is silent on a successful cmixture run, but the TKF-DP owner emits informational
    // `note:` lines (the move-disable mirrors).  Those are display-only; anything else is a failure.
    const noise = rn.stderr.split('\n').filter((l) => l.trim() && !l.startsWith('note: '));
    expect({ status: rn.status, noise }).toEqual({ status: 0, noise: [] });
    expect(rt.status).toBe(0);
    const d = traceDelta(nt, tt);
    expect(d.max).toBe(0);
    expect(d.rows).toBe(0);
    expect(fs.readFileSync(nt, 'utf-8')).toBe(fs.readFileSync(tt, 'utf-8'));
    expect(fs.readFileSync(no, 'utf-8')).toBe(fs.readFileSync(to, 'utf-8'));
  }, 600000);
});

/**
 * ⚠ OPEN CANARY — a SECOND, INDEPENDENT C-mixture residual that the `mix.weights` seed fix does NOT
 * close.  Pinned here at its CURRENTLY MEASURED size so it cannot silently grow, and deliberately NOT
 * asserted to be zero.  It is present IDENTICALLY at the pre-fix binary, so the seed fix neither causes
 * nor worsens it.
 *
 * MEASURED SHAPE (seed 42, 60 iterations, 4-taxon protein, lg-c10):
 *   - TRIGGER is exactly `alignSubtree` (or `alignNode`) × `mixProfileGibbs`.  Each alone is exactly 0:
 *     realign with the mixture FROZEN (0 rows), `mixProfileGibbs` alone with every structural move zeroed
 *     (0 rows over 200 iterations with 5 ACCEPTED profile moves), `mixWeightGibbs` × realign (0),
 *     `mixExchGibbs` × realign (0, 60 realign accepts), `alignBranch` × profiles (0).
 *   - The first divergent iteration is 38, which a per-draw `--samples` dump identifies as an accepted
 *     SUBTREE REALIGNMENT; the per-class π had moved at iteration 16.  The realign at iteration 29 — also
 *     after that profile move — is clean, so it is a rounding-boundary crossing, not every realign.
 *   - Both tiers stay in exact LOCKSTEP: `tree_height` / `total_tree_length` / `alignment_length` /
 *     `tree_distance` / `alignment_distance` are bit-identical on EVERY row and the output history is
 *     byte-identical; only the carried `cur_ll` differs, by 1 ULP (1.42e-14 of ~76).
 *   - It is MASKED at default move weights: `branchSlide` and `reattachMtm` RECOMPUTE `cur_ll` and heal
 *     the drift, which is why the default-weights cases above are exactly 0 even at 600 iterations with
 *     accepted profile moves.  With `treeScale` or `alignBranch` instead, it AMPLIFIES through accept
 *     flips to 6.0e-08 / 1.9e-07, and to 2.3e-06 at seed 1 over 200 iterations.
 *   - `--no-cmixture-normalize` does NOT remove it, so the per-class unit-rate fold is not the seam.
 *
 * NOT YET ROOT-CAUSED.  The remaining candidates are the realign fold's `new_ll` evaluation under a
 * RESAMPLED per-class π — the profile-mixture proposal/emission seam (`block_log_exp_at`,
 * `rust/src/engine/align/kernels.rs`) and the triad / SampleMidpoint path that `alignBranch` does not
 * use.  Two false causes have already been retracted in this area; this one gets an open question rather
 * than a third guess.
 */
(ready ? describe : describe.skip)('OPEN CANARY: realign × mixProfileGibbs 1-ULP cur_ll residual', () => {
  let dir: string;
  let input: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cmixopen-'));
    input = path.join(dir, 'prot.sto');
    fs.writeFileSync(input, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  const ZERO_EXCEPT_ALIGN = [
    '--weight-scale', '0', '--weight-slide', '0', '--weight-branch', '0',
    '--weight-node', '0', '--weight-spra-pendant-mtm', '0', '--weight-align', '1',
  ];

  test('alignSubtree × mixProfileGibbs: still divergent, at its pinned size (NOT a tolerance — a record)', () => {
    const common = ['-i', input, '-m', LG_C10, '--sample-cmixture', '--iterations', '60',
      '--seed', '42', '--thinning', '1', ...ZERO_EXCEPT_ALIGN,
      '--weight-cmixture-weights', '0', '--weight-cmixture-profiles', '1'];
    const nt = path.join(dir, 'nat.trace');
    const no = path.join(dir, 'nat.sto');
    const tt = path.join(dir, 'ts.trace');
    const to = path.join(dir, 'ts.sto');
    const rn = runNative([...common, '--trace', nt, '-o', no]);
    const rt = runTS([...common, '--trace', tt, '-o', to]);
    expect(rn.status).toBe(0);
    expect(rt.status).toBe(0);
    const d = traceDelta(nt, tt);

    // The residual must not GROW: no more differing rows than measured, none starting EARLIER, and the
    // magnitude still at the 1-ULP scale rather than an accept-flip one (1.42e-14 as measured; the
    // amplified siblings reach 1e-07..1e-06, so this bound is the thing that would catch a widening).
    expect(d.rows).toBeLessThanOrEqual(19);
    expect(d.first).toBeGreaterThanOrEqual(38);
    expect(d.max).toBeLessThanOrEqual(1.5e-14);
    // ...and it must still be OPEN.  If THESE two fail (rows 0, max 0) the canary has been CLOSED — that
    // is good news: delete this whole describe block and move the config into the parity sweep above.
    expect(d.rows).toBeGreaterThan(0);
    expect(d.max).toBeGreaterThan(0);

    // The invariant that makes it a `cur_ll` seam and not a chain desync: the two tiers agree on the
    // STATE at every iteration, and on the final history byte-for-byte.
    const cols = (f: string) =>
      fs.readFileSync(f, 'utf-8').trim().split('\n').slice(1)
        .map((l) => { const c = l.split('\t'); return [c[2], c[3], c[4], c[5], c[6]].join('\t'); });
    expect(cols(nt)).toEqual(cols(tt));
    expect(fs.readFileSync(no, 'utf-8')).toBe(fs.readFileSync(to, 'utf-8'));

    // Non-vacuity off the TS side: both the realign and the profile move must have been ACCEPTED.
    const sub = /Subtree realignment\s+(\d+)\s*\/\s*(\d+)/.exec(rt.stderr);
    const prof = /mixProfileGibbs\s+(\d+)\s*\/\s*(\d+)/.exec(rt.stderr);
    expect(sub).not.toBeNull();
    expect(prof).not.toBeNull();
    expect(Number(sub![1])).toBeGreaterThan(0);
    expect(Number(prof![1])).toBeGreaterThan(0);
  }, 600000);
});
