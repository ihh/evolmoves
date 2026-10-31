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
 * ⛔ THE SECOND CANARY, ALSO CLOSED (2026-10-30).  The seed fix left a separate 1-ULP residual that only
 * `alignSubtree`/`alignNode` × `mixProfileGibbs` could expose, and this file carried it for a day as an
 * `OPEN CANARY` describe pinned at its measured size.  Its cause was a DIFFERENT value with the same
 * shape — the float ASSOCIATION of the outside pass in `rust/src/kernels/holmes_rubin.rs
 * column_eig_contribs`, which folded `ov[a]` into the sibling-product accumulator where TS
 * `columnEigContribs` seeds that product at `1` and multiplies `ov[a]` in last.  The two differ as soon
 * as a node has TWO siblings, i.e. ≥3 induced children, which `chooseRoot`'s max-degree root produces on
 * every UNROOTED (degree-3) tree.  The OPEN describe is gone; its config plus the four amplified siblings
 * are now ordinary parity cells asserting EXACTLY 0 at the bottom of the sweep below.
 *
 * Write-ups: `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md` (the seed) and
 * `doc/findings/rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md` (the association).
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

    // ------------------------------------------------- THE REALIGN × mixProfileGibbs CANARY (CLOSED)
    // The SECOND, independent residual this file carried as an `OPEN CANARY` describe until 2026-10-30.
    // ROOT CAUSE: the outside pass of the mixture Holmes-Rubin E-step
    // (`rust/src/kernels/holmes_rubin.rs column_eig_contribs`) folded `ov[a]` INTO the sibling-product
    // accumulator, where TS `columnEigContribs` builds the sibling product from `1` and multiplies
    // `ov[a]` in last — a different f64 as soon as a node has TWO siblings, which `chooseRoot`'s
    // max-degree root gives on every UNROOTED (degree-3) tree.  The 1-ULP occupancy difference moved the
    // `Dirichlet(α+n)` profile draw and hence the carried `cur_ll`.
    // Write-up: `doc/findings/rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md`.
    //
    // These five cells are kept BECAUSE they amplify: the bare 60-iteration canary shows the defect at
    // 1 ULP (1.42e-14), but `treeScale` / `alignBranch` as the carrying companion push it to 6.0e-08 /
    // 1.9e-07 through accept flips, and seed 1 at 200 iterations to 2.3e-06.  At DEFAULT move weights
    // `branchSlide`/`reattachMtm` RECOMPUTE `cur_ll` and HEAL it, so the cases above cannot see it.
    // (The OPEN pin's separate lockstep-column assertion — `tree_height` / `total_tree_length` /
    // `alignment_length` / `tree_distance` / `alignment_distance` equal on every row — is SUBSUMED by
    // `traceIdentical`, which compares the whole file byte-for-byte.)
    const ZERO_EXCEPT = (live: string) => [
      '--weight-scale', live === 'scale' ? '1' : '0',
      '--weight-slide', '0',
      '--weight-branch', live === 'branch' ? '1' : '0',
      '--weight-node', live === 'node' ? '1' : '0',
      '--weight-spra-pendant-mtm', '0',
      '--weight-align', live === 'node' ? '0' : '1',
    ];
    const PROFILES_ONLY = ['--weight-cmixture-weights', '0', '--weight-cmixture-profiles', '1'];
    const SUBTREE = /Subtree realignment\s+(\d+)\s*\/\s*(\d+)/;
    const NODE = /Node realignment \(Redelings-Suchard\)\s+(\d+)\s*\/\s*(\d+)/;
    const PROFILE = /mixProfileGibbs\s+(\d+)\s*\/\s*(\d+)/;
    for (const cse of [
      // tag, flags, the realign-acceptance line that must be non-zero, pre-fix divergence
      { tag: 'as-prof', live: '', iters: '60', seed: '42', realign: SUBTREE, pre: '19 rows, first it 38, 1.42e-14' },
      { tag: 'an-prof', live: 'node', iters: '60', seed: '42', realign: NODE, pre: '1 row, first it 60, 1.42e-14' },
      { tag: 'as-prof-scale', live: 'scale', iters: '60', seed: '42', realign: SUBTREE, pre: '40 rows, first it 21, 6.0e-08' },
      { tag: 'as-prof-branch', live: 'branch', iters: '60', seed: '42', realign: SUBTREE, pre: '28 rows, first it 33, 1.9e-07' },
      { tag: 'as-prof-s1-200', live: '', iters: '200', seed: '1', realign: SUBTREE, pre: '193 rows, first it 8, 2.3e-06' },
    ] as const) {
      test(`realign × mixProfileGibbs [${cse.tag}] — exactly 0 (pre-fix: ${cse.pre})`, () => {
        const r = pair(cse.tag, ['--iterations', cse.iters, '--seed', cse.seed,
          ...ZERO_EXCEPT(cse.live), ...PROFILES_ONLY]);
        expect(r.delta.max).toBe(0);           // EXACTLY zero — not a tolerance
        expect(r.delta.rows).toBe(0);
        expect(r.delta.first).toBe(-1);
        expect(r.traceIdentical).toBe(true);   // every column, not just logL
        expect(r.historyIdentical).toBe(true);
        // Non-vacuity off the TS side (the native is silent on success): the realign AND the profile
        // move must each have been ACCEPTED, else neither half of the trigger pair ever fired.
        const realign = cse.realign.exec(r.tsErr);
        const prof = PROFILE.exec(r.tsErr);
        expect(realign).not.toBeNull();
        expect(prof).not.toBeNull();
        expect(Number(realign![1])).toBeGreaterThan(0);
        expect(Number(prof![1])).toBeGreaterThan(0);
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
