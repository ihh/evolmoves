/**
 * ★★★ **`evolmoves init -m <profile-mixture>.json` — the WARM START on a site-class mixture, PORTED 2026-12-29.**
 *
 * The native refused this by name through `refuse_profile_mixture_dense_only`: the FSA pipeline consumes
 * ONE dense `(Q, π, λ, μ, r)` and a profile mixture is C per-class `(Q_c, π_c)` pairs.  ⛔ The reference
 * does not resolve that by carrying the mixture — it SUMMARISES it: `ts/cli/evolmoves.ts:2572` reads
 * `tkfParams.sub.getRepresentativeDense()`, the class-weighted average `Σ_c w_c·Q_c` with class-marginal
 * equilibrium `Σ_c w_c·π_c`.  Its own comment records why the indirection exists — reading
 * `sub.getMatrix()` directly *"returned the full (C·A) block-diagonal matrix … a size mismatch that
 * crashed `init -m lg-c10.json`"*.  So the port is that one summary, not a mixture-aware aligner.
 *
 * ⚠ **THIS IS A WARM START, NOT A LIKELIHOOD.**  The representative is a deliberately lossy summary used
 * to pick an initial alignment; `mcmc` then scores the real per-class mixture.  Matching the reference's
 * CHOICE of summary is the whole requirement, which is why the gate is byte-equality and not a bound.
 *
 * ⛔⛔ **THE FIXTURE IS LOAD-BEARING AND WAS CHOSEN BY MEASUREMENT.**  ✔ On a simple 20-column protein
 * fixture, `init -m lg-c10.json` and `init -m lg.json` produce the **IDENTICAL** alignment — so a cell
 * built there is satisfied by a port that silently fell back to single-class LG, which is exactly the
 * failure this gate exists to catch.  `init-aligner-discriminating.fa` DOES separate them, and the
 * separation is asserted below rather than assumed.
 *
 * ★ The ARITHMETIC is pinned separately and more strongly, in
 * `rust/src/bin/evolmoves/model.rs::representative_dense_tests`, against the reference's own printed
 * matrix — including the two cells proving that the port's TWO class-weight spellings (the recomputed
 * mass scaling `Q_c`, the declared weight building `π_avg`) are each required: swapping either for the
 * other moves a value by 1 ULP and the pin goes red.  *A function gate proves the arithmetic; this one
 * proves the wiring.*
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const DATA = path.join(REPO, 'ts', '__tests__', '__data__');
const DISC = path.join(DATA, 'init-aligner-discriminating.fa');
const LG = path.join(DATA, 'lg.json');
const MIXES = [10, 20, 30, 40, 50, 60].map((c) => [c, path.join(DATA, `lg-c${c}.json`)] as const);
const ready = fs.existsSync(NATIVE) && fs.existsSync(DISC) && fs.existsSync(LG)
  && MIXES.every(([, m]) => fs.existsSync(m));

(ready ? describe : describe.skip)('native init -m <profile-mixture>: the representative warm start', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-initmix-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const runN = (a: string[]) => spawnSync(NATIVE, a, { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  const runT = (a: string[]) => spawnSync('npx', ['tsx', CLI, ...a],
    { encoding: 'utf8', timeout: 900_000, cwd: REPO });

  /** Run both tiers on the same argv and return their output paths, asserting both exited 0 and wrote. */
  function bothTiers(tag: string, input: string, model: string, extra: string[] = []) {
    const n = path.join(dir, `n-${tag}.sto`);
    const t = path.join(dir, `t-${tag}.sto`);
    const argv = (o: string) => ['init', '-i', input, '-m', model, '-o', o, ...extra];
    const rn = runN(argv(n));
    const rt = runT(argv(t));
    // ⛔ exit-0-and-non-empty BEFORE comparing: `cmp` on two MISSING files reports them equal, which has
    //    produced confident false verdicts in this estate three times.
    expect([tag, rn.status, rn.stderr?.slice(0, 200)]).toEqual([tag, 0, rn.stderr?.slice(0, 200)]);
    expect([tag, rt.status]).toEqual([tag, 0]);
    expect(fs.statSync(n).size).toBeGreaterThan(0);
    expect(fs.statSync(t).size).toBeGreaterThan(0);
    return { n, t, rn, rt };
  }

  // ── 1. THE FIXTURE MUST SEPARATE THE MIXTURE FROM SINGLE-CLASS LG, or everything below is inert.
  test('the fixture DISCRIMINATES: the mixture representative gives a different MSA from single-class LG', () => {
    const mix = bothTiers('disc-c10', DISC, MIXES[0][1]);
    const lg = bothTiers('disc-lg', DISC, LG);
    const a = fs.readFileSync(mix.n);
    const b = fs.readFileSync(lg.n);
    expect(a.equals(b)).toBe(false);
    // ⇒ a port that ignored the `mixture` array and fell back to LG would FAIL the parity cells below.
    // ⚠ MEASURED: on a simple 20-column fixture these two are IDENTICAL, so this assertion is what
    //    makes the rest of the suite mean anything.
  });

  // ── 2. CROSS-TIER PARITY, over every shipped mixture size.
  for (const [c, model] of MIXES) {
    test(`lg-c${c}: native init == TS init byte-for-byte on the discriminating fixture`, () => {
      const { n, t } = bothTiers(`disc-c${c}`, DISC, model);
      expect(fs.readFileSync(n).equals(fs.readFileSync(t))).toBe(true);
    });
  }

  // ── 3. THE CLASS COUNT MUST REACH THE OUTPUT.
  test('C is not ignored: lg-c10 and lg-c60 give different alignments, and both match their own tier', () => {
    const c10 = fs.readFileSync(path.join(dir, 'n-disc-c10.sto'));
    const c60 = fs.readFileSync(path.join(dir, 'n-disc-c60.sto'));
    expect(c10.equals(c60)).toBe(false);
  });

  // ── 4. THE THREE ALIGNERS, since the representative feeds all of them.
  for (const aligner of ['viterbi-sl', 'fsa', 'profile-nj']) {
    test(`--aligner ${aligner}: native == TS on a profile mixture`, () => {
      const { n, t } = bothTiers(`al-${aligner}`, DISC, MIXES[0][1], ['--aligner', aligner]);
      expect(fs.readFileSync(n).equals(fs.readFileSync(t))).toBe(true);
    });
  }

  // ── 5. A DEGENERATE-RESIDUE input, the one case where the tolerant decode and the representative meet.
  test('a degenerate residue (X) in the input: native == TS on a profile mixture', () => {
    const fa = path.join(dir, 'degen.fa');
    fs.writeFileSync(fa, [
      '>A', 'kghvqdflvveimXsssdwgfvaalnmhhllgghk',
      '>B', 'qghvqdflmhdvdpesendwgvvelnmeyltdhhr',
      '>C', 'kghiqdflvvdimpsssdwgfvaalnmXhllgghk',
      '>D', 'qghvqeflmhevdpesendwgvvelnmeyltdhhr', '',
    ].join('\n'));
    const { n, t } = bothTiers('degen', fa, MIXES[0][1]);
    expect(fs.readFileSync(n).equals(fs.readFileSync(t))).toBe(true);
  });

  // ── 6. THE SIBLING CONSUMERS OF THE SAME REFUSAL ARE **NOT** LIFTED, and that is asserted so the
  //      lift cannot read as wider than it is.  ✔ MEASURED 2026-12-29: the reference RUNS
  //      `calibrate-weights -m lg-c10.json` at exit 0 (it reports `C_topology = 2`), so this is a real
  //      surviving gap and not a mirror.
  test('calibrate-weights -m <profile-mixture> is STILL refused by name (a surviving gap, not a mirror)', () => {
    const sto = path.join(REPO, 'rust', 'tests', 'golden', 'inputs', 'd2db68a981b9845b', 'mix4.sto');
    const r = runN(['calibrate-weights', '--input', sto, '-m', MIXES[0][1], '--seed', '1',
      '--grid', '1,2', '--iterations', '20']);
    expect(r.status).toBe(1);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.stderr).toContain('is a C-mixture profile-mixture model');
    expect(r.stderr).toContain('calibrate-weights');
    expect(r.stderr).toContain('Deferred-by-name');
  });
});
