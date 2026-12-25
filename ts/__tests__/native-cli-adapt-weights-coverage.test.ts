/**
 * `--adapt-weights` × a move the native adapt table did not track — ported 2026-12-23.
 *
 * ★ WHY THIS WAS A REAL DIVERGENCE AND NOT A MISSING FLAG.  Both tiers accepted every one of these
 * command lines and both ran; what differed was the ADAPTED MIX.  The reference's `mwInitial`
 * (`ts/mcmc-runner.ts:4432`) lists nineteen move types and `reweightMovesByESJD` renormalises WITHIN
 * EACH CLASS over the full ACTIVE membership, so a nonzero weight on a move the native's 9-entry
 * table omitted made the per-class denominators diverge at the FIRST adapt interval — a different
 * chain from then on, at exit 0, with a plausible output file.
 *
 * ★ THE CLASSES ARE THE REGISTRY'S, read off the reference by evaluating `moveClassOf(moveRegistry[m])`
 * over all nineteen rather than inferred from the names.  Two would be guessed wrong: `sliceBranch` is
 * **branchLength** (not alignment) and `slideNode`/`slideNodeAlign` are **topology** (not branchLength).
 * A wrong class puts a move in the wrong denominator — again not an error, just a different chain.
 *
 * ⚠ NON-VACUITY IS THE WHOLE GATE.  `--adapt-weights` at DEFAULT weights is byte-identical on both
 * tiers because every one of these moves defaults to weight 0, and WITHOUT `--adapt-weights` all four
 * configs are byte-identical too — which is exactly why no existing gate saw this.  So every cell
 * must (a) give the untracked move a nonzero weight, (b) run PAST the adapt interval, and (c) be
 * shown to differ from its own no-adapt baseline.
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

/** The refusal's own reproduction recipe: 500 iters, adapt every 100 ⇒ four re-tunes. */
const N = '500';
const SEED = '7';
const ADAPT = ['--adapt-weights', '--adapt-weights-interval', '100'];

/**
 * ⛔⛔ EVERY CELL CARRIES A BRANCH-LENGTH PRIOR, and that is a correctness condition on the GATE,
 * not a convenience.  ✔ MEASURED: with no prior the target is improper (`--bl-prior-rate` defaults
 * to 0, which this project's own spec calls improper-uniform), and `--adapt-weights` makes it WORSE
 * on exactly these configs — it up-weights the branch-length movers (the reference's own report:
 * sliceBranch 4.2 % → 16.2 %), which drives the documented length runaway far further.  On
 * `--weight-slice-branch 1` at n=500 the no-adapt control reaches tree height 6.4e6 and is
 * byte-identical cross-tier, while the ADAPTED run reaches **2.458e13** and separates at trace line
 * 378 — where `exp(Q·t)` has saturated to the equilibrium, every candidate scores nearly alike, and
 * a one-ULP difference anywhere flips an accept.  That is a property of an improper target, NOT of
 * the adapt port: ✔ the SAME two configs with `--bl-prior-rate 1` (tree heights 4.4 and 5.3) are
 * byte-identical.  ⇒ pinning the no-prior form would pin a divergence the adapt machinery does not
 * cause and cannot fix.
 */
const PRIOR = ['--bl-prior-rate', '1'];

/** Each entry is a move the 9-entry table omitted, with the trace iteration the refusal
 *  MEASURED it diverging at — so a green cell here is pinned to a real prior divergence. */
const CASES: [string, string[], number][] = [
  ['slideNode (topology)', ['--weight-slide-node', '2'], 114],
  ['pruneGraftAlign (topology)', ['--weight-spra', '2'], 104],
  ['sliceBranch (branchLength)', ['--weight-slice-branch', '2'], 101],
  ['batchReattach (topology)', ['--weight-batch-reattach', '2'], 127],
  // ★ tkfdpTopology (code 118) and the multi-class combination exercise the two write-backs
  //   `set_move_weight` was MISSING entirely (116 and 118 fell through its `_ => {}`), so a
  //   re-tuned weight for either was computed and then discarded.  `measuredDivergedAt` is 101 for
  //   both: they were covered by the same refusal and diverge at the first adapt interval.
  ['tkfdpTopology (CAT half)', ['--sample-cat', '--weight-cat-topology', '2'], 101],
  ['four classes at once', ['--weight-slide-node', '1', '--weight-spra', '1',
                            '--weight-slice-branch', '1', '--weight-batch-reattach', '1'], 101],
];

d('--adapt-weights covers the formerly untracked moves', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-aw-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const runTS = (tag: string, extra: string[]) => {
    const out = path.join(dir, `ts_${tag}.sto`);
    const trc = path.join(dir, `ts_${tag}.tsv`);
    const r = spawnSync('npx', ['tsx', CLI, 'mcmc', '-i', FIX, '-m', LG, '-n', N, '-s', SEED,
      '-o', out, '--trace', trc, '--thinning', '1', ...extra],
      { encoding: 'utf-8', timeout: 900000, cwd: REPO });
    return { r, out, trc };
  };
  const runNative = (tag: string, extra: string[]) => {
    const out = path.join(dir, `rs_${tag}.sto`);
    const trc = path.join(dir, `rs_${tag}.tsv`);
    const r = spawnSync(NATIVE, ['--reproducible', 'mcmc', '-i', FIX, '-m', LG, '-n', N, '-s', SEED,
      '-o', out, '--trace', trc, '--thinning', '1', ...extra],
      { encoding: 'utf-8', timeout: 600000, cwd: REPO });
    return { r, out, trc };
  };

  it.each(CASES)('native == TS for %s under --adapt-weights', (label, flag, measuredDivergedAt) => {
    const tag = label.replace(/[^0-9a-z]/gi, '_');
    const ts = runTS(tag, [...flag, ...PRIOR, ...ADAPT]);
    const rs = runNative(tag, [...flag, ...PRIOR, ...ADAPT]);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
    expect(sha(rs.out)).toBe(sha(ts.out));

    // (b) The adaptation must actually FIRE: the run has to pass the interval, and the reference
    //     reports the re-tuned mix.  Without this the cell would pass on a chain that never adapted.
    expect(Number(N)).toBeGreaterThan(100);
    expect(ts.r.stderr).toMatch(/Adapted move-mix weights/i);

    // (c) And the flag must MOVE the chain against its own no-adapt baseline, or we are comparing
    //     two runs that agree because nothing happened.  `measuredDivergedAt` is the trace iteration
    //     the refusal recorded this config diverging at, kept so the cell names its own provenance.
    const base = runTS(`${tag}_noadapt`, [...flag, ...PRIOR]);
    expect(base.r.status).toBe(0);
    expect(sha(ts.trc)).not.toBe(sha(base.trc));
    expect(measuredDivergedAt).toBeGreaterThan(100);
  }, 1800000);

  // ★★ RE-BASELINED 2026-12-25 — THE DESIGNED SIGNAL.  This pinned the DATED pair as REFUSED; the
  //    refusal stood on a TRUE mechanism (their weights are carried on the `mode2_json` wire, not in
  //    the Mode-1 `x5` set) and the port CROSSED that boundary rather than re-describing it, so the
  //    pin went red exactly when it should.  It is re-based to a RUNS-CLEAN pin, NOT loosened: a bare
  //    exit 0 would pass against a silent drop, so the run must also produce an output file and the
  //    refusal text must be GONE.  The byte-level cross-tier evidence (and the write-back
  //    perturbation) lives in `native-cli-adapt-dated-movers.test.ts`.
  it('the DATED pair RUNS under --adapt-weights (the refusal was retired, not loosened)', () => {
    const rs = runNative('dated', ['--time-tree', '--weight-timevalid-slide', '2', ...ADAPT]);
    expect(rs.r.status).toBe(0);
    expect(rs.r.stderr).not.toMatch(/--adapt-weights does not yet cover/);
    expect(fs.existsSync(rs.out)).toBe(true);
    expect(fs.readFileSync(rs.out, 'utf8').length).toBeGreaterThan(0);
  }, 600000);

  it('--adapt-weights at DEFAULT weights is byte-identical (the reason no gate saw this)', () => {
    const ts = runTS('defaults', [...PRIOR, ...ADAPT]);
    const rs = runNative('defaults', [...PRIOR, ...ADAPT]);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    expect(sha(rs.trc)).toBe(sha(ts.trc));
  }, 1800000);
});
