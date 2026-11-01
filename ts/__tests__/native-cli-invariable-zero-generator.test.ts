/**
 * The +I INVARIANT-CLASS ZERO-GENERATOR canary (2026-10-31) — and the gate shape that let it live.
 *
 * THE DEFECT.  TS folds the `+I` (invariable-sites) class into `params.sub` as `buildZeroRateMatrix`
 * (`ts/tkf.ts`) — an identically-ZERO `DenseRateMatrix` — and then read its transition matrix through
 * the generic reversible eigensolve like any other generator.  With `Q ≡ 0` the symmetrised
 * `S = D^½ Q D^{−½}` is also `0`, so its eigen-reconstruction `P_sym` comes back EXACTLY `I`, and the
 * de-symmetrisation's final step
 *       `P_ii = d_inv_half[i] · P_sym_ii · d_half[i]  =  (1/√π_i) · 1 · √π_i`
 * degenerates into a `√π` multiply-divide ROUND-TRIP.  That is `1 − 2⁻⁵³` for every state whose `π_i`
 * makes the round-trip lossy in IEEE — 3 of 20 for the CLI's default protein model LG08 (states 9, 10,
 * 16) — so the +I class's LOG-transition diagonal was `−1.1102230246251565e-16` instead of exactly `0`.
 * It is t-INDEPENDENT (a property of `π`, not of the branch length) and it enters the invariable class's
 * CLV at every node of every column.
 *
 * The Rust engine never had it: `PeelSpec::block_rev(PeelBlock::Invariant)` returns `None`, and BOTH the
 * target peel (`build_felsenstein_params_spec`) and the carried-CLV attachment scorer
 * (`mixture_logexp_blockdiag`) write the EXACT identity instead.  So this was a TS-side rounding bug
 * against a quantity the spec fixes exactly (`exp(0·t) = I`), not a port gap; the fix is the
 * structurally-zero short-circuit in `DenseRateMatrix` (`ts/submat.ts`, `zeroGen`), covering BOTH
 * accessors — `logExpBlocks` for the Felsenstein peel and `exp`/`expBlocks` for the carried-CLV scorer.
 *
 * ⛔ WHY NO GATE SAW IT — two independent layers, both MEASURED.
 *
 *  (1) FIXTURE BLINDNESS.  The lossiness is a pure function of π, and every rate matrix in the
 *      1012-test `engine-logsub-parity` backstop has a π for which the round-trip is EXACT at every
 *      state: `protGtr` is uniform π = 1/20 (0 of 20 lossy) and `dnaGtr` is [.3,.2,.25,.25] (0 of 4).
 *      A hand-written "nice-π" generator cannot express a π-DEPENDENT float defect.  This is a new
 *      entry in this port's blindness catalogue, alongside two-hop legs (both sides the same Rust fn),
 *      one array fed to both sides, and `-o`-only assertions.
 *
 *  (2) SCALE BLINDNESS — the deeper one.  Fixing (1) is NOT sufficient: re-running
 *      `engine_log_sub_invariable` / `engine_log_sub_gamma` on LG08 over a (p_inv, α, K) grid reports
 *      maxErr = 0.00e+0 EVEN WITH THE FIX REVERTED.  A ~1e-16 perturbation of one `logSumExp` term is
 *      two orders of magnitude below 1 ULP of a column logL of magnitude ~70 (1.4e-14), so it rounds
 *      away.  NO DIRECT-VALUE LIKELIHOOD COMPARISON, on any fixture, can see this.  It becomes visible
 *      only once accept decisions AMPLIFY it over a chain — which is what this file does, and why the
 *      companion pin inside `engine-logsub-parity.test.ts` had to be bit-level on the log-transition
 *      MATRIX rather than on anything summed into it.
 *
 * So the gate is: the native binary vs `npx tsx ts/cli/evolmoves.ts mcmc`, SAME flags, DEFAULT move
 * weights (no `--weight-*` overrides at all), comparing the per-iteration `--trace --thinning 1` file
 * byte-for-byte AND the output history.  The three `--gtr`-family configs that were already exactly 0
 * are INCLUDED in the same describe, so a future change cannot close one mixture axis and open another.
 *
 * ⚠ THE HORIZON IS LOAD-BEARING.  Pre-fix, `--gtr --invariable` reads 0 differing rows at 200
 * iterations and 17 at 400; the full canary reads 0 at 60 iterations and 3 at 200.  Every cell below
 * therefore records its MEASURED pre-fix divergence, and the 400-iteration cells are the ones that
 * actually carry the gate — a 60- or 200-iteration window is a coverage artefact, not a pass.
 *
 * Native is spawned with `--reproducible` (the Audit/ledger tier); without it the binary runs
 * ExecMode::Throughput, whose reassociated kernels are deliberately NOT cross-tier bit-identical.
 *
 * Write-up: `doc/findings/invariant-class-zero-generator-expm-2026-10-31.md`.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { denseRateMatrixFromJSON } from '../submat';
import { buildBuiltInMatrix } from '../io/protein-matrices';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

/** The orchestrator's canary fixture (4-taxon, lowercase 20-aa rows ⇒ the modelless LG08 default). */
const NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const ROWS = ['A arndcqeghi', 'B ardcqeghik', 'C arndqeghik', 'D arndcqehik'].join('\n');
/** The same tree with GAPPED rows — the indel machinery live alongside the mixture. */
const GAP_ROWS = ['A arnd-qeghikl', 'B ar-dcqeghik-', 'C arndqe--ikln', 'D arndcq-hikl-'].join('\n');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 600000, cwd: REPO });

/** Rows whose TEXT differs anywhere, the first such iteration, and max |Δ| over the numeric columns.
 *  Compared as the EMITTED DECIMAL (never parsed and re-printed), which round-trips the f64. */
function traceDelta(natFile: string, tsFile: string) {
  const rows = (f: string) =>
    fs.readFileSync(f, 'utf-8').trim().split('\n').filter((l) => l.trim() && !l.startsWith('#'));
  const a = rows(natFile);
  const b = rows(tsFile);
  let diff = 0;
  let first = -1;
  let max = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    if (a[i] === b[i]) continue;
    diff++;
    if (first < 0) first = i;
    const ca = a[i].split('\t');
    const cb = b[i].split('\t');
    for (let k = 0; k < Math.min(ca.length, cb.length); k++) {
      if (ca[k] === cb[k]) continue;
      const d = Math.abs(Number(ca[k]) - Number(cb[k]));
      if (Number.isFinite(d)) max = Math.max(max, d);
    }
  }
  return { rows: diff, first, max, lenA: a.length, lenB: b.length };
}

const ready = fs.existsSync(NATIVE);

/** `tag`, the flags AFTER the shared `-i/--seed/--iterations/--thinning`, and the MEASURED pre-fix
 *  divergence at exactly this (fixture, seed, iterations) — so a regression says how big it used to be
 *  and a reader can tell a real pass from a short-window artefact. */
interface Cell {
  tag: string;
  flags: string[];
  seed: string;
  iters: string;
  gapped?: boolean;
  /** Does this config fold a ZERO block into `params.sub` (i.e. is it a `+I` config)? */
  invariable: boolean;
  pre: string;
}

const CELLS: Cell[] = [
  // ── THE CANARY (the conjunction the investigation started from) ────────────────────────────────
  { tag: 'gtr-I-G-s42-200', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '42', iters: '200',
    invariable: true, pre: '3 rows, first it 94, 1.42e-14' },
  { tag: 'gtr-I-G-s7-200', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '7', iters: '200',
    invariable: true, pre: '5 rows, first it 54, 1.42e-14' },
  { tag: 'gtr-I-G-s11-400', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '11', iters: '400',
    invariable: true, pre: '57 rows, first it 30, 1.42e-14' },
  { tag: 'gtr-I-G-s42-60', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '42', iters: '60',
    invariable: true, pre: '0 rows — a WINDOW ARTEFACT, not a pass (3 rows by iteration 200)' },
  // ── GAPPED fixture: the indel machinery live alongside the mixture ─────────────────────────────
  { tag: 'gap-gtr-I-G-s42-200', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '42', iters: '200',
    gapped: true, invariable: true, pre: '7 rows, first it 46, 1.42e-14' },
  { tag: 'gap-gtr-I-G-s7-200', flags: ['--gtr', '--invariable', '--gamma', '4'], seed: '7', iters: '200',
    gapped: true, invariable: true, pre: '11 rows, first it 17, 1.42e-14' },
  // ── ★ THE AXIS ISOLATION.  The discriminator is `p_inv > 0` ALONE: neither `--gtr` nor `--gamma`
  //    is needed.  `--invariable` on its own first diverges at iteration 3 — the single strongest
  //    cell in this file, and the one that refutes the original "+I × +Γ conjunction" framing.
  { tag: 'I-only-s42-400', flags: ['--invariable'], seed: '42', iters: '400',
    invariable: true, pre: '23 rows, first it 3, 1.42e-14' },
  { tag: 'I-G-no-gtr-s42-400', flags: ['--invariable', '--gamma', '4'], seed: '42', iters: '400',
    invariable: true, pre: '17 rows, first it 51, 1.42e-14' },
  { tag: 'gtr-I-s42-400', flags: ['--gtr', '--invariable'], seed: '42', iters: '400',
    invariable: true, pre: '17 rows, first it 226, 7.11e-15 (0 rows at 200 — a WINDOW ARTEFACT)' },
  { tag: 'gtr-I-s11-400', flags: ['--gtr', '--invariable'], seed: '11', iters: '400',
    invariable: true, pre: '113 rows, first it 102, 1.42e-14' },
  // ── THE CONTROLS.  No `+I` ⇒ no zero block is folded ⇒ the short-circuit is never taken ⇒ these
  //    were exactly 0 before the fix and MUST stay exactly 0.  Kept in the SAME describe so a
  //    future change cannot close the `+I` axis and open the `+Γ` / GTR / base one.
  { tag: 'ctl-gtr-s42-400', flags: ['--gtr'], seed: '42', iters: '400', invariable: false, pre: '0 rows (control)' },
  { tag: 'ctl-gtr-G-s42-400', flags: ['--gtr', '--gamma', '4'], seed: '42', iters: '400', invariable: false, pre: '0 rows (control)' },
  { tag: 'ctl-G-s42-400', flags: ['--gamma', '4'], seed: '42', iters: '400', invariable: false, pre: '0 rows (control)' },
  { tag: 'ctl-base-s42-200', flags: [], seed: '42', iters: '200', invariable: false, pre: '0 rows (control)' },
];

(ready ? describe : describe.skip)(
  `+I zero-generator: native vs TS trace parity at DEFAULT weights [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    let plain: string;
    let gapped: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-invzero-'));
      plain = path.join(dir, 'plain.sto');
      gapped = path.join(dir, 'gapped.sto');
      fs.writeFileSync(plain, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ROWS}\n//\n`);
      fs.writeFileSync(gapped, `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${GAP_ROWS}\n//\n`);
    });

    // ⛔ THE ANTI-BLINDNESS ASSERTION.  Every cell below runs the modelless protein default, LG08.  If
    // that model's π ever stopped having a lossy `(1/√π)·√π` state, this whole file would go silently
    // blind exactly the way `engine-logsub-parity`'s nice-π fixtures did — so assert the sensitivity
    // rather than assume it.
    test('fixture sensitivity: the default protein model (LG08) has lossy-√π states', () => {
      const pi = denseRateMatrixFromJSON(buildBuiltInMatrix('lg')).getEqmProbs();
      const lossy = pi
        .map((p, i) => [i, p] as const)
        .filter(([, p]) => { const s = Math.sqrt(p); return !Object.is((1 / s) * s, 1); })
        .map(([i]) => i);
      // eslint-disable-next-line no-console
      console.log(`[inv-zero] LG08 lossy-√π states = [${lossy.join(',')}] of ${pi.length}`);
      expect(lossy.length).toBeGreaterThan(0);
    });

    for (const cell of CELLS) {
      test(`${cell.tag} — trace + history byte-identical, maxΔ exactly 0 (pre-fix: ${cell.pre})`, () => {
        const nt = path.join(dir, `${cell.tag}.nat.trace`);
        const no = path.join(dir, `${cell.tag}.nat.sto`);
        const tt = path.join(dir, `${cell.tag}.ts.trace`);
        const to = path.join(dir, `${cell.tag}.ts.sto`);
        const common = [
          '-i', cell.gapped ? gapped : plain,
          '--seed', cell.seed, '--iterations', cell.iters, '--thinning', '1',
          ...cell.flags,
        ];
        const rn = runNative([...common, '--trace', nt, '-o', no]);
        const rt = runTS([...common, '--trace', tt, '-o', to]);
        // These cells are MODELLESS (the point: the default protein model is the lossy-π one), so the
        // native emits the informational `Auto-detected alphabet:` note.  That and `note: ` lines are
        // display-only; ANY other stderr output is a failure.
        const noise = rn.stderr.split('\n')
          .filter((l) => l.trim() && !/^(note: |Auto-detected alphabet: )/.test(l));
        expect({ tag: cell.tag, status: rn.status, noise }).toEqual({ tag: cell.tag, status: 0, noise: [] });
        expect({ tag: cell.tag, status: rt.status }).toEqual({ tag: cell.tag, status: 0 });

        const d = traceDelta(nt, tt);
        expect(d.lenA).toBe(d.lenB);
        expect(d.lenA).toBe(Number(cell.iters) + 1);   // iteration 0 .. N
        expect(d.max).toBe(0);                          // EXACTLY zero — not a tolerance
        expect(d.rows).toBe(0);
        expect(d.first).toBe(-1);
        expect(fs.readFileSync(nt, 'utf-8')).toBe(fs.readFileSync(tt, 'utf-8'));  // every column
        expect(fs.readFileSync(no, 'utf-8')).toBe(fs.readFileSync(to, 'utf-8'));  // -o too

        // ── NON-VACUITY, read off the TS side (the native is silent on success).
        // The chain must have actually run the default move set — if the movers were silently zeroed
        // the trace would be constant and "0 differing rows" would mean nothing.
        const sub = /Subtree realignment\s+(\d+)\s*\/\s*(\d+)/.exec(rt.stderr);
        expect(sub).not.toBeNull();
        expect(Number(sub![2])).toBeGreaterThan(0);     // alignSubtree PROPOSED at default weight
        // And for a `+I` cell the invariable class must be LIVE: `pInvSlide` is the mover that makes
        // p_inv wander, and p_inv > 0 is what folds the zero block this file exists to pin.
        if (cell.invariable) {
          const pin = /pInvSlide\s+(\d+)\s*\/\s*(\d+)/.exec(rt.stderr);
          expect(pin).not.toBeNull();
          expect(Number(pin![2])).toBeGreaterThan(0);   // proposed
          expect(Number(pin![1])).toBeGreaterThan(0);   // AND accepted ⇒ p_inv moved off its seed
        }
      }, 600000);
    }
  },
);
