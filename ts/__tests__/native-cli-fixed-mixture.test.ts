/**
 * ★★★ **`mcmc -m <profile-mixture>.json` WITH NO MIXTURE-OWNER FLAG — the FIXED profile-mixture chain,
 * PORTED 2026-12-29.**
 *
 * The native refused this by name until 2026-12-29.  Its refusal said a fixed resident would *"fix the
 * TARGET and leave `alignNode` / `alignSubtree` / `reattachMtm` wrong"*, because `MixtureCfg` — the only
 * mixture the align/topology PROPOSAL machinery can carry — is a RATE mixture (one shared π) while
 * per-class π lives behind `PeelSpec::profile_mixture`.
 *
 * ⛔ **THE SEAM DESCRIPTION WAS TRUE AND THE CONCLUSION WAS FALSE.**  All three moves fire and ACCEPT with
 * counts matching the reference exactly, because **the reference does not reach that seam on this path
 * either** — its own proposal emission reads the blocky `params.sub`'s folded equilibrium.  Parity needs
 * the TARGET, which is what installing the same `CMixtureResident` with every mixture move weight ZEROED
 * supplies.  `--sample-cmixture` is the configuration that does reach the per-class proposal seam, and its
 * divergence stays pinned separately (port-debt I-23).
 *
 * ⚠ **THE PARITY LEG READS THE TRACE, NOT `-o`.**  A chain that scored a mixture wrongly can still write a
 * plausible alignment; this estate has measured `-o` blind to a 51-of-60-row trace divergence.
 *
 * ★★ **THE ACCEPTANCE-COUNT LEG DERIVES ITS OWED MOVE SET FROM THE REFERENCE'S OWN TABLE**, and that is
 * load-bearing rather than tidy: `reattachMtm` is legitimately ABSENT under `--time-tree` (Mode-2 disables
 * the Mode-1 topology movers), so a hardcoded three-move requirement FAILS there — measured, on its first
 * run.  The reference also NAMES its six dated movers individually where the native LUMPS them as
 * `termOperator`, so the map folds them and the gate compares the SUM.
 *
 * ★★ **AND ONE CELL PINS THAT THE MIXTURE STAYS FIXED.**  ✔ MEASURED: the reference's no-owner and
 * `--sample-cmixture` runs share trace rows 1 and 2 and first diverge at row 3 — so a port that silently
 * installed the mixture movers would pass any row-1 parity check and then drift.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const MIX = path.join(REPO, 'rust', 'tests', 'golden', 'inputs', 'd2db68a981b9845b', 'mix4.sto');
const C10 = path.join(REPO, 'rust', 'tests', 'golden', 'inputs', 'efa34662b2662ed6', 'lg-c10.json');
const PX = path.join(REPO, 'ts', '__tests__', '__data__', 'protein-x4.stk');
const ready = [NATIVE, MIX, C10, PX].every((f) => fs.existsSync(f));

/** The reference's DISPLAY name → the native `--move-stats` row.  Anything carrying a `.` (the dated and
 *  owner movers, e.g. `timeTreeMoves.timesScaling`) is LUMPED by the native as `termOperator`. */
const MOVE_NAMES: Record<string, string> = {
  'Subtree realignment': 'alignSubtree',
  'Branch realignment (Holmes-Bruno)': 'alignBranch',
  'Node realignment (Redelings-Suchard)': 'alignNode',
  'SPRA+pendant resample (MTM)': 'reattachMtm',
  'Tree scaling': 'treeScale',
  'Branch sliding': 'branchSlide',
};

/** Parse the reference's `Acceptance rates:` block into the NATIVE's row vocabulary, summing every
 *  lumped member into `termOperator`.  ⛔ Returns `{}` when the block is absent, which the caller must
 *  reject — an empty expectation is satisfied by every native table. */
function referenceTable(stderr: string): Record<string, { acc: number; prop: number }> {
  const out: Record<string, { acc: number; prop: number }> = {};
  const block = stderr.split('Acceptance rates:')[1];
  if (block === undefined) return out;
  for (const line of block.split('\n')) {
    const m = line.match(/^\s{2}(\S.*?)\s+(\d+)\s*\/\s*(\d+)\s+\(/);
    if (!m) continue;
    const key = MOVE_NAMES[m[1].trim()] ?? (m[1].includes('.') ? 'termOperator' : m[1].trim());
    const e = (out[key] ??= { acc: 0, prop: 0 });
    e.acc += Number(m[2]);
    e.prop += Number(m[3]);
  }
  return out;
}

function nativeTable(file: string): Record<string, { acc: number; prop: number }> {
  const out: Record<string, { acc: number; prop: number }> = {};
  for (const line of fs.readFileSync(file, 'utf8').trim().split('\n').slice(1)) {
    const [name, acc, prop] = line.split('\t');
    if (name === 'iterations') continue;
    out[name] = { acc: Number(acc), prop: Number(prop) };
  }
  return out;
}

(ready ? describe : describe.skip)('native mcmc -m <profile-mixture>: the FIXED chain', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-fixmix-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const runN = (a: string[]) => spawnSync(NATIVE, ['mcmc', '--reproducible', ...a],
    { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });
  const runT = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a],
    { encoding: 'utf8', timeout: 1_800_000, cwd: REPO });

  // ── 1. CROSS-TIER PARITY on the trace AND `-o`.
  // ⚠ THE SEED IS ITS OWN FIELD, not something `extra` may carry.  The first version of this table put
  //    `['--seed','7']` in `extra` on top of a fixed `--seed 1`, and clap exits **2** on the duplicate —
  //    three cells failed with a status that reads exactly like a refusal rather than an argv error.
  //    `[[an-invalid-probe-reads-as-the-answer]]`, in this file's own harness.
  const CASES: Array<[string, string, string, string, string, string[]]> = [
    ['plain-s1', MIX, C10, '1', '200', []],
    ['plain-s7', MIX, C10, '7', '200', []],
    // ⚠ The DEGENERATE-RESIDUE fixture: `protein-x4.stk` carries two `X` residues, which is the only cut
    //    in which the augmented observation table genuinely differs in width from the base one.  The
    //    `--final-target × --gamma` increment measured a PANIC reachable only on such a fixture.
    ['degenerate-X', PX, C10, '5', '120', []],
    // ⛔ REALIGN-HEAVY, and load-bearing: a mixture scored wrongly could still agree while the alignment
    //    never moves.  Asserted below to move.
    ['realign', MIX, C10, '11', '200', ['--weight-align', '4']],
    ['sample-indel', MIX, C10, '1', '120', ['--sample-indel']],
    ['time-tree', MIX, C10, '1', '120', ['--time-tree']],
  ];

  for (const [tag, input, model, seed, iters, extra] of CASES) {
    test(`${tag}: native == TS byte-for-byte on the per-iteration trace AND -o`, () => {
      const base = (p: string) => ['--input', input, '-m', model, '--seed', seed, '--iterations', iters,
        '-o', path.join(dir, `${p}-${tag}.sto`), '--trace', path.join(dir, `${p}-${tag}.tsv`),
        '--thinning', '1', ...extra];
      const n = runN([...base('n'), '--move-stats', path.join(dir, `n-${tag}.stats`)]);
      const t = runT(base('t'));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nt = fs.readFileSync(path.join(dir, `n-${tag}.tsv`));
      const tt = fs.readFileSync(path.join(dir, `t-${tag}.tsv`));
      expect(nt.length).toBeGreaterThan(0);
      // NON-VACUITY: the chain must actually move, or two frozen traces would compare equal.
      const logls = new Set(nt.toString('utf8').trim().split('\n').slice(1).map((r) => r.split('\t')[1]));
      expect(logls.size).toBeGreaterThan(5);
      expect(nt.equals(tt)).toBe(true);
      expect(fs.readFileSync(path.join(dir, `n-${tag}.sto`))
        .equals(fs.readFileSync(path.join(dir, `t-${tag}.sto`)))).toBe(true);

      // ── 2. THE ACCEPTANCE TABLE, with the owed move set DERIVED FROM THE REFERENCE'S OWN.
      const want = referenceTable(t.stderr ?? '');
      expect(Object.keys(want).length).toBeGreaterThan(2); // the block was found and parsed
      const got = nativeTable(path.join(dir, `n-${tag}.stats`));
      const live = Object.fromEntries(Object.entries(got).filter(([, v]) => v.prop > 0));
      expect(Object.keys(live).sort()).toEqual(Object.keys(want).sort());
      for (const [k, v] of Object.entries(want)) expect([k, live[k]]).toEqual([k, v]);
    });
  }

  // ⚠ The `--time-tree` cut is ALSO the reattachMtm-absence proof, asserted rather than assumed: a
  //    hardcoded three-topology-move requirement passed the plain cuts and FAILED here on its first run.
  test('--time-tree: reattachMtm is ABSENT from BOTH tiers (Mode-2 disables the Mode-1 topology movers)', () => {
    const t = runT(['--input', MIX, '-m', C10, '--seed', '1', '--iterations', '120', '--time-tree',
      '-o', path.join(dir, 'tt.sto')]);
    expect(t.status).toBe(0);
    const want = referenceTable(t.stderr ?? '');
    expect(Object.keys(want).length).toBeGreaterThan(2);
    expect(want.reattachMtm).toBeUndefined();
    expect(want.alignSubtree).toBeDefined();   // the table IS populated, so the absence means something
    expect(want.termOperator).toBeDefined();   // the dated movers, lumped
  });

  // ── 3. THE MIXTURE IS FIXED.
  test('the mixture stays FIXED: termOperator 0/0, and the owner run diverges from it at trace row 3', () => {
    const argv = (p: string, extra: string[]) => ['--input', MIX, '-m', C10, '--seed', '1',
      '--iterations', '120', '-o', path.join(dir, `${p}.sto`), '--trace', path.join(dir, `${p}.tsv`),
      '--thinning', '1', ...extra];
    expect(runN([...argv('fx', []), '--move-stats', path.join(dir, 'fx.stats')]).status).toBe(0);
    // No mixture mover may run: the three mix operators are wired at weight ZERO.
    expect(nativeTable(path.join(dir, 'fx.stats')).termOperator).toEqual({ acc: 0, prop: 0 });

    // ⛔ And the FIXED chain must differ from the SAMPLING owner — measured to share rows 1-2 and diverge
    //    at row 3, so a port that silently installed the movers would pass a row-1 parity check.
    const fo = runT(argv('to', []));
    const so = runT(argv('ts', ['--sample-cmixture']));
    expect(fo.status).toBe(0);
    expect(so.status).toBe(0);
    const rows = (p: string) => fs.readFileSync(path.join(dir, `${p}.tsv`), 'utf8').trim().split('\n');
    const [a, b] = [rows('to'), rows('ts')];
    expect(a[1]).toBe(b[1]);                 // row 1: the initial state, identical
    expect(a[2]).toBe(b[2]);                 // row 2: still identical
    expect(a[3]).not.toBe(b[3]);             // row 3: the sampler has moved the mixture
    // The native's FIXED chain follows the reference's FIXED chain, not its sampling one.
    expect(fs.readFileSync(path.join(dir, 'fx.tsv'))
      .equals(fs.readFileSync(path.join(dir, 'to.tsv')))).toBe(true);
  });

  // ── 4. THE COMPOSITIONS THAT ARE STILL REFUSED, and WHY each is.
  //    ⛔ Every one of these PANICKED (exit 101) with the guard lifted — measured 2026-12-29 — so the
  //    refusal is the only clean exit, not a formality.
  const REFUSED: Array<[string, string[], 'gap' | 'mirror']> = [
    ['--gtr', ['--gtr'], 'mirror'],
    ['--sample-cat', ['--sample-cat'], 'gap'],
    ['--sample-raser', ['--sample-raser'], 'gap'],
    ['--sample-raser-persite', ['--sample-raser-persite'], 'gap'],
    ['--partition', ['--partition', '1-5:A'], 'gap'],
    ['--mixdom', ['--mixdom'], 'gap'],
    ['--sample-mixdom', ['--sample-mixdom'], 'gap'],
  ];
  for (const [tag, extra, kind] of REFUSED) {
    test(`${tag} with a plain profile mixture: refused BY NAME (exit 1, no panic), naming the model file`, () => {
      const n = runN(['--input', MIX, '-m', C10, '--seed', '1', '--iterations', '6',
        '-o', path.join(dir, `r-${tag}.sto`), ...extra]);
      expect(n.status).toBe(1);
      expect(n.stderr).not.toContain('panicked at');
      expect(n.stderr).toContain('a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp');
      expect(n.stderr).toContain(C10);                    // names WHICH model tripped it
      expect(n.stderr).toContain(extra[0]);               // names WHICH second owner
      // ⛔ The two dispositions are asserted apart: a mirror must NOT claim to be funded work, and a gap
      //    must say the reference runs it.  Conflating them is how a reference defect got the
      //    "IS funded work under D-C" sentence appended to it earlier this month.
      if (kind === 'mirror') {
        expect(n.stderr).toContain('BOTH tiers fail');
        expect(n.stderr).not.toContain('funded work under D-C');
      } else {
        expect(n.stderr).toContain('funded work under D-C');
        expect(n.stderr).toContain('Deferred-by-name');
      }
      // ★ The refusal must point at what DOES work, or it is a dead end rather than a narrowing.
      expect(n.stderr).toContain('is the supported fixed-mixture chain');
    });
  }

  test('--summed-out-msa with a plain profile mixture: refused BY NAME as a gap, not as a mirror', () => {
    const n = runN(['--input', MIX, '-m', C10, '--seed', '1', '--iterations', '6',
      '-o', path.join(dir, 'r-so.sto'), '--summed-out-msa']);
    expect(n.status).toBe(1);
    expect(n.stderr).not.toContain('panicked at');
    expect(n.stderr).toContain('the plain FIXED chain, no owner flag');
    expect(n.stderr).toContain('IS funded work under D-C');
  });

  // ⚠ `--gamma` / `--invariable` are MIRRORS at a DIFFERENT layer — the engine's `needs_trivial_mix` row,
  //    which predates this lift.  ✔ MEASURED 2026-12-29: the reference throws
  //    "Rate mixture (+Γ / +I) requires baseParams.sub … to be a DenseRateMatrix", i.e. it refuses too.
  for (const [tag, extra] of [['gamma', ['--gamma', '4']], ['invariable', ['--invariable']]] as const) {
    test(`--${tag} with a plain profile mixture: BOTH tiers refuse (the reference names BlockyRateMatrix)`, () => {
      const a = ['--input', MIX, '-m', C10, '--seed', '1', '--iterations', '6',
        '-o', path.join(dir, `m-${tag}.sto`), ...extra];
      const n = runN(a);
      const t = runT(a);
      expect(n.status).toBe(1);
      expect(n.stderr).not.toContain('panicked at');
      expect(n.stderr).toContain('C-mixture owns the substitution factor');
      expect(t.status).not.toBe(0);
      expect(t.stderr).toContain('composition over an existing BlockyRateMatrix is not yet supported');
    });
  }
});
