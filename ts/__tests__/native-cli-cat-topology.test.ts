/**
 * `\secref{cat-topology}` — native `mcmc --sample-cat --weight-cat-topology <w>` (the `tkfdpTopology`
 * move) must produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc …`.
 *
 * ⛔ THE MOVE IS A D-C CAPABILITY GAP THIS SUITE CLOSES.  The reference accepts the flag, registers the
 * move and co-samples the TREE jointly with the alignment and the DP site-class partition; until this
 * landed the native binary refused it BY NAME, so a documented reference invocation had no native path.
 *
 * ★ It is a SYMMETRIC nearest-neighbour interchange (uniform over the invariant `2(n−3)` set ⇒ selection
 * ratio 1) plus a realign, routed through the VALIDATED born-only column-changing repair — and it is
 * deliberately NOT built on the MTM engine: `reattachWeight` folds the prior into its `w_z` weights,
 * which double-counts against the repair's patched-extra `priorDelta` (TS: *"that is why `reattachMTM`
 * throws for a repair term"*).  So it uses the STANDALONE `PruneGraftAlign` Hastings ratio instead.
 *
 * ⛔⛔ NON-VACUITY IS READ OFF THE **NATIVE's** `--move-stats`, NOT the reference's acceptance table,
 * and that is a MEASURED decision rather than a convenience.  ✔ The reference's report is driven by a
 * HAND-MAINTAINED 16-label table (`ts/cli/evolmoves.ts`, `moveNames`) and `tkfdpTopology` IS ABSENT
 * FROM IT — so a run that spends 39 % of its iterations on this move (47 proposals, 27 accepts, as
 * measured below) prints NOTHING about it, and it is missing from `_topoKeys` too, so its RF/s is
 * uncounted.  A cell reading non-vacuity there would conclude the move never fired.  ⇒ port-debt row
 * (a REFERENCE reporting defect in the tier being retired, recorded not fixed); the native names the
 * move in `runner::builtin_move_name`, so its own readout is the honest instrument.
 *
 * ⚠ A byte-identity cell whose move never fired asserts nothing, and that is not hypothetical here:
 * `enumerateNNIMoves` keeps only interchanges whose edge has BOTH endpoints of degree ≥ 3, so a
 * fixture with the usual DEGREE-2 root yields ZERO and every proposal takes the empty-set reject path.
 * ✔ Reading the count from the native is sound precisely BECAUSE the byte comparison corroborates it:
 * a native that ran this move while the reference did not could not match byte-for-byte.
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

/**
 * ⛔ BOTH fixtures carry a TRIFURCATING root.  `enumerateNNIMoves` keeps only interchanges whose edge has
 * BOTH endpoints of degree ≥ 3, so the standard rooted-binary shape `((A,B)P,(C,D)Q)R` — whose root R is
 * DEGREE 2 — yields ZERO of them and every tkfdpTopology proposal would self-reject before drawing
 * anything.  That is a measured property of the fixture, not of the move.
 */
const FIXTURES: Array<{ name: string; alphabet: string; newick: string; rows: string[] }> = [
  { name: 'DNA-5', alphabet: 'dna', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25,E:0.3);',
    rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC', 'E ACGTACGTAG'] },
  { name: 'protein-6', alphabet: 'protein', newick: '((A:0.1,B:0.2):0.1,(C:0.3,D:0.2):0.15,(E:0.1,F:0.25):0.2);',
    rows: ['A ACDEFGHIKL', 'B ACDEFGHIKM', 'C ACDEFGHIKN', 'D ACDEFGHIKP', 'E ACDEFGHIKQ', 'F ACDEFGHIKR'] },
];

const VARIANTS: Array<{ tag: string; flags: string[]; iters: string }> = [
  // The documented invocation: topology co-sampling alongside CAT's default moving-alignment set.
  { tag: 'topo+align', flags: ['--sample-cat', '--weight-cat-topology', '4'], iters: '120' },
  // Topology-ONLY: the three CAT realign moves zeroed, so every realign in the chain comes from THIS
  // move's own forward.  ⛔ Without this cell the align moves could be doing all the work.
  { tag: 'topo-only', flags: ['--sample-cat', '--weight-cat-topology', '6',
      '--weight-align', '0', '--weight-branch', '0', '--weight-node', '0'], iters: '120' },
  // CAT-GTR: the shared-ρ owner, so the decoupled base generator is the SAMPLED one.
  { tag: 'catgtr-topo', flags: ['--sample-cat', '--cat-gtr', '--weight-cat-topology', '4'], iters: '80' },
];

/** `tkfdpTopology\t27\t47` — a row of the native's `--move-stats` TSV (`move\taccepted\tproposed`). */
function moveStatsRow(tsv: string, move: string): { proposed: number; accepted: number } | null {
  for (const line of tsv.split('\n')) {
    const f = line.split('\t');
    if (f[0] === move && f.length >= 3) return { accepted: Number(f[1]), proposed: Number(f[2]) };
  }
  return null;
}

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`\\secref{cat-topology} tkfdpTopology: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cattopo-')); });

  for (const fx of FIXTURES) {
    for (const v of VARIANTS) {
      test(`${fx.name} ${v.tag}: native == TS byte-for-byte, move non-vacuous`, () => {
        const tag = `${fx.name}_${v.tag}`.replace(/\W+/g, '_');
        const stoIn = path.join(dir, `in-${tag}.sto`);
        fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
        const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
        const stats = path.join(dir, `ms-${tag}.tsv`);
        const common = (o: string) => ['--input', stoIn, '--alphabet', fx.alphabet, '--seed', '42',
          '--iterations', v.iters, '-o', o, ...v.flags];
        // ⚠ `--move-stats` is a native-only READOUT (no TS counterpart), so it rides on the native leg
        //    only and cannot perturb the comparison — the argv the two tiers share is `common(...)`.
        const n = runNative([...common(nOut), '--move-stats', stats]);
        const t = runTS(common(tOut));
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[cat-topo native stderr ${tag}]`, n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[cat-topo TS stderr ${tag}]`, t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);

        // ⛔ NON-VACUITY FIRST, so a byte-identical pair that exercised nothing cannot read as a pass.
        const acc = moveStatsRow(fs.readFileSync(stats, 'utf-8'), 'tkfdpTopology');
        // eslint-disable-next-line no-console
        console.log(`[cat-topo ${fx.name}/${v.tag}] tkfdpTopology ${acc ? `${acc.accepted}/${acc.proposed}` : 'ABSENT'}`);
        expect(acc).not.toBeNull();
        expect(acc!.proposed).toBeGreaterThan(0);
        // ⛔ ACCEPTS, not just proposals: a move that is selected and then structurally self-rejects
        //    every time (the empty-NNI-set path) produces a byte-identical chain for the WRONG reason.
        expect(acc!.accepted).toBeGreaterThan(0);

        const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
        expect(nB).toBe(tB);
      }, 600000);
    }
  }

  // ⛔ The move is CAT-GATED on BOTH tiers and the native REFUSES rather than degenerating.  TS's own
  // note: without a repair term it "degenerates to a plain symmetric NNIAlign".  A silent degeneration
  // runs a DIFFERENT move under this move's name and in its acceptance statistics, which is the worse
  // failure — so the flag with no owner is a named refusal, pinned on the MESSAGE (an exit code cannot
  // say WHICH guard fired).
  test('--weight-cat-topology with no --sample-cat is refused BY NAME', () => {
    const stoIn = path.join(dir, 'in-refuse.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${FIXTURES[0].newick}\n${FIXTURES[0].rows.join('\n')}\n//\n`);
    const r = runNative(['--input', stoIn, '--alphabet', 'dna', '--seed', '42', '--iterations', '5',
      '-o', path.join(dir, 'o-refuse.sto'), '--weight-cat-topology', '4']);
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--weight-cat-topology needs --sample-cat');
    expect(r.stderr).not.toContain('panicked at');
  }, 120000);

  // ⚠ THE TKF-DP HALF OF THE SAME MOVE IS STILL OWED, and this pin is the DESIGNED SIGNAL for the day
  // it lands: it must break then, and be RE-BASELINED to a parity cell rather than loosened.
  // ⛔ The register used to say the two were "SHARED — porting one supplies the other".  ✔ MEASURED
  // FALSE on the day the CAT half shipped: the MOVE is shared and its whole skeleton is reusable, but
  // the REPAIR is not — CAT's is `cat_column_changing_repair` (present), TKF-DP's is
  // `repair_bookkeeping`/`annealed_repair` over the cap-2 partition (absent).  The refusal says so, and
  // this cell pins that it says so, because an exit code cannot carry a reason.
  test('--weight-tkfdp-topology still refuses, naming the REPAIR as what is missing', () => {
    const stoIn = path.join(dir, 'in-tkfdp.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${FIXTURES[0].newick}\n${FIXTURES[0].rows.join('\n')}\n//\n`);
    const r = spawnSync(NATIVE, ['mcmc', '--input', stoIn, '--seed', '1', '--iterations', '5',
      '-o', path.join(dir, 'o-tkfdp.sto'), '--sample-tkfdp', '--weight-tkfdp-topology', '2',
      '-m', path.join(REPO, 'ts', '__tests__', '__data__', 'lg-c10.json')],
      { encoding: 'utf-8', timeout: 120000, cwd: REPO });
    expect(r.status).not.toBe(0);
    expect(r.stderr).toContain('--weight-tkfdp-topology');
    // ⛔ The REASON, not just the refusal: it must name the repair, and it must say the CAT sibling
    //    IS ported — otherwise a reader sees two flags for one move, one working and one not.
    expect(r.stderr).toContain('repair_bookkeeping');
    expect(r.stderr).toContain('--weight-cat-topology');
    expect(r.stderr).not.toContain('panicked at');
  }, 120000);
});
