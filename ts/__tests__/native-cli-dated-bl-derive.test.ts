/**
 * B3 step 5 — the Mode-2 DATED-TOPOLOGY accept must NOT re-derive branch lengths, and
 * `--sample-raser × --time-tree` (the last RASER refusal) is lifted.  Native `mcmc` must produce output
 * BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc`.
 *
 * THE BUG THIS PINS — a live faithfulness defect in an ALREADY-SHIPPED config.  `time_valid_slide_move`'s
 * accept arm used to call `derive_branch_lengths_into` and recompute EVERY branch length as
 * `B_n = ρ_n·(t_parent − t_n)`.  TS does not: its dated reattach returns `proposedExtra: star.extra` +
 * `hPrime`, and the runner re-derives nothing in Mode-2 (the `tree.branchLengths` mirror refresh is gated
 * to `treeMode === 'mode1'`); only the time-tree TERM-OPS re-derive "on every proposal", which the
 * engine's `with_mode2_bl_proposal` already mirrors exactly.  So TS keeps, for every unchanged edge, the
 * value its last writer left — and an ALIGN move in Mode-2 rewrites the edges it re-splits as
 * `(l_a + l_b) − l_a`, which is a few ULP off the exact product.  The engine's blanket re-derive silently
 * "repaired" that on the next dated-topology accept.
 *
 * SHAPE (bisected to the iteration, seed 11, `--weight-timevalid-slide-mtm 1`): the dated MTM accepts at
 * iteration 150 ⇒ ONE leaf's output branch length differs by ~1 ULP (topology, MSA and every other length
 * identical); the next Mode-2 term-op accept (upDown, iteration 152) re-derives and HEALS it.  So it is a
 * TRANSIENT window, which is why `native-cli-timevalid-slide.test.ts` (80 iterations) never saw it.
 *
 * ★ PLAN CORRECTION the cases below encode: this residual was recorded as a RASER-specific blocker and was
 * the sole stated reason `--sample-raser × --time-tree` stayed refused.  It is NOT RASER's — it reproduces
 * on a PLAIN `--time-tree` chain with no owner at all.  Hence both halves of this file: the plain-Mode-2
 * cases are the REGRESSION pin for the engine fix, and the RASER cases are the lifted refusal.
 *
 * ⚠ VACUITY: every case asserts from the TS acceptance report that the dated mover was proposed, accepted,
 * and changed the topology, AND that the realigning moves (which are what perturb the cached lengths) ran.
 * A dated gate that does not force BOTH is blind to exactly this bug.
 *
 * Native is spawned with `--reproducible` (the Audit tier).  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

const DNA4 = {
  alphabet: 'dna',
  newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);',
  rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'],
};
const PROT6 = {
  alphabet: 'protein',
  newick: '(((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25):0.1,(E:0.2,F:0.3):0.2);',
  rows: ['A ACDEFGHIKL', 'B ACDEFGAIKL', 'C ADDEFWHIKL', 'D ACDEFGHIKM', 'E ACDEYGHIKL', 'F ACDEFGHVKL'],
};

function datedStats(stderr: string): { acc: number; prop: number; topo: number } {
  const m = /Time-valid subtree-slide[^0-9]*(\d+)\s*\/\s*(\d+)/.exec(stderr ?? '');
  const t = /\((\d+) topo-Δ\)/.exec(stderr ?? '');
  return { acc: m ? Number(m[1]) : -1, prop: m ? Number(m[2]) : -1, topo: t ? Number(t[1]) : 0 };
}
function realignProposals(stderr: string): number {
  let n = 0;
  for (const label of ['Subtree realignment', 'Branch realignment', 'Node realignment']) {
    const m = new RegExp(`${label}[^0-9]*(\\d+)\\s*/\\s*(\\d+)`).exec(stderr ?? '');
    if (m) n += Number(m[2]);
  }
  return n;
}

type Case = {
  tag: string;
  fx: typeof DNA4;
  seed: number;
  iters: number;
  /** extra flags; `--time-tree` is always present */
  extra: string[];
};

const CASES: Case[] = [
  // ── PLAIN Mode-2 (no owner): the regression pin for the re-derive fix.  Both of these DIFFERED from TS
  //    before the fix; they are the two reproducing points found by scanning seeds × iteration counts.
  { tag: 'plain dated seed 11 @150 (was DIFFERENT)', fx: DNA4, seed: 11, iters: 150, extra: ['--weight-timevalid-slide-mtm', '1'] },
  { tag: 'plain dated seed 42 @240 (was DIFFERENT)', fx: DNA4, seed: 42, iters: 240, extra: ['--weight-timevalid-slide-mtm', '1'] },
  // The bisected onset/heal window itself: 150 and 151 differed, 149 and 152 did not.
  { tag: 'plain dated seed 11 @149 (window edge)', fx: DNA4, seed: 11, iters: 149, extra: ['--weight-timevalid-slide-mtm', '1'] },
  { tag: 'plain dated seed 11 @151 (window, was DIFFERENT)', fx: DNA4, seed: 11, iters: 151, extra: ['--weight-timevalid-slide-mtm', '1'] },
  { tag: 'plain dated seed 11 @152 (healed)', fx: DNA4, seed: 11, iters: 152, extra: ['--weight-timevalid-slide-mtm', '1'] },
  // Longer plain runs + the single-try mover + both movers together.
  { tag: 'plain dated seed 3 @300 w4', fx: DNA4, seed: 3, iters: 300, extra: ['--weight-timevalid-slide-mtm', '4'] },
  { tag: 'plain dated single-try @300', fx: DNA4, seed: 11, iters: 300, extra: ['--weight-timevalid-slide', '4'] },
  { tag: 'plain dated both movers @300', fx: DNA4, seed: 42, iters: 300, extra: ['--weight-timevalid-slide', '2', '--weight-timevalid-slide-mtm', '2'] },

  // ── RASER × Mode-2 dated topology: THE LIFTED REFUSAL.  `--weight-...-mtm 1` is the exact shape whose
  //    one-ULP difference the refusal cited.
  { tag: 'RASER dated seed 11 @200 w1 (the cited config)', fx: DNA4, seed: 11, iters: 200, extra: ['--sample-raser', '--weight-timevalid-slide-mtm', '1'] },
  { tag: 'RASER dated seed 7 @200 w1', fx: DNA4, seed: 7, iters: 200, extra: ['--sample-raser', '--weight-timevalid-slide-mtm', '1'] },
  { tag: 'RASER dated seed 42 @300 w4', fx: DNA4, seed: 42, iters: 300, extra: ['--sample-raser', '--weight-timevalid-slide-mtm', '4'] },
  { tag: 'RASER dated protein-6 m=7', fx: PROT6, seed: 11, iters: 300, extra: ['--sample-raser', '--raser-classes', '7', '--weight-timevalid-slide-mtm', '4'] },
  { tag: 'RASER dated protein-6 m=2', fx: PROT6, seed: 42, iters: 300, extra: ['--sample-raser', '--raser-classes', '2', '--weight-timevalid-slide-mtm', '4'] },
  { tag: 'RASER dated single-try', fx: DNA4, seed: 11, iters: 300, extra: ['--sample-raser', '--weight-timevalid-slide', '4'] },
  { tag: 'RASER dated uniform attach', fx: DNA4, seed: 11, iters: 300, extra: ['--sample-raser', '--weight-timevalid-slide-mtm', '4', '--reattach-attach', 'uniform'] },
  { tag: 'RASER dated × --sample-raser-alpha', fx: DNA4, seed: 11, iters: 300, extra: ['--sample-raser', '--sample-raser-alpha', '--weight-timevalid-slide-mtm', '4'] },
  { tag: 'RASER dated finite --slide-reach', fx: DNA4, seed: 42, iters: 300, extra: ['--sample-raser', '--weight-timevalid-slide-mtm', '4', '--slide-reach', '2'] },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(
  `B3 dated bl-derive: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-datedbl-'));
    });

    for (const c of CASES) {
      test(`${c.tag}: native == TS byte-for-byte (non-vacuous)`, () => {
        const tag = c.tag.replace(/\W+/g, '_');
        const inp = path.join(dir, `in-${tag}.sto`);
        fs.writeFileSync(inp, `# STOCKHOLM 1.0\n#=GF NH ${c.fx.newick}\n${c.fx.rows.join('\n')}\n//\n`);
        const nOut = path.join(dir, `n-${tag}.sto`);
        const tOut = path.join(dir, `t-${tag}.sto`);
        const common = (o: string) => [
          '--input', inp, '--alphabet', c.fx.alphabet, '--seed', String(c.seed),
          '--iterations', String(c.iters), '--time-tree', '-o', o, ...c.extra,
        ];
        const n = runNative(common(nOut));
        const t = runTS(common(tOut));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);

        // NON-VACUITY, off the TS report: the dated mover must have RUN, ACCEPTED and moved the topology,
        // and the realigning moves (which perturb the cached lengths) must have run too — the bug needs
        // BOTH, so a gate that forces only one is blind to it.
        const d = datedStats(t.stderr ?? '');
        const rp = realignProposals(t.stderr ?? '');
        // eslint-disable-next-line no-console
        console.log(`[B3 dated ${c.tag}] dated ${d.acc}/${d.prop} (${d.topo} topo-Δ), realign proposals ${rp}`);
        expect(d.prop).toBeGreaterThan(0);
        expect(d.acc).toBeGreaterThan(0);
        expect(d.topo).toBeGreaterThan(0);
        expect(rp).toBeGreaterThan(0);

        expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
      });
    }
  },
);
