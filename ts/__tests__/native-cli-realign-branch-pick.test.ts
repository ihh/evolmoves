/**
 * ★★ **THE BRANCH-LENGTH-DEPENDENT REALIGNMENT PROPOSAL — opt-in, and the DEFAULT is proven inert.**
 *
 * Owner request (2026-12-18): *"add a simple branch-length-dependent proposal scheme for
 * realignment… the probability of proposing a particular branch should be proportional to
 * exp(-mu*t)"*.
 *
 * ⛔ **WHY IT NEEDS NO HASTINGS TERM, which is the whole reason it is safe to add at all.** A
 * non-uniform selection density normally enters the acceptance ratio. ✔ MEASURED: **no realign move
 * assigns `history.branch_length`** — `align/moves.rs` reads it only for the length cap, and `grep`
 * finds no write anywhere under `align/`. The weight is a function of branch lengths ALONE, so
 * `q(b|H') == q(b|H)` exactly and the term cancels to the bit. That is the support-restriction
 * lemma's sibling: an ARBITRARY weighting over a quantity the move leaves invariant changes MIXING,
 * never the stationary law. The invariance itself is asserted in
 * `engine::align::kernels::branch_pick_tests::the_weights_are_invariant_under_everything_a_realign_changes`.
 *
 * ⚠ **THE TWO MODES POINT IN OPPOSITE DIRECTIONS, and the asked-for one is the counter-intuitive
 * one.** `survival` is `exp(-mu*t)`, which DECREASES with branch length — it realigns SHORT branches
 * more often, because `exp(-mu*t)` is the TKF92 per-residue survival probability, so it up-weights
 * the branches whose alignment is most nearly determined. `opportunity` is `1-exp(-mu*t)`, the
 * per-residue DELETION probability, which rises with length and is the natural measure of how much
 * alignment uncertainty a branch carries. Both are implemented; neither is default.
 *
 * ⛔ **DEFAULT OFF UNTIL MEASURED.** This estate's rule is that a move-proposal change is judged on
 * **ESS/sec or RFdist/sec, never moves/sec** ([[minimal-envelope-topology-mixing-loss]] — the F2.10
 * minimal-envelope change looked like a 1.14x win on ms/iter and was a 3x RFdist/sec LOSS). That
 * measurement has NOT been taken, so `uniform` remains the default and is bit-identical.
 *
 * ⚠ NATIVE-ONLY: the reference picks uniformly and says so (*"Sample a random branch uniformly from
 * the tree"*, `ts/mcmc.ts SampleSubtree`), so there is no cross-tier leg for the non-uniform modes
 * and the default's identity to the reference is what the rest of the native-cli tier already pins.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const INPUT = join(__dirname, '__data__', 'test.stk');
const has = existsSync(BIN);
const d = (has ? mkdtempSync(join(tmpdir(), 'rbp-')) : '');

function run(extra: string[], tag: string): { sto: string; trace: string } {
  const out = join(d, `${tag}.sto`);
  const trace = join(d, `${tag}.tsv`);
  execFileSync(BIN, ['--reproducible', 'mcmc', '-i', INPUT, '-n', '200', '-s', '42',
                     '-o', out, '--trace', trace, '--thinning', '1', ...extra],
               { encoding: 'utf8' });
  return { sto: readFileSync(out, 'utf8'), trace: readFileSync(trace, 'utf8') };
}

(has ? describe : describe.skip)('realign branch-pick weighting', () => {
  it('the DEFAULT is bit-identical to a run with no flag at all', () => {
    const none = run([], 'none');
    const uni = run(['--realign-branch-pick', 'uniform'], 'uni');
    // ⛔ BOTH layers: `-o` alone is this estate's documented blind layer for a proposal change
    //    (measured 0 of 4 discriminating where the trajectory digest was 4 of 4).
    expect(uni.sto).toBe(none.sto);
    expect(uni.trace).toBe(none.trace);
  });

  it('both weighted modes CHANGE the chain, and differ from each other', () => {
    const uni = run(['--realign-branch-pick', 'uniform'], 'u2');
    const surv = run(['--realign-branch-pick', 'survival'], 'surv');
    const opp = run(['--realign-branch-pick', 'opportunity'], 'opp');
    expect(surv.trace).not.toBe(uni.trace);
    expect(opp.trace).not.toBe(uni.trace);
    // ⛔ The two weightings are OPPOSITE, so a build that collapsed them to one would pass the two
    //    assertions above and fail this one.
    expect(surv.trace).not.toBe(opp.trace);
  });

  it('is NON-VACUOUS — the realign moves actually fire', () => {
    const stats = join(d, 'ms.tsv');
    execFileSync(BIN, ['--reproducible', 'mcmc', '-i', INPUT, '-n', '200', '-s', '42',
                       '-o', join(d, 'ms.sto'), '--move-stats', stats,
                       '--realign-branch-pick', 'opportunity'], { encoding: 'utf8' });
    const rows = new Map<string, number>();
    for (const line of readFileSync(stats, 'utf8').trim().split('\n').slice(1)) {
      const [name, , proposed] = line.split('\t');
      rows.set(name, Number(proposed));
    }
    // a weighting over branches asserts nothing if no branch-picking move ever ran
    expect(rows.get('alignBranch') ?? 0).toBeGreaterThan(5);
    expect(rows.get('alignSubtree') ?? 0).toBeGreaterThan(5);
  });

  it('refuses an unknown mode BY NAME rather than falling back to uniform', () => {
    // ⛔ The silent-no-op class: `--gpu` ran as a complete no-op for months on exactly this shape.
    let stderr = '';
    let code = 0;
    try {
      execFileSync(BIN, ['--reproducible', 'mcmc', '-i', INPUT, '-n', '5',
                         '-o', join(d, 'x.sto'), '--realign-branch-pick', 'bogus'],
                   { encoding: 'utf8', stdio: ['ignore', 'ignore', 'pipe'] });
    } catch (e) {
      const err = e as { status?: number; stderr?: string };
      code = err.status ?? 0;
      stderr = err.stderr ?? '';
    }
    expect(code).not.toBe(0);
    expect(stderr).toContain('realign-branch-pick');
    expect(stderr).toContain('bogus');
  });
});
