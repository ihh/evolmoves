/**
 * `--final-target` × a RATE MIXTURE (`--gamma` / `--invariable`) — ported 2026-12-27.
 *
 * ★★ THE PREMISE THE WHOLE PORT RESTS ON, and the first cell MEASURES it rather than assuming it: the
 * swap target is BLIND to the rate mixture.  `makeSubstitutionSwapTarget` builds its prefels from
 * `swapSub` ALONE (`ts/substitution-swap-target.ts`), and its override's `columnLogProb(history,
 * _params, col)` DISCARDS the folded params `ts/mcmc.ts:1148` hands it.  So a `--gamma`/`--invariable`
 * mixture reaches only the PROPOSAL, never the target.
 *
 * ⛔⛔ THAT PREMISE IS WHAT MADE THE PORT HARD, and it is why the frozen-history cell below is the
 * load-bearing one.  The old refusal named the wrong blocker — it said the two peel roles "share one
 * observation table whose width is peel_blocks*A".  ✔ MEASURED FALSE: `obs_table` and `scorer_table`
 * have been SEPARATE FIELDS since B3, merely holding equal values.  What actually blocked the lift were
 * TWO HAND-SPELLINGS of the TARGET's substitution identity — `MoveCtx::sub_factor()` and
 * `apply_score_accept` — each reading the CHAIN's mixture while its own sibling read the target space.
 * Inert for every shipped config (the two agreed); a SILENT WRONG ANSWER the moment `--final-target`
 * made them differ: 2.58 nat off the reference after one realign accept, with `-o` BYTE-IDENTICAL.
 *
 * ⚠ WHY THE DEFAULT-WEIGHT CELLS ARE THE GATE AND A PER-MOVE SWEEP IS NOT.  A per-move isolation on this
 * fixture is VACUOUS for the realign family — `alignBranch` reaches ONE distinct logL in 60 iterations
 * even at weight 8, because a full-envelope Gibbs realign accepts and lands back on the same alignment.
 * Its "SAME" would prove nothing.  The default-weight combination is what exercises the seam.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

/** ⚠ The fixture must carry SUBSTITUTIONS: on a gaps-only alignment every non-gap column holds one
 *  residue, the substitution likelihood collapses to Σ log π, and three different models agree. */
const ROWS = ['A ACDEFGHIKLMNPQ', 'B AKDWFGHIRLMNPQ', 'C ACDEYGHIKLMWPQ', 'D AKDEFGRIKLMNPY'];
/** ★★ THE SHARPER FIXTURE.  The lift's central mechanism is deriving the TARGET's observation table at
 *  C=1 and the PROPOSAL's at C=K — and on a CANONICAL-residue alignment that mechanism NEVER RUNS:
 *  `ObsTable::rederive_blocks` returns `None` for the legacy family, both tables keep `aug == 0`, and the
 *  coherence assert in `build_felsenstein_params_spec` OPTS OUT.  So a mixture/table mismatch is SILENT
 *  there.  ⛔ With an extended residue present the two roles genuinely differ in width and the assert has
 *  teeth: it is what caught a fourth hand-spelling of the target's identity (`run.rs`'s
 *  `final_log_sub_untempered` readout), which every canonical cut passed over. */
const IUPAC_ROWS = ['A ACDEFGHIKLMNPQ', 'B AKDWFGXIRLMNPQ', 'C ACDEYGHIKLMWPQ', 'D AKDEFGRIKLMNPX'];
const TREE = '((A:0.4,B:0.5):0.3,(C:0.6,D:0.7):0.3);';

/** A second dense protein model, provably REVERSIBLE.
 *  ⛔ Perturbing `subrate` entrywise destroys detailed balance and the native refuses deep in the
 *  eigensolver (port-debt I-14), which reads as a `--final-target` defect.  `subrate[i][j]` is
 *  `S_ij·π_j` with S SYMMETRIC, so perturb S and rebuild `Q = S'·π`. */
function altModel(): Record<string, unknown> {
  const m = JSON.parse(fs.readFileSync(LG, 'utf-8'));
  const alph: string[] = typeof m.alphabet === 'string' ? Array.from(m.alphabet as string) : m.alphabet;
  const pi: Record<string, number> = m.rootprob;
  const sub: Record<string, Record<string, number>> = {};
  for (const i of alph) {
    sub[i] = {};
    for (const j of alph) if (i !== j) sub[i][j] = Math.sqrt(m.subrate[i][j] / pi[j]) * 0.3 * pi[j];
  }
  return { ...m, subrate: sub };
}
const revResidual = (m: any): number => {
  const alph: string[] = typeof m.alphabet === 'string' ? Array.from(m.alphabet as string) : m.alphabet;
  let w = 0;
  for (const i of alph) for (const j of alph) if (i !== j)
    w = Math.max(w, Math.abs(m.rootprob[i] * m.subrate[i][j] - m.rootprob[j] * m.subrate[j][i]));
  return w;
};

/** Every structural mover zeroed — used by the premise cell to FREEZE the history. */
const FREEZE = ['align', 'branch', 'node', 'spr', 'spra', 'spra-pendant-mtm', 'nni', 'nnia',
                'scale', 'slide', 'slide-node', 'slide-node-align', 'batch-reattach', 'slice-branch']
  .flatMap((f) => [`--weight-${f}`, '0']);

d('mcmc --final-target × a rate mixture', () => {
  let root = '';
  beforeAll(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ftm-'));
    fs.writeFileSync(path.join(root, 'in.sto'), `# STOCKHOLM 1.0\n#=GF NH ${TREE}\n${ROWS.join('\n')}\n//\n`);
    fs.writeFileSync(path.join(root, 'iupac.sto'), `# STOCKHOLM 1.0\n#=GF NH ${TREE}\n${IUPAC_ROWS.join('\n')}\n//\n`);
    fs.writeFileSync(path.join(root, 'alt.json'), JSON.stringify(altModel()));
  });
  afterAll(() => { if (root) fs.rmSync(root, { recursive: true, force: true }); });

  it('the swap model is reversible (else the native refuses for an unrelated reason)', () => {
    expect(revResidual(altModel())).toBeLessThan(1e-15);
  });

  const run = (native: boolean, tag: string, ft: boolean, n: number, seed: number, extra: string[],
               inFile = 'in.sto') => {
    const dir = path.join(root, `${native ? 'rs' : 'ts'}_${tag}`);
    fs.mkdirSync(dir, { recursive: true });
    const argv = ['mcmc', '-i', path.join(root, inFile), '-m', LG,
                  ...(ft ? ['--final-target', path.join(root, 'alt.json')] : []),
                  '-o', 'out.sto', '--trace', 'trace.tsv', '--thinning', '1',
                  '-n', String(n), '-s', String(seed), ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 420000, cwd: dir })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 600000, cwd: dir });
    const rd = (f: string) => (fs.existsSync(path.join(dir, f)) ? fs.readFileSync(path.join(dir, f)) : null);
    return { r, out: rd('out.sto'), trace: rd('trace.tsv') };
  };
  const logLs = (b: Buffer | null): string[] =>
    (b ? b.toString().trim().split('\n').slice(1).map((l) => l.split('\t')[1]) : []);

  // ★★ THE PREMISE, measured on the REFERENCE: with the history FROZEN and only the mixture mover live,
  //    the reference's logL must be CONSTANT even though the mover accepts many times.  This is the fact
  //    the single-class target rests on; if the reference ever starts folding the mixture into the swap
  //    target, this cell goes red FIRST and names the cause, instead of the parity cells going red for an
  //    unexplained reason.
  it.each([
    ['gamma', ['--gamma', '4', '--weight-gamma-alpha', '2']],
  ])('PREMISE: the reference swap target ignores the mixture (%s)', (_tag, mix) => {
    const ts = run(false, `prem_${_tag}`, true, 25, 42, [...mix, ...FREEZE]);
    expect(ts.r.status).toBe(0);
    const vals = logLs(ts.trace);
    expect(vals.length).toBeGreaterThan(20);
    expect(new Set(vals).size).toBe(1);                       // CONSTANT target …
    expect(ts.r.stderr).toMatch(/(alphaSlide|pInvSlide)\s+\d+\s*\/\s*\d+/);  // … while the mover ran
    const acc = Number(/(?:alphaSlide|pInvSlide)\s+(\d+)\s*\/\s*(\d+)/.exec(ts.r.stderr)?.[1] ?? 0);
    expect(acc).toBeGreaterThan(5);                           // … and genuinely MOVED the mixture
  }, 700000);

  // The lifted composition, at DEFAULT move weights.
  const CUTS: Array<[string, number, number, string[]]> = [
    ['gamma4', 120, 42, ['--gamma', '4']],
    ['gamma-forced', 200, 5, ['--gamma', '4', '--weight-gamma-alpha', '6']],
    ['gamma-gtr', 120, 42, ['--gamma', '4', '--gtr']],
    ['gamma-indel', 120, 42, ['--gamma', '4', '--sample-indel']],
    ['gamma-timetree', 120, 42, ['--gamma', '4', '--time-tree']],
  ];
  it.each(CUTS)('native == reference byte-for-byte: %s', (tag, n, seed, extra) => {
    const rs = run(true, tag, true, n, seed, extra);
    const ts = run(false, tag, true, n, seed, extra);
    expect(rs.r.status).toBe(0);
    expect(ts.r.status).toBe(0);
    expect(rs.trace).not.toBeNull();
    // NON-VACUITY: the mixture mover must fire AND accept, and the chain must move.
    expect(ts.r.stderr).toMatch(/(alphaSlide|pInvSlide)\s+[1-9]\d*\s*\/\s*\d+/);
    expect(new Set(logLs(rs.trace)).size).toBeGreaterThan(10);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
    expect(rs.out!.equals(ts.out!)).toBe(true);
  }, 900000);

  // CONTROLS — the shipped surface either side of the lift must be untouched.
  it.each([
    ['ctl-ft-only', true, [] as string[]],
    ['ctl-mixture-only', false, ['--gamma', '4']],
  ])('control stays byte-identical: %s', (tag, ft, extra) => {
    const rs = run(true, tag, ft, 120, 42, extra);
    const ts = run(false, tag, ft, 120, 42, extra);
    expect(rs.r.status).toBe(0);
    expect(ts.r.status).toBe(0);
    expect(new Set(logLs(rs.trace)).size).toBeGreaterThan(10);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
  }, 900000);

  // ★ PRECONDITION: the fixture must actually carry a residue OUTSIDE the model's alphabet, or the
  //   `extended_obs` path never engages, both tables stay legacy, and every cell below goes vacuous.
  it('the IUPAC fixture carries an extended residue the model alphabet lacks', () => {
    const m = JSON.parse(fs.readFileSync(LG, 'utf-8'));
    const alph: string = typeof m.alphabet === 'string' ? m.alphabet : (m.alphabet as string[]).join('');
    const seqs = IUPAC_ROWS.map((r) => r.split(' ')[1]).join('');
    const extended = [...new Set(seqs)].filter((c) => !alph.toUpperCase().includes(c.toUpperCase()));
    expect(extended).toContain('X');
    // … and the CANONICAL fixture must NOT, so the two fixtures really are different instruments.
    const canon = ROWS.map((r) => r.split(' ')[1]).join('');
    expect([...new Set(canon)].filter((c) => !alph.toUpperCase().includes(c.toUpperCase()))).toEqual([]);
  });

  // ⛔⛔ THE CELLS WITH TEETH.  Before the `run.rs` readout was fixed these PANICKED (exit 101) while the
  //    reference exited 0, with the coherence assert naming both widths — a crash on a reachable
  //    configuration that the entire canonical sweep was structurally blind to.
  it.each([
    ['iu-gamma4', 120, 42, ['--gamma', '4']],
    ['iu-gamma-forced', 200, 5, ['--gamma', '4', '--weight-gamma-alpha', '6']],
    ['iu-gamma-indel', 120, 42, ['--gamma', '4', '--sample-indel']],
    ['iu-gamma-timetree', 120, 42, ['--gamma', '4', '--time-tree']],
  ])('IUPAC fixture: native == reference byte-for-byte: %s', (tag, n, seed, extra) => {
    const rs = run(true, tag, true, n, seed, extra, 'iupac.sto');
    const ts = run(false, tag, true, n, seed, extra, 'iupac.sto');
    expect(rs.r.stderr).not.toMatch(/panicked/);
    expect(rs.r.status).toBe(0);
    expect(ts.r.status).toBe(0);
    expect(ts.r.stderr).toMatch(/(alphaSlide|pInvSlide)\s+[1-9]\d*\s*\/\s*\d+/);
    expect(new Set(logLs(rs.trace)).size).toBeGreaterThan(10);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
    expect(rs.out!.equals(ts.out!)).toBe(true);
  }, 900000);

  // ⛔⛔ THE ONE CELL THE LIFT MAKES REACHABLE AND THE NATIVE REFUSES, because the REFERENCE is the wrong
  //    tier there: `sliceBranchMoveProposal` takes no `TargetConfig` and scores the BASE `params.sub`, so
  //    under a mixture its slice density and its own target are different laws — "a WRONG STATIONARY LAW,
  //    not a rejected proposal", in `ts/factor-registry.ts`'s own words.
  //    ⚠ BOTH mixture members are pinned, because the refusal covers both and BOTH were MEASURED to
  //    diverge once sliceBranch actually fires: at `--weight-slice-branch 8` the reference reports 30
  //    SliceBranch proposals and the two tiers' traces differ for `--invariable` exactly as for `--gamma`.
  //    ⛔ An earlier `-o`-only reading of the `--invariable` cut said SAME — the blindness this very
  //    suite exists to document, walked into.  Compare the TRACE.
  it.each([
    ['slice-refused-gamma', ['--gamma', '4']],
    ['slice-refused-invariable', ['--invariable']],
  ])('refuses --weight-slice-branch under a mixture, naming the reason: %s', (tag, mix) => {
    const rs = run(true, tag, true, 120, 42, [...mix, '--weight-slice-branch', '1']);
    expect(rs.r.status).not.toBe(0);
    expect(rs.r.stderr).toMatch(/sliceBranch is blind to likelihood-factor overrides/);
    expect(rs.r.stderr).not.toMatch(/panicked/);
  }, 420000);

  //   sliceBranch RUNS and agrees — so the guard cannot quietly widen to the whole flag.
  it.each([
    ['slice-no-mixture', [] as string[]],
  ])('sliceBranch still RUNS and agrees where it is sound: %s', (tag, mix) => {
    const rs = run(true, tag, true, 120, 42, [...mix, '--weight-slice-branch', '1']);
    const ts = run(false, tag, true, 120, 42, [...mix, '--weight-slice-branch', '1']);
    expect(rs.r.status).toBe(0);
    expect(ts.r.status).toBe(0);
    expect(new Set(logLs(rs.trace)).size).toBeGreaterThan(10);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
  }, 900000);

  // ★ PINS THE REFERENCE'S OWN BEHAVIOUR, so the day it disables sliceBranch under `finalTarget` this
  //   cell goes RED and the narrowing is lifted DELIBERATELY rather than drifting.
  it('the reference RUNS the refused cell (it does not disable sliceBranch under finalTarget)', () => {
    const ts = run(false, 'slice-ref-runs', true, 60, 42, ['--gamma', '4', '--weight-slice-branch', '1']);
    expect(ts.r.status).toBe(0);
    expect(ts.trace).not.toBeNull();
  }, 600000);
});
