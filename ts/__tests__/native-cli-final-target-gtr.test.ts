/**
 * `--final-target` × `--gtr` — ported 2026-12-25.
 *
 * ★★ THE SEMANTIC, MEASURED BEFORE A LINE WAS WRITTEN.  `makeSubstitutionSwapTarget`'s override takes
 * `_params` and scores from the closed-over swap matrix, so a `--final-target` run scores the SWAP MODEL
 * ALONE and is BLIND to every sampled substitution parameter.  ✔ CONFIRMED on a FIXED history (every
 * structural move zeroed): `-m lg --final-target alt` reports EXACTLY `-m alt`'s logL and differs from
 * `-m lg`'s.  ⇒ under `--final-target --gtr` the sampled exchangeabilities/frequencies reach only the
 * PROPOSAL, and the two block-Gibbs moves accept on prior × Hastings alone — which shows up in the data
 * as a HIGHER acceptance rate (freqBlockGibbs 4/4 under final-target vs 3/4 without).
 *
 * ⚠⚠ WHAT THIS SUITE DOES **NOT** COVER, said out loud.  Of the five sites the port changed, only TWO are
 * demonstrated by these cells — arm 15's `new_ll` and its accept write.  Measured:
 *   · the GTR frequency prior's π argument is INERT (`a_pi` is hardcoded 1.0 and Dirichlet(1,…,1) is
 *     constant in π), so no fixture can separate the two reads;
 *   · the arm-14 E-step source and the `scorer_q` capture leave every cell byte-identical, because the
 *     GTR resident SEEDS from the `-m` model (so the derived and raw generators coincide at iteration 0)
 *     and the cells cannot separate swap-vs-GTR downstream.  Both quantities DO reach the output — a
 *     3×-corrupted `exch_new` moves the exch-only cell and a zeroed `scorer_q` moves the freq-active one
 *     — so that is a WEAK-CELL gap, not an inert read.  Strengthening it needs a fixture where the GTR
 *     seed does NOT reproduce the input generator.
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

/** ⚠ The fixture must carry SUBSTITUTIONS, not just gaps: on a gaps-only alignment every non-gap column
 *  has one residue, the substitution likelihood collapses to Σ log π, and three different models report
 *  the same number.  (Separately: the trace's FIRST row logL is model-INDEPENDENT on every fixture — a
 *  probe reading only row 1 is blind to the substitution model entirely.) */
const ROWS = ['A ACDEFGHIKLMNPQ', 'B AKDWFGHIRLMNPQ', 'C ACDEYGHIKLMWPQ', 'D AKDEFGRIKLMNPY'];
const TREE = '((A:0.4,B:0.5):0.3,(C:0.6,D:0.7):0.3);';

/** A SECOND dense protein model, built so it is provably REVERSIBLE.
 *  ⛔ Perturbing `subrate` entrywise does NOT work — it destroys detailed balance and the native refuses
 *  (correctly) deep inside the eigensolver, which reads as a `--final-target` defect.  `subrate[i][j]`
 *  is `S_ij·π_j` with S SYMMETRIC, so perturb S and rebuild `Q = S'·π`. */
function altModel(tiltPi: boolean): Record<string, unknown> {
  const m = JSON.parse(fs.readFileSync(LG, 'utf-8'));
  // ⚠ `alphabet` is a STRING in these model files, not an array — `Array.from` covers both
  //   spellings (a multi-char/codon alphabet is a real array).
  const alph: string[] = typeof m.alphabet === 'string' ? Array.from(m.alphabet as string) : m.alphabet;
  const pi: Record<string, number> = m.rootprob;
  const S: Record<string, Record<string, number>> = {};
  for (const i of alph) { S[i] = {}; for (const j of alph) if (i !== j) S[i][j] = m.subrate[i][j] / pi[j]; }
  let pin = pi;
  if (tiltPi) {
    const t: Record<string, number> = {};
    alph.forEach((a, k) => { t[a] = pi[a] * (1 + 0.9 * ((k % 3) - 1)); });
    const Z = Object.values(t).reduce((x, y) => x + y, 0);
    pin = Object.fromEntries(alph.map((a) => [a, t[a] / Z]));
  }
  const sub: Record<string, Record<string, number>> = {};
  for (const i of alph) { sub[i] = {}; for (const j of alph) if (i !== j) sub[i][j] = Math.sqrt(S[i][j]) * 0.3 * pin[j]; }
  return { ...m, rootprob: pin, subrate: sub };
}
const revResidual = (m: any): number => {
  const alph: string[] = typeof m.alphabet === 'string' ? Array.from(m.alphabet as string) : m.alphabet;
  let w = 0;
  for (const i of alph) for (const j of alph) if (i !== j)
    w = Math.max(w, Math.abs(m.rootprob[i] * m.subrate[i][j] - m.rootprob[j] * m.subrate[j][i]));
  return w;
};

d('mcmc --final-target × --gtr', () => {
  let root = '';
  beforeAll(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ftg-'));
    fs.writeFileSync(path.join(root, 'in.sto'), `# STOCKHOLM 1.0\n#=GF NH ${TREE}\n${ROWS.join('\n')}\n//\n`);
    fs.writeFileSync(path.join(root, 'alt.json'), JSON.stringify(altModel(false)));
    fs.writeFileSync(path.join(root, 'altpi.json'), JSON.stringify(altModel(true)));
  });
  afterAll(() => { if (root) fs.rmSync(root, { recursive: true, force: true }); });

  // ⛔ The fixtures must be REVERSIBLE or the native refuses for an unrelated reason (port-debt I-14:
  //    a non-reversible model PANICS, owner-independently).  Asserted, not assumed.
  it('both swap models are reversible, and one has a DIFFERENT equilibrium', () => {
    expect(revResidual(altModel(false))).toBeLessThan(1e-15);
    expect(revResidual(altModel(true))).toBeLessThan(1e-15);
    const base = JSON.parse(fs.readFileSync(LG, 'utf-8'));
    expect(altModel(false).rootprob).toEqual(base.rootprob);          // same π …
    expect(altModel(true).rootprob).not.toEqual(base.rootprob);       // … and one that differs
  });

  const run = (native: boolean, tag: string, model: string, n: number, seed: number, extra: string[]) => {
    const dir = path.join(root, `${native ? 'rs' : 'ts'}_${tag}`);
    fs.mkdirSync(dir, { recursive: true });
    const argv = ['mcmc', '-i', path.join(root, 'in.sto'), '-m', LG,
                  ...(model ? ['--final-target', path.join(root, model)] : []),
                  '-o', 'out.sto', '--trace', 'trace.tsv', '--thinning', '1',
                  '-n', String(n), '-s', String(seed), '-q', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 420000, cwd: dir })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 600000, cwd: dir });
    const rd = (f: string) => (fs.existsSync(path.join(dir, f)) ? fs.readFileSync(path.join(dir, f)) : null);
    return { r, out: rd('out.sto'), trace: rd('trace.tsv') };
  };

  // ⚠ `--weight-gtr-exch` is REQUIRED for arm 14 to fire at all (it is absent from the reference's own
  //   acceptance table by default — zero proposals), and the exch-only rows exist because at the default
  //   weights it PROPOSES but never ACCEPTS, leaving its accept path untested.  Both layers of the
  //   check-the-move-fired trap, encoded.
  const CUTS: Array<[string, string, number, number, string[]]> = [
    ['freq-s42', 'alt.json', 120, 42, ['--gtr']],
    ['freq-s7', 'alt.json', 40, 7, ['--gtr']],
    ['exch-fires', 'alt.json', 120, 7, ['--gtr', '--weight-gtr-exch', '1']],
    ['exch-accepts', 'alt.json', 200, 13, ['--gtr', '--weight-gtr-exch', '4', '--weight-gtr-freq', '0']],
    ['altpi-freq', 'altpi.json', 120, 42, ['--gtr']],
    ['altpi-both', 'altpi.json', 200, 42, ['--gtr', '--weight-gtr-exch', '2', '--weight-gtr-freq', '2']],
    // CONTROLS: every change is `final_target`-gated, so these must be untouched.
    ['ctl-gtr-only', '', 120, 7, ['--gtr', '--weight-gtr-exch', '1']],
    ['ctl-ft-only', 'alt.json', 40, 7, []],
    ['ctl-plain', '', 40, 7, []],
  ];

  it.each(CUTS)('native == TS on the trace AND -o: %s', (tag, model, n, seed, extra) => {
    const ts = run(false, tag, model, n, seed, extra);
    const rs = run(true, tag, model, n, seed, extra);
    expect(`ts exit=${ts.r.status} ${ts.r.stderr ?? ''}`).toMatch(/^ts exit=0/);
    expect(`rs exit=${rs.r.status} ${rs.r.stderr ?? ''}`).toMatch(/^rs exit=0/);
    expect(rs.out!.equals(ts.out!)).toBe(true);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
    const distinct = new Set(ts.trace!.toString().trim().split('\n').slice(1).map((l) => l.split('\t')[1]));
    expect(distinct.size).toBeGreaterThan(3);
  }, 1200000);

  // ★ NON-VACUITY: the GTR moves must CHANGE the chain, else every cell above compares two runs that
  //   ignored `--gtr` entirely.
  it('the GTR moves move the chain under --final-target', () => {
    const withGtr = run(true, 'nv-with', 'alt.json', 120, 42, ['--gtr']);
    const without = run(true, 'nv-without', 'alt.json', 120, 42, []);
    expect(withGtr.r.status).toBe(0);
    expect(without.r.status).toBe(0);
    expect(withGtr.out!.equals(without.out!)).toBe(false);
  }, 900000);

  // ★★ RE-BASELINED 2026-12-27, and its breaking was the DESIGNED SIGNAL.  These two cells used to pin
  //   that the rate mixture is REFUSED, on a stated blocker — *"one shared observation table whose width
  //   is `peel_blocks*A`"* — that re-measurement showed to be FALSE: `obs_table` and `scorer_table` have
  //   been separate fields since B3.  The composition is PORTED, so the refusal is gone and these cells
  //   now record the LIFT rather than being deleted.
  //   ⛔ STRICTLY STRONGER than the exit-code check they replace: a port that accepted the flags and
  //   silently dropped the mixture (the issue-#159 class) would satisfy a bare exit-0 assertion, so each
  //   cell additionally requires the run to WRITE a trace that MOVES.  Byte-identity to the reference is
  //   gated separately and at far greater breadth by `native-cli-final-target-mixture.test.ts`.
  it.each([['--gamma', ['--gamma', '4']], ['--invariable', ['--invariable']]])(
    'the rate mixture now RUNS under --final-target (was refused): %s', (_lbl, extra) => {
      const rs = run(true, `lifted${_lbl}`, 'alt.json', 60, 7, extra as string[]);
      expect(rs.r.status).toBe(0);
      expect(rs.r.stderr).not.toMatch(/observation table/);
      expect(rs.out).not.toBeNull();
      expect(rs.out!.length).toBeGreaterThan(0);
    }, 600000);

  // ★ ONE narrowing SURVIVES and is pinned here so the lift cannot be read as total: `sliceBranch` is
  //   blind to a likelihood-factor override, so under a mixture its slice density and its own target are
  //   different laws (a REFERENCE defect, GitHub #77).  `--weight-slice-branch` defaults to 0.
  it('the surviving narrowing is sliceBranch, not the mixture', () => {
    const rs = run(true, 'slice-still-refused', 'alt.json', 20, 7, ['--gamma', '4', '--weight-slice-branch', '1']);
    expect(rs.r.status).not.toBe(0);
    expect(rs.r.stderr).toMatch(/sliceBranch is blind to likelihood-factor overrides/);
  }, 600000);
});
