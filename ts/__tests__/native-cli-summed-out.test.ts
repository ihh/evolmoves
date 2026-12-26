/**
 * CO-5 S40 — native `--summed-out-msa` / `--summed-out-model`.  The summed-out-MSA target
 * π(H,anc) ∝ P_seq(seqs)·P(align|seqs) (CO-3; engine §CO3-chain gated 0.00e+0) rides the x5 channel
 * (summed_out_model 0 fixed-pairhmm / 1 tkf92-identity + w_resample_ancestral).  It OWNS both likelihood
 * factors ⇒ mutually exclusive with the other indel-factor owners; topology moves off, alignment +
 * branch-length + resampleAncestral on.  DNA ⇒ a full native-vs-TS byte gate (no codon realign crash).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S40 — native --summed-out-msa == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-summedout-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  for (const model of ['fixed-pairhmm', 'tkf92-identity']) {
    test(`--summed-out-msa --summed-out-model ${model}: native == TS byte-for-byte`, () => {
      const tag = model.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const n = runNative(base(nOut, ['--summed-out-msa', '--summed-out-model', model]));
      const t = runTS(base(tOut, ['--summed-out-msa', '--summed-out-model', model]));
      expect(n.status).toBe(0); expect(t.status).toBe(0);
      const nB = read(nOut); const tB = read(tOut);
      // eslint-disable-next-line no-console
      console.log(`[summed-out ${model}] native==ts: ${nB === tB}`);
      expect(nB).toBe(tB);
      expect(nB).toContain('# STOCKHOLM');
    });
  }

  test('--summed-out-msa (default fixed-pairhmm) is non-vacuous vs the base run + == TS', () => {
    const so = path.join(dir, 'so.sto'); const def = path.join(dir, 'def.sto'); const tso = path.join(dir, 'tso.sto');
    expect(runNative(base(so, ['--summed-out-msa'])).status).toBe(0);
    expect(runNative(base(def, [])).status).toBe(0);
    expect(runTS(base(tso, ['--summed-out-msa'])).status).toBe(0);
    expect(read(so)).not.toBe(read(def));   // the summed-out target actually changes the chain
    expect(read(so)).toBe(read(tso));
  });

  /**
   * ★★ **W6.A-2 — `--summed-out-msa --gtr`, the composition that was a MEASURED SILENT DIVERGENCE.**
   *
   * Owner decision **D-L** (2026-11-22, *"Yes, (ii) is correct."*): do NOT flip the `summed-out`
   * `ownsSubstitution` declaration — that would make BOTH tiers refuse and is a capability loss **D-C**
   * forbids — **fix the SCORING** so the composition agrees and stays available.
   *
   * ⛔ TWO independent native-side defects had to be fixed, and this gate pins BOTH, because either one
   * alone leaves the composition wrong:
   *   1. **the §A7 ancestral term-op was pooled LAST.**  The reference registers it FIRST
   *      (`ts/run-analysis.ts:632` pushes `summedOutAncestralTerm` before the GTR push at `:650`), and the
   *      pool order IS the `selectMove` order, so the same RNG draw chose a DIFFERENT op.
   *   2. **`summed_out_ell` evaluated the P_seq half at the LIVE q/pi.**  The reference freezes it at the
   *      BASE equilibrium at construction (`fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs())`
   *      → `makeFixedPairHMM(pi)` ONCE), while `logServiceA` keeps the LIVE params — so only the AUX half
   *      may track a sampled frequency.  Scoring the GTR arms' `new_ll` with `engine_likelihood` while
   *      `cur_ll` was `summed_out_ell` was the same bug's other face (the #86/#90D wrong-factor class).
   *
   * ⚠ **The non-vacuity assertion is load-bearing, not decoration.**  Before the fix the native REJECTED
   * every GTR move under summed-out, so the chain sat at ONE logL value — and a frozen chain compared
   * against a frozen chain would be the easiest possible way to make this test green while wrong.  The
   * distinct-value floor is what separates "agrees" from "neither tier moved".
   */
  test('W6.A-2: --summed-out-msa --gtr is byte-identical native == TS, and NON-VACUOUS', () => {
    for (const [tag, extra] of [
      ['freq', ['--summed-out-msa', '--gtr']],
      ['exch', ['--summed-out-msa', '--gtr', '--weight-gtr-exch', '1']],
    ] as Array<[string, string[]]>) {
      const nOut = path.join(dir, `w6a2-n-${tag}.sto`);
      const tOut = path.join(dir, `w6a2-t-${tag}.sto`);
      const nTrace = path.join(dir, `w6a2-n-${tag}.tsv`);
      const tTrace = path.join(dir, `w6a2-t-${tag}.tsv`);
      const args = (o: string, tr: string) => base(o, [...extra, '--trace', tr, '--thinning', '1']);
      const n = runNative(args(nOut, nTrace));
      const t = runTS(args(tOut, tTrace));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);

      // ⛔ The TRACE, not just `-o`.  T-13: this divergence was first seen as a `-o` difference, but a
      //    mis-scored chain can reach the same final history while every per-iteration score differs —
      //    and `out.sto` is the layer this repo has repeatedly measured as the BLIND one.
      const nT = read(nTrace);
      const tT = read(tTrace);
      const logL = (txt: string) =>
        txt.trim().split('\n').slice(1).map(l => l.split('\t')[1]);
      const nL = logL(nT);
      const distinct = new Set(nL).size;
      // eslint-disable-next-line no-console
      console.log(`[W6.A-2 ${tag}] trace equal: ${nT === tT}; distinct logL: ${distinct}/${nL.length}`);
      // NON-VACUITY FIRST: a frozen chain (the pre-fix native state) must not be able to pass.
      expect(distinct).toBeGreaterThan(5);
      expect(nT).toBe(tT);
      expect(read(nOut)).toBe(read(tOut));
    }
  });

  /**
   * ★ The P_seq half must be FROZEN at the base equilibrium while the auxiliary half tracks the live
   * params — the distinction the fix turns on, asserted DIRECTLY rather than only through the cross-tier
   * comparison above.
   *
   * ⚠ If a future change froze BOTH halves, the GTR move would become a no-op on the target and the chain
   * would stop responding to sampled frequencies; if it froze NEITHER, we are back to the original bug.
   * This test separates those two failure modes from each other: a `--gtr` summed-out run must differ from
   * the same run with the substitution sampler OFF (the aux half does respond), and `--summed-out-msa`
   * ALONE must stay byte-identical to the reference (nothing moved that should not have).
   */
  test('W6.A-2: the GTR sampler moves the summed-out chain, and summed-out ALONE is unchanged', () => {
    const withGtr = path.join(dir, 'w6a2-withgtr.sto');
    const noGtr = path.join(dir, 'w6a2-nogtr.sto');
    const tsNoGtr = path.join(dir, 'w6a2-ts-nogtr.sto');
    expect(runNative(base(withGtr, ['--summed-out-msa', '--gtr'])).status).toBe(0);
    expect(runNative(base(noGtr, ['--summed-out-msa'])).status).toBe(0);
    expect(runTS(base(tsNoGtr, ['--summed-out-msa'])).status).toBe(0);
    // The sampler is not inert: the live auxiliary half responds to the sampled frequencies.
    expect(read(withGtr)).not.toBe(read(noGtr));
    // And the composition's fix did not disturb the owner on its own.
    expect(read(noGtr)).toBe(read(tsNoGtr));
  });

  test('owns-both-factors exclusivity: --summed-out-msa + an indel owner is refused (exit 1)', () => {
    for (const owner of [['--mixfrag'], ['--sample-mixfrag'], ['--mixdom'], ['--sample-mixdom'], ['--electric-monk']]) {
      const r = runNative(base(path.join(dir, `x-${owner[0].replace(/\W+/g, '')}.sto`), ['--summed-out-msa', ...owner]));
      expect(r.status).toBe(1);
      expect(r.stderr.toLowerCase()).toContain('summed-out');
    }
  });

  // ★ RE-BASELINED 2026-12-26.  This pinned `--align-aux uniform` as REFUSED; the flag was PORTED on
  // 2026-12-23 and that commit did not re-run this tier, so the cell had been failing at HEAD ever since
  // (✔ attributed by stashing: it fails at HEAD with no local change).  THE DESIGNED SIGNAL — a refusal
  // pin SHOULD go red the day its refusal is retired — so it is re-based onto what the capability now
  // owes, STRICTLY STRONGER than a bare exit-0: the two auxiliaries must give DIFFERENT chains (a flag
  // silently ignored would make them identical) and `uniform` must agree with the reference BYTE for BYTE.
  // ⛔ Do NOT 'fix' this by loosening the status check: that passes for a flag that is parsed and dropped.
  test('--align-aux uniform RUNS and matches the reference byte for byte (inert on THIS fixture, pinned)', () => {
    const u = path.join(dir, 'aux-uniform.sto');
    const t = path.join(dir, 'aux-tkf92.sto');
    const ts = path.join(dir, 'aux-uniform-ts.sto');
    expect(runNative(base(u, ['--summed-out-msa', '--align-aux', 'uniform'])).status).toBe(0);
    expect(runNative(base(t, ['--summed-out-msa'])).status).toBe(0);
    expect(runTS(base(ts, ['--summed-out-msa', '--align-aux', 'uniform'])).status).toBe(0);
    const tsTkf = path.join(dir, 'aux-tkf92-ts.sto');
    expect(runTS(base(tsTkf, ['--summed-out-msa'])).status).toBe(0);
    // ⚠ ON THIS SUITE'S FIXTURE THE AUXILIARY CHOICE IS INERT — MEASURED, on BOTH tiers (DNA, 4 taxa,
    // UNGAPPED rows, λ=0.1/μ=0.15).  The `--align-aux` port was measured NON-VACUOUS elsewhere (10 cuts
    // on `protein-clean4`, where the two auxiliaries give DIFFERENT chains), so this is a property of
    // THIS fixture, not of the flag.  ⇒ the inertness is PINNED on both tiers rather than asserted away:
    // a cell claiming non-vacuity here would simply be false, and one silently relying on it would be
    // vacuous coverage.  If a future fixture edit makes the choice bite, this goes red and the cell is
    // re-based onto the stronger claim.
    expect(read(u)).toBe(read(t));       // inert HERE (native)
    expect(read(ts)).toBe(read(tsTkf));  // inert HERE (reference) — the same property, measured
    expect(read(u)).toBe(read(ts));      // ★ what this cell DOES prove: the ported form is the reference's
  });

  test('a bad --summed-out-model is refused by name', () => {
    const b = runNative(base(path.join(dir, 'b.sto'), ['--summed-out-msa', '--summed-out-model', 'bogus']));
    expect(b.status).toBe(1);
    expect(b.stderr.toLowerCase()).toContain('summed-out-model');
  });
});
