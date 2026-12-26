/**
 * T2.2 (--final-target) — native `mcmc -m A.json --final-target B.json` PROPOSES with A's substitution
 * model but ACCEPTS/weights against B's (TS `makeSubstitutionSwapTarget`: only B's `.sub` is used; the
 * indel pair-HMM + length terms stay A's).  BYTE-IDENTICAL to `npx tsx mcmc -m A --final-target B` at the
 * ledger-audit (`--reproducible`) tier.
 *
 * The engine realises the swap by setting the TARGET generator `q`/`pi` = B while the PROPOSAL generator
 * `scorer_q`/`scorer_pi` stays A (= -m), plus gating OFF the carried-CLV reattach-weight fast path
 * (`final_target ⇒ !use_fast_logsub`) so the reattach weight uses the EXACT peel TS uses under finalTarget.
 *
 * DENSE SINGLE-CLASS swap only (the directive scope).  A C-mixture swap target (BlockyRateMatrix `.sub`)
 * is deferred-by-name; a sub-owner/sampler on the CHAIN would claim the substitution factor TWICE (TS
 * `validateLikelihoodOverrideOwnership` throws) ⇒ native refuses; --gtr/--gamma/--invariable are a by-name
 * defer (the resident generator + rate mixture are shared by proposal + target).  Skips if the native
 * binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.resolve(__dirname, '__data__', 'lg.json'); // a PROTEIN (20-AA) model → alphabet-mismatch fixture
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

// A DIVERGENT 6-taxon / 22-column DNA alignment: enough substitution signal (mixed transitions +
// transversions) that the PROPOSAL generator (JC A vs transition-biased GTR B) genuinely changes the
// realign/attach proposals ⇒ the swap run (propose A) diverges from a pure-B run too — the fixture
// exercises the proposal-generator distinction, not just the accept-target one.  (A near-identical
// fixture washes the proposal model out: both propose the same near-deterministic alignment.)
const NEWICK = '(((A:0.2,B:0.3):0.1,(C:0.4,D:0.2):0.15):0.1,(E:0.3,F:0.25):0.2);';
const ROWS = [
  'A ACGTATGCAACGTAACGTTGCA',
  'B ACGTTAGCAACGTGACGTAGCA',
  'C AGGTTGCATCGTAACCTTGCAT',
  'D ACATTGCAACGTAACGTTGAAC',
  'E ACGTTGCAACTTAACGTTGCTG',
  'F AGGTTGGAACGTAACGATGCAG',
];

// Two REVERSIBLE DNA GTR models (q_ij = ρ_ij·π_j, ρ symmetric) ⇒ pass the engine non-reversible-Q release
// gate.  A = JC69 (uniform π, flat ρ); B = a transition-biased skew (π skewed A/T-rich, ts≫tv).  Clearly
// distinct generators ⇒ the swap (propose A / accept B) is non-vacuous vs both A-only and B-only.
// ⛔ `delrate` is NOT 0.01.  The 2026-12-15 batch replaced the silent λ≥μ clamp with an
// UNCONDITIONAL parser REFUSAL — at λ≥μ the TKF equilibrium length law is improper, so the file
// specifies no target — and rewrote the nine SHIPPED model files to declare what the clamp used to
// produce.  This INLINE fixture was missed, so every cell in this suite has been exiting 1 since.
// 0.011000000000000001 is the f64 `0.01 * 1.1`, the same rule the shipped files took.
const INDEL = { insrate: 0.01, delrate: 0.011000000000000001, insextprob: 0.5, delextprob: 0.5 };
const MODEL_A = {
  ...INDEL, alphabet: 'ACGT', wildcard: 'N',
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
  // JC: q_ij = 1·π_j = 0.25 for i≠j (reversible under uniform π).
  subrate: {
    A: { C: 0.25, G: 0.25, T: 0.25 },
    C: { A: 0.25, G: 0.25, T: 0.25 },
    G: { A: 0.25, C: 0.25, T: 0.25 },
    T: { A: 0.25, C: 0.25, G: 0.25 },
  },
};
const MODEL_B = {
  ...INDEL, alphabet: 'ACGT', wildcard: 'N',
  rootprob: { A: 0.4, C: 0.1, G: 0.1, T: 0.4 },
  // GTR: exchangeabilities ρ (symmetric) transitions(A↔G, C↔T)=3, transversions=0.5; q_ij = ρ_ij·π_j.
  subrate: {
    A: { C: 0.5 * 0.1, G: 3 * 0.1, T: 0.5 * 0.4 }, // 0.05, 0.3, 0.2
    C: { A: 0.5 * 0.4, G: 0.5 * 0.1, T: 3 * 0.4 }, // 0.2, 0.05, 1.2
    G: { A: 3 * 0.4, C: 0.5 * 0.1, T: 0.5 * 0.4 }, // 1.2, 0.05, 0.2
    T: { A: 0.5 * 0.4, C: 3 * 0.1, G: 0.5 * 0.1 }, // 0.2, 0.3, 0.05
  },
};

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.2 --final-target: native == TS byte-for-byte [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string; let modelA: string; let modelB: string;
  const common = (sfx: string, model: string) => ['--input', stoIn, '-m', model, '--seed', '7',
    '--iterations', '200', '-o', path.join(dir, `${sfx}.sto`)];
  const read = (sfx: string) => fs.readFileSync(path.join(dir, `${sfx}.sto`), 'utf-8');
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ft-'));
    stoIn = path.join(dir, 'in.sto');
    modelA = path.join(dir, 'A.json');
    modelB = path.join(dir, 'B.json');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    fs.writeFileSync(modelA, JSON.stringify(MODEL_A));
    fs.writeFileSync(modelB, JSON.stringify(MODEL_B));
  });

  test('native == TS: -m A --final-target B (propose A, accept B)', () => {
    const n = runNative([...common('nAB', modelA), '--final-target', modelB]);
    const t = runTS([...common('tAB', modelA), '--final-target', modelB]);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(read('nAB')).toBe(read('tAB'));
  });

  test('--sample-indel composes: -m A --final-target B --sample-indel (native == TS)', () => {
    const n = runNative([...common('nABi', modelA), '--final-target', modelB, '--sample-indel']);
    const t = runTS([...common('tABi', modelA), '--final-target', modelB, '--sample-indel']);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(read('nABi')).toBe(read('tABi'));
  });

  test('non-vacuous: the swap run differs from BOTH plain -m A and plain -m B', () => {
    // plain A-only and B-only (no --final-target), native.
    const na = runNative(common('nAonly', modelA));
    const nb = runNative(common('nBonly', modelB));
    expect(na.status).toBe(0);
    expect(nb.status).toBe(0);
    const swap = read('nAB');       // from the first test
    const aOnly = read('nAonly');
    const bOnly = read('nBonly');
    // propose-A/accept-B ≠ a pure-A run (different accept target) AND ≠ a pure-B run (different proposal).
    expect(swap).not.toBe(aOnly);
    expect(swap).not.toBe(bOnly);
    // sanity: A and B themselves differ (the two generators are genuinely distinct).
    expect(aOnly).not.toBe(bOnly);
  });

  test('identity swap is a no-op: -m A --final-target A == plain -m A (native)', () => {
    const nId = runNative([...common('nAA', modelA), '--final-target', modelA]);
    expect(nId.status).toBe(0);
    // swap == base ⇒ the TARGET generator equals the PROPOSAL generator ⇒ byte-identical to a plain A run.
    expect(read('nAA')).toBe(read('nAonly'));
  });

  describe('faithful refusals (exit 1)', () => {
    // ★★ RE-BASELINED 2026-12-26: this was a REFUSAL pin and `--final-target × --gtr` was PORTED
    //    on 2026-12-25 (the row's stated blocker — "the resident generator + rate mixture are shared
    //    by the proposal and target" — was measured WRONG; the split already existed and five small
    //    coupled sites were what was broken).  That commit did not re-run this tier, so the pin sat
    //    red at HEAD.  ⛔ It is moved, not loosened: the cell now requires the run to COMPLETE and to
    //    DIFFER from the same run without `--final-target`, so a port that accepted the flag and
    //    silently ignored it (the issue-#159 class) fails here where a bare exit-0 check would pass.
    //    ⚠ The remaining three refusals in this block are untouched and still pin real narrowings.
    test('--final-target with --gtr RUNS and is not inert (the refusal was retired)', () => {
      const n = runNative([...common('rGtr', modelA), '--final-target', modelB, '--gtr']);
      expect(n.status).toBe(0);
      expect(n.stderr ?? '').not.toContain('panicked at');
      const base = runNative([...common('rGtrBase', modelA), '--gtr']);
      expect(base.status).toBe(0);
      expect(read('rGtr')).not.toBe(read('rGtrBase'));
    }, 300000);
    test('--final-target with --sample-cat (double substitution-factor claim)', () => {
      const n = runNative([...common('rCat', modelA), '--final-target', modelB, '--sample-cat']);
      expect(n.status).toBe(1);
      expect((n.stderr ?? '').toLowerCase()).toContain('final-target');
    });
    test('--final-target with --summed-out-msa', () => {
      const n = runNative([...common('rSom', modelA), '--final-target', modelB, '--summed-out-msa']);
      expect(n.status).toBe(1);
      expect((n.stderr ?? '').toLowerCase()).toContain('final-target');
    });
    test('alphabet mismatch: DNA -m with a PROTEIN --final-target', () => {
      const n = runNative([...common('rAlph', modelA), '--final-target', LG]);
      expect(n.status).toBe(1);
      expect((n.stderr ?? '').toLowerCase()).toContain('alphabet');
    });
  });
});

/**
 * ─────────────────────────────────────────────────────────────────────────────────────────────────
 * ★ 2026-10-29 — `--final-target <the SAME model>` IS AN EXACT NO-OP, **WITH AN INDEL OWNER RESIDENT**.
 *
 * The identity-swap no-op test above covers the plain no-owner case — the one configuration where the
 * 2026-10-28 defect could NOT appear.  That defect was `recompute_cur_ll` hardcoding
 * `IndelFactor::Rates`, so it only showed up with an indel OWNER resident (`ConstantZero` for
 * `--electric-monk`, `Override` for `--mixfrag`), and it measured as a CONSTANT −75.65517966165 offset
 * on the first trace rows followed by a completely different final topology — both tiers exit 0.
 *
 * This is a NATIVE-ONLY identity (no TS spawn needed, so it cannot be satisfied vacuously by two tiers
 * agreeing on the wrong thing): swapping in the SAME model must leave BOTH `-o` and the per-iteration
 * trace byte-for-byte unchanged, for every indel-factor resident.
 */
(ready ? describe : describe.skip)('--final-target <same model> is an exact no-op under every indel-factor resident', () => {
  let dir: string;
  let inp: string;
  let modelPath: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-ftnoop-'));
    inp = path.join(dir, 'dna.sto');
    modelPath = path.join(dir, 'model-a.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL_A));
    fs.writeFileSync(inp, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  // The resident indel factor per flag: none ⇒ Rates, --mixfrag/--sample-mixfrag ⇒ Override,
  // --electric-monk ⇒ ConstantZero, --sample-indel ⇒ Rates with SAMPLED λ/μ/r.
  for (const [label, extra] of [
    ['plain (IndelFactor::Rates)', []],
    ['--mixfrag (IndelFactor::Override)', ['--mixfrag']],
    ['--sample-mixfrag (Override, sampled mixture)', ['--sample-mixfrag']],
    ['--electric-monk (IndelFactor::ConstantZero)', ['--electric-monk']],
    ['--sample-indel (Rates, sampled λ/μ/r)', ['--sample-indel']],
  ] as const) {
    test(`${label}: with vs without --final-target <same model> is byte-identical`, () => {
      const tag = label.replace(/\W+/g, '_');
      const run = (ft: boolean) => {
        const o = path.join(dir, `${tag}-${ft ? 'ft' : 'no'}.sto`);
        const tr = path.join(dir, `${tag}-${ft ? 'ft' : 'no'}.tsv`);
        const r = runNative(['--input', inp, '-m', modelPath, '--seed', '42', '--iterations', '60',
          '--thinning', '1', '--trace', tr, ...extra, ...(ft ? ['--final-target', modelPath] : []), '-o', o]);
        expect(r.stderr ?? '').not.toContain('panicked at');
        expect(r.status).toBe(0);
        return { o: fs.readFileSync(o, 'utf-8'), tr: fs.readFileSync(tr, 'utf-8') };
      };
      const a = run(false);
      const b = run(true);
      expect(b.o).toBe(a.o);
      // ★ `-o` alone is the wrong instrument: the pre-fix defect was a CONSTANT logL offset, which the
      // trace shows from row 1 and `-o` only reaches after several accepts.
      expect(b.tr).toBe(a.tr);
    }, 240000);
  }
});
