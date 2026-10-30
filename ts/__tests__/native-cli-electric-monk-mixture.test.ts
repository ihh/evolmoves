/**
 * T2.7 — `--electric-monk` (fixed-alignment, gaps-as-missing, indel-off, pure Felsenstein) COMPOSED with a
 * folded rate MIXTURE (`--gamma` / `--invariable`).  The engine's gaps-as-missing obs-table is now
 * C·A-expanded (run.rs `obs_expansion_table_csr_mixture`, C = the mixture block_count), so a missing-data
 * leaf lights every base state in every rate class.  native `--electric-monk --gamma|--invariable` ==
 * `npx tsx mcmc …`, BYTE-IDENTICAL.
 *
 * ★ TIGHTENED + RE-BASELINED 2026-10-28 (owner-composition sweep,
 * `doc/findings/owner-composition-sweep-2026-10-28.md`) — TWO changes, both deliberate:
 *
 *  1. The `*`→`-` gap NORMALISATION is GONE.  It papered over the native tier never porting TS's
 *     `restoreFixedLeafRows` (external-tester #40): under gaps-as-missing a fixed gap is a WILDCARD
 *     observation, so the generic writer printed it as a residue.  Now ported (`io/mod.rs
 *     restore_fixed_leaf_rows`) plus rendering against the EXTENDED alphabet like TS, so the comparison is
 *     RAW byte-identity.  (A normalising comparator hides exactly the class of defect it normalises.)
 *  2. The `+I+Γ` case was a REFUSAL test whose message asserted "+Γ and +I each compose byte-identically,
 *     but the combined (K+1)-block missing-leaf peel has a knife-edge accept-flip at ~iter 4".  **BOTH
 *     conjuncts were FALSE**: the single-axis neighbours diverged from TRACE iteration 5, and the cause was
 *     not the C·A peel — it was the hardcoded `IndelFactor::Rates` literal in the pInvSlide/alphaSlide
 *     term-op arms, which ignored electric monk's resident `ConstantZero` indel factor (see
 *     `EngineState::indel_factor`).  With that fixed, +I+Γ is byte-identical over 150 iterations at seeds
 *     42/7/99, so the refusal is LIFTED and this is now a PARITY case.
 *
 * ⚠ These cases pass explicit `--weight-*` flags (`W`), so they do NOT cover the default move surface; the
 * DEFAULT-weight electric-monk × mixture cells live in `native-cli-combination-matrix.test.ts`, which also
 * compares `--trace` (the instrument that actually saw this defect — `-o` only diverged at it=42).
 * Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

const NEWICK = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.4):0.2);';
const DNA = ['A ACGT-CGTAC', 'B ACGTACG-AC', 'C A-GTACGTAC', 'D ACGTAC-TAC']; // gapped rectangular DNA
const PROT = ['A ACDEFG-IKL', 'B ACDE-GHIKL', 'C A-DEFGHIKL', 'D ACDEFGHI-L']; // gapped rectangular protein
const W = ['--weight-scale', '1', '--weight-slide', '1', '--weight-spr', '1', '--class-weight-topology', '1'];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.7 --electric-monk × rate mixture: native == TS (gap-normalized) [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let dnaIn: string; let protIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-emmix-'));
    dnaIn = path.join(dir, 'dna.sto');
    protIn = path.join(dir, 'prot.sto');
    fs.writeFileSync(dnaIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${DNA.join('\n')}\n//\n`);
    fs.writeFileSync(protIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${PROT.join('\n')}\n//\n`);
  });

  const run = (sto: string, alph: string, extra: string[], tag: string) => {
    const n = runNative(['--input', sto, '--alphabet', alph, '--seed', '42', '--iterations', '60',
      '--electric-monk', ...W, ...extra, '-o', path.join(dir, `n-${tag}.sto`)]);
    const t = runTS(['--input', sto, '--alphabet', alph, '--seed', '42', '--iterations', '60',
      '--electric-monk', ...W, ...extra, '-o', path.join(dir, `t-${tag}.sto`)]);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    return {
      native: fs.readFileSync(path.join(dir, `n-${tag}.sto`), 'utf-8'),
      ts: fs.readFileSync(path.join(dir, `t-${tag}.sto`), 'utf-8'),
    };
  };

  for (const [alph, sto, tag] of [['dna', () => dnaIn, 'dna'], ['protein', () => protIn, 'prot']] as const) {
    test(`${alph}: electric-monk + --gamma 4 == TS; non-vacuous vs plain`, () => {
      const gamma = run(sto(), alph, ['--gamma', '4'], `${tag}-g`);
      const plain = run(sto(), alph, [], `${tag}-p`);
      expect(gamma.native).toBe(gamma.ts);         // +Γ composes byte-identically (RAW, no normalisation)
      expect(gamma.native).not.toBe(plain.native);  // non-vacuous: the mixture changes the chain
    });
    test(`${alph}: electric-monk + --invariable == TS`, () => {
      const inv = run(sto(), alph, ['--invariable'], `${tag}-i`);
      expect(inv.native).toBe(inv.ts);
    });
  }

  // ★ RE-BASELINED: was a refusal test (see the header).  +I+Γ now composes byte-identically.
  for (const [alph, sto, tag] of [['dna', () => dnaIn, 'dna'], ['protein', () => protIn, 'prot']] as const) {
    test(`${alph}: electric-monk + --gamma 4 + --invariable (+I+Γ) == TS; non-vacuous vs +Γ alone`, () => {
      const ig = run(sto(), alph, ['--gamma', '4', '--invariable'], `${tag}-ig`);
      const g = run(sto(), alph, ['--gamma', '4'], `${tag}-g2`);
      expect(ig.native).toBe(ig.ts);
      expect(ig.native).not.toBe(g.native);   // non-vacuous: the invariant class changes the chain
    });
  }

  // ★ 2026-10-29 RE-BASELINED, with evidence.  This was `--electric-monk + a per-column owner
  // (--sample-cat) is still refused`, asserting `n.status === 1`.  That pinned a NARROWING as correct
  // behaviour: the 13-term hand OR-list behind it refused `--sample-cat` and `--partition`, both of
  // which MEASURE byte-identical native == TS — their per-class generator is a single A×A Q, not a C·A
  // replication, so the base-width gaps-as-missing wildcard table addresses it correctly.  The refusal
  // is now DERIVED from `OwnerCaps::composes_with_gaps_as_missing`, those two rows are `true`, and the
  // assertion is upgraded from "is refused" to the strictly stronger "is byte-identical to TS".
  //
  // The SAME list had drifted the other way too: `--sample-raser-persite` was MISSING from it, so that
  // composition reached the kernel and panicked (exit 101) where every sibling exited 1.  Both
  // directions are pinned below.
  for (const [label, extra] of [
    ['--sample-cat', ['--sample-cat']],
    ['--partition', ['--partition', '1-5:A,6-10:B']],
  ] as const) {
    test(`electric-monk + ${label} == TS byte-for-byte (-o AND --trace)`, () => {
      const nTr = path.join(dir, `n-emc-${label.replace(/\W+/g, '')}.tsv`);
      const tTr = path.join(dir, `t-emc-${label.replace(/\W+/g, '')}.tsv`);
      const args = (o: string, tr: string) => ['--input', dnaIn, '--alphabet', 'dna', '--seed', '42',
        '--iterations', '60', '--electric-monk', ...W, ...extra, '--thinning', '1', '--trace', tr, '-o', o];
      const nOut = path.join(dir, `n-emc-${label.replace(/\W+/g, '')}.sto`);
      const tOut = path.join(dir, `t-emc-${label.replace(/\W+/g, '')}.sto`);
      const n = runNative(args(nOut, nTr));
      const t = runTS(args(tOut, tTr));
      expect(n.stderr ?? '').not.toContain('panicked at');
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
      // ★ `-o` alone is the wrong instrument for a scoring defect — compare the trace too.
      expect(fs.readFileSync(nTr, 'utf-8')).toBe(fs.readFileSync(tTr, 'utf-8'));
      // NON-VACUITY off the TS side (the native prints nothing on success): the owner must actually move.
      if (label === '--sample-cat') expect(t.stderr ?? '').toMatch(/cat\.reassignGibbs\s+\d+\s*\/\s*[1-9]/);
      else expect(t.stderr ?? '').toMatch(/partition\.rateSlide\s+\d+\s*\/\s*[1-9]/);
    });
  }

  // The owners that genuinely CANNOT compose: refused BY NAME (exit 1 + the message), never a panic.
  // `--sample-raser-persite` is the one that used to be missing from the hand list and panicked.
  for (const flag of ['--sample-raser', '--sample-raser-persite'] as const) {
    test(`electric-monk + ${flag} is refused BY NAME, not by panic`, () => {
      const n = runNative(['--input', dnaIn, '--alphabet', 'dna', '--electric-monk', ...W,
        '--seed', '42', '--iterations', '20', flag, '-o', path.join(dir, `ref-${flag}.sto`)]);
      // Pinned on the MESSAGE, never on `status !== 0` alone: an exit code cannot say WHICH guard fired.
      expect(n.stderr ?? '').not.toContain('panicked at');
      // ONE guard covers BOTH producers of extended observation indices — the gaps-as-missing wildcard
      // and an IUPAC degenerate residue in the input — so the message names which producer fired.
      expect(n.stderr ?? '').toContain(`--electric-monk gaps-as-missing wildcards composed with ${flag} is deferred-by-name`);
      expect(n.status).toBe(1);
    });
  }
});
