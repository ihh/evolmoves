/**
 * BATCH G — THE COMBINATION-MATRIX SMOKE NET (backlog #174).
 *
 * WHY THIS FILE EXISTS.  Three consecutive batches shipped real defects that EVERY existing gate was
 * structurally incapable of seeing.  The 2026-10-27 gate-blindness audit
 * (`doc/findings/gate-blindness-audit-2026-10-27.md`) classified all 66 `native-cli-*` suites, the
 * 212 `engine-logsub-parity` describes and the 179 cargo tests by WHICH TWO TIERS they actually
 * compare, and found four structural blindness mechanisms:
 *
 *   1. TWO-HOP.  `native-cli-parity.test.ts` — 71 tests, the largest native gate — compares the native
 *      binary to `engine_run_mcmc_native`.  BOTH sides are the same Rust function, so it validates
 *      CLI→config wiring and says NOTHING about TS.  It is also the ONLY coverage of the 14 Mode-2
 *      tree priors.
 *   2. ZERO-HOP.  The entire resume family (10 files, 33 tests) compares native-straight to
 *      native-resume.  A systematic native-vs-TS divergence appears identically on both sides of that
 *      comparison and passes.
 *   3. NON-DEFAULT WEIGHTS.  A gate that passes `--weight-X 0` is blind to a narrowed move surface.
 *   4. INTERACTION-ZEROING.  73 `engine-logsub-parity` describes run `treeScale + branchSlide` ONLY and
 *      38 zero every Mode-1 builtin, so a defect needing two move classes live TOGETHER is invisible —
 *      which is how the live plain-`--time-tree` branch-length bug shipped (`native-cli-dated-bl-derive`).
 *
 * WHAT THIS FILE IS.  A data-driven sweep over (owner × move-class × mode) emitting native-vs-TS
 * byte-identity per cell, at DEFAULT move weights, so a future narrowing or divergence cannot hide in
 * an un-enumerated combination.  It is a SMOKE NET, not a backstop: short chains, broad coverage.
 * Every cell it does NOT cover is declared in `SKIPPED` below WITH A REASON — a silent omission is the
 * exact defect class this file exists to kill.
 *
 * Native is spawned with `--reproducible` (the Audit/ledger tier); without it the binary runs
 * ExecMode::Throughput, whose reassociated kernels are deliberately NOT cross-tier bit-identical.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');
const LG = path.join(DATA, 'lg.json');
const LG_C10 = path.join(DATA, 'lg-c10.json');
const ECM = path.join(DATA, 'ecm-rest.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const DNA_NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const DNA_ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

/** The cells this sweep deliberately does NOT cover, each with the reason.  Asserted non-empty by a
 *  test below so the list is part of the gate, not a comment that can rot. */
const SKIPPED: Array<[string, string]> = [
  ['--sample-dynfield', 'OMITTED FROM THE PORT BY DIRECTIVE (cap>2 TKF-DP dynamic latent field) — not a gap.'],
  ['--sample-tkfdp × anything', 'the cap-2 Potts partition peel costs ~15-60 s PER ITERATION on both tiers; covered at 4 iterations by native-cli-default-weights-parity and in full by native-cli-tkfdp.'],
  ['--sample-cmixture × align/topology', 'covered in depth (per-move isolation + C=20) by native-cli-cmixture-moves.'],
  ['owner × Mode-2 DATED TOPOLOGY for the 13 owners with TopoSet.dated=false', 'the engine refuses these BY NAME (OWNER_CAPS); refusal messages are pinned by native-cli-owner-caps / native-cli-latent-state-refusals. Only raser and gy94 permit dated topology, and both are covered below.'],
  ['--summed-out-msa × a substitution claimant', 'now REFUSED BY NAME (Batch G) — the refusal messages are pinned in the describe below, so the chain cannot run to be compared.'],
  ['--replica (MC3) × owner', 'covered by native-cli-replica / native-cli-replica-folded; the cold-rung comparison needs --rung-concurrency 1 on the TS side, a different invocation shape.'],
  ['GPU / ExecMode::Throughput tiers', 'deliberately NOT cross-tier bit-identical (the CLI fast-default flip, #154); this sweep pins the Audit tier via --reproducible.'],
];

interface Cell {
  /** Cell label: `<owner> × <move-class> × <mode>`. */
  name: string;
  flags: string[];
  model?: string;
  input: 'prot' | 'codon' | 'codon-dated' | 'dna';
  iters?: string;
  seed?: string;
  /** Non-vacuity: TS acceptance-report labels that MUST appear with a nonzero PROPOSED count.  The
   *  native binary prints nothing on a successful run, so non-vacuity is always read off the TS side.
   *  ⚠ THE VACUITY TRAP this guards: a move at weight 1 can be proposed once, rejected, and match TS
   *  meaninglessly.  A cell with no `movers` is asserting byte-identity only. */
  movers?: string[];
}

/** Counts `accepted / proposed` out of a TS acceptance-report line. */
function moverStats(stderr: string, label: string): { acc: number; prop: number } {
  const m = new RegExp(`${label.replace(/[(){}[\]]/g, '\\$&')}[^0-9]*(\\d+)\\s*/\\s*(\\d+)`).exec(stderr ?? '');
  return m ? { acc: Number(m[1]), prop: Number(m[2]) } : { acc: -1, prop: -1 };
}

const REALIGN = ['Subtree realignment', 'Branch realignment', 'Node realignment'];

const CELLS: Cell[] = [
  // ── AXIS 1: the three substitution owners that were in OWNER_CAPS but ABSENT from
  //    native-cli-default-weights-parity's 12-owner sweep.  Measured byte-identical by Batch G.
  { name: 'mixdom × align × Mode-1', flags: ['--mixdom'], model: LG, input: 'prot', movers: REALIGN },
  { name: 'branch-site-omega × param-only × Mode-1', flags: ['--branch-site-omega', 'A,B'], model: ECM, input: 'codon' },
  { name: 'branch-site-omega-moving × align × Mode-1', flags: ['--branch-site-omega', 'A,B', '--branch-site-omega-moving'],
    model: ECM, input: 'codon', movers: ['Branch realignment', 'Node realignment'] },

  // ── AXIS 2: the 14 Mode-2 TREE PRIORS.  Their ONLY previous coverage was `native-cli-parity`'s
  //    N9-mode2 describe — two-hop (native-vs-wasm) AND with all seven Mode-1 movers explicitly zeroed.
  //    Here each runs at DEFAULT weights, which keeps the three realign moves LIVE under the dated
  //    tree — the interaction shape that `engine-logsub-parity` §29 zeroes by construction and that the
  //    plain-`--time-tree` branch-length bug needed.
  { name: 'yule × realign × Mode-2', flags: ['--yule'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'birth-death × realign × Mode-2', flags: ['--birth-death'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'growth-coalescent-exp × realign × Mode-2', flags: ['--growth-coalescent-exp'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'growth-coalescent-logistic × realign × Mode-2', flags: ['--growth-coalescent-logistic'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'fbd × realign × Mode-2 (dated)', flags: ['--fbd', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'bdsky × realign × Mode-2 (dated)', flags: ['--bdsky', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'bdsir × realign × Mode-2 (dated)', flags: ['--bdsir', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'phydyn × realign × Mode-2 (dated)', flags: ['--phydyn', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'epiinf × realign × Mode-2 (dated)', flags: ['--epiinf', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'masco × realign × Mode-2 (structured)', flags: ['--masco', '--masco-deme-data', '--DEMES', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'bdmm × realign × Mode-2 (structured)', flags: ['--bdmm', '--bdmm-deme-data', '--DEMES', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'seir-phydyn × realign × Mode-2 (structured)', flags: ['--seir-phydyn', '--seir-phydyn-deme-data', '--DEMES', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  // strict clock — the κ↓=1 up-down Jacobian path, crossed with four priors.
  { name: 'yule × realign × Mode-2 strict-clock', flags: ['--yule', '--strict-clock', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'fbd × realign × Mode-2 strict-clock', flags: ['--fbd', '--strict-clock', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'bdsky × realign × Mode-2 strict-clock', flags: ['--bdsky', '--strict-clock', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },
  { name: 'masco × realign × Mode-2 strict-clock', flags: ['--masco', '--masco-deme-data', '--DEMES', '--strict-clock', '--DATES'], input: 'dna', iters: '120', movers: REALIGN },

  // ── AXIS 3: OWNER × DATED TOPOLOGY × REALIGN — the generalisation of the B3 defect shape beyond
  //    RASER.  `TopoSet::ALL` (dated: true) holds for exactly two owners; raser is pinned by
  //    native-cli-dated-bl-derive, and gy94 was gated by NOTHING.  The dated mover must ACCEPT and
  //    change the topology while the realign moves also run — a cell that forces only one is blind.
  { name: 'gy94 × dated-topology+realign × Mode-2', flags: ['--time-tree', '--sample-gy-omega', '--weight-timevalid-slide-mtm', '1'],
    model: ECM, input: 'codon-dated', iters: '200', seed: '11',
    movers: [...REALIGN, 'Time-valid subtree-slide'] },

  // ── AXIS 4: the trait CTMC — a THIRD additive likelihood factor (§A5), previously two-hop only.
  { name: 'trait-ctmc × align × Mode-1', flags: ['--trait-ctmc', 'x,y', '--trait-data', '--DEMES', '--trait-bssvs'],
    model: LG, input: 'prot', iters: '120', movers: REALIGN },

  // ── AXIS 5: the OPT-IN move surface (default weight 0 ⇒ reached by no default-weight gate) crossed
  //    with an owner.  BMTR is run at weight 6, NOT 1: at weight 1 it is proposed ~once, rejected, and
  //    matches TS meaninglessly — the documented vacuity trap.  The `movers` assertion below requires
  //    accepts, so the trap cannot recur silently.
  { name: 'gy94 × BMTR(w6) × Mode-1', flags: ['--sample-gy-omega', '--weight-batch-reattach', '6'],
    model: ECM, input: 'codon', iters: '40', movers: ['Batched multi-try reattachment'] },
  { name: 'mutsel × BMTR(w6) × Mode-1', flags: ['--sample-mutsel', '--weight-batch-reattach', '6'],
    model: ECM, input: 'codon', iters: '40', movers: ['Batched multi-try reattachment'] },
  { name: 'no-owner × sliceBranch(w1) × Mode-1', flags: ['--weight-slice-branch', '1'], model: LG, input: 'prot', iters: '40' },

  // ── AXIS 6: indel-factor owners + the composed partition model, at default weights.
  { name: 'mixfrag × align × Mode-1', flags: ['--mixfrag'], model: LG, input: 'prot', movers: REALIGN },
  { name: 'mixfrag-sampled × align × Mode-1', flags: ['--sample-mixfrag'], model: LG, input: 'prot', movers: REALIGN },
  { name: 'partition-unlinked-gtr × param-only × Mode-1', flags: ['--partition', '1-6:A,7-11:B', '--partition-model', 'unlinked-gtr'],
    model: LG, input: 'prot' },

  // ── AXIS 7: owner × Mode-2 (dated term-ops) WITHOUT dated topology — the realign-under-a-dated-tree
  //    interaction for an owner whose dated TOPOLOGY is refused but whose Mode-2 is allowed.
  { name: 'cat × realign × Mode-2', flags: ['--sample-cat', '--time-tree'], model: LG, input: 'prot', iters: '120', movers: REALIGN },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(
  `Batch G combination matrix: native mcmc -o == tsx mcmc -o at DEFAULT weights [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    const inputs: Record<string, string> = {};
    let datesPath = '';
    let demesPath = '';

    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-combo-'));
      inputs.prot = path.join(dir, 'prot.sto');
      inputs.codon = path.join(dir, 'codon.sto');
      inputs.dna = path.join(dir, 'dna.sto');
      inputs['codon-dated'] = path.join(dir, 'codon-dated.sto');
      fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
      fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
      fs.writeFileSync(inputs.dna, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${DNA_ROWS}\n//\n`);
      // The dated codon cell needs the UNROOTED topology: the rooted CODON_NWK carries a named
      // degree-2 root, which the Mode-2 warm-start collapses, changing the cell under test.
      fs.writeFileSync(inputs['codon-dated'], `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${CODON_ROWS}\n//\n`);
      datesPath = path.join(dir, 'dates.tsv');
      demesPath = path.join(dir, 'demes.tsv');
      fs.writeFileSync(datesPath, 'A\t2020.0\nB\t2020.5\nC\t2021.0\nD\t2021.5\n');
      fs.writeFileSync(demesPath, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
    });

    for (const c of CELLS) {
      test(`${c.name}: native == TS byte-for-byte`, () => {
        const tag = c.name.replace(/\W+/g, '_');
        const nOut = path.join(dir, `n-${tag}.sto`);
        const tOut = path.join(dir, `t-${tag}.sto`);
        // `--DATES` / `--DEMES` are placeholders substituted here so the table stays declarative.
        const expand = (f: string[]) =>
          f.flatMap(x => (x === '--DATES' ? ['--dates', datesPath] : x === '--DEMES' ? [demesPath] : [x]));
        // ★ NO `--weight-*` flags except where a cell deliberately turns on a default-0 move.
        const base = (o: string) => [
          '--input', inputs[c.input],
          ...(c.model ? ['-m', c.model] : ['--alphabet', c.input === 'dna' ? 'dna' : c.input.startsWith('codon') ? 'codon' : 'protein']),
          '--seed', c.seed ?? '42', '--iterations', c.iters ?? '20',
          ...expand(c.flags), '-o', o,
        ];
        const n = runNative(base(nOut));
        const t = runTS(base(tOut));
        expect(n.stderr ?? '').not.toContain('panicked at');
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));

        // NON-VACUITY, read off the TS acceptance report (the native prints nothing on success).
        for (const label of c.movers ?? []) {
          const s = moverStats(t.stderr ?? '', label);
          expect(s.prop).toBeGreaterThan(0);
          // A mover that is only ever REJECTED exercises the reject path alone; for the opt-in
          // topology movers (the vacuity trap) require real accepts.
          if (label.startsWith('Batched') || label.startsWith('Time-valid')) {
            expect(s.acc).toBeGreaterThan(0);
          }
        }
      });
    }

    test('the SKIPPED-cell list is declared, non-empty, and every entry carries a reason', () => {
      expect(SKIPPED.length).toBeGreaterThan(0);
      for (const [cell, reason] of SKIPPED) {
        expect(cell.length).toBeGreaterThan(0);
        expect(reason.length).toBeGreaterThan(20);
      }
    });
  },
);

/**
 * BATCH G — `--summed-out-msa` × every other claimant of the substitution factor.
 *
 * `native-cli-summed-out.test.ts` runs `--summed-out-msa` ALONE at default weights and passes (it is
 * byte-identical).  Every COMPOSITION of that owner was broken, and no gate covered any of them — the
 * single sharpest illustration of the audit's thesis.  Measured native-vs-TS before the fix:
 *
 *   --gtr          exit 0 / exit 0  ★ SILENT DIVERGE (byte 31)   --gamma 4       PANIC 101 / exit 0
 *   --invariable   exit 0 / exit 0  ★ SILENT DIVERGE (byte 31)   --sample-indel  PANIC 101 / exit 0
 *   --sample-cat   exit 0 RUNS / exit 1 REFUSES                  --sample-raser  PANIC 101 / exit 1
 *
 * Pinned on the stderr MESSAGE, never on the exit code alone: an exit code cannot say WHICH guard
 * fired, and that circularity is how the retracted "codon-model slideNode defect" survived a release.
 */
(ready ? describe : describe.skip)('Batch G: --summed-out-msa × a substitution claimant is refused BY NAME', () => {
  let dir: string;
  let inp: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-so-'));
    inp = path.join(dir, 'prot.sto');
    fs.writeFileSync(inp, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  // ⚠ `--sample-cmixture` needs the C-MIXTURE model: with a plain `-m lg.json` the model-load refusal
  // ("--sample-cmixture requires a profile-mixture model") fires FIRST, so the case would pin the wrong
  // guard — the exact message-vs-exit-code circularity these pins exist to avoid.
  // ⛔ **`--gtr` is NO LONGER HERE — W6.A-2 LIFTED that refusal (2026-11-27).**  Owner decision D-L
  // (option (ii)) was to FIX THE SCORING rather than flip the `summed-out` `ownsSubstitution`
  // declaration, because flipping it would make BOTH tiers refuse — a capability loss D-C forbids.  Two
  // native-side defects were fixed (the §A7 ancestral term-op's pool position, and `summed_out_ell`
  // evaluating the P_seq half at the LIVE rather than the BASE equilibrium); the composition is now
  // byte-identical native == TS and its gate lives in `native-cli-summed-out.test.ts`
  // ("W6.A-2: --summed-out-msa --gtr is byte-identical native == TS, and NON-VACUOUS").
  //
  // ★ This test BREAKING is what told us the lift had landed — the designed signal, not an accident:
  // a refusal pin should fail the day its refusal is deliberately retired, and the fix is to move the
  // row from the refusal list to a parity gate, never to loosen the assertion.
  // ⛔⛔ THESE SIX WERE ONE LIST ASSERTING ONE SENTENCE (`Deferred-by-name`) UNTIL 2026-12-26, and
  //    two of them went RED that day — the designed signal again.  A both-tier re-measurement split
  //    the `--summed-out-msa × claimant` guard in two: the REFERENCE REFUSES `--sample-cat` and
  //    `--sample-raser` as well (`validateLikelihoodOverrideOwnership`), so those are MIRRORS and their
  //    message deliberately no longer says "deferred-by-name" — nothing is deferred.  The repair is to
  //    assert the member's OWN sentence, which is STRICTLY STRONGER than the shared one it replaced:
  //    a mirror mis-filed as a port, or vice versa, now fails here.
  //    ⚠ `--sample-cmixture` is the one claimant that is still a PORT, and the mechanism is why: a
  //    C-mixture is `folded-exclusive`, so it FOLDS into `params.sub` instead of REGISTERING an
  //    override, the reference's override-ownership check never fires, and the reference runs it.
  //    (The full both-tier matrix, with the reference leg asserted, is
  //    `native-cli-summed-out-claimants.test.ts`; these cells are the message pins.)
  // ★★ A THIRD KIND, `defect`, ADDED 2026-12-28.  `--sample-indel` is no longer a PORT member: its
  //    port half SHIPPED (the indel-slide arm routes through `chain_target`) and what remains is a
  //    REFERENCE cache defect (GitHub #78).  ⛔ It needed its own kind rather than a re-pointed needle,
  //    because the `port` branch asserts *"IS funded work under D-C"* — which would be asserting that a
  //    reference defect is this port's work.
  const COMPOSITIONS: Array<[string, string[], 'port' | 'mirror' | 'defect', string?]> = [
    ['--gamma', ['--gamma', '4'], 'port'],
    ['--invariable', ['--invariable'], 'port'],
    ['--sample-indel', ['--sample-indel'], 'defect'],
    ['--sample-cat', ['--sample-cat'], 'mirror'],
    ['--sample-raser', ['--sample-raser'], 'mirror'],
    ['--sample-cmixture', ['--sample-cmixture'], 'port', LG_C10],
  ];

  for (const [label, extra, kind, model] of COMPOSITIONS) {
    test(`--summed-out-msa × ${label}: clean exit 1, named ${kind}, no panic`, () => {
      const r = runNative(['--input', inp, '-m', model ?? LG, '--seed', '42', '--iterations', '10',
        '--summed-out-msa', ...extra, '-o', path.join(dir, 'o.sto')]);
      expect(r.stderr ?? '').not.toContain('panicked at');   // was exit 101 for gamma/indel/raser
      expect(r.status).toBe(1);                              // clean die(), never a panic
      expect(r.stderr).toContain(`--summed-out-msa × ${label} is refused by name`);
      if (kind === 'defect') {
        // ★ a REFERENCE defect: it must name the measured mechanism and the upstream issue, and must
        //   claim NEITHER funded work NOR a mirror — the reference RUNS this composition, it just runs
        //   it against a stale-cached target.
        expect(r.stderr).toContain('scores P(align|seqs) at');
        expect(r.stderr).toContain('GitHub #78');
        expect(r.stderr).not.toContain('IS funded work under D-C');
        expect(r.stderr).not.toContain('so this is a MIRROR');
      } else if (kind === 'port') {
        expect(r.stderr).toContain('Deferred-by-name');
        expect(r.stderr).toContain('IS funded work under D-C');
        // ⛔ and it must NOT claim the reference refuses too — that would send a reader to a mirror
        //   and the port would never be done.
        expect(r.stderr).not.toContain('so this is a MIRROR');
      } else {
        expect(r.stderr).toContain('so this is a MIRROR, not a capability this binary lacks');
        // ⛔ the converse: a mirror must not advertise itself as deferred work.
        expect(r.stderr).not.toContain('Deferred-by-name');
      }
    });
  }

  test('W6.A-2: --summed-out-msa × --gtr is NO LONGER refused — it RUNS and agrees with TS', () => {
    // The mirror of the rows above: this composition must NOT be in the refusal list. Pinned positively
    // so a future edit that re-adds it (or a regression that re-introduces the divergence and tempts
    // someone to re-refuse) fails HERE rather than quietly shrinking the native's capability surface.
    const nOut = path.join(dir, 'w6a2-n.sto');
    const tOut = path.join(dir, 'w6a2-t.sto');
    const base = (o: string) => ['--input', inp, '-m', LG, '--seed', '42', '--iterations', '20',
      '--summed-out-msa', '--gtr', '-o', o];
    const n = runNative(base(nOut));
    const t = runTS(base(tOut));
    expect(n.stderr ?? '').not.toContain('refused by name');
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });

  test('CONTROL: --summed-out-msa ALONE is still byte-identical native == TS (the refusal is scoped)', () => {
    const nOut = path.join(dir, 'ctl-n.sto');
    const tOut = path.join(dir, 'ctl-t.sto');
    const base = (o: string) => ['--input', inp, '-m', LG, '--seed', '42', '--iterations', '20',
      '--summed-out-msa', '-o', o];
    const n = runNative(base(nOut));
    const t = runTS(base(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });
});

/**
 * ─────────────────────────────────────────────────────────────────────────────────────────────────
 * THE 2026-10-28 OWNER-COMPOSITION SWEEP (`doc/findings/owner-composition-sweep-2026-10-28.md`).
 *
 * 650 (owner × axis) cells probed native-vs-TS at DEFAULT move weights.  The cells below are the ones
 * that were BROKEN and are now fixed, each pinned in the shape that would have caught it:
 *
 *  ★ `-o` IS THE WRONG INSTRUMENT for a scoring defect.  `--mixfrag --gamma 4` was `-o`-identical for
 *    200 iterations while 51 of 60 TRACE rows differed; `--electric-monk --gamma 4` diverged from trace
 *    iteration 5 and only reached `-o` at it=42.  So every PARITY cell here compares `--trace` at
 *    `--thinning 1` AS WELL AS `-o`.  (The one documented exception is marked per-cell: a `--invariable`
 *    chain carries a PRE-EXISTING, owner-INDEPENDENT 1-ULP trace-logL canary — it reproduces on a plain
 *    `--invariable` run with no owner, flips no accept and leaves every state column identical, so those
 *    cells pin `-o` plus the trace's STATE columns.)
 *
 *  ★ EVERY REFUSAL IS PINNED ON THE MESSAGE, never on `status !== 0`: an exit code cannot say WHICH
 *    guard fired, and that circularity is how the retracted "codon-model slideNode defect" survived a
 *    release.  Where TS refuses too, the TS message is pinned in the same test so a TS-side fix makes
 *    the gate fail and the native refusal can be lifted deliberately.
 */

const runNativeTrace = (a: string[]) => runNative(a);

/** Read a trace TSV as rows of fields; `cols` selects which columns to compare. */
function traceCols(file: string, cols: number[]): string[] {
  return fs
    .readFileSync(file, 'utf-8')
    .trim()
    .split('\n')
    .map(line => cols.map(i => line.split('\t')[i]).join('\t'));
}

interface SweepCell {
  name: string;
  flags: string[];
  model?: string;
  input: 'prot' | 'codon' | 'codon-gap' | 'dna' | 'dna-iupac';
  /** omit `-m` entirely AND omit `--alphabet` — the modelless auto-detect path. */
  modelless?: boolean;
  iters?: string;
  seed?: string;
  movers?: string[];
  /** This cell's trace logL carries the pre-existing owner-independent 1-ULP `--invariable` canary;
   *  compare the trace's STATE columns only (iteration + tree_height + total_tree_length + aln_len). */
  invariableUlpCanary?: boolean;
}

/** `iteration, log_likelihood, tree_height, total_tree_length, alignment_length, …` */
const TRACE_ALL = [0, 1, 2, 3, 4];
const TRACE_STATE = [0, 2, 3, 4];

const SWEEP_CELLS: SweepCell[] = [
  // ── THE INDEL-OWNER × SUBSTITUTION-PARAMETER-SLIDE CLASS (the sweep's highest-severity defect).
  //    Six adjacent term-op arms hand-wrote `IndelFactor::Rates{..}` instead of reading the resident
  //    factor, so with an indel OWNER resident `new_ll − cur_ll` carried a spurious non-cancelling
  //    `logIndel_TKF92 − logIndel_owner` ⇒ a WRONG STATIONARY LAW, written back into `cur_ll` on accept.
  //    Fixed at ONE place (`EngineState::indel_factor`).  Both owners × all five slide families:
  { name: 'electric-monk × +Γ', flags: ['--electric-monk', '--gamma', '4'], model: LG, input: 'prot', iters: '60' },
  { name: 'electric-monk × +I', flags: ['--electric-monk', '--invariable'], model: LG, input: 'prot', iters: '60', invariableUlpCanary: true },
  { name: 'electric-monk × +I+Γ', flags: ['--electric-monk', '--gamma', '4', '--invariable'], model: LG, input: 'prot', iters: '150', invariableUlpCanary: true },
  { name: 'electric-monk × GTR', flags: ['--electric-monk', '--gtr'], model: LG, input: 'prot', iters: '60' },
  { name: 'mixfrag × +Γ', flags: ['--mixfrag', '--gamma', '4'], model: LG, input: 'prot', iters: '60', movers: REALIGN },
  { name: 'mixfrag × +I', flags: ['--mixfrag', '--invariable'], model: LG, input: 'prot', iters: '60', movers: REALIGN, invariableUlpCanary: true },
  { name: 'mixfrag × GTR', flags: ['--mixfrag', '--gtr'], model: LG, input: 'prot', iters: '60', movers: REALIGN },
  { name: 'mixfrag × gy94 (ω/κ slides)', flags: ['--mixfrag', '--sample-gy-omega'], model: ECM, input: 'codon', iters: '60', movers: REALIGN },

  // ── THE TRAIT-FACTOR × OWNER-REALIGN-FOLD CLASS.  `cat_realign_fold` / `branch_site_realign_fold`
  //    passed a literal `None` for the trait argument, so after the first ACCEPTED owner-realign
  //    `cur_ll` lost the trait contribution and every later accept compared against a corrupted value.
  { name: 'cat × trait-ctmc', flags: ['--sample-cat', '--trait-ctmc', 'x,y', '--trait-data', '--DEMES'],
    model: LG, input: 'prot', iters: '60', movers: REALIGN },
  // ── THE UNBOUNDED branch-ω CATCH-ALL ARM (`bo_code >= 67` with no upper bound) swallowed every op
  //    family numbered above 67 — SEIR 99-103 and trait 104-107 — and indexed `grid_omegas[code−67]`.
  { name: 'branch-omega × trait-ctmc (op codes 104-107)', flags: ['--branch-omega', 'A,B', '--trait-ctmc', 'x,y', '--trait-data', '--DEMES'],
    model: ECM, input: 'codon', iters: '60' },
  { name: 'branch-omega × seir-phydyn (op codes 99-103)', flags: ['--branch-omega', 'A,B', '--seir-phydyn', '--seir-phydyn-deme-data', '--DEMES'],
    model: ECM, input: 'codon', iters: '40', movers: ['seirphydyn.gammaSlide'] },

  // ── INGEST.  Both were SILENT WRONG ANSWERS diverging at n=1 with identical branch lengths (i.e. not
  //    a chain divergence at all): `is_gap_token` matched one-char tokens only, so a codon gap `---`
  //    destroyed the whole row; and the residue decode resolved against the BASE alphabet, so any IUPAC
  //    degenerate code also destroyed the row.  Native then emitted a zero-homology MSA, exit 0.
  { name: 'ingest: GAPPED codon (---) × gy94', flags: ['--sample-gy-omega'], model: ECM, input: 'codon-gap', iters: '20' },
  { name: 'ingest: IUPAC N/R with a #=GF NH tree', flags: [], input: 'dna-iupac', iters: '20' },
  //    And the modelless path: `-m` carried `default_value = "jc69"`, so a copied TS command line with
  //    no `-m` ran JC69 + the native indel defaults instead of TS's auto-detected modelless HKY85.
  { name: 'ingest: modelless (no -m) DNA auto-detect', flags: [], input: 'dna', modelless: true, iters: '20' },
  { name: 'ingest: modelless (no -m) protein auto-detect', flags: [], input: 'prot', modelless: true, iters: '20' },

  // ─────────────────────────────────────────────────────────────────────────────────────────────────
  // ★ 2026-10-29 FOLLOW-UP CELLS.  Everything below was found by RE-MEASURING the sweep's own cells
  // against the shipped fix, so each is a defect the 2026-10-28 gate did not cover.

  // ── THE λ-PRIOR MEAN WAS A RESTATED CONSTANT (owner-INDEPENDENT, a flagship flag).  `indel_h` read
  //    `1/LAMBDA` with the MODELLESS 0.05 while TS reads `1/params.indel.lambda` — the MODEL's λ.  With
  //    `-m lg.json` (insrate 0.01) that is h = 20 native vs h = 100 TS, and `−h·Δλ` does NOT cancel in
  //    the accept delta, so the rateScale axis occasionally FLIPPED an accept.  `-o` was SAME on several
  //    of these runs, so a `-o`-only cell would have passed: these need the TRACE, and they need enough
  //    iterations for a flip (the first divergence was at trace line 9-17 depending on seed, and the
  //    DEFAULT-weight run first diverged at 134).  200 iterations, two seeds.
  { name: '--sample-indel × a MODEL FILE (λ-prior mean)', flags: ['--sample-indel'], model: LG, input: 'prot', iters: '200',
    movers: ['indelRatesPrior.indelRateScale', 'indelRatesPrior.indelKappaSlide', 'indelRatesPrior.indelRSlide'] },
  { name: '--sample-indel × a MODEL FILE (seed 11)', flags: ['--sample-indel'], model: LG, input: 'prot', iters: '200', seed: '11',
    movers: ['indelRatesPrior.indelRateScale'] },
  { name: '--sample-indel × mixfrag (the SAME λ-prior root cause)', flags: ['--sample-indel', '--mixfrag'], model: LG, input: 'prot', iters: '200',
    movers: ['indelRatesPrior.indelRateScale'] },

  // ── IUPAC INPUT × AN OWNER.  The 2026-10-28 finding recorded IUPAC ingest as fixed "for EVERY OWNER";
  //    measured, it was fixed for no-owner / +Γ / +I / cat / partition only, and the m·A compound owners
  //    PANICKED (exit 101 in the Felsenstein leaf fill).  The pre-existing cell carries NO owner flags,
  //    which is exactly the gate-shape blindness this file exists to kill — one axis over.
  { name: 'ingest: IUPAC N/R × --sample-cat', flags: ['--sample-cat'], input: 'dna-iupac', iters: '20' },
  { name: 'ingest: IUPAC N/R × --partition', flags: ['--partition', '1-5:A,6-10:B'], input: 'dna-iupac', iters: '20' },
  { name: 'ingest: IUPAC N/R × +Γ', flags: ['--gamma', '4'], input: 'dna-iupac', iters: '20' },

  // ── OWNER × `--local-envelope`.  The CAT panic was isolated to CAT; every other owner is identical
  //    under the local envelope, and nothing gated that.
  { name: '--local-envelope × --mixdom', flags: ['--local-envelope', '--mixdom'], model: LG, input: 'prot', iters: '25' },
  { name: '--local-envelope × --summed-out-msa', flags: ['--local-envelope', '--summed-out-msa'], model: LG, input: 'prot', iters: '25' },
  { name: '--local-envelope × --sample-raser', flags: ['--local-envelope', '--sample-raser'], model: LG, input: 'prot', iters: '25' },

  // ── OWNER × A NONZERO MODE-2 DATED-TOPOLOGY WEIGHT.  TS ZEROES timeValidSlide for a fixed-topology /
  //    fixed-alignment owner and RUNS; the native refused the whole run because the forcing predicates
  //    were bound AFTER the mode2 wire was written.  The NO-OWNER cell is the non-vacuity control: the
  //    dated mover must actually propose and accept there, or the cell proves only that it was zeroed.
  { name: 'dated-topology weight × no owner (control: the mover RUNS)',
    flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1'], input: 'dna', iters: '30',
    movers: ['Time-valid subtree-slide'] },
  { name: 'dated-topology weight × --sample-raser-persite (TS zeroes it)',
    flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1', '--sample-raser-persite'],
    model: LG, input: 'prot', iters: '30' },
  { name: 'dated-topology weight × --sample-site-omega', flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1', '--sample-site-omega'],
    model: ECM, input: 'codon', iters: '30' },
  { name: 'dated-topology weight × --partition', flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1', '--partition', 'codon'],
    model: ECM, input: 'codon', iters: '30' },

  // ── CONTROLS for the sparse-Q refusal: the premise is SPARSITY, not partitions and not codons.  A
  //    DENSE base Q under the same unlinked-gtr flags runs, and `linked-rate` on the SPARSE Q runs
  //    (it never builds a per-category Dirichlet) — so the refusal above cannot be over-broad.
  { name: 'unlinked-gtr × a DENSE base Q (control)', flags: ['--partition', '1-6:A,7-11:B', '--partition-model', 'unlinked-gtr'],
    model: LG, input: 'prot', iters: '20' },
  { name: 'linked-rate × a SPARSE base Q (control)', flags: ['--partition', 'codon'], model: ECM, input: 'codon', iters: '20' },

  // ── CELLS THAT WERE FIXED BY THE 2026-10-28 PASS BUT LEFT UNGATED.  A fixed cell with no gate can
  //    regress silently, which is the whole thesis of this file.
  //    `--final-target` × electric-monk was attributed to the same `IndelFactor::Rates` re-spelling as
  //    mixfrag, and `EngineState::indel_factor()` fixed it — but the shipped sweep cells cover
  //    electric-monk × {+Γ, +I, +I+Γ, GTR} only, and nothing anywhere exercised `--final-target` with an
  //    indel owner (`grep -rn final-target ts/__tests__/native-cli-*` found no such cell).  150
  //    iterations, because the pre-fix divergence was a constant offset that only reaches `-o` late.
  { name: 'electric-monk × --final-target (plain target)', flags: ['--electric-monk', '--FINALTARGET'],
    model: LG, input: 'prot', iters: '150' },
  //    `branch_site_realign_fold`'s trait thread: bdbcea10 fixed TWO distinct sites (align/moves.rs:632
  //    cat and :785 branch-site), and the shipped gate exercises the cat site plus the branch-omega
  //    op-code arm — nothing exercised the branch-SITE fold.  Forced to accept realigns: TS reports
  //    Branch realignment 4/4 and Node realignment 6/7, so the fold really runs.
  { name: 'branch-site-omega-moving × trait-ctmc', flags: ['--branch-site-omega', 'A,B', '--branch-site-omega-moving', '--trait-ctmc', 'x,y', '--trait-data', '--DEMES'],
    model: ECM, input: 'codon', iters: '40',
    movers: ['Branch realignment', 'Node realignment', 'traitCTMC[phylogeography.deme].trait.rateSlide'] },
  { name: 'dated-topology weight × --branch-omega', flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1', '--branch-omega', 'A,B'],
    model: ECM, input: 'codon', iters: '30' },
  { name: 'dated-topology weight × --sample-cat', flags: ['--time-tree', '--yule', '--weight-timevalid-slide', '1', '--sample-cat'],
    model: LG, input: 'prot', iters: '30' },
];

(ready ? describe : describe.skip)('2026-10-28 sweep: the fixed cells are native == TS (-o AND --trace)', () => {
  let dir: string;
  const inputs: Record<string, string> = {};
  let demesPath = '';

  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-sweep-'));
    inputs.prot = path.join(dir, 'prot.sto');
    inputs.codon = path.join(dir, 'codon.sto');
    inputs['codon-gap'] = path.join(dir, 'codon-gap.sto');
    inputs.dna = path.join(dir, 'dna.sto');
    inputs['dna-iupac'] = path.join(dir, 'dna-iupac.sto');
    fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
    fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
    // A GAPPED codon fixture: `---` must be read as a whole-token gap, not as an undecodable residue.
    fs.writeFileSync(
      inputs['codon-gap'],
      `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n` +
        ['A TTTGGGAAACCCGAT', 'B TTCGGA---CCCGAC', 'C TTAGGGAATCCGGAT', 'D TTT---AAACCAGAA'].join('\n') +
        '\n//\n',
    );
    fs.writeFileSync(inputs.dna, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${DNA_ROWS}\n//\n`);
    fs.writeFileSync(
      inputs['dna-iupac'],
      `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n` +
        ['A ACGTACGTAC', 'B ACGTACNTTC', 'C AGRTACGTAC', 'D ACGTACCTNC'].join('\n') +
        '\n//\n',
    );
    demesPath = path.join(dir, 'demes.tsv');
    fs.writeFileSync(demesPath, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
  });

  for (const c of SWEEP_CELLS) {
    test(`${c.name}: -o + trace identical`, () => {
      const tag = c.name.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`);
      const tOut = path.join(dir, `t-${tag}.sto`);
      const nTr = path.join(dir, `n-${tag}.tsv`);
      const tTr = path.join(dir, `t-${tag}.tsv`);
      const expand = (f: string[]) =>
        f.flatMap(x => (x === '--DEMES' ? [demesPath] : x === '--FINALTARGET' ? ['--final-target', c.model ?? LG] : [x]));
      const modelArgs = c.modelless
        ? []
        : c.model
          ? ['-m', c.model]
          : ['--alphabet', c.input.startsWith('dna') ? 'dna' : c.input.startsWith('codon') ? 'codon' : 'protein'];
      const base = (o: string, tr: string) => [
        '--input', inputs[c.input], ...modelArgs,
        '--seed', c.seed ?? '42', '--iterations', c.iters ?? '20',
        '--thinning', '1', '--trace', tr,
        ...expand(c.flags), '-o', o,
      ];
      const n = runNativeTrace(base(nOut, nTr));
      const t = runTS(base(tOut, tTr));
      expect(n.stderr ?? '').not.toContain('panicked at');
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
      const cols = c.invariableUlpCanary ? TRACE_STATE : TRACE_ALL;
      expect(traceCols(nTr, cols)).toEqual(traceCols(tTr, cols));
      for (const label of c.movers ?? []) {
        expect(moverStats(t.stderr ?? '', label).prop).toBeGreaterThan(0);
      }
    });
  }

  /** THE `--replica` SWAP-INTERVAL NORMALISATION.  TS bumps `--swap-interval` up to `--thinning`
   *  (a block shorter than the stride records no samples) and prints a note; the native did neither, so
   *  a copied TS replica command line ran a DIFFERENT chain with both tiers at exit 0. */
  test('--replica --swap-interval < --thinning: native applies the TS bump (and says so)', () => {
    const nOut = path.join(dir, 'rep-n.sto');
    const tOut = path.join(dir, 'rep-t.sto');
    const base = (o: string) => ['--input', inputs.prot, '-m', LG, '--seed', '42', '--iterations', '40',
      '--thinning', '10', '--replica', '--rungs', '3', '--swap-interval', '5', '-o', o];
    const n = runNative(base(nOut));
    const t = runTS([...base(tOut), '--rung-concurrency', '1']);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    expect(n.stderr).toContain('bumping swap interval to 10');
    expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
  });
});

/**
 * THE REFUSAL HALF of the sweep.  Each cell was a PANIC (exit 101), a WRONG-REASON message, or an
 * UNFAITHFUL-PERMISSIVE exit 0 where TS refuses.  Pinned on the MESSAGE.
 */
(ready ? describe : describe.skip)('2026-10-28 sweep: the refusals are named, graceful, and TS-matched', () => {
  let dir: string;
  let prot = '';
  let demes = '';
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-sweep-ref-'));
    prot = path.join(dir, 'prot.sto');
    demes = path.join(dir, 'demes.tsv');
    fs.writeFileSync(prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
    fs.writeFileSync(demes, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
  });
  const nat = (extra: string[], model = LG) =>
    runNative(['--input', prot, '-m', model, '--seed', '42', '--iterations', '10', ...extra,
      '-o', path.join(dir, 'o.sto')]);
  const ts = (extra: string[], model = LG) =>
    runTS(['--input', prot, '-m', model, '--seed', '42', '--iterations', '10', ...extra,
      '-o', path.join(dir, 'ot.sto')]);

  // ── THE ORDERING DEFECT: a model-DERIVED seed ran before the composition census, so `--gtr` with a
  //    profile-mixture owner PANICKED (the C-mixture loader's placeholder ZERO Q reached
  //    `gtr_params_from_rate_matrix`) and a codon precondition reported the WRONG REASON.  Both are now
  //    the TS-identical exclusivity message, because the census is hoisted above every derived check.
  const EXCLUSIVITY: Array<[string, string[], string]> = [
    ['--gtr × --sample-cmixture', ['--gtr', '--sample-cmixture'],
      '--gtr / --sample-cmixture each own the substitution-felsenstein likelihood factor; choose one.'],
    ['--gtr × --sample-tkfdp', ['--gtr', '--sample-tkfdp'],
      '--gtr / --sample-tkfdp each own the substitution-felsenstein likelihood factor; choose one.'],
    ['--sample-cmixture × --sample-gy-omega', ['--sample-cmixture', '--sample-gy-omega'],
      '--sample-cmixture / --sample-gy-omega each own the substitution-felsenstein likelihood factor; choose one.'],
  ];
  for (const [label, extra, msg] of EXCLUSIVITY) {
    test(`${label}: exclusivity message, no panic, TS-identical`, () => {
      const r = nat(extra, LG_C10);
      expect(r.stderr ?? '').not.toContain('panicked at');   // was exit 101 for the --gtr pair
      expect(r.status).toBe(1);
      expect(r.stderr).toContain(msg);
      expect(ts(extra, LG_C10).stderr).toContain(msg);       // the TS text this pins to
    });
  }

  // ── THE `is_trivial()`-vs-SEEDED-VALUE DEFECT: `--invariable` SEEDS `p_inv = 0`, so an owner's
  //    trivial-mixture guard (keyed off the numeric value) did not fire and the config reached the
  //    `(q, pi, table)` coherence assert ⇒ exit 101.  Keyed off the STRUCTURE flags now, and the CLI
  //    census carries the two rows that had drifted from the TS registry.
  const MIX_CONFLICT: Array<[string, string[]]> = [
    ['--sample-raser-persite × --invariable', ['--sample-raser-persite', '--invariable']],
    ['--sample-raser-persite × --gamma', ['--sample-raser-persite', '--gamma', '4']],
    ['--sample-tkfdp × --gamma', ['--sample-tkfdp', '--gamma', '4']],
  ];
  for (const [label, extra] of MIX_CONFLICT) {
    test(`${label}: mutually-exclusive message, no panic, TS-identical`, () => {
      const r = nat(extra);
      expect(r.stderr ?? '').not.toContain('panicked at');
      expect(r.status).toBe(1);
      expect(r.stderr).toContain('mutually exclusive (distinct substitution sub-models); choose one.');
      const tr = ts(extra);
      expect(tr.status).not.toBe(0);
      expect(tr.stderr).toContain('mutually exclusive (distinct substitution sub-models); choose one.');
    });
  }

  // ── THE MISSING CLI MIRROR: the engine's OWNER_CAPS dated-topology refusal existed only as an
  //    `assert!`, so a correct, well-worded deferral was delivered as exit 101.  Now DERIVED from the
  //    same table (`owner_caps_refusal`).
  test('--sample-cmixture × dated topology: graceful exit 1 carrying the row message', () => {
    const r = runNative(['--input', prot, '-m', LG_C10, '--seed', '42', '--iterations', '10',
      '--sample-cmixture', '--time-tree', '--weight-timevalid-slide', '5', '-o', path.join(dir, 'o.sto')]);
    expect(r.stderr ?? '').not.toContain('panicked at');
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('Mode-2 dated-topology (timeValidSlide / timeValidSlideMtm) is not gated');
  });

  // ── THE TRAIT × BOTH-FACTOR-OWNER COMPOSITION — ★★ RE-BASELINED 2026-12-27 FROM A REFUSAL PIN TO A
  //    BYTE-IDENTITY PIN, because the composition was PORTED (port-debt I-21).  These three cells used
  //    to assert the native REFUSES while the reference RUNS (a declared narrowing).  Their going red
  //    is the DESIGNED signal — a refusal pin should fail the day its refusal is deliberately retired —
  //    and the rule this estate has now paid for eight times is that the response is to re-baseline
  //    STRICTLY STRONGER, never to loosen or delete.
  //
  //    ⛔ WHAT THE REFUSAL REPLACED, kept because it is what the new assertion has to exclude: those
  //    owners carry their OWN target, which had no additive trait term, so the trait factor was dropped
  //    from `cur_ll` and then CLOBBERED by the trait term-ops.  ✔ MEASURED before the fix: BOTH tiers
  //    ran all three compositions at exit 0 and disagreed on EVERY trace row by a constant
  //    -2.77996264317232 (mixdom) / -2.77996264317233 (summed-out) — two unrelated owner targets off
  //    their references by the SAME number to 1e-14, which can only be one shared additive factor.
  //
  //    ★ SO A BARE exit-0 CHECK WOULD BE SATISFIED BY THE DEFECT ITSELF, which is why each cell pins
  //    the TRACE byte-for-byte rather than the exit code: the pre-fix binary exits 0 and writes a
  //    perfectly plausible output file.  The `-o` layer alone is also too weak here — this estate has
  //    measured it blind to a 51-of-60-row trace divergence — so both layers are compared.
  const TRAIT_COMPOSED: Array<[string, string[]]> = [
    ['--sample-mixdom', ['--sample-mixdom']],
    ['--mixdom', ['--mixdom']],
    ['--summed-out-msa', ['--summed-out-msa']],
  ];
  for (const [label, extra] of TRAIT_COMPOSED) {
    test(`--trait-ctmc × ${label}: runs and is byte-identical to the reference`, () => {
      const traceN = path.join(dir, 'tc.n.tsv');
      const traceT = path.join(dir, 'tc.t.tsv');
      const argv = [...extra, '--trait-ctmc', 'x,y', '--trait-data', demes,
        '--iterations', '120', '--trace'];
      const r = runNative(['--input', prot, '-m', LG, '--seed', '42', ...argv, traceN,
        '--thinning', '1', '-o', path.join(dir, 'o.sto')]);
      const t = runTS(['--input', prot, '-m', LG, '--seed', '42', ...argv, traceT,
        '--thinning', '1', '-o', path.join(dir, 'ot.sto')]);
      expect(r.stderr ?? '').not.toContain('panicked at');
      expect(r.status).toBe(0);
      expect(t.status).toBe(0);
      // ⛔ The retired sentence must be ABSENT — a shared needle cannot report a refusal whose reason
      //    moved, and this one asserted a fact that is now false for every owner.
      expect(r.stderr ?? '').not.toContain('--trait-ctmc composed with');
      // ★ THE LOAD-BEARING LEG: byte-identical on the per-iteration TRACE *and* `-o`.
      const tn = fs.readFileSync(traceN, 'utf8');
      const tt = fs.readFileSync(traceT, 'utf8');
      expect(tn).toBe(tt);
      expect(fs.readFileSync(path.join(dir, 'o.sto'), 'utf8'))
        .toBe(fs.readFileSync(path.join(dir, 'ot.sto'), 'utf8'));
      // ★ NON-VACUITY: a FROZEN chain would be byte-identical for an uninteresting reason, and a
      //   frozen chain is exactly what a mis-scored target can produce (measured on --sample-cmixture,
      //   4 of 60 distinct values).  The trait moves must also have FIRED — read off the reference's
      //   own acceptance table, since the native prints nothing on success.
      const rows = tn.trim().split('\n').slice(1);
      const distinct = new Set(rows.map(l => l.split('\t')[1]));
      expect(distinct.size).toBeGreaterThan(10);
      expect(t.stderr ?? '').toMatch(/trait\.(rateSlide|exchMove|freqMove)\s+\d+\s*\/\s*\d+/);
    }, 600_000);
  }

  // ── UNFAITHFUL-PERMISSIVE: the native exited 0 with EMPTY stderr where TS refuses BY NAME.
  //    ⛔ `--checkpoint × --time-tree` is DELIBERATELY ABSENT from this list.  TS refuses it, but the
  //    native Mode-2 checkpoint/resume is a SHIPPED, GATED capability (`native-cli-resume-mode2.test.ts`
  //    "C1 (I3b slice)": straight == resume byte-identical, constant-coalescent AND Yule, because
  //    `Snapshot.mode2` captures the whole drifted `Mode2State`).  Mirroring the TS refusal there would
  //    DELETE tested functionality — a native SUPERSET, not an unfaithfulness.  `--adapt-weights` IS
  //    refused because the snapshot has no adapt field at all, so a resume would silently reset the
  //    adapted weights: the refusal is substantively right, not merely mirrored.
  const TS_MIRRORED: Array<[string, string[], string]> = [
    ['--checkpoint × --adapt-weights', ['--checkpoint', 'CK', '--adapt-weights'],
      '--checkpoint / --resume is not compatible with --adapt-weights'],
    ['non-conforming --constraint', ['--constraint', 'A,C'],
      "the initial tree does not make constrained/calibrated clade 'A,C' monophyletic"],
  ];
  for (const [label, extra, msg] of TS_MIRRORED) {
    test(`${label}: native now mirrors the TS refusal`, () => {
      const sub = extra.map(x => (x === 'CK' ? path.join(dir, 'ck.json') : x));
      const r = nat(sub);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain(msg);
      const tr = ts(sub);
      expect(tr.status).not.toBe(0);
      expect(tr.stderr).toContain(msg);
    });
  }

  // ── FLAG SURFACE: the five TS `mcmc` flags that were UNDEFINED here (clap exit 2 "unexpected argument")
  //    and `--strict-input` (now IMPLEMENTED) are gated in `native-cli-flag-surface.test.ts`, which is that
  //    gate's declared purpose — NOT duplicated here.
});

/**
 * ─────────────────────────────────────────────────────────────────────────────────────────────────
 * ★ 2026-10-29 — THE REFUSALS THAT USED TO BE PANICS.
 *
 * Three engine `assert!`s were reachable from the CLI with no graceful mirror, so a config that
 * should have exited 1 with a well-worded deferral exited **101** with a backtrace instead.  Each is
 * now DERIVED from a declarative `OwnerCaps` row, so the question is total over owners and adding an
 * owner needs no CLI edit:
 *
 *   owns_indel              `--mixdom --sample-indel`           was exit 101
 *   composes_with_extended_obs  IUPAC input × an m·A owner      was exit 101
 *   allows_local_envelope   `--sample-cat --local-envelope`     was exit 101
 *
 * Every assertion below pins the stderr MESSAGE and separately asserts the stderr does NOT contain
 * "panicked at" — an exit code alone cannot say WHICH guard fired, and that circularity is how the
 * retracted "codon-model slideNode defect" survived a release.
 */
(ready ? describe : describe.skip)('2026-10-29: the engine asserts that had no graceful CLI mirror', () => {
  let dir: string;
  let prot: string;
  let codon: string;
  let iupac: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mirror-'));
    prot = path.join(dir, 'prot.sto');
    codon = path.join(dir, 'codon.sto');
    iupac = path.join(dir, 'iupac.sto');
    fs.writeFileSync(prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
    fs.writeFileSync(codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
    fs.writeFileSync(iupac, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n` +
      ['A ACGTACGTAC', 'B ACGTACNTTC', 'C AGRTACGTAC', 'D ACGTACCTNC'].join('\n') + '\n//\n');
  });

  const CASES: Array<[string, () => string[], string]> = [
    // `owns_indel` — the capability bit that had NO mirror at all, while its structural sibling
    // `--summed-out-msa --sample-indel` exited 1 only because someone hand-wrote that one pairing.
    // ★★ RE-BASELINED 2026-12-28, STRICTLY STRONGER.  `owns_indel` was doing double duty and was SPLIT:
    //    it still means *"this owner computes the indel factor"* (a structural mirror of the TypeScript
    //    registry, so it cannot be flipped), while base-RATE sampling moved to
    //    `composes_with_indel_rate_sampling`.  ⇒ these two now trip the NEW message, which says WHY
    //    (`mixdom_target` never reads λ/μ/r) and records that the REFERENCE RUNS the composition —
    //    ✔ MEASURED, protein fixture, exit 0, `indelRSlide 1/1`.  The old needle named the bit; this one
    //    names the mechanism and the measurement, which is what a reader needs to act.
    ['--mixdom × --sample-indel', () => ['--input', prot, '-m', LG, '--mixdom', '--sample-indel'],
      'never reads the base indel rates'],
    ['--sample-mixdom × --sample-indel', () => ['--input', prot, '-m', LG, '--sample-mixdom', '--sample-indel'],
      'never reads the base indel rates'],
    // `composes_with_extended_leaf_obs`, reached by the IUPAC producer (the gaps-as-missing producer is
    // a SEPARATE bit, pinned in native-cli-electric-monk-mixture).  The two bits are separate because
    // merging them narrowed a passing config: `native-cli-tkfdp`'s `*` internal-node placeholder rows
    // also set `uses_extended`, and `--sample-tkfdp` works there.  TS also fails on these two, so
    // refusing is not a narrowing — it replaces a raw panic with a named refusal.
    ['IUPAC input × --sample-raser', () => ['--input', iupac, '--alphabet', 'dna', '--sample-raser'],
      'composed with --sample-raser is deferred-by-name'],
    ['IUPAC input × --sample-raser-persite', () => ['--input', iupac, '--alphabet', 'dna', '--sample-raser-persite'],
      'composed with --sample-raser-persite is deferred-by-name'],
    // `allows_local_envelope` — isolated to CAT by measurement; every other owner is byte-identical
    // under --local-envelope and those cells are in SWEEP_CELLS above.
    ['--sample-cat × --local-envelope', () => ['--input', prot, '-m', LG, '--sample-cat', '--local-envelope'],
      'CAT alignSubtree + --local-envelope is deferred-by-name'],
    // ── The +I+Γ CORNER of the owner × rate-mixture census.  The shipped MIX_CONFLICT table pins
    //    `--sample-raser-persite × --invariable` and `× --gamma` but NOT the PAIR, so the corner of the
    //    Pattern-5 fix (`is_trivial()` vs the SEEDED p_inv = 0) had no pin of its own.  Both tiers emit
    //    this message character-for-character.
    ['--sample-raser-persite × +I+Γ', () => ['--input', prot, '-m', LG, '--sample-raser-persite', '--gamma', '4', '--invariable'],
      '--sample-raser-persite and --gamma are mutually exclusive (distinct substitution sub-models); choose one.'],
    // ── A SILENT NO-OP, not a panic: `--partition-model unlinked-gtr` on a SPARSE base Q seeded every
    //    category's ρ_k at the BOUNDARY of its Dirichlet prior, so the chain rejected everything forever
    //    and still wrote a plausible 448-byte Stockholm (measured: ONE distinct trace triple across 20
    //    iterations).  TS dies loudly.  Keyed on SPARSITY, which the dense-Q cell below controls for.
    ['unlinked-gtr × a SPARSE base Q', () => ['--input', codon, '-m', ECM, '--partition', 'codon', '--partition-model', 'unlinked-gtr'],
      '--partition-model unlinked-gtr needs a base model whose exchangeabilities are all POSITIVE'],
  ];

  for (const [label, args, msg] of CASES) {
    test(`${label}: graceful exit 1 with the row's own message, never a panic`, () => {
      const r = runNative([...args(), '--seed', '42', '--iterations', '20', '-o', path.join(dir, 'x.sto')]);
      expect(r.stderr ?? '').not.toContain('panicked at');
      expect(r.stderr ?? '').toContain(msg);
      expect(r.status).toBe(1);
    });
  }
});

/**
 * ─────────────────────────────────────────────────────────────────────────────────────────────────
 * ★ 2026-10-29 — `--samples` × AN UNSIMULABLE FACTOR PLUGIN: the `#=GF param.unsimulable` MARKER.
 *
 * TS derives a per-record `#=GF param.unsimulable <cliFlags>` line from `factorPluginRegistry` minus
 * `SIMULABLE_FACTOR_PLUGINS` = {gtr, c-mixture}.  `grep -rc unsimulable rust/src/` returned ZERO, so
 * a natively-produced `--samples` file silently DROPPED it.  That is not cosmetic: TS
 * `posterior-predictive` REFUSES a trace carrying the marker, so the native file lost the guard and
 * would be simulated from.  MEASURED before the fix with `--summed-out-msa --samples`: both tiers
 * exit 0, `-o` byte-SAME, and the samples files differed by EXACTLY the added TS marker lines, one
 * per record, every other byte identical — the sharpest possible "`-o` is the wrong instrument" case,
 * since `-o` can never see it.
 *
 * The native payload is DERIVED from the embedded `plugin_descriptors.json` (the factor plugins are
 * exactly the descriptors declaring `factorComposition`, and the dump preserves registry order), so
 * the flag SET and its ORDER both follow TS without a hand list.
 */
(ready ? describe : describe.skip)('2026-10-29: --samples carries the #=GF param.unsimulable marker', () => {
  let dir: string;
  let prot: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-unsim-'));
    prot = path.join(dir, 'prot.sto');
    fs.writeFileSync(prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
  });

  // Every owner here PASSES the native `--samples` refusal, so the file is actually written and can be
  // compared.  `expectMarker` is the exact payload TS emits (absent for a plain run).
  const CASES: Array<[string, string[], string | null]> = [
    ['plain (no factor plugin)', [], null],
    ['--summed-out-msa', ['--summed-out-msa'], '--summed-out-msa'],
    ['--mixfrag', ['--mixfrag'], '--mixfrag'],
    ['--electric-monk', ['--electric-monk'], '--electric-monk'],
  ];

  for (const [label, extra, marker] of CASES) {
    test(`${label}: the native samples file is byte-identical to TS`, () => {
      const tag = label.replace(/\W+/g, '_');
      const nS = path.join(dir, `n-${tag}.sto`);
      const tS = path.join(dir, `t-${tag}.sto`);
      const args = (smp: string, o: string) => ['--input', prot, '-m', LG, '--seed', '42',
        '--iterations', '20', '--thinning', '5', ...extra, '--samples', smp, '-o', o];
      const n = runNative(args(nS, path.join(dir, `n-${tag}-o.sto`)));
      const t = runTS(args(tS, path.join(dir, `t-${tag}-o.sto`)));
      expect(n.stderr ?? '').not.toContain('panicked at');
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nTxt = fs.readFileSync(nS, 'utf-8');
      expect(nTxt).toBe(fs.readFileSync(tS, 'utf-8'));
      // NON-VACUITY: assert the marker is actually PRESENT (or absent) as expected — a byte-comparison
      // of two files that both lack the marker would pass meaninglessly, which is exactly how the
      // omission survived.
      if (marker === null) expect(nTxt).not.toContain('param.unsimulable');
      else expect(nTxt).toContain(`#=GF param.unsimulable ${marker}`);
    });
  }
});
