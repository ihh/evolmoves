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
  const COMPOSITIONS: Array<[string, string[], string?]> = [
    ['--gtr', ['--gtr']],
    ['--gamma', ['--gamma', '4']],
    ['--invariable', ['--invariable']],
    ['--sample-indel', ['--sample-indel']],
    ['--sample-cat', ['--sample-cat']],
    ['--sample-raser', ['--sample-raser']],
    ['--sample-cmixture', ['--sample-cmixture'], LG_C10],
  ];

  for (const [label, extra, model] of COMPOSITIONS) {
    test(`--summed-out-msa × ${label}: clean exit 1, named, no panic`, () => {
      const r = runNative(['--input', inp, '-m', model ?? LG, '--seed', '42', '--iterations', '10',
        '--summed-out-msa', ...extra, '-o', path.join(dir, 'o.sto')]);
      expect(r.stderr ?? '').not.toContain('panicked at');   // was exit 101 for gamma/indel/raser
      expect(r.status).toBe(1);                              // clean die(), never a panic
      expect(r.stderr).toContain(`--summed-out-msa × ${label} is refused by name`);
      expect(r.stderr).toContain('Deferred-by-name');
    });
  }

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
