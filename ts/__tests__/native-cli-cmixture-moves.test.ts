/**
 * B3 step 5 — `--sample-cmixture` (C-mixture / LG+C profile mixture) × the align + topology moves TS runs
 * at its DEFAULT weights.  Native `mcmc` must produce output BYTE-IDENTICAL to
 * `npx tsx ts/cli/evolmoves.ts mcmc`.
 *
 * WHY THIS WAS NARROWED, AND WHAT CHANGED.  TS has NO move-disable block for cmixture
 * (`ts/run-analysis.ts` never touches `moveWeights` for it), so a plain `--sample-cmixture` run on TS
 * samples the ALIGNMENT and the TOPOLOGY: alignSubtree 5 / alignBranch 3 / alignNode 3 / reattachMtm 4
 * (× C_topology).  The native binary listed `sample_cmixture` in BOTH `fixed_topology` and
 * `fixed_alignment` and zeroed all four — i.e. the documented default invocation ran a SILENTLY NARROWED
 * sampler on one tier.  (This is the `known-divergence` case pinned in
 * `native-cli-default-weights-parity.test.ts`; that entry is re-baselined to `parity` alongside this file.)
 *
 * The blocker was real and was NOT a declarative-table question.  TS folds a C-mixture into `params.sub`
 * as a BLOCKY per-class matrix (`factorComposition: 'folded-exclusive'`), so TS's realign emission, its
 * SampleMidpoint/triad emission and its carried-CLV attachment peel all see per-class `(Q_c, π^(c))`.  The
 * engine's proposal could only ever describe ONE A×A generator under a `MixtureCfg`, which is strictly a
 * RATE mixture — one shared π, rate-scaled classes.  Per-class π existed only behind
 * `PeelSpec::profile_mixture` / `PeelBlock::OwnQ`, which the proposal side could not reach.  B3 step 3 put
 * the profile onto the peel SPACE (`SubSpace::profile`) and routed every proposal-side entry point through
 * `SubSpace::peel_spec()`; step 5 did the same for the reattach/SPR/nni WEIGHT (`history_weight_target` /
 * `prune_graft_forward` / `log_lh_prime`), which had the identical defect on the target side.
 *
 * MEASURED before the fix (per-move isolation vs TS): treeScale+branchSlide and alignBranch were ALREADY
 * identical; alignNode, alignSubtree and reattachMtm each DIVERGED.  All three are identical here.
 *
 * ⚠ THE VACUITY TRAP: a move at weight 1 on a short chain is proposed once, rejected, and matches TS
 * meaninglessly.  Every case below asserts, from the TS acceptance report, that the move it isolates was
 * actually PROPOSED and ACCEPTED (and for reattachMtm, that it changed the topology).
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
const LG_C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const LG_C20 = path.join(__dirname, '__data__', 'lg-c20.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

const NEWICK = '(((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25):0.1,(E:0.2,F:0.3):0.2);';
const ROWS = ['A ACDEFGHIKL', 'B ACDEFGAIKL', 'C ADDEFWHIKL', 'D ACDEFGHIKM', 'E ACDEYGHIKL', 'F ACDEFGHVKL'];
/** The C-mixture block-Gibbs moves, so the profile mixture is genuinely SAMPLED, not held fixed. */
const GIBBS = ['--weight-cmixture-weights', '1', '--weight-cmixture-profiles', '1'];

/** Pull `accepted / proposed` for a move out of the TS acceptance report. */
function accepted(stderr: string, label: string): { acc: number; prop: number } {
  const re = new RegExp(`${label}\\s+(\\d+)\\s*/\\s*(\\d+)`);
  const m = re.exec(stderr ?? '');
  return m ? { acc: Number(m[1]), prop: Number(m[2]) } : { acc: -1, prop: -1 };
}
function topoDeltas(stderr: string): number {
  const m = /\((\d+) topo-Δ\)/.exec(stderr ?? '');
  return m ? Number(m[1]) : 0;
}

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG_C10) && fs.existsSync(LG_C20);

(ready ? describe : describe.skip)(
  `B3 cmixture × align/topology: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    let stoIn: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-cmixmv-'));
      stoIn = path.join(dir, 'in.sto');
      fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
    });

    /** Isolate ONE move by zeroing the other default-on move weights. */
    const ZERO: Record<string, string[]> = {
      scale: ['--weight-scale', '0'],
      slide: ['--weight-slide', '0'],
      branch: ['--weight-branch', '0'],
      node: ['--weight-node', '0'],
      align: ['--weight-align', '0'],
      mtm: ['--weight-spra-pendant-mtm', '0'],
    };
    const isolate = (keep: string[]) =>
      Object.entries(ZERO)
        .filter(([k]) => !keep.includes(k))
        .flatMap(([, v]) => v);

    type Case = {
      tag: string;
      /** TS acceptance-report label whose accept count must be > 0 (the non-vacuity assertion). */
      label: string;
      flags: string[];
      /** reattachMtm only: also require a topology change. */
      wantTopoDelta?: boolean;
      model?: string;
      seed?: number;
      iters?: string;
    };

    const CASES: Case[] = [
      // The three moves that DIVERGED before the profile-mixture seam landed.
      { tag: 'alignNode (was DIVERGENT)', label: 'Node realignment \\(Redelings-Suchard\\)', flags: isolate(['node']) },
      { tag: 'alignSubtree (was DIVERGENT)', label: 'Subtree realignment', flags: isolate(['align']) },
      { tag: 'reattachMtm (was DIVERGENT)', label: 'SPRA\\+pendant resample \\(MTM\\)', flags: isolate(['mtm']), wantTopoDelta: true },
      // The two that already matched — kept so a regression names which half broke.
      { tag: 'alignBranch', label: 'Branch realignment \\(Holmes-Bruno\\)', flags: isolate(['branch']) },
      { tag: 'treeScale+branchSlide', label: 'Branch sliding', flags: isolate(['scale', 'slide']) },
      // ★ THE REAL TARGET: the documented DEFAULT invocation, no `--weight-*` override at all.
      { tag: 'DEFAULT weights (all four live)', label: 'Subtree realignment', flags: [] },
      { tag: 'DEFAULT weights seed 7', label: 'Subtree realignment', flags: [], seed: 7 },
      { tag: 'DEFAULT weights seed 11 / 150 iters', label: 'Subtree realignment', flags: [], seed: 11, iters: '150' },
      // C=20 — a wider profile vocabulary (the per-class π vector count is the axis that broke).
      { tag: 'C=20 DEFAULT weights', label: 'Subtree realignment', flags: [], model: LG_C20 },
      // The non-default topology movers TS also leaves live.
      {
        tag: 'pruneGraft/nni/nniAlign/SPRA/slideNode(+Align)',
        label: 'Subtree realignment',
        flags: ['--weight-spr', '2', '--weight-nni', '2', '--weight-nnia', '2', '--weight-spra', '2',
          '--weight-slide-node', '2', '--weight-slide-node-align', '2'],
      },
      { tag: 'batchReattach (BMTR)', label: 'Subtree realignment', flags: ['--weight-batch-reattach', '6'] },
      // Composition with the other default-on axes.
      { tag: 'exch block-Gibbs', label: 'Subtree realignment', flags: ['--weight-cmixture-exch', '1'] },
      { tag: '× --sample-indel', label: 'Subtree realignment', flags: ['--sample-indel'] },
      { tag: '× --bl-prior-rate', label: 'Subtree realignment', flags: ['--bl-prior-rate', '10'] },
    ];

    /**
     * ★ A MEASURED native-vs-TS divergence, refused BY NAME rather than left silently wrong — found while
     * reviewing the step-5 wiring, which TOUCHES this composition (the summed-out realign arm's DECOUPLED
     * BASE is the TARGET space's generator, which for a cmixture chain is now the profile mixture).
     *
     * It was ALREADY divergent before that change: `-m lg-c10.json --summed-out-msa --sample-cmixture`
     * at 40 iterations is native != TS BOTH before and after, with a different wrong answer each time.
     * So step 5 did not cause it — but a composition we have now measured as wrong must not stay silent.
     *
     * ROOT SHAPE (a class, not an instance): `summed-out` installs a substitution factor OVERRIDE but
     * declares no OWNERSHIP (`owns_substitution: false` in `OWNER_CAPS`; TS likewise leaves
     * `ownsSubstitution` unset), so the substitution-owner mutual-exclusion census does not separate it
     * from a real substitution owner and both claim the factor.
     *
     * ★ BATCH G generalised this refusal from the one instance to the CLASS, so the message is now the
     * shared one ("both claim the substitution factor") emitted by `commands/mcmc.rs`'s `owner_flags`
     * sweep.  The five siblings this test's header previously listed as "PRE-EXISTING and deliberately
     * NOT changed here" were all measured and are all refused now: `--gtr` and `--invariable` were
     * SILENT WRONG ANSWERS (both tiers exit 0 and the outputs differ at byte 31), `--gamma 4` and
     * `--sample-indel` PANICKED at exit 101, and `--sample-cat` RAN natively while TS refuses.
     * ⚠ TWO claims in that header are RETRACTED as non-reproducing: `-m lg.json --summed-out-msa` does
     * NOT crash the TS tier (byte-identical native == TS), and the `ownsSubstitution` question is settled
     * — flipping it would newly refuse `--summed-out-msa --gtr`, which composes correctly because
     * `ancestral-target.ts`'s `seqOverride` reads `p.sub`.  See
     * `doc/findings/gate-blindness-audit-2026-10-27.md`.
     *
     * Pinned on the MESSAGE, never the exit code.
     */
    test('--summed-out-msa × --sample-cmixture: refused by name (measured divergence, not a gap)', () => {
      const r = runNative(['-m', LG_C10, '--input', stoIn, '--seed', '42', '--iterations', '10',
        '--summed-out-msa', '--sample-cmixture', '-o', path.join(dir, 'so-cmix.sto')]);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain('--summed-out-msa × --sample-cmixture');
      expect(r.stderr).toContain('both claim the substitution factor');
    });

    for (const c of CASES) {
      test(`${c.tag}: native == TS byte-for-byte (non-vacuous)`, () => {
        const tag = c.tag.replace(/\W+/g, '_');
        const nOut = path.join(dir, `n-${tag}.sto`);
        const tOut = path.join(dir, `t-${tag}.sto`);
        const common = (o: string) => [
          '-m', c.model ?? LG_C10, '--input', stoIn, '--seed', String(c.seed ?? 42),
          '--iterations', c.iters ?? '80', '--sample-cmixture', ...GIBBS, '-o', o, ...c.flags,
        ];
        const n = runNative(common(nOut));
        const t = runTS(common(tOut));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);

        // NON-VACUITY, read off the TS acceptance table (the native prints nothing on success).
        const { acc, prop } = accepted(t.stderr ?? '', c.label);
        // eslint-disable-next-line no-console
        console.log(`[B3 cmix ${c.tag}] ${c.label}: ${acc}/${prop} accepted, topoD=${topoDeltas(t.stderr ?? '')}`);
        expect(prop).toBeGreaterThan(0);
        expect(acc).toBeGreaterThan(0);
        if (c.wantTopoDelta) expect(topoDeltas(t.stderr ?? '')).toBeGreaterThan(0);

        const nB = fs.readFileSync(nOut, 'utf-8');
        const tB = fs.readFileSync(tOut, 'utf-8');
        expect(nB).toBe(tB);
      });
    }
  },
);

// ============================================================================
// ⛔ B1 REGRESSION — a C-mixture chain must accept an EXTENDED (IUPAC / placeholder) residue.
//
// ✔ MEASURED 2026-12-15: a 4-taxon protein alignment whose ONLY unusual character is a single IUPAC
// `X` made the native binary PANIC (exit 101, `likelihood.rs` "observation table is incoherent with
// the generator — the table was DERIVED for an augmented space of 20 states, but this spec is 10
// block(s) × 20 base symbols") while the TypeScript reference ran the same file to completion.
// `X` is the standard "any amino acid" code, so this was reachable from a plain
// `mcmc -i <real.sto> -m lg-c10.json --sample-cmixture`.
//
// ROOT CAUSE: the obs table was derived at `MixtureCfg::peel_blocks()` — the RATE-mixture count,
// which is 1 for a plain cmixture chain — while the peel allocates at `SubSpace::peel_blocks()`,
// which is profile-aware (10).  Two same-named functions; the derivation called the wrong one.
// Fixed by `state::canonical_peel_blocks`, which shares ONE predicate (`profile_mixture_owner`)
// with the `ProfileMix` construction.
//
// ⛔ WHY THE EXISTING GATE ABOVE COULD NOT SEE IT, and why this describe asserts the fixture's own
// content: `ROWS` is gapless and entirely canonical (`ACDEFGHIKL` …), so the extended-alphabet path
// never engaged.  A fixture quietly "tidied" into canonical residues would make this test vacuous in
// exactly the same way — so the degenerate code is asserted to BE there, not merely used.
describe('B1: cmixture × extended observed residues (native == TS, must not panic)', () => {
  const X_ROWS = ['A ACDEFGHIKL', 'B ACDEFGHIKX', 'C ACDEFGHIKL', 'D ACDEFGHIKL'];
  const CLEAN_ROWS = X_ROWS.map((r) => r.replace(/X$/, 'L'));
  const X_NEWICK = '((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);';

  const write = (dir: string, name: string, rows: string[]) => {
    const p = path.join(dir, name);
    fs.writeFileSync(p, `# STOCKHOLM 1.0\n#=GF NH ${X_NEWICK}\n${rows.join('\n')}\n//\n`);
    return p;
  };

  (ready ? it : it.skip)(
    'a single IUPAC X runs on both tiers and agrees byte-for-byte',
    () => {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'b1-cmix-'));
      try {
        // ⛔ NON-VACUITY ON THE FIXTURE ITSELF: the whole point is the degenerate code.
        expect(X_ROWS.some((r) => /\bX\b|X$/.test(r.split(/\s+/)[1] ?? ''))).toBe(true);
        expect(CLEAN_ROWS.every((r) => /^[ACDEFGHIKLMNPQRSTVWY]+$/.test(r.split(/\s+/)[1] ?? ''))).toBe(true);

        for (const [tag, rows] of [['x', X_ROWS], ['clean', CLEAN_ROWS]] as const) {
          const stk = write(dir, `${tag}.stk`, rows as string[]);
          const nOut = path.join(dir, `${tag}.native.sto`);
          const tOut = path.join(dir, `${tag}.ts.sto`);
          const argv = (o: string) =>
            ['-i', stk, '-m', LG_C10, '-n', '10', '-s', '42', '--sample-cmixture', ...GIBBS, '-o', o];

          const n = runNative(argv(nOut));
          const t = runTS(argv(tOut));

          // The defect was an exit-101 PANIC, so the exit code is the headline assertion.
          expect(`${tag} native exit ${n.status}: ${(n.stderr ?? '').slice(0, 200)}`).toBe(`${tag} native exit 0: ${(n.stderr ?? '').slice(0, 200)}`);
          expect(n.stderr ?? '').not.toMatch(/panicked at/);
          expect(t.status).toBe(0);
          expect(fs.readFileSync(nOut)).toEqual(fs.readFileSync(tOut));
        }
      } finally {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    },
    420000,
  );
});
