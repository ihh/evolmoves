/**
 * B2-c — the DEFAULT-MOVE-WEIGHTS native-vs-TS parity sweep over the substitution owners.
 *
 * THE GATE SHAPE THIS FILE EXISTS TO ADD.  Almost every `native-cli-*.test.ts` owner gate is a TWO-HOP:
 * it asserts "the native binary's `out.sto` == `engine_run_mcmc_native(cfg)`", where BOTH sides are the
 * SAME Rust function.  That validates CLI→config wiring and says NOTHING about equivalence to the
 * TypeScript reference.  Worse, the two gate families that do touch these owners pass explicit
 * `--weight-branch 0 --weight-node 0 --weight-align 0` (`native-cli-parity.test.ts`, for both
 * `--sample-cmixture` and `--sample-site-omega`), so they are blind BY CONSTRUCTION to an owner whose
 * native move surface has been silently NARROWED relative to TS.
 *
 * That is exactly how the `--sample-cmixture` narrowing survived: `rust/src/bin/evolmoves/commands/mcmc.rs`
 * listed `sample_cmixture` in BOTH `fixed_topology` and `fixed_alignment`, zeroing alignSubtree /
 * alignBranch / alignNode / reattachMtm — which TS runs at its default weights 5/3/3/4, since
 * `ts/run-analysis.ts` has NO `moveWeights` mutation block for cmixture at all.
 *
 * So: for each owner, run the native binary and `npx tsx ts/cli/evolmoves.ts mcmc` with the SAME flags and
 * **no `--weight-*` overrides whatsoever**, and compare the output Stockholm BYTE-FOR-BYTE.
 *
 * ⛔ THE RESIDUAL BLINDNESS OF THIS FILE, which a second defect then exploited: comparing `-o` catches a
 * NARROWED move surface (the thing above) but NOT a mis-scored one.  A 1-ULP error in a run constant shifts
 * `cur_ll` without changing which moves are accepted, so `-o` stays byte-identical — exactly what the
 * C-mixture `mix.weights` seed did (native pushed the raw file weight where TS pushes
 * `getClassWeight(c)`; a DEFAULT `--sample-cmixture` run diverged at iteration 12 with `-o` identical).
 * Catching that needs the per-iteration trace:
 * `ts/__tests__/native-cli-cmixture-class-weight-seed.test.ts` compares `--trace --thinning 1` for the
 * cmixture cell.  `doc/findings/rust-port-cmixture-class-weight-seed-1ulp-2026-10-30.md`.  Owners that
 * legitimately refuse or narrow are asserted to refuse on BOTH tiers, pinning the MESSAGE (never the exit
 * code alone — an exit code cannot say which guard fired, and that circularity is how the retracted
 * "codon-model slideNode defect" survived a release).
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

const N = '20';
const SEED = '42';

/** An owner to sweep.
 *  `expect: 'parity'`           ⇒ native == TS byte-for-byte at DEFAULT move weights.
 *  `expect: 'refuse'`           ⇒ BOTH tiers must fail, and the native stderr must carry `nativeMsg`.
 *  `expect: 'known-divergence'` ⇒ both tiers COMPLETE but the outputs DIFFER — a deliberately pinned,
 *    named gap.  This direction matters: the assertion FAILS THE MOMENT THE GAP CLOSES, which is the
 *    signal to flip the case to `'parity'` and drop the corresponding native narrowing. */
interface OwnerCase {
  name: string;
  flags: string[];
  model: string;
  input: 'prot' | 'codon';
  expect: 'parity' | 'refuse' | 'known-divergence';
  nativeMsg?: string;
  /** Iteration override.  `--sample-tkfdp` on lg-c10 costs ~15-60 s PER ITERATION on both tiers (the
   *  cap-2 Potts partition peel), so the shared N would just time the spawn out and tell us nothing. */
  iters?: string;
}

const CASES: OwnerCase[] = [
  // ★ RE-BASELINED `known-divergence` → `parity` by B3 step 5.  TS has NO disable block for cmixture
  // (`ts/run-analysis.ts` never touches `moveWeights` for it), so TS runs alignSubtree/alignBranch/
  // alignNode/reattachMtm at the default weights 5/3/3/4 — while the native used to list
  // `sample_cmixture` in BOTH `fixed_topology` and `fixed_alignment` and zero all four, i.e. the
  // documented DEFAULT invocation ran a silently NARROWED sampler on one tier.
  //
  // The blocker was the profile-mixture proposal-emission seam: TS folds a C-mixture into `params.sub` as
  // a BLOCKY per-class matrix, so its realign / triad / attachment peels see per-class `(Q_c, π_c)`,
  // which a `MixtureCfg` (strictly a RATE mixture — one shared π, rate-scaled classes) cannot express.
  // `SubSpace::profile` + the one `SubSpace::peel_spec()` derivation closed it on the PROPOSAL side, and
  // `history_weight_target` / `prune_graft_forward` / `log_lh_prime` on the WEIGHT side (which had the
  // identical defect on the target).  Measured before the fix: treeScale+branchSlide and alignBranch
  // already matched; alignNode, alignSubtree and reattachMtm each diverged.  All now match; the per-move
  // isolation + C=20 + the non-default movers live in `native-cli-cmixture-moves.test.ts`.
  { name: '--sample-cmixture', model: LG_C10, input: 'prot', expect: 'parity',
    flags: ['--sample-cmixture', '--weight-cmixture-weights', '1', '--weight-cmixture-profiles', '1'] },
  // Owners TS DOES zero (FIXED_ALIGNMENT_DISABLED_MOVES): the native must zero identically, so default
  // weights are already a true parity case.  `--sample-site-omega` is covered in native-cli-owner-caps
  // too; it is repeated here so the sweep is self-contained and a regression names the owner.
  { name: '--sample-site-omega', model: ECM, input: 'codon', expect: 'parity',
    flags: ['--sample-site-omega'] },
  { name: '--sample-cat', model: LG, input: 'prot', expect: 'parity', flags: ['--sample-cat'] },
  { name: '--partition', model: LG, input: 'prot', expect: 'parity', flags: ['--partition', '1-6:A,7-11:B'] },
  { name: '--sample-raser-persite', model: LG, input: 'prot', expect: 'parity',
    flags: ['--sample-raser-persite'] },
  { name: '--sample-tkfdp', model: LG_C10, input: 'prot', expect: 'parity', flags: ['--sample-tkfdp'], iters: '4' },
  { name: '--summed-out-msa', model: LG, input: 'prot', expect: 'parity', flags: ['--summed-out-msa'] },
  { name: '--branch-omega', model: ECM, input: 'codon', expect: 'parity',
    flags: ['--branch-omega', 'A,B'] },
  // ★ RE-BASELINED from `refuse` to `parity` by the Cluster-H TS fix.  This case used to assert the
  // native's bespoke `--sample-mutsel-sites is FIXED-alignment` refusal, whose stated reason was that
  // TS had NO disable block for mutsel-sites, so zeroing natively "would make the native produce a
  // trajectory TS CANNOT produce".  That was a TS DEFECT, not a native capability limit: `mutsel-sites`
  // carries a COLUMN-KEYED `site.mutselClass` latent and declares no `onHistoryProposed` repair hook, so
  // the realign TS was running silently re-seated every born column to profile 0 (a wrong but FINITE
  // likelihood, exit 0 — reproduced as an accepted "Subtree realignment 1 / 2").  TS now has the
  // `FIXED_ALIGNMENT_DISABLED_MOVES` block its structural sibling `--sample-site-omega` always had, and
  // the native mirrors the zeroing instead of refusing — so the DEFAULT invocation is byte-identical on
  // both tiers, which is what this table is for.
  { name: '--sample-mutsel-sites', model: ECM, input: 'codon', expect: 'parity',
    flags: ['--sample-mutsel-sites', '2'] },
  // ★ The three GENERATOR-MUTATING owners (`OWNER_CAPS` rows `mutsel` / `gy94` / `raser`), which TS does
  // NOT restrict and which therefore run reattachMtm at the DEFAULT `--weight-spra-pendant-mtm 4` ×
  // `C_topology 3`.  They were SUPPORTED-BUT-UNGATED: `native-cli-mutsel-topology.test.ts` isolates one
  // K=1 mover per variant and ZEROES reattachMtm by construction, so the default invocation — the one the
  // help text documents — was covered by no gate on either tier.  (That is the exact circularity the
  // retracted "codon-model slideNode defect" came from: an isolated-mover gate plus an exit code.)
  // MEASURED byte-identical here and at seeds 7/11/42 × 60/80 iters, non-vacuous (reattachMtm proposes
  // 7-32 and changes the topology 4-15 times), which also RETIRES the "known native-vs-TS K=4-MTM
  // divergence under investigation" note those two files carried.
  { name: '--sample-mutsel (DEFAULT weights ⇒ reattachMtm live)', model: ECM, input: 'codon',
    expect: 'parity', flags: ['--sample-mutsel'] },
  { name: '--sample-gy-omega (DEFAULT weights ⇒ reattachMtm live)', model: ECM, input: 'codon',
    expect: 'parity', flags: ['--sample-gy-omega'] },
  { name: '--sample-raser (DEFAULT weights ⇒ reattachMtm live)', model: LG, input: 'prot',
    expect: 'parity', flags: ['--sample-raser'] },
];

const ready = fs.existsSync(NATIVE) && [LG, LG_C10, ECM].every((f) => fs.existsSync(f));

(ready ? describe : describe.skip)(
  `native vs TS at DEFAULT move weights [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    const inputs: Record<string, string> = {};
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-dfltw-'));
      inputs.prot = path.join(dir, 'prot.sto');
      inputs.codon = path.join(dir, 'codon.sto');
      fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
      fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
    });

    for (const c of CASES) {
      const outcome = {
        parity: 'native == TS byte-for-byte',
        refuse: 'both tiers refuse (named)',
        'known-divergence': 'PINNED KNOWN DIVERGENCE — native narrows what TS runs (flip to parity when the seam lands)',
      }[c.expect];
      const label = `${c.name} @ DEFAULT weights: ${outcome}`;
      test(label, () => {
        const tag = c.name.replace(/[^a-z0-9]+/gi, '-');
        const nOut = path.join(dir, `${tag}-n.sto`);
        const tOut = path.join(dir, `${tag}-t.sto`);
        // ★ NO `--weight-*` flags: the whole point is the DEFAULT move surface.
        const base = (o: string) => ['--input', inputs[c.input], '-m', c.model,
          '--seed', SEED, '--iterations', c.iters ?? N, ...c.flags, '-o', o];
        const n = runNative(base(nOut));

        if (c.expect === 'refuse') {
          expect(n.status).toBe(1);                      // clean die(), never a 101 panic
          expect(n.stderr).not.toContain('panicked at');
          expect(n.stderr).toContain(c.nativeMsg!);
          const t = runTS(base(tOut));
          expect(t.status).not.toBe(0);                  // TS cannot complete it either
          return;
        }

        if (c.expect === 'known-divergence') {
          const t2 = runTS(base(tOut));
          expect(n.status).toBe(0);
          expect(t2.status).toBe(0);
          expect(n.stderr).not.toContain('panicked at');
          const a = fs.readFileSync(nOut, 'utf-8');
          const b = fs.readFileSync(tOut, 'utf-8');
          expect(a).toContain('# STOCKHOLM');
          expect(b).toContain('# STOCKHOLM');
          // ★ Asserting INEQUALITY on purpose: when the profile-mixture proposal seam lands this fails,
          // which is the prompt to flip this case to 'parity' and remove `sample_cmixture` from the
          // native `fixed_topology` / `fixed_alignment` lists.
          expect(a).not.toBe(b);
          return;
        }

        const t = runTS(base(tOut));
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[${c.name} native]`, n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[${c.name} TS]`, t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(n.stderr).not.toContain('panicked at');
        const nativeOut = fs.readFileSync(nOut, 'utf-8');
        const tsOut = fs.readFileSync(tOut, 'utf-8');
        // NON-VACUITY: a run that produced no alignment would compare equal trivially.
        expect(nativeOut).toContain('# STOCKHOLM');
        expect(nativeOut.length).toBeGreaterThan(80);
        expect(nativeOut).toBe(tsOut);
      }, 480000);
    }

    /**
     * The NON-VACUITY backstop for the sweep: the fixture + default weights must actually EXERCISE the
     * align/topology moves, otherwise "native == TS at default weights" could pass on a config where no
     * such move is ever selected — which is precisely the blind spot the explicit `--weight-* 0` gates had.
     *
     * Read from the TS CLI, not the native: the native binary prints NOTHING on a successful run (verified
     * — 0 bytes on both streams), whereas the TS CLI emits the acceptance table that names each PROPOSED
     * builtin by its display name.  Assert each of the four is present with a NONZERO proposal count.
     */
    test('non-vacuity: the default move surface really does propose align + topology moves', () => {
      const t = runTS(['--input', inputs.prot, '-m', LG, '--seed', SEED, '--iterations', N,
        '-o', path.join(dir, 'base-t.sto')]);
      expect(t.status).toBe(0);
      const out = `${t.stdout}${t.stderr}`;
      expect(out).toContain('Acceptance rates');
      // Display names as the TS CLI prints them (ts/cli/evolmoves.ts acceptance table).
      const movers = ['Subtree realignment', 'Branch realignment (Holmes-Bruno)',
        'Node realignment (Redelings-Suchard)', 'SPRA+pendant resample (MTM)'];
      for (const mv of movers) {
        expect(out).toContain(mv);
        // `  <name>   <acc> /   <proposed>  (...)` — the proposal count must be > 0.
        const row = out.split('\n').find((l) => l.includes(mv))!;
        const m = /(\d+)\s*\/\s*(\d+)/.exec(row);
        expect(m).not.toBeNull();
        expect(Number(m![2])).toBeGreaterThan(0);
      }
    }, 420000);
  },
);
