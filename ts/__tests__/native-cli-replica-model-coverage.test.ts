/**
 * ★★ **W6.B `--replica` MODEL COVERAGE — the row re-measured, TWELVE refused members narrowed to
 * FOUR.**
 *
 * The refusal's recorded blocker was *"its latent state is not carried across an inter-swap block
 * boundary, so it would silently reset at every swap interval"*.  ✔ Re-measured 2026-12-26 against
 * the reference, that blocker had been DISCHARGED for eleven of the twelve: I6b gave `RungCarry` the
 * generic `extra` slot channel and phase 3 gave it the sibling `adapt` channel, and both reach EVERY
 * declared resident and ride accepted swaps.
 *
 * ⛔⛔ **THE DISCRIMINATING INSTRUMENT IS THE PER-ITERATION TRACE, NOT `-o`.**  ✔ MEASURED on the one
 * member whose carry is genuinely absent: `--sample-mixfrag` has no resident at all, and its TRACE
 * diverges from the reference while `-o` stays byte-identical.  Every cell here therefore compares
 * `--trace --thinning 1` as well as the output history.
 *
 * ⛔⛔ **AND TWO GREENS WERE VACUOUS UNTIL A BITING CUT WAS FOUND.**  At the DEFAULT move weights
 * `--branch-omega`'s only slide fires ONCE, and AFTER the last block boundary — so ω sits at its SEED
 * at every boundary the run crosses, and *"silently reset to seed"* is a NO-OP under exactly that
 * condition.  The same held for `--trait-ctmc`, whose latent moved twice.  Both cells therefore run
 * at a raised weight, and EVERY cell asserts its owner's own movers were ACCEPTED on the cold rung,
 * read off the reference's acceptance table.  *A green whose subject never moved is not evidence.*
 *
 * ★★ **THESE CUTS ARE ALSO THE CROSS-TIER EVIDENCE THE OWNER-ARM TEMPERING FIX COULD NOT BUY FOR
 * ITSELF.**  A rung at `temperature_sub != 1` scores an owner's substitution factor through its
 * `SubFactor` arm, and those nine arms only gained `temper_logsub` on 2026-12-25 — shipped
 * byte-neutral, with its own reachability guard, and with NO cross-tier replica evidence, because the
 * single owner it fenced (`--sample-tkfdp`) costs 742 s to gate.  Byte-identity here, at `--rungs 3`,
 * is that evidence at seconds per cut.
 *
 * ⚠ The surviving refusals are pinned on the MESSAGE, never on `status !== 0`.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const ready = [NATIVE, LG, C10, ECM].every(f => fs.existsSync(f));

const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const MIX_ROWS = ['A arndcqeghi', 'B ar-dcqeghi', 'C arnd-qeghi', 'D arndcqe-hi'].join('\n');

// ⛔ The cut MUST cross several swap blocks.  A run shorter than one block cannot see this defect at
//    all — the trap this estate already paid for with a `-n 6` cut against `--swap-interval 10`.
const SWAP = 10;

(ready ? describe : describe.skip)(
  `native --replica model coverage [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir!: string;
    const inputs: Record<string, string> = {};
    const p = (n: string) => path.join(dir, n);

    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-rep-cov-'));
      inputs.prot = p('prot.sto');
      fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
      inputs.codon = p('codon.sto');
      fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
      inputs.mix = p('mix.sto');
      fs.writeFileSync(inputs.mix, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${MIX_ROWS}\n//\n`);
      inputs.demes = p('demes.tsv');
      fs.writeFileSync(inputs.demes, '# taxon\tdeme\nA\tx\nB\tx\nC\ty\nD\ty\n');
    });
    afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

    type Cell = {
      tag: string; input: 'prot' | 'codon' | 'mix'; model: string; iters: number;
      flags: () => string[];
      /** Acceptance-table substrings the REFERENCE must print, proving this owner's latents MOVED. */
      movers: string[];
    };

    const CELLS: Cell[] = [
      { tag: 'cat', input: 'prot', model: LG, iters: 40, flags: () => ['--sample-cat'],
        movers: ['cat.reassignGibbs', 'cat.alphaZSlice'] },
      { tag: 'partition', input: 'prot', model: LG, iters: 40, flags: () => ['--partition', '1-6:A,7-12:B'],
        movers: ['partition.rateSlide'] },
      { tag: 'cmixture', input: 'mix', model: C10, iters: 40, flags: () => ['--sample-cmixture'],
        movers: ['mixWeightGibbs'] },
      { tag: 'site-nu', input: 'prot', model: LG, iters: 40, flags: () => ['--sample-raser-persite'],
        movers: ['siteNu.weightGibbs', 'siteNu.reassignGibbs'] },
      { tag: 'site-omega', input: 'codon', model: ECM, iters: 40, flags: () => ['--sample-site-omega'],
        movers: ['siteOmega.weightGibbs', 'siteOmega.reassignGibbs'] },
      // ⚠ BITING CUT: at the default weight this slide fires once, AFTER the last boundary.
      { tag: 'branch-omega', input: 'codon', model: ECM, iters: 40,
        flags: () => ['--branch-omega', 'A,B', '--weight-branch-omega', '8'],
        movers: ['branchOmega.omegaSlide0'] },
      { tag: 'branch-site-omega', input: 'codon', model: ECM, iters: 40,
        flags: () => ['--branch-site-omega', 'A,B', '--weight-branch-site-omega', '8'],
        movers: ['branchSiteOmega.omega0Slide'] },
      { tag: 'branch-site-omega-moving', input: 'codon', model: ECM, iters: 40,
        flags: () => ['--branch-site-omega', 'A,B', '--branch-site-omega-moving', '--weight-branch-site-omega', '8'],
        movers: ['branchSiteOmega.omega0Slide'] },
      { tag: 'mutsel-sites', input: 'codon', model: ECM, iters: 40, flags: () => ['--sample-mutsel-sites', '2'],
        movers: ['siteMutsel.weightGibbs', 'siteMutsel.fitnessSlide'] },
      { tag: 'mixfrag (FIXED)', input: 'prot', model: LG, iters: 40, flags: () => ['--mixfrag'],
        movers: [] },  // a FIXED mixture has no mover; its non-vacuity is the distinct-logL floor below
      { tag: 'electric-monk', input: 'prot', model: LG, iters: 40, flags: () => ['--electric-monk'],
        movers: [] },
      // ⚠ BITING CUT: at the default weights the trait latent moved twice over the whole run.
      { tag: 'trait-ctmc', input: 'prot', model: LG, iters: 120,
        flags: () => ['--trait-ctmc', 'x,y', '--trait-data', inputs.demes,
          '--weight-trait-rate', '6', '--weight-trait-exch', '6', '--weight-trait-freq', '6'],
        movers: ['trait.rateSlide', 'trait.exchMove'] },
    ];

    for (const c of CELLS) {
      const tag = c.tag.replace(/\W+/g, '_');
      test(`--replica × ${c.tag}: native == reference on the TRACE and -o across ${c.iters / SWAP} swap blocks`, () => {
        const args = ['-i', inputs[c.input], '-m', c.model, '-n', String(c.iters), '-s', '3',
          '--replica', '--rungs', '3', '--swap-interval', String(SWAP), '--thinning', '1', ...c.flags()];
        const n = spawnSync(NATIVE, ['mcmc', '--reproducible', ...args,
          '--trace', p(`${tag}-n.tsv`), '-o', p(`${tag}-n.sto`)],
          { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
        const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...args,
          '--trace', p(`${tag}-t.tsv`), '-o', p(`${tag}-t.sto`)],
          { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
        if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[native ${c.tag}]`, n.stderr); }
        if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[ts ${c.tag}]`, t.stderr); }
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(n.stderr).not.toContain('--replica is refused');

        const nTrace = fs.readFileSync(p(`${tag}-n.tsv`), 'utf-8');
        // ⛔ NON-VACUITY FIRST.  A frozen chain is byte-identical for a reason that has nothing to do
        //    with the carry, and an owner whose latent never moved cannot have been reset.
        const logl = new Set(nTrace.trim().split('\n').slice(1).map(r => r.split('\t')[1]));
        expect(logl.size).toBeGreaterThan(3);
        for (const m of c.movers) expect(t.stderr).toContain(m);

        // THE assertion, on BOTH layers — `-o` is the known-blind one, which is why the trace leads.
        expect(nTrace).toBe(fs.readFileSync(p(`${tag}-t.tsv`), 'utf-8'));
        expect(fs.readFileSync(p(`${tag}-n.sto`), 'utf-8')).toBe(fs.readFileSync(p(`${tag}-t.sto`), 'utf-8'));
      });
    }

    // ── the members that SURVIVE, each pinned on its own named reason ──────────────────────────────
    // ⛔⛔ EACH ROW PINS ITS *OWN* REASON, and `retired` pins the reason it must NO LONGER give.
    //    The two survivors now refuse for DIFFERENT reasons, so a shared needle would let either
    //    row's message drift onto the other's — and `--summed-out-msa`'s reason has ALREADY moved
    //    once (2026-12-27), which is exactly the event a shared needle cannot report.
    const REFUSED: Array<{ tag: string; input: 'prot' | 'mix'; model: string; flags: () => string[]; needle: string; retired?: string }> = [
      // ★★ RE-BASELINED 2026-12-27, STRICTLY STRONGER — the carry was BUILT and the refusal MOVED.
      //    `--summed-out-msa`'s overlay now rides `RungCarry.extra` exactly as every other resident
      //    does (`carried_across_replica_blocks: true`), it is pre-installed before
      //    `EngineState::new`, `cur_ll` is re-scored through `summed_out_target` after a restore, the
      //    swap energies take the both-factor arm, and `ell` is tempered at every accept site.
      //    ⇒ the OLD needle — *"not carried across an inter-swap block boundary"* — became a FALSE
      //    statement about this binary, which is why `retired` requires it to be GONE rather than
      //    merely replacing the positive needle.  What refuses the composition now is a MEASURED
      //    REFERENCE defect (GitHub issue #76): `ts/ancestral-target.ts`'s alignment auxiliary
      //    divides a TEMPERED numerator by a normaliser memoised against the first (untempered)
      //    params object, reporting `log q(a|x,y) = +103.80` where a log-conditional must be ≤ 0.
      //    ⇒ a TS-side fix turns `native-cli-summed-out-tempered` red and THIS row is lifted then.
      { tag: '--summed-out-msa', input: 'prot', model: LG, flags: () => ['--summed-out-msa'],
        needle: 'GitHub issue #76', retired: 'not carried across an inter-swap block boundary' },
      // ⛔⛔ `--time-tree` LEFT THIS TABLE on 2026-12-28 — LIFTED 2026-12-27 (the blocker was ONE missing
      //    `RungCarry.mode2` field, plus a tree-prior draw skip on restore).  ★ It is the FOURTH pin that
      //    one lift stranded: `native-cli-replica`, `native-cli-replica-folded` and
      //    `native-cli-latent-state-refusals` carried the same stale claim, and ALL FOUR were RED AT HEAD.
      //    ⚠ They were invisible because the `native-cli` tier had NEVER COMPLETED ON MAIN (240 min serial
      //    against `concurrency.cancel-in-progress`); the first SHARDED run returned the tier's first
      //    verdict and found all five of the day's stale pins at once.  ⇒ *a commit that lifts a refusal
      //    owes the tier that pins it* is only enforceable if that tier can finish.
    ];

    for (const c of REFUSED) {
      test(`--replica × ${c.tag}: refused BY NAME`, () => {
        const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', inputs[c.input], '-m', c.model,
          '-n', '10', '-s', '1', '--replica', '--rungs', '2', '-o', p('x.sto'), ...c.flags()],
          { encoding: 'utf-8', timeout: 300_000, cwd: REPO });
        expect(r.status).toBe(1);
        expect(r.stderr).not.toContain('panicked at');
        expect(r.stderr).toContain(`--replica is refused for ${c.tag}`);
        expect(r.stderr).toContain(c.needle);
        // ⛔ A refusal that asserts a FALSE fact about this binary sends the next reader to work
        //    that is already done — the Pattern-8 shape this estate keeps paying for.
        if (c.retired) expect(r.stderr).not.toContain(c.retired);
      });
    }

    // ★ THE RE-BASELINE of the row removed above. Kept as a RUNS cell rather than deleted, because the
    //   membership of `REFUSED` is the claim this suite exists to make: a member that silently vanishes
    //   leaves no evidence the composition was ever checked.
    // ⚠ Both RETIRED reasons are required ABSENT, not just the current one — this member's reason moved
    //   TWICE (to "Mode-1 only", then away entirely), and a shared needle cannot report a refusal whose
    //   REASON changed.
    test('--replica × --time-tree RUNS (lifted 2026-12-27 by the RungCarry.mode2 carry)', () => {
      const out = p('tt-runs.sto');
      const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', inputs.prot, '-m', LG,
        '-n', '10', '-s', '1', '--replica', '--rungs', '2', '-o', out, '--time-tree'],
        { encoding: 'utf-8', timeout: 300_000, cwd: REPO });
      if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[rep tt]', r.stderr); }
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).not.toContain('--replica is refused for --time-tree');
      expect(r.stderr).not.toContain('Mode-1 only');
      expect(r.stderr).not.toContain('not carried across an inter-swap block boundary');
      // ⛔ NON-VACUITY: a port that accepted the flag and ignored it would also exit 0, so the run must
      //    have WRITTEN a real alignment. Cross-tier byte-identity for this composition is asserted by
      //    `native-cli-replica` and `native-cli-replica-folded`, which have a TS runner; this suite does not.
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    }, 300_000);

    // ★★ `--mixdom` / `--sample-mixdom` LIFTED 2026-12-26, and the row's recorded candidate mechanism
    //    was RIGHT and INCOMPLETE — it named ONE defect and there were FOUR, each of which had to be
    //    fixed before the next became visible:
    //      1. the ordered-forward POST-RESTORE re-score was gated on the BESPOKE `resume_mixdom`
    //         channel, so a `RungCarry` block fell through to the shared `recompute_cur_ll()` — base
    //         TKF92 on the DECOUPLED q/pi.  That is the recorded 0.830894 nats, reproduced to the
    //         digit at iteration 11 with the structural columns IDENTICAL.
    //      2. the supplied-ψ PRE-INSTALL was gated the same way, so `EngineState::new` burned a
    //         variable number of SamplePaths draws seeding a ψ the restore then replaced.  With (1)
    //         fixed the separation MOVED to iteration 13 — a re-phased move stream, not a wrong value.
    //      3. the swap criterion's untempered components were the base fold + base indel, where the
    //         reference routes them through MixDom's own overrides ⇒ `logSub` is the whole ordered
    //         logZ and `logIndel` is identically 0.
    //      4. MixDom's TARGET was scored UNTEMPERED at every accept site: it is not a `SubFactor`
    //         arm, so the 2026-12-25 owner-arm tempering fix did not reach it.
    //
    // ⛔ THE CUT IS `--hot-temp 1.5`, NOT THE SUITE'S DEFAULT LADDER, and that is load-bearing for
    //    (3) and (4).  ✔ At the DEFAULT `--hot-temp` (4) this fixture's swap acceptance is 0 %/0 %,
    //    so a differing swap decision — the ONLY symptom defect (3) has, since it moves `-o` alone —
    //    cannot arise; at 1.5 the pairs swap at 50-100 %.  ✔ And a CONTROL separated (4) from the
    //    rest before it was built: at `--hot-temp 1.0` (every rung at T=1) the tiers were ALREADY
    //    byte-identical on both layers, which is what identified tempering as the sole remainder.
    for (const [tag, flag, seed] of [['--mixdom', '--mixdom', '3'], ['--sample-mixdom', '--sample-mixdom', '11']] as const) {
      test(`--replica × ${tag}: byte-identical cross-tier on a HOT ladder with swaps accepted`, () => {
        const argv = (trace: string, out: string) => ['-i', inputs.prot, '-m', LG,
          '-n', '40', '-s', seed, '--replica', '--rungs', '3', '--hot-temp', '1.5',
          '--swap-interval', String(SWAP), '--trace', trace, '--thinning', '1', flag, '-o', out];
        const stem = tag.replace(/\W+/g, '_');
        const n = spawnSync(NATIVE, ['mcmc', '--reproducible', ...argv(p(`${stem}-n.tsv`), p(`${stem}-n.sto`))],
          { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
        expect(n.status).toBe(0);
        expect(n.stderr).not.toContain('panicked at');
        const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...argv(p(`${stem}-t.tsv`), p(`${stem}-t.sto`))],
          { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
        expect(t.status).toBe(0);

        // ⛔ NON-VACUITY, read off the REFERENCE's own report.  (a) the ladder must genuinely be
        //    SWAPPING — at the default `--hot-temp` it does not, and defect (3) is then unreachable;
        //    (b) the chain must move; (c) for the training form, MixDom's own param arms must fire,
        //    since those are the sites defect (4) tempered.
        expect(t.stderr).toMatch(/Swap acceptance \(adjacent pairs\):\s*0↔1:\s*(?!0%)/);
        const logl = new Set(fs.readFileSync(p(`${stem}-n.tsv`), 'utf-8').trim().split('\n').slice(1).map(r => r.split('\t')[1]));
        expect(logl.size).toBeGreaterThan(10);
        if (flag === '--sample-mixdom') {
          expect(t.stderr).toMatch(/mixdomExchGibbs\s+[1-9]/);     // ACCEPTED at least once
          expect(t.stderr).toMatch(/resampleOrdering\s+[1-9]/);    // ACCEPTED at least once (ψ moved)
          // ⚠ `mixdomFreqGibbs` is asserted PROPOSED, not accepted, and that is a SHARED property
          //   rather than a weakened cell: CLAUDE.md's F-7 landmark records `mixdomFreqGibbs` as
          //   having an acceptance rate of ~0 on every fixture cheap enough to A/B, on BOTH tiers.
          //   ✔ MEASURED at this cut: 0 / 2.  Requiring an accept here would make the cell flaky for
          //   a reason that has nothing to do with the carry it exists to test.
          expect(t.stderr).toMatch(/mixdomFreqGibbs\s+\d+\s+\/\s+[1-9]/);
        }

        expect(fs.readFileSync(p(`${stem}-n.tsv`), 'utf-8')).toBe(fs.readFileSync(p(`${stem}-t.tsv`), 'utf-8'));
        expect(fs.readFileSync(p(`${stem}-n.sto`), 'utf-8')).toBe(fs.readFileSync(p(`${stem}-t.sto`), 'utf-8'));
      }, 1_800_000);
    }

    // ★★ `--sample-mixfrag` LIFTED 2026-12-26, and the mechanism is the point rather than luck:
    //    `RungCarry.extra` and `Snapshot.extra` are the SAME `capture_sampled_slots()` channel, so
    //    the ONE missing piece — MixFrag had no checkpoint RESIDENT at all — was the ONE blocker for
    //    BOTH carries, and giving it one closed this refusal as a side effect of closing the resume
    //    one.  The refusal that stood here said the mixture "has no RESIDENT, so it is absent from
    //    `RungCarry.extra` and resets at every swap-block boundary": true when written.
    //
    // ⛔ THE CUT IS `-n 200`, NOT THE SUITE'S USUAL 40, and the acceptance table is why.  At 40 the
    //    run IS byte-identical — but only `mixfragExtSlide` proposes (1/2) and the WEIGHT slide never
    //    fires, so the weight half of the latent never leaves its start value and "silently reset at
    //    every swap boundary" is a NO-OP for it.  ✔ At 200 BOTH slides fire and accept
    //    (`mixfragExtSlide` 5/6, `mixfragWeightSlide` 7/7) and swaps run at 30 % rather than
    //    saturating, so a REJECTED swap is reachable too.
    test('--replica × --sample-mixfrag: byte-identical cross-tier, with BOTH mixture slides accepted', () => {
      const argv = (trace: string, out: string) => ['-i', inputs.prot, '-m', LG,
        '-n', '200', '-s', '7', '--replica', '--rungs', '3', '--swap-interval', String(SWAP),
        '--trace', trace, '--thinning', '1', '--sample-mixfrag', '-o', out];
      const n = spawnSync(NATIVE, ['mcmc', '--reproducible', ...argv(p('mf-n.tsv'), p('mf-n.sto'))],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
      expect(n.status).toBe(0);
      expect(n.stderr).not.toContain('panicked at');
      const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...argv(p('mf-t.tsv'), p('mf-t.sto'))],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
      expect(t.status).toBe(0);

      // ⛔ NON-VACUITY, read off the REFERENCE's own acceptance table: both halves of the sampled
      //   mixture must have been accepted at least once, and the ladder must genuinely be swapping.
      //   Without these the byte comparison is green against a latent that never moved.
      expect(t.stderr).toMatch(/mixfragExtSlide\s+[1-9]/);
      expect(t.stderr).toMatch(/mixfragWeightSlide\s+[1-9]/);
      expect(t.stderr).toMatch(/Swap acceptance \(adjacent pairs\):\s*0↔1:\s*(?!0%)/);

      expect(fs.readFileSync(p('mf-n.tsv'), 'utf-8')).toBe(fs.readFileSync(p('mf-t.tsv'), 'utf-8'));
      expect(fs.readFileSync(p('mf-n.sto'), 'utf-8')).toBe(fs.readFileSync(p('mf-t.sto'), 'utf-8'));
    }, 1_800_000);

    // ★★ `--sample-tkfdp` LIFTED 2026-12-26 — the twelfth member, and the only one that had been
    //    kept on COST rather than on evidence.  The row read *"UNMEASURED — kept on COST (the 742 s /
    //    `--rungs 4` class)"*; ✔ the cost figure was the wrong CONFIGURATION, not the wrong order of
    //    magnitude: at `--rungs 3` the reference takes **233 s**, and the two tiers are byte-identical
    //    on the TRACE and `-o`.
    //
    // ⛔⛔ THE CUT IS `-n 40 --swap-interval 10` AND A CHEAPER ONE WAS MEASURED AND REJECTED, which
    //    is the reusable half.  At `-n 20 --swap-interval 5` the run is byte-identical too and three
    //    times cheaper — but the reference's acceptance table shows `cluster.pottsSlide 1/2` and NO
    //    `cluster.reassignColumns` row at all (the reference omits a move with zero proposals).  The
    //    TKF-DP latent is BOTH the Potts matrix AND the column partition, and a partition that never
    //    moves from its seed makes "silently reset to seed" a NO-OP — precisely the trap this suite's
    //    `--branch-omega` cell documents.  ✔ At `-n 40 --swap-interval 10` BOTH movers fire and are
    //    accepted **4/4 and 4/4**, with swaps at **100% / 75%**, so the cell is non-vacuous for the
    //    whole latent.  The extra ~6 minutes buys exactly that.
    //
    // ★ It is ALSO the first cross-tier evidence that `SubFactor::TkfDp` tempers correctly at
    //    `temperature_sub != 1`: that arm gained `temper_logsub` on 2026-12-25 and shipped with NO
    //    replica evidence precisely because this owner was the one it fenced.
    test('--replica × --sample-tkfdp: byte-identical cross-tier, with BOTH TKF-DP movers accepted', () => {
      const argv = (trace: string, out: string) => ['-i', inputs.mix, '-m', C10,
        '-n', '40', '-s', '1', '--replica', '--rungs', '3', '--swap-interval', String(SWAP),
        '--trace', trace, '--thinning', '1', '--sample-tkfdp', '-o', out];
      const n = spawnSync(NATIVE, ['mcmc', '--reproducible', ...argv(p('tk-n.tsv'), p('tk-n.sto'))],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
      expect(n.status).toBe(0);
      expect(n.stderr).not.toContain('panicked at');
      const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...argv(p('tk-t.tsv'), p('tk-t.sto'))],
        { encoding: 'utf-8', timeout: 900_000, cwd: REPO });
      expect(t.status).toBe(0);

      // ⛔ NON-VACUITY, read off the REFERENCE's own acceptance table rather than assumed: the swap
      //   ladder must genuinely move history between rungs, and BOTH halves of the TKF-DP latent must
      //   have been accepted at least once.  Without these the byte comparison is green against a
      //   latent that never moved.
      expect(t.stderr).toMatch(/Swap acceptance \(adjacent pairs\):\s*0↔1:\s*(?!0%)/);
      expect(t.stderr).toMatch(/cluster\.reassignColumns\s+[1-9]/);
      expect(t.stderr).toMatch(/cluster\.pottsSlide\s+[1-9]/);

      // THE assertion, on BOTH layers — `-o` is the known-blind one, which is why the trace leads.
      expect(fs.readFileSync(p('tk-n.tsv'), 'utf-8')).toBe(fs.readFileSync(p('tk-t.tsv'), 'utf-8'));
      expect(fs.readFileSync(p('tk-n.sto'), 'utf-8')).toBe(fs.readFileSync(p('tk-t.sto'), 'utf-8'));
    }, 1_800_000);
  },
);
