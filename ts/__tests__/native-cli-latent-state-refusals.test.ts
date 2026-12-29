/**
 * Native-CLI refusals for configurations whose LATENT STATE the native binary cannot carry — the three
 * findings of this batch, each previously a SILENT mis-score rather than a refusal:
 *
 *  1. A C-mixture PROFILE-MIXTURE `-m` model (`lg-c10.json`: a `mixture` array) with NO owner that builds a
 *     real `CMixtureResident`.  `model.rs model_spec` can only return a PLACEHOLDER zero generator there —
 *     the engine's `(alphabet, q, pi)` triple holds ONE A×A matrix while a profile mixture is C per-class
 *     `(Q_c, π_c)` pairs — so with no resident installed that zero `q` became BOTH the target generator and
 *     the align-proposal base (`exp(0·ℓ) = I`), and `pi` was class-0-only.
 *     ★★ **RE-BASELINED 2026-12-29: THE PLAIN CHAIN IS PORTED AND THAT ROW NOW ASSERTS IT RUNS.**  The
 *     native installs the SAME `CMixtureResident` with every mixture move weight ZEROED — a fixed resident,
 *     not a sampler — and is byte-identical to the reference on the per-iteration TRACE and `-o` across 17
 *     of 17 cross-tier cuts (`native-cli-fixed-mixture.test.ts`, the gate that owns the parity claim).
 *     ⛔ WHAT SURVIVES HERE IS NARROWER AND IS STILL REAL: the COMPOSITIONS with a second substitution owner
 *     (`--gtr` / `--sample-cat` / `--sample-raser` / `--sample-raser-persite` / `--partition` / `--mixdom`),
 *     each of which PANICKED at exit 101 the day the chain was lifted — and the two OTHER entry points,
 *     `--final-target <mixture>` and `marginal-likelihood -m <mixture>`, which resolve the model through
 *     their own params path and have no `CMixtureResident` slot to install the fixed factor into.
 *     ⚠ These rows keep the ORIGINAL symptoms in their tags: `--gtr` PANICKED in
 *     `gtr_params_from_rate_matrix` and `marginal-likelihood` printed `log p(D) = -inf ± NaN` at exit 0.
 *
 *  2. `--replica` with an owner whose latent state is not in `replica.rs RungCarry` — each inter-swap block
 *     rebuilds the run config from the template, so the owner's state silently RESETS every swap interval.
 *  3. `--checkpoint`/`--resume` with an owner that has no `resume_*` restore path — the resume continues the
 *     rng stream from a RE-INITIALISED latent state, i.e. a different chain than the one saved.
 *
 * (2) and (3) were hand-maintained lists of owner names in `commands/mcmc.rs` and had drifted: both omitted
 * `--sample-raser-persite`, `--sample-tkfdp` and `--summed-out-msa`.  They are now DERIVED from
 * `engine/move_classes.rs OWNER_CAPS.{carried_across_replica_blocks, captured_in_snapshot}`, so a new owner
 * must declare its carry bits and the CLI call sites need no edit.
 *
 * Pattern (per `native-cli-owner-caps.test.ts`): pin the MESSAGE and a CLEAN exit 1 — never `status !== 0`
 * alone, since an exit code cannot say which guard fired — plus the paired SCOPING test proving the refusal
 * did not swallow a configuration that must still run.  Native is spawned with `--reproducible` (the Audit
 * tier).  Skips if the binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const LG = path.join(__dirname, '__data__', 'lg.json');
const LG_C10 = path.join(__dirname, '__data__', 'lg-c10.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

// A lowercase-20-aa fixture matching lg-c10's alphabet (`arndcqeghilkmfpstwyv`), plus an uppercase one for
// the plain lg.json cases.
const MIX_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const MIX_ROWS = ['A arndcqeghi', 'B ar-dcqeghi', 'C arnd-qeghi', 'D arndcqe-hi'].join('\n');
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');

const ready = fs.existsSync(NATIVE) && fs.existsSync(LG) && fs.existsSync(LG_C10);

(ready ? describe : describe.skip)(
  `native-CLI latent-state refusals [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    let mixIn: string;
    let protIn: string;
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-latent-'));
      mixIn = path.join(dir, 'mix.sto');
      protIn = path.join(dir, 'prot.sto');
      fs.writeFileSync(mixIn, `# STOCKHOLM 1.0\n#=GF NH ${MIX_NWK}\n${MIX_ROWS}\n//\n`);
      fs.writeFileSync(protIn, `# STOCKHOLM 1.0\n#=GF NH ${MIX_NWK}\n${PROT_ROWS}\n//\n`);
    });
    afterAll(() => {
      try {
        fs.rmSync(dir, { recursive: true, force: true });
      } catch {
        /* best effort */
      }
    });

    // ── 1. the profile-mixture placeholder generator ────────────────────────────────────────────────
    const MIX_MSG = 'is a C-mixture profile-mixture model';

    // ★★ RE-BASELINED 2026-12-29, STRICTLY STRONGER rather than loosened.  The plain chain used to be the
    //    first row of this table as a REFUSAL; it is now PORTED, so the row asserts it RUNS AND WRITES AND
    //    that the retired wording is GONE.  ⛔ Every other row still refuses, but by a DIFFERENT message
    //    (the composition guard, not the blanket one), so each needle moved with it — keeping `MIX_MSG`
    //    here would have pinned a sentence the binary no longer emits on these argv.
    test('-m <profile-mixture> plain (no owner flag): PORTED — runs, writes, and no longer refuses', () => {
      const out = path.join(dir, 'fixmix.sto');
      const r = runNative(['mcmc', '--input', mixIn, '-m', LG_C10, '--seed', '1', '--iterations', '5',
        '-o', out]);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.stderr).not.toContain('Deferred-by-name');
      expect(r.status).toBe(0);
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
      // ⚠ The PARITY claim is NOT made here — it belongs to `native-cli-fixed-mixture.test.ts`, which
      //    compares the per-iteration trace cross-tier.  This row only asserts the refusal is gone.
    });

    // The COMPOSITION guard: a second substitution owner.  ✔ MEASURED 2026-12-29, with it lifted ALL of
    // these PANIC at exit 101 — `--gtr` in `gtr_params_from_rate_matrix` (seeding from the placeholder zero
    // generator) and the rest on the engine's mutual-exclusion assert — so the refusal is the only clean
    // exit, not a formality.
    const COMP_MSG = 'a C-mixture profile-mixture model, with no --sample-cmixture / --sample-tkfdp';
    const mixCases: Array<{ tag: string; args: string[] }> = [
      // Was a Rust PANIC: `gtr_params_from_rate_matrix: non-positive exchangeability sum` after seeding
      // GTR from the zero matrix.  (TS also fails here — a WASM `unreachable` — so both tiers exit 1.)
      { tag: '--gtr — was a panic in gtr_params_from_rate_matrix', args: ['--gtr'] },
      { tag: '--sample-cat — a DIFFERENT owner; the reference OVERRIDES, the engine refuses co-ownership', args: ['--sample-cat'] },
      { tag: '--sample-raser — ditto', args: ['--sample-raser'] },
      { tag: '--sample-raser-persite — ditto', args: ['--sample-raser-persite'] },
      { tag: '--partition — ditto (a VALID spec; `--partition 2` is a parse error and reads as a refusal)', args: ['--partition', '1-5:A'] },
      { tag: '--mixdom — owns BOTH factors', args: ['--mixdom'] },
    ];
    for (const c of mixCases) {
      test(`-m <profile-mixture> ${c.tag}: named refusal`, () => {
        const r = runNative(['mcmc', '--input', mixIn, '-m', LG_C10, '--seed', '1', '--iterations', '5',
          '-o', path.join(dir, 'x.sto'), ...c.args]);
        expect(r.status).toBe(1); // a clean die(), not the engine's 101
        expect(r.stderr).not.toContain('panicked at');
        expect(r.stderr).toContain(COMP_MSG);
        expect(r.stderr).toContain(c.args[0]); // names WHICH owner, not just that there was one
      });
    }

    // ⚠ `--gamma` refuses at a DIFFERENT layer — the engine's `needs_trivial_mix` row, which predates the
    //    lift and is a MIRROR (the reference throws "composition over an existing BlockyRateMatrix is not
    //    yet supported").  It is kept apart because its message is not the composition guard's.
    test('-m <profile-mixture> --gamma: refused by the trivial-mix row, not the composition guard', () => {
      const r = runNative(['mcmc', '--input', mixIn, '-m', LG_C10, '--seed', '1', '--iterations', '5',
        '-o', path.join(dir, 'x.sto'), '--gamma', '4']);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain('C-mixture owns the substitution factor');
    });

    // The same placeholder leaks through two OTHER entry points, both guarded by the one shared helper.
    test('--final-target <profile-mixture>: named refusal (the swap target would be the zero matrix)', () => {
      const r = runNative(['mcmc', '--input', protIn, '-m', LG, '--seed', '1', '--iterations', '5',
        '--final-target', LG_C10, '-o', path.join(dir, 'ft.sto')]);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain(MIX_MSG);
    });

    test('marginal-likelihood -m <profile-mixture>: named refusal (was `log p(D) = -inf ± NaN`, exit 0)', () => {
      const r = runNative(['marginal-likelihood', '--input', mixIn, '-m', LG_C10,
        '--bl-prior-rate', '10', '--mcmc-k', '2', '--iters-per-rung', '5']);
      expect(r.status).toBe(1);
      expect(r.stderr).not.toContain('panicked at');
      expect(r.stderr).toContain(MIX_MSG);
    });

    // SCOPING: the two owners that DO build a real `CMixtureResident` from the file must still run.
    test('--sample-cmixture on the SAME model still runs (the refusal is scoped to the owner-less configs)', () => {
      const out = path.join(dir, 'cmix.sto');
      const r = runNative(['mcmc', '--input', mixIn, '-m', LG_C10, '--seed', '1', '--iterations', '5',
        '--sample-cmixture', '--weight-cmixture-weights', '1', '--weight-cmixture-profiles', '1', '-o', out]);
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.status).toBe(0);
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    });

    test('--sample-tkfdp on the SAME model still runs', () => {
      const out = path.join(dir, 'tkfdp.sto');
      const r = runNative(['mcmc', '--input', mixIn, '-m', LG_C10, '--seed', '1', '--iterations', '2',
        '--sample-tkfdp', '-o', out]);
      expect(r.stderr).not.toContain(MIX_MSG);
      expect(r.status).toBe(0);
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    });

    // ── 2 + 3. the derived latent-state-carry refusals ──────────────────────────────────────────────
    // The three owners BOTH hand lists had omitted.  `--sample-tkfdp` needs the profile-mixture model;
    // the other two take plain lg.json.
    //
    // ★ The two carries are SEPARATE dispositions, and `--sample-raser-persite` is why.  I6c (2026-12-18)
    // routed site-ν onto the generic `extra` state channel and LIFTED its `--checkpoint` refusal, while its
    // `--replica` refusal STANDS — `OwnerCaps::carried_across_replica_blocks` is a different bit from
    // `captured_in_snapshot`, and the two cover different owner sets by design.  ⛔ Collapsing them back
    // into one column would re-introduce the narrowing I6c removed.
    //
    // ⚠ This cell going RED is the DESIGNED signal, not an accident: a refusal pin SHOULD fail the day its
    // refusal is deliberately retired, and the fix is to move the row to a runs-clean pin — never to loosen
    // the assertion.  (It had been red since `c421658e` shipped I6c without re-running this tier.)
    const carryCases: Array<{ flag: string; model: string; input: 'mix' | 'prot';
      checkpoint: 'refused' | 'runs'; extra?: string[];
      /** The reference slot names the snapshot must carry for this owner (the SAMPLED half). */
      slots?: string[];
      /** The `Snapshot.adapt` key this owner must contribute (the ADAPTATION half), if it has one. */
      adaptKey?: string;
      /** Whether `--replica` is still refused for this owner, or now runs (the two carries are
       *  SEPARATE bits over different owner sets — collapsing them re-introduces a narrowing). */
      replica: 'refused' | 'runs';
      /** ⛔ The refusal's OWN needle, when it is not the generic carry one.  A shared needle
       *  cannot report a refusal whose REASON moved — which is exactly what happened to
       *  `--summed-out-msa` on 2026-12-27. */
      replicaNeedle?: string;
      /** The reason this refusal must NO LONGER give (a false fact about this binary). */
      replicaRetired?: string }> = [
      // ★ RE-BASELINED AGAIN 2026-12-26: `--replica` was lifted for this owner too, on a cross-tier
      //   byte comparison across four swap blocks.  Both of its carry bits are now `true`.
      { flag: '--sample-raser-persite', model: LG, input: 'prot', checkpoint: 'runs', replica: 'runs',
        slots: ['site.nuClass', 'siteNu.weights'] },
      // ★★ RE-BASELINED 2026-12-27, STRICTLY STRONGER — the carry was BUILT and the refusal MOVED.
      //   The overlay now rides `RungCarry.extra` (`carried_across_replica_blocks: true`), it is
      //   PRE-INSTALLED before `EngineState::new` so no block burns a draw on it, `cur_ll` is
      //   re-scored through `summed_out_target` after a restore, the swap energies take the
      //   both-factor arm, and `ell` is tempered at every accept site.  ⇒ the generic needle
      //   *"not carried across an inter-swap block boundary"* became a FALSE statement about this
      //   binary, so this row pins its OWN reason AND requires the retired one to be GONE.
      //   What refuses it now is a MEASURED REFERENCE defect (GitHub issue #76).
      //   ⚠ The CHECKPOINT half is unchanged and refuses for its own reason: the reference writes
      //   an UNRESUMABLE checkpoint here (issue #69), so lifting it would make the native a
      //   superset with no cross-tier gate.
      { flag: '--summed-out-msa', model: LG, input: 'prot', checkpoint: 'refused', replica: 'refused',
        replicaNeedle: 'GitHub issue #76',
        replicaRetired: 'not carried across an inter-swap block boundary' },
      // ★ RE-BASELINED by the ADAPT CHANNEL: this pin asserted the refusal, and a refusal pin SHOULD
      //   fail the day its refusal is deliberately retired.  Replaced by a STRICTLY STRONGER cell —
      //   runs clean AND the snapshot carries this owner's sampled slots AND its `adapt` group.
      // ★ `--replica` LIFTED 2026-12-26 — this row had stayed `refused` on COST rather than on
      //   evidence (*"the 742 s / `--rungs 4` class"*), and ✔ the cost figure was the wrong
      //   CONFIGURATION: at `--rungs 3 --swap-interval 10 -n 40` the reference takes 233 s and the two
      //   tiers are byte-identical on the trace and `-o`, with swaps at 100%/75% and BOTH TKF-DP
      //   movers accepted 4/4.  The parity cell lives in `native-cli-replica-model-coverage.test.ts`
      //   (it needs a biting cut this suite's short runs cannot afford); what this row now pins is
      //   that the refusal is GONE and the run completes.
      { flag: '--sample-tkfdp', model: LG_C10, input: 'mix', checkpoint: 'runs', replica: 'runs',
        slots: ['cluster.alphaZ', 'cluster.pottsMatrix', 'column.partition'], adaptKey: 'tkfdp' },
    ];

    for (const c of carryCases) {
      const repTitle = c.replica === 'refused'
        ? `--replica × ${c.flag}: refused BY NAME (${c.replicaNeedle ?? 'state not carried across a block boundary'})`
        : `--replica × ${c.flag}: RUNS (the refusal the 2026-12-26 cross-tier sweep lifted)`;
      test(repTitle, () => {
        const out = path.join(dir, `rep-${c.flag.replace(/\W+/g, '_')}.sto`);
        const r = runNative(['mcmc', '--input', c.input === 'mix' ? mixIn : protIn, '-m', c.model,
          '--seed', '1', '--iterations', '10', '--replica', '--rungs', '2', c.flag,
          '-o', out, ...(c.extra ?? [])]);
        expect(r.stderr).not.toContain('panicked at');
        if (c.replica === 'refused') {
          expect(r.status).toBe(1);
          expect(r.stderr).toContain('--replica is refused for');
          expect(r.stderr).toContain(`refused for ${c.flag}`);
          expect(r.stderr).toContain(c.replicaNeedle ?? 'not carried across an inter-swap block boundary');
          if (c.replicaRetired) expect(r.stderr).not.toContain(c.replicaRetired);
        } else {
          if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[rep ${c.flag}]`, r.stderr); }
          expect(r.status).toBe(0);
          expect(r.stderr).not.toContain('--replica is refused');
          expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
        }
      });

      const ckTitle = c.checkpoint === 'refused'
        ? `--checkpoint × ${c.flag}: refused BY NAME (state not in the snapshot)`
        : `--checkpoint × ${c.flag}: RUNS and writes a snapshot (the refusal I6c lifted)`;
      test(ckTitle, () => {
        const ck = path.join(dir, `ck-${c.flag.replace(/\W+/g, '_')}.json`);
        const r = runNative(['mcmc', '--input', c.input === 'mix' ? mixIn : protIn, '-m', c.model,
          '--seed', '1', '--iterations', '10', '--checkpoint', ck, c.flag,
          '-o', path.join(dir, 'ck.sto'), ...(c.extra ?? [])]);
        expect(r.stderr).not.toContain('panicked at');
        if (c.checkpoint === 'refused') {
          expect(r.status).toBe(1);
          expect(r.stderr).toContain('--checkpoint/--resume is refused for');
          expect(r.stderr).toContain(`refused for ${c.flag}`);
          expect(r.stderr).toContain('not captured in the checkpoint snapshot');
        } else {
          // I6c: the generic `extra` channel carries this owner's slots, so the run must COMPLETE and the
          // snapshot must actually carry them — a bare exit 0 would pass against a checkpoint that silently
          // wrote nothing for the owner, which is the failure mode the refusal existed to prevent.
          if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[ck ${c.flag}]`, r.stderr); }
          expect(r.status).toBe(0);
          expect(r.stderr).not.toContain('--checkpoint/--resume is refused');
          const snap = JSON.parse(fs.readFileSync(ck, 'utf-8'));
          expect(Object.keys(snap.extra ?? {}).sort()).toEqual([...(c.slots ?? [])].sort());
          // ⛔ The ADAPTATION half rides a SEPARATE field, mirroring the reference's two channels.  An
          //    owner with an `adapt` group must contribute to it: carrying only the sampled half would
          //    reset the kernel's tuning on resume, which is the exact reason this owner was refused.
          if (c.adaptKey) expect(Object.keys(snap.adapt ?? {})).toContain(c.adaptKey);
        }
      });
    }

    // ⛔⛔ RE-BASELINED 2026-12-28 — exactly as its `--sample-cat` sibling below was on 2026-12-26, and for
    //    the same reason one day later.  This asserted `--replica × --time-tree` is "the one NON-OWNER
    //    conjunct that survives", and that refusal was LIFTED on 2026-12-27 (the blocker was ONE missing
    //    `RungCarry.mode2` field).  ★ It was RED AT HEAD, and it is the THIRD pin that one lift stranded —
    //    `native-cli-replica` and `native-cli-replica-folded` carried the same stale claim.
    //
    // ⚠ WHY ALL THREE WERE INVISIBLE: the `native-cli` tier had NEVER COMPLETED ON MAIN (240 min serial
    //    against `concurrency.cancel-in-progress`, so every push discarded it).  The first SHARDED run
    //    surfaced all four of the day's stale pins at once.  The recorded rule — *a commit that lifts a
    //    refusal owes the tier that pins it* — is only enforceable if that tier can finish.
    //
    // ★ Re-based as a RUNS pin with an output check, following the sibling's shape, NOT deleted. This
    //   suite has no TS runner (it is a refusal suite), so cross-tier byte-identity is asserted by
    //   `native-cli-replica` and `native-cli-replica-folded`; what this cell owes is that the refusal is
    //   GONE and the run is real — plus that the two RETIRED reasons are absent, so the day a different
    //   `--replica` guard starts firing here it is not mistaken for this one.
    test('--replica × --time-tree RUNS (the refusal the 2026-12-27 RungCarry.mode2 carry lifted)', () => {
      const out = path.join(dir, 'rep2.sto');
      const r = runNative(['mcmc', '--input', protIn, '-m', LG, '--seed', '1', '--iterations', '10',
        '--replica', '--rungs', '2', '--time-tree', '-o', out]);
      if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[rep tt]', r.stderr); }
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('--replica is refused for --time-tree');
      // ⛔ Both RETIRED reasons must be absent, not just the current one: this member's reason moved
      //    twice (to "Mode-1 only", then away entirely), and a shared needle cannot report a refusal
      //    whose REASON changed.
      expect(r.stderr).not.toContain('Mode-1 only');
      expect(r.stderr).not.toContain('not carried across an inter-swap block boundary');
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    });

    // ★ RE-BASELINED 2026-12-26, and this pin going red was the DESIGNED signal: it asserted that
    //   `--replica × --sample-cat` is refused, and the cross-tier sweep LIFTED it — native and
    //   reference are byte-identical on the per-iteration trace AND `-o` across four swap blocks with
    //   `cat.reassignGibbs` / `cat.alphaZSlice` accepted.  ⛔ The fix is to move the row, never to
    //   loosen the assertion, so it is now a RUNS pin with its own output check.
    test('--replica × --sample-cat RUNS (the refusal the cross-tier sweep lifted)', () => {
      const out = path.join(dir, 'rep3.sto');
      const r = runNative(['mcmc', '--input', protIn, '-m', LG, '--seed', '1', '--iterations', '10',
        '--replica', '--rungs', '2', '--sample-cat', '-o', out]);
      if (r.status !== 0) { /* eslint-disable-next-line no-console */ console.error('[rep cat]', r.stderr); }
      expect(r.status).toBe(0);
      expect(r.stderr).not.toContain('--replica is refused');
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    });

    // SCOPING: a carried owner must still replica/resume.  `--sample-raser` IS in `RungCarry` and has a
    // `resume_raser`, so it is the positive control for both predicates.
    test('--replica × --sample-raser still runs (RungCarry.raser) — the refusal is not blanket', () => {
      const out = path.join(dir, 'rep-raser.sto');
      const r = runNative(['mcmc', '--input', protIn, '-m', LG, '--seed', '1', '--iterations', '10',
        '--replica', '--rungs', '2', '--sample-raser', '-o', out]);
      expect(r.stderr).not.toContain('--replica is refused');
      expect(r.status).toBe(0);
      expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    });

    test('--checkpoint × --sample-raser still runs (resume_raser)', () => {
      const out = path.join(dir, 'ck-raser.sto');
      const r = runNative(['mcmc', '--input', protIn, '-m', LG, '--seed', '1', '--iterations', '10',
        '--checkpoint', path.join(dir, 'ck-raser.json'), '--sample-raser', '-o', out]);
      // ⚠ The negative needle is the CHECKPOINT path's own wording.  It used to read `refused here:`,
      //    which the checkpoint guard no longer emits at all — leaving it there would have made this
      //    assertion pass trivially rather than scope the refusal.
      expect(r.stderr).not.toContain('--checkpoint/--resume is refused');
      expect(r.status).toBe(0);
      expect(fs.existsSync(path.join(dir, 'ck-raser.json'))).toBe(true);
    });
  },
);
