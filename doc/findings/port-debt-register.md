# The port-debt register — everything PINNED, DEFERRED or DECLARED but not fixed

**Status:** living register.  **Opened 2026-12-02** (Ian: *"I hope you're tracking all emergent bugs
and possible code improvements so that you can address them once we have a working port with a
complete test base"*).

### I-17 — `--mixdom × --replica` DIVERGES AT THE FIRST SWAP-BLOCK BOUNDARY, and the structural columns say it is a SCORING gap not a RESET (2026-12-26)

**MEASURED, with a control.**  With the `--replica` model guard lifted, native vs reference at
matched argv (`--rungs 3 --swap-interval 10 -n 40 --thinning 1`, `-m lg.json`, 4-taxon protein):

```text
  trace rows 1-11 (header + iterations 1-10, the WHOLE first swap block)   byte-identical
  row 12 = iteration 11, the FIRST past the first boundary                 DIFFERS
    native  11  -85.78960833775795  2.344767357222736  4.5  10  0 0 0
    ref     11  -86.62050222434598  2.344767357222736  4.5  10  0 0 0
  30 of the 40 data rows differ thereafter; `-o` differs in the branch lengths AND the alignment
  (B reads `-adefgaikl` natively vs `a-defgaikl` on the reference)
```

★ **THE STRUCTURAL COLUMNS ARE IDENTICAL AT THE FIRST DIFFERING ROW** — tree height
`2.344767357222736`, total tree length `4.5`, alignment length `10` — while `logL` moves **0.830894
nats**.  That is *the same state scored differently*, which is the signature of a carried LIKELIHOOD
being wrong, not of a latent being reset to its seed (a reset latent would move the state too).

**CONTROL:** the identical argv WITHOUT `--replica` is byte-identical cross-tier on BOTH layers and
is non-vacuous (11 distinct logL, every mover firing), so the divergence belongs to the replica
block path and not to `--mixdom` scoring in general.  Reproduced independently twice.

⬜ **CANDIDATE MECHANISM, stated as a candidate rather than a finding.**  `RungCarry` carries
`indel` / `sub_mix` / `gtr` / `extra` / `adapt`, and has **no `mixdom` twin** for the bespoke
`resume_mixdom` field; meanwhile `run.rs`'s MixDom post-restore is deliberately NOT
`recompute_cur_ll` (it needs the ψ-ORDERED forward — one of the two documented non-uses of the
shared re-score).  So the slots may well travel in `extra` while `cur_ll` is re-scored through the
wrong target at each block start.  ⚠ Settling it needs instrumenting the per-block `cur_ll`; it was
NOT done here, because the refusal fences it either way.

**DISPOSITION: ~~refused, not fixed~~ — ★★ CLOSED 2026-12-26/27.  The candidate mechanism above was
RIGHT and INCOMPLETE: it named ONE defect and there were FOUR, each hidden behind the one before
it, so each had to be fixed before the next became visible.**

```text
  1. POST-RESTORE RE-SCORE gated on the bespoke `resume_mixdom` channel ⇒ a RungCarry block fell
     through to the shared `recompute_cur_ll()` = base TKF92 on the DECOUPLED q/pi.
     ⇒ THIS IS THE 0.830894 nats, reproduced to the digit at iteration 11.
  2. SUPPLIED-ψ PRE-INSTALL gated the same way ⇒ `EngineState::new` burned a variable number of
     SamplePaths draws seeding a ψ the restore then replaced.  With (1) fixed the separation simply
     MOVED to iteration 13, the native REJECTING a move the reference accepts — a re-phased move
     stream, not a wrong value.
  3. SWAP ENERGIES: `final_log_sub_untempered` / `final_log_indel_untempered` were the base fold +
     base indel, where the reference routes the swap's untempered components THROUGH MixDom's own
     overrides (`orderedFactorKey: 'substitution-felsenstein'`, `ownedZeroFactors: ['indel-pairhmm']`)
     ⇒ `logSub` IS the whole ordered logZ and `logIndel` is identically 0.
  4. THE TARGET WAS SCORED UNTEMPERED at every accept site: MixDom is not a `SubFactor` arm, so the
     2026-12-25 "the nine owner arms now temper" fix did not reach it.  Cold-rung-correct, a
     DIFFERENT LAW on every hot rung.
```

⛔⛔ **(3) IS INVISIBLE TO THE PER-ITERATION TRACE, and that is the reusable half.**  A differing
swap decision at the LAST block boundary moves only `-o`, so the measured symptom was a cold trace
**byte-identical** to the reference sitting beside a final history whose branch lengths were another
rung's.  The tell was arithmetic rather than a comparison: the trace's own last-row
`total_tree_length` did not match the `-o` tree's, while two CONTROLS (`--sample-cat`, bare) matched
exactly.

★ **A CONTROL SEPARATED (4) FROM THE REST BEFORE IT WAS BUILT.**  At `--hot-temp 1.0` — every rung
at `T = 1`, so no tempering anywhere — the two tiers were ALREADY byte-identical on BOTH layers with
swap acceptance 100 %/100 %.  That is what identified tempering as the sole remainder rather than
leaving it as a fourth hypothesis to chase.

✔ **AFTER ALL FOUR: SIX cross-tier cuts byte-identical on the TRACE *and* `-o`** — `--hot-temp`
1.5/2/4 × seeds 3/7/11 × n 40/80/120, for `--mixdom` AND `--sample-mixdom` — with swaps ACCEPTED at
up to **100 %/75 %** and all six MixDom param arms firing and accepting on the reference's own table
(`mixdomExchGibbs` 5/5, `mixdomKappaMainGibbs` 2/2, `resampleOrdering` 1/1, `mixdomFreqGibbs` 2/2,
`mixdomIndelRateScale` 1/1, `mixdomNuGibbs` 1/1).  ⛔ The gate's cut is `--hot-temp 1.5`, NOT the
DEFAULT ladder: at the default (4) this fixture's swaps accept **0 %/0 %**, so defect (3) — whose
only symptom is a differing swap decision — is UNREACHABLE there.

⚠ **BYTE-NEUTRAL for every previously-reachable run, MEASURED rather than argued:** 21 configs
(base · gtr · +Γ4 · +I · sample-indel · cat · raser · raser-persite · partition · mixfrag ·
electric-monk · summed-out · bl-prior · time-tree · mixdom · sample-mixdom · cmixture · tkfdp ·
replica×{base,cat,raser}) byte-identical to the PRE-change binary on `-o`, the full
`--trace --thinning 1`, stdout, stderr and the exit code; plus three `--checkpoint`/`--resume`
cycles (mixdom / sample-mixdom / cat) identical including the CHECKPOINT BYTES, and the coupled
`--families --sample-mixdom` driver identical on every family's output.  `temper_logsub` early-returns
at `t_sub == 1.0`, and the only route to a non-1 `t_sub` for this owner was a hot `--replica` rung.

★ **AND A CENSUS HOLE CLOSED WITH IT.**  `sub_tempering_reachability` enumerates `SubFactor` ARMS,
so it was GREEN throughout defect (4) — MixDom has no arm for it to read.  The sibling
`every_both_factor_owner_target_either_temperS_or_is_kept_out_of_replica` now covers the BOTH-FACTOR
owners, with its population DERIVED from the `composes_with_trait == false` bit the trait census
already pins (that bit means exactly *"this owner's carried target is not an `engine_likelihood`
call"*), and the tempering status read from the target function's own BRACE-MATCHED body rather than
a line window.  ✔ Proven to bite, naming the owner and its target.

⚠ **AND ONE MEMBER OF THAT ROW IS KEPT ON COST RATHER THAN ON EVIDENCE**, which is a different
thing and is recorded as such: `--sample-tkfdp × --replica` is the 742 s / `--rungs 4` class, so it
is the one member of the twelve that was never measured.  Its `extra` + `adapt` plumbing is identical
to the eleven that lifted, so the expectation is that it lifts too — but an expectation is not a
measurement.

### I-16 — THREE STALE REFUSAL PINS IN ONE SESSION, and nothing can see the fourth (2026-12-26)

**MEASURED, not estimated:** `ts/__tests__/native-cli-*.test.ts` carries **164 refusal-exit
assertions across 76 files** (`status===1` 113, `status!==0` 53; needles `stderr.toContain` 311,
`stderr.toMatch` 78).

⛔ **Three of them were stale at HEAD in a single session** — `--manifest`, `--auto` and
`--align-aux uniform` — each left red by a commit that PORTED the capability without re-running the
tier pinning its refusal. Every one was found by accident, days later, while working an unrelated
row. The rule (*"a commit that lifts a refusal owes the tier that pins it"*) is written down and
keeps being paid late because **nothing enforces it**.

★ **Why a cheap STATIC check is available and was not obvious:** `bin/evolmoves/refusals.rs` already
EXTRACTS every refusal message from the binary's own source (both the `die()` and the
`eprintln!`+`exit(1)` idioms). So a census can ask *"does every jest refusal NEEDLE still appear in
some extracted message?"* with **no spawning and no chain** — if a `die()` is deleted by a port, its
needle stops matching and the census goes red AT THAT COMMIT.

⚠ **TWO REASONS IT IS NOT BUILT HERE, both scope rather than effort.**
(a) **Where it lives is an owner-level call.** The natural home is Rust (durable, next to the
extractor), but its POPULATION is `ts/__tests__/native-cli-*.test.ts` — files that are themselves
cross-tier and partly retire with TypeScript. A guard whose subject dies with the reference is the
shape W2-5 exists to avoid.
(b) **The needle→refusal relation is many-to-many and not yet measured.** A cell may pin a substring
shared by several refusals, or a reworded fragment; the `--auto` case was NEEDLE DRIFT (still
refused, reworded) where `--manifest` was a genuine PORT — opposite remedies. A census that cannot
tell those apart would report drift as a lifted capability.

⇒ **THE MEASUREMENT IS NOW DONE, and it says the guard is FEASIBLE BUT NOT YET WRITABLE.**
Joining the needles against the 395 refusal messages the binary can emit:

```text
  stderr .toContain sites                283
    NEGATIVE (.not.toContain)            102   excluded: a negative assertion is not a pin
    TEMPLATE literal (${...})              8   excluded: unmatchable against a static string
    too short (<12 chars)                 53   excluded: not identifying
    CHECKABLE needles                    120
      matching NO live refusal            43
```

⛔ **The naive predicate is UNUSABLE: 121 of 259 "misses" on the first pass were false
positives** — `'panicked at'` is a NEGATIVE assertion (102 sites), eight are template literals, and
many of the rest are ordinary SUCCESS-path stderr notes (`'Acceptance rates'`, `'bumping swap
interval to 10'`, `'Shared (global) parameters: indel.rates'`, `'built WITHOUT the GPU host'`).
Even after excluding those three classes, **most of the surviving 43 are still notes, not refusals**.

★ **The discriminator that is actually needed:** a refusal needle is one asserted in a cell that
ALSO asserts a NON-ZERO EXIT. That is per-CELL context, so the census must parse test blocks rather
than scan a file — which is the real cost, and the reason this is a sized increment rather than a
rider. Population to work with: **~120 checkable needles**.

⚠ Do NOT build it from the file-level scan: at a 43/120 apparent-miss rate it would cry wolf on
every run, and the predictable response to a noisy guard is to weaken or delete it — which is how
the estate would end up with no check at all where it currently has three stale pins a year.

## What this file is for

The Rust port has, by design, accumulated a class of item that is neither a bug report nor a
completed fix: **a defect or improvement that was MEASURED, then deliberately not acted on**, because
acting on it would have re-baselined a sampler, widened a guard's predicate for every row, or
smuggled an unreviewed behaviour change into an unrelated increment.  Each one was recorded where it
was found — in a commit message, a code comment, or a plan row — and **that is exactly how such
items get lost**: commit messages are not greppable by subject, code comments are scattered across
~40 files, and `doc/plans/rust-endgame.md`'s tables are archived when the endgame completes.

⛔ **This file is NOT a plan.** It does not schedule anything.  It is the single place to look when
the port is complete and the question becomes *"what did we decide not to do, and why?"*

⚠ **It is also not yet CHECKED.**  The repo's register convention (the W10-5 refusal register, the
W12-0 unit census, the W5-6 successor register) derives its population from the source and fails when
a row goes stale.  This one is hand-maintained, so treat a row as *"true when written"* and re-measure
before acting.  Making it checked — a census over `DEFERRED-BY-NAME` + the "NOT fixed" idiom in
`rust/src/`, compared to these rows as SETS — is itself an item (**D-9**).

## How to read a row

Each row says WHAT was measured, WHY it was not fixed, and WHAT UNBLOCKS it.  The *why* is the
load-bearing part: several of these are deliberate and should STAY deferred until a specific gate
exists.

---

## A. Duplicated derivations (a value computed in two places)

**A-1 · `log_sub_history`'s inline copy of `column_peel_inputs`** — ✔ **MERGED 2026-12-21.**
✔ MEASURED (W12-86, 2026-12-02): perturbing the shared helper to drop observed INTERNAL nodes from
`leaf_residues` left the sampled-ancestor factorisation test GREEN — the production loop re-spelled
the same five lines and never called the helper.
★ The row recorded the merge as a *behaviour-risk* refactor on the hot per-column path, and named its
unblocker: **a byte-neutrality A/B over the standard config sweep**.  Both halves were measured and
BOTH came back clean: **14 configurations byte-identical** against the pre-change binary on `-o` AND
the full `--trace --thinning 1` (base, `--gtr`, `--gamma 4`, `--invariable`, `--gtr --gamma 4`,
`--sample-indel`, `--sample-cat`, `--sample-raser`, four move-weight cuts, `--summed-out-msa`,
`--electric-monk`), and the instruction counter reporting an **IMPROVEMENT**, not a regression:
**−2.833 % Ir on protein8, −14.342 % on dna4** (`scripts/perf/instr-baseline.json` re-baselined with
that reason, so the gain is now what a future regression is measured against).
⇒ the hot-path objection was right to raise and did not survive measurement.
★ The pin test SURVIVES, with its prose corrected: its loop is now a TRANSCRIPTION of the retired
inline spelling, i.e. an independent second derivation rather than a copy of live code — a census
comparing a function to ITSELF would pass whatever it computed.
⚠ The three OTHER `let present: FxHashSet<Node>` sites are NOT this duplication and stay inline, each
measured: `summed_out.rs:295` builds TWO residue vectors (pinned + free), `likelihood.rs:1401` fills a
one-hot f32 tensor for the GPU offload, and `indel.rs:583` is the pin test itself.

**A-2 · `tkfdp_log_prior` did not call `tkfdp_block_sizes`** — ✔ **MERGED 2026-12-21.**
✔ MEASURED (W12-45): it carried its own verbatim copy of the same loop, so the prior scored sizes
that function never produced.  The first perturbation hit the copy and left the real one green.
★ The row deferred it *"same reason as A-1"* — the hot-path/behaviour-risk argument — and that reason
did not survive measurement for A-1, so it does not stand here either.  ✔ **3 `--sample-tkfdp`
configurations byte-identical** against the pre-change binary on `-o` AND the full trace (n=6/s=3,
n=12/s=7, n=6/s=11; 5-9 distinct logL), cargo's 18 tkfdp tests green, and `npm run test:perf`
*"no regression"*.
★ **And the merge moves the panic message TOWARD the reference rather than away.**  TS raises it from
the shared derivation (`blockSizesFromSlot: block member … absent from the current MSA`); the retired
inline copy said `tkfdp_log_prior:`, naming the CALLER.  ✔ No test pinned either spelling, so this is
a faithfulness gain and not a re-baseline.
→ The `Δprior == Δcrp_log_density` checked fact survives as the independent pin.

**A-3 · `log_gamma_pdf` and `log_gamma_density` are two spellings that MUST NOT be unified.**
✔ MEASURED (W12-15): the TypeScript reference carries TWO disagreeing copies — `block-gibbs.ts`
(unguarded at `x ≤ 0`) with eleven call sites, and `goldman-yang.ts` (guarded) with nine.  Rust
routed all twenty through the unguarded form, giving a log-prior of **+∞** at `shape < 1, x = 0`.
⛔ The fix was NOT "add the guard": guarding in place would have fixed nine call sites by breaking
eleven.  Both behaviours are now pinned separately so a future "unification" fails loudly.
→ See `[[reference-may-have-two-disagreeing-copies]]`.

**A-4 · Four descriptor keys carried with hand-written behaviour** — ✔ **RE-MEASURED AND LARGELY
CLOSED 2026-12-21.**  ⚠ The row treated the four as ONE population; ✔ re-measured they are in THREE
different states, which is why only one needed deriving:

| key | state |
|---|---|
| `impliesTimeTreeMessage` | **already DERIVED** — 4 readers; W8-4 wired it, and the row did not say so |
| `ingestGapsAsMissing` | ✔ **DERIVED 2026-12-21** — was `gaps_as_missing: electric_monk` |
| `requiresLeafAnnotations` | still hand-written per flag; now **CENSUSED** |
| `requiresBinaryTree` | ✔ **MEASURED INERT on BOTH tiers**; now pinned |

★ **`ingestGapsAsMissing`** re-decided from the FLAG what the registry DECLARES, where the reference
derives it (`ingestGapsAsMissingActive`, `ts/evolbrew/build-run.ts`) — so a SECOND declarer would be
honoured there and silently ignored here.  ✔ Byte-neutral on 5 configs, and non-vacuously so
(`--electric-monk` demonstrably changes the chain).  ⛔ Deriving it raised a question the hardcoding
could not: a declarer with NO native flag binding now REFUSES BY NAME rather than defaulting to
`false`, because a silently skipped gaps-as-missing ingest is a wrong likelihood, not a missing
feature (issue-#159 class).

⛔⛔ **`requiresBinaryTree` is NOT a drift site, and only measuring settled it.**  ✔ On a trifurcating
fixture BOTH tiers refuse with the SAME sentence (*"input tree is not binary: node '*1' has degree
4 > 3 (multifurcations are not supported)"*) and they refuse it **with no `--masco` present at all**
⇒ the check is UNCONDITIONAL at ingest, not keyed on the declaration.  Deriving it would change
nothing; what was owed was saying so.

→ PINNED by `commands/mcmc.rs::descriptor_key_census` (3 tests): the `ingestGapsAsMissing` and
`requiresLeafAnnotations` declarer sets must match their native bindings, each bound flag must
actually appear in the file, and `requiresBinaryTree`'s inertness rests on the unconditional ingest
check still being there.  ✔ Proven to bite — planting a second `ingestGapsAsMissing` declarer fails it
by name.
⬜ **STILL OPEN:** `requiresLeafAnnotations` is censused, not derived — the four sidecar requirements
are still four hand-written `die()`s (plan row **W8-8**).

---

**A-5 · `trait_ref.map_or(0.0, …)` hand-written at THREE sites** — ✔ **CLOSED 2026-12-21.**
The two `prune_graft_forward` arms were a hand-written SECOND and THIRD copy of
`history_weight_target`'s whole expression, and only the shared one was covered by
`weight_assembly_tests`.  ★ The substitution is **bit-identical BY CONSTRUCTION, not merely equal in
value**: the local `mix` in that function IS `tsp.mix()`, so the two arms are literally
`history_weight_target(h, tsp, indel_factor, trait_ref)` — and the file's own comment at `:635`
already said so about a sibling call.
✔ **BYTE-NEUTRAL, MEASURED not argued**: 9 configurations against the pre-change binary (base, `--gtr`,
`--gamma 4`, `--sample-indel`, `--weight-spr`, `--weight-nni`, `--weight-nnia`, `--weight-spra`, and a
live `--trait-ctmc` run) byte-identical on `-o` AND the full `--trace --thinning 1`, all non-vacuous
(17-25 distinct logL).  ★ The trait cell carries its own CONTROL: the trait run DIFFERS from the
no-trait one, so the term is demonstrably live and the neutrality is not vacuous.
★ What it buys: `weight_assembly_tests`' trait coverage now reaches all three sites BY CONSTRUCTION
instead of one.  The 3-18-nat trait-omission defect §A5 fixed lived in exactly this shape — a weight
assembly re-spelled per call site.
⚠ The remaining `trait_ref.map_or` at `:818` is NOT the same expression (a standalone trait term for
the deferred-pendant breakdown, not the full weight target) and is deliberately left alone.

**A-6 · ✔ RESOLVED 2026-12-02 — NOT a defect, and structurally so; but the safety is now CHECKED.**
The QUESTION was: `history_weight_target` / `log_lh_prime` (the reattach / SPR / NNI weight) take a
`TargetSpace` — a `(q, pi, mix[, ProfileMix])` tuple — NOT a `SubFactor`.  So for an owner whose
likelihood is a per-column / per-branch FACTOR OVERRIDE, the weight would score the SPACE's
generator rather than the owner's factor.

✔ MEASURED: that is UNREACHABLE.  Of the 15 `OWNER_CAPS` rows, **ELEVEN carry `TopoSet::NONE`**, so
no topology mover exists for them.  The **four** that permit one — `raser`, `mutsel`, `cmixture`,
`gy94` — are exactly the owners whose generator IS the resident pair or the threaded profile:
`state.rs`'s `q_res`/`pi_res` chain builds from `raser.compound()`, `mutsel.build_q(...)`,
`build_gtr_q(...)` and `build_gy94_rate_matrix(...)`, and `cmix_profile` threads the C-mixture's
per-class `(Q_c, π^(c), w_c)` into BOTH spaces (B3 Phase 2 existed for exactly this).

⛔ The remaining hazard is NOT the current behaviour but the fact that it rests on an agreement
between TWO HAND-MAINTAINED TABLES with nothing checking it — this repo's most-repeated defect
shape.  Widening an owner's `TopoSet` without adding it to the `q_res` chain would make the weight
silently score the BASE generator: finite, plausible, invisible to every existing gate.
→ CLOSED by `engine/move_classes.rs mod weight_path_generator_agreement`, which checks the
agreement in BOTH directions (a widened `TopoSet` with no generator fails; a stale allow-list entry
fails) with a non-vacuity floor on the size of the live set.  ✔ Both proven to bite.

## B. Float-order and numerics items deliberately left in place

**B-1 · The K=1 reattach weight-prior fold order** — ✔ **CLOSED BY I8b (2026-12-18); the ROW was
stale, and so was a doc comment.**
✔ MEASURED (W6.A-9): they folded `E(bl folded IN) + (T + O)` where the canonical accept-path order is
`E(no bl) + O + bl + T`; **8.5 %** of randomised f64 trials differ, worst `|Δ| = 4.55e-13`.
★ **I8b moved all fifteen reattach-family weight sites onto `full_prior_from_param`**, so the engine
has ONE prior fold and the ordering question cannot be asked twice.  ✔ VERIFIED here by measurement
rather than by reading: of the EIGHT `engine_prior` mentions left in `topology/moves.rs`, **seven are
comments and the ONE live call is `slice_branch_move`'s `gtilde`** — exactly the declared SUBSET
consumer, not a sixteenth weight site.
⛔⛔ **AND TWO DOC COMMENTS CONTRADICTED EACH OTHER FOR THREE DAYS.**  `timetree/dispatch.rs` said
§A5g is CLOSED; `engine/target.rs` still listed *"the reattach-family WEIGHT prior (16 sites) …
DEFERRED-BY-NAME as plan row W6.A-9b / §A5g"* as a surviving caller.  I8b moved the code and not that
doc — Pattern 8.  ✔ Corrected 2026-12-21; the guard
`the_prior_fold_is_written_in_exactly_two_declared_places` was already right (it declares
`dispatch.rs` and `target.rs`, and `slice_branch` reaches `log_bl_prior` only INDIRECTLY, so it is
not a direct fold site).
⚠ ⇒ a side finding about the D-9 deferral census: it counts deferral MENTIONS, and ✔ 2 of 127 are
historical QUOTATIONS inside correction notes.  Recorded in that module rather than hidden.

**B-2 · `fsa/amap.rs:99-101,162-170`, the crate's last uncanonicalised float-over-hash-map sum**
— ⛔ **DISPOSITION CORRECTED 2026-12-21: do NOT canonicalise it as a tidy-up.**
The row read *"UNBLOCKED BY: nothing; it is a small, self-contained canonicalisation."*  ✔ Re-measured,
that is wrong in its CONSEQUENCE, for two reasons the row did not state:
· the maps are **`FxHashMap`** — a DETERMINISTIC hasher, not randomly seeded — so the order is
  arbitrary but STABLE per build, not a run-to-run reproducibility bug;
· ✔ the native and the reference agree **BYTE-FOR-BYTE** on the FSA warm start, on four fixtures
  including one where the three aligners produce three DIFFERENT answers.
⇒ sorting the sum would change its float ASSOCIATION and could therefore **break a measured cross-tier
identity rather than fix anything**.  Canonicalising `amap.rs` is a RE-BASELINE decision needing both
tiers moved together, not a self-contained cleanup.

⛔⛔ **AND THE GATE THAT WOULD HAVE CAUGHT A BREAK WAS VACUOUS FOR THE ALIGNER IT NAMES.**
`native-cli-init` loops `--aligner {viterbi-sl, fsa, profile-nj}` cross-tier — but ✔ MEASURED, on its
own fixture (and two others tried) **all three produce the IDENTICAL sha256**, so the `fsa` cell would
pass with the FSA aligner entirely broken.  CLAUDE.md already recorded that convergence for the GOLDEN
cell (*"three cells would buy nothing"*); what nobody recorded is that the CROSS-TIER cell inherits the
blindness.
✔ FIXED: `ts/__tests__/__data__/init-aligner-discriminating.fa` (a `simulate --seed 3` draw along
`((A:0.5,B:0.5):0.4,(C:0.5,D:0.5):0.4)`, gaps stripped — divergent enough that the alignment is
genuinely ambiguous) SEPARATES the three, and four new cells pin it: one asserting the three answers
DIFFER (so the rest cannot go vacuous) and three asserting native == TS byte-for-byte.
✔ Proven to bite: pointing the fixture at a converging draw fails the non-vacuity cell `Expected: 3,
Received: 1`.

**B-3 · The lossy `√π` multiply-divide round-trip in `matexp.rs` is removable for EVERY generator.**
✔ MEASURED (the `+I` zero-generator finding): taking `p[(i,i)] = p_sym[(i,i)]` directly is
mathematically identical and removes a 1-ULP error on 3 of 20 LG08 states.
⛔ NOT DONE: TypeScript reaches that same Rust code, so it would shift `exp(Q·t)` by up to 1 ULP for
every model on BOTH tiers at once — a broad deliberate re-baseline.
→ UNBLOCKED BY: the TS retirement (after which only one tier moves).

**B-4 · Float formatting at an exact tie differs cross-tier.**
✔ MEASURED (W6.A-6): Rust `{:.3}` rounds half-to-EVEN, JS `toFixed(3)` half-AWAY-from-zero, so
`4.0625` prints `4.062` vs `4.063`.  **30** `{:.N}` sites make it a CLASS.
⚠ **THAT COUNT IS STALE AND I CANNOT REPRODUCE IT UNDER ANY SCOPING (re-measured 2026-12-16):**
`{:.N}` occurs **6** times in `bin/evolmoves` (the CLI's own rendering), **59** in `analysis/`
(the report renderers the CLI calls — consensus, model-finder, trace-diag), **50** in `engine/`,
**153** repo-wide (197 counting scientific `{:.Ne}`).  ⇒ the SIZE of this decision is currently
unknown, which matters because the cost of choosing a convention scales with the population.
Re-scope it to the USER-FACING subset before W3.A freezes a table, not after.
⛔⛔ **"INVISIBLE TODAY" IS STALE — re-measured 2026-12-21.**  `cli/model-finder` **already freezes
`stdout.txt`**, an IC table of rendered floats, `certified_by: "ts-cli"` — i.e. a rendered float table
is frozen AND was minted by byte-equality against the reference.  It is green only because no value in
THAT table currently lands on a tie.  ⇒ the class is live in a frozen cross-tier artifact, not a
future risk.
✔ **AND THE SCOPE IS NOW MEASURED** (the row asked for this: *"re-scope to the USER-FACING subset
before W3.A freezes a table, not after"* — too late, but now sized).  Of **199** `{:.N}` sites:
**134 TEST-ONLY**, 4 panic/assert messages, 4 other production, and **~59 USER-FACING**, concentrated
in `cli/golden_probes.rs` (25 — a developer-facing verify report), `analysis/model_finder.rs`
(**18 — this cell's table**) and the consensus renderers (7).  ⇒ the decision's blast radius is the
model-finder table plus the consensus reports, NOT 153 sites.
✔ **APPLIED at the cell that is exposed**: `rust/tests/golden_cli.rs` now states the owner's direction
where a reader of a FAILING `cli/model-finder` lands — re-baseline it, never re-implement JS rounding,
because a shim would have to live at all ~59 user-facing sites.
★★ **DECIDED (owner, 2026-12-16): CANONICALIZE THE RUST VERSION.**  Rust's `{:.N}` half-to-EVEN is
the convention; the reference's `toFixed` half-AWAY is the tier that differs on a tie.  ⇒ nothing in
the port bends to JS, a frozen table freezes the RUST rendering, and a cross-tier byte comparison of
a rendered float that fails on a tie is RE-BASELINED, never "fixed" by re-implementing JS rounding.
✔ APPLIED where it is already load-bearing: the two byte-equality cells in
`native-cli-marginal-likelihood-cross-tier.test.ts` now state that direction at the assertion, so a
future failure sends the reader to the re-baseline rather than to a rounding shim.
⚠ The count above is stale and the user-facing population still wants scoping (below), but that no
longer blocks W3.A — the convention question it gated is settled.
★★ **THE POPULATION IS NOW MEASURED, AND THE SITE COUNT WAS THE WRONG QUESTION (2026-12-17).**
What matters is EXPOSURE, not occurrences: 153 repo-wide → **23** outside `#[cfg(test)]` → ~15
after dropping the test/golden harness (`stat_harness`, `golden_probes`, `golden.rs`) → **~14
genuinely user-facing sites across 5 subcommands** — `model_finder` 7 (the ranked table + the
"Best model" line), `consensus-tree` 2, `consensus-alignment` 2, `consensus.rs`'s clades TSV 1,
`readouts` 1. ⛔ **FOUR are ALREADY frozen by a golden cell** (`cli/model-finder`,
`cli/consensus-tree`, `cli/consensus-alignment`, `cli/score-msa`), so this row's own "becomes a
false ENGINE CHANGED the moment a cell freezes a rendered table" is not a forecast — that moment
has passed.
★ **AND IT IS REACHABLE, REPRODUCED LIVE CROSS-TIER — not latent.** An exact decimal tie lives on
a DYADIC rational `k/2^m`, and `consensus.rs` computes `support = count / n_samples`, so ANY
power-of-two sample count puts every clade support exactly there. ✔ MEASURED on a 32-record trace,
29 carrying the clade (`29/32 = 0.90625` EXACTLY): native writes `0.9062`, the TS CLI writes
`0.9063` — same input, same subcommand, both exit 0.
⚠ **Only HALF of ties diverge**, which is why none had been hit: the conventions coincide whenever
the digit BEFORE the cut is ODD (`31/32 = 0.96875` ⇒ both `0.9688`). And the committed fixtures
use FIVE samples, so every support is `k/5` — never dyadic, never a tie. ⇒ those four cells are
green because of their FIXTURE, not because the class is closed.
✔ **PINNED, not avoided** — `native-cli-consensus-tree.test.ts` "B-4 the {:.4} tie convention":
two cells pinning BOTH tiers' renderings by value (the diverging half AND the agreeing half, so it
cannot pass by comparing two values that were never going to differ), plus
`nat.replace(/0\.9062/g,'X') === ts.replace(/0\.9063/g,'X')` — the RENDERING differs and nothing
else does. ⛔⛔ **It CANNOT live in the golden tier, and that is structural not a choice:** a golden
cell's premise IS byte-equality against the reference at mint, and `declared_narrowing` — the one
escape — is EXIT-CODE ONLY (`cli/golden.rs` refuses it on a non-refusal cell; the `native-self`
stamp is gated `layer == "exit-code"`). A by-design cross-tier difference on an ARTIFACT layer
belongs in a jest cell that pins both tiers.
⬜ **STILL OWED:** the other three frozen cells (`model-finder`'s 7 sites are the biggest
concentration) have no tie in their fixtures and no pin. Whoever re-mints one with a
power-of-two-shaped fixture must expect a byte to move and re-baseline it DELIBERATELY.

**B-5 · `Math.max` NaN propagation vs the port's `if x > max` scan** — ✔ **FIXED 2026-12-21.**
✔ MEASURED (W11-1/O5): an ALL-NaN input gave `−∞` natively and `NaN` in the reference, because
`Math.max` PROPAGATES NaN and the `>` scan SKIPS it (`NaN > −∞` is false).
★ Fixed on the DEGENERATE path, not in the scan: only the all-NaN input reaches the `max == −∞`
early return without touching the accumulator, so the hot loop is untouched and a no-NaN array is
bit-identical BY CONSTRUCTION.  ✔ Confirmed: **8 configurations byte-identical** against the
pre-change binary — with a CONTROL that the two binaries actually differ, because an earlier A/B ran
`cargo build` from the wrong directory, never rebuilt, and compared the old binary to ITSELF.
✔ The row's *"the mixed case agrees"* was RIGHT and worth re-checking: `Math.max(1,NaN,3)` is NaN, so
the reference is NaN either way — but the port's accumulator already propagated it, so only the
all-NaN corner differed.
★ **A DECLARATION WAS RETIRED ON ITS OWN INSTRUCTION.**
`audit_order::the_all_nan_max_scan_diverges_from_the_reference_and_this_is_declared` pinned the
divergence and its failure message said *"if this now returns NaN … this declaration must be RETIRED,
not re-baselined"*.  It failed; it is retired, with a correction note in its place, and the opposite
behaviour is pinned by `numerics::math::tests::log_sum_exp_propagates_nan_like_math_max` — which also
pins the two degenerate NON-NaN cases (empty, all `−∞`) UNCHANGED so the fix cannot widen past its
subject.

**B-6 · The A=61 ECM eigensolve is ~1e-6 relative-wrong at ordinary π and ordinary `t`.**
Task #191.  ✔ Re-measured and DOWNGRADED the same day: the worst ABSOLUTE error is 1.198e-11 and the
error reaching one peel step is ~7× the ULP floor, not nine orders of magnitude.
⛔ LAPACK is NOT an available fix (it cannot run in wasm, and the Audit tier's premise is
native⇔wasm bit-identity).  Owner call (2026-11-19): *easy win only*.

---

## C. Guards that are narrower than their subject

**C-1 · The refusal register saw only the `die()` idiom** — ✔ **CLOSED BY I10 (2026-12-19); the row
was stale.**  ✔ MEASURED (W5-1): **94** `eprintln!(…); exit(1)` refusals were invisible, and that set
held at least one DECLARED CAPABILITY NARROWING (`init`'s codon deferral).
★ I10's Rust register scans BOTH idioms — ✔ verified at `refusals.rs:471` (`exit(1)`) and `:515`
(`eprintln!(`) — and the missing 27.4 % turned out to hold **TWO** measured capability gaps, not one.
Population today: **357 sites / 314 rows**.

**C-2 · The `ObsTable` "table WIDER than the spec" direction is unasserted by necessity.**
Batch C ⑧.  Closing it needs `ObsTable` to carry its own `block_count` through 17 construction
sites, including wasm entries fed from JS arrays that do not know it.
⛔ DEFERRED-BY-NAME.  (B3 step 1 closed the other direction by making `aug` a private field.)

**C-3 · `common_clock_rate` reads an arbitrary hash entry.**
Safe ONLY while the strict-clock all-equal invariant holds.  → PINNED by
`tree.rs::the_strict_clock_rates_are_all_equal_which_is_what_makes_the_pick_safe`, which asserts the
INVARIANT and states plainly that the pick itself is arbitrary once it breaks.

**C-4 · The positional-pick lint covered `engine/` and `tree.rs` only** — ✔ **CLOSED 2026-12-21.**
Now the SHARED crate walk (`crate_sources()`), so `fsa/`, `kernels/`, `models/`, `io/`, `analysis/`,
`numerics/` and the whole `[[bin]]` are inside a lint whose entire subject is *a pick somebody writes
LATER* — the blind-population shape I9 removed one directory down, left one directory up.
✔ **Proven to bite on the NEW population**: a `.values().next()` planted in `fsa/amap.rs` fails it by
name.  ⚠ My FIRST probe was invalid — it anchored on `pub(crate) fn`, which occurs **ZERO** times in
that file, so it never landed and the green run said nothing.  Verify the perturbation IS live before
reading a null.
⛔ **It found ONE undeclared site, and it is a FALSE POSITIVE now DECLARED:**
`replica.rs::run_replica_native`'s `chains.into_iter().next()` — `chains` is a `Vec<HistoryData>`
indexed by RUNG, so element 0 is rung 0, the COLD (β = 1) chain.  The lint keys on the PATTERN and
cannot see the type.  ★ The declaration buys the load-bearing fact nothing else stated: returning the
cold rung is REQUIRED, not incidental — a hot rung samples a tempered law, so any other element would
hand back a chain from the wrong target.

---

## D. Instruments and coverage

**D-1 · 18 of 21 WGSL GPU scripts still take their oracle from the TS kernel**, and ~19 hardcoded
`1e-3`/`1e-4` tolerances are CHOSEN rather than `Bound::Derived` (W2-8).  The tier now RUNS; it is
not yet independently oracled.

**D-2 · `set_gpu_fels_min_cols` has no caller and no flag** (W6.A-3), so the GPU Felsenstein
crossover cannot be lowered for a measurement.
✔ RE-CHECKED 2026-12-21: still **ZERO** call sites outside its own definition.
★ It is NOT unmanaged, though — `global_state.rs` DECLARES it with that measurement as the reason, so
it is a declared dead setter rather than a `pub fn` nobody noticed.  ⇒ the open question is a
DISPOSITION, not a discovery: wire a `--gpu-fels-min-cols` flag (which costs an option-spec row, a
`manifest_role`, and an entry in the native-only-flag census) or delete it.  ⛔ NOT done as a rider:
adding CLI surface to enable a measurement nobody is currently taking is speculative, and the GPU tier
is D-1's subject.

**D-3 · 29 owner-specific numeric wasm exports have a DECLARED but not PROVEN oracle** (W2-6).  They
need a golden CELL that turns that owner on, not new machinery.

**D-4 · `chain` coverage in the export census covers the COMPUTATION, not the WRAPPER** — a bug in a
`#[wasm_bindgen]` shim (argument order, a units conversion) moves no trajectory digest (W2-6).
→ This is why **W2-3**'s localising probes are NOT made redundant by W2-2.

**D-5 · 240 census fields across 117 rows have NO SURVIVING SOURCE** after the truncation incident
(W12-0 review).  Declared in `TRUNCATED_PROSE_UNRECOVERABLE`, guarded in both directions.  Those 117
suites are *classified, not yet briefed*.

**D-6 · W12-0's review completeness critic was cut off by a usage limit.**  Four named, UNVERIFIED
candidates remained.  ✔ **CANDIDATE 1 VERIFIED AND CLOSED 2026-12-21**; three still unverified (the
`_diag_` exclusion's count; the drop detector's scope; `d13UnblockedRows`'s prefix regex).

✔ **CANDIDATE 1 WAS REAL: all NINE live tier-1 suites under `ts/wasm/__test__/` were in NEITHER
register.**  ⛔ And the mechanism is worse than an oversight — the census's population predicate
`isCensusCandidate` annotates every exclusion it makes (`_stat_` → W5, `native-cli-` → W3, `_diag_`
→ W2 …), but the walk read ONE DIRECTORY, so a whole directory was excluded by the `readdirSync`
argument with no annotation at all.  That is exactly the failure the census's own design warns about
(*"an UN-annotated exclusion is how a suite falls between two registers and is never ported by
either"*), committed BY the census.
✔ FIXED: the walk now reads `ts/wasm/__test__/` as well, and all nine are rowed as `wasm-parity` —
population **338 → 347**, `wasm-parity` **15 → 24**.  Each row names its own kernel and what its
successor must pin; ★ three are NOT simply "W2 work" and say so: `dynfield-wasm` is a **DROP** (the
cap>2 family is omitted by standing directive, so there is no native subject),
`submat-exp-wasm-parity`'s absolute half ALREADY exists in T4.ABS's `expm-*` cells, and `fsa-wasm`'s
end-to-end half is now pinned natively by `native-cli-init` (B-2).
✔ Proven to bite: deleting one row reports it MISSING by name.

**D-7 · `web/node_modules` is absent in this environment**, so `cd web && npm run build` and the
web vitest suite have never been run against the W8-2 / W8-4 work.

**D-8 · The `--features "cli gpu"` cargo test count** — ✔ **MEASURED 2026-12-21.**
The row said the figure was stale AND self-contradictory: it read *"362"* against a then-current 359
(i.e. **+3**) while the same sentence said *"the extra 14"*.
✔ **MEASURED: `cli gpu` = 1008 passed / 0 failed / 75 ignored**, against `cli` = 994 / 0 / 73.
⇒ **exactly +14 tests and +2 ignored** — so the *"extra 14"* half was RIGHT and the absolute *"+3"*
was the wrong half.  The gpu tier is GREEN (0 failures).
⚠ The row's operational warning STANDS and was honoured: a gpu build overwrites the same
`rust/target/release/evolmoves` the `native-cli-*` suites spawn, so the cli-only binary was rebuilt
immediately afterwards and `build-info` re-checked to report `cargo_features: ["cli"]`.

**I-15 · A `BranchKey` IS AN INTERNAL ENCODING AND THE TWO TIERS' DIFFER** — found 2026-12-25 while
porting `--nn-log-trajectories`, whose JSONL writes branch keys.  ✔ MEASURED: the SAME edge `(3,5)`
is **`12884901893`** natively (`tree.rs make_branch_key`: `(lo as u64) << 32 | hi`) and
**`201326597`** on the reference (`ts/tree.ts makeBranchKey`: `lo * 2^26 + hi`, because a JS `number`
is an f64 and a 32-bit shift would carry the key past the exact-integer range).  Both are correct;
neither is a wire format.

⛔ **The hazard is that nothing warns.**  The native value is perfectly well-formed, so a consumer
reading it joins on a branch that does not exist — silently.  `--nn-log-trajectories` converts at the
writer (`ts_branch_key`) and is byte-identical to the reference.

⚠ **ONE site still emits the native encoding, and it is LATENT rather than live:**
`analysis/state_lumping.rs full_state_key` interpolates `{bk}` raw (and SORTS branches
lexicographically on that decimal), where the reference's own live output reads `134217732, 2,
201326596` — the 26-bit form.  ✔ Why it does not bite today: the W5-57 report asserts VISIT COUNTS
and z-scores, which depend on the PARTITION the keys induce and not on the key strings, and the
partition is identical either way.  ✔ And `topology_key` / `alignment_key` — the W5-2 lumping whose
keys ARE compared cross-tier whole-string — emit leaf bipartitions and match lists, so they are
encoding-independent by construction and unaffected.

⛔ NOT fixed here: converting `full_state_key` would change every key string that report emits, which
is its own re-baseline and belongs with that report rather than riding on a trajectory-sink port.

**D-9 · This register is not CHECKED** — ✔ **the DEFERRAL half is now a CENSUS (2026-12-21).**
`rust/src/engine/deferral_census.rs` (4 tests) walks the production-truncated crate, extracts every
`DEFERRED-BY-NAME` SITE, and compares the per-file counts to a hand-written `STATED_PER_FILE` table
re-derived exactly.

⚠ **"COMMENT BLOCK" is what this row and the function's own doc USED to say, and it understates the
census by one whole population.**  ✔ MEASURED 2026-12-25: the extractor's `else` arm matches the
marker on ANY non-comment line as well, so a `die("… deferred-by-name …")` REFUSAL MESSAGE is counted
exactly like a comment block — and the match is case-INSENSITIVE, so a lowercase message counts too.
Retiring the `--samples` refusal moved `commands/mcmc.rs` **45 → 44** (total **113 → 112**) with no
comment touched at all.  ★ That is the RIGHT behaviour — a refusal that says *"deferred-by-name"* IS
a deferral, and the point of the register is that the backlog be countable wherever it is written
down — but it is surprising while the doc promises less than the code does, so both are corrected.

⛔⛔ **THIS ROW'S OWN NUMBER WAS STALE BY 2.4× — the register failing in the way it warns about, inside
the sentence proposing the fix.**  It said **54**.  ✔ MEASURED at the time: **123 blocks across 23 files** (127 when D-9 was written; `--adapt-ladder` ported 2026-12-21, the coupled `--sample-mixdom` refusal LIFTED 2026-12-22) (174 raw
line matches, of which 42 sit in test modules and 5 are continuation lines of a block already counted).  ⚠ **Those figures are HISTORICAL and this prose is NOT the authority** — the live count is the census's own
`STATED_TOTAL` (`rust/src/engine/deferral_census.rs`), **99 as of 2026-12-29** (⚠ THE SAME DRIFT, AGAIN, AND IN A SENTENCE THAT WARNS ABOUT IT — this prose read **101 as of 2026-12-28**, and before that **109 as of 2026-12-26** when the literal had already moved 109 → 107 → 104 → 101 → 98. ★ It is the strongest argument for the row's own proposal: nothing checks a number written in prose, so the only durable fix is to stop quoting one. **Read `STATED_TOTAL` itself; this sentence is not the authority and has now been wrong twice.**), which its test re-derives
exactly; read it there rather than from this paragraph, which is hand-maintained and has already been stale once.

★ **The unit is a BLOCK and the key is a per-file COUNT, both on evidence.**  ✔ Keyed by LINE the
population is 132 and the three shortest are `"(deferred-by-name)."`, `"are deferred-by-name."` and
`"yet — deferred-by-name: the \"` — tails of WRAPPED sentences carrying no reason, so a line splits one
decision across rows and makes a re-wrap look like a change.  ⛔ And a TEXT key (the refusal register's
shape, right there because a refusal MESSAGE is user-facing) would churn on every clarification of an
internal comment, and the predictable response to a high-churn census is to weaken it.
⚠ **The hole that leaves, named rather than implied:** a +1/−1 inside the SAME file nets out.

✔ **PROVEN TO BITE** — a separate deferral block inserted into `io/newick.rs` fails with
`found 3, stated Some(2)`; raising the reason bar fails the substantiveness leg; both sources restored
byte-exact.  ⚠ **And the FIRST perturbation was INVALID twice over, which is the reusable part:**
appended at EOF it sat BELOW the `#[cfg(test)]` cut and was invisible (the I7a trap), and prepended at
the top it MERGED into the adjacent `//!` block, so the block count was unchanged.  A probe for a
per-block census has to create a genuinely separate block.

⛔⛔ **AND IT FOUND A BLIND SPOT IN THE SHARED WALK ON ITS FIRST RUN.**  `source_census::test_only_modules`
read declarations only from `mod.rs` and `lib.rs`, so the whole `[[bin]]` crate — whose root is
`main.rs` — had none read: `#[cfg(test)] mod refusals;` was invisible and **`refusals.rs`, 301 rows of
refusal TEXT, was being handed to every `crate_sources` consumer as PRODUCTION source.**  Exactly the
I-10 shape (*"the old extractor scrapes 21 phantoms out of `refusals.rs` itself"*), one directory up.
✔ **INERT when found** — the only pre-existing consumer is the global-state census and `refusals.rs`
holds ZERO `static`/`thread_local!` items — so no shipped guard changed; the deferral census is the
first consumer it would have biased, and it reported the phantom immediately.  FIXED by reading
`main.rs` too.

⬜ **STILL OPEN:** the `"NOT fixed"` idiom (2 sites) is not censused, and the register's PROSE rows are
still unchecked — a row whose claim is a MEASUREMENT cannot be auto-verified without re-running it,
which is how **E-9** sat stale for four days.  The deferral half is the mechanically checkable part.

---

## E. Capability gaps and cross-tier divergences

**E-0e · ★★ A REFERENCE-SIDE INERTNESS MAP for the remaining Port rows (swept 2026-12-21).**
Three increments this session were nearly certified by gates that could not express their subject
(`--adapt-ladder` inert below `-n 100`; `--sample-tkfdp × --replica` blind because `-n 6` is shorter
than one swap block; `--s-coup` inert without `--sample-tkfdp`).  ⇒ before writing a gate for ANY
remaining row, MEASURE whether the flag changes the REFERENCE's output at the scale the gate will
run.  Swept on `protein-clean4.stk` / `lg.json` at `-n 20` unless noted:

| flag | reference | changes output? |
|---|---|---|
| `--forward-memory-budget 1000000` | exit 0 | **INERT** — the budget is larger than the matrix |
| `--forward-memory-budget 100` / `0` | exit 0 | CHANGES — forces the linear-strip path |
| `--reattach-attach uniform` / `nn` | exit 0 | **INERT** on this fixture — ⛔ and that reading was INCOMPLETE: see **I-11**.  `nn` is not merely inert here, it is COERCED to `likelihood` by `coerceOption`'s fail-soft enum branch on EVERY fixture.  The observation was in this table on 2026-12-21 and the conclusion was not drawn, because the row lacked the control that separates "this fixture cannot see it" from "the flag is not honoured": a GARBAGE value behaving identically.  ★ An inertness map needs a value that CANNOT be implemented as its own control. |
| `--tabulate-time-grid 10` | exit 1 | malformed — the format is `cMin:ratio:K` |
| `--tabulate-time-grid 1:2:5` | exit 0 | CHANGES |
| `--adapt-weights` | exit 0 | **INERT** at `-n 20` (adaptation fires at the hundred-boundary) |
| `--subst-model wag` | exit 0 | ⛔ **NOT inert — the `-o` LAYER IS BLIND.** ✔ Re-measured 2026-12-22: `lg`/`wag`/`dayhoff`/`mtrev` all write the SAME `-o` while every TRACE and every INITIAL likelihood differs (lg −289.2981, wag −290.1962, dayhoff −293.1048). PORTED that day. |
| `--nn-log-trajectories <f>` | exit 0 | output INERT; the effect is the SINK (3 rows written) |

- **★ THE REUSABLE POINT:** five of the eight are inert at the scale every `native-cli` cell uses, so
  a cross-tier byte comparison would be GREEN against an unimplemented flag.  For each, the gate must
  either run past the feature's own threshold (`--adapt-weights`: >100 iterations; a swap block for
  anything replica-side) or assert the SINK/readout rather than the chain.
- **⚠ `--subst-model wag` being inert even WITHOUT `-m` is NOT a licence to call that half ported** —
  CLAUDE.md records the opposite measurement (shadowing `-m` with the name gives native ≠ TS on wag,
  jc69 AND jtt), so this fixture simply cannot see it.  Two measurements that disagree mean the
  FIXTURE differs, and the one with power wins.
- **✅ `--forward-memory-budget` PORTED 2026-12-22** — byte-identical cross-tier on **32 cuts**, with
  the budget MOVING the chain in 23 of them (inert in 9: a budget larger than the forward matrix).
  ⚠ That non-vacuity split is the point: on the small 4×8 fixture a budget of 1000 never binds, so a
  byte comparison there is green against a completely unimplemented flag.  The history below is kept
  because the ROUTE to it is the reusable part.
- **⛔⛔ ITS REFUSAL'S REASON WAS FALSE, AND A SHIPPED TEST HAD BEEN
  PROVING THE OPPOSITE (settled 2026-12-22).**  The refusal said *"the linear-strip traceback's RNG
  order is not reproduced"*, and this row called the claim UNMEASURED on the ground that the Rust
  kernel's tests are self-consistent only.  ⚠ Both were wrong: ✔
  `ts/wasm/__test__/smide-linspace-wasm-parity.test.ts` is a CROSS-TIER suite (17/17 green) whose
  own header says it checks *"a seeded WASM traceback produces the EXACT SAME path + logProb as the
  TS `smideForwardTracebackLinearSpace`"*, drawing the two rngs IN LOCKSTEP — and its last cell is
  end-to-end: `makeSmideForward(finite budget)` routes to the WASM linspace path and matches TS.
  ⇒ **the rng order IS reproduced and was never the blocker.**  ★ Fourth refusal this session whose
  stated reason did not survive being checked, and the second whose "no cross-tier test exists"
  premise was refuted by grepping for one.
- **★ THE REAL BLOCKER, now in the refusal:** under a finite budget the reference returns a
  `LinearSpaceBackedForward` whose `getLogF` **THROWS on any interior (M/I/D) cell** — only the
  absorbing-E normaliser and the S origin are available — while `engine/align/kernels.rs` builds the
  full matrix and hands `matrix.get_log_f(i, j, s)` to the traceback.  ⇒ a finite budget is a
  DIFFERENT FORWARD OBJECT, not a flag on the existing one, and the port is a second path through
  the align kernel that never materialises the matrix.  **RE-SIZED M → S**: the kernel it needs
  (`smide_forward_traceback_linear_space`) already exists and is cross-tier validated; what remains
  is the align-path branch plus a `NativeRunConfig` field.  ✔ That estimate held: the port is one
  branch in `align_nodes`, one config field, and a RUN-SCOPED thread-local mirroring the reference's
  own `setForwardMemoryBudget` + `finally` restore (threading it through `align_nodes`' FOURTEEN call
  sites would have been a different design from the one being ported).  ★ THREE guards fired on their
  own and were updated deliberately: `SERIALISED_FIELD_COUNT` 108 → 109 (the new config field), the
  D-9 deferral census (the lifted deferral), and I11's global-state census, which refused the new
  thread-local until it was DECLARED with its reason and its RAII guard — exactly the hazard class
  that census was built for.


**E-0d · ✅ PORTED 2026-12-22, EXCEPT WITH `--gtr` — and that exception is a MEASURED REFERENCE
DEFECT, filed as issue #73.**  The coupled rate mixture ships: `rates.gammaAlpha` + `rates.gammaK`
(+ `rates.invariantFraction`) are the FIFTH `GLOBAL_SLOTS_*` family, seeded once on the dedicated
stream, threaded as one `[p_inv, gamma_alpha]`, suppressed in every per-family block (read back and
asserted) and moved by two coupled slides.  ✔ **Byte-identical to the reference on 48 cuts** —
`--gamma 4`, `--invariable`, both together and `--gamma 4 --sample-indel`, over 2- and 3-family
collections at n = 40/120/400 and two seeds — with the shared-parameter acceptance tally equal on
every cut.
- **★ THE SHARING PREDICATE IS KEYED ON THE FLAG, NOT THE WEIGHT, and that was MEASURED rather than
  inherited from the mixfrag precedent.**  ✔ `--families --gamma 4 --weight-gamma-alpha 0` still
  prints `Shared (global) parameters: rates.gammaAlpha, rates.gammaK` on the reference and THEN
  throws *"every global/collection operator has weight 0"*.  ⇒ the reference decides scope by SLOT
  and refuses a collection with no mover; it does not fall back to a per-family fixed mixture.
  ⚠ That is the OPPOSITE of `shares_mixfrag`, which reads the `sample` field — so neither owner's
  predicate could have been inferred from the other.
- **⛔⛔ `--gtr` × a rate mixture stays REFUSED, on a NEW reason, not the old one.**  The reason that
  stood here (*"the mixture values are per-family state"*) EXPIRED the moment they were shared.
  ✔ MEASURED: with `--gtr` the two tiers diverge on the shared-parameter tally alone — every family's
  bytes still match — and diffing both tiers' per-move accept assembly localised it exactly: moves
  1-6 bit-identical, first divergence at a POOLED move, with `ll` and `dPrior` agreeing to the digit
  and only the PROPOSAL differing.  ★ ROOT CAUSE, read off the reference: `gtr-pooled.ts` hands the
  mixture-FOLDED blocky generator to `pooledHolmesRubinStats`, which runs the SINGLE-CLASS
  `holmesRubinEStepAuto`, then indexes both the statistic and the matrix at BASE alphabet positions
  ⇒ under +Γ/+I the pooled conditional is built from RATE CLASS 0 alone.  Its single-family sibling
  routes a mixture through the pooled-across-rate-classes E-step that `\secref{gtrmixgibbs}` added;
  that fix never reached the collection operator.  ⚠ It is a MIXING defect, not a wrong answer — the
  Hastings uses the same statistic forward and reverse, so the reverse-E-step firewall keeps DB
  exact — but matching it would mean reproducing an incoherent E-step in the tier that is about to
  become the specification.  Refused by name, defect filed as **issue #73**, native sized **S** once
  the reference is fixed (the driver already passes the shared mixture to both arms).
- **⚠ A LATENT CENSUS HOLE THE PORT EXPOSED, in code I had shipped the day before.**  The F-7
  coupled-target probe was a `#[cfg(test)]` item placed ABOVE `run_families_coupled`, and the source
  scrapers truncate each file at its first `#[cfg(test)]` ⇒ every refusal below it was invisible.
  ✔ INERT when introduced (`families.rs` had no `die()` below that point) and caught the moment this
  port added one, by the refusal census reporting `site count moved: 360 vs 361`.  Third instance in
  this estate of the production-only rule hiding exactly what the increment was adding.  Fixed by
  moving the probe below all production code, with the reason recorded at the site.

**E-0d (ORIGINAL ENTRY, kept for the measurement trail) · ⛔⛔ `--families` × A RATE MIXTURE WAS A
LIVE SILENT WRONG ANSWER (found + refused 2026-12-21).**  `--families --gamma 4` printed *"No shared sampling terms"* and ran **N INDEPENDENT
families**, each sampling its OWN `rates.gammaAlpha` — targeting `prior^F` instead of `prior`, a
DIFFERENT STATIONARY LAW rather than a slower chain, at exit 0 with a plausible output file.
✔ MEASURED on the reference, which POOLS them BY NAME in its own `Shared (global) parameters` line:
`--gamma 4` → `rates.gammaAlpha, rates.gammaK`; `--invariable` → `rates.invariantFraction`;
`--gtr --gamma 4` → the GTR trio PLUS both rate slots.
- **⛔ THE PRE-EXISTING GUARD COULD NOT REACH IT:** it was `gtr && (gamma || invariable)`, so a mixture
  WITHOUT `--gtr` fell straight through.  **The owner is the RATE MIXTURE itself**, not its
  combination with `--gtr`.  ★ Same class as the `--gtr --families` defect F-5 fixed (*"the dispatch
  keyed on `sample_indel` alone"*) and the two F-7 found — a FIFTH and SIXTH owner, and the third time
  this exact shape has been caught by reading the reference's own pooling line.
- **REFUSED BY NAME**, the standing posture: a declared, countable narrowing beats a plausible-looking
  mis-targeted chain.  The message names the pooled slots AND the consequence (`prior^F`).
- **★ SIZED M, and the sizing is on evidence:** the two movers are SCALAR slides
  (`alphaSlide` / `pInvSlide`) — far simpler than mixfrag's mixture or mixdom's five slot families —
  and the engine ALREADY pools Holmes-Rubin statistics ACROSS RATE CLASSES
  (`engine_holmes_rubin_estep_gtrmix`).  ⚠ The TERM ORDER is measured and load-bearing:
  `run-analysis.ts` pushes gtr at :650, `gammaIidRateMixture` at :656, `invariableSites` at :661 and
  `indelRates` at :685, so the two new movers sit BETWEEN gtr and indel.
- **★★ WHAT THE PORT ACTUALLY NEEDS, derived by starting it and reading the driver (2026-12-21).**
  The sizing above said *"the movers are scalar slides"*, which is true and INCOMPLETE — the slides
  are the easy half.  ✔ MEASURED in `run_families_coupled`: **`sub_mix` is `Vec<[f64; 2]>`, one entry
  PER FAMILY** (`sub_mix[f] = out.final_sub_mix`), which is the defect's mechanism seen from inside.
  Coupling it is four changes, not one:
  (a) `sub_mix` becomes ONE shared `[f64; 2]` threaded like `cur_q`/`cur_pi`, and `family_ll`'s
      signature changes with it;
  (b) the per-family block config must SUPPRESS `w_gamma_alpha` / `w_pinv` (the `weight_fields`
      mechanism `GLOBAL_SLOTS_*` already has), or each family keeps walking its own copy under a
      driver that thinks it is shared — the invariant the coupled-families census exists to check;
  (c) the Exp(α) and Beta(p_inv) PRIORS must enter `global_log_prior` ONCE, not once per family — the
      property `families.rs` already carries for the other shared parameters (counting them `F` times
      targets `prior^F`, which is the very bug being fixed);
  (d) two propose arms transcribing the engine's own slides — ⚠ and their Jacobians DIFFER
      (α is a MULTIPLICATIVE log-space RW with `ln(α'/α)`; p_inv is a LOGIT-space RW with
      `ln[p'(1−p')/(p(1−p))]`), so a copy-paste between them biases one axis.
  ⛔ A half-built version was started and REVERTED rather than landed: the declarations alone would
  be a declaration nothing reads, and a coupled sampler that is subtly wrong is worse than a refusal.
  ⚠ Validating it needs the F-4/F-5 discipline — byte-identity AND the shared-parameter ACCEPTANCE
  TALLY cross-tier, at a chain long enough for the shared values to propagate (F-5 measured the
  mover-order defect byte-identical at n=40 and divergent at n=400).
- **GATE** `native-cli-families-rate-mixture.test.ts` (5) pins the MEASUREMENT, not the refusal: each
  cell ALSO requires the REFERENCE to pool that owner by name, so the gate goes red the day the
  coupled sampler lands.  Plus a CONTROL that `--families` with NO mixture still runs — without it a
  blanket refusal would satisfy every cell while deleting a shipped capability.


**E-0c · ★★ `--sample-tkfdp` × `--replica`: THE BLOCKER IS NAMED, and a SOURCE GUARD caught what
FIVE byte-identical cross-tier cuts did not (2026-12-21).**  Phase 6's sizing said the first two
constraints were the `--replica` refusal and the T_coup axis.  ✔ The carry half is now built and
SHIPS (`RungCarry.adapt`, phase 3's channel given its second consumer), and with it flipped on,
`--sample-tkfdp --replica` ran and matched the reference BYTE-FOR-BYTE on five cuts.
⛔⛔ It is still WRONG, and `move_classes::sub_tempering_reachability` refused the build by name:
**`--sample-tkfdp` takes the UNTEMPERED `SubFactor::TkfDp`**, so a rung at `temperature_sub != 1`
would silently ignore the tempering the reference applies (`ts/mcmc.ts temperSubLogL` on the
subOverride) — a hot rung sampling a different law, at exit 0, with a plausible output file.
- **✔ WHY THE FIVE CUTS WERE BLIND, measured not guessed:** they ran `-n 6` against the default
  `--swap-interval 10`, so **the whole run is shorter than ONE swap block** — the reference's own swap
  report reads `0↔1:100% 1↔2:0%` off a single sweep.  The carry is barely exercised and no hot
  history reaches the cold rung, so the defect cannot express itself.  ⇒ the byte gate was green
  against a configuration in which the bug is unreachable — the
  [[a-byte-gate-can-be-green-against-a-dead-sampler]] class, with the SOURCE guard as the instrument
  that saw it.
- **★ THE REMAINING WORK IS NOW ONE NAMED ITEM**, not an open question: temper the `SubFactor::TkfDp`
  arm (and its eight untempered OWNER siblings, which the same guard fences).  The replica adapt
  plumbing is done and is what every other adapt-carrying owner will need.
- **⚠ COST NOTE for whoever builds the gate:** TKF-DP under MC³ is slow and NOT uniformly so —
  ✔ `--rungs 3` cuts take ~1.8 s each while `--rungs 4` takes **742 s**, the hot-rung length runaway.
  A real gate must run past a swap block (`-n` well over `--swap-interval`), which is far more
  expensive again; budget for it rather than reaching for the short cuts that look green.


**E-0b · ★ `--s-coup` / `--ladder-coup` ARE INERT WITHOUT `--sample-tkfdp` — measured 2026-12-21.**
They configure the replica COUPLING tempering axis `T_coup`, which only exists when a TKF-DP cluster
coupling term is resident.  ✔ MEASURED: on a plain `--replica --rungs 3` protein run at `-n 200`,
`--s-coup 1.5` leaves the reference's output BYTE-IDENTICAL to the no-flag run.  ⇒ porting the two
flags on their own would be **a declaration nothing reads** — the `slot_names()` shape this estate
keeps recording — and any gate written for them without `--sample-tkfdp` would be vacuous by
construction.  ★ This independently CONFIRMS the Phase-6 sizing note (*"I14's premise is FALSE: the
decomposition is the THIRD constraint, not the first"*), reached from the opposite direction: the
binding prerequisite is `--sample-tkfdp` × `--replica`, not the coupling decomposition.
⇒ the two flags stay refused, and their row now says WHY rather than naming the axis alone.


**E-0 · ★ A PORT ROW THAT WAS NOT A GAP — `--replica` × `--checkpoint`/`--resume`, re-classed
2026-12-21.**  The refusal register carried it in the **Port** class, i.e. counted as a capability the
reference HAS and the port LACKS, because the native message read *"C2b v1; deferred-by-name"* — which
sounds like a native-only limitation.  ✔ MEASURED: the reference refuses the SAME pairing by name
(*"--checkpoint / --resume is single-chain only (not --replica)"*), so there is no capability to lose
and nothing is owed under D-C.  ⇒ `port` **40 → 39**, `mirrored-refusal` **29 → 30**, and the native
message now SAYS the reference agrees — which is what stops the next reader opening a port row for
work that does not exist.  ★ This register's job is as much to stop unnecessary work as to find
necessary work, and that is the second time this week it has done so (the first was
`fbd-sampled-ancestor-move`).  Gated by `native-cli-replica-checkpoint-mirrored.test.ts` (3), which
pins BOTH tiers' messages plus a CONTROL that the same run without `--checkpoint` succeeds and agrees.



**E-1 · `mcmc --output` ARITY** — an imported manifest cannot `launch`, because `import` writes
`outputAbsPath: null` and the native `mcmc` declares `--output` REQUIRED (W1-5).  Three sinks need
the reference measured.  → W6.B PORT row.

**E-2 · `marginal-likelihood` differs cross-tier in VALUE** (native `-304.830604` vs TS `-171.8375`
on the same input; the `-` control differs identically, so it is unrelated to gap characters).
Pre-existing, unattributed.

**E-3 · `evolmovesVersion` disagrees between `Cargo.toml` (0.1.0) and `package.json` (1.0.0)**, and
`App.tsx` stamps it into every web-built manifest (W8-4).  Which is canonical is a
release-engineering decision nobody has made.

**E-4 · A non-BMP character diverges cross-tier in residue COUNT** (W6.A-22) — the port is
ASCII/BMP-faithful by declaration; matching would mean porting UTF-16 indexing through the encoder.
DECLARED, not a gap.

**E-5 · TS-side reference defects are tracked as GitHub issues #67–#70**, pinned by gates so they
cannot regress but NOT fixed: duplicate internal Newick names silently merge clades (#67); codon
`--resume` decodes against the nucleotide alphabet (#68); `--summed-out-msa --checkpoint` writes an
unresumable checkpoint (#69); `-m lg-c10.json --gtr` dies with a raw wasm trap instead of refusing
(#70).

---

## G. The W12 reachability wall, and the capability tail it exposes

**G-0 · ⛔⛔ MEASURED 2026-12-02: the W12 test burn-down has nearly reached its REACHABLE limit, and
what remains is mostly W6.B capability work, not test work.**

⚠ **RE-MEASURED 2026-12-02 after increments 103-110** — the wall is now REACHED, not approaching:

| | 2026-12-02 (first) | after W12-110 |
|---|---|---|
| owed D13 rows, unported | 80 | **49** |
| …of which portable TODAY | 7 | **0** |
| …blocked citing **W6.B** | 31 | **21 (43 %)** |

⇒ **every one of the 7 "portable today" rows has been ported**, and the only rows a `blockers`
field now describes as unblocked are the **seven dynfield suites — which are DECLARED DROPS**
(omitted from the port by owner directive, `[[port-omits-dynfield]]`), i.e. not work at all.  ★ So
the burn-down's next increment is **not a W12 increment**: it is whichever W6.B capability unblocks
the most rows.  ⚠ Four rows claim `rustCounterpart: 'exists'` and are still blocked; three of those
four turned out to be blocked on a MEASUREMENT or to be partially portable (`partition-rate` was
ported as W12-110 once its "measure the bound first" blocker was discharged), so a `blockers` field
is a lead, not a verdict — the same lesson the routing prose taught in increments 14-35.

By size, the 49: **L 19 · M 18 · S 11 · XL 1**.  By counterpart: **partial 23 · absent 22 ·
exists 4**.

The ORIGINAL (2026-12-02, pre-103) breakdown, kept because it is what the ordering argument below
was derived from — of the **80 owed D13 rows** (89 unported minus the 9 declared `D13_DROPS`), only
**7 were portable**:

| blocked on | rows |
|---|---|
| W6.B — a CAPABILITY must be ported first | 31 |
| "other" — on inspection, mostly capability/subject ports too | 28 |
| a SUBJECT port (the function does not exist in Rust) | 8 |
| W5 (the statistical tier) | 3 |
| W10-2 (fixture travel) | 3 |
| **PORTABLE TODAY** | **7** |

⇒ roughly **67 of 80** need a capability or a subject ported before the assertion can even be
written.  ★ That is a PLAN-LEVEL fact: continuing to push on W12 alone will stall, and the next
productive move is the W6.B tail.  ⚠ It does NOT mean W12 is nearly done — the 80 are still owed
under D-B ("Again: all of them") — it means their ORDER is forced.

**G-1 · THIRTEEN rows are blocked on a named, MEASURED, UNPORTED capability.**  Each of these is a
D-C question ("no capability losses"), not merely a missing test, and the census rows carry the
measurement:
  · `proposal-models` — ⚠⚠ **CORRECTED 2026-12-02, by measurement: this is NOT a standalone
    capability loss, and the census row's wording over-states it.**  mtREV/HIVb are indeed absent
    from `models/protein_matrices.rs:144` (it errors by name).  ✔ But they are reachable in TS ONLY
    through `proposalModelRegistry` (`ts/proposal-models.ts:200-201`), whose sole CLI door is
    `--subst-model` — already DEFERRED-BY-NAME natively, with a refusal that names the concrete
    flags to use instead.  ✔ The TS `model-finder` menu is the SAME four as the native's
    (`lg/wag/jtt/dayhoff`, both at `PROTEIN_MENU`), and TS's `-m` is a FILE path only, so the
    native's `-m <name>` is already a SUPERSET.  ⇒ it is a SUB-ITEM of the `--subst-model` deferral,
    not its own W6.B row.  A reader scheduling from the census row would open a protein-matrix port
    when the real blocker is the name→flags resolver.  ⚠ Adding the two PAML tables is nonetheless
    CHEAP (the machinery exists) and would make `-m mtrev` work — an optional native-only widening,
    NOT required by D-C.
  · `raser-persite` — the per-site READOUT subject is unported; the row calls it "a CAPABILITY GAP,
    not just a test gap".
  · `electric-monk-input` — the TREE-LESS `--electric-monk` native ingest is a measured gap
    (`commands/mcmc.rs:404`).
  · `root-binary` — `insertBinaryRoot` is unported, described as "a LIVE native capability" gap.
  · `substmodels-mixfrag-sim` — the MixFrag SIMULATOR does not exist in Rust at all.
  · `replica-mode2` — `--replica × --time-tree` refused by name (`commands/mcmc.rs:2777`).
  · `reattach-marginal-{coords,weight}` — the deferred-pendant BMTR port, refused by name.
  · `linkage` — `--families` is XL and 0 % ported, refused by name.
  · `dp6b-annealed-repair` — both activating surfaces refused by name.
  · `no-silent-reject-guards` — the Rust negative-`t` guard DOES NOT EXIST and must be added.
  · `candidate-scorer-bit-identical` — two unported seams plus one deferred path.
  · `alignnodesprob-envelope-guard` — the chain-level sweep needs an observation point the engine lacks.
  · `trait-ctmc-masco-compose` — the `--trait-kind` custom-annotation INGEST is unported.
⇒ this list IS a derived W6.B work-list, and it is derived from MEASUREMENTS rather than from the
plan's prose.  ⚠⚠ EACH MUST BE RE-MEASURED BEFORE BEING SCHEDULED — a census row's blocker is a READING, not
evidence.  ✔ The very first one checked (`proposal-models`) turned out to be a sub-item of an
already-declared deferral rather than its own capability loss; see its entry above.  This burn-down
has also found 17 of 17 coverage claims over-stated.

---

**E-6 · ✔ MEASURED AND CLOSED (`cf2e0ce8`, 2026-12-02) — the agent's report was RIGHT.**
`--time-tree --clock-sd 0` exited **0** natively and wrote a plausible file from a chain with **ONE
distinct logL over 20 iterations**, where the reference refuses by name.  `lognormal_log_density`
returns `−∞` for σ ≤ 0 ⇒ the clock prior is `−∞` at every state ⇒ every proposal rejects.  Mirrored
as two `die()` sites (term name selected by `--strict-clock`), 2 refusal-register rows, and
`native-cli-clock-validation.test.ts` (5).
⚠ **A REFERENCE DEFECT surfaced and was DECLARED, not mirrored:** with the SD left to its empirical
default a NaN `--clock-mean` contaminates the reference's own sigma formula, so it refuses blaming
`logSd` — the flag the user did not set.  The native names the right flag; the mis-diagnosis is
pinned so a reference fix is a visible test change.
⬜ **The BROADER mandate is still unenforced on both tiers** and stays open as a W6.B question: a
dated run with no tip dates, no node-age calibration AND an uninformative clock prior is
unidentifiable, and neither tier refuses it.  That is a MODELLING decision (what counts as
"informative"), not a port gap — it would narrow both tiers together.

**D-10 · ⬜ `log_split_and_align_prob` has NO inverse-density identity.**
W12-109 ported the SampleMidpoint identity (`sample_midpoint_core` returns the density
`log_sampled_midpoint_path_prob` evaluates) into `engine/align/triad.rs`, which had no test module at
all.  Its SIBLING — `split_and_align` vs `log_split_and_align_prob` — is still unasserted: the
reference tests both, and the regraft family's Hastings ratio adds the forward and subtracts the
reverse, so a disagreement does NOT cancel.
⚠ Why it was not done in the same increment: `split_and_align` needs a full `History` + `SubSpace` +
four nodes, where `sample_midpoint_core` takes a path and three scalars.  That is a fixture-building
job, not a reading job.
→ UNBLOCKED BY: nothing.  Reuse `engine/tests.rs`'s `pair_history()` shape, extended to the
`(l, m, n, x)` four-node arrangement `split_and_align` requires.

## F. Code-quality follow-ups (no measured defect)

**F-1 · Option-spec field types are `&'static str`.**  Real Rust enums for `kind` / `manifestRole` /
`command` would make a typo a compile error — the one thing a JSON blob could never offer.  Named in
`options_spec_table.rs`'s header; deliberately NOT bundled into the authorship flip, which had to be
provably behaviour-neutral (W8-1b).

**F-2 · The 82 TS-referential order comments** still cite `ts/…` line numbers.  The self-standing
spec now exists for them to point at (`numerics/audit_order.rs`); repointing is a bulk edit belonging
with the retirement (W10).

**F-3 · The §A2 reconcile seam has FOUR bespoke arms, not one generic hook** —
`align_branch_move_mixdom`, `cat_realign_fold`, `branch_site_realign_fold`, `ancestral_onhp`.  The
DRY unification is tracked as **#32**.

**F-4 · A `models/` → `engine/` layering edge was introduced by a TEST module** (W12-96): the two
gap-probability reductions in `models/mixfrag.rs` call `engine::log_pair_align_gap_prob`.  Compiles;
arguably they belong in `engine/tests.rs`.

**F-5 · ✔ FIXED 2026-12-02.**  A stale self-refuting header comment in `engine/submodels/cat.rs` claimed the file has no
`#[cfg(test)]` module, inside a `#[cfg(test)]` module.  Pattern 8 in miniature.

**F-6 · `ancestral_onhp` is not reachable from `run_mcmc_native`** — it is settable only through the
raw x5 JSON used by the jest `engine-logsub-parity` suite, which dies with TypeScript.  ⚠ So the §A2
ancestral hook will lose its only driver at retirement unless a `NativeRunConfig` passthrough is
added.

### E-7 — the CAT data-informed profile move cannot find the mode from a cold start (2026-12-04, W5-25)

**MEASURED, not inferred.**  `cat.profileInformed` (term-op 117) proposes `π' ~ Dir(n(π))`, an
INDEPENDENCE sampler centred on the data.  Started from a UNIFORM profile on a 10-column DNA fixture
whose posterior is strongly A/G-skewed:

- the E-step occupancy is CORRECT — `[26.6, 2.2, 23.0, 2.2]`, i.e. it plainly sees the data;
- yet all **150 000** proposals have `logHR ∈ [−17.0, −7.6]`, median **−15.6**, and **ZERO** accept.

The arithmetic is consistent rather than defective: the proposal lands near the mode, so the REVERSE
density `q(π_uniform | π_mode)` is minuscule, and `e^−15.6 × 150 000 ≈ 0.03` expected accepts.

**Why it is not fixed here.**  The move samples correctly once NEAR the mode — W5-25 recovers the
exact lattice posterior to 0.0065 per component after seeding at a plausible profile — so this is a
MIXING property, not a correctness one, and the stationary law is unaffected.  Changing it means
changing the proposal (e.g. tempering the occupancy toward the prior, or mixing in the blind
`profileSlide`), which is a modelling decision rather than a port question.

**What a user would see.**  A CAT chain started from a uniform profile, with `profileInformed` as the
ONLY profile mover, will report ~0 % acceptance on that operator and never move off its seed.  The
shipped CLI pools `profileSlide` alongside it, which is what rescues the cold start in practice —
but nothing asserts that, and a weights file that zeroed `profileSlide` would silently freeze the
profiles.

⚠ The TypeScript suite does not surface this either; it is visible only because the port's gate
asserts a non-vacuity floor on accepted moves.

### E-8 — a TWO-SEQUENCE alignment crashes `mcmc` on BOTH tiers (2026-12-04, found by W5-26) — **GitHub #71**

**MEASURED, identically on both tiers**, with default move weights on a 2-taxon DNA Stockholm:

```
native:  thread 'main' panicked at src/engine/state.rs:2858:
         BranchSliding returned null (kernel/state invariant violation)   [exit 101]
reference: Error: [runMCMC iter 10 move branchSlide]
         BranchSliding returned null (kernel/state invariant violation).  [exit 1]
```

✔ CONTROL: a **3-taxon** input exits 0 on both tiers, as does 4-taxon.  So the degeneracy is
specific to two sequences — where the unrooted tree has a single edge and no topology to sample.

★ **The port is FAITHFUL here** — same message, same move, same condition — so this is a shared
pre-existing limitation, not a port regression.  Recorded because it is nonetheless user-facing: a
two-sequence alignment is a perfectly ordinary input, and both tiers answer it with an INTERNAL
INVARIANT message rather than refusing by name.  Under this repo's own rule — *an exit code cannot
say WHICH guard fired, so pin a refusal on its message* — the right behaviour is a named refusal (or
support), not a panic.

**Why it is not fixed here.**  Deciding between "refuse two sequences by name" and "make branchSlide
total on a single-edge tree" is a behaviour change on BOTH tiers and needs an owner call; and the
refusal wording would have to be mirrored, which is a cross-tier edit rather than a port question.

⚠ It also COST this burn-down an increment: W5-26 (`_stat_slice_branch`) was built on a 2-leaf
fixture, following the TypeScript suite's own framing, and could never run.  In-process the same
fixture HANGS rather than panicking — a single iteration did not complete in ~20 minutes — which is
a second, separate manifestation that is NOT diagnosed here.  ⇒ a 3+-taxon port of that suite needs
a 3-D reference rather than the 2-D helper, so the row stays unported with this note attached.

### E-9 — a ~5e-13 cross-tier residual in the TRACE `logL` readout — ✔ **CLOSED BY RE-MEASUREMENT (2026-12-21)**

**MEASURED by dumping both tiers' thinned `logL` traces for the same chain**, element by element —
the `_stat_m1_fixture_validation` fixture, config and seeds transcribed exactly (4 taxa × 12 gapped
DNA columns, `λ/μ/r = 0.0098/0.01/0.5`, `moveWeights {alignSubtree 4, pruneGraftAlign 1,
pruneGraft 1, treeScale 2, branchSlide 2}`, `thinning 4`, 100 records/chain):

| chain | max abs Δ over 100 records | first record differing by > 1e-9 |
|---|---|---|
| converged × seeds 1 / 2 / 3 | 4.97e-13 / 4.97e-13 / 4.90e-13 | none |
| frozen 0.05× / 0.2× / 8× | 3.84e-13 / 4.26e-13 / 5.12e-13 | none |
| transient ×10, seed 22 | 1.25e+01 | **record 5** (agrees to 4.7e-13 for records 0-4) |

★ **Six of seven chains are the SAME chain** — 400 iterations, every mover in the set, no
divergence at any record — so the trajectory is reproduced and the residual is in the reported
`logL`, not in the sampler. The `engine-logsub-parity` backstop pins `logHR` for exactly these
movers at `0.00e+0`, so whatever this is, it is downstream of the accept arithmetic the backstop
covers.

⚠ **The seventh separates by an accept flip**, after five records of 4.7e-13 agreement — the
amplification this repo's own canary rule describes ([[machine-precision-residual-is-a-canary]]).

⛔ **The obvious cause was REFUTED, by measurement rather than argument.** The ×10 start is the
regime of the known TS length-cap defect ([[ts-length-cap-carried-likelihood-defect]]), but the cap
does not bind: a Rust run with `max_internal_seq_len_ratio = 1e9` is **bitwise identical** to one at
`2.0` on all seven chains. So this is not that defect, and it is not diagnosed.

**Why it is not fixed here.** W5-39's subject is the trace DIAGNOSTICS, and its gate passes the
reference's own thresholds unchanged. Localising a few-ULP difference between `trace.logLikelihood`
(TS) and `log_likelihood_thinned` (Rust) means bisecting the readout's assembly order against the
reference's, which is its own increment — and the right instrument already exists in the repo (a
per-iteration `--trace --thinning 1` cross-tier compare), so this row is a work item, not a mystery.
⇒ it should be closed BEFORE the TypeScript is attic'd (D-M), because the comparison needs both
tiers present.

✔✔ **CLOSED 2026-12-21 — RE-MEASURED AND GONE, on all seven chains.**  The reference's fixture,
config, movers and seeds, driven through BOTH CLIs at `--thinning 4` for 400 iterations: **every one
of the seven traces is BYTE-IDENTICAL, as is every `-o`** — including the ×10 seed-22 transient that
this row recorded separating by **12.5 nats at record 5**.  The native writes f64 with Rust's `{}`
(shortest round-trip, 17 significant digits) and the reference's rows match character for character,
so this is bit equality rather than a rounding of it.

⚠⚠ **THE BLINDNESS THAT NEARLY MADE IT A FALSE CLOSURE, recorded because it is reusable.**  The
first comparison parsed the TSV into floats and reported `|Δ| = 0.0` for every record — but a ~5e-13
difference on a value of ≈44 sits at the 13th decimal, and I had not checked how many digits the
writers emit.  **A parse-and-subtract over a truncated rendering reports an agreement it never
measured.**  ⇒ the comparison is now over BYTES, which cannot be blind that way.

★ **CONVERTED INTO A GATE**, so it cannot come back silently:
`ts/__tests__/native-cli-trace-logl-cross-tier.test.ts` (9 tests) runs all seven chains, compares the
whole trace and output as bytes, and carries three non-vacuity legs — the logL column must MOVE
(>20 distinct of 100), the writers must emit ≥15 significant digits (or a byte comparison is weaker
than it looks), and two CONTROLS: a cross-seed pair must DIFFER, and the ×10 transient must score
>10 nats below the 1× start so it is exercising the regime the row was about.
✔ **PROVEN TO BITE AT THE ROW'S OWN MAGNITUDE**: adding `5e-13` to `log_likelihood_thinned[i]` in the
native trace writer turns the cell RED; the source was restored byte-exact afterwards.
★ What this gate covers that `engine-logsub-parity` structurally cannot: that backstop pins `logHR`,
a **DIFFERENCE**, while the trace carries the carried **ABSOLUTE** `cur_ll` — two tiers can agree on
every `logHR` and still drift if one accumulates a delta where the other re-assigns.

⛔ **WHICH FIX CLOSED IT IS NOT ESTABLISHED, and is recorded as a candidate rather than a finding.**
The most likely is the 2026-12-17 §X1/§X2 repair (**I-4**): its `wHome` defect turned a `+inf` home
weight into weight ZERO inside a membership guard that — by that landmark's own words — *"fires on a
FINITE BAND with no minimal envelope at all"*, and this chain's movers are exactly `alignSubtree` +
`pruneGraftAlign`.  That would produce a small density residual plus an occasional accept flip, which
is the shape this row measured.  Bisecting it needs builds of the intervening commits and was not
done.  ★ The reusable lesson is about the REGISTER rather than the defect: this file is
hand-maintained, a row is *true when written*, and E-9 had been **stale for four days** — closed by
somebody else's increment, with nobody re-measuring.  Re-measure before acting on a row.

## H. The 2026-12-06 port-faithfulness audit — fixtures, thresholds, and dropped coverage

⛔ **The whole of section H exists because of ONE question from the owner**: *"Have you been
inventing fixtures and thresholds throughout? That is decidedly NOT in the spirit of porting the
tests."* The answer, measured across all 58 ported statistical cells and a 12-row sample of the
unit ports, is **yes, substantially** — and the rows below are what remains owed after the first
three remediation commits.

### H-0 — what was measured

| | count |
|---|---|
| Fixture transcribed from the reference | 5 |
| Fixture adapted (some parameters kept) | 27 |
| Fixture authored independently | 26 |
| Threshold inherited | 5 |
| Threshold derived (baseline + perturbation, or a noise floor) | 23 |
| Threshold chosen | 29 |
| Threshold not applicable (an exact identity) | 1 |

These are now CHECKED LITERALS in `STAT_STATED_COUNTS`, re-derived by the census, and each ported
row carries `fixture` / `threshold` / `provenanceWhy`. **`inherited` on an `authored` fixture is
refused by name** — that combination is the defect, and filling the register caught six more
instances of it on the first run.

⚠ Read the table as a burn-down, not a scoreboard. `authored` is legitimate where the reference's
fixture cannot exercise the Rust path (several are, and say so in their reason); `chosen` is
legitimate where the reference asserts nothing. What the audit found is that the estate was doing
both BY DEFAULT and recording neither.

### H-1 — bounds measured LOOSER than the reference's — ✔ **ALL SEVEN CLOSED (2026-12-06)**

Each now has a measured clean baseline AND a measured **chain-only** perturbation (the oracle left
untouched), with the bound set between them and both numbers recorded at the site.

| cell | baseline | break | old → new |
|---|---|---|---|
| `_stat_goldman_yang_omega_db` | 0.0225·sd | 0.562·sd | (0.15, 0.20) → **(0.10, 0.12)** |
| `_stat_raser_nu_db` | 0.00086·sd | 0.600·sd | (0.15, 0.20) → **(0.10, 0.12)** |
| `_stat_db_partition_rate` | 0.0013·sd | 0.182·sd | (0.15, 0.25) → **(0.08, 0.12)** |
| `_stat_db_partition_unlinked` | 0.0294·sd | 0.308·sd | (0.15, 0.25) → **(0.10, 0.12)** |
| `_stat_goldman_yang_branch_omega_db` | 0.103–0.111·sd (2 seeds) | 1.511·sd | **KEPT (0.18, 0.30)** |
| `_stat_db_mutsel`, `_stat_db_mutsel_codon` | 0.0128/0.0115·sd | **0.102·sd** | (0.15, 0.25) → **(0.08, 0.12)** |
| `_stat_mixdom_joint_db` | 0.0191 TV | 0.2689 TV | 0.05 KEPT, now derived |

**Three findings the measurements produced that reading could not:**

1. ⛔ **MutSel was genuinely unfalsifiable, not merely undeclared.** Biasing the additive fitness
   proposal by `0.05σ` — which breaks the symmetry that makes the slide's `logHR = 0` correct —
   moves the means only to `0.102·sd`, **below the old 0.15 bound**. The cell could not fail against
   a real defect class. It now can.
2. ⛔ **branch-ω's loose bound was VINDICATED.** Its background class sits at `0.103–0.111·sd` where
   the ω and ν cells sit at 0.02 and 0.0009, so tightening to the reference's 0.12 would put the
   bound BELOW a measured clean baseline and make the cell flaky. ⚠ The thin ~1.7× margin is a
   fixture/chain-length property — the background ω is weakly identified at 40 000 iterations — so
   closing it needs a longer chain, not a smaller number. *"Restore the reference's number" is not a
   rule either.*
3. ⚠ **partition-rate's window is narrow** (break only ~6× the baseline spread, against ~25× for ω
   and ν), and the reference's own 0.18 spread would NOT fail the perturbation — so its bound is set
   inside the measured window rather than restored.

⬜ Two CHOSEN correlation tolerances remain, both declared non-assertions at their sites with the
measurement showing they have no power on their fixtures: branch-ω's `|Δcorr| < 0.15` and MutSel's
`0.12`. They guard against a spurious coupling, not a real one.

### H-2 — coverage dropped from a ported suite — ✔ **ALL FOUR FIXED (2026-12-06)**

⚠ The heading read *"3 OWED, 1 FIXED"* until 2026-12-21, while every bullet below it already read
✔ FIXED — the third stale count found in this register in one session (after D-9's 54-vs-127 and
E-9's four-day-old residual).  One block remains unported and is named at the end of the row.

- ✔ **FIXED** `_stat_bdsky_db` — ran L=1 where the reference runs L=2, so the per-interval `R_e`
  vector was never exercised. Restored, with the bound re-derived.
- ✔ **FIXED** `_stat_db_partition_unlinked` **Part 2** — had not been ported, on a stated reason
  that was measurably wrong: *"on a binary alphabet it is a no-op"* describes the PORT's Part 1
  fixture, while the reference's Part 2 is explicitly DNA (`// Part 2 — DNA exchSlide + freqSlide
  recovery`) with six exchangeabilities per category. Ported 2026-12-06 with the reference's own
  fixture TRANSCRIBED, and stronger than it: the reference drives the two operators in a hand-written
  MH loop, the port runs the production chain so a defect in the arm-83/84 dispatch is visible.
  MEASURED 0.6282 vs 0.2664 against a uniform 0.3333, inverting to 0.2462/0.6398 under a swapped
  category mapping. ⚠ Part 1's looser CHOSEN tolerance is unaffected and remains owed under H-1.
- ✔ **FIXED** `_stat_growth_coalescent_db` — ran **2 of the reference's 4 cases**, under a comment
  claiming the opposite (*"the pair of growth cells covers both tip regimes, which is what the
  TypeScript suite does"*; the reference crosses both models with both regimes). Both cells now loop
  over both regimes, with a non-vacuity assertion that the `dated` flag really moves the tip ages.
  All four pass: exp 14.4 % / 12.9 % importance ESS, logistic 18.0 % / 21.4 %.
- ✔ **FIXED** **W12 `substmodels-cmixture-ops`** — the reference suite is about the three
  block-Gibbs OPERATORS; the Rust row asserted likelihood reductions and the prior instead, and
  `grep` found the operators only in production code. Ported 2026-12-06: the documented 1/1/0 default
  weights (read out of the clap definitions, so a changed default is a red test), the SLOT-ISOLATION
  contract, and the per-slot simplex/positivity invariants.
  ★ **It required adding a `cmixture.*` trace channel, and the gap is the point**: the C-mixture was
  the ONLY sampled-parameter owner with no per-sample channel, which is precisely why these
  contracts had no test — the property is not expressible without reading the slots per sample.
  ⚠ Slot isolation is a CORRECTNESS property, not tidiness: the three arms share one resident, so an
  arm writing through to a neighbouring slot couples two conditionals and the sweep is no longer
  Gibbs over the factorisation its detailed-balance argument assumes. Proven to bite — a 1e-7
  cross-slot write from `mixWeightGibbs` fails it by name.
  ⬜ The one block still not ported is the `BlockyRateMatrix`-required THROW, which has no Rust
  analogue (the wire carries per-class vectors, so the precondition is unrepresentable).

### H-3 — assertions weakened in the unit ports — ✔ **ALL FOUR FIXED (2026-12-06)**

- ✔ **`mcmc.test.ts` midpoint** — the reference pins an absolute closed-form
  `expectedSampleMidpointLogProb`; the port had replaced it with a sampler-vs-scorer
  self-consistency identity, leaving the midpoint family with **no external reference at all** (that
  identity is the DB firewall and worth keeping, but two consistently wrong densities satisfy it
  perfectly). RESTORED as `the_midpoint_density_matches_the_two_path_closed_form`, with the
  reference's own `S M D M M E` path and its `mockTKF92Params` rates.
  ⚠ **The rates are load-bearing and that is the audit's lesson twice over:** the closed form ignores
  detours through the eliminated null state, so it is exact only when those are negligible.
  ✔ MEASURED — at the port's own rates (λ 0.2, μ 0.22, r 0.4) the residual is **1.4e-3**, 280× the
  reference's 5-digit bar; at the reference's (λ 0.01, μ 0.011, r 0.5) it is ~1e-9. Proven to bite:
  a 0.05 % error in the production density fails it at 9.2e-6.
- ✔ **`carried-clv-external-hprime`** — floor restored to the reference's `n_finite > 20`.
- ✔ **The two tolerance re-baselines, and both were WEAKER THAN NECESSARY, not just weaker than the
  reference.** ✔ MEASURED: the `bdsir` I0=0 reduction and the `felsenstein` mixture identity both
  have residual **exactly 0.000e0**, so the loosened `5e-9` / `1e-9` were hiding nothing at all.
  Both now assert **bitwise equality** — strictly stronger than the reference's `≈5e-10` / `≈5e-11`.
  The bdsir case is exact BY CONSTRUCTION (`I ≡ 0` ⇒ `S ≡ N` bit-exactly ⇒ `S/N` is exactly 1.0 ⇒
  λ is bit-identical to the constant arm), so a non-zero residual there is a real signal.
  ⚠ Two IUPAC expansion assertions in the same file were tightened to bitwise alongside them (also
  measured exactly 0); they were not audit items, and are recorded as a free strengthening.

⚠ The unit-port sample was otherwise healthy — 6 of 12 assertions STRENGTHENED, and three scope
reductions were properly declared with a measurement showing the dropped code is dead or the
condition unreachable. The problem is concentrated in the statistical tier.


### H-4 — ✔ the one OWNER-DECISION row, CLOSED (2026-12-07)

`--max-branch-length <finite>` was the W6.B row that could not be sized because it was not an
engineering question: the reference MIS-CARRIED its likelihood across a length-cap reversion and the
native was the correct tier, so a faithful port would have reproduced a reference bug.

✔ **Owner decision: fix and re-baseline.**  `ts/mcmc-runner.ts` now snapshots `{LL, prior}` before the
move and RESTORES them on ANY post-acceptance reversion — the `isValidHistory` hook included, which was
a SECOND path flipping the same flag for the same reason and which no prior write-up had named.

MEASURED: byte-neutral on 8 of 8 configs where no cap binds (each reporting `Length-cap rejections:
none`); 400/400 and 316/400 trace rows re-baselined where it does; native == TS byte-for-byte at caps
0.3 / 1.5 / 999 with 294 / 66 reversions.  The refusal is lifted, its register row deleted, and
`UNSIZED_PORT_ROWS` is down to its last member (the extended-residue guard whose trigger could not be
made to fire).

⇒ **port rows 42 → 41; UNSIZED 2 → 1.**


### H-5 — the W6.B "7 S rows" batch: THREE ported, FOUR re-sized (2026-12-07)

The S-sized front-door rows were taken as a batch.  **Three are PORTED**; **four were measured not to
be S**, and the four re-sizings are the useful part of this entry — in every case the row's own sizing
prescribed an implementation that is either forbidden or measurably wrong.

**PORTED** (gate `ts/__tests__/native-cli-front-door-flags.test.ts`, 21 cells):

- **`--max-seconds`.** ⛔ The row said "one clock read per iteration in the runner loop".  That is
  precisely what the KERNEL-CLOCK FIREWALL forbids (`ts/run-controls.ts`,
  `kernel-firewall-guard.test.ts`): a clock inside the chain is a hidden host-dependent input, so a
  budget-limited run would stop at a different iteration on a different machine.  Wired at the
  BOUNDARY instead — the `[[bin]]` owns the `Instant`, `run_mcmc_native_with_stop` takes a predicate —
  which is exactly how `run-analysis.ts` converts the budget into `shouldStop`.  ⚠ A
  `max_wall_clock_seconds` field on `NativeRunConfig` would have been the obvious port and is the one
  shape that must not be taken: the config crosses the wasm boundary, so a clock read behind it would
  run in the browser tier too.
- **`--ledger-tier`.** ✔ MEASURED: EXACTLY ONE consumer in the reference — a stderr note under
  `--gpu`.  So the whole of the port is "accept the two-member enum, warn where the reference warns".
- **`--trait-kind`.** ★ Its refusal claimed a MEASURED gap (reference 0 / native 1).  **Re-measured, the
  flag is INERT ON BOTH TIERS** for the configuration the row names, and the two tiers are
  byte-identical with it and without it.  The one place the kind is semantically load-bearing — the
  MASCO collision rule — was already keyed on it natively.  ⇒ a narrowing with no measured content.

**RE-SIZED, with the measurement that moved each:**

| Row | S → | What the sizing got wrong |
|---|---|---|
| `--subst-model` (fixed-matrix branch) | **M** | The family branch IS S and is shipped.  The FIXED branch is not `-m` with the name: the reference calls `buildModellessParams(alphabetSpec, substModel)`, keeping modelless indel defaults, and ✔ shadowing `-m` gives native ≠ TS on **wag, jc69 AND jtt**.  The gap is a by-name selector in `model.rs build_modelless_params` (+ empirical π for k80/hky85/f81) |
| `--diagnostics-json` | **M**, engine | The sizing said `trace_diag.rs` already has every estimator.  ✔ The JSON contains NONE of them — it is a per-move **profile** whose eleven fields include per-move WALL-CLOCK and per-move RF JUMP.  Needs two new `MoveChainOut` channels — ⚠ the engine measures **no wall clock at all** today (`wall_clock_ms` is a vector of ZEROS, reproducing the reference's own `.map(()=>0)`), and the RF half cannot be recovered post hoc because only thinned histories are kept |
| `--manifest` | **M** | The sizing said `manifest_builder.rs` already emits this.  ✔ `mcmc --manifest` does not call `buildRunManifest` at all — it is `writeManifest` over the raw coerced opts bag, whose keys are the camelCase option-spec keys where `Cmd`'s are clap field names |
| `--nn-log-trajectories` | **M**, engine | "A pure sink" — for data the engine does not produce.  Each row is a regraft's attachment-selection trajectory (`MoveOutcome.reattachTrace`), so it needs an observability channel out of `engine/topology/` |

⚠ **The reusable point, which is the same one H-1/H-2 made about thresholds:** a size written from a
*reading* of the reference is a guess.  Three of these four sizings named a native component that was
"already there", and in all three cases the reference does not use the component the sizing assumed.
⇒ **size a port row by opening the reference's actual producer**, not by matching names.

⬜ **OWED:** the four re-sized rows, each now carrying its own evidence in `rust-endgame.md` §W6.B.


### H-6 — W5-40: when no FIXED bound can separate correct from broken (2026-12-07)

`_stat_alignsubtree_bias_quick_chain` is the first ported cell whose bound is **estimated per run**
rather than written down, and the reason is a measurement worth reusing.

Its fixture has `π(S3)/π(S1) ≈ 1569`, so the low-π member is visited ~1 time in 1570 and `n₁` stays
around 150 however long the chain runs. ✔ MEASURED at 2 M iterations:

```text
  baseline, 5 seeds   err = −0.0145  0.2998  0.1826  −0.1947  0.0356     (sd 0.196)
  accept × 1.08       err =  0.2607  0.7391  0.7873                      (mean 0.596)
```

⛔ **The two sets overlap**, so there is no single-seed threshold that passes every correct chain and
fails every tempered one. A `chosen` bound here would have had to sit near 0.65 to avoid flakiness —
above the defect it was meant to catch — i.e. it would have been unfalsifiable for the subtler case
while looking like a real number. That is the H-1 failure mode arriving from the other direction.

⇒ the cell pools three chains and takes its interval from the **lugsail batch-means SE of the
statistic's own delta-method influence function**. Two things only the measurement shows:

- The estimator is **calibrated**: `se = 0.1152` against the `0.196/√3 = 0.113` implied by the
  independently measured five-seed spread.
- Under the perturbation the SE **rose on its own**, `0.1152 → 0.1391`, because the perturbation
  starves `n₁`. A fixed bound tuned on the clean run would not have widened — it would have been
  tighter than the data deserved on exactly the run where that mattered.

★ **The reusable rule:** before writing a threshold, measure the baseline spread AND the broken value.
If they overlap, the answer is not a different number — it is a different estimator (pool chains, or
measure the uncertainty from the data). ⚠ And state the resulting power: this cell catches the 5×
over-visit it exists for at ~8σ and the 1.08 temper at 1.36×, and will not see anything gentler.

⬜ **OWED:** nothing from this row. Recorded because the next `ASSERT_NOTHING_TODAY` port will face the
same question, and "pick a number that passes" is the cheap answer.


### H-7 — W5-41: flux balance is invariant to the `w_z` path-lift terms, BY CONSTRUCTION (2026-12-07)

A second instance of the W5-33 lemma, found by perturbing rather than reading — and this time the
non-bite is the CORRECT answer rather than a blind spot to close.

`_stat_db_pga_mtm_wz`'s register row said its FLUX half was "already DISCHARGED … STRICTLY STRONGER"
by two production flux cells. ✔ MEASURED, that is true for BALANCE and false for the LIFT. Two source
perturbations of the path-lift terms, each run against both fixtures:

```text
  dest_lift_sum dropped   adjacent-ins/del maxDev 0.0870   flux fixture 0.1212   (bound 0.5)
  dest/src lift SWAPPED   adjacent-ins/del maxDev 0.0910   flux fixture 0.1119
```

Neither cell notices, on either fixture — including the one built specifically to stress these terms.

★ **The reason is the reference suite's own thesis.** `Σ_φ P(φ_b|a_b) = 1` per branch, so
`π_aug = π·∏_b P(φ_b|a_b)` has the same H-marginal as `π`. Moving the lift terms swaps one valid
augmentation for another, and the lumped-H flux is invariant to that. The suite was written to answer
exactly this ("two different valid augmentations legitimately give different acceptance ratios; `≠ PGA`
is not `violates DB`"); the perturbation re-derives it operationally.

⇒ **no flux cell can discharge the lift terms.** The instrument that would see a mis-specified
augmentation is the OCCUPANCY kind (`visit_ratio_tests`), which compares visit frequencies to `π`.

⬜ **OWED (small, and named):** an occupancy cell over the adjacent-ins/del fixture would close the
remaining question — whether `w_z`'s augmentation is implemented with the right sign/pairing, as
opposed to merely being *an* augmentation. Not built here: the two shipped cells establish that the
term is exercised (7.112 % ambiguity vs the flux fixture's 0.638 %) and that the reference's adjacency
counter means what its comment says (0 disagreements over 400 000 pairs), which is what the row owed.

★ **The reusable rule, restated:** when a perturbation does not bite, the first question is not "is my
gate too loose" but "is the quantity I perturbed even visible to this statistic". A term that enters
the acceptance ratio as a state-function difference, or as an augmentation that marginalises away, is
invisible to local balance no matter how tight the bound.

---

### H-8 — W5-43: `nodeHeightSlide` would slide a sampled ancestor's FIXED sampling age (2026-12-08)

A SHARED reference property, measured while porting `_stat_db_fbd_sa` and recorded rather than fixed.

`non_root_internal_nodes` (`rust/src/engine/timetree/densities.rs:2055`) builds the `nodeHeightSlide`
candidate set as *every non-root node of degree > 1*. A **sampled ancestor** is, by construction, a
degree-2 observed-internal node — so in SA mode it IS a candidate, and sliding it moves an age that is
fixed sampling-date DATA.

✔ Its reference twin `nonRootInternalNodes` (`ts/timetree/moves.ts:55`) is **identical**, filtering on
`degree > 1` with no SA exclusion. ⇒ this is a FAITHFUL port of a shared reference property, not a
native divergence, and `D-C` is not engaged.

**Why it is not live:** the SA toggle is refused on both tiers (`--weight-fbd-sa > 0` → the native
`commands/mcmc.rs:283`; the reference's `fbdSampledAncestorUnsupportedReason`), so no CLI run can
produce a sampled ancestor for `nodeHeightSlide` to reach. The reference suite's own cells sidestep it
by hand-rolling a `resampleTp` that no-ops in SA mode.

⬜ **OWED, and it belongs WITH the refusal, not before it:** whoever lifts the FBD-SA refusal must
exclude `m2.sampled_ancestors` from the `nodeHeightSlide` candidate set — in BOTH tiers, in one change,
or the two will disagree on which node a given rng draw picks. ⛔ Doing it NOW would be a unilateral
rng-stream divergence from the reference for zero reachable benefit.

**What W5-43 did instead:** the ported cells run `w_node_height: 0` and let the toggle's own `sa→leaf`
`t_p ~ U(t_f, t_g)` draw mix the free coordinate — which is exactly the reference's resample, so no
mixing is lost. Recorded in the cell's module doc so the next reader does not re-measure it.

---

### H-9 — W5-44: the empirical forward/reverse Q-ratio needs a PROPOSAL-level readout (2026-12-08)

`_stat_kernel_q_density`'s **Measurement 1** — the reference's own headline measurement — compares the
kernel's claimed `log Q(h|h') − log Q(h'|h)` for `alignSubtree` against the EMPIRICAL ratio, obtained by
bucketing N proposals off a fixed `h` and then N off the modal `h'`. ✔ MEASURED: the Rust engine cannot
express it today, for two independent reasons.

1. **The chain records only the ACCEPTED trajectory.** `run.rs` pushes `state_key_trace` under
   `if accepted`, and `EngineState::step` returns `(move_type, log_hr, accepted)` — not the proposed
   history. So a rejected proposal leaves no record of WHAT was proposed, and the empirical `Q` (a
   property of the proposal, not of the accepted transition) cannot be formed.
2. **Calling `align_subtree_move` directly is not a way round it.** It takes a `MoveCtx` whose 18
   fields (`PeelSpaces`, `SubModel`, `GtrPriorArgs`, `IndelFactor`, `CapCfg`, …) are assembled inside
   `run_move`; a hand-built one in a test would be a second copy of that assembly, i.e. exactly the
   drift class this repo keeps finding.

✔✔ **CLOSED 2026-12-10 by W5-57** — the channel exists, and it shipped in the shape this row
specified: `MoveChainOut::proposal_rows`, filled per proposal regardless of acceptance with
`(src key, tgt key, log π(src), log π(tgt), accepted, move_type)`, behind
`NativeRunConfig::record_proposals`. Written at `align_subtree_move`'s accept test — the one point
where BOTH endpoints and both their log-targets still exist — as a thread-local, the `LENGTH_CAP_REJ`
shape, with a DECLARED arm census (`proposal_rows_move_types`, pinned by
`the_proposal_recorder_census_is_declared`) exactly as this row asked, so an empty pair table can
never mean "that arm is not wired".

★ It carries MORE than this row sized: the proposed state's FULL key (not the lumped one — a visit
count compared to a DENSITY needs the fine key, the W5-33 rule) and a first-seen history SNAPSHOT per
distinct state, bounded by the 355 distinct states rather than the 200 000 proposals.

⛔ Trajectory-neutral BY CONSTRUCTION — the call sits after `accepted` is bound, reads only values
that already exist, returns `()` and consumes no rng — and MEASURED as well: 14 configs byte-identical
pre-vs-post, including an alignSubtree-ONLY 400-iteration chain (400 proposals, 55 accepts) identical
on every layer. The wasm rebuild + provenance regeneration rode in the same commit, as this row
required.

⬜ **WHAT IS STILL OWED: W5-44's Measurement 1 itself.** The channel unblocks it; the cell has not been
written. `logQratio = log_hr − (ll' − ll)` is now formable per proposal, which is the arithmetic M1
needs. ⚠ The recorder is wired into ONE arm (alignSubtree) — which is the arm M1 drives — so M1 needs
no further engine work; a consumer wanting a different mover must add that arm AND its census entry.

**What IS already covered, said rather than implied:** W5-33's occupancy cell drives
`align_subtree_move` against `π`, and the flux-balance family covers local balance. M1's unique content
is the PROPOSAL-level symmetry — neither of those sees it, and neither does the M2a goodness-of-fit
shipped in W5-44.

### H-10 — `split_and_align` reads an ABSENT branch as length 0, and the rewind can ask for one (2026-12-15)

**What was measured.**  A `--minimal-realign-envelope` A/B hung at iteration 23758.  The exit
condition of `triad_restore_null_state` is drawing the DIRECT step; with `pk0 = NaN` that draw can
never be taken (`rng() < NaN` is FALSE in IEEE-754), so the loop ran ~1.86 million trips with an
O(n²) `insert(0, …)` on top.  ✔ The NaN comes from a NEGATIVE branch length — the triad matrix is
FINITE at every length to 1e34, while ANY `t < 0` (even −1e-12) makes 41 of its 169 entries NaN.

**The producer.**  `sample_midpoint_core` takes `t_mn = t_ln − t_lm`, and `split_and_align` reads

```rust
None => *h_ln.branch_length.get(&make_branch_key(l, n)).unwrap_or(&0.0),
```

so an **ABSENT** `(l,n)` branch is read as length **0**, giving `t_mn = −t_lm`.  ✔ That is exactly
what was measured: `|t_mn|` and `t_lm` are the same f64 to the bit (`3fe41bf85abbd844`) — a float
cancellation reaches `−t_lm` only by coincidence, a missing-key default by construction.  The gdb
frame is `split_and_align(l=9, m=15, n=12, …)` and the snapshot carries **no (9,12) branch**.

**⚠ What is NOT established.**  WHY `align_subtree_rewind_splits` asks to split a branch that is
not in the history.  That is the real defect; the `unwrap_or(&0.0)` only converts it into a silent
`t_mn < 0`.  The branch-presence claim is INFERRED from the bit-equality above and from the
snapshot's branch list — it has **not** been confirmed by instrumentation.

**What was FIXED, and what was not.**  `compute_tkf_indel_logs` now asserts `t >= 0` at the single
`(λ, μ, t)` entry point, so the failure names the offending length instead of surfacing as a NaN
three frames later (✔ iteration 23758 now exits 101 in 0 s).  A backstop guard on the non-finite
`pk0` remains in the restore loop.  The `unwrap_or(&0.0)` is **left in place**: the `use_edge_peel`
guard immediately below it explicitly contemplates a degenerate frame (`edge absent / t_ln = 0`),
so changing the default is a design question about the rewind, not a local repair.

**Enabling condition.**  `--bl-prior-rate` defaults to 0, which the spec calls *improper-uniform*;
✔ lengths ran 1.3e6 → 3.3e22 → 6.3e32 with `logL` flat.  Whether a branch-length prior should be
the CLI default is an open owner decision, tracked separately.

## I-1 — `marginal-likelihood` reported a different log p(D) — ✔ CLOSED 2026-12-16

★ **CLOSED.  The cause was ONE line: `commands/marginal_likelihood.rs` called
`suppress_degree2_nodes` on the parsed history and the reference's arm does not.**  Suppressing a
degree-2 root DELETES an internal node and a branch, so the native was reporting the evidence for a
DIFFERENT MODEL than the user supplied.  ✔ After removing it the two tiers are **BIT-IDENTICAL** —
`logMarginalLikelihood` and every `logIncrement` to the bit at seeds 42 / 7 / 11, not merely within
Monte-Carlo error.

`protein-clean4.stk`, `-m lg.json`, K=4 × 150 iters (the config the fix was measured in; the row's
original 6×400 pair was −40.97/−39.66 native against −87.24/−88.44 reference):

| | seed 42 | seed 7 | seed 11 |
|---|---|---|---|
| before — native | −39.667291598 | (not re-measured) | (not re-measured) |
| before — reference | −90.488363894 | −89.414583964 | −87.735589439 |
| **after — both tiers** | **−90.488363894** | **−89.414583964** | **−87.735589439** |

⇒ the reference did not move (it was right throughout); the native moved ONTO it, to the bit.

**★ HOW IT WAS SETTLED, and the part worth keeping.**  By making the REFERENCE reproduce BOTH
numbers rather than by reading either tier: the same TypeScript `runMCMC`, same seed, same β=1, on
`protein-clean4.stk` gives mean untempered logL **−87.47 on the tree AS PARSED** and **−39.99 with
the root suppressed** — the whole 47 nats, from one call.

**⚠⚠ TWO MEASUREMENTS THAT LOOK LIKE REFUTATIONS AND ARE NOT.**  The defect is invisible to both of
the obvious probes, which is why it survived two rounds of repair:
- **the INITIAL STATE cannot see it** — ✔ as-parsed −169.735825 vs suppressed −169.735824, a 1e-6
  difference (TKF92 is not Chapman-Kolmogorov, so merging a degree-2 node is *near*- but not exactly
  neutral).  The difference lives in the chain's EQUILIBRIUM, not in the state it starts from;
- **the movers-off control cannot see it** — ✔ with `--weight-align/-spr/-spra 0` the two tiers were
  **0.23 nats** apart, ordinary chain noise, because a frozen alignment makes the extra node's factor
  nearly constant.  A cell written that way is GREEN against the defect.

**⛔ THE COMMENT WAS A PATTERN-8 CLAIM ABOUT THE OTHER TIER.**  It read *"suppress degree-2 nodes
exactly as TS … matching `assembleInitialHistory` so the stepping-stone chains start from the TS
initial history"*.  `assembleInitialHistory` is the **`mcmc`** ingest path; `marginal-likelihood`
calls `parseStockholmLenient` and suppresses nothing.  The claim was true of a *different
subcommand*, and nothing checked it.

**⇒ THE REGRESSION THAT WAS MISSING, now built:**
`ts/__tests__/native-cli-marginal-likelihood-cross-tier.test.ts` (6 cells) — the first anywhere that
compares the two tiers' **log p(D)**, at three seeds, asserting bit-identity, plus TWO checked
preconditions: that the movers DOMINATE the configuration it agrees under (movers ON is 78.9 nats
above movers OFF, because a movers-off cell is green against this defect) and that the FIXTURE has a
degree-2 root at all (on a tree without one the suppression is the identity and every cell above
would pass with the defect present).  Every prior gate on this subcommand pinned FLAGS and
DEFAULTS — never the number.

**⛔ A SECOND DEFECT IN THE SAME SUBCOMMAND, fixed with it: `--json` was parsed and IGNORED.**  The
native printed JSON unconditionally, so a command line copied from the reference WITHOUT the flag got
the PRIMARY output in the wrong format at exit 0.  ✔ Fixed; the plain form is now byte-equal to the
reference's `log p(D) = x ± y (bootstrap SE, N replicates)` line, gated with a non-vacuity leg that
requires the flag to CHANGE the output.

**★ AND THE `--json` OBJECT WAS FOUR KEYS AGAINST THE REFERENCE'S THIRTEEN** — a script reading `K`,
`seed`, `priorRate` or `perRungAcceptanceTotals` got `undefined` with no error anywhere.  ✔ All
thirteen now emitted in the reference's own order, and the cell that pins them yields the sharpest
cross-tier claim in the file: the per-rung chains are bit-identical, so the two tiers' **per-rung
accepted/proposed counts match EXACTLY**.  ⚠ `elapsedSec` is a wall clock on BOTH tiers — checked
for presence and finiteness, never equality.  ⚠ ONE residual remains declared: the `{:.4}`
half-to-EVEN vs `toFixed` half-AWAY tie convention (the 30-site class).

**⛔⛔ TWO GATES WERE ALREADY RED before this increment, left by the three commits that wired the
flags; neither was re-run.**  ✔ MEASURED on the pre-fix binary: `native-cli-parity`'s
`N-marginal-likelihood` two-hop cell failed at −34.08 vs −113.65 (79.6 nats — the move-weight
defaults changed the native's chain while its wasm reference leg still drove `w_tree_scale: 1,
w_branch_slide: 1`), and `refusal-register` failed with 5 undispositioned refusals + 1 stale row.
Both repaired here.  ★ And the parity cell's wasm leg called `engine_suppress_degree2_nodes` ITSELF —
which is exactly why a two-hop gate was green through this whole divergence: its reference leg had
been matched to the defect.

**✔ PROVEN TO BITE.**  Re-adding the single `suppress_degree2_nodes` line turns all three seed cells
RED naming the divergence (`inc[0]` expected −0.8849715384708841, received −0.38863503115141285) and
the `--json` cell red, while the movers-dominance cell correctly stays GREEN — it is a reference-only
PRECONDITION check, not the discriminator.

**⚠ Three things measured on the way, recorded rather than folded in:**
- `--iters-per-rung` defaulted to **1000** against the spec's **500** (fixed; a third member of the
  wrong-default class this subcommand has produced, after `--weight-scale` and `--weight-branch`).
  Found by diffing the two tiers' `--help` default tables, not by reading either.
- the bootstrap **`logSE`** still differs in its last ~2 digits (seed 42: native
  `0.14027957017768794` vs reference `…697`, ~7e-16 relative) while the ESTIMATE is bit-identical.
  ⛔⛔ **THE ATTRIBUTION THIS ROW FIRST CARRIED — "a float-order residual inside the bootstrap's
  resample reduction" — IS WITHDRAWN; it was a guess stated as a finding.**  ✔ Re-checked 2026-12-16,
  every candidate in that reduction is MATCHED: `stepping_stone_estimator` ≡ `steppingStoneEstimator`
  (same `d_beta·v` scaling, same `-ln(N)+logSumExp`, same sequential `total +=`), the two bootstrap
  SE folds are both array-order left folds from 0.0, `log_sum_exp` ≡ `logSumExp` bitwise (the max
  VALUE is tie-independent and both fold `exp(x−max)` in array order), the MT19937 is byte-compatible
  and the index formula is the same, and `recover_untempered_rung` computes `inv = 1/β` FIRST exactly
  as `stepping-stone.ts:305` does.  ⇒ the mechanism is NOT there.
  ★ **THE LIVE HYPOTHESIS, and it is specific: rung 0 (β=0) is obtained by DIFFERENT ROUTES.**
  ✔ `stepping-stone.ts:307-318` re-evaluates `makeTKFLogLikelihood(params)` on each sampled HISTORY
  — a fresh peel — while `recover_untempered_rung` takes the engine's RECORDED raw `cur_ll`.  Those
  are the same quantity mathematically and are exactly the carried-vs-recomputed seam this repo
  maintains `recompute_cur_ll` for; a ULP there is invisible in the ESTIMATE (one `logSumExp` over
  ~100 samples absorbs it) but a RESAMPLED multiset re-weights the duplicates and can expose it.
  ⚠ `stepping_stone.rs`'s own doc asserts that equality (*"== TS's `makeTKFLogLikelihood` re-eval on
  the sampled history"*) and NOTHING checks it — Pattern 8, in the file this row is about.
  ⇒ **THE DISCRIMINATING TEST** (unrun): dump both tiers' rung-0 sample vectors and compare
  elementwise; if they differ at the ULP that is the mechanism, and if they are identical the search
  moves to the resampled buffers themselves.  In a DIAGNOSTIC, so still not gate-asserted.
- `reject_multifurcating` STAYS: ✔ measured, on `(A,B,C,D);` the reference dies with an UNCAUGHT
  exception + stack trace from inside `runSteppingStone` while the native refuses by name.  That is
  the better tier on an input neither supports, and unlike the suppression it changes no model.

**⛔ THE TEMPERING LEAD THIS ROW CARRIED IS WITHDRAWN AS THE EXPLANATION.**  The row proposed that
base TKF92's per-transition tempering biases every hot rung.  ⚠ It cannot be what produced a
per-unit-β offset that is CONSTANT across the ladder (measured: the four increments' gaps were
+0.50 / +4.40 / +14.11 / +31.81 against Δβ of 0.0098 / 0.0894 / 0.2841 / 0.6167, i.e. 50.4 / 49.2 /
49.7 / 51.6 nats per unit β) — that is the signature of a likelihood SHIFTED by a constant at every
rung, which is what deleting a node does and what a β-dependent scheme does not.
**⚠ AND A MEASUREMENT HERE IS EASILY OVER-READ, so it is stated with its mechanism.**  ✔ On this
fixture at these weights the native's chain is **BYTE-IDENTICAL at β = 1.0, 0.5 and 0.0** (`-o` and
the structural trace columns).  ⛔ That is NOT "β does nothing in the native": ✔ the per-move
acceptance table is `treeScale 9/9`, `branchSlide 15/15` at BOTH β — the two movers β actually
reaches accept **100 %** of their proposals either way, so no decision could flip.  With the realign
movers OFF, where those two are sometimes rejected, β DOES change the trajectory (final total tree
length 0.4375 at β=1 vs 0.4234 at β=0).  ⇒ the invariance is a property of this fixture, not of the
port.  What the measurement DID expose is recorded as **I-2** below.

## I-2 — β tempered the TOTAL likelihood, in SOME moves — ✔ FIXED 2026-12-16

★★ **OWNER CORRECTION, and it reframed the row.**  I reported this as "the rungs temper only the
branch-length dimension" and filed it as a REFERENCE modelling question.  The owner's reply:
*"When developing the TS version we very clearly discussed having tempering apply to the
substitution model but not the indel model; my assumption was that this would apply to all moves …
It should … apply universally to the substitution model only."*  ⇒ not a question — a DEFECT, on
two independent axes, and the row's framing understated it.

**WHAT WAS WRONG.**  `betaPower` was documented as *"the F4.4 linear β-power on the TOTAL
likelihood"* and applied as one multiplier at `mcmc-runner.ts`'s `evalLL` (+ the term-op `newLL`
site), with native twins at three `apply_score_accept*` sites.  So it (1) tempered the INDEL model,
which the design says it must not, and (2) reached only `treeScale` / `branchSlide` / the term-op
arm, because every alignment and topology kernel builds its own target from `iterParams`.  ⇒ a rung
at β<1 mixed kernels reversible w.r.t. DIFFERENT laws and had no single stationary distribution.

**THE FIX IS TO USE THE MECHANISM THAT ALREADY EXISTED.**  `getTempSub(params)` → `invT_sub·logSub`
is applied INSIDE `makeTargetLogLikelihood` (native: `temper_logsub(…, mix.t_sub)` inside
`engine_likelihood`), so it is substitution-only by construction and reaches every move
automatically — and `runReplicaMCMC` already drives it per rung (`temperatureSub: Tsub[c]`).
`betaPower` was the one knob bypassing it.  ⇒ β now enters as `T_sub = 1/β` at ONE site per tier
(`baseParams` in the runner; `mix.t_sub` in `engine/state.rs`), and EVERY total-likelihood
multiplier is DELETED.

**⛔⛔ CORRECTION (same day, found by the backstop): the first cut of this fix deleted FIVE
multipliers of FORTY-SEVEN, and left β spelled TWICE.**  The native engine carried two independent
β channels — the pre-existing `X5Cfg.beta_power` → `EngineState.beta_power` → `temper(bp, ·)`, and
a NEW `X5Cfg.beta_sub` → `mix.t_sub`.  `run.rs` set **both**, so a native β<1 run with any
parameter slide computed `temper(β, β·logSub + logIndel)`: the substitution half tempered TWICE and
the indel half ONCE.  A direct `engine_move_chain('{"beta_power":β}')` call got the opposite —
`beta_sub` fell to its serde default 1.0, so the engine kept the RETIRED semantics entirely while
TS had moved.  ✔ Both symptoms, one root cause.
- **⛔ WHY THE CROSS-TIER MEASUREMENT MISSED IT, and the lesson is about the fixture not the gate:**
  `marginal-likelihood` samples NO parameters, so its chain reaches `apply_score_accept` (one of
  the three sites that WERE fixed) and **never one of the ~39 term-op accept arms**.  The
  bit-identical cross-tier log p(D) was measuring the one path the change had touched.  The
  backstop's F4.4 gate drives treeScale + branchSlide + **three indel slides**, so it reaches them.
- **★ THE FIX IS STRUCTURAL, NOT 47 EDITS:** `temper()` is **DELETED** and `EngineState.beta_power`
  with it, so β has exactly one spelling (`X5Cfg.beta_power` → `mix.t_sub`) and exactly one point
  of application (`temper_logsub` inside `engine_likelihood`).  A term-op arm can no longer bypass
  β by forgetting to call a multiplier, because there is no multiplier to forget — the
  `indel_factor()` / `sub_owner()` discipline applied to tempering.
- **⚠ `MoveChainOut.log_likelihood_untempered_thinned` is DELETED too.**  With β inside the
  likelihood it carried a TEMPERED value under an "untempered" name (Pattern 8), and its only
  purpose was the retired two-route recovery; `analysis/stepping_stone.rs::recover_untempered_rung`
  (dead, its only callers its own tests) went with it.  Keeping a helper that encodes a retired
  route is how a future caller reintroduces it.

**⚠ THE ESTIMATOR'S STATISTIC HAD TO MOVE WITH IT, or the fix would be silently wrong.**  Rung k
now samples `p_sub^{β_k}·p_indel·p(θ)`, so `r_k = E[f^{Δβ}]` has **f = p_sub**, not the total.  Both
tiers now re-peel the UNTEMPERED `logSub` on each sampled history
(`makeTKFLogLikelihoodComponents(...).logSub` / `engine_log_sub`).
**⛔⛔ AND THE F4.4 2a GATE'S FIXTURE HAS NO HOMOLOGY — a NEW entry for the gate-blindness
catalogue.**  ✔ MEASURED: `gappedDna` / `gappedProt` / `gappedProt8` as handed to
`engine_move_chain` carry `pairs: []` on EVERY branch, so every MSA column is a singleton and
`logSub == Σ_residues log π(residue)` — a CONSTANT.  `engine_log_sub` is BIT-IDENTICAL at
0.01× / 1× / 1.5× / **100×** branch lengths on all three.
- ⇒ **β, now the SUBSTITUTION temperature, cannot flip an accept on this fixture by construction**,
  and the gate's old non-vacuity cell (*"β=0.3 accept pattern ≠ β=1"*) went red for that reason.
  ★ **That cell was WITNESSING THE DEFECT**: it passed only because β multiplied the TOTAL
  likelihood, hence scaled `Δ logIndel`, which this chain DOES move.  Its green was produced by
  exactly the behaviour the owner asked to remove — so "re-baseline it" would have been the wrong
  reading and "the fix broke it" the wrong one too.
- ★ **REPLACED BY A SHARPER ASSERTION, not a weaker one**: the EXACT functional form
  `cur_ll(1) − cur_ll(β) = (1−β)·logSub`, checked against a `Σ log π` computed in the test from the
  fixture's own residues (sharing no code with the engine), at β ∈ {0, 0.3, 0.7} to 1e-9.  Both
  failure modes are ARITHMETIC: β-never-arriving gives Δ = 0, and the retired total-tempering gives
  `0.7·(−64.614) = −45.230` against the measured −23.362.  Plus the fixture PRECONDITION
  (`matchPairs == 0`) is asserted, so a future fixture that gains homology fails LOUDLY and the cell
  gets UPGRADED to the accept-level witness rather than quietly staying weak.
- ⚠ **SCOPE, stated rather than implied:** the nine CROSS-TIER cells in that gate therefore also
  compare two tiers scaling a CONSTANT.  What validates β cross-tier on a chain whose logSub
  genuinely moves is `native-cli-marginal-likelihood-cross-tier`, whose realigning movers BUILD
  homology (its own non-vacuity cell pins them 78.9 nats above movers-off).

⚠ **And the F4.4 2b gate's own leg had to be re-matched**: it reimplemented the retired recovery
(`÷β` for β>0, a second series for β=0) **in TypeScript**, so it kept certifying the old semantics
after both tiers had moved.  THIRD two-hop leg this month to need re-matching to its own subject.

**★ AND THAT RETIRED THE TWO-ROUTE ACQUISITION THE I-1 TAIL WAS CHASING.**  The old code recovered
β>0 rungs by dividing the chain's RECORDED total by β, while β=0 used a different series — and the
reference went further and re-PEELED each history at β=0.  Two routes for one quantity is the
carried-vs-recomputed seam, and it is the live suspect for the ~7e-16 cross-tier `logSE`
difference.  ONE route now, both tiers.  ⇒ the I-1 tail is predicted to close as a side effect;
measured below rather than assumed.

**⚠ WHY SUBSTITUTION-ONLY DOES NOT BREAK THE ESTIMATOR, stated because it is the obvious worry.**
The β=0 reference becomes `p_indel(alignment, lengths | tree)·p(θ)` instead of `p(θ)` alone.  That
is a NORMALISED generative law — TKF92's root-length distribution and per-branch joint pair HMM each
sum to 1 — so `∫ p_indel·p(θ) = 1` and `∏ r_k = p(D)` still holds.  It is also a strictly BETTER
reference: the retired β=0 dropped the indel model too, leaving alignments to random-walk under no
model at all.  ⚠ `maxInternalSeqLenRatio` truncates the history space, so the integral is slightly
below 1 — pre-existing, and it affected the old scheme identically.

**⬜ ONE SCOPE QUESTION LEFT OPEN, DELIBERATELY.**  The owner's wording — *"tempering apply to the
substitution model but not the indel model"* — reads as a statement about tempering in GENERAL, and
`temperatureIndel` (the MC³ replica axis, `\secref` C2a) still tempers the indel model per
transition.  This fix covers `betaPower`, which is what the report that prompted it was about.
Whether the MC³ indel axis should ALSO go is a larger change — it is a documented, DB-gated axis
with its own tests — and is NOT assumed here.

## I-3 — the degenerate-parameter census was blind BY TYPE and BY NAME — ✔ CLOSED 2026-12-16

★ **CLOSED.**  Twelve more flags accepted a value the reference REFUSES BY NAME, eleven of them at
exit 0 with a plausible output file and one as a PANIC.  ✔ All measured native-vs-reference on
`protein-clean4.stk` at n=20:

| flag | native | reference |
|---|---|---|
| `--coalescent-ne 0` | 0 (4 distinct logL) | 1 `constantCoalescentTermFixedNe: Ne…` |
| `--indel-rate-prior-mean 0` | 0 (**2** — a FROZEN chain) | 1 `--indel-rate-prior-mean must be > 0` |
| `--bdsky-intervals 0` | 0 (3) | 1 `bdskyTerm: intervals must be >= 1` |
| `--bdsir-intervals 0` | 0 (3) | 1 `bdsirTerm: intervals must be >= 1` |
| `--bdmm-intervals 0` | 0 (4) | 1 `bdmmTerm: intervals must be >= 1` |
| `--masco-ne-intervals 0` | 0 (4) | 1 `mascotTerm: neIntervals must be >= 1` |
| `--adapt-weights-interval 0` | **101 (PANIC)** | 1 `moveWeightAdaptInterval must be >= 1` |
| `-n 0` | 0 (**wrote an output file**) | 1 `--iterations must be a positive finite integer.` |
| `--thinning 0` | 0 | 1 `--thinning must be positive` |
| `--fbd-removal-prob 2` | 0 | 1 `fbdTerm: removalProb must be in [0,1]` |
| `--tkfdp-sigma-h 0` | 0 | 1 `columnCRPCap2Prior: sigmaH must be positive finite` |
| `--tkfdp-alphaz 0` | 0 | 1 `columnCRPCap2Prior: alphaZ must be positive finite` |

**⛔ TWO INDEPENDENT CENSUS BLINDNESSES, both closed with their evidence.**  **(a) BY TYPE** —
`prior_fields()` matched `: f64,` only, so a prior behind an **`Option`** could not enter the
population whatever it was called; that is where the two worst sat.  **(b) BY NAME** — the rule
(`prior` / `_conc` / `_alpha` / `_sd`) has now failed TWICE (`_conc` bought by the Dirichlet
concentrations, `_ne` bought here), so each clause cites the defect that added it.  ⚠ A name rule
cannot be proved complete; it can only grow on evidence.

**★ THE COUNT GUARD IS A TABLE WITH AN OWNER PREDICATE, and the control is why.**  ✔ SEVEN counts
are LEGAL at zero on BOTH tiers — `--site-omega-classes`, `--raser-persite-grid`,
`--cat-aux-classes`, `--slice-steps`, `--pendant-tries`, `--bmtr-candidates`, `--gtr-block-size` —
so a blanket *"every count must be ≥ 1"* would have deleted seven shipped configurations.  Four are
pinned as LEGAL cells in the gate beside the six refusing rows.

**★ A third escape hatch, CHECKED rather than trusted:** `GUARDED_OUTSIDE_THE_TABLE` carries
`clock_sd` (its guard has a conditional term name and shares a block with a finiteness check on
`clock_mean`), and each entry names a NEEDLE the census asserts is still in the file — so the escape
cannot outlive the guard it points at.  ★ The census's PLACEHOLDER bar fired on its own first use
here: the three `dyn_dynfield_*` rows — which are `DECLARED_UNGUARDED` rather than guarded, since
the cap>2 family is refused by name and a guard there could never fire — shipped with a 58-character
reason and the test named them by field.  The same `> 80` bar now applies to BOTH escape lists, or
the cheaper one becomes the one everybody uses.

**⬜ THE TENTH came from asking what the name rule still does NOT reach: `--fbd-removal-prob 2` ran
natively at exit 0** against `fbdTerm: removalProb must be in [0,1], got 2`.  It is a PROBABILITY,
so none of the five name patterns touches it, and it sat BESIDE four guarded sampling fractions
without being one of them.  Guarded now — in the OWNER-GATED table, not beside its neighbours,
because those rows fire for any `--time-tree` run and a flag only `--fbd` reads would then refuse a
configuration the reference runs.

**⬜ STILL OUTSIDE THE CENSUS, named so the next reader does not have to re-derive it.**  Twelve
probability-like `f64`/`Option<f64>` fields match none of the five name patterns:
`indel_temper_fraction`, `dyn_weight_dynfield_rho`, `expansion_prob`, `indel_kappa_max`,
`tkfdp_pair_cache_max`, `bd_sampling_fraction`, `fbd_sampling_fraction`, `fbd_removal_prob`,
`bdsky_rho`, `bdsir_rho`, `epiinf_rho`, `bdmm_rho`.  ✔ Four were SPOT-PROBED: `--bdsky-rho 2` and
`--fbd-sampling-fraction 2` already refuse on both tiers, `--expansion-prob 2` runs on both, and
`--fbd-removal-prob 2` was the gap above.  ✔ The remaining eight were then probed too: the four
source-guarded rho rows (`--bd-sampling-fraction`, `--bdsir-rho`, `--epiinf-rho`, `--bdmm-rho`)
refuse on BOTH tiers behaviourally, so the population is now fully measured.

**⛔⛔ AND THE OBVIOUS FOLLOW-UP QUESTION TURNED OUT TO BE A NARROWING ACROSS FORTY-TWO ROWS.**  The
Mode-2 hyperparameter table was gated on `--time-tree` ALONE, with no per-row owner predicate — so a
flag only ONE tree prior reads refused a configuration the reference RUNS.  ✔ MEASURED on three,
each `--time-tree` with NO owner flag: `--bdsky-rho 2` / `--fbd-sampling-fraction 2` /
`--bdmm-rho 2` all exit 1 natively against the reference's exit 0.  ★ The repair derives the
predicate from the TERM NAME the row already carries (`"bdskyTerm" => bdsky`, …) rather than adding
a 42nd hand-written column, so a row added for a new prior cannot forget its gate; an UNMAPPED term
is a hard panic, because defaulting to `true` restores the narrowing silently and `false` deletes
the guard silently, and both look exactly like a working table.  ⚠ This is the SAME narrowing the
sibling owner table's `owner_on` column was added to stop earlier the same day — the second
instance, in the table nobody re-checked after the first.

**★ THE TKF-DP TAIL — TWO MORE GAPS, and it took THREE probes because the first two were invalid.**
✔ SETTLED at `-n 3` on `-m lg-c10.json` **with a defaults CONTROL**: `--tkfdp-sigma-h 0` and
`--tkfdp-alphaz 0` both run natively at exit 0 against the reference's
`columnCRPCap2Prior: … must be positive finite`.  Guarded.
- ⚠ **Probe 1 was invalid**: `-m lg.json`, so BOTH tiers refused the MODEL
  (*"--sample-tkfdp requires a profile-mixture substitution model"*), not the flag.
- ⚠ **Probe 2 was invalid**: at `-n 20` the native hit a **300 s timeout (exit 124)** on two of the
  three — which reads like a hang CAUSED by the flag.  ✔ The control is what settled it: a DEFAULTS
  `--sample-tkfdp` chain was still running at 254 s on the same fixture, so 124 was the harness.
- ★ **And the control earned its keep in the other direction too**: `--tkfdp-pair-cache-max 0`,
  whose probe-2 reading was also 124, runs at exit 0 on BOTH tiers at `-n 3` — **not a gap**.  Two
  readings, one real and one an artifact, were indistinguishable until a control ran.

**⚠⚠ FOUR FALSE "ALREADY REFUSED" READINGS from my own probe harness, in two shapes — worth more
than the fixes.**  (1) **Duplicate argument**: the harness already set `-n 20 --thinning 1` and then
appended the flag under test, so `-n 0` and `--thinning 0` came back **exit 2** — clap's
duplicate-argument error, indistinguishable from a refusal until the message is read.  Both are LIVE
gaps.  (2) **`-o /dev/null`**: `--sample-site-omega` / `--sample-raser-persite` write a
`<output>.*.tsv` sidecar, so the reference died `EACCES … '/dev/null.site-omega.tsv'`.  Re-probed
with a real path, BOTH tiers exit 0 — not gaps at all.  ⇒ **an invalid probe does not announce
itself, and in a sweep it reads as the answer.**

## I-4 — the backstop was RED for THREE commits before anyone ran it — ✔ ALL 42 CLOSED 2026-12-17

The full `engine-logsub-parity` backstop (1031 cases, ~91 min) was last green on 2026-11-27.
Run again on 2026-12-16 it reported **42 failed / 989 passed**. ✔ MEASURED attribution — the
splitter is that `temper(1,·)` and `temper_logsub(·,1)` are **early-return identities**, so the
2026-12-16 tempering change provably cannot move a β=1 chain:

| family | n | first commit that could have broken it | that commit's stated gate posture |
|---|---|---|---|
| §X2 minimal-realign envelope | 21 | `7935052d` / `0ab250b4` / `68ec057f` (Dec 12-13) | wasm-tier digest substituted for the backstop |
| §X1 banded envelope | 2 | same kernel batch | same |
| §29 × bl-prior (`validateTreePriorOwnership` throw) | 7 | `7f8e2397` (Dec 15) | *"TS-only — no `rust/src/` change, so no backstop owed"* |
| P2 F4.4 betaPower / stepping-stone | 12 | the 2026-12-16 tempering change | owed, and this is the run that was owed |

- **⛔ THE RULE THAT FAILED, and it is in CLAUDE.md:** *"no engine source change ⇒ no wasm rebuild
  and no backstop owed"*. That is sound for the **wasm-staleness** half and FALSE for the backstop:
  `engine-logsub-parity` is a **jest** suite whose reference leg calls `buildTargetConfig`, so a
  TS-side VALIDATOR change (`ts/priors.ts`) reaches it directly while touching no Rust at all.
  ⇒ the correct predicate is **"does the change move either leg?"**, not "did `rust/src/` move?".
- **⚠ The §X1/§X2 failures are a DELIBERATE re-baseline nobody completed.** `0ab250b4` and
  `68ec057f` changed the minimal envelope's reverse density and its pin set on the Rust side; the
  gates assert `maxHR === 0` against TS, and the measured values are **up to 3.46 nats** with
  `accMismatch` up to 5 — far above any float residual, i.e. a different QUANTITY, which is what a
  one-sided DB fix looks like.
  ✔ **SETTLED 2026-12-17 (`bf2db9c8`): the owner REVERSED the tier-divergence directive and TS was
  FIXED** — *"I'd rather be retiring typescript code than fixing it in parallel, but in this case
  fixing it is probably correct just in case we need to test something else against it"*, and on
  pinning the divergence in the gate instead, *"asserting a divergence is mad"*. ⇒ §X2 **39/39**,
  §X1 **36/36**, `_stat_db_minimal_envelope` 7/7.
- **⚠ The §29 failures are a composition the new ownership guard now refuses** —
  `exponentialBranchLengthPrior` + `constantCoalescent` in a DATED run, which the guard's own
  message calls a double-count. So the fixtures were exercising exactly what `7f8e2397` set out to
  forbid.
  ✔ **SETTLED 2026-12-17 (`bf2db9c8`): the guard is right, and the REAL defect was a LIVE cross-tier
  divergence this framing missed.** ✔ MEASURED: `--time-tree --bl-prior-rate 10` exited **0**
  natively and WROTE a plausible output file — `7f8e2397`'s ownership fix had been TS-ONLY — against
  the reference's exit 1. The native guard is the other half; the 7 gates are RETIRED, not
  re-baselined (they asserted parity on a composition NEITHER tier now permits, so their green had
  been coming from the defect), replaced by a LIVE assertion that the composition is REFUSED.
- **✔ CONFIRMED BY THE RE-RUN (2026-12-16): 30 failed / 1001 passed, down from 42.**  The 12
tempering cells are GREEN and the remaining 30 are exactly these families — 21 §X2, 7 §29, 2 §X1.

- **✔ THE ATTRIBUTION IS MEASURED CELL-BY-CELL, not inferred from the identity argument.**  The
  backstop was re-run after the tempering fix and every §X1/§X2 cell printed **byte-identical**
  console values to the pre-fix run (36/36 `X1-band`, 27/27 `X2-minimal`, 6/6 `X2-minband` lines
  `comm`-identical; ZERO cells with changed numbers).  ⇒ the tempering change moved NOTHING in
  those families — stronger than the `temper(1,·)`-is-an-identity argument, which only predicts it.
- **⚠ AND THE TWO FAMILIES FAIL IN DIFFERENT SHAPES, which matters for who fixes them.**
  **§X2** — `maxHRΔ` up to **14.8 nats**, `accMismatch` up to 11, `pwMismatch` 3: a different
  QUANTITY is scored and the final MSAs differ, the signature of the one-sided minimal-envelope DB
  change.  **§X1** — `accMismatch = 1` with **`maxHRΔ` EXACTLY `0.00e+0`** and `pwMismatch = 0`: the
  tiers agree on the logHR to the BIT and still decide differently ⇒ not a density difference at
  all but an accept-DRAW or post-accept-guard divergence (an rng phase shift, a `<` vs `<=` tie, or
  a length-cap flip on one tier).  ⛔ Do not file these two under one cause.
- **⛔⛔ THAT LAST SENTENCE IS RETRACTED — the FIX refuted it, and the reasoning had not.** ✔ ONE
  defect closed BOTH: `wHome`'s `Number.isFinite(wHome) ? wHome : -Infinity` turned a `+inf` home
  weight into weight ZERO, so `logSumExp` DROPPED it and the move ACCEPTED against a true
  `q(H'→H) = 0`. It is NOT pin-specific — any `-inf` reverse density sends `wHome` to `+inf`, and
  the membership guard fires on a FINITE BAND with no minimal envelope at all, which is exactly why
  §X1 showed a bit-identical logHR with a differing accept. ★ The two SHAPES were real; the
  inference from different shapes to different CAUSES was not.
- ✔ **CLOSED 2026-12-17 (`bf2db9c8`): backstop 1025/1025, ZERO failures.** The arc is 42 → 30 → 0.
  (1025 not 1031 because the 7 §29 cells are retired: 6 variants deleted, 1 replaced by the refusal
  assertion.)
- ⛔ **THE RULE THAT LET ALL THIRTY ACCUMULATE IS NOT CLOSED BY THE FIX, and is the durable half of
  this row:** *"no engine source change ⇒ no backstop owed"* is sound for wasm STALENESS and FALSE
  for the backstop — a **jest** suite whose reference leg calls `buildTargetConfig`, so a TS-only
  validator change reaches it with no Rust edit at all. The predicate is **"does the change move
  EITHER leg?"** ⚠ And a deliberate tier divergence must be declared IN THE GATE in the same
  commit: §X2's lived in `rust-endgame.md` for five days, indistinguishable from a regression.

---

## I-5 — the production-only truncation rule mis-reads a `#[cfg(test)] mod foo;` DECLARATION (2026-12-19, found by I10)

**MEASURED, and it was LIVE in the increment that found it.** This estate's scrapers take "production
code" to be everything above a file's first `#[cfg(test)]`, a rule adopted after a scraper matched its
own synthetic fixture and reported a NEGATIVE CONTROL as a production defect. ⛔ The rule is wrong for
one shape: **`#[cfg(test)] mod foo;` is a module DECLARATION, not a test module's body** — it names
another file, and every line below it is still production.

✔ **How it bit:** I10 added `#[cfg(test)] mod refusals;` near the top of
`rust/src/bin/evolmoves/main.rs`. That cut the file above its own **three global-flag refusals**
(`--fast × --reproducible`, the `--gpu` value check, `--gpu × --reproducible`), which then vanished
from the refusal population — **and the census passed**, because the register had been built from the
same truncated read. ⇒ caught only by reconciling the extractor's count against a raw
`grep -c 'exit(1)'`: 95 occurrences, minus `die`'s own definition, against 91 extracted.
⚠ **Second instance in this estate of the production-only rule hiding exactly what the increment that
introduced it was adding** — I7a hid its own five `SampledSlots` impls the same way, by appending them
below the cut.

**FIXED in `refusals.rs`** (cut only at a `#[cfg(test)]` that is NOT followed by `mod <ident>;`), with
a regression test on that exact shape.

### ✔ CLOSED FOR THE ENGINE (2026-12-19, I9) — and the predicate turned out to do a second job

The two sibling sites in `engine/residents.rs` (`:275`, `:853`) and the two in `slots.rs`/`target.rs`
are GONE: all four now call one shared `crate::engine::source_census::census::production_src`, which
carries the corrected predicate.  ⇒ the engine spells the rule ONCE.

★★ **And the same predicate answers a second question the hand lists had answered implicitly.**  A
file declared `#[cfg(test)] mod X;` is wholly test code, but its own text carries no `#[cfg(test)]`
near the top — the attribute is one file away.  ✔ MEASURED: `engine/tests.rs` holds **2
`engine_likelihood(` calls and 3 `log_bl_prior(` calls**, with its first `#[cfg(test)]` at line 2535,
so a walk that merely production-truncated it would feed those to two censuses as PRODUCTION sites and
fail both.  ⇒ *"is this `#[cfg(test)]` a module DECLARATION?"* both (a) must not truncate the file and
(b) marks the file test-only.  One rule, two uses.

⚠ **The engine instance was MEASURED INERT and is fixed anyway**, because `engine/mod.rs` now declares
the shared census module that way — so the defect became live in the same increment that closed it,
which is the second time this shape has done that (I7a, then I10).

### ⬜ STILL OPEN: the bin crate keeps its own copy, and that is structural

`bin/evolmoves/refusals.rs::production_src` is a SEPARATE CRATE and cannot reach a `pub(crate)` item
in the lib.  Two crates, two spellings — stated in both files rather than implied.  ⛔ Sharing it would
mean exporting a test-only helper from the lib's public surface, which is a worse trade than one
duplicated eight-line predicate.  **NEXT ACTION:** none scheduled; if a third crate ever needs it, that
is the point to reconsider.

## I-6 — a `--families` collection decodes EVERY family against the PRIMARY's auto-detected alphabet (2026-12-20)

⚠ **MEASURED SHARED BEHAVIOUR, not a port gap — and the controls are what establish that**, which is
why this is a register row rather than a fix.  Found while re-deriving the `--families` blockers,
immediately after the sibling defect in the same class turned out to be a REAL divergence (the
obs-table one, commit `36143032`).  The two look alike and are not.

**What happens.**  With no `-m`, the run's alphabet comes from `detect_alphabet_spec(&text)` where
`text` is the PRIMARY `-i` input only; every `--families` member is then decoded against it.  A
DNA-looking primary plus a protein family therefore runs the protein family as IUPAC-ambiguous
**DNA**, at exit 0, with no note:

```text
  input   Z MKWVTFISLW
  output  Z MKWVTNNSNW
```

★ The surviving letters are not a coincidence and are worth reading: `M`,`K`,`W`,`V`,`S` are all
valid IUPAC *nucleotide* ambiguity codes, while `F`,`I`,`L` are not and decode leniently to the
wildcard `N`.  So the sequence is not corrupted — it is silently REINTERPRETED under a different
model, which is the harder failure to notice.

**Why it is not fixed here.**  ✔ The REFERENCE does exactly the same thing: `npx tsx
ts/cli/evolmoves.ts mcmc` on the identical input exits 0 and its `fam0.sto` AND `fam1.sto` are
**BYTE-IDENTICAL** to the native's.  Under "TypeScript is the executable spec until retirement" a
faithful port must reproduce it, so refusing a mixed-alphabet collection would be a native-only
NARROWING of a configuration the reference runs — the shape D-C forbids.

⛔ **Do NOT fold this into the obs-table fix it was found beside.**  That one was a genuine
divergence (native exit 101 `NaN logAccept` vs reference exit 0) and had to be repaired; this one is
agreement.  The distinguishing measurement in both cases was the same and took one command: run the
reference on the identical input and compare bytes.

**What would close it**, if an owner decides the shared behaviour is wrong: detect the alphabet over
the UNION of the collection's residues (the same shape the obs-table fix took — `ingest_families`
already parses every family before the config is built, so the text is in hand), or refuse a
collection whose families disagree.  Either is a **two-tier behaviour change** needing the reference
moved in the same commit, not a port item.

---

## I-7 — the reference's acceptance report is a HAND-MAINTAINED 16-label table and `tkfdpTopology` is absent from it (2026-12-20)

⚠ **A REFERENCE REPORTING DEFECT, recorded rather than fixed** — the standing posture is *"I'd rather
be retiring typescript code than fixing it in parallel"*, and this one is a readout, not a sampler.

✔ **MEASURED** while porting `\secref{cat-topology}` (`--sample-cat --weight-cat-topology 4`, DNA-5,
120 iterations): the reference's acceptance report lists

```text
  Subtree realignment              15 /  24
  Branch realignment               14 /  14
  Node realignment                  8 /   9
  Tree scaling                      6 /   6
  Branch sliding                    5 /   6
  catPoissonPrior.* (3 term ops)   13 /  14
```

— **73 of 120 iterations.**  The missing **47** are `tkfdpTopology`, which the native (byte-identical
on the same argv) reports as **27 accepted / 47 proposed**.  So a run that spends **39 %** of its
iterations on one move prints NOTHING about it.

⛔ **The cause is the shape, not the entry.**  `ts/cli/evolmoves.ts` drives the report from
`moveNames`, a hand-written `[key, label]` list of SIXTEEN moves, and skips any key with
`proposed === 0` — so an ABSENT key is indistinguishable from a move that never fired.
`tkfdpTopology` is missing from that list AND from the sibling `_topoKeys` set, so its RF/s is
uncounted too.  [[hand-maintained-list-drift-class]], in the one surface a user reads to decide
whether their chain is mixing.

★ **The native does not inherit it.**  `runner::builtin_move_name` now names move 118, so
`--move-stats` reports the row, and that readout is native-only (no TS counterpart to diverge from).
⇒ the gate `ts/__tests__/native-cli-cat-topology.test.ts` reads its NON-VACUITY from the native's
`--move-stats` rather than the reference's report, with the reason recorded at the test: a cell
reading the reference's table would have concluded the move never fired.

⚠ **Why the asymmetry is safe here:** reading the count from the tier under test is sound only
because the byte comparison corroborates it — a native that ran this move while the reference did
not could not match byte-for-byte on the same argv.  Do not copy the pattern where that
corroboration is absent.

## I-8 — the deferred-pendant forward is a THIRD copy of the regraft forward's structure (2026-12-20)

**Status:** RECORDED, not fixed. Found while porting `--bmtr-defer-pendant` (M3b,
`\secref{deferredpendant}`).

`rust/src/engine/topology/regraft.rs` now holds **three** forwards for one move family:
`prune_graft_forward` (carry-through), `prune_graft_align_forward` (sampled pendant), and
`prune_graft_deferred_forward` (pendant marginal, ~152 lines). The third shares the first ~60 % of
the second's body verbatim — the prune, the four-branch `temp_tree`
`{(i,j),(j,k),(j,x),(l,n)}`, the `sample_paths` call, the lift sums, the `sample_midpoint_core`
call and the `temp_prime` assembly.

**⛔ WHY IT WAS NOT WRITTEN AS A FLAG ON `prune_graft_align_forward`, which is the obvious shape.**
The difference is in the **RNG STREAM**, not in a returned value. The deferred variant still samples
the pendant path (so the draw count matches) but then does NOT run the per-candidate AlignNodes
traceback and does NOT evaluate `log_lh_prime`; it installs a placeholder empty pendant instead. A
boolean threaded into the existing function would have had to change which draws are taken inside a
body whose draw order is the contract — and ✔ this estate has already measured that a fork
consuming one extra parent draw re-phases the chain from the first proposal, with every value-level
assertion still green. A duplicated body that is byte-identical to the reference is cheaper to
verify than a shared body with a draw-order branch in it.

**⚠ What would make merging safe, if it is ever worth doing:** a draw-count pin per arm (the
`rng-fork` shape — assert the number of `rng.random()` calls each arm consumes against a frozen
literal), plus the 6-configuration cross-tier byte gate re-run. Without the draw-count pin a merge
can be byte-identical on the tested fixtures and re-phase on an untested one.

**⬜ A second, independent item in the same code: the pendant Forwards are NOT BATCHED.**
`deferred_targets` evaluates one `deferred_pendant_log_forward` per candidate per direction, and
recomputes `tgt_home` for every candidate even though it depends only on the direction's base. ✔ The
reference has both optimisations — `batchedDeferredWeights` (Phase B, pinned BIT-IDENTICAL to N
calls of the per-candidate form) and a WebGPU dispatcher (`gpuBatchDeferredForward`). The port
deliberately ships the per-candidate form first because it is the reference's own single-call
function and so the one the byte gate certifies directly. ⚠ `tgt_home` hoisting is bit-identical
(deterministic, consumes no rng) and is the cheap half; the batched Forward is the real one, and it
is the `\secref{deferredpendant}` performance claim that currently has no native expression.

## I-9 — the coupled `--sample-mixdom` refusal rested on a FALSE root cause (2026-12-22)

⛔⛔ The refusal at `commands/mcmc.rs` recorded that ψ (`indel.ordering`) is a GLOBAL override slot in
the reference, seeded ONCE from family 0 on `MT(seed ^ 0x1234567)` and never moved — and prescribed a
"recipe" to reproduce that.  ✔ **MEASURED FALSE.  Following the recipe would have INTRODUCED a
divergence**, replacing a behaviour the native already got right.

★ WHAT IS ACTUALLY TRUE, read from the reference's own source:
  · `ts/multifamily-override-sharing.ts:250-257` SPLITS the MixDom term before `--families` ever sees
    it — `splitOverrideTerm(term, MIXDOM_PARAM_SLOTS, MIXDOM_LATENT_SLOTS, …)` routes the five
    parameter slots (+ their movers) to a GLOBAL term and `indel.ordering` (+ every
    `effectClass: 'ordering'` op, i.e. `resampleOrdering`) to a PER-FAMILY LATENT term;
  · so `globalOverrideSlots` holds the five PARAMETER slots only — ψ is never filtered out of
    `localExtra` and IS carried forward per family;
  · `ts/linkage.ts:80-88` makes the un-split term UNREACHABLE on this path: a term whose slots resolve
    to MIXED scopes THROWS (*"author it as two terms"*), which is exactly what the split does.
  · The user-visible note *"each family keeps its own within-gap ordering ψ"* is therefore CORRECT.
    The earlier analysis read `mixdomTrainTarget.stateSchema` — which DOES list ψ — without noticing
    that term is never registered whole.

★ AND AN INDEPENDENT CHECK, because reading a split is not running it: a 2-family corpus whose trees
have DIFFERENT SHAPES (4 taxa vs 3) runs at exit 0.  `mixdomColumnOrder` THROWS when ψ lacks a path
for a branch, and family 1's branch (2,3) does not exist in family 0 — so a borrowed ψ could not have
survived.  ⇒ ψ is per-family.

★★ THE REAL CAUSE, and it is CO-7's rule never applied to ψ.  The reference seeds ψ for EVERY family
UP FRONT on one dedicated stream `MT((seed ^ 0x1234567) >>> 0)` before any block — with ONE THROWAWAY
draw first, because `splitOverrideTerm`'s `globalTerm.sampleInitial` calls the FULL `sampleInitial`
(which seeds ψ via `withIndelOrdering`) and only THEN deletes the latent slots from the map it
returns.  So each block finds ψ already in its `resumeExtra` and `runMCMC` never seeds it.  The native
instead seeded ψ INSIDE every block from that block's own rng (`engine/state.rs`), which picks
different ψ values AND re-phases the block's entire move stream.
  ⚠ `run.rs` already had the identical rule for the rate mixture (CO-7: *"SKIP the (rng-DRAWING)
  α/p_inv sampleInitial when the folded mixture is being RESUMED … so a resume consumes NO rng for
  it"*).  ψ was the one resident left out of it.

⚠ THE REUSABLE LESSON, fourth time this session: **a refusal whose stated reason is wrong is worse
than no refusal** — it sends the reader to a gap that does not exist, and here it would have had them
break working code.  Fixing the reason is what found the real cause.

★★ CLOSED the same day: both divergences are fixed and `--families --sample-mixdom` is byte-identical
on 10 cuts.  See the F-7 landmark in `CLAUDE.md` for the two causes (ψ seeding stream/phase, and the
proposal's column order) and the gates.

## I-10 — the native emits NONE of the five per-plugin `--families` pooling notes (2026-12-22)

✔ MEASURED on a coupled `--sample-mixdom` run, native vs reference stderr.  Both print the generic
`Shared (global) parameters: …` line; only the reference also prints the PER-PLUGIN note that
`ts/multifamily-override-sharing.ts` pushes — here
*"MixDom parameters pooled across families (global per-domain π/S/λ/μ, ν, κ_main); each family keeps
its own within-gap ordering ψ + alignment (topology fixed per family)."*

⚠ **PRE-EXISTING and GENERAL, not introduced by the F-7 port**: `grep` finds no native counterpart
for ANY of the five (`notes.push` at `:232` mixfrag-sampled, `:239` mixfrag-fixed, `:247`
mixdom-fixed, `:256` mixdom-trained, `:264` tkfdp).  So every coupled owner is missing its note.

⛔ Not cosmetic for the MixDom one specifically: that note is where a user learns **ψ stays
per-family**, and it is the exact fact whose misreading produced the F-7 refusal's false root cause
(the native's own source comment cited the note, then concluded the opposite).  A user reading only
the native's stderr cannot tell which latents are pooled and which are not.

⬜ **NOT fixed here** — the F-7 commit is a chain-behaviour change and this is a readout across five
owners, so it wants its own increment and its own measurement (no gate byte-compares `--families`
stderr today, which is why the absence was invisible).  ⚠ The note text is already in the reference
verbatim; the derivation should read `global_slots(cfg)` rather than add a sixth hand-written flag
ladder — the drift class `families.rs`'s registry exists to close.

⚠ **A SECOND `--families` readout gap, measured the same day and in the same place:**
`--move-stats` writes **NO FILE AT ALL** under `--families` (exit 0, no file created), and the
reference's stderr carries only the single `Shared-parameter moves:` line.  ⇒ in a multi-family run
**neither tier reports any PER-FAMILY move acceptance**, so the one acceptance instrument available
is the shared-parameter tally.  ⛔ That is why the F-7 gate's non-vacuity leg has to pin the block's
liveness in a SINGLE-family run: ✔ MEASURED there, `--sample-mixdom` accepts `alignBranch 30/30`,
`alignNode 19/27`, `alignSubtree 6/36` at n=200 — the blocks are working hard — while the final
alignment still COINCIDES WITH THE INPUT (0 of 4 leaf rows moved).  alignBranch is a full-envelope
Gibbs move, so accepting it every time and landing back on the same alignment is ordinary.
★ The trap this closes: *"the output alignment differs from the input"* reads like a non-vacuity
check and is **not one** for this owner — it fails on a perfectly live sampler.  ⚠ And its naive
spelling (compare the whole output file to the input) is worse still: a written history carries the
INTERNAL-node rows the input lacks, so it is TRUE ALWAYS.  I shipped that spelling first and it
passed on every cut, including ones measured to leave every family unmoved.

## I-11 — an out-of-vocabulary enum value is COERCED to the default, on BOTH tiers (2026-12-23)

⛔ **Found by re-measuring a Port row's stated blocker, and it retired the row.**  `--reattach-attach nn`
carried a dedicated `die("... is not ported ...")` arm on BOTH `mcmc` and `marginal-likelihood`, and the
refusal register carried BOTH as W6.B **Port** rows — i.e. a capability the reference offers and the native
lacks, work owed under D-C.  ✔ It is not a capability.

**THE MECHANISM — central and spec-driven, NOT the hand-written ternary.**  ⚠ A first draft of this row
named `ts/cli/evolmoves.ts:3125` (`opts.reattachAttach === 'uniform' ? 'uniform' : 'likelihood'`) as the
cause.  That line is real but it is a REDUNDANT second copy living in the `marginal-likelihood` action.
The actual coercion is `ts/options-spec.ts` `coerceOption`'s enum branch:

```js
const sv = String(v);
return s.choices && s.choices.includes(sv) ? sv : s.default;
```

⇒ the reference **does** validate every enum flag against the spec's own `choices` — it simply **FAILS
SOFT**, silently substituting the default instead of erroring.  That is a more precise (and more
damning) characterisation than "the choices metadata is never enforced", which is what the first draft
said: the metadata IS consulted, and the failure mode is the silent substitution.

**MEASURED** (fixture `test.stk`, `-m lg.json`, `-n 60`, seed 7, `--trace --thinning 1`).  ⚠ The length
is itself a measurement: at **n=40** `uniform` and `likelihood` give the SAME trace on this fixture, so a
gate written at the usual short length would have had a non-vacuity leg that is simply false.  They first
separate at n=60.

| value | reference exit | reference trace sha | native |
|---|---|---|---|
| `likelihood` | 0 | `7043af879f7aef38` | runs |
| `nn` | 0 | `7043af879f7aef38` | exit 1 |
| `banana` | 0 | `7043af879f7aef38` | exit 1 |
| `uniform` | 0 | `446895fab1443955` | runs |

★ **The garbage control is the load-bearing row.**  `nn` matching `likelihood` alone is consistent with
"the reference implements nn and it agrees here"; `banana` — which has no implementation anywhere — matching
too can only be the coercion.  And `uniform` differing is the non-vacuity leg: the flag *can* move this
chain, so the equalities are a measurement rather than a property of an insensitive fixture.

**✔ CONFIRMED ON THE MANIFEST ROUTE TOO, which is what actually closes D-C.**  `launch` does NOT rebuild
an argv (an earlier draft said it did); it calls `executeMcmcRun(opts)` with the manifest's options, and
that runs `parseOptions` — so the central coercion covers it.  Measured by hand-editing a manifest's
`options.reattachAttach` (n=60, seed 7):

| manifest value | launch trace sha | direct-flag trace sha |
|---|---|---|
| `likelihood` | `7043af879f7aef38` | `7043af879f7aef38` |
| `nn` | `7043af879f7aef38` | `7043af879f7aef38` |
| `banana` | `7043af879f7aef38` | `7043af879f7aef38` |
| `uniform` | `446895fab1443955` | `446895fab1443955` |

★ `launch` HONOURS a policy it understands and COERCES one it does not, identically to the direct path.

⇒ **no reattachMtm-with-nn-attachment chain is reachable from the reference CLI by any route**, so the
native's refusal loses no capability.  Both Port rows are
RETIRED; `nn` now falls through to the ordinary vocabulary refusal.  `port` **33 → 31**.

⛔⛔ **AND THE TWO ROWS DISAGREED ABOUT WHAT `nn` MEANS, which is how a four-size sizing error survived.**
`mcmc.rs` read it as the symmetric **nearest-neighbour** policy and sized it **M** ("the KERNEL EXISTS
natively — `propose_nni_point` / `enumerate_nni_moves`"); `marginal_likelihood.rs` read it as the learned
**neural** attachment residual and sized it **L** ("the seam exists (`candidateScorer`) and the policy does
not").  ✔ The reference settles it in its own source: `ts/mcmc-runner.ts:2829` documents `'nn'` as
"symmetric nearest-neighbour interchange (NNI/NNIA)" and `:2961` routes it to `nnAttachmentProposal`.  The
`mcmc` reading was right about the subject and wrong about the conclusion; the `marginal-likelihood` reading
was wrong about both.  ★ *Two register rows describing the same flag are a cross-check nobody was running.*

⚠ **A FALSE `why` CORRECTED IN THE SAME PASS.**  The surviving `argument-validation` row for this flag said
the class disposes of it because *"the reference validates the same argument"*.  Measured false — the
reference accepts every value.  Both rows now record this as a DELIBERATE native-stricter divergence.

### ⬜ STILL OPEN: the class is wider than this flag, and the native shares it

✔ MEASURED across the `mcmc` enum flags (`-n 3`, garbage value `banana`):

| flag | reference | native |
|---|---|---|
| `--reattach-attach` | exit 0 (coerced) | **exit 1** |
| `--bmtr-external` | exit 0 (coerced) | exit 0 (coerced) |
| `--ess-metric` | exit 0 | exit 0 |
| `--adapt-objective` | exit 0 | exit 0 |

So `--reattach-attach` is the ONLY flag where the two tiers differ, and the native carries the same
coerce-silently behaviour at its own siblings (`bmtr_external`, `adapt_objective`; `ess_metric` is validated
only when `--target-ess` is active, so its guard is unreachable otherwise).  ⇒ **not a port gap — a SHARED
defect**, and the fix is derivable rather than per-flag: the option-spec table already carries `choices` for
every enum flag, and nothing on either tier checks a value against it.  A generic spec-driven validation is
the single-source shape this estate prefers, and it would delete three hand-written coercion ternaries.

⛔ NOT done here, and it is **not** a free tidy: making the native refuse values the reference accepts
widens an existing deliberate divergence from one flag to several.  That is an owner-level call about
posture (issue-#159 says a silently-dropped flag is a defect; it does not say every typo must be fatal), so
it is recorded rather than taken.

## I-12 — the W6.B row that sat UNSIZED because its probe used owners that cannot trip it (2026-12-23)

⛔ **The second Port row in one session retired by re-measuring its own stated blocker**, and the
failure mode is the same as I-11's: an invalid probe read as the answer.

W6.B's one `Unsized` row — *an EXTENDED observed residue (IUPAC degenerate code or `*` placeholder)
composed with {flag}* — carried the note *"The refusal could not be made to FIRE"*.  The 2026-12-06
probe tried an IUPAC code with `--sample-cat` and `*` rows with `--sample-tkfdp`, found both run on
BOTH tiers at exit 0, and concluded the guard might be narrower than its message.

✔ **NEITHER OWNER CAN TRIP IT.**  The guard is `extended_leaf_obs_uncomposed_owner`, which scans
`OWNER_CAPS` for `composes_with_extended_leaf_obs: false`.  That set is exactly
**{`--sample-raser`, `--sample-raser-persite`, `--summed-out-msa`}** — cat and tkfdp both COMPOSE.
⇒ a row sat unsized for two weeks because the probe never touched a live trigger.
★ *When a refusal "cannot be made to fire", read the PREDICATE and enumerate its triggers; do not
infer the guard is dead from the owners you happened to try.*

### ✔ RE-MEASURED against the three real triggers — and it is MIRRORED, not a port gap

IUPAC-bearing protein fixture (`B`, `X`; 4 taxa, `-m lg.json`, `-n 6`, seed 42), with a CANONICAL
control of the same shape:

| owner | reference | native |
|---|---|---|
| `--sample-raser` | **crash** — `AlignSubtree returned NaN logHR (kernel bug)` | exit 1, named refusal |
| `--sample-raser-persite` | **crash** — `BranchSliding returned NaN logAccept` | exit 1, named refusal |
| `--summed-out-msa` | **crash** — `makeTKFLogLikelihood … override returned NaN` | exit 1, named refusal |
| *all three, CANONICAL control* | exit 0 | exit 0, **BYTE-IDENTICAL** |

★ **The control is what makes this a measurement rather than a broken fixture**: with the two
degenerate residues made canonical, every one of the three runs clean and agrees cross-tier, so the
only thing the IUPAC fixture changes is the degenerate residue itself.

⇒ the composition is broken on **BOTH** tiers — the reference fails with an UNCAUGHT exception and a
Node stack trace, and its own message calls it a *kernel bug* — while the native declines by name in
one line.  That is the `--weight-timevalid-slide` shape: a mirrored decline where the native is the
better tier.  **RE-CLASSED `port` (Unsized) → `mirrored-refusal`; `port` 31 → 30**, and
`UNSIZED_PORT_ROWS` is now EMPTY, which is the self-emptying escape list working as designed.

⚠ **This does NOT close W6.A-19.**  `uses_extended` being read by one of five consumers is the
FAITHFULNESS half and is still open; what this row stops claiming is that a CAPABILITY is owed.

⬜ **A reference defect is recorded here and not filed separately**: an extended observed residue
with any of the three owners produces NaN in the TS kernel rather than a diagnosis.  It is the same
architectural gap the native's refusal already states (the owner peels over an m·A compound alphabet
while the observation table is built over the BASE alphabet), so it needs no independent
investigation — but anyone who "fixes" the native refusal should know the reference cannot run it.

## I-13 — how to re-measure a Port row, and the FIVE ways the probe goes wrong (2026-12-23)

⛔ **Two of the first two W6.B Port rows re-measured this session were MISCLASSIFIED** (I-11, I-12),
and in both the code was fine — the REGISTER was wrong, because the probe behind its sizing never
touched the subject.  Re-measuring the rest produced the same failure modes repeatedly, including in
probes I wrote myself *while correcting the earlier ones*.  This row is the checklist, because the
next person will hit all five.

**THE QUESTION a Port row claims to answer** is not "does the reference accept this flag?" but
**"does the reference DO what the flag asks?"**  Exit 0 is not evidence; a changed answer is.

| # | failure mode | the tell | the control that settles it |
|---|---|---|---|
| 1 | **The flag is accepted and not HONOURED** | exit 0, output identical to the no-flag run | a GARBAGE value for the same flag.  If it behaves identically, the flag is coerced, not implemented (I-11) |
| 2 | **The probe cannot reach the guard** | the refusal "cannot be made to fire" | read the PREDICATE and enumerate its triggers; do not infer from the owners you happened to try (I-12) |
| 3 | **A COMPANION flag is attributed to the subject** | "changes output" for a probe that also added `--gtr` / `--summed-out-msa` | the baseline must be the same argv MINUS ONLY the flag under test |
| 4 | **An unrelated precondition refuses first** | the reference refuses, so it looks mirrored | read the MESSAGE.  `--sample-site-omega` needs a CODON model; `--sample-tkfdp` needs a PROFILE-MIXTURE model — neither refusal is about the composition |
| 5 | **The scale cannot express the effect** | INERT | run past the feature's own threshold.  `--adapt-weights` first acts at iteration 100; the attach policy first separates at n=60 on `test.stk` (n=40 shows nothing) |

★ **Modes 3, 4 and 5 all produce a CONFIDENT WRONG ANSWER rather than an error**, which is why a
sizing derived from one survives review: the row reads as measured.

### The sweep's own corrections, recorded as instances

- ✔ `--final-target <same model>` and `--align-aux uniform` were first probed against a BARE
  baseline while supplying `--gtr` / `--summed-out-msa` — mode 3, so "changes output" was the
  companion's effect.
- ✔ `--rate4site × --sample-site-omega` reads as a mirrored refusal; the reference's message is
  *"requires a 61-codon substitution model … the loaded model has 20 states"* — mode 4.  Re-probe
  with an owner the model supports (`--sample-cat`) or with `ecm-rest.json`.
- ✔ `--weight-tkfdp-topology`, `--tkfdp-realign`, `--tkfdp-anneal-rungs` all read INERT with the
  NATIVE also at exit 0 — mode 2: none of their refusals can fire without `--sample-tkfdp` active,
  so the probe measured a no-op on both tiers.
- ✔ `--s-coup`, `--ladder-coup`, `--rung-concurrency`, `--chains`, `--asdsf`,
  `--shared-topology-moves` read INERT without their companion (`--replica`, `--auto`,
  `--shared-tree`) — mode 2 again.  ⚠ Worth noting separately: the native REFUSES several of these
  while the reference runs them as NO-OPS.  Refusing a no-op is the `--family-workers` shape, which
  was resolved by HONOURING it serially rather than refusing, and these rows should be re-examined
  against that precedent.

### ⚠ THE REGISTER IS NOT UNRELIABLE — two rows were wrong, and several are exemplary

Recording this so the taxonomy above is not read as a verdict on the whole artifact.  The
`--adapt-weights` row is the counter-example: its source comment names the exact trace iteration at
which each untracked move diverges (`--weight-slide-node` 114, `--weight-spra` 104,
`--weight-slice-branch` 101, `--weight-batch-reattach` 127), records that each `-o` differs and is
non-vacuous with the reference's own adaptation report quoted, and DERIVES its predicate from the
same `tracked` table the engine uses so the two cannot drift.  That is a measured row, and
re-measuring it would be waste.  ★ The distinguishing feature is not confidence or length — both bad
rows were confident — but whether the row states **what changed and where**, rather than only an exit
code.

### ✔ WHAT THE SWEEP ESTABLISHED — the rest of the sampled rows HOLD UP

After two misclassifications it was worth asking whether the register was broadly unsound.  ✔ It is
not: every other row re-measured with a VALID probe is a genuine capability gap.

| row | reference | verdict |
|---|---|---|
| `--tabulate-time-grid 1:2:5` | exit 0, changes the trace | **genuine** |
| `--auto` (and `--chains` / `--asdsf`, which refuse through it — ONE capability over three rows) | exit 0, changes the trace | **genuine** |
| `--final-target` (under `--gtr`) | exit 0, changes the trace | **genuine** |
| `--align-aux uniform` (under `--summed-out-msa`) | exit 0, changes the trace | **genuine** |
| `--target-ess` (under `--replica`) | exit 0, changes the trace | **genuine** |
| `--rung-concurrency 2` (under `--replica`) | exit 0, changes the trace, DETERMINISTIC | **genuine** — see below |
| `--rate4site` × a per-column owner | exit 0; writes all three sidecars | **genuine** — the effect is the SINK |
| `--adapt-weights` × an untracked move | already measured in-source | **genuine** |

- **★ `--rate4site` is the clearest case of mode 5 in the sweep.**  Against the TRACE it reads INERT
  under every owner — correctly, because it is a READOUT.  ✔ The reference WRITES
  `.rate4site{,-lo,-hi}.tsv` under `--sample-cat` (13 distinct rates, zero NaN) where the no-flag
  baseline writes none.  A trace comparison is the wrong instrument for a sink flag, exactly as E-0e
  warned for `--nn-log-trajectories`.
- **★★ `--rung-concurrency` CANNOT BE FAKED SERIALLY, and that distinguishes it from
  `--family-workers`.**  ✔ MEASURED: the reference's parallel-rung path is DETERMINISTIC (two runs,
  identical digest `e1891502c7ef84bb`) and DIFFERS from the serial path (`61d7337875378461`).
  ⇒ a user asking for parallel rungs gets a specific reproducible chain the native cannot produce.
  ⛔ `--family-workers` was resolved by HONOURING it serially precisely because `family_seed` makes
  each family's stream independent of scheduling, so the answer could not move; here the rung
  scheduling reaches the swap/rng stream and the answer does.  **Do not reach for the
  `--family-workers` precedent on this row** — it is the opposite case.

### ✔ THE REMAINING FIVE, RE-PROBED WITH THEIR COMPANIONS (2026-12-23) — and a SIXTH tell

All five were re-run with `--sample-tkfdp` + `lg-c10.json` (and `--replica --rungs 2` where the
flag's own name says "rungs"), against a baseline differing ONLY in the flag under test:

| row | reference | verdict |
|---|---|---|
| `--weight-tkfdp-topology` | exit 0, changes the trace | **genuine** |
| `--tkfdp-realign` | exit 0, changes the trace | **genuine** |
| `--s-coup` | exit 0, trace INERT at n=120 | **genuine** — see below |
| `--ladder-coup` (per-rung list) | exit 0, trace INERT at n=120 | **genuine** — see below |
| `--tkfdp-anneal-rungs` (with `--replica`) | exit 0, trace INERT at n=120 | **genuine** — see below |

⛔⛔ **A SIXTH WAY THE PROBE LIES, and it is the one that would have retired three rows wrongly:
INERT OUTPUT IS NOT A SILENT DROP WHEN THE REFERENCE SAYS IT ENABLED THE THING.**  The three
"inert" rows above read exactly like I-11's `nn` — exit 0, output identical to the baseline — and on
that reading they would have been re-classed as non-capabilities.  ✔ The reference's OWN STDERR
refutes it, verbatim:

```
  --s-coup 0.5          ... coupling axis ON (T_coup 2^(0.5·c))
  --ladder-coup 1.0,1.2 ... coupling axis ON (T_coup [1, 1.2])
  --tkfdp-anneal-rungs 2  Note: ... enables the DB-validated DP-6b annealed
                          column-changing repair (EXPERIMENTAL; perf-unoptimized)
```

⇒ the flags ARE read and the axes ARE enabled; what is inert is the COLD RUNG'S TRACE, because
`0↔1` swap acceptance is **67 % with and without** the flag — a tempering axis reaches the cold
chain only through ACCEPTED SWAPS, and an unchanged swap rate leaves the cold trace untouched.
★ **The tell is free and should be the FIRST check on any "inert" reading: does the reference's own
report say it turned the feature on?**  A silently-dropped flag (I-11) prints nothing; an honoured
one that happens not to move this instrument announces itself.

⚠ ⇒ the right instrument for a tempering axis is the HOT rung, or a chain long enough for the
coupling to propagate through a swap — NOT the cold `-o`/`--trace`.  That measurement is named and
NOT taken; all three rows stand as genuine, with their effect on the cold chain unquantified.

## I-14 — a NON-REVERSIBLE model file PANICS the native binary (exit 101) where the reference runs (2026-12-25)

**Found incidentally**, while building a second substitution model to probe the
`--final-target × {--gtr, --gamma, --invariable}` row.  My first alternative model was built by
taking `sqrt` of each `subrate` entry, which destroys detailed balance — an **invalid probe**, and it
read as an answer until the control caught it.  The invalidity is what exposed this.

### ✔ MEASURED, and it is OWNER-INDEPENDENT

A model JSON whose `subrate` does not satisfy `π_i Q_ij = π_j Q_ji` (here
`max |S_ij − S_ji| = 6.882e-01`, against the native's `1e-6·scale` threshold):

```text
  slot                         reference   native
  -m <nonreversible.json>      exit 0      exit 101  PANIC  matexp.rs:110
  --final-target <same>        exit 0      exit 101  PANIC  matexp.rs:110
```

So it is reachable from a plain `mcmc -m <model.json>` — no flag needed.  Nothing validates a model
file's reversibility on either tier, so a hand-edited or generated model trips it.

### ★ The assert's DIAGNOSIS is right; its PRESENTATION is the defect

`ReversibleExp: Q is not reversible w.r.t. pi … the reversible eigensolver would silently
force-symmetrise it into a WRONG exp(Q*t).`  That is a correct and valuable thing to detect — the
failure it prevents is a silently wrong answer.  What is wrong is that it reaches the user as a raw
panic with a backtrace note, which this binary's own discipline refuses (*"a raw panic behind a CLI
flag"*, the `simulate` precedent).

### ⬜ THE OPEN QUESTION, deliberately NOT guessed — it decides refuse-vs-support

Converting the panic to a named `die()` would make the native REFUSE what the reference RUNS, i.e. a
declared narrowing under **D-C**, which needs a measured reason.  The reason would be *"the reference
silently force-symmetrises"* — and that is **NOT established**:

```text
  reference, substitution-bearing fixture, per-iteration logL
  iter   alt (non-reversible)   sym (force-symmetrised)   base (lg.json)
   1     -222.06251782872607    -222.06251782872607       -222.06251782872607
   2     -222.06251782872607    -222.06251782872607       -194.380470916234
   8     -196.5132621364848     -197.07962427740947       -129.13838823215622
  alt == sym on 7 of 10 rows;  alt == base on 1 of 10
```

`alt` and `base` diverge from iteration 2, so the fixture DOES see the substitution model.  `alt` and
`sym` agree for seven iterations and then diverge — consistent with the LIKELIHOOD being
force-symmetrised while the align PROPOSAL path reads the raw `Q` (so the chains eventually separate
on a flipped accept), but **that is a reading, not a measurement.**  Settling it needs the reference's
`exp(Q·t)` for a non-reversible `Q` compared against an independent Padé evaluation — the
`\secref{...}` absolute-oracle shape, not a differential one, since both tiers would share any
force-symmetrisation that lives in the shared kernel.

⇒ **Recorded, not fixed.**  A refusal on an unsettled premise is the thing this register exists to
prevent; a panic is bad but a narrowing justified by a false claim about the other tier is worse
(the `--max-branch-length` and `--weight-timevalid-slide` precedents, where a refusal asserted a
false fact about the reference and sent the next reader to work that did not exist).

### ★★ AND A REUSABLE GATE-BLINDNESS FACT, measured three times over

**The trace's FIRST row logL is MODEL-INDEPENDENT.**  Three different substitution models — `lg.json`,
a non-reversible variant, and its force-symmetrised twin — all report
`-222.06251782872607` at iteration 1, and differ from iteration 2.  ⇒ a probe that reads only the
first trace row is blind to the substitution model entirely, and will report two different models as
agreeing.  I hit this twice in one sitting: once on a fixture whose leaves differed only by GAPS (no
substitutions to score at all), and again on a substitution-bearing fixture, where only the CONTROL
(`alt` vs `base`) showed the first row was the problem rather than the fixture.

### I-21 — `--trait-ctmc` × a both-factor owner: the dropped factor is MEASURED, not inferred — **CLOSED the same day** (2026-12-27)

★★ **The W6.B row carried this mechanism as an explicit HYPOTHESIS** — *"consistent with, not proven;
the exact decomposition is what the port owes"*.  ✔ It is now measured, and the measurement is decisive
for a reason that needed no trait-parameter bookkeeping at all.

✔ **MEASURED at the INITIAL state, with both guards lifted** (the CLI `die` and the two
`composes_with_trait: false` rows), 4-taxon protein, `-n 2 -s 1`, reading trace row 1:

```text
                                   native            reference          offset
  --mixdom --trait-ctmc        -168.80799329002153  -171.58795593319385  -2.77996264317232
  --summed-out-msa --trait-ctmc -198.58575408715032 -201.36571673032265  -2.77996264317233
```

★ **TWO COMPLETELY DIFFERENT OWNER TARGETS DIFFER FROM THEIR REFERENCES BY THE SAME CONSTANT TO 1e-14.**
That can only be a shared ADDITIVE factor that neither carries — no per-owner arithmetic error produces
the same number in two unrelated target functions.  ✔ The magnitude is a trait log-likelihood: a
`--trait-ctmc`-only run gives `trait = -2.72771` at its own parameter draw (`-172.06491625437795`
against a base `-169.33720776553616`), and the ~0.05 gap from `-2.77996` is a DIFFERENT DRAW, since the
owner's own rng consumption shifts the trait seeding.  ⚠ Recorded as what it is: the cross-owner
identity is the proof, the trait-only run is corroboration.

⛔ **AND THE SECOND HALF IS CONFIRMED BY READING, not inferred.**  The trait term-op arms (104-107)
compute `new_ll` via `engine_likelihood` — the additive `logSub + logIndel + logTrait` sum — and write
`*cur_ll = new_ll` on accept.  So even a correctly folded owner target would be CLOBBERED by the first
accepted trait move.  Both halves of the row's claim hold.

⬜ **WHAT THE PORT NEEDS IS NOW SIZED, and it is larger than "fold a term":**
1. fold `trait_log_likelihood` into `summed_out_target` and `mixdom_target` — the two single dispatch
   points created 2026-12-27, which is what makes (1) cheap;
2. give the trait arms a CURRENT-TARGET dispatch.  ⛔ `recompute_cur_ll` cannot serve: it is ALSO
   `engine_likelihood`, which is exactly why `run.rs` carries explicit per-owner re-scores today.  This
   is the part that makes the increment M-to-L rather than S;
3. thread `trait_ref` through the two realign folds, whose literal `None` is sound ONLY while this
   refusal stands — a fact already recorded at those sites.

⚠ **NOT attempted in the same session as the measurement**, deliberately: a wrong-target regression in
a both-factor owner is the silent-wrong-answer class this estate spends most of its gate budget on, and
the fix needs its own cross-tier verification on three owners.  Both perturbed guards were restored
**byte-exact** (`sha256sum -c` OK on each) and the working tree verified clean before anything shipped.

★★ **CLOSED 2026-12-27, the same day it was measured.**  The fix is the three steps this row sized,
and the sizing held — step 2 was the hard one.

✔ **MEASURED: 10 of 10 cross-tier cuts byte-identical on the per-iteration TRACE *and* `-o`**
(`--mixdom` / `--sample-mixdom` / `--summed-out-msa` over {120, 200} iterations and 4 seeds, plus a
realign-heavy cut and a trait-move-forced cut for each owner), where the SAME configurations sat a
constant 2.78 nat apart before.  ★ Strongly NON-VACUOUS, read off the reference's own acceptance
table: all THREE trait arms fire in EVERY cut (exch 2-24, freq 5-42, rate 5-28 accepted) and REJECT as
well as accept (7/8, 28/34, 38/40), so the accept ratio is genuinely evaluated rather than a
100%-accept no-op; the realign folds run at 12-19 alignSubtree / 17-34 alignBranch / 16-39 alignNode.

✔ **BYTE-NEUTRAL for every non-trait run, MEASURED not argued: 15 of 15** configurations identical to
the pre-change binary on `-o`, the full `--trace --thinning 1`, stdout, stderr AND the exit code —
including the two owners' realign-heavy cuts (46-91 distinct logL, so the edited folds really ran).  ★ PLUS a
SECOND, different claim: **4 of 4 `--trait-ctmc` configurations WITHOUT a both-factor owner** (bare,
trait-moves-forced, × `--sample-cat`, × `--gtr`) are byte-identical too — which is what proves
`chain_target`'s fall-through arm IS the `engine_likelihood` call it replaced, argument for argument,
on a chain where the trait factor is LIVE rather than absent.

⛔⛔ **THE SUBTLE PART IS A SPLIT INSIDE THE REALIGN FOLD, AND IT WAS READ OFF THE REFERENCE RATHER
THAN INFERRED.**  The fold has TWO base evaluations and the trait factor belongs to exactly ONE:
- the KERNEL's decoupled base DOES carry it — `stripFactorOverrides` (`ts/mcmc-runner.ts:2269`) deletes
  ONLY the keys a term names in `realignDecoupledFactors`, and MixDom names the sub + indel channels
  alone (`ts/indel-ordering.ts:344`), so the `'trait-ctmc'` override SURVIVES the decoupling.  It
  cancels ANALYTICALLY across the pair and NOT in f64 (a shared addend moves the fold SEED — the
  Class-E shape), so it is folded at the reference's position rather than dropped as "constant";
- the HOOK's `baseOwnedLL` must NOT — it is `makeTKFLogLikelihoodComponents` (`ts/indel-ordering.ts:334`)
  = `{logIndel, logSub}` only, because `los` is the OWNER's two factors minus their base.

⚠ **AND THE `*cur_ll` SHORTCUT IS RETIRED IN BOTH FOLDS.**  `ts/indel-ordering.ts:351` RECOMPUTES
`orderedLogLik` on the old history rather than reading `currentLL`; the shortcut was exact only while
`cur_ll` WAS the bare owner forward, and once the target carries the trait term it is a different
quantity.  A `cur_ll - trait` reconstruction would be a float subtraction the reference never performs.

★★ **A DESIGN FLAW THE LIFT EXPOSED, and it is the part worth carrying forward: `composes_with_trait`
was doing DOUBLE DUTY.**  It meant both *"refuse the trait composition"* AND *"this owner's carried
target is not an `engine_likelihood` call"*, and TWO censuses were deriving the second meaning from the
first — including the both-factor tempering census shipped hours earlier the same day.  Flipping the bit
to `true` would have EMPTIED their populations.  ✔ It failed LOUDLY rather than going quiet, because the
census compares the two lists as SETS in both directions; a count-based check would have gone silent.
⇒ the structural fact is split out as `OwnerCaps::owns_both_factors`, and both censuses derive from it.

★ **THE GUARD THAT REPLACES THE REFUSAL CATCHES THE SHAPE, NOT THE INSTANCE.**
`every_both_factor_owner_has_an_arm_in_chain_target` reads `chain_target`'s own BRACE-MATCHED body and
fails BY NAME when a both-factor owner has no dispatch arm — which is exactly how a future owner would
re-introduce I-21, since the fall-through is `engine_likelihood`.  ✔ Proven to bite (removing the mixdom
arm fails it naming the owner and the missing target), source restored byte-exact.

⚠ **STILL OPEN, named rather than implied:** `composes_with_trait` is now `true` for all 15 rows, so the
CLI `die` it drives is UNREACHABLE.  It is KEPT (it mirrors a live engine assert, and a future owner may
genuinely be unable to carry the term) with its membership PINNED EMPTY, and the register row is
re-classed `Port` → `CompositionGuard` — `port` **18 → 17**.  Deleting the bit outright would touch
`CAPABILITY_MIRRORS`, a presence census and a unit test; that tidy-up is its own increment.

### I-23 — `--summed-out-msa × --sample-cmixture`: the panic is gone, an 85-nat TARGET divergence is not

**Opened 2026-12-27**, by re-measuring the row's own recorded blocker before acting on it.

⛔ The register said *"the native PANICS at `engine/align/moves.rs:744` (exit 101) while the reference runs
CLEAN"* — itself a 2026-12-25 correction of a still earlier claim. ✔ **MEASURED with the guard lifted: the
native now RUNS.** Exit 0, a written trace, 7 distinct logL at `n=20` and 19 at `n=60`. An intervening
increment closed the panic; **which one is NOT established** (the B3 proposal-space work and this session's
nine-site target-factor fix are the candidates).

✔ **What survives is a WRONG VALUE, not a crash**, and it is at the INITIAL state:

| trace row 1 | native | reference |
|---|---|---|
| `log_likelihood` | −239.01808663142052 | −324.11820116343995 |
| `tree_height` | 0.29405142593494976 | **identical** |
| `total_tree_length` | 0.5881028518698995 | **identical** |
| `alignment_length` | 40 | **identical** |

★ Every structural column identical while the score differs by **85.10 nat** is the carried-likelihood
signature this estate has now used three times — *the same state scored differently*. At ROW 1 it is
stronger than that: the two tiers disagree about the TARGET before any move has been proposed, so no
proposal, rng-phase or accept explanation can apply.

⚠ **THE MECHANISM IS A HYPOTHESIS, NOT A MEASUREMENT.** `summed_out_ell` and `summed_out_aux_total_mode`
each take a single `(q, pi)`; a C-mixture's loader returns a **PLACEHOLDER ZERO q** (its own comment says
so), while the reference folds the mixture into `params.sub` as a BLOCKY matrix — cmixture is
`folded-exclusive`, so TS's override-ownership check never fires and its summed-out target sees the real
per-class generator.

⛔ **The obvious fix is barred by this project's own rule.** Passing the blocky generator would mean
assembling the full `(C·A)²` exponential, which `BlockyRateMatrix must stay sparse` forbids by name. So the
auxiliary would need PER-CLASS handling — plausibly new machinery rather than a rethread, which would make
the row **L rather than M**. ⚠ Re-size it only after measuring where the per-class work actually falls;
this paragraph is a reading.

### I-22 — `sliceBranch` is blind to a `--final-target` override (REFERENCE defect, GitHub #77)

**Opened 2026-12-27**, while lifting `--final-target × --gamma/--invariable`.

`ts/factor-registry.ts:32-35` documents the mechanism and the consequence in its own words — *"`sliceBranch`
is blind to overrides — `sliceBranchMoveProposal` takes no `TargetConfig` … a WRONG STATIONARY LAW, not a
rejected proposal"* — and `:74` unions `disablesMoves: ['sliceBranch']` into every `override-single-class`
FACTOR PLUGIN. ⛔ A `--final-target` swap model is a `PluggableFinalTarget`, not a plugin, so the rule never
reaches it, even though `finalTargetToFactorOverrides` turns it into exactly such an override.

✔ **MEASURED** (4-taxon protein, `-m lg --final-target <reversible alt>`, `--weight-slice-branch 1`, every
other structural mover zeroed, 120 iterations, seed 42):

| configuration | verdict | detail |
|---|---|---|
| `--final-target` only | agrees cross-tier | 35 distinct logL |
| `--final-target --invariable` | agrees | 34 distinct logL |
| `--final-target --gamma 4` | **differs** | 40.6 nat at iteration 1 |

★ The attribution is clean: specific to `--gamma`, not to `--final-target` or `sliceBranch` alone.

**Disposition — REFUSED natively, not matched.** The native's `slice_branch_move` peels `spaces.target()`,
so its slice density IS its target; matching the reference would mean sampling a law the reference's own
registry documents as wrong. The `--beta-power × --summed-out-msa` precedent. ⚠ `--weight-slice-branch`
defaults to 0, so this narrows an explicit opt-in only. `native-cli-final-target-mixture.test.ts` PINS the
reference's current behaviour, so the cell goes red the day it is fixed and the narrowing is lifted
deliberately rather than drifting.

### I-20 — `--replica` × a nonzero `--burn-in` writes an almost EMPTY trace natively (2026-12-27)

⛔ **PRE-EXISTING, Mode-1-reachable, and found as a CONTROL rather than as the subject.**  It surfaced
while classifying a `--time-tree --yule --replica -b 200` divergence: the control that settles whether a
dated result is dated-specific is the same run WITHOUT `--time-tree`, and that control diverges too.

✔ **MEASURED**, `--replica --rungs 3 --swap-interval 120 -n 360 -b 200`, no dated flags at all:

```text
  native   trace rows = 1   (the header alone)
  reference trace rows = 161  (= 360 − 200 + 1, exactly the post-burn-in records)
  -o                       SAME
```

★ `-o` being SAME is what localises it: the CHAIN agrees and only the READOUT differs.  The mechanism is
that the native applies the burn-in PER BLOCK — each replica block runs from iteration 0 with
`cfg.n = swap_interval` — so a burn-in of 200 exceeds every 120-iteration block and burns all of it.  The
burn-in is a RUN-coordinate quantity; the cold-rung accumulator already shifts the thinned indices into
run coordinates (`cold.thinned_iters.extend(... + total)`), and the burn-in cut does not follow.

⚠ **CONTROL**: the same argv WITHOUT `-b` is byte-identical (361 rows both tiers), so the defect is
isolated to the burn-in and is not a general `--replica` trace divergence.

⬜ **NOT FIXED HERE, and deliberately so.**  It is pre-existing, it belongs to the replica READOUT layer
rather than to the dated carry that increment was about, and fixing it re-baselines every
`--replica -b` trace.  ⚠ It is also UNGATED: no suite passes `-b` under `--replica`, which is why it
survived — the same gate-shaped hole this register keeps recording.

### I-19 — `--summed-out-msa` × a TEMPERED target: the REFERENCE's alignment auxiliary is not normalised (GitHub #76, 2026-12-27)

⛔⛔ **MEASURED REFERENCE DEFECT, not a port gap — and it was found by fixing the four NATIVE defects
first and then having nothing left to blame.**  `--summed-out-msa` under `--replica` (hot rungs) or
`--beta-power != 1` makes the reference report `log q(a | x, y)` of **+60.22 / +89.66 / +103.80** —
a log-CONDITIONAL above zero.  Both compositions are REFUSED natively, by name, citing issue #76.

**MECHANISM, two individually-correct facts that are jointly wrong.**  `TKF92JointPairHMM` tempers
its substitution EMISSIONS by `T_sub` (`ts/tkf.ts:1264-1276`), so the auxiliary's NUMERATOR
`logPairAlignProb` is tempered.  `withAncestralSeqs`'s `cacheFor(p)` is keyed on **`params.sub`
object identity** and `AlignmentAuxiliaryForwardCache` stores the `params` object it was built with
(`ts/alignment-auxiliary.ts:182-197`), and tempering does NOT change `params.sub` — so ONE cache,
built by the first (untempered) evaluation, serves every rung and the DENOMINATOR is never tempered.
`logTkf92AlignmentAux` returns `logJoint − logZ`, normalised against two different models.

**MEASURED** (reference instrumented at the `cacheFor` construction site and inside `logServiceA`;
`protein-clean4.stk`, `lg.json`, seed 3):

```
--replica --rungs 3 --hot-temp 4 --swap-interval 10 -n 20
  CACHEBUILD tSub=undefined            <- exactly ONE build, at the untempered initial eval
  49 evals at tSub=1, 44 at tSub=2, 40 at tSub=4
  cached=+89.66   freshNormaliser=+1.42e-14    tSub=2
  cached=+103.80  freshNormaliser=-0.0037575   tSub=2

--beta-power 0.5 -n 1   (single chain, same defect via T_sub = 1/beta)
  seq=-198.58575408715035  aux=+2.84e-14   tSub=undefined
  seq=-198.58575408715035  aux=+60.22      tSub=2      <- `seq` CONSTANT: the whole shift is the aux
```

★ `freshNormaliser` is the identical computation with the normaliser recomputed from the LIVE params
(`tkf92AlignmentAuxTotal(full, params, undefined)`); it is ≤ 0, as a conditional must be.  At
`--beta-power 0.25` the reference prints a **POSITIVE final log-likelihood (+9.4674)**.
⚠ The CONTROL is what makes this summed-out-specific: `--beta-power 0.5` is byte-identical
cross-tier for base TKF92, `--gtr` and `--sample-indel`.
⚠ `marginal-likelihood` is UNAFFECTED — it does not expose `--summed-out-msa`.

**WHY REFUSE RATHER THAN MATCH.**  The value depends on WHICH `params` object reached the memo
first, not only on the temperature, so it is not a well-defined quantity to reproduce.  Same
disposition as `marginal-likelihood --bmtr-defer-pendant` (#72).
⚠ The `--beta-power` half is a **NEW NARROWING** of a composition both tiers previously RAN; it is
taken on the measured ground that the reference's answer is not a probability.  β = 1 is untouched.

**WHAT THE NATIVE SIDE GAINED ANYWAY** (four fixes, each the `--mixdom` defect one owner over, all
kept because each becomes wrong the day either refusal lifts and nothing would connect the changes):
the post-restore `cur_ll` re-score through `summed_out_target` (the shared `recompute_cur_ll()`
scores base TKF92 on the decoupled q/pi — summed-out is not a `SubOwnerRef` tag); the overlay
PRE-INSTALL before `EngineState::new` (it was re-drawn every block, burning draws the reference does
not consume); the both-factor swap-energy arm (`ell`, 0.0); and `temper_logsub` on `ell` at every
accept site.  ✔ With all four the tiers are byte-identical on the TRACE *and* `-o` at
`--hot-temp 1.0` and on THREE of the FIVE tempered cuts (⚠ **not** "four of six" — one of the six
cuts IS the untempered `--hot-temp 1.0` one, and counting it as tempered would overstate the
tempered evidence by a cut).

**STILL OWED, NAMED:** even a FIXED reference would temper the auxiliary's emissions, and
`summed_out_aux_total` builds its pair HMM at `T = 1`.  A real port gap — simply not measurable
while the reference's own value is ill-formed.

### I-18 — `--s-coup` / `--ladder-coup` are UNOBSERVABLE on every cut tried, because the chain SATURATES (2026-12-26)

⛔ **The flags are not measured useless; they are measured UNMEASURABLE.**  ✔ With
`--sample-tkfdp × --replica` live (lifted 2026-12-26) the reference PRINTS
`coupling axis ON (T_coup 2^(0.7·c))` — so the flag is read and the third tempering axis is
enabled — and yet the cold rung's TRACE and `-o` are **BYTE-IDENTICAL** with and without it:
at `--s-coup 0.7`, and again at `--s-coup 1.0 --tkfdp-sigma-h 4` (a strong Potts prior).
Cut: `lg-c10.json`, `--replica --rungs 3 --swap-interval 10 -n 40`.

★ **The acceptance table says why, and it is the `--branch-omega` vacuity class one owner over:**
`cluster.reassignColumns` **4/4**, `cluster.pottsSlide` **4/4**, swaps **0↔1 at 100 %**.
**At 100 % acceptance no tempering axis can flip a decision** — every proposal and every swap is
taken whatever the ratio — so the cut cannot express the feature however the axis behaves.
⇒ a gate written at any of these cuts would be GREEN against a completely unported axis, which is
why the row is NOT sized off these runs.

⬜ **What a sizing still needs:** a cut where the TKF-DP movers AND the 0↔1 swap are below 100 %.
At ~233 s per 40 iterations on `lg-c10` that means a HARDER FIXTURE, not a longer chain.
⚠ Raising `--weight-tkfdp-reassign` / `--tkfdp-reassign-subsample` was tried and makes BOTH tiers
dramatically slower (a probe exceeded a 600 s budget) without lowering acceptance.

⚠ The implementation half is unchanged and small: `tkfdp_sub_logl` already accumulates `f_sub` and
`f_coup` SEPARATELY and returns their sum, so exposing the pair is a line; the work is threading a
THIRD temperature axis through the rung config and the swap term.

⚠ **AND A STALE CLAIM CORRECTED IN THE SAME PASS:** the row's own `why` asserted that
`--sample-tkfdp × --replica` *"ships (2026-12-21)"*.  ✔ It did NOT — that composition stayed
REFUSED until 2026-12-26.  A register row that claims a blocker is already gone is how the next
reader sizes work against a precondition that does not hold.

### D-9 addendum (2026-12-26) — the census fired twice more, and the second one was a USER-FACING string

Two deferrals retired in one change, taking `STATED_TOTAL` **109 → 107**:

| file | was | now | what retired |
|---|---|---|---|
| `bin/evolmoves/commands/mcmc.rs` | 41 | 40 | the `--replica × --sample-mixfrag` refusal (lifted) |
| `bin/evolmoves/args.rs` | 11 | 10 | the `--checkpoint` **`--help` STRING** |

⛔ The second is the one worth recording.  `--checkpoint`'s help ended *"--partition / C-mixture /
MixFrag / trait / electric-monk chains are refused (I3b, DEFERRED-BY-NAME)"* — and every one of
those had been lifted (the first four on 2026-12-19, MixFrag on 2026-12-26).  ★ **A stale refusal in
a `--help` string is worse than one in a comment: it is the tier a user reads INSTEAD of trying the
flag**, so it does not merely mislead a maintainer, it suppresses a shipped capability at the point
of use.  ✔ The census found it only because `DEFERRED-BY-NAME` happened to appear in the sentence —
i.e. the catch was incidental, and a stale help string carrying no marker would still be invisible.
⬜ Worth considering as a follow-up: a check that no `--help` text claims a refusal the refusal
register does not carry a live row for.

### I-24. `posterior-predictive` cannot honour a SAMPLED SUBSTITUTION MIXTURE (opened 2026-12-28)

**What.**  `mcmc --samples` records each draw's model parameters as `#=GF param.<slot>` lines so
`posterior-predictive` can simulate each replicate from ITS OWN draw (issue #46).  As of 2026-12-28 the
native folds `indel.rates`, `indel.multiplier` and the `gtr.*` pair exactly, and **REFUSES BY NAME** a
trace carrying `mix.*` (site-class mixture) or `rates.*` (+Γ/+I).

**Why not fixed.**  `mix.*` folds into a BLOCKY (C·A)² C-mixture matrix and `rates.*` into a RATE
MIXTURE of rate-scaled copies; `simulate_history_capped` takes ONE dense `q_row_major`, and assembling
the blocky matrix densely is forbidden outright by [[blocky-matrix-stay-sparse]].  Closing it means
teaching the forward simulator a non-dense generator — its own increment with its own cross-tier gate.

**Reachable?**  ✔ MEASURED, yes: the native's own writer emits `rates.gammaAlpha`, `rates.gammaK` and
`rates.invariantFraction` (`--gamma 4 --weight-gamma-alpha 1`, `--invariable --weight-invariable-pinv 1`),
and `SIMULABLE_FACTOR_PLUGINS` declares `c-mixture` SIMULABLE, so such a trace is NOT tagged
`param.unsimulable`.

**⛔ Still a strict improvement on what it replaced.**  Before 2026-12-28 the native silently simulated
every replicate from the fixed `-m` model — a wrong predictive distribution with exit 0.  A named refusal
is better than that, and the refusal register carries the row (`C::Port`, size M).

### I-25. A RESUMED trace's ITERATION NUMBERING restarts — **CLOSED 2026-12-28, same day** (opened 2026-12-28)

**What.**  `mcmc --resume --trace <existing file>` now APPENDS rather than truncating (#39, fixed
2026-12-28), so the records of the run being continued survive.  But the appended rows are numbered
`(i+1)*thinning` from 1, so a resumed trace reads `1..N,1..N` rather than continuing.

**Why not fixed.**  The APPEND half is unambiguous from the fix's own diff and comment ("Opening 'w'
truncated it, so the records from the run being resumed were destroyed").  The NUMBERING half could not
be established: every TS oracle run on the available fixture crashed first on an unrelated pre-existing
CIGAR defect (`cigarTreeToHistory`: "child length 15 from CIGAR ≠ stored 14"), so the reference's
behaviour was never observed.  ⚠ Guessing it would be the "a refusal written from a doc comment is a
guess wearing a citation" error this estate recorded on 2026-12-27.

**✅ CLOSED the same day it was opened, and the blocker above was STALE.**

⛔⛔ **The recorded blocker was FIXTURE-SPECIFIC, not general.**  It said *"every TS oracle run on this
fixture crashed first on an unrelated pre-existing CIGAR defect"*.  ✔ MEASURED: TS `--resume --trace`
**completes at exit 0** on `rust/tests/golden/inputs/bd1882e6b0b1e11b/dna.sto`, the plain 4-taxon DNA
fixture already in the repo.  ⇒ the oracle existed the whole time; what was missing was trying a second
fixture.  ★ This is why the fixture corpus is the ranked-next velocity item: the blocker was an INSTRUMENT,
not the engine.

**✔ THE ORACLE, read off the reference:**
```text
  thinning 1   phase 1: 1..20      resumed: 21..40        => CONTINUOUS 1..40
  thinning 2   phase 1: 2,4,..,20  resumed: 22,24,..,40    => offset by the prior ITERATION count
```
★★ **THE THINNING-2 CUT IS WHAT PINS THE FORMULA, and a thinning-1-only gate could not have.**  At
thinning 1 several candidate rules all yield `1..40` — a plain running counter, a record-index counter and
`resume_start_iter + idx + 1` are indistinguishable there.  Only at thinning 2 do they separate.  *A cut
that cannot tell two candidate formulas apart does not pin either.*

**The fix, and WHERE it deliberately is not.**  `resume_start_iter + out.thinned_iters[i] + 1` at the
single-chain trace writer (`commands/mcmc.rs`).  ⚠ **NOT in the engine's iteration counter**: that number
feeds the adaptation boundary (the iter-99 σ-adapt), so re-basing it would move the CHAIN, where re-basing
the LABEL cannot.  The trace is a readout.  `cfg.resume_iter` already existed (set from `snap.iter`, which
the checkpoint already carried) and is 0 on a non-resume run, so the addend is provably zero there —
usize arithmetic, no float.

**✔ RESULT: the resumed trace is now BYTE-IDENTICAL cross-tier on BOTH cuts**, whole file, not just the
iteration column — and the non-resume traces are byte-identical too, confirming the offset is inert where
it should be.

⚠ The second half of the old note still stands as an OBSERVATION, not a gap: TS also stamps `traceRecords`
into each snapshot so a resume could REBUILD the pre-checkpoint rows.  The native appends instead.  Both
produce the same bytes for the append case measured here; a cut where they would differ (resuming with the
trace file ABSENT, where TS can rebuild and the native writes only the new rows) is not gated.

### I-26. The BMTR deferred-move AMORTIZATION (9.6×, DB-validated) is in NEITHER tier (opened 2026-12-28)

**What.**  A branch survey found `perf/bmtr-deferred-amortization` (one commit, `c9c5c6c7`, 2026-07-16):
the deferred reattachment move's per-move cost scaled with the number of DISTINCT candidate edges
(~N for a uniform trial set) because only the pendant Forward was GPU-batched while **two CPU peels ran
per candidate**.  The commit amortizes both, claiming **BIT-EXACT** (`deferredWeight` − true marginal
unchanged at 2.84e-14 gapped / 4.26e-14 protein) and **DB-validated** (`_stat_db_deferred_reattach` full
flux PASS 0.305/0.321/0.368).  Its two amortizations:

```text
  seqm           makeDeferredShared builds ONE contentKeyedWholeTreePeel(contracted) per MOVE; each
                 candidate's seqm becomes an O(1) wholePeel.forEdge(l,n) read-back, replacing the
                 per-distinct-edge contentKeyedEdgePeel.
  mInvisibleSub  a shared contracted Felsenstein precompute + leaf-content memo, justified by: an
                 m-absent column is provably single-sided (a residue on BOTH sides of edge (l,n) has
                 m as its MRCA => m present), so it peels identically on the contracted tree.
```

**✔ MEASURED NOT PRESENT, in either tier.**  `makeDeferredShared`, `computeLogIndelSplitDelta` and
`smide_xodds_batched` match **nothing** anywhere on this branch (`ts/`, `webgpu/`, `rust/`).  ⚠ The
supporting primitive DID land independently — `contentKeyedWholeTreePeel` is live in seven TS files and
`content_keyed_whole_tree_peel` is named in `rust/src/kernels/felsenstein_probspace.rs` — so a grep for
the peel alone reads as "present" and is **the wrong question**: what is missing is the per-move SHARING,
not the peel.

**⛔ AND THE RUST PORT FAITHFULLY REPRODUCED THE UNAMORTIZED SHAPE.**
`engine/topology/moves.rs`'s `do_candidate` closure is called once per trial from the forward loop, and
for `defer_pendant` it calls `deferred_targets` (`topology/reattach_marginal.rs:172`), which runs
`deferred_weight_prep` **TWICE** — once for `h_prime`, once for `base` — and each call builds the whole
MSA and runs a Felsenstein peel over every column.  ⇒ the native's deferred path is
`2 × O(candidates) × O(columns)` where the branch made the dominant half `O(1) × O(columns)`.

**★ A FREE, BIT-IDENTICAL HALF IS ALREADY NAMED IN THE SOURCE AND DELIBERATELY NOT TAKEN.**
`moves.rs`'s own comment says it: *"`tgt_home` depends only on `base`, so it is the SAME value for every
candidate in a direction — recomputed per candidate anyway, as TS does.  It consumes no rng and is
deterministic, so hoisting would be bit-identical; it is left per-candidate so the two tiers read the
same way."*  ⇒ that is **half the work, available for nothing**, and it is a READABILITY choice rather
than a faithfulness constraint — bit-identical means no byte gate can go red on it.  It is therefore NOT
a `FAITHFUL-NOT-OPTIMAL` member; it is a plain perf TODO that becomes takeable the moment anyone wants it.

**Why not fixed here.**  The branch's 14 files are all `ts/` + `webgpu/` + WGSL, and the TS kernel is being
retired — porting its code would be porting into the tier being deleted.  What is worth keeping is the
ALGORITHM and its justification (the single-sidedness argument above is the non-obvious part), which is
why it is recorded here rather than merged.  ⚠ **The 9.6× does NOT transfer as a figure**: it was measured
on BBS30025 (74 taxa) with the TS GPU dispatchers live (N=8 6.0→1.34 s, N=16 11.7→1.57 s, N=32 19.1→1.98 s;
cost scaling ×3.18 → ×1.48 per 4× N).  The native has a different constant and no WebGPU batching, so the
SHAPE (per-candidate → per-move) transfers and the multiplier must be re-measured.

**Recoverable at** tag `archive/perf-bmtr-amortization-2026-07` (`c9c5c6c7`, verified byte-identical to the
deleted branch tip and pushed to origin).  ⚠ Its commit message also carries two NEGATIVE findings worth not
re-deriving: raising the trial-set size N does **not** raise acceptance or topology-change rate (the g-fold
MTM Hastings cancels the extra tries), and the default **carried** external beats uniform on final logL
4/4 seeds (+400..+1100 nats) even though a frozen-alignment sweep made uniform look ~2.8× better on RF jumps.

### I-27. `--shared-topology-beta` — specified, then **PORTED the same day** (opened & CLOSED 2026-12-28)

**Why this row exists.**  The W6.B row for `--shared-topology-beta` / `--shared-topology-mtm` was
re-measured on 2026-12-28 and its stated blocker did not survive (see the `why` in `refusals.rs`).  What
follows is everything that re-measurement established, recorded **because re-deriving it is the expensive
part** — the fixture alone took three invalid probes to get right.

**✔ THE ROW IS TWO CAPABILITIES, NOT ONE.**  `--shared-topology-beta` is an assembly over primitives that
all exist; `--shared-topology-mtm > 1` is a genuinely new outer-level multiple-try move.  Sizing the pair
as one `M` is what made the row look uniform.

**✔ THE BASELINE IS AS GOOD AS IT GETS: the β = 0 corner is BYTE-IDENTICAL cross-tier.**  On a 2-family,
4-taxon DNA fixture at `--shared-topology-moves 2 --iterations 20 --seed 42`, native and reference both
report `Shared tree/param moves: 24/32 accepted (75.0%)` and **both `<out>.fam0.sto` and `<out>.fam1.sto`
are byte-identical** (246 bytes each).  ⇒ the shared-topology machinery already agrees exactly, so β is a
LOCALISED addition to the attachment draw rather than a rethread.

**✔ AND THE FIXTURE CAN EXPRESS THE MECHANISM — checked, because a gate on a fixture that cannot is
worthless.**  Reference acceptance moves **75.0 % (β=0) → 59.4 % (β=0.2)** and both family outputs differ.
⚠ **But β = 0.2 and β = 0.3 are BYTE-IDENTICAL to each other**, so on 4 taxa the candidate set is small
enough that the selection lands the same way.  ⛔ **A port that got the β SCALING wrong by a constant
factor could therefore pass a β=0.2-vs-reference gate.**  The real gate needs more taxa (more candidate
edges) so that two β values separate — that is a gate-design requirement, not a nicety.

**✔ THE FIXTURE ITSELF** (three invalid probes to get here): each `--families` file must carry its own
`#=GF NH` tree line, or the reference dies at `parseStockholm` — *"No #=GF NH line found"* — AFTER printing
its initial log-likelihood, which reads like a kernel failure and is not.

**★ THE SPECIFICATION, transcribed from the reference rather than inferred.**
Forward, in `drawSharedAttachment` (`ts/multifamily-sharedtree.ts:574`) when `dataGuidedBeta` is set:
```text
  1  jj  = uniform internal node, degree >= 3, over GetTreeNodes SORTED ascending   <- tRng draw 1
  2  xx  = uniform neighbour of jj, neighbours SORTED ascending, require >= 3       <- tRng draw 2
  3  cands    = enumerateAttachmentCandidates(refHist.tree, jj, xx, nbrs, false)
  4  fwdScores= pooledCarriedEdgeScores(matHists, paramsPerFamily, beta, jj, xx, cands)
                = per candidate, SUM_f beta * scoreCarriedEdgeSub_f, with -inf if ANY family is unscoreable
  5  selIdx   = pickProportionalLog(tRng, fwdScores)                                <- tRng draw 3
  6  logQfwd  = selectionLogQ(fwdScores, selIdx)
```
Reverse, in `proposeSharedTopologyStep` AFTER the per-family realignment:
```text
  7  m        = j            (PruneGraftAlign reuses j's index for the new midpoint)
  8  revCands = enumerateAttachmentCandidates(proposedHists[0].tree, m, x, neighboursOf(m, ...), false)
  9  revScores= pooledCarriedEdgeScores(proposedHists, paramsPerFamily, beta, m, x, revCands)
 10  revIdx   = index of the candidate whose targetBranch == makeBranchKey(i, k); REJECT if absent
 11  selHR    = selectionLogQ(revScores, revIdx) - logQfwd      (REJECT if either is non-finite)
 12  logAccept= sumPgaLogHR + logLengthCorrection + dPriorBE + dTopoPrior + selHR
```
★ The reference states why only the TARGET-selection ratio survives: *"The uniform (j,x)
node/neighbour factors cancel (SPR preserves the internal-node count and j/x degrees)"*.

**⛔⛔ THE RNG PHASE DIFFERS BETWEEN THE TWO BRANCHES, and this is the detail most likely to be missed.**
The UNIFORM branch is `nnAttachmentProposal.sample(forkRng(tRng), refHist, true)` — **one** draw from the
parent, the rest from a child — and the Rust port already does exactly that (`t_rng.fork()`, with a comment
recording that drawing directly leaves proposed counts matching while accepts diverge).  The **β branch
draws THREE times from `tRng` DIRECTLY and does not fork.**  ⇒ a β implementation that reuses the existing
`fork()` line will match on proposal counts and diverge on accepts — the signature this estate has already
recorded for a one-draw phase error.

**✔ EVERY RUST PRIMITIVE EXISTS AND WAS CHECKED FOR EQUIVALENCE, not assumed.**
```text
  CarriedClvScorer::score_edge      carried_clv.rs:786  == scoreCarriedEdgeSub: uses 0.5*l_ln as the
                                                          midpoint and carries self.l_jx as the pendant,
                                                          beta-less exactly as the TS comment describes
  enumerate_attachment_candidates   attach.rs:111       == the nniOnly:FALSE behaviour; Rust has no such
                                                          parameter because "the node-first NNI restriction
                                                          was removed in the Stage 3 reattach rewire"
  pick_proportional_log             attach.rs:188
  selection_log_q                   attach.rs:205
  the fwd+rev selection ratio       attach.rs:324/:335 and again moves.rs:905
```
⇒ what is missing is the POOLING across families — a loop — plus the reverse-candidate lookup by
`target_branch`.

**Why not implemented in the same increment** (at the time): a biased sampler is the worst class this
register can admit, so the port owed a cross-tier byte gate on a fixture where two β values actually
separate — and that fixture did not exist.

---

## ✅ PORTED 2026-12-28, and the prediction above HELD

The fixture was built (`scripts/fixtures/gen-multifamily.mjs`, corpus member 1), and the port was then
exactly what this row predicted: **an assembly, not new machinery** — one hoist, a `Σ_f` loop over the
per-family scorer Rust already had, and the forward/reverse selection ratio that two other movers already
assembled.

```text
  β = 0, 0.1, 0.2, 0.3   BYTE-IDENTICAL cross-tier on BOTH family outputs
                         all four acceptance tables matching exactly
  β = 0 surface          UNMOVED across 5 independent cuts, incl. --shared-topology-moves 0
```

★ **The 12-step transcription was worth writing down.** The RNG-phase trap it flagged is real and was
implemented from the note rather than rediscovered: the uniform branch forks once, the β branch draws
THREE times from `tRng` directly. Reusing the existing `fork()` would have matched proposal counts and
diverged on accepts.

⛔⛔ **AND THE PORT EXPOSED A READOUT BUG THAT ONLY β COULD REACH.**  The native counted only SCORED steps
as proposed, while the reference's `tProposed++` (`ts/multifamily-sharedtree.ts:410`) is OUTSIDE every
conditional. At β > 0 the native reported **19/35** against the reference's **19/40** — ACCEPTS identical,
DENOMINATOR wrong.
★ That signature is what identified it as a READOUT bug rather than a sampler bug: a self-reject skips
the accept draw while a scored reject consumes it, so had the native been self-rejecting where the
reference scored, the rng streams would have diverged and the outputs would differ — and they were
byte-identical. ⚠ The comment at the counting site asserted the opposite (*"the rate the gate reads is
the rate the reference reports"*) and had been true only while the uniform path existed, which
self-rejects on almost nothing. ⇒ the acceptance table is now asserted by the gate, because an
output-only gate was MEASURED blind to it.

**What remains** is the MTM half (`--shared-topology-mtm > 1`), which is genuinely new machinery and
stays `C::Port` at size M — and it will hit the same counting class, since it adds more self-reject arms.

### I-28. `--shared-topology-mtm > 1` — ✔ **CLOSED 2026-12-28, the same day it was opened.**  The transcription below is kept verbatim as the artifact that made it cheap (opened 2026-12-28)

★★ **CLOSED — PORTED, and the prediction in this row's own "sizing is overstated" paragraph held for the
THIRD consecutive row.**  ✔ MEASURED: **9 of 9 cross-tier cells byte-identical** on both family outputs
with matching acceptance tallies, at K ∈ {1, 2, 3, 4, 5} × β ∈ {0, 0.2, 0.5}, across 5 seeds and two move
counts — and **9 of 9 reached a DIFFERENT topology than the input**, so the move genuinely accepted in
every cell rather than merely burning draws.

★ **THE GATE THIS ROW SPECIFIED WAS RUN AND ONE OF ITS LEGS WAS MEASURABLY TOO WEAK, which is worth more
than the green.**  The row said to *"check the reference's acceptance table shows the move actually firing"*
— ⛔ but the shared-tree banner's `moves: a/b` **POOLS the rate, sweep and topology movers**, so no
acceptance table in either tier reports the topology move on its own.  And the obvious substitute — *"the
output changes with K"* — is **not proof either**: K tries consume K rng draws, so a dead MTM path that
only burned draws would separate too.  ⇒ the instrument that does work is the OUTPUT TOPOLOGY with branch
lengths and internal labels stripped, compared to the input's: only an ACCEPTED topology move can change it.
That is now the gate's non-vacuity leg.

★★ **AND THE K=1 REDUCTION IS MEASURED RATHER THAN READ — the one claim this row flagged as resting on
reading.**  ✔ The reference's `--shared-topology-mtm 1` run is BYTE-IDENTICAL to its own no-flag run, and
the native's no-flag run matches both.  ⛔ But the MECHANISM is not the one this row recorded: the
in-function `K === 1 ? deterministic` branch is **UNREACHABLE from the CLI**, because
`ts/multifamily-sharedtree.ts:401` dispatches `topologyMtmK > 1 ? MTM : Step` — **the DISPATCHER carries the
reduction, not the branch**.  ⇒ the native mirrors the dispatcher, and that is load-bearing for a second
reason this row did not name: the MTM pools pga-LAW weights where the single-try sums the pga HASTINGS
RATIO, which is the same sum in a DIFFERENT ASSOCIATION, so the reduction is exact analytically and **not
in f64**.  Unifying the two movers would re-phase K=1 *and* re-associate its fold.

⬜ **ONE GAP FOUND WHILE PORTING, NOT FIXED HERE AND NOT SILENT — see I-29**: the single-try mover omits the
reference's `isValidHistory(proposed)` check, which `topology/moves.rs` applies at the analogous point with
an explicit *"TS checks this on BOTH paths"* comment.  The MTM half carries it (it is in the reference's MTM
loop too); the single-try half still does not.

---

### I-28 (original transcription, 2026-12-28)

**Why this row exists.**  `--shared-topology-beta` shipped the same day it was specified, and the reason it
was cheap is that **I-27 wrote the assembly down step by step instead of recording a conclusion** — the
rng-phase trap it flagged cost nothing the second time.  This is the same artifact for the half that
remains, written while the reference was open rather than from memory.

**⛔ AND THE SIZING IS OVERSTATED, AS IT WAS FOR β.**  The register row calls this M on the grounds that it
is "new machinery, not an assembly".  ✔ MEASURED: **every primitive already exists.**
```text
  orient_gibbs_target               engine/topology/attach.rs:81
  PGAForwardBreakdown               all SIX fields the MTM weights need are present:
                                      log_lh_prime, log_prob_split, log_prob_sampled_paths,
                                      log_lh_history, log_prob_split_prime, log_prob_sampled_paths_prime
  prune_graft_align_forward         already the single-try's forward
  pick_proportional_log / log_sum_exp  already used by the β selection
  pooled_edge_scores                shipped with β (the selHR block is IDENTICAL under MTM)
```
⇒ what is missing is a **loop structure and two seed formulas**, not a new kernel.  ⚠ Re-size only after
the first cut compiles — but the prior should be S-to-M, and that is now the SECOND consecutive row whose
"new machinery" was assembly.

**★ THE REDUCTION THAT EXPLAINS WHY THE CURRENT NATIVE IS ALREADY CORRECT AT K = 1.**  The reference
selects deterministically when `K === 1` and **consumes NO rng draw** for the selection, so K=1 is
rng-identical to `proposeSharedTopologyStep`.  ⇒ the native's existing single-try path IS the K=1 corner,
which is why `--shared-topology-mtm 1` needs no work and why the refusal is correctly scoped to `> 1`.
⚠ Do NOT "unify" the two paths by always drawing the selection: that would re-phase K=1 and move every
shipped `--shared-tree` run.

**The forward half — K tries (`proposeSharedTopologyMTM`, `ts/multifamily-sharedtree.ts:621`).**
```text
  attachment   drawn ONCE via drawSharedAttachment  => beta COMPOSES with MTM, unchanged
  per try t    u = tRng()                                                        <- 1 draw per try
  per family   aRng = MT((aRngBase + (t*(N+1) + (f+1)) * SEED_STRIDE) >>> 0)
               ** NOTE t*(N+1) + (f+1), NOT the single-try's (f+1) **
               pruneGraftAlignForward(forkRng(aRng), i,j,x,l,n, matHists[f], l_lm, l_mx, ...)
               l_lm = u*r*l_ln ;  l_mx = r*l_jx
               logWfam = logLHPrime - logProbSplit - logProbSampledPaths     <- the pga-LAW weight,
                                                                               NOT the pga HR
  per try      logWtry = SUM_f logWfam ; a failed family or a failed sync invariant => try is null => -inf
  select       logZF = logSumExp(logWs)
               K == 1 ? deterministic (NO draw) : pickProportionalLog(tRng, logWs)   <- 1 draw if K>1
```

**The reverse half — (K−1) tries, at the SELECTED joint state.**
```text
  logWHome = SUM_f (logLHistory - logProbSplitPrime - logProbSampledPathsPrime)   <- refWs[0]
  ikKey    = makeBranchKey(i,k) ; REJECT if absent from Hp[0].branchLength
  neighboursR  built by an INLINE SCAN of Hp[0].tree for edges touching j
               ** NOT neighboursOf, and NOT sorted — the order is the tree's iteration order **
  orientedR    = orientGibbsTarget(Hp[0].tree, j, x, neighboursR, ikKey) ; null => reject
  per try tr   uR = tRng()                                                       <- 1 draw per try
  per family   aRngR = MT(((aRngBase ^ MTM_REV_BASE) + (tr*(N+1) + (f+1)) * SEED_STRIDE) >>> 0)
               ** MTM_REV_BASE = 0x5a5a5a5a — the XOR separator so a reverse trial's per-family
                  stream never collides with a forward try's **
               l_lm = uR * l_ik_f      ** NOT r-scaled: Hp[f] ALREADY carries effective lengths **
               l_mx = Hp[f].branchLength[makeBranchKey(j,x)]
               w = logLHPrime - logProbSplit - logProbSampledPaths
  logZR = logSumExp(refWs)
```

**Accept.**  `logA = (logZF − logZR) + logLengthCorrection + dPriorBE + dTopoPrior + selHR`, the four tail
terms counted ONCE (shared coordinates).  `selHR` is the β block verbatim — already implemented.

**⛔⛔ IT WILL HIT THE COUNTING CLASS THE β PORT EXPOSED.**  The MTM path adds MORE self-reject arms (a
null try, an absent `ikKey`, a null `orientedR`, a non-finite `logZF`/`logZR`), and the native counts
proposals unconditionally only since 2026-12-28.  ⇒ assert the ACCEPTANCE TABLE cross-tier, not just the
outputs: at β the accepts agreed exactly while the denominator was wrong, and an output-only gate was
MEASURED blind to it for the whole time.

**Gate.**  The 8-taxon corpus fixture (`scripts/fixtures/gen-multifamily.mjs`) with `--shared-topology-mtm`
in {1, 3} × β in {0, 0.2}: K=1 must be byte-identical to the NON-MTM run (the reduction above), and K=3
must be byte-identical cross-tier. ⚠ Check the reference's acceptance table shows the move actually
firing before reading any green as meaningful.

### ✅ I-29 CLOSED 2026-12-29 — the check is in, byte-neutral across 24 A/B configs, and fired 0 times in 2,300 evaluations

**✔ FIXED.** `engine_shared_topology_step` now carries the reference's validity half beside its finiteness
one, matching the MTM sibling.  The row's own gate was run verbatim: **24 of 24 configurations byte-identical
to the pre-change binary** (5 seeds × 4 move counts, β = 0.2/0.5, a 300-iteration run, and a `nostree`
control) on every family output, `-o`, stdout, stderr and exit code; `native-cli-shared-topology` +
`native-cli-shared-tree` **29/29**.

**★★ AND THE INSTRUMENTED MEASUREMENT SAYS MORE THAN THE A/B COULD.**  A temporary counter on the new arm,
across 35 runs (7 seeds × 5 move counts × 200 iterations) plus five degenerate/capped probes:
```text
  validity half EVALUATED      2,300
  validity half FIRED              0
  finiteness half FIRED           42   <- under --max-seq-length 3 (32) and --band-width 1 (10)
```
⇒ byte-neutrality is explained by *the new half never firing*, NOT by the reject arm being dead — the arm
is demonstrably live, which makes the 0 mean more than it otherwise would.  ⚠ It is still **0 at N**, never
*unreachable*: no fixture here produced a structurally invalid proposal, and a corpus that has never produced
one cannot certify that none exists ([[a-null-measurement-proves-less-than-you-think]]).

**⛔⛔ THE PORT'S SHORT-CIRCUIT ORDER IS REVERSED FROM THE REFERENCE'S, AND THAT IS NOW SAID IN THE SOURCE
RATHER THAN LEFT TO READ AS A TRANSCRIPTION.**  The reference tests validity FIRST
(`!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)`); the port tests finiteness first, because when
`bd.valid` is false `pga` is `NEG_INF` and `||` must stop before `is_valid_history` reads a `h_prime` an
invalid breakdown need not have populated.  Both arms reject and the predicate is pure, so no trajectory
differs — but ✔ MEASURED, the order has an OBSERVABLE consequence: under `--max-seq-length 3` the validity
half is consulted **0** times against 32 finiteness rejections.  ⇒ if a length-capped run were ever the
configuration producing invalid histories, this check would not be what caught it.  Found only because the
counter separated *evaluated* from *fired* instead of counting rejections.

**⚠ AND MY OWN A/B HARNESS REPORTED 23 of 24 DIFFER FIRST — the SAME CLASS as the MTM A/B's false DIFFER,
re-introduced.**  The output glob `$oa*` swept in the harness's own `.err`/`.out` logs, which embed the
`a-`/`b-` tagged output path, so they differed by construction.  ★ The `nostree` control is what exposed it
(a run not touching the changed code cannot legitimately differ) — the same tell as last time.  ⇒ fixed
STRUCTURALLY rather than by widening the normaliser: outputs now live in `$D/out` and logs in `$D/log`, so a
prefix glob **cannot reach a log**.  *Last time the lesson was “an existence guard on one compare is not an
existence guard on the probe”; the sharper form is **never glob a prefix your harness also writes logs
under**.*

---

#### The original row, kept for its transcription trail

### I-29. The shared-topology single-try mover omits the reference's `isValidHistory` check (opened 2026-12-28)

**Found while porting the MTM half (I-28), by transcribing the reference's forward loop line by line.**

⛔ **THE REFERENCE CHECKS IT AND THE NATIVE SINGLE-TRY DOES NOT.**
```text
  ts/multifamily-sharedtree.ts:515   if (!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)) return reject;
  rust .../shared_topology.rs        if !pga.is_finite() { return reject(n); }      <- the validity half is ABSENT
```
⇒ a proposed history that fails structural validation is **accepted natively and rejected by the
reference**: a silent divergence, not a crash.

★ **IT IS NOT A MISSING FUNCTION — the port has one and uses it elsewhere.**
`engine/history.rs:456` `is_valid_history` is live at `topology/moves.rs:666` and `:1298`, and the second
of those carries the comment *"TS checks `isValidHistory(hPrime)` on BOTH paths at this point"*.  ⇒ this is
the hand-spelling/omission class: the same guard, applied in one mover and skipped in its sibling.

⚠ **AND A GREP NEARLY MISSED THE EVIDENCE.**  `grep -rn "is_valid_history(" rust/src/ | head -10` shows
**only `history.rs` test call sites** — because `history.rs` sorts first and has more than ten matches, so
`head` truncated the two production sites away.  ⇒ *do not `head` a grep whose completeness is the
question*; it is the [[a-silent-gate-is-not-a-passing-gate]] shape in a shell pipeline.

**⬜ NOT FIXED HERE, deliberately.**  The MTM half carries the check (it is in the reference's MTM loop),
so the new code is faithful.  Adding it to the SHIPPED single-try path is a reject arm on a byte-gated
mover: it cannot move a float, only convert an accept into a reject, so it is byte-neutral **iff it never
fires** — which has to be MEASURED across the existing cross-tier cuts rather than argued, and that
measurement is its own increment.  ⚠ Do not read "byte-neutral in the cuts we have" as "unreachable": the
cuts are 8- and 5-taxon DNA fixtures, and an invalid proposal is exactly the kind of thing a fixture that
has never produced one cannot certify.

**Gate it would owe:** the existing `native-cli-shared-topology` + `native-cli-shared-tree` sweeps re-run
after adding the check, asserting byte-identity to the pre-change binary; plus, if a fixture can be found
that makes the check FIRE, a cross-tier cell proving both tiers then reject.

### ✅ I-30 PARTLY CLOSED 2026-12-29 — the census now reads BOTH help channels; the codegen half stays open

**✔ THE "CHEAP INTERIM" THIS ROW NAMED AS THE BETTER OF ITS TWO OPTIONS IS DONE.**
`no_help_string_claims_a_flag_is_unavailable_unless_a_refusal_names_it` now scans
`cli/options_spec_table.rs`'s 484 `(cli_flag, help)` pairs alongside `args.rs`'s doc comments, against ONE
shared `NARROWING_CLAIMS` list (hoisted out of the first loop — a second copy is how the two halves would
come to disagree about what a narrowing claim even is).  Channel two has its OWN non-vacuity floor
(`> 400` pairs) rather than sharing channel one's, because the two scans key on completely different idioms
and a reformat of either would otherwise leave the other's floor perfectly satisfied.

**✔ PROVEN IN BOTH DIRECTIONS, and the second is the one that matters.**
```text
  claim --shared-tree unavailable in the WEB help (it RUNS, measured)   -> RED, naming --shared-tree
  claim --asdsf      unavailable in the WEB help (a DECLARED DROP with  -> GREEN
                     a live refusal naming it)
```
★ A guard that fires on CORRECT help is a guard somebody switches off, so the negative case is not
decoration.  The source was restored byte-exact afterwards (`sha256sum -c` OK).

**⛔⛔ AND THE FLOOR CAUGHT MY OWN SCAN ON ITS FIRST RUN — 0 pairs.**  In this table `cli_flag:` shares a
line with the field before it (`manifest_role: ..., cli_flag: "-i, --input <file>",`), so `strip_prefix`
matches nothing.  ★★ **AND THE MEASUREMENT THAT "VALIDATED" THE IDIOM USED A DIFFERENT MATCHING RULE FROM
THE CODE**: `grep -c 'cli_flag: "'` reports **484** because grep searches ANYWHERE in a line, while
`strip_prefix` anchors at the start.  Same string, same file, opposite answers — the
[[binary-sha-mismatch-proves-nothing]] family: *measure with the rule you will actually run.*  ⇒ had the
floor not been there, this half would have shipped reading nothing while the other half's floor passed.

**⬜ STILL OPEN: the STRUCTURAL fix.**  Deriving clap's help from `options_spec_table.rs` so there is one
authored string per flag is unchanged — `args.rs` doc comments are consumed by clap's derive macro at
compile time, so it is build-time codegen, not a text move.  The census makes a divergence LOUD; it does not
make the duplication go away.

---

#### The original row

### I-30. The binary has TWO help channels and nothing compares them (opened 2026-12-28)

**Found while correcting three stale `--help` strings (see the help-census landmark).**

⛔ **THE SAME FLAG'S HELP IS AUTHORED TWICE, AND ONLY ONE COPY IS GUARDED.**
```text
  rust/src/bin/evolmoves/args.rs            /// doc comments -> clap `--help`        <- what a CLI user reads
  rust/src/cli/options_spec_table.rs        `help:` field    -> ts/options-spec.generated.ts
                                                             -> the WEB UI's help     <- what a web user reads
```
The second is generated into a CHECKED artifact with a regenerate-and-diff test
(`native-cli-options-spec-generated.test.ts`); the first had **no guard at all** until 2026-12-28.

★★ **AND THE MEASURED CONSEQUENCE IS THE OPPOSITE OF THE OBVIOUS GUESS: the AUTHORED spec was right and
the clap help was wrong.**  ✔ Checked all five flags involved in the 2026-12-28 help audit —
`--shared-topology-beta`, `--shared-topology-mtm`, `--align-aux`, `--max-branch-length`, `--trait-kind`.
`options_spec_table.rs` describes every one of them correctly and **never carried a narrowing claim at
all**, while `args.rs` claimed three of them unavailable.  ⇒ the staleness is not "docs rot"; it is
*the unguarded copy rots*.

**⬜ THE STRUCTURAL FIX, NAMED NOT TAKEN:** derive clap's help from `options_spec_table.rs` so there is one
authored string per flag.  ⚠ Not a rider on any increment — `args.rs` doc comments are consumed by clap's
derive macro at compile time, so this is a build-time codegen change, not a text move.

**⬜ THE CHEAP INTERIM, also named not taken:** a census comparing the two channels per flag.  ⚠ It cannot
be string equality — the two are deliberately written for different audiences and different lengths — so
it would have to compare CLAIMS (does one say "not ported" while the other describes a working feature?),
which is the shape the help census already has.  ⇒ the honest version is: extend
`no_help_string_claims_a_flag_is_unavailable_unless_a_refusal_names_it` to read BOTH channels, so a
narrowing claim in either one has to be justified by a live refusal.  That is a small, well-scoped
increment and the better of the two.

### I-31. The TKF-DP repair cluster — FIVE of the ten remaining `C::Port` rows, and the one sizing I have measured as UNDERSTATED (opened 2026-12-28)

**Measured while choosing the next row after `--shared-topology-mtm`.**

★★ **THE REMAINING QUEUE IS NOT TEN INDEPENDENT ITEMS.**  ✔ Of the 10 `C::Port` rows, **five cite TKF-DP
machinery**, and the registers already say three of them are one capability (*"the three are one engine
capability, so they should be sized as one item rather than three"*):
```text
  --weight-tkfdp-topology   needs repair_bookkeeping + annealed_repair          \
  --tkfdp-anneal-rungs      IS annealedRepairBookkeeping's nRungs                > ONE hook, two branches
  --tkfdp-realign           needs the RELABEL branch of the SAME function       /
  --s-coup / --ladder-coup  needs a resident TKF-DP coupling term (different dependency)
  --replica x --sample-tkfdp  needs TKF-DP latent carried across swap blocks    (different again)
```
★ The first three are genuinely ONE function with two branches: `repairBookkeeping`'s own doc says
*"absent/empty ⇒ a key-preserving relabel only (`reassignBookkeeping`, `logHR 0`), **the path the S-1
pinned realign and reattachMTM use**"* — so `--tkfdp-realign` wants the CHEAP branch of the hook
`--weight-tkfdp-topology` wants the expensive branch of.  One dispatch site:
`ts/cluster/column-crp.ts:312-313`, `annealRungs > 0 ? annealed : plain`.

⛔⛔ **AND THE SIZE IS UNDERSTATED — the FIRST row I have measured in that direction.**  The
`--weight-tkfdp-topology` row reads *"the remaining work is one repair hook plus its DB gate, which is why
the size drops L → M"*.  ✔ MEASURED, the dependency surface is ~**606 lines** of DB-critical cluster code
and the Rust has about **20** of it:
```text
  seatColumn                 140   ABSENT      reassignBookkeeping         73   ABSENT
  annealedRepairBookkeeping   99   ABSENT      reduceToCred                48   ABSENT
  repairBookkeeping           47   ABSENT      apexCredDraw                41   ABSENT
  couplingBetaLadder          38   ABSENT      freeAndWeighColumn          38   ABSENT
  clusterFactorDecomposition  36   ABSENT      sigmaDeltaW                 16   ABSENT
  blockSizesFromSlot          15   PRESENT (block_sizes_from_block_id)
  crpLogDensity                5   PRESENT (crp_cap2_log_density)
  buildReseatContext           5   ABSENT      treesEqual                   5   ABSENT
```
⇒ **re-size M → L.**  The row's claim that "the shape to copy is settled" is true; its claim that only a
hook remains is not.

★★ **WHY THIS ONE WENT THE OTHER WAY, which is the generalisable part.**  Three consecutive rows
(`--shared-topology-beta`, `--shared-topology-mtm`, and `--final-target × --gamma` before them) were
measured OVERSTATED, and a prior was forming that the registers systematically overstate.  ⛔ That prior is
**not a law, and applying it here would have sized this row DOWN**.  The discriminator is concrete: the
three overstated rows were **ASSEMBLIES of primitives that already existed** (`score_edge`,
`pick_proportional_log`, the selection ratio, all present and byte-verified); this row needs **primitives
that do not exist at all**.  ⇒ the question to ask when sizing is not *"is the register pessimistic?"* but
*"does the port already have the pieces?"* — which is [[size-a-port-row-from-the-reference-producer]]
pointed at the DEPENDENCIES rather than at the producer.

⚠ **AND A NAME-BASED ABSENCE SEARCH NEARLY GOT THIS WRONG IN BOTH DIRECTIONS.**  `grep "fn reassign_bookkeeping"`
etc. returned 8 of 8 ABSENT — but `--sample-tkfdp` ships, so the port must name things differently, and it
does: `tkfdp_reassign_sweep`, `cap2_crp.rs`'s `sample_crp_cap2` / `crp_cap2_log_density` / `cap2_key`.
⇒ the first search was the `multifamily-mixfrag-sharing` failure mode (the grep HOLDS while the inference
is STALE).  ✔ Re-run as SEVEN CONCEPT probes (`c_red`, `f_coup`/`coup_excess`, `factor_decomposition`,
`sigma_delta`, `reseat`/`seat_col`, `beta_ladder`, `to_reassign`) — all seven return **zero**, which is what
makes the absence a measurement rather than a failed name lookup.

**★ THE GATE IS ALREADY SPECIFIED, in `ts/unit-census.ts:1393`, and it is the valuable half:**
*"`annealedRepairBookkeeping(…, nRungs: 0)` must be BIT-IDENTICAL to `repairBookkeeping(…)` in both `logHR`
and the partition slot, at T_coup=1 AND T_coup=5 — an `Exact`-bound assertion with no chosen tolerance"*.
⇒ the n=0 reduction proves the annealed construction is a strict generalisation rather than a second
implementation — the same shape as the K=1 reduction the MTM port just pinned.
⛔ **NOT droppable**: the standing dynfield exemption covers **cap>2 `--sample-dynfield` only**; this is
cap-2 Potts TKF-DP, which IS in the port.

**⛔⛔ FOUR TRAPS, TRANSCRIBED FROM THE REFERENCE WHILE IT WAS OPEN** (the artifact that made I-27 and I-28
one-day ports):
1. **The tree-equality guard is NOT a shortcut.**  Born-only returns early only when created ∪ destroyed is
   empty **AND `treesEqual`**.  An NNI reproducing the same columns still shifts every coupled pair's
   `pPmarg`, so the coupling correction over the FULL partition must still apply.  Dropping the tree guard
   silently skips it.
2. **`logR` REPLACES the closed-form correction for nRungs > 0; adding both DOUBLE-COUNTS the coupling.**
   The reference states the measured consequence: *"the proven n>0 over-pairing bias: exact-oracle TV 0.044,
   high-coupling pair states 8/0 over-visited"*.
3. **The down-pass cooling order is Neal-exact and the obvious variant is DB-BROKEN.**  Apply the kernel at
   the CURRENT (hotter) rung FIRST, THEN reweight to the cooler one, reading AFTER the kernel.  The
   read-first variant measured **TV 0.017 against this variant's 0.0004**.
4. **A decline is `logHR = −∞` with a STRUCTURALLY VALID partition still returned** (outside-only), because
   the patch is discarded by `acceptAlignProposal` — not an early bail with no patch.

**⬜ RECOMMENDED ORDER when it is taken:** the RELABEL branch first (`reassignBookkeeping`, `logHR 0`) — it
unblocks `--tkfdp-realign` alone, needs none of the ladder machinery, and gives the repair hook a shipped
call path before any DB-critical arithmetic lands.

### I-32. `--summed-out-msa × --sample-indel` — the port half is DONE; the blocker is now a REFERENCE CACHE (GitHub #78, opened 2026-12-28)

**Taken as the next `C::Port` row after `--shared-topology-mtm`, re-measured first as the discipline requires.**

★ **THE STATED BLOCKER WAS ACCURATE AND IS FIXED.**  It read *"λ/μ/r ARE live in the summed-out target
(`summed_out_aux_total`), but the engine's indel-slide arm scores via `engine_likelihood`, not
`summed_out_ell`, so `new_ll − cur_ll` would mix two targets"*.  ✔ True — and an ASSEMBLY, as the last three
rows were: `chain_target` already dispatches summed-out/mixdom/base and already takes `lambda`/`mu`/`r` as
explicit parameters, so routing the arm through it with the PROPOSED rates is the whole change.
⚠ And the GTR arm fifteen lines below already carried the identical fix, with a comment NAMING this refusal
(*"the exact shape the --summed-out-msa x --sample-indel refusal describes by name"*): the sibling was
repaired while this one stayed refused, and nobody connected them.

⛔⛔ **BUT PARITY DOES NOT FOLLOW, AND THAT IS THE RESULT.**  With the arm fixed the composition RUNS at
exit 0 and **diverges on the per-iteration trace in 6 of 6 cross-tier cuts, with `-o` IDENTICAL in every
one** — the `-o`-is-blind trap, which is why the gate reads the trace.

**✔ LOCALISED RATHER THAN GUESSED, and the discriminator is the acceptance table:**
```text
  alignBranch 4/5   alignNode 2/7   alignSubtree 7/10   branchSlide 12/12   treeScale 5/6   <- IDENTICAL
  term operators    native 17/20                        reference 12/20                     <- NOT
```
Same proposals, different accept ratio; and the first differing trace row moves `log_likelihood` by **one
ULP** with `alignment_length` and the tree unchanged — the same state scored differently.  ⇒ not a proposal
or rng-phase divergence: the two tiers disagree about the TARGET.

**★★ THE MECHANISM IS A REFERENCE CACHE WHOSE KEY OMITS A DEPENDENCY.**  Two layers, each sufficient:
```text
  ts/ancestral-target.ts:139    cacheFor(p) keys the cache MAP on `p.sub` IDENTITY.  An indel slide
                                changes `p.indel` and leaves `p.sub` the same object => cache reused.
  ts/alignment-auxiliary.ts     AlignmentAuxiliaryForwardCache FREEZES `this.params` in its constructor
    :143, :185, :194            and keys entries on `(neutral, t, x, y)` -- NO params at all.
```
⇒ the reference scores `P(align|seqs)` at the **initial** λ/μ/r for the whole run, so its target does not
depend on the parameter it is sampling and the move is accepted on the prior alone.  `logServiceA` is part
of the TARGET, not a proposal density, so this changes the stationary law.
⚠ It is the [[alignment-blind-column-cache-class]] shape — a cache signature that omits a dependency — one
layer up.

**⇒ DISPOSITION: refused by name, re-classed `C::Port` → `C::ReferenceDefect`, filed as GitHub #78.**
Matching it would mean reproducing a stale-cache target, i.e. sampling a law the reference does not intend —
the `--beta-power × --summed-out-msa` and `--final-target × --weight-slice-branch` precedent.
⛔ **The native's target-aware arm is KEPT**, because it is correct and ✔ MEASURED byte-neutral: 12 of 12
`--sample-indel` configurations (20–87 distinct logL each, so the arm ran) plus the 44-config shared-tree
sweep, all identical to the pre-change binary on every output, stdout, stderr and exit code.

**★ AND THE CAPABILITY BIT WAS SPLIT BEFORE THE LIFT, not during it.**  `owns_indel` was doing double duty —
*"this owner computes the indel factor"* AND *"therefore refuse `--sample-indel`"* — and it **cannot** be
flipped: `owner_caps_match_plugin_registry` asserts it equals the TypeScript registry's value and
`cli/manifest_builder.rs` reads it to declare factor ownership.  So the composition question moved to its own
`composes_with_indel_rate_sampling`, with a `CAPABILITY_MIRRORS` row so the CLI mirror cannot drift from the
engine assert.  That is the `owns_both_factors` lesson applied in advance rather than after a census emptied.

**⚠ AND THE MIXDOM HALF IS A SEPARATE, REAL GAP — measured, not assumed.**  I asserted MixDom could not take
a base-rate slide; ✔ the reference RUNS `--mixdom --sample-indel` (protein fixture, exit 0, `indelRSlide
1/1`), so the assertion was wrong.  What is true is narrower: `mixdom_target` takes `md.sampled.params` and
never reads λ/μ/r (mixdom.rs's own note calls them *"the DECOUPLED base that shapes the realign PROPOSAL
densities"*), so a MixDom indel slide would score `new_ll == cur_ll` and accept on the prior alone.  ⇒ refused
by name with that reason, and threading the proposed rates into the ordered forward is its own increment.


★★★ **AND #78 IS THE SAME DEFECT AS #76 — ONE LINE, TWO REFUSALS.**  Traced after filing:
`logTkf92AlignmentAux` (`ts/alignment-auxiliary.ts:224-237`) divides a **live-params numerator** by a
**frozen-params normaliser**.
```ts
  const hmm  = new TKF92JointPairHMM(params, t, false);     // numerator: the LIVE params
  const logZ = opts?.forwardCache
    ? opts.forwardCache.forward(x, y, t, neutral)           // normaliser: the cache's FROZEN params
    : tkf92PairForward(x, y, t, params, neutral);           // uncached path: live params -- CORRECT
  return logJoint - logZ;
```
⇒ the two open issues are the two ways the live params can move:
```text
  #76  T_sub != 1 tempers the numerator, normaliser stays untempered   log q = +103.80  (must be <= 0)
  #78  an indel move changes lambda/mu/r in the numerator only         target ignores the sampled param
```
★ The UNCACHED branch one line below is correct, so the defect is introduced by the cache alone — which is
why it is invisible on every path that supplies no `forwardCache`.
⇒ **ONE upstream fix lifts TWO native refusals**: `--replica × --summed-out-msa` (I-32's sibling, already
classed `ReferenceDefect` under #76) and `--summed-out-msa × --sample-indel` (this row).  Keying `cacheFor`
on the whole `params` rather than `params.sub` does both, since tempering and the indel rates both live
outside `params.sub`.
⚠ Both issues are now cross-referenced with this analysis, and #78 is flagged as the cheaper reproduction:
it needs no tempered rung.

**⬜ WHAT WOULD LIFT I-32:** a fix to #78.  The day it lands, the `native-cli-summed-out-claimants` cell
requiring the reference to RUN the composition still passes, so the leg that dates the narrowing is the
cross-tier trace comparison — re-run the 6-cut sweep then, and the refusal comes off deliberately.

### I-33. `calibrate-weights` on a codon model — TWO root-causes refuted by measurement, and the second was this register's own (opened 2026-12-28)

**`mcmc -m <codon.json>` IS PORTED (the refusal is LIFTED); `calibrate-weights` is NOT, for a reason nobody
has established yet.**

★★ **THE STANDALONE FIXED-CODON-Q CHAIN WAS NEVER MISSING.**  The `mcmc` refusal read *"a codon model
(-m <codon.json>) requires a codon substitution factor … the standalone fixed-codon-Q native path is not yet
ported"*.  ✔ MEASURED with the guard lifted: **byte-identical cross-tier on the TRACE and `-o` across 13 of
13 cuts** — 4 seeds, 200 iterations, × `--gamma 4` / `--invariable` / `--sample-indel` / `--time-tree`, two
realign-heavy cuts (`--weight-align` 4 and 8, 4–5 distinct alignment lengths so the alignment genuinely
moves), `--sample-gy-omega`, and the modelless control.
⇒ **nothing was missing but the predicate.**  The A3 exemption already ran a fixed-codon-Q chain for the
MODELLESS path (`build_modelless_params` synthesizes a real GY94 M0 Q) and the codon loader already resolves
a file to the same `(alphabet, q_row_major, pi)` triple the chain consumes.  The guard stood in front of
working code.  **Refusal lifted; gate `ts/__tests__/native-cli-codon-chain.test.ts` (10 cells).**

⛔⛔ **BUT `calibrate-weights` STILL DIVERGES, SO ITS ROOT-CAUSING WAS WRONG — for the SECOND time.**
```text
  2026-12-22  blamed the codon INGEST        -> refuted by porting `init` (byte-identical)
  2026-12-22  blamed the fixed-codon-Q chain -> refuted here (13/13 byte-identical)
```
✔ With BOTH guards lifted: native **4.7 / 0.838 / 37.0 % / frozen 33 %** against the reference's
**7.8 / 0.733 / 33.3 % / 0 %** (seed 1, grid 1, 60 iterations).  The chain agrees; the PILOT does not.

**★★ AND THE CONTROLS NOW POINT AT THE REFERENCE, which is why this is not simply "a native bug".**
```text
  PROTEIN  modelless        native 6.2 / 0.730 / 37.0   reference 6.2 / 0.730 / 37.0    AGREE
  PROTEIN  -m lg.json       native 7.8 / 0.733 / 33.3   reference 7.8 / 0.733 / 33.3    AGREE
                            ^ and those two DIFFER, so the reference DOES honour -m on protein
  CODON    -m ecm-rest      reference 7.8 / 0.733 / 33.3
  CODON    -m lg.json       reference 7.8 / 0.733 / 33.3   <- a MISMATCHED protein model
  CODON    --alphabet codon reference 7.8 / 0.733 / 33.3   <- no model at all
```
⇒ on a CODON input the reference returns the same statistics for a codon model, a mismatched protein model
and no model, while the native's numbers MOVE with the model and it reports 33 % frozen chains the reference
never reports.

⚠⚠ **STATED AS A READING, NOT A MEASUREMENT.**  "The reference ignores `-m` on codon input" is what three
probes are CONSISTENT with; the mechanism is not localised, and the 4-taxon fixture makes coincidence cheap
(three unrooted topologies in total, so topoESS/esjd/accept% can collide).  The reference IS seed-sensitive
(7.8 / 5.9 / 6.8 at seeds 1 / 7 / 42), so it is not inert.
⛔ **Do NOT lift on this reading.**  If the native turns out to be the better tier the disposition becomes
`ReferenceDefect`, and that needs the mechanism — not three agreeing numbers.

**⬜ NEXT STEPS, in order of information per unit effort:**
1. ✅ **DONE 2026-12-29 — and it found a bigger, SHARED defect; see I-42 and GitHub #79.**  Re-run the three
   codon probes on a **larger fixture** (≥ 6 taxa), where identical statistics across three
   different models would no longer be attributable to a 3-topology space.  ✔ They STILL coincide at 6 taxa
   (105 unrooted topologies), so that explanation is eliminated — and the statistics turn out to depend on
   the TAXON COUNT ALONE, on BOTH tiers, which re-frames steps 2 and 3 below.
2. If they still coincide, read `calibrate-weights`' own model path in `ts/` and establish whether a codon
   `-m` reaches the pilot at all.  That is the mechanism; file an issue if it does not.
3. Only then decide `Port` vs `ReferenceDefect`.

**★ A NEGATIVE RESULT WORTH NOT RE-DERIVING: do NOT build a "jest needle vs live refusal" census.**  Changing
a refusal message broke pinned needles TWICE in one session (the β pin in a sibling suite, then three
`--sample-indel` pins), so a census over the pins looks attractive.  ✔ MEASURED: of **279** `.toContain`
literals in `native-cli-*` suites only **11** carry a refusal idiom, and **none of the needles that actually
broke today is among them** — `'MixDom owns the indel factor'`, `'IS funded work under D-C'` and
`'a summed-out-aware indel-slide arm is deferred-by-name'` are ordinary prose fragments, indistinguishable
from the other 268.  ⇒ an idiom-keyed census would be inert on exactly the class it was built for — the
[[inherited-tolerance-cannot-fail]] shape.  **The working instrument already exists: the 5-way sharded
`native-cli` tier, which now completes in ~35 min.**  The discipline is to grep for the pins a message change
touches and run those suites BEFORE pushing; the tier is the backstop, not the plan.

### I-34. TWO capability gaps were hiding in the `Precondition` class, where the class definition asserts there cannot be one (opened 2026-12-28)

**`C::Port` 10 → 12.  The funded queue was UNDERSTATED, and so was the W6.B sized table.**

⛔⛔ **THE SHAPE, AND WHY NO EXISTING GUARD COULD SEE IT.**  `Precondition` is defined as *"a flag needs its
companion data or model to mean anything … **THE REFERENCE REQUIRES THE SAME, so refusing narrows nothing**"*
— and `every_row_whose_class_does_not_determine_its_disposition_says_what_it_is` therefore asks a
`Precondition` row for **nothing**, because its class is taken to settle its disposition.  ⇒ a row that says
*"… is not ported"* while classed `Precondition` asserts simultaneously that there IS a gap and that there is
NOT one, and no census was reading the contradiction.

**✔ BOTH HITS WERE REAL, AND IN OPPOSITE DIRECTIONS — which is why the check must be on the CONTRADICTION,
never on the conclusion.**
```text
  -m <codon.json>, no codon owner    message: "the standalone fixed-codon-Q native path is not yet ported"
                                     MEASURED byte-identical cross-tier, 13/13  => an OVER-REFUSAL;
                                     the guard stood in front of WORKING CODE.  Row deleted (I-33).
  -m <mixture>.json, no owner        message: the per-class (Q_c, pi_c) seam is unported
                                     MEASURED: the REFERENCE RUNS it at exit 0  => a GENUINE GAP,
                                     correctly described and wrongly classed.  Re-classed Port (×2 rows).
```
⇒ one was an over-refusal, one was an under-counted port; the only thing they shared was a non-Port class
carrying a Port idiom.

**★★ AND THE W6.B SIZED TABLE NEVER COVERED THEM, which is the sharper half.**  That table enumerates the
capability gaps the programme FUNDS.  Because these were `Precondition`, they were never candidates for it —
so the understatement was not a counting slip in the register, it was a gap in the PLAN.  Their new `w6b`
fields say exactly that rather than inventing a table row.

**★ THE CENSUS: `no_non_port_row_claims_something_is_unported`.**  No `Precondition` /
`ArgumentValidation` / `ErrorPropagation` row may carry `not ported` / `not yet ported` /
`deferred-by-name`.  ✔ Proven to bite (one row re-classed back → red, naming the row and both halves of the
contradiction), restored byte-exact (`sha256sum -c` OK).  Plus a non-vacuity floor: the three scanned classes
must hold > 150 rows (measured 59 + 65 + 83 = 207 of 318).
⚠ **`MirroredRefusal` is EXCLUDED on purpose** — a mirrored row's message may legitimately say
*"deferred-by-name"* while the row records that the reference refuses too.  ✔ All six such rows were read by
hand and are correct; including them would make the census fire on correct rows, which is how a guard gets
switched off.

**⚠ WHAT THIS DOES NOT ESTABLISH.**  It checks the CONTRADICTION, not the classification.  A
`Precondition` row that is really a Port gap but whose message never says *"not ported"* is still invisible,
and so is an `ArgumentValidation` row the reference accepts.  ⇒ the general question — *for each of the 207
rows in these three classes, does the reference really require the same thing?* — is **207 probes and is NOT
answered here**.  Two were found because they contradicted themselves in writing; the rest would have to be
run.  ⛔ Do not read this row as having audited the class.

**⬜ NAMED, NOT DONE:** a sampling audit of the three classes against the reference.  ⚠ Sizing it honestly:
each probe is a two-tier run, most need a fixture and a model, and the 2-of-8 hit rate on the *self-
contradicting* subset says nothing about the base rate in the other 199.  Worth doing as a batch with the
fixture corpus, not as a rider.

### I-35. `-m <profile-mixture>.json` with no owner — the per-class machinery EXISTS and is byte-correct; what is missing is the WIRING (opened 2026-12-28)

**Follows I-34's re-class and the 39-nat measurement.  This re-sizes the row from "new machinery" to
"route the loaded mixture into a path that already works".**

★★★ **THE DECISIVE PAIR, MEASURED IN ONE SITTING.**
```text
  -m lg-c10.json --sample-cmixture   native == reference, BYTE-IDENTICAL (trace + -o)
                                     trace row 1 = -170.70011779664418 on BOTH tiers
  -m lg-c10.json (no owner)          reference row 1 = -170.70011779664418   <- the SAME value
                                     native    row 1 = -209.76954030980625   <- 39.07 nat adrift
```
⇒ the native **already scores a profile mixture per-class, byte-correctly** — the owner path proves it — and
the no-owner path simply does not reach that scoring.  ⛔ The row's stated blocker, *"the align/topology
proposal emission needs per-class (Q_c, pi_c), which `MixtureCfg` cannot carry"*, **names the wrong
carrier**: the owner path does not use `MixtureCfg` for this, it uses `CMixtureResident`
(`engine/submodels/config.rs:2086`), which carries exactly the per-class state the claim says is
uncarryable.

**✔ AND THE REFERENCE'S NO-OWNER SEMANTICS ARE PINNED, not assumed.**  Its no-owner and owner runs agree at
trace rows 1–2 and diverge from row 3 (`-129.86033057631445` vs `-129.86033069051717`), i.e. **the no-owner
run scores the FIXED initial mixture per-class and installs no resampling movers**.  That is the behaviour
the port owes: per-class scoring with the mixture held fixed — *not* a second mixture implementation.

**⇒ RE-SIZED: `M` → plausibly `S-to-M`.**  The work is to install the per-class scoring resident from a
loaded `mixture` array **without** the owner's movers or its prior, and the pieces (`CMixtureResident`,
`cmixture_log_sub_h`, `cmixture_log_prior`) are all present and byte-verified.
⚠ **SIZE NOT CONFIRMED** — the probe measured the DIVERGENCE, not the fix.  The open question is whether a
resident can be installed with its move weights zeroed without re-phasing the rng, which is precisely the
trap the `--shared-topology-mtm` K=1 reduction turned on.  Measure that before committing to a size.

**★ THE THIRD "THE MACHINERY EXISTS, THE WIRING DOESN'T" FINDING OF THE DAY**, after `--shared-topology-beta`
(the pooled ratio was already assembled twice) and `-m <codon.json>` (the chain ran; only the guard stood in
front of it).  ⇒ the question that keeps paying is **"does another code path already do this correctly?"**,
and the cheapest way to ask it is to run the nearest SUPPORTED sibling and compare its numbers to the
reference's unsupported-path numbers.  Here that single comparison converted a stated blocker into a wiring
task and localised it to a named struct.

**⬜ NEXT:** install the resident from the loaded mixture with zero move weights, then re-run the 13-cut
style sweep.  ⛔ The gate must include a cell proving the mixture stays FIXED (the reference's rows 1–2 /
row 3 split above is the oracle), or a port that silently installed the movers would pass a parity check at
row 1 and diverge later exactly as the owner run does.

### I-36. The fixed-profile-mixture lift WORKS and was REVERTED unshipped — it owes a golden cell re-mint (opened 2026-12-28)

**Everything below was measured on a working implementation, then reverted because the increment was not
finishable: the lift turns a DECLARED-NARROWING golden cell red by design, and re-minting it is a
certification operation across five sites, not a rider.**

★★ **THE IMPLEMENTATION IS ~45 LINES AND IT IS KNOWN-GOOD.**  In `commands/mcmc.rs`, an `else if` on the
`cmixture_wire` chain:
```text
  } else if is_profile_mixture_model(&model) && !sample_tkfdp {
      let m = load_cmixture_model_file(&model)?;
      let class_q = <per-class dense Q, exactly as the TKF-DP fixed path extracts it>;
      Some(CMixtureWire {
          weights: m.weights,                       // RAW, not seed_weights() -- see below
          frequencies: m.frequencies, exchangeabilities: m.exchangeabilities,
          normalize: !no_cmixture_normalize, a: m.a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
          w_weight: 0.0, w_profile: 0.0, w_exch: 0.0,   // MOVE WEIGHTS ZEROED
          profile_k: 4, profile_s: 80.0, exch_k: 8,
          class_q,
      })
  }
```
plus removing the `require_profile_mixture_owner(&model, …)` call at the `mcmc` chain site.

**✔ MEASURED, on that implementation:**
* **8 of 8 cross-tier cuts byte-identical** on the trace AND `-o` (3 seeds, 200 iterations,
  × `--sample-indel` / `--time-tree` / a realign-heavy `--weight-align 4` cut / the `--sample-cmixture`
  owner control).  The one BAD was `--gamma 4`, refused identically by BOTH tiers.
* **The three proposals the old refusal predicted would be wrong all FIRE AND ACCEPT, with counts matching
  the reference exactly**: `alignNode` 6/6, `alignSubtree` 7/11, `reattachMtm` 7/22 — the reference
  additionally reporting **7 topology changes**.  ⇒ the refusal's stated reason (*"would fix the TARGET and
  leave those three proposals wrong"*) is **measurably false for parity purposes**: the per-class `(Q_c,
  pi_c)` proposal seam is still inexpressible through `MixtureCfg`, but **the reference does not reach it on
  this path either**, so parity does not require it.
* **RAW `m.weights`, not `m.seed_weights()`** — settled by measurement, not reasoning.  `seed_weights()`
  renormalises to the Σπ mass and differs by 1–3 ULP on 8 of lg-c10's 10 classes, surfacing at ITERATION 12
  (the 2026-10-30 canary); the 20- and 60-iteration cells run past it and are byte-identical with RAW.

**⛔⛔ WHY IT WAS REVERTED: `mcmc/narrow-profile-mixture-no-owner` goes red, exactly as its own text
predicted.**  The cell's `declared_narrowing.why` ends: *"when that seam is built the native exit moves to 0
and this cell fails at its exit-code layer"*.  ✔ It did — `ENGINE CHANGED=1`, first failing layer `exit-code`.
⇒ the correct response is a **re-mint as a reference-certified PARITY cell** (`golden mint`), **not**
`golden regen`, which would mark it *uncertified* — a downgrade, when the point is that parity now holds.
⚠ That means editing the cell's spec across **five sites in `scripts/golden/mint.ts`**
(`GATE_AT_MINT`, `CROSS_CHECKS`, `NON_VACUITY`, `DECLARED_NARROWING`, and one more) plus `expect_exit` in
the cell JSON — and `mint.ts:525` refuses a cell that declares a narrowing while `expect_exit` is absent, so
those edits are coupled.  Minting is the one part of the harness allowed to run TypeScript, and its own
header names the dominant risk as *freezing a WRONG value*.  ⇒ not a rider on an already-long increment.

**⬜ THE NEXT INCREMENT, fully specified:** re-apply the branch above, remove the one call site, re-mint the
cell as a parity cell, and restore the gate.  ★ The gate design is worth not re-deriving: it must assert the
**acceptance counts** and not only the bytes, with the owed move set **derived from the reference's own
table** rather than hardcoded — ⚠ because `reattachMtm` is legitimately ABSENT under `--time-tree` (Mode-2
disables the Mode-1 topology movers), which a hardcoded three-move requirement got wrong on its first run.
A cell pinning that the mixture stays FIXED is also owed: the reference's no-owner and owner runs share trace
rows 1–2 and diverge at row 3, so a port that silently installed the movers would pass a row-1 parity check
and drift.

**⚠ AND TWO PROCESS NOTES FROM THE ATTEMPT.**  (1) I deleted `require_profile_mixture_owner` before grepping
for its callers; it has **three** and only one was ported (`--final-target <mixture>.json` and
`marginal-likelihood -m` survive, and ✔ the reference RUNS the former at exit 0, so that half is a real gap).
The compiler caught it.  (2) My deletion cut mid-token and left a stray `p`, and the resulting parse error was
hidden from me by a `head -16` on the build output — the same truncation hazard recorded in I-29 for a grep,
one tool along.

### ✅ I-36 CLOSED 2026-12-29 — the lift shipped, and the re-mint it owed turned out to be a RE-POINT plus a NEW cell

Everything I-36 specified was re-applied and shipped.  ★ Its gate design held verbatim (assert the acceptance
counts, with the owed move set **derived from the reference's own table** — and `reattachMtm` is indeed
legitimately absent under `--time-tree`, now asserted rather than assumed).  ⛔ **One thing it got wrong, and
it is the part worth recording: "re-mint the cell as a parity cell" was not possible as stated.**
`mcmc/narrow-profile-mixture-no-owner` is the W1-3 **path-normalisation demo**, and TWO cargo tests read it
by id — `a_normalised_cell_verifies_from_a_different_work_dir` (which asserts
`spec.normalizes_paths("stderr.txt")` and that stripping the declaration turns the cell red) and
`path_normalizer_pairs_are_not_a_naive_zip`.  Converting it to a parity cell deletes its `stderr.txt` layer
and leaves the first test with no subject — **vacuous without failing**, the relocation hazard this estate
recorded when the refusal register moved file.  ⇒ the cell was **RE-POINTED to a surviving narrowing**
(`--sample-cat`, per its own note's instruction) and the lifted argv was frozen as a **new** parity cell,
`mcmc/profile-mixture-fixed`.  `golden verify`: `KNOWN DEFECT=3 OK=42`, up from OK=41.

**⛔⛔ AND A MINT LEAVES NO TRACE OF WHAT IT REPLACED — measured while doing this, not known in advance.**
`cli/golden.rs` appends to `history[]` **only on `regen`**; `mint` carries the prior history forward
unchanged.  So the declared-narrowing design — *"when the capability is ported this cell fails at its
exit-code layer and must be re-minted"* — ends with the narrowing record **erased** (`declared_narrowing`
simply becomes absent).  ⇒ the lineage has to live in the cell's `note`, which comes from `INDEX.json` and
therefore survives; both cells now carry it explicitly.  ⬜ Making `mint` append a history entry when it
REPLACES a prior cell is a real follow-up and is **not** taken here.

### I-37. Porting the fixed profile-mixture chain ADDED a `C::Port` row — six compositions a blanket refusal had masked (opened 2026-12-29)

**`C::Port` 12 → 13 on the day a capability shipped, and that is not bookkeeping noise.**

The blanket `require_profile_mixture_owner` refusal made *every* no-owner `-m <mixture>.json` run
unreachable — so no composition of one with a second substitution owner was reachable either.  Lifting the
plain chain made six reachable in one step, and ✔ **MEASURED on both tiers 2026-12-29, all six PANICKED**:

```text
  --gtr                     nat 101  kernels/block_gibbs.rs:332 "gtr_params_from_rate_matrix:
                                     non-positive exchangeability sum"      ts 1 (bare wasm
                                     `RuntimeError: unreachable`, NO message)        => MIRROR
  --sample-cat              nat 101  engine/state.rs:897 mutual-exclusion    ts 0   => GAP
  --sample-raser            nat 101  (same assert)                          ts 0   => GAP
  --sample-raser-persite    nat 101  (same assert)                          ts 0   => GAP
  --partition 1-5:A         nat 101  (same assert)                          ts 0   => GAP
  --mixdom / --sample-mixdom nat 101 (same assert)                          ts 0   => GAP
```

- **★ THE REFERENCE'S LAW IS AN OVERRIDE, NOT CO-OWNERSHIP.**  Its `loadModel` makes `params.sub` a blocky
  matrix and the owner's factor plugin then *overrides* it.  The native engine asserts the substitution
  owners are mutually exclusive, which is a different law — so this is refused rather than widened, and the
  refusals are the CLI mirror the `CAPABILITY_MIRRORS` rule requires (without one the binary exits **101**
  carrying a correct message instead of exiting 1).
- **★ SIZED FROM THE REFERENCE'S PRODUCER, and it is the first row in a while that is NOT an assembly.**  The
  last four lifted `C::Port` rows were all assemblies of primitives the port already had.  An override law
  needs pieces that do not exist: there is no `BlockyRateMatrix` in Rust and the project rule keeps one
  SPARSE.  ⇒ ask *"does the port already have the pieces?"*, and here it does not.  **M**, and do not read it
  as S because the last four were.
- **⚠ THE CODON-ONLY OWNERS ARE DELIBERATELY NOT IN THE LIST** (`--sample-mutsel` / `--sample-site-omega` /
  `--sample-gy-omega` / `--branch-omega` / `--branch-site-omega` / `--sample-mutsel-sites`): their
  *"requires a codon model"* guard fires FIRST on a protein mixture, which is the right answer.
- **⛔ `--gtr` PANICKED EARLIER THAN THE OTHER FIVE AND THAT MOVED THE GUARD.**  Its block-Gibbs seed is taken
  at `gtr_wire` construction, ~700 lines before the point where the guard first sat, so the first version
  still exited 101.  The predicate is now derived immediately after the `-m` default resolution.  ⚠ Measured
  by running the binary, not foreseen by reading it — placing a composition guard "next to the thing it
  guards" is wrong whenever an earlier site already consumed the quantity.
- **⬜ ALSO STILL OWED, and distinct:** `--summed-out-msa` with a plain mixture (the native NaNs where the
  reference runs — the same auxiliary gap as `--sample-cmixture`, now reachable by a second path), and the
  two consumers with no `CMixtureResident` slot, `--final-target <mixture>` and
  `marginal-likelihood -m <mixture>`, which keep the narrowed `require_profile_mixture_owner` refusal.

### ⬜ I-38. `evolmoves init -m <profile-mixture>.json` is still refused, and it is now the ONLY thing blocking a W12 row's sibling (opened 2026-12-29)

A by-product of I-37's accounting, recorded because it is small and precisely scoped.  ✔ MEASURED
2026-12-29: `init -m lg-c10.json` exits 1 via `refuse_profile_mixture_dense_only`, which also covers
`calibrate-weights` and `posterior-predictive`.  Those three consume a **single dense** `(Q, π, λ, μ, r)`.

★ **WHY IT IS WORTH A ROW NOW**: the fixed-chain lift freed exactly ONE D13 unit row
(`substmodels-cmixture-ops.test.ts`, whose `blockers` named the plain-model resident by name;
`d13UnportedAndUnblocked` 1 → 2) and left its sibling `substmodels.test.ts` blocked — on `init` alone, since
`getRepresentativeDense` is the warm-start Q source and `init` is its consumer.  ⚠ That row's OTHER half
(`blockyRateMatrixFromJSON`) has no Rust subject at all and never will: the engine holds a typed
`CMixtureResident` with per-class Q.  ⇒ unblocking the sibling means giving `init` a representative Q, not
porting a blocky matrix.

### ⛔ I-39 — **CORRECTED 2026-12-29, a few hours after it was filed: my stated mechanism was HALF WRONG**

**What the row originally claimed:** that three consecutive `main` commits got no CI run, and that
`concurrency.cancel-in-progress: true` was the cause.  ⛔ **I reasoned from a mechanism this project already
documents instead of reading the trigger, which took one command.**

✔ **MEASURED properly** — each commit's files tested against `ci.yml`'s actual `paths:` filter
(`ts/** rust/** scripts/golden/** package*.json tsconfig*.json jest.config* .github/workflows/ci.yml`):

```text
  c37c1c00  3 files,  1 CI-triggering (rust/tests/refusal_register.rs)   SHOULD have fired   -> a real hole
  2566efd5  2 files,  1 CI-triggering (rust/tests/refusal_register.rs)   SHOULD have fired   -> a real hole
  1e973dc2  1 file,   0 CI-triggering (doc only)                         correctly NO RUN
  52702f2c  1 file,   0 CI-triggering (doc only)                         correctly NO RUN
```

⇒ **two of the four "holes" were never holes** — they were the path filter doing its job, which is the
behaviour you want.  Two are genuine, both pushed in a burst, so `cancel-in-progress` is the plausible cause
*there*.  The row's reassuring half survives unchanged (the later green run covers the skipped content); its
diagnosis did not.

★★ **THE LESSON IS SHARPER THAN THE ORIGINAL ROW: the cause you already know about is the one you will
over-attribute to.**  `cancel-in-progress` was in CLAUDE.md, fresh in mind, and genuinely explained *some*
of the observation — which is exactly what made it feel sufficient.  One `yaml.safe_load` of the workflow
would have halved the claim before it was written.

★★★ **AND LOOKING PROPERLY FOUND A REAL GAP THE WRONG ROW HAD MISSED — now FIXED.**
✔ MEASURED: **five suites read FIXTURE DATA out of `doc/examples/beast/`** — `beast-roundtrip`,
`beast-roundtrip-corpus` and `io-beast-xml` in tier-1, plus `native-cli-import-manifest` and
`native-cli-import-sidecars` in the native-cli tier — and `doc/**` appeared in **no** workflow's `paths:`
filter.  ⇒ a commit that changed or deleted one of those XMLs ran **no CI at all** while five suites
depended on it.  `doc/examples/**` is now in `ci.yml`'s `paths:`.
⚠ Scoped to `examples/` deliberately: the rest of `doc/` IS prose and must keep skipping CI — widening to
`doc/**` would run a 70-minute tier on every landmark edit, which is how a path filter gets deleted.
⬜ **STILL NOT FIXED** (unchanged from the original row, and still a real trade-off): the two genuine holes
from burst pushes.  The cheap half that is not a trade-off — check coverage by `headSha` rather than
trusting the newest run — is what found this, twice.

★ **The watcher fix held.**  On the doc-only commit the rewritten waiter reported
`CI-WATCH-TIMEOUT … only 0 of 3 runs reporting` instead of the false `CI-DONE` its predecessor produced on
an empty list.  ⚠ Here the timeout was the *wrong alarm for a correct state* — no run was owed — so the
next refinement is for the waiter to consult the `paths:` filter before waiting at all.  Named, not taken.

### ✅ I-38 CLOSED 2026-12-29 (same day it opened) — `init -m <profile-mixture>` ported via the representative dense

The blocker was an assembly, and one of its two pieces had been built hours earlier.  ✔ **13 cross-tier
cells byte-identical**, all six `lg-cN` sizes × three aligners × a degenerate-residue input.

- **★ THE REFERENCE DOES NOT CARRY THE MIXTURE HERE — IT SUMMARISES IT.**  `ts/cli/evolmoves.ts:2572` reads
  `tkfParams.sub.getRepresentativeDense()`: the class-weighted average `Σ_c w_c·Q_c` with class-marginal
  equilibrium `Σ_c w_c·π_c`.  Its own comment records why the indirection exists — reading
  `sub.getMatrix()` directly *"returned the full (C·A) block-diagonal matrix … a size mismatch that crashed
  `init -m lg-c10.json`"*.  ⇒ the port is ~30 lines of arithmetic plus the per-class Q loader that the
  fixed-chain lift had already extracted into `load_cmixture_class_q_raw`.
- **⛔⛔ TWO DIFFERENT SPELLINGS OF THE CLASS WEIGHT LIVE IN THAT ONE FUNCTION, AND BOTH ARE REQUIRED.**  The
  reference builds ONE array `eqm[c·A+i] = weights[c]·π_c(i)` and reads it two ways: `w[c] = Σ_i eqm[c·A+i]`
  (the RECOMPUTED mass, which scales `Q_c`) and `pi_avg[a] = Σ_c eqm[c·A+a]` (the PRODUCTS, i.e. the
  DECLARED weight × π).  ✔ **PROVEN BY PERTURBATION, both directions, each exactly 1 ULP:** using the
  declared weight in the Q fold gives `-0.6461572246424481` against the reference's `-0.646157224642448`;
  using the recomputed mass in `π_avg` gives `0.1053757540165987` against `0.10537575401659871`.  ⇒ the
  "two spellings" claim is a gated fact, not a reading.
- **⛔⛔ THE REPRESENTATIVE IS NOT UNIT-RATE — ✔ MEASURED 0.617391043884981 — and a "helpful" rescale would
  be a 1.6× generator error.**  Each `Q_c` is scaled by `w_c` while the average is taken against `π_avg`
  rather than per-class `π`; the reference does not renormalise.  Pinned by its own cargo test, because no
  byte gate on a unit-rate fixture could tell that tidy-up from a missing rescale.
- **⛔⛔ AND THE FIXTURE IS LOAD-BEARING: the obvious one is VACUOUS.**  ✔ MEASURED: on a simple 20-column
  protein fixture, `init -m lg-c10.json` and `init -m lg.json` produce the **IDENTICAL** alignment — so all
  six `lg-cN` cells built there are satisfied by a port that silently fell back to single-class LG, which is
  the exact failure the gate exists to catch.  `init-aligner-discriminating.fa` (already in the repo)
  separates them, and the suite ASSERTS the separation plus `lg-c10 ≠ lg-c60` rather than assuming either.
- **★ THE D13 ROW IT FREES is `substmodels.test.ts`**, whose `blockers` named `getRepresentativeDense`
  directly (`d13UnblockedRows` 149 → 150).  ⚠ Its `blockyRateMatrixFromJSON` half is
  DROPPED-BECAUSE-STRUCTURAL and always will be — the engine holds a typed `CMixtureResident` with
  per-class Q, never a blocky matrix.  Record the drop; do not schedule it.
- **⬜ THE THREE SIBLING CONSUMERS DID NOT FOLLOW, and the reason is the distinction worth keeping.**  `init`
  needs a rough START (`mcmc` re-scores against the real per-class law); `calibrate-weights`'s pilot chains
  and `posterior-predictive`'s forward simulator consume the dense `(Q, π, λ, μ, r)` as a LIKELIHOOD, where
  a lossy summary is a wrong answer rather than a rough start.  ✔ MEASURED: the reference RUNS
  `calibrate-weights -m lg-c10.json` at exit 0 (`C_topology = 2`), so that one is a real surviving gap — and
  the NEAREST of the three, since it now needs only the representative for its BioNJ distance step plus the
  fixed-mixture chain, which shipped the same day.  ⛔ `simulate` is **NOT validly measured**: the two tiers'
  `simulate` require DIFFERENT options (TS `-i/--input`, native `--newick`), so every like-for-like probe
  exited on an argv error rather than on this guard.  Said plainly rather than guessed.

### ⬜ I-40. The two tiers' per-class mixture loaders differ by the #163 rescale — inert on every fixture in the repo, now refused rather than risked (opened 2026-12-29)

The D13 unit census had named this as a **trap** (*"would port and pass BY ACCIDENT OF THE FIXTURE"*); this
is its measurement.  The reference builds a blocky model's blocks with `denseRateMatrixFromJSON`, which does
**not** apply the #163 unit-rate rescale.  This binary's per-class loader is the port of `loadModel`, which
**does** (rescale iff `|rate−1| > 1e-9`).

✔ **MEASURED 2026-12-29 through the REFERENCE's own blocks:** every class of every shipped mixture is
unit-rate to within ~5e-16 — `lg-c10/c20/c30/c40` at **4.441e-16**, `lg-c50/c60` at **5.551e-16**, about
seven orders inside the guard.  ⇒ the two loaders agree on everything that exists, which is why the shipped
TKF-DP parity (which reaches the same function) is unaffected, and why the representative pins bit-exactly.

⛔ **But a non-unit-rate mixture file would make the tiers score a class with generators differing by the
rate factor, SILENTLY**, with no gate able to see it.  ⇒ it now **dies by name** at the shared loader.
⚠ Classed `Port`, not `Precondition`: the reference ACCEPTS such a file and this binary does not, which is a
capability difference however narrow.  ★ The fix is small and named — a per-class loader that skips the
rescale, i.e. a true port of `denseRateMatrixFromJSON` rather than of `loadModel`.  Not taken here because
it re-opens a byte-gated shipped path for an input that does not yet exist; the guard costs nothing until
one does.

### ⬜ I-41. `calibrate-weights -m <profile-mixture>` splits in TWO, and the representative port covers only the WARM-START half (opened 2026-12-29)

Taken as the next row because I-38's close-out called it *"the nearest of the three"* dense-only consumers.
✔ **Re-measured against the reference's source before acting, and the sizing moved.**

- **⛔ THE PILOT CHAINS SCORE WITH THE REAL BLOCKY MIXTURE, NOT THE REPRESENTATIVE.**
  `ts/calibrate-weights.ts:166` sets `config.params = f.params` — the full `TKF92Params`, whose `sub` is the
  blocky matrix as loaded.  The representative appears at exactly ONE place, `subMatrixAndEqm` (`:224`),
  and its consumer is the **BioNJ distance step** inside `referenceFixture`.  ⇒ porting
  `getRepresentativeDense` (done, I-38) supplies the warm start and **nothing else**; the chains still need
  a real per-class owner.  ⚠ Do not read I-38's lift as bringing this row close — that was the inference
  worth checking, and checking it took one grep.
- **★ MEASURED DISTANCE ON THE RUST SIDE: `CalibFixture` is a FLAT TUPLE.** `analysis/calibrate_weights.rs:30`
  carries `{ data, q_flat, q_rows, pi, lambda, mu, r }` with no substitution-owner slot, and
  `reference_fixture` / `simulate_fixture` / `calibrate` each take the same seven loose values positionally.
  ⇒ giving the pilot chains a `CMixtureResident` is a **rethread of the loose-tuple-vs-space shape the B3
  proposal-space seam already fixed once in the engine** (`SubSpace` replacing a loose 4-tuple), not a
  one-line addition.  **M**, and it is the same work whichever owner is being added, so a future
  `--sample-cat` fixture would reuse it.
- **⛔⛔ AND THE `--simulate` HALF HAS A DIFFERENT, HARDER BLOCKER.**  `simulateFixture` calls
  `SimulateHistory(…, params, …)` with the blocky generator, and the native's `simulate_history_capped`
  takes ONE dense `q_row_major`.  Resolving that by assembling the `(C·A)²` exponential is forbidden by name
  ([[blocky-matrix-stay-sparse]]) — the SAME blocker `posterior-predictive`'s mixture traces carry, so the
  two should be sized and done together rather than separately.
- **⇒ THE ROW IS NOW TWO ROWS' WORTH OF WORK:** `--input` fixtures (M, a rethread; the warm-start half is
  already in) and `--simulate` fixtures (blocked with `posterior-predictive` on a sparse per-class
  simulator).  ⚠ Neither is started here, deliberately: the rethread touches a shipped byte-gated path and
  belongs in its own increment with its own A/B.
- **★ ONE THING WORTH NOT RE-DERIVING when it is taken:** the 2026-12-28 finding that
  `calibrate-weights` on a CODON model still diverges cross-tier (port-debt I-33) is about this same PILOT,
  on a different model family.  Whoever rethreads `CalibFixture` should re-run I-33's probes afterwards —
  if the codon divergence is also a pilot-vs-chain seam, one change closes both, and if it is not, the
  rethread will have ruled it out cheaply.

### ⛔⛔ I-42. `calibrate-weights`' topology statistics depend ONLY on the taxon count — on BOTH tiers (GitHub #79, opened 2026-12-29)

**Found by executing I-33's step 1 (*"re-run the three codon probes on a ≥6-taxon fixture"*).  Step 1 is
ANSWERED — and the answer turned out to be a much larger, SHARED defect than the codon question it came
from.**

**✔ I-33 STEP 1, ANSWERED.** On a purpose-built 6-taxon / 12-codon stop-free fixture (105 unrooted
topologies, up to 5 distinct codons per site), the reference STILL returns byte-identical statistics for a
codon model, a MISMATCHED protein model, and no model at all — at both grid points.  ⇒ the *"a 3-topology
space makes coincidence cheap"* explanation I-33 flagged is **eliminated**.

**⛔⛔ AND THE REAL FINDING IS BIGGER: the statistics are a PURE FUNCTION OF THE TAXON COUNT.**  Same flags
throughout (`-m lg.json --grid 1 --iterations 60 --seed 1`):

```text
  6x12 conserved protein         topoESS=4.1  esjd=1.076  accept=48.1%  frozen=0%   native == reference
  6x24 divergent, long branches  topoESS=4.1  esjd=1.076  accept=48.1%  frozen=0%   native == reference
  6x18 random protein            topoESS=4.1  esjd=1.076  accept=48.1%  frozen=0%   native == reference
  6x300, THREE STRONG CLADES     topoESS=4.1  esjd=1.076  accept=48.1%  frozen=0%   native == reference
  6x36 NUCLEOTIDES (codon file)  topoESS=4.1  esjd=1.076  accept=48.1%  frozen=0%   (native refuses codon)
  ---- and it DOES track n ----
  n=4 7.8/0.733/33.3   n=5 4.3/1.560/51.9   n=6 4.1/1.076/48.1   n=7 4.3/2.684/40.7   n=8 4.2/3.003/51.9
```

- **★ THE STRONG-SIGNAL CASE IS THE CONTROL THAT RULES OUT SATURATION**, and it is the whole reason this is
  a finding rather than a reading.  A 6×300 alignment built as three near-identical clades — where the
  likelihood MUST overwhelmingly prefer one topology — returns *exactly* the same four numbers as 6×18
  random noise.  Without that cut, "weak data, so everything accepts" would be the obvious counter-reading.
- **★ EVERY ACCEPTANCE RATIO IS OUT OF EXACTLY 27 PROPOSALS** (60 iterations × 3 reps at the default pilot
  mix), and the ACCEPTED count varies with `n` alone ⇒ at fixed `n` the same 27 proposals accept the same
  number of times whatever the data is.  That arithmetic is what turns "the numbers look similar" into "the
  accept decision is data-independent".
- **✔ LOCALISED TO THE PILOT, NOT THE CHAIN.**  Running the ORDINARY chain with the pilot's exact move mix
  on the 6×300 fixture gives a data-dependent trajectory — 12 distinct logL, first
  `logL = -6344.87002127831`.  So the engine reads the data and the pilot's statistic does not.
  ★ A corroborating oddity with the same cause: `calibrate-weights` ACCEPTS an input whose `#=GF NH` tree
  `mcmc` REJECTS (`no branch length for edge (2,4)`), because the pilot BioNJs its own tree and never reads
  the input's.
- **⛔ WHY NO GATE CAUGHT IT, and it is structural rather than an oversight:** every cross-tier gate here is
  DIFFERENTIAL and both tiers agree **exactly** — a differential comparison is blind to a shared defect by
  construction ([[absolute-oracle-tier-catches-shared-defects]]).  No amount of cross-tier work would have
  found this; it took asking what the number MEANS.
- **⚠ WHAT IS NOT ESTABLISHED.**  The mechanism is localised only to *"the pilot, not the chain"*.
  `referenceFixture` DOES encode the rows and build `h0` via BioNJ from them, so the data reaches the
  fixture; why the accept decisions are then insensitive to it is untraced.  ⛔ And the separate CODON
  divergence I-33 records was **not re-measured** here, because the native still refuses a codon `-m` — what
  IS newly established is that on PROTEIN the two tiers agree exactly (4 of 4 fixtures), which re-frames
  I-33's *"the native's numbers move with the model"* observation rather than confirming it.
- **⇒ DISPOSITION:** `calibrate-weights`' codon refusal is still a `Port` row, but its PREMISE has moved: the
  statistic it would have to reproduce is one that does not depend on the data on either tier.  ⬜ Porting it
  faithfully would mean reproducing that.  Decide after #79, not before — and note this is exactly the
  `FAITHFUL-NOT-OPTIMAL` register's shape, one step worse: not "faithful but suboptimal" but *faithful to
  something that does not do what its own help text says*.

### ✅ I-43. The `Precondition` audit I-34 asked for — ZERO real gaps in 11 probed rows, and the class's stated REASON is wrong for 2 of them (opened and closed 2026-12-29)

**I-34 recorded that two capability gaps had been found hiding in `Precondition` and said plainly what it
did NOT establish: *"the other 205 rows in those classes are unaudited."*  This is the audit, on a
reproducible random sample.**

**Method.** The register's 324 rows were extracted from `refusal_register.rs` (the parse is checked against
`STATED_ROWS` = 324 and `Precondition` = 59, so the population is the real one), and **12 of the 59
`Precondition` rows** were drawn with a FIXED seed so the sample is reproducible and not cherry-picked.
Each was probed on BOTH tiers with argv chosen to trigger that row's own condition.

```text
  probed                                11 of 12   (row 8, --indel-kappa-max, needs a model AT the prior
                                                    bound to trigger; not cheaply reachable, not probed)
  MIRRORED (both tiers refuse)           9 of 11
  reference RUNS but SILENTLY IGNORES    2 of 11   --trait-data (without --trait-ctmc)
                                                   --weight-cat-topology (without --sample-cat)
  real capability gaps                   0 of 11
```

- **★★ THE TWO HITS ARE THE CLASS'S REASON BEING WRONG, NOT A CAPABILITY LOSS — and that distinction is the
  result.**  `Precondition` means *"the reference requires the same, so refusing narrows nothing"*.  ✔ The
  reference does NOT require either flag's companion: it runs to exit 0.  ⛔ But it **silently ignores** the
  flag — ✔ MEASURED, the per-iteration trace is BYTE-IDENTICAL with and without it in both cases.  ⇒ the
  rows' CONCLUSION holds (refusing narrows nothing real) while their stated REASON is false, and the
  **native is the stricter and better tier** (the issue-#159 silent-drop class, in the reference).
  ⚠ Annotated in place rather than re-classed: neither `MirroredRefusal` (the reference does not refuse) nor
  `Port` (there is no capability to gain) fits, and inventing an eleventh class for *"the reference accepts
  and discards"* on two rows would be a worse change than recording the measurement on the rows.
- **⇒ WHAT THIS SAYS ABOUT THE 2026-12-28 PAIR: they were not the tip of a systematic understatement.**  In
  this sample the real-gap rate is **0 of 11**.  ⚠ With 11 observations that bounds the rate loosely, not
  tightly — a rate of ~10 % would produce zero hits here about a third of the time — so the honest claim is
  *"no evidence of a systematic understatement in `Precondition`"*, never *"there are none"*
  ([[a-null-measurement-proves-less-than-you-think]]).
- **⛔⛔ AND THREE OF MY TWELVE PROBES WERE INVALID ON THE FIRST PASS, ALL REPORTING "MIRRORED" FOR THE WRONG
  REASON.**  The native's `consensus-tree` REQUIRES `--model`, which I omitted, so three rows exited **2** on
  a clap argv error rather than on the refusal under test — and my verdict function read *"both non-zero"*
  as mirrored.  ⇒ re-probed with `--model`, all three are genuinely mirrored.
  ★ **A verdict function keyed on "both exit non-zero" cannot tell a mirrored refusal from two different
  argv errors**, which is [[an-invalid-probe-reads-as-the-answer]] in the AGGREGATOR rather than in one
  probe.  The fix that would have caught it automatically: require the native's stderr to CONTAIN the row's
  own message before scoring the probe at all.
- **⛔ AND MY FIRST EXTRACTOR SILENTLY SAMPLED FROM 81 % OF THE POPULATION.**  A regex over
  `message: "([^"\\]|\\.)*"` found **261** of 324 rows and **52** of 59 `Precondition` — it cannot read the
  backslash-newline continuations this file uses for long messages, so it dropped the LONG ones.  ⇒ the
  sample would have been biased toward SHORT messages, i.e. toward the simple I/O preconditions and away
  from the composition rows where a hidden gap would actually live.  ✔ Caught by checking the parse against
  `STATED_ROWS` before drawing — which is the only reason this audit is about the real population.
  ★ *Check a sampling frame against a known total before you sample from it.*
- **⬜ STILL UNAUDITED:** the 65 `ArgumentValidation` and 86 `ErrorPropagation` rows, and the other 47
  `Precondition` rows.  ⚠ The two classes left are a priori much less likely to hide a capability (they are
  about malformed VALUES and I/O failures), which is why `Precondition` was sampled first — but that is a
  prior, not a measurement, and it is exactly the kind of prior this register has been wrong about before.

### ◐ I-31 — SLICE 1 SHIPPED 2026-12-29 (the relabel branch), and the SIZING IS CORRECTED IN A SPECIFIC WAY

**The row's `L` re-size stands for the cluster as a whole, and its *per-function* inventory was right —
✔ re-verified 2026-12-29, 12 of the 14 named functions are still ABSENT.  What was wrong is the inference
drawn from it.**

**⛔⛔ THE INVENTORY COUNTED THE FOURTEEN NAMED FUNCTIONS AND NOT THE INFRASTRUCTURE BENEATH THEM.**
✔ MEASURED: `rust/src/engine/submodels/tkfdp.rs` is **2,312 lines** and already carries
`tkfdp_block_members`, `tkfdp_block_cluster_id`, `tkfdp_reassign_sweep`, `tkfdp_ppmarg`,
`tkfdp_sub_logl`, `tkfdp_log_prior`, `TkfDpResident`/`TkfDpSampled` with the partition as
`FxHashMap<String, String>`, and `tkfdp_block_sizes`; `engine/coord_keys.rs` has `column_coords_key`;
and `topology/regraft.rs:723` already has the **`pin_cols` seam** that `split_and_align` consumes.
⇒ **"does the port already have the pieces?" has a DIFFERENT ANSWER PER BRANCH** of this hook, and for the
relabel branch the answer is **yes**.  ⚠ That does not soften the row: the born-only repair and the
annealed ladder still need primitives that do not exist.  It means the row is a SEQUENCE of slices with
very different sizes, not one L-shaped lump — which is what makes it startable at all.

**✔ THE SPEC GATE IS CLEAR — checked FIRST, because a spec gap would be a permission question and not a
coding one.**  `\secref{tkfdp-column-changing}` specifies the entire `unpair → realign → repair`
decomposition, the accept ratio `\eqref{eq:tkfdp-column-changing-accept}`, the *"why the prior cancels"*
argument, the **pinned-pair special case** (`C' = C`, no repair, no key redrawn), and the **annealed
repair** paragraph with its ladder `f_β ∝ P_CRP·exp[β·ΔΣ_W]`, apex `β = 0`, foot `β = 1/T_coup^c`.
⚠ `main.tex:6635` DOES say *"Two extensions are deferred: (i) the column-changing repair…"* — but that is
the **CAT-Poisson** section deferring it for CAT, and it points *at* `\secref{tkfdp}` for the bookkeeping.
⇒ **no amendment is owed**, and the port can be written against the spec with the reference as the
executable check, which is the strongest position available.

**✔ SHIPPED: `tkfdp_trees_equal`, `tkfdp_column_keys`, `tkfdp_reassign_bookkeeping`** — the relabel branch,
i.e. the spec's pinned-pair case and the path the reference's own doc calls *"the path the S-1 pinned
realign and reattachMTM use"*.  ★ **The oracle is the REFERENCE'S OWN TEST CASE, ported**:
`ts/__tests__/column-crp-reassign.test.ts :: "drops dead columns, re-singletons orphans, adds new
singletons, flags new+orphaned"` builds a fixture with one stale pair, one surviving pair, a dead
singleton and two unpartitioned columns, and asserts the outcome entry by entry — so the expected values
are the reference's, not re-derived from this port.  Plus three cells it does not have: the identity on an
already-consistent partition, the n-ary shrink (a block of three losing one member), and the `trees_equal`
discriminator.

- **⛔⛔ AND MY FIRST FIXTURE COULD NOT EXPRESS WHAT IT WAS TESTING — caught by the non-vacuity assert.**
  Omitting the INTERNAL-node rows the reference supplies (`['X','*****'],['Y','*****'],['Z','*****']`)
  leaves no homology path between the leaves, so `build_msa` read the 4×5 alignment as **20
  single-residue columns** and every "new singleton" assertion became unreachable.  ✔ The
  `real.len() == 5` assert fired immediately.  ⇒ *a fixture ported without its ancestral rows is a
  different fixture*, and the column-count floor is what distinguishes the two.
- **⚠ ONE DELIBERATE DIVERGENCE, measured inert, and it must be re-settled by the NEXT slice.**  The
  flagged set is CANONICAL (sorted) here and INSERTION-ORDERED in the reference (its `origBlocks` order is
  the JS `Map` insertion order of the partition, which `FxHashMap` has no analogue for).  ✔ MEASURED
  unobservable today: `cluster.toReassign` appears in `engine/slots.rs`'s vocabulary and is read by
  **nothing** in `rust/src/`, and the shipped sweep's own doc records that `flagged` *"is empty under fixed
  alignment and omitted, rng-identically"*.  ⛔ It becomes observable the moment a realign can create
  columns, so `--tkfdp-realign` owes it an answer — and sorted is the side this project's own
  canonical-enumeration rule is on.
- **⚠ NO PRODUCTION CALLER YET, and the `#[allow(dead_code)]` says so with its retirement named.**  Nothing
  user-visible changed: all three TKF-DP refusals still stand.  The allow is not *"might be useful later"* —
  the functions are pinned by the reference's own case — and it comes off when the next slice lands.

**⬜ THE NEXT SLICE, sized from the reference's producer:** the `proposeRealignAnchors` hook that
`--tkfdp-realign` needs.  ✔ MEASURED: `ts/cluster/pinned-realign.ts` is **179 lines / 7 functions**
(`pinnedRealignSpans`, `nSpansForRegion`, `selectPinnedRealignSpan`, `spanToEnvelopeCoords`,
`relabelCoupledPartitionByDelta` + two predicates), and the Rust side it plugs into — `pin_cols` →
`split_and_align` — **already exists**.  ⛔ It is NOT a mechanical port: it carries its own detailed-balance
obligation, the env-proposal Hastings that `\secref{tkfdp-column-changing}` argues cancels exactly
("pins preserved + partition (hence nSpans) invariant"), and that cancellation must be PROVEN rather than
observed ([[reason-dont-experiment-for-db]]).  ⇒ its own increment, with its own byte-neutrality A/B on
the realign movers it touches.

### ◐ I-31 — SLICE 2 SHIPPED 2026-12-29 (the pinned-span selector), and it CORRECTS my own sizing of slice 2 from an hour earlier

**✔ SHIPPED:** `tkfdp_pinned_realign_spans`, `tkfdp_select_pinned_realign_span`, the two predicates
(`is_pin_for_region` / `touches_region`) and the `PinnedRealignSpan` struct — the anchor selection of
`\secref{tkfdp-column-changing}`'s **"Pinned-pair realign"** paragraph.  ★ All **seven** cells are ports of
`ts/__tests__/pinned-realign.test.ts`'s own describe, **including its mock-context construction**: the
reference builds the selector's input as a bare ordered column list plus per-column hashes, which is
exactly the Rust selector's signature, so both tiers are handed the SAME input and the expected values are
the reference's.  (Plus one cell the reference does not have — the `min(n−1, floor(u·n))` clamp at `u = 0`
and `u = 1.0`, because an off-by-one there picks a different envelope on a measure-zero draw that no byte
gate on ordinary seeds would reach.)

**✔ PROVEN TO BITE on the cell that discriminates:** removing the WALL rule — so a coupled indel column no
longer separates two matches — turns `a_coupled_indel_wall_between_two_matches_blocks_the_span` RED and
nothing else.  That is the cell separating a correct selector from one that merely filters for pins, and a
selector without it would realign *across a paired column*.  Source restored byte-exact (`sha256sum -c` OK).

**⛔⛔ AND IT CORRECTS WHAT I WROTE ABOUT SLICE 2 AN HOUR EARLIER.**  Slice 1's note said the next slice was
*"179 lines / 7 functions, and the Rust side it plugs into — `pin_cols` → `split_and_align` — already
exists"*.  ✔ The PLUMBING half is true and better than stated: `align/moves.rs:1522`
`uniform_admissible_log_env_coords_prob(msa, nodeset, env_coords)` takes exactly this `[colL, colR]` shape,
and the movers already fold `log_env_rev − log_env_fwd` per owner arm.  ⛔ **The OWNER ARM does not exist**:
`MoveCtx.sub_owner` *"forces `tkfdp` to `None` when the ctx is built"* (`moves.rs:451`) because tkfdp
*"declares no move restrictions at all, so routing it here would change which factor a `--sample-tkfdp`
realign scores"*.  There is a `cat_arm`, an `so_arm` and an `md_arm`, each with its own
`*_realign_fold`; there is **no `tkfdp_arm`**.
★★ **THE GENERALISABLE FORM, and it is the second time this session the same question was asked at the
wrong altitude:** *"does the port already have the pieces?"* must be asked of the **ARM**, not just of the
**SOCKET**.  A seam that accepts the right SHAPE is not the same as a consumer that knows what to do with
it.  (The first time was I-41, where `getRepresentativeDense` landing made `calibrate-weights` look near
and the pilot turned out to score with the blocky mixture.)

**⬜ WHAT REMAINS FOR `--tkfdp-realign`, now named precisely rather than estimated:**
1. a **`tkfdp_realign_fold`**, the analogue of `cat_realign_fold` (`moves.rs:926`) — the DB-bearing part;
2. a **`tkfdp_arm: Option<&mut TkfDpResident>`** threaded through `align_branch` / `align_node` /
   `align_subtree`, mirroring `cat_arm`, which also means revisiting why `MoveCtx` zeroes `tkfdp`;
3. feeding the selected span as `box_cols` and folding the PINNED env-coord density (`−log n_spans`) in
   place of `uniform_admissible_log_env_coords_prob` — ⚠ at the **bit-load-bearing add position** the
   existing arms document (`rewind_hr = log_proposal_ratio` FIRST, then the env term, then the target);
4. `relabelCoupledPartitionByDelta` — the seqpos-shift re-key for LENGTH-CHANGING realigns.
   ★ Not needed for `alignBranch`, where the reference's own note says `δ ≡ 0` makes it the identity, so a
   branch-only first cut would skip it;
5. slice 1's `tkfdp_reassign_bookkeeping` as the post-move hook.
⇒ **(1)+(2) are the increment**; (3) is mechanical once they exist; (4) is optional for a branch-only cut.
⛔ The DB obligation is NOT discharged by the selector being symmetric: the spec argues the anchor term
cancels *because* `n_spans` is invariant, and that invariance has to be **proven for the Rust movers'
forward/reverse pair**, not observed on seeds ([[reason-dont-experiment-for-db]]).

**⚠ TWO SLICES OF REFERENCE-PINNED PRIMITIVES WITH NO CALLER, and I am naming that rather than letting it
accumulate.**  Nothing user-visible has changed in either: all three TKF-DP refusals still stand.  The case
for shipping them separately is that each is verified against the reference's own oracle and the remaining
work is now a single-purpose, DB-bearing change to byte-gated movers instead of a change entangled with
four unported primitives.  ⛔ The case against is real too: a third such slice without wiring would be
avoidance, so **the next increment on this row must be (1)+(2) or nothing.**

### ⛔⛔ I-44. The cited-absence census could not read the claim my own port falsified — TWO independent holes, both measured (opened and closed 2026-12-29)

**Found by asking, immediately after I-31 slice 2, whether my own instrument caught the claim that slice
had just made false.  It did not — and the reasons were two separate defects, neither of which is the
limitation the census documents about itself.**

The W5 row `_stat_pinned_realign_db.test.ts` carried, as blocker (1), *"port `pinnedRealignSpans` + the
`proposeRealignAnchors` seam into the Rust engine (`grep -rn "propose_realign_anchors|pinned_realign_spans"
rust/src` is EMPTY)"*.  Slice 2 ported the selector, so that grep now returns **four hits**.  The census
stayed GREEN.

- **⛔ HOLE 1 — THE EMPTINESS IDIOM DID NOT INCLUDE "is EMPTY".**  `EMPTINESS` matched *"returns
  nothing / no hits / empty"* and *"ZERO hits"*; the row writes *"… is EMPTY"*, so `absenceClauses`
  returned **0** for it and the claim was never read at all.  ⚠ This is the SECOND bounded-idiom miss this
  estate has paid for in a census today — the help census's `NARROWING_CLAIMS` list was widened once for
  exactly the same reason, and its landmark had NAMED the limit (*"a future author who invents a new way to
  say it is invisible to it"*).  Here the "future author" was a row that already existed when the census
  shipped.  ⇒ widened.
- **⛔ HOLE 2 — THE DEFINITION PROBE COULD NOT SEE A MODULE-PREFIXED NAME.**  The probe was
  `\b(?:fn|struct|…)\s+<name>\b`, so `fn tkfdp_pinned_realign_spans` does not match a claim about
  `pinned_realign_spans` — the `\s+` anchors the name to the keyword.  ★ And the prefix is not a mistake:
  `tkfdp_` is that module's own convention (`tkfdp_block_members`, `tkfdp_reassign_sweep`, …), so the name
  is right for the codebase and invisible to the census.  ⇒ relaxed to `\s+[A-Za-z0-9_]*<name>\b`.
  ⚠ **The `RUST_DEFINERS` anchor STAYS**, and the distinction is the point: a bare CALL SITE falsifies
  *"grep returns nothing"* but does NOT answer *"is there a Rust peer"*, which is what these rows ask.
  ⛔ And the anchor is NOT what excludes comment mentions — `stripRustComments` already does that before any
  probe runs — so loosening the NAME half costs nothing it was protecting.
- **✔ THE PAYOFF IS LARGER THAN THE ONE ROW.**  Widening the idiom brought **two previously-unread claims**
  under audit: `dp6b-annealed-repair` (`repair_bookkeeping|annealed_repair|coupling_beta_ladder`) and
  `_stat_mixdom_train_sbc` (`simulate_mixdom`).  Both HOLD.  The one that did not — `_stat_pinned_realign_db`
  — is corrected in its row, which now names the Rust symbols and says plainly that the SEAM, not the
  selector, is the surviving half.
- **★ WHAT MADE THIS FINDABLE AT ALL: asking the instrument about a change I had just made.**  Nothing
  prompted it — the census was green and the port was done.  ⇒ *after landing a change that should falsify
  a register claim, check that the register NOTICED*; a green census after such a change is evidence about
  the census, not about the register.
- **⚠ WHAT IS STILL TRUE AND UNFIXED:** the census checks the SEARCH, never the CONCLUSION drawn from it
  (its own documented limit, with `multifamily` → `sharedtree` as the recorded instance).  And the idiom
  lists remain bounded — the `claimed` COUNT literals (now 12 unit / 2 stat) are the only thing that makes
  a silent drop to zero visible in review, because a census whose idioms stop matching reads as *"no claims
  to check"*, which is indistinguishable from *"every claim passed"*.

### ◐ I-31 — (1)+(2) ATTEMPTED 2026-12-29: the CAPS half is done and inert, the MOVER is not, and I am saying so rather than reporting a third slice

**⛔ I DID NOT FINISH WHAT WAS ASKED.**  The previous note committed to *"(1)+(2) or nothing"* — the
`tkfdp_realign_fold` plus the arm wiring.  What landed is the **capability half**: the `pinned_realign`
opt-in on the wire/config and the conditional align-branch bar.  The MOVER did not.  Stopping at a clean
boundary beat leaving a half-wired capability in a byte-gated mover, and `--tkfdp-realign` is still
REFUSED, so nothing here is reachable.

**✔ WHAT LANDED, and it is infrastructure rather than another orphan primitive:**
* `X5TkfDp::pinned_realign` + `TkfDpCfg::pinned_realign` — the port of TS `opts.pinnedRealign`.
* `check_owner_caps` gained a `pinned_align_branch` parameter that lifts the align-BRANCH bar for the
  `tkfdp` row ALONE, supplied from the resident in `EngineState::new` and from the wire in
  `owner_caps_refusal`.  ⚠ A malformed/absent wire reads `false`, i.e. the default refusal — the safe
  direction, since a parse failure can only make the CLI refuse a composition, never admit one.

**★★ AND THE SCOPE COLLAPSED ON A MEASUREMENT I SHOULD HAVE TAKEN FIRST.**  ✔ `run-analysis.ts:286-287`:
`const keepAlignBranch = !!opts.tkfdpRealign;` filtered with `!(keepAlignBranch && k === 'alignBranch')`.
⇒ the flag keeps **`alignBranch` ALONE** live; alignNode and alignSubtree stay disabled.  So a branch-only
port is **EXACTLY FAITHFUL, not a narrowing** — and `relabelCoupledPartitionByDelta` drops out entirely,
because the reference's own note says a single-branch realign changes no node length (`δ ≡ 0`) and the
re-key is the identity.  ⚠ Slice 2's note had listed that re-key as remaining work; it is not.

**⬜ THE MOVER, now scoped to the line:**
1. thread the §X3 **2-anchor box** through `align_branch_core` — ✔ MEASURED present already:
   `align/kernels.rs:709-710` `align_nodes` takes `pins` AND a local-envelope box `[x1,y1,x2,y2]`, and
   `align_branch_core` passes `None, None` for both.  Five movers share that helper, so the parameter
   touches all five (each passing `None`, i.e. byte-identical).
2. `align_branch_move_tkfdp`, mirroring `align_branch_move_cat`: prefix → core on
   `ProposalSpace::decoupled_base` (⚠ TKF-DP declares `realignDecoupledFactors:
   ['substitution-felsenstein', 'coupling-excess']`, so BOTH are stripped from the proposal) → target via
   `SubFactor::TkfDp(rs, t_sub)`, which already exists.
3. resolve the chosen span's two anchors to `(mPos, xPos)` on the `(u,v)` frame and fold
   `log_env_rev − log_env_fwd = 0` under partition invariance — ⛔ to be PROVEN for the Rust
   forward/reverse pair, not observed on seeds.
4. dispatch in `state.rs`'s alignBranch block beside the cat/mixdom/summed-out arms; lift the refusal.
5. a cross-tier parity gate — mandatory, this is a new capability.
★ `alignBranch`'s prior delta is *provably exactly 0.0* (its own comment: no branch-length change), and the
CRP prior cancels under `C' = C`, so the fold has no prior term at all — simpler than `cat_realign_fold`,
which carries both.

**⛔⛔ AND `cargo build` PASSED THREE TIMES WHILE `cargo test` FAILED.**  Adding one field to `TkfDpCfg` and
one parameter to `check_owner_caps` broke **four `#[cfg(test)]` sites** (`slots.rs`, `engine/tests.rs`, two
in `move_classes.rs`) that the non-test build never compiles.  ✔ This is [[verify-a-guard-compiles-with-tests]]
hit again, on a signature change rather than on a new guard — and the tell was `cargo test` exiting **101
with ZERO `test result` lines**, which reads like a short suite rather than a compile failure.  ⇒ *a green
`cargo build` says nothing about the test profile*, and the row count is what distinguishes the two.

### ✅ I-31 — `--tkfdp-realign` PORTED 2026-12-29: `C::Port` 14 → 13, the first DECREASE in several increments

**(1)+(2) landed.** `align_branch_move_tkfdp` + the arm dispatch + the CLI wiring + the lifted refusal.
✔ **MEASURED: `alignBranch 21 accepted / 24 proposed`** under `--sample-tkfdp --tkfdp-realign`, and **no
`alignBranch` row at all** without the flag.  Gated by `ts/__tests__/native-cli-tkfdp-realign.test.ts` (4
cells), byte-neutral across **10 of 10** A/B configurations against a HEAD-built baseline.

**⛔⛔ THREE REAL BUGS, EACH FOUND BY MEASUREMENT AND NONE BY READING.**
1. **A DEAD SAMPLER: 184 proposals, 0 accepts.**  Instrumenting showed 14–19 coupled pairs but `spans = 0`
   always, then `touch = 0` — the realigned region's nodes appeared in NO column.  Root cause: the fixture's
   history carried **no ancestral sequences**, so `build_msa` made every residue its own single-node column
   and a PIN (present at BOTH branch ends) was impossible.  ★ The SAME fixture shape that bit slice 1's
   first test.  ⇒ *a fixture without ancestral rows cannot express any move that needs a two-sided column.*
2. **The FORWARD guide.**  `band_env` panics (`"local-envelope realign forward requires a guide pair"`) if a
   §X3 box arrives without a guide, and the default `band_width` is INFINITY.  `regraft.rs` already
   documented the contract — *"built when banding OR pinning"* — and `align_branch_core` honoured only the
   banding half.
3. **The REVERSE guide, which is why fix 2 did not take.**  `band_env` is called by BOTH `align_nodes` and
   `log_align_nodes_prob`.  Patching only the forward side left the IDENTICAL panic at the IDENTICAL line.
   ⇒ *a one-sided fix to a two-sided contract reproduces the original symptom exactly*, which reads as "the
   fix didn't work" rather than "the fix was half-applied".

**★ A NEW FIXTURE THAT UNBLOCKS MORE THAN THIS ROW: `ts/__tests__/__data__/dna-c2.json`** — a 2-class DNA
mixture (an 8-state blocky against lg-c10's 200), plus `dna-anc4.stk` (a 4-taxon DNA Stockholm WITH
ancestral rows).  TKF-DP costs ~15–60 s per iteration on lg-c10 on both tiers, which is why this capability
had no affordable gate; 800 iterations on the small pair run in minutes.  ⬜ The cross-tier TKF-DP cuts the
register records as unaffordable should be revisited on it.

**⛔ AND A GUARD CAUGHT MY HAND-WRITTEN FACTOR — the one built after the nine-hand-spellings increment.**
`engine_likelihood_sites_do_not_hardcode_the_resident_sub_factor` flagged
`SubFactor::TkfDp(rs, t_sub)` in the new arm.  ⚠ It is CORRECT there (a pinned realign leaves the partition
invariant, so there is no patched state to score) and it cannot dispatch through
`MoveCtx::target_likelihood()` because `MoveCtx` forces `tkfdp` to `None`.  ⇒ declared as an exception —
and the constant was **RENAMED** `RESIDENT_FOLDED_ALLOWED_FNS` → `RESIDENT_FACTOR_ALLOWED_FNS`, because the
first four entries are decoupled-BASE folds and this one is not: keeping the old name while adding it would
have been a comment lying about the code.
⬜ **THE PRINCIPLED FIX, NAMED AND NOT TAKEN:** let `MoveCtx` carry `tkfdp`, which deletes the hand-spelling.
Not taken because `sub_factor()` is read by every realign/topology/branch-length `cur_ll` refresh, so
carrying it changes what a SHIPPED `--sample-tkfdp` run scores — its own increment, its own A/B.

**⬜ STILL OPEN ON THIS ROW:** `--weight-tkfdp-topology` (the born-only repair: `repair_bookkeeping` +
`reduce_to_cred` + `apex_cred_draw` + `seat_column`, all still absent) and `--tkfdp-anneal-rungs` (the
ladder).  ⚠ Slice 1's `tkfdp_reassign_bookkeeping` is STILL uncalled: the pinned realign needs no post-move
relabel precisely because `C' = C`.  It is the born-only repair that will consume it.

### ⛔ I-45. A THIRD stale-pin incident, and a THIRD guard design measured and refused (opened 2026-12-29)

**CI went red on the `--tkfdp-realign` port: `native-cli-tkfdp.test.ts` pinned
`--tkfdp-realign refused (exit 1, deferred-by-name)`.**  Re-baselined strictly stronger (the cell now
asserts it RUNS, writes a Stockholm, and that the retired wording is GONE).  ⚠ Local gates were all green:
the register census, the help census and the deferral census ALL passed, because **none of them reads a jest
assertion**.

**⛔⛔ THE POINTED PART: the fix was already written down, in this increment's own commit message.**  The
codon-chain landmark states it — *a commit that lifts a refusal owes the tier that pins it; grep
`ts/__tests__/` for the flag before pushing* — and I had just re-typed that sentiment while committing the
port.  Knowing the rule, and having it in the buffer, did not produce the grep.  Three occurrences now.

**✔ A THIRD GUARD DESIGN, MEASURED AND REFUSED — recorded so nobody proposes it a fourth time.**
```text
  2026-12-28  census over `.toContain` NEEDLES      REFUSED: of 279 literals only 11 carry a refusal
                                                    idiom, and NONE of the needles that broke was among
                                                    them — inert on exactly its own class.
  2026-12-29  census over TEST NAMES                REFUSED: 101 names say "refused" AND name a flag, but
                                                    they are dominated by PERMANENT refusals of
                                                    COMBINATIONS (`--families with --replica`, `--trace
                                                    equal to the input`).  Demanding a live refusal row
                                                    for each would fire on correct tests.
  2026-12-29  pre-push diff of the REGISTER         REFUSED, and this one was WRITTEN and then DELETED:
                                                    it flagged `--sample-tkfdp` across 22 suites, because
                                                    the removed row's own message says "--sample-tkfdp is
                                                    cap-2 FIXED-alignment" in prose.
```
★★ **THE COMMON CAUSE, which is why a fourth attempt should look elsewhere: *"which flag does this refusal
refuse?"* is not recoverable from the text.**  A refusal message names the flag it refuses AND the flags it
suggests instead AND the owner it composes badly with, in one sentence, and no lexical rule separates them.
⇒ every text-keyed design either misses the real cases or fires on correct ones.
⬜ **WHERE A FOURTH ATTEMPT COULD WORK, named not taken:** compare the *binary's* refusal SET before and
after — `extract_refusals()` already derives it, so a check could diff the old and new sets and report the
flags whose refusals genuinely disappeared.  ⚠ It needs the PREVIOUS commit's register source, not the
previous binary, so it is a cheap `git show HEAD:… | extract` rather than a second build.  That is a real
design; it is not built here because the session's remaining budget is better spent elsewhere and the grep
costs three seconds.

### ✅ I-31 — the `--tkfdp-realign` CROSS-TIER GATE landed 2026-12-29, and the small fixture is what made it possible

**The port shipped with an honest gap named in its own commit: the native was pinned to propose-and-accept
and to match the reference's SCOPE, but no run compared TRAJECTORIES with TypeScript.**  Closed.

✔ **6 of 6 cross-tier cuts BYTE-IDENTICAL on the per-iteration TRACE *and* `-o`** — three seeds, two
`--weight-align` settings, a 120-iteration cut, a `--weight-tkfdp-potts` cut, and — the discriminating one —
a cut with the reassign sweep OFF, so the partition is FROZEN and a bookkeeping divergence would have
nowhere to hide.  23–96 distinct logL per cut, so every chain genuinely moves.

**★★ THE FIXTURE IS THE WHOLE REASON THIS WAS AFFORDABLE, and the numbers are worth keeping.**  The
reference runs this argv in **2.0 s** on `dna-c2.json` (a 2-class DNA mixture, 8-state blocky).  The same
comparison on `lg-c10` is the one this register records as unaffordable — ~15–60 s PER ITERATION on BOTH
tiers, which is why `--sample-tkfdp` had no cross-tier gate of any kind before today.
⇒ **a capability can be untestable purely because of its fixture**, and the fix is a smaller fixture rather
than a faster gate.  ⬜ The other TKF-DP cuts this register calls unaffordable (`--rate4site ×
--sample-tkfdp`, the `--replica × --sample-tkfdp` carry) should be revisited on `dna-c2.json`.

⚠ What the gate still does NOT cover: `--weight-tkfdp-topology` and `--tkfdp-anneal-rungs` remain refused,
so no cut exercises the born-only repair or the ladder — those are the surviving halves of I-31.

### ★★★ I-46. THREE BLOCKERS IN ONE DAY WERE FIXTURE ARTIFACTS, NOT ENGINE GAPS (2026-12-29)

A pattern worth naming, because it changes what *"re-measure the row"* should mean.  Three rows that read
as blocked on missing machinery were blocked on **the fixture somebody happened to try**:

```text
  --tkfdp-realign              "184 proposals / 0 accepts"      the fixture had NO ANCESTRAL ROWS, so `touch`
                                                                was 0 and no pin could exist.  A DEAD sampler
                                                                that an exit-0 gate would have certified.
  --rate4site x --sample-tkfdp "both tiers exceed 900 s on      `dna-c2.json` runs BOTH tiers in ~2 s; the
                                every fixture tried"            sidecars then DISAGREE => a funded Port row
                                                                where a parity cell was expected.
  --s-coup / --ladder-coup     "measured UNOBSERVABLE at        on `dna-c2.json` the chain is NOT saturated
                                every cut -- the chain is       (pottsSlide 21/23, not 4/4) and --s-coup moves
                                SATURATED at 100% acceptance"   both the trace and -o.  NOT an rng phase shift:
                                                                0.7 and 2.0 differ FROM EACH OTHER.
```

**★★ THE COMMON MECHANISM: all three blockers were statements about a MEASUREMENT, and every measurement
carries its fixture as an unstated premise.**  *"Both tiers exceed 900 s"* means *on a 200-state mixture*.
*"The chain is saturated"* means *on a 4-taxon fixture with these weights*.  Neither sentence says so, and
once written down the premise is invisible — so the row reads as a fact about the FEATURE.

**⇒ THE PRACTICAL CHANGE: when re-measuring a row, the first question is now *"what fixture was this
measured on, and can the claim survive a different one?"*, not *"is the stated blocker still true?"*.**
The second question re-runs the same measurement and gets the same answer.

**★ WHY `dna-c2.json` KEEPS WINNING, stated so it is reused rather than rediscovered:** it is a 2-class DNA
mixture (8 states) where the shipped mixtures are 200-state protein ones.  That is a ~600× reduction in peel
cost, which is what converts *"~15–60 s per iteration"* into *"2 s per run"*.  It cost twenty lines of
generated JSON.  ⬜ Every remaining row whose blocker cites COST or SATURATION should be re-probed on it.

⚠ **WHAT THIS DOES NOT CLAIM.**  It does not say the three rows are now unblocked — `--rate4site ×
--sample-tkfdp` became MORE work, not less, and `--s-coup` is still a funded M.  What changed is that all
three became **gateable**, which is the precondition for porting them at all.  ✅ **AND THE FOURTH SUSPICION WAS CHECKED AND IS REFUTED — worth keeping, because the refutation is a
methodological point.**  `--tkfdp-sigma-h`'s ACCEPTANCE TABLE is identical at σ = 1, 8 and 30 (pottsSlide
21/23, reassignColumns 23/23), which reads exactly like the `--branch-omega` vacuity class.  ✔ It is NOT
inert: the per-iteration TRACES differ between all three (51 / 53 / 53 distinct logL).
⇒ **an acceptance table is a COARSE readout, and identical counts do not imply identical behaviour** — the
same NUMBER of accepts can land at different points in the chain.  ⚠ I nearly recorded this as a finding on
the strength of the table alone; writing it down as *unverified* is what forced the check.  Any future
vacuity claim built on an acceptance table owes a trajectory comparison before it is believed.

