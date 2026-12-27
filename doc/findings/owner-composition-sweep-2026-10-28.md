# Owner-composition sweep — 650 cells, native-vs-TS, at DEFAULT move weights (2026-10-28)

> ⚠ **SUPERSEDED IN PART (2026-12-27):** this finding's item 18 (`{mixdom, mixdom-sampled,
> summed-out} × --trait-ctmc`) records the composition as a DECLARED NARROWING with a measured
> CONSTANT 14.9491-nat / ~100-nat offset.  The composition is now **PORTED** (port-debt I-21) and
> byte-identical to the reference; the offset was re-measured twice and settled at a constant
> `-2.77996264317232`, the same number to 1e-14 for both owners.  Every other item stands.

**Status:** fixes SHIPPED + gated.  Probe phase 2026-10-28; fix phase 2026-10-29.
**Gates:** `ts/__tests__/native-cli-combination-matrix.test.ts` (the two new `2026-10-28 sweep:` describes,
31 tests) + 5 in `native-cli-flag-surface.test.ts` incl. a COMPLETE-SURFACE flag diff in `native-cli-flag-surface.test.ts` + 7 cargo guard tests (`engine/move_classes.rs`, `engine/state.rs`, `cli/validate_composition.rs`).

---

> ★ **SUPERSEDED IN PART — read `owner-composition-sweep-followup-2026-10-29.md` alongside this.**
> A follow-up pass RE-MEASURED these cells against the shipped fix and found three more defect shapes
> (a restated constant behind an owner-INDEPENDENT `--sample-indel` divergence; three more engine asserts
> with no graceful CLI mirror; a term-op ORDER divergence behind BOTH tkfdp silent wrong answers), plus the
> declarations §4 was missing.  It also CORRECTS this document in two places by measurement:
> **§2 row #4** ("IUPAC degenerate input — EVERY OWNER") was fixed for no-owner / +Γ / +I / cat / partition
> only, and the m·A compound owners still PANICKED; and **§4 item 8** (`--samples` "triggered precisely BY
> the owner") is owner-INDEPENDENT — `--samples --gamma 4` with no owner is refused too.

## 0. Why this sweep exists

`--summed-out-msa` **alone** was byte-identical native-vs-TS, and its own gate passed.  **Six of its
compositions were broken**: `--gtr` and `--invariable` were SILENT WRONG ANSWERS (both tiers exit 0, outputs
differ at byte 31), `--gamma` / `--sample-indel` / `--sample-raser` PANICKED at exit 101, and `--sample-cat`
ran natively where TS refuses.

**An owner's own gate passing says nothing about its compositions.**  That pattern had never been swept for
the other owners.  650 (owner × axis) cells were probed; 356 were adversarially re-verified.

---

## 1. The class patterns (the part worth keeping)

**No cell in this sweep was a numerics bug.**  Every one was a place where a convention was *restated by a
human* instead of *derived from one source* — the same finding as the Batch-C audit (where 7 of 7 active bugs
were a drifted hand list or a per-call-site human choice).

### Pattern 1 — a move site RE-SPELLS the likelihood factor by hand  *(the sweep's highest severity)*

Eleven `engine_likelihood(..)` call sites across two files hand-wrote one of the factor arguments instead of
reading the resident one, so `new_ll − cur_ll` carried a constant that does not cancel — **a wrong stationary
law**, and on accept the wrong value is written back into `cur_ll` and propagates.

| Site | Hand-written argument | Owners it broke |
|---|---|---|
| `engine/state.rs` arms 12–17 (pInvSlide, alphaSlide, exchBlockGibbs, freqBlockGibbs, gy94 ω, gy94 κ) | `IndelFactor::Rates{..}` literal instead of the resident `indel_factor` | electric-monk, mixfrag × {+Γ, +I, +I+Γ, `--gtr`, `--sample-gy-omega`} |
| `engine/state.rs` trait arms (3) | `sub_owner.sub_factor(..)` = base TKF92, clobbering a non-`engine_likelihood` owner target | mixdom, summed-out × trait |
| `engine/align/moves.rs` cat + branch-site realign folds | trailing `None` for the trait argument | cat, branch-site-omega-moving × trait |

Three facts make it ONE mechanism, not eleven coincidences:

1. **The correct precedent is adjacent in the same file.** Arm 11 (`indelSlide`) explicitly `match`es on
   `indel_factor` and handles `Override` / `ConstantZero` / `Rates`.  Arms 12–17 sit immediately after it.
2. **The error equals the owner's own factor contribution, exactly.** Every mixfrag cell's first divergent
   trace row is off by `−0.11494744132320989`, and `logL(no mixfrag) − logL(mixfrag)` at iter 1 measures
   `−0.1149474413232` independently.  `--mixdom --trait-ctmc` is a *constant* 14.9491 nat =
   mixdom(−331.166) − base(−316.217).
3. **A clean 2×2 factorial isolates the conjunction.** Owner alone → identical.  Slide alone → identical.
   Conjunction → divergent, in every combination tried.  Blast radius was then confirmed **by prediction**:
   arms 14/15 ⇒ `--electric-monk --gtr` diverges at iter 10 and `--mixfrag --gtr` at iter 29.

**FIXED AT ONE PLACE**, not eleven: `EngineState::indel_factor()` (the sibling of the existing
`EngineState::sub_owner()` / `SubOwnerRef::sub_factor()`) is now THE indel-factor dispatch, and `MoveCtx`'s
existing `trait_ref` is threaded into the two owner realign folds.  Guarded by three SOURCE-TEXT cargo tests
(`engine/state.rs mod factor_source_guards`): every `engine_likelihood(` call in the dispatcher must read its
indel factor from the resident value, its trait factor from the resident value, and the
`IndelFactor::Rates{lambda: *lambda, ..}` literal must survive at exactly ONE construction site.  A source
test is the only form that catches a NEW arm written the old way — which is exactly how the six drifted in.

`recompute_cur_ll` was a seventh instance of the same literal and is fixed by the same accessor.

### Pattern 2 — one function did not adopt its already-correct sibling

Two independent silent-wrong-answer defects, ten lines apart in `rust/src/io/mod.rs`, with the function that
does it RIGHT in the same file:

* `is_gap_token` was `it.next()==Some(gap_char) && it.next().is_none()` — one-char tokens only — so a codon
  gap `"---"` was not a gap.  Its own doc comment states the correct rule.
* The decode loop resolved residues with `index_of_residue(alphabet, t)` against the **base** alphabet, so
  every IUPAC degenerate code dropped the row.  Its comment claimed "as TS does" — a FALSE premise: TS routes
  through `tolerantInput` → `decodeResidue` lenient.

Both end identically: `ok = false` → no `seqs` entry → a degenerate zero-homology MSA → **exit 0 with a wrong
answer**.  And `parse_tree_and_msa_fixed_gaps_as_missing` (same file) already did **both** correctly.

Fixed: `is_gap_token` is now "all chars are the gap char"; the decode routes through
`extended_observed_alphabet` + `decode_residue(.., tolerance, false)`; `ParsedTreeMsa` reports
`uses_extended` so the caller installs the matching `ObsTable::iupac` (`NativeRunConfig::extended_obs`); both
false comments deleted.  `--strict-input` is now implemented (it was undefined ⇒ clap exit 2).

### Pattern 3 — a model-derived seed ran BEFORE the composition census

The same ordering error produced a panic in one place and a wrong refusal message in another:

* `commands/mcmc.rs` seeded GTR exch/freq from the C-mixture loader's **placeholder zero Q** *before* the
  `ActiveComposition` exclusivity census ⇒ **exit 101** (`gtr_params_from_rate_matrix: non-positive
  exchangeability sum`) where a correct named refusal already existed for 10 other owner pairs.
* The codon-alphabet precondition likewise fired before the census ⇒ `--sample-cmixture --sample-gy-omega`
  told the user "requires a codon model" instead of "each own the substitution factor".

Fixed by HOISTING the (flag-only) census above every model-/alphabet-derived seed and precondition.  The
model-load guard genuinely cannot cover the panic — with the owner present the C-mixture model *is* legal, so
execution legitimately proceeds past `require_profile_mixture_owner`.  Ordering, not a new guard, was the fix.

### Pattern 4 — an unbounded catch-all match arm

`state.rs` `bo_code if bo_code >= 67 && has_branch_omega` had **no upper bound**, so with branch-omega
resident it swallowed SEIR 99–103 and trait 104–107 and indexed `grid_omegas[code−67]` (exit 101: "index out
of bounds: the len is 2 but the index is 33" — 100 − 67 = 33).  Not one bug: **every future op family numbered
above 67 would silently break under branch-omega.**  Bounded to the owner's own `67..67+C` range.

### Pattern 5 — `is_trivial()` disagrees with the SEEDED value

`MixtureCfg::is_trivial()` is `p_inv <= 0 && gamma_k <= 1`, but `--invariable` **seeds `p_inv = 0`** (the real
value is drawn later by `sample_initial_pinv`).  So "a +I mixture was requested" and "the mixture is
numerically trivial right now" disagree in exactly the construction window the owner guard runs in:
`--sample-raser-persite --invariable` sailed past it and then PANICKED in the `(q, pi, table)` coherence
assert, while its `--gamma 4` sibling (`gamma_k > 1`) was caught.  Already named as Batch-C item ⑧; this sweep
found it **reachable and panicking**.

Fixed by keying the guard off the STRUCTURE flags (`SubMoveCfg::has_invariable` / `has_gamma`, which `run.rs`
builds from the CLI) instead of the current numeric value.  Faithful: TS refuses an override owner × +Γ/+I
outright (Cluster H's derived `conflictsWith`).

Two CLI-side rows had also drifted from the embedded TS registry and are fixed + guarded
(`cli/validate_composition.rs substitution_owners_match_plugin_registry`): `--sample-raser-persite` declared
`conflicts_gamma_invariable: false` (the descriptor says `true`) and **`--sample-tkfdp` had no row at all**,
so the conflict filter could never match it.  `--sample-tkfdp --gamma 4` used to HANG on both tiers; it is now
a clean TS-identical refusal.

### Pattern 6 — an engine assert with no CLI mirror

`--sample-cmixture --time-tree --weight-timevalid-slide 5` panicked at `state.rs:592` carrying a **perfectly
worded deferral** — it was simply an `assert!` rather than a CLI `die()`.  Batch B2 gave some capability rows a
graceful mirror and others not.  Fixed by DERIVING the CLI refusal from `OWNER_CAPS`
(`owner_caps_refusal(&cfg)`), exactly as Batch C did for `replica_uncarried_owner` /
`resume_uncarried_owner`, so a `false` capability bit cannot exist without its mirror and adding an owner
needs no CLI edit.

### Pattern 7 — input NORMALISATION lived only in TS

The `--replica` swap-interval→thinning bump was a **silent wrong answer** proven by md5:
`TS(swap5) == TS(swap10) == native(swap10) ≠ native(swap5)`.  TS normalises and prints a note; the native did
neither.  Reproduces with no owner ⇒ a flag-normalisation gap, not a tempering/carry defect.  Ported, note
included.  (Same shape as the undefined flags: `ts/cli/evolmoves.ts` normalises user input and the native did
not replicate it.)

### Pattern 8 — refusal messages that assert parity facts nobody re-measures

The `--electric-monk` +I+Γ refusal stated "+Γ and +I each compose byte-identically with electric-monk, but
the combined +I+Γ C·A missing-leaf peel has a residual divergence — a knife-edge accept-flip at ~iter 4".
**Both halves were wrong, in the same direction**: the single-axis neighbours were NOT byte-identical either
(they diverged from trace iteration 5), and the cause was not the C·A peel at all — it was Pattern 1.  Same
shape as the retracted codon-slideNode claim, which survived a release because it was pinned on an exit code.

**Rule now encoded in the gate:** a refusal/deferral message that asserts a measured parity fact must be gated
by a test that FAILS when the fact stops holding.

### Pattern 9 — gate-shape blindness: `-o` is the wrong instrument

Measured, not asserted:

* **`-o` coincides while the chain is wrong.** `--mixfrag --gamma 4`: `-o` identical at 200 iterations while
  **51 of 60 trace rows differ**.  `--electric-monk --gamma 4`: trace diverges at iter 5, `-o` only at it=42–45.
* **Default-inert flags masquerade as passes.** `--adapt-weights-interval` defaults to **200**; four probe
  cells recorded "VACUOUS — iteration-100 adaptation boundary", citing the wrong mechanism entirely (that is
  per-operator σ adaptation).  Re-run past 200, the axis is non-vacuous AND byte-identical.
* **Loose priors / loose caps never bind.** `--calibrate` and `--constraint` both needed a tight/forced
  variant before they tested anything.

**Encoded in the new gate:** every parity cell compares `--trace` at `--thinning 1` AS WELL AS `-o`, and
asserts a non-vacuity signal read off TS's acceptance table (the native prints nothing on success).

---

## 2. What was FIXED

### Silent wrong answers (both tiers exit 0, outputs differ)

| # | Cell | Mechanism | Where |
|---|---|---|---|
| 1 | `{electric-monk, mixfrag} × {+Γ, +I, +I+Γ, --gtr, --sample-gy-omega}` (7 measured) | the re-spelled `IndelFactor::Rates` literal at 6 term-op arms + `recompute_cur_ll` | `engine/state.rs` → `EngineState::indel_factor()` |
| 2 | `{cat, branch-site-omega-moving} × --trait-ctmc` | the realign fold's trailing `None` dropped the trait factor from the accepted `cur_ll` | `engine/align/moves.rs` (`trait_ref` threaded) |
| 3 | gapped CODON input (`---`) — every codon owner | `is_gap_token` matched one-char tokens only ⇒ the row was DROPPED ⇒ zero-homology MSA.  Diverges at **n=1** with identical branch lengths ⇒ pure ingest | `io/mod.rs is_gap_token` |
| 4 | IUPAC degenerate input (`N`/`R`) with a `#=GF NH` tree — every owner | residues resolved against the BASE alphabet ⇒ −1 ⇒ row dropped | `io/mod.rs` decode + `NativeRunConfig::extended_obs` |
| 5 | modelless run (no `-m`) — every owner | `-m` carried `default_value = "jc69"` ⇒ JC69 + native indel defaults instead of TS's auto-detected modelless HKY85(κ=2) + 0.01/0.011/0.5.  Diverges at the INITIAL likelihood | `args.rs` (`-m` → `Option<String>`) + `io/mod.rs classify_residues` / `detect_alphabet_spec` (port of `ts/alphabet-detect.ts`) |
| 6 | `--replica` with `--swap-interval < --thinning` — every owner | the TS normalisation bump was not ported | `commands/mcmc.rs` |
| 7 | `--electric-monk` output rendering | native emitted the model alphabet's case and rendered the restored gap as `*`; `#=GF NH` was byte-equal ⇒ chain bit-identical, rendering-only | `io/mod.rs restore_fixed_leaf_rows` (port of TS `restoreFixedLeafRows`, external-tester #40) + render against the extended alphabet |

Proof that #5 is exactly those two things and nothing else: native modelless == native `-m jc69` ==
`−34.16697999489598` EXACTLY, and native `--alphabet dna` == TS modelless == `−34.84554149083296` EXACTLY.

### Panics (exit 101) → correct behaviour or a named refusal

| # | Cell | Outcome |
|---|---|---|
| 8 | `{c-mixture, tkfdp} × --gtr` | the census is hoisted ⇒ the TS-identical exclusivity refusal (exit 1) |
| 9 | `branch-omega × {SEIR-PhyDyn, --trait-ctmc}` | the catch-all arm is bounded ⇒ both compositions are now byte-identical native==TS and non-vacuous |
| 10 | `raser-persite × --invariable` | the owner guard keys off the structure flags ⇒ the TS-identical mutually-exclusive refusal |
| 11 | `c-mixture × dated topology` | `owner_caps_refusal` ⇒ graceful exit 1 carrying the row's own (already correct) message |

### Unfaithful-permissive (native exit 0 where TS refuses by name) → mirrored

| # | Cell | TS message now mirrored verbatim |
|---|---|---|
| 12 | `--checkpoint/--resume × --adapt-weights` | "…is not compatible with --adapt-weights (move-weight adaptation is iteration-index-dependent…)" |
| 13 | non-conforming `--constraint` | "the initial tree does not make constrained/calibrated clade '…' monophyletic; supply a conforming starting tree." (port of `firstNonConformingClade`) |

Note on #12: the refusal is substantively RIGHT, not merely mirrored — `snapshot.rs Snapshot` has NO adapt
field and `NativeRunConfig` has no `resume_adapt`, so a resumed `--adapt-weights` chain would restart from the
TEMPLATE weights while the rng stream continues, i.e. not the chain that was checkpointed.

⛔ **The handed-over sibling item `--checkpoint × --time-tree` was NOT acted on — see PLAN CORRECTION 6.**

### Message quality / flag surface

| # | Cell | Fix |
|---|---|---|
| 15 | `c-mixture × {gy-omega, mutsel}` | both tiers refused, but the native gave the WRONG REASON ("requires a codon model").  Same ordering root cause as #8 — fixed by the same hoist |
| 16 | **37** undefined `mcmc` flags (the plan named 5) | A FULL diff of the TS option spec against the native clap set (**366 vs 352** long flags) found, beyond the plan's five output/budget flags: `--shared-topology-moves/-beta/-mtm`, `--allow-ts-fallback`, `--rung-concurrency`, `--adapt-ladder`, `--s-coup`, `--ladder-coup`, `--leaf-annotations`, `--tabulate-time-grid`, `--trait-kind`, AND the 26-flag `--sample-dynfield`/`--dynfield-*`/`--weight-dynfield-*` family.  All 37 now DEFINED + refused BY NAME (dynfield `hide`-den, ONE message saying the omission is a DIRECTIVE; `--trait-kind` refused only when non-default so a manifest replay still works).  **ENFORCED, not asserted:** a new COMPLETE-SURFACE test probes every TS `mcmc` flag against the binary and fails on any clap `unexpected argument` — because "the surface covers every TS flag" is exactly the prose claim nobody re-measures (Pattern 8, about this very sentence). |
| 17 | `--strict-input` | IMPLEMENTED (it threads `InputTolerance::Strict` into the new decode) |

### Refused by name (declared narrowings)

| # | Cell | Reason |
|---|---|---|
| 18 | `{mixdom, mixdom-sampled, summed-out} × --trait-ctmc` | those owners' targets are NOT `engine_likelihood`, so the trait factor is never composed in and the trait term-ops then CLOBBER the owner target.  Measured: `--mixdom --trait-ctmc` runs a trace a CONSTANT 14.9491 nat above TS at every iteration; `--summed-out-msa --trait-ctmc` is ~100 nat out at iter 1 — **both exit 0**.  TS RUNS these, so this is a DECLARED narrowing; composing properly means folding `trait_log_likelihood` into those two owner targets at TS's exact float sites (a real feature port) |

Declared via a NEW `OwnerCaps::composes_with_trait` field + `trait_msg`, so the engine assert and the CLI
refusal are both DERIVED from the row (`trait_uncomposed_owner`) and a new owner must answer the question.

### Refusal LIFTED

| # | Cell | Evidence |
|---|---|---|
| 19 | `--electric-monk --gamma 4 --invariable` (+I+Γ) | with Pattern 1 fixed, `-o` is byte-identical over 150 iterations at seeds 42/7/99; the only residual is the PRE-EXISTING, owner-INDEPENDENT 1-ULP `--invariable` trace-logL canary (see §4) |

---

## 3. PLAN CORRECTIONS (the handed-over plan was wrong about these)

1. **"`--electric-monk` +Γ / +I each compose byte-identically; only +I+Γ diverges, by a C·A missing-leaf peel
   canary."** FALSE on all three counts.  Both single-axis neighbours diverged (from trace iter 5), the cause
   was the hand-respelled indel factor (not the peel), and with that fixed **+I+Γ is identical too** — so the
   refusal is LIFTED rather than re-worded.  The plan treated the message as needing a correction; it needed
   a deletion.
2. **"Extract ONE shared `decode_msa_row` helper and have both parsers call it."** The two parsers are NOT
   interchangeable: gaps-as-missing maps a gap to the wildcard and keeps FULL length, the ordinary parser
   skips gaps and builds an UNGAPPED sequence.  The shareable pieces are the gap TEST and the token DECODE,
   which is what was unified; a single row-decoder would have had to carry a mode flag that re-encodes the
   same per-call-site choice the sweep is about.
   **More importantly: the decode fix is not parser-local.** Emitting extended indices without a matching
   `ObsTable` would turn a silent wrong answer into an out-of-bounds peel.  The sibling function works
   *because* `run_mcmc_native` installs `ObsTable::iupac` under `cfg.gaps_as_missing`.  The fix therefore
   needed a `uses_extended` → `extended_obs` → `ObsTable::iupac` channel as well.  (B3 step 1 had already
   made this cheap: `peel_blocks()` is THE canonical block count and `rederive_blocks` keeps the table
   coherent, so the feared `+I` interaction does not arise.)
3. **"Compose the trait factor properly into the mixdom / summed-out targets."** Not done, and deliberately:
   those two carried targets are owner-specific formulae (`mixdom_forward_logz_ordered`, `summed_out_ell`),
   so composing requires reproducing TS's exact float sites for a THIRD additive term in each — a feature
   port with its own bit-identity gate, not a fix-pass edit.  Refused by name instead, per the plan's own
   "running is the one unacceptable option".
4. **"The engine-io-parity codon test's expectation is correct."** The plan did not mention this test; it
   FAILED after the `is_gap_token` fix.  **Its REFERENCE was wrong, not its expectation**: it called
   `parseTreeAndMSA` with `decodeChar = undefined` (the raw `parseMSA`, whose gap test is `c === gapChar`),
   which is not the path `parse_tree_and_msa` implements.  The native CLI's TS counterpart is
   `tolerantInput(codonAlphabet, strict)` → `decodeToken`, which maps an all-gap-char token to −1 via the
   central `isGapToken`.  **RE-BASELINED, loudly, in the test's own comment** — the reference switched to the
   CLI-faithful decoder.
5. **`validate_composition.rs` had TWO drifted rows, not the one the plan implied.** Fixing the engine guard
   alone left `--sample-raser-persite --invariable` still reaching the engine, because the CLI census row said
   the owner does not conflict with +Γ/+I, and `--sample-tkfdp` had NO row at all.  Both are now cross-checked
   against the embedded descriptor registry by a drift-guard test.
6. **`--checkpoint/--resume × --time-tree` must NOT be refused.** The plan listed it alongside
   `--adapt-weights` as "unfaithful-permissive, mirror the TS refusal".  Acting on that would have DELETED a
   SHIPPED, DELIBERATELY GATED capability: `ts/__tests__/native-cli-resume-mode2.test.ts` ("C1 (I3b slice)")
   proves native straight == resume BYTE-IDENTICALLY for the constant coalescent AND the Yule prior, because
   `Snapshot.mode2` captures the whole drifted `Mode2State` (ages + clock rates + root + sampled prior
   params).  The refusal was written, the gate it would break was found, and the refusal was REVERTED.  The
   faithful-direction question here is "should TS lift ITS refusal?", not "should the native add one" — a
   deliberate native SUPERSET, recorded as such in `commands/mcmc.rs`.  `--adapt-weights` is genuinely
   different: there is no adapt field in the snapshot at all, so its refusal stands on its own merits.
   **General lesson: before mirroring a reference refusal, grep for a gate asserting the native CAN do it.**
7. **`-m <built-in name>` is a native-only extension.** `-m jc69` works natively but TS errors ("Model file
   not found: jc69") — TS's `-m` is a FILE path only.  Pre-existing and documented in `args.rs`; recorded here
   so it is not mistaken for a sweep regression when a cross-tier probe uses it.

---

## 4. Deferred BY NAME (not fixed — each with its reason)

1. **The 1-ULP `--invariable` trace-logL canary.** With NO owner, iteration 36 of a plain `--invariable` run
   shows native `−96.557972107118` vs TS `−96.55797210711799`.  It flips no accept, `-o` is identical, every
   state column matches, and it reproduces owner-independently — so it is NOT the mechanism behind any cell
   here.  By the project's canary rule (a ~1e-14 residual is an unported fast path, never float noise) it
   deserves its own investigation.  The new gate's `+I` cells compare the trace's STATE columns only, with
   this exception declared per-cell.
2. **Composing the trait factor into the mixdom / summed-out targets** (see PLAN CORRECTION 3).
3. **`--summed-out-msa --gtr`** — the existing Batch-G named refusal stays: the summed-out ancestral density
   reads the FOLDED generator `params.sub`, so lifting it requires that density to read the resident
   generator.  A real feature, not a guard change.
4. **`--sample-cmixture` × align/topology** (the profile-mixture PROPOSAL seam, `MixtureCfg` is rate-only).
   ⚠ The pinned note's SCOPE is now partly stale: `--sample-cmixture` is in neither `fixed_topology` nor
   `fixed_alignment`, and the owner-alone control at default weights is byte-identical at 20 and 60
   iterations.  Whoever next touches it must re-measure which of alignNode / alignSubtree / reattachMtm still
   diverge.
5. **`-m ecm-rest.json` standalone (no owner).** ONE pre-existing guard, not three composition defects: a
   bare `-m ecm-rest.json` with NO owner flag gets the identical "codon model requires a codon substitution
   factor" refusal while TS runs (final logL −82.0010).  Track as a single item ("port the standalone
   fixed-codon-Q path"), not per owner.  Secondary doc fix once it lands: raser's native help narrows the
   alphabet list to "DNA/protein" while TS's says "any (DNA/protein/codon)".
6. **`--subst-model`** (the front door) — refused by name in both directions tested, while TS runs both.  The
   missing port is `ts/model-selectors.ts resolveSubstModelSelector`.
7. **`--final-target`'s guard is BROADER than its own justification** — it fires for a PLAIN `-m lg.json`
   target purely because `--gtr` is present, not only for the profile-mixture case the
   `require_profile_mixture_owner` reasoning covers.  TS runs both non-vacuously (final logL −77.5206 vs
   −73.1817).  Narrowing it is a separate change with its own gate.
8. **`--samples`** under a sampled-parameter owner — the per-draw `#=GF param.<slot>` trace is a real feature
   port.  Named, honest, and triggered precisely BY the owner.
9. **`c-mixture` × {electric-monk, summed-out, `--rate4site`, `--replica`, `--checkpoint`}** — five live TS
   capabilities the native cannot run for this owner, each honestly named.  Two deserve escalation:
   × summed-out (TS RUNS it non-vacuously — the brief's claim that TS refuses it is wrong) and
   `--checkpoint`/`--resume` (TS's c-mixture resume is PROVEN bit-identical here: straight-20 == 10+resume-10,
   237 B — a working reference capability, not a hypothetical one).
10. **`ObsTable` must carry its own `block_count`** (Batch-C item ⑧, remaining direction: a table WIDER than
    the spec writes past the leaf's CLV slice).  17 construction sites incl. wasm entries fed from JS arrays
    that do not know the block count.
11. **dynfield (cap > 2)** — the IMPLEMENTATION stays omitted BY STANDING DIRECTIVE (the non-integration is
    INTENDED).  The probe's 4 "BOTH_REFUSE, messages differ" cells were MISCLASSIFIED (clap exit 2 is a probe
    error, per the brief's own rule 4).  The *message quality* half WAS in scope and is DONE: all 26 family
    flags are declared (hidden from `--help`) and share one refusal that says the omission is a directive.
12. **A binding length-cap probe.** The gtr length-cap axis was VACUOUS (no cap bound on an 11-column 4-taxon
    fixture in 40 iterations), so `respects_length_cap` and the documented forward-guard-inside-a-realign case
    were never exercised.
13. **The TS-side `--date-uncertainty` / `--time-tree` spec mismatch** — `--date-uncertainty` without
    `--time-tree` is inert on both tiers even though `options-spec.ts` declares it implies `--time-tree`.  A
    TS/spec mismatch; both tiers agree, so no cross-tier risk.
14. **The un-re-synthesized probe rows.** The handover text was truncated: it carried the complete axis sweep
    for **gtr** and **c-mixture (through axis 18b)** plus 15 individually-verified cells from 12 other owners.
    Every other owner's full-sweep row is NOT legible in the handover and was not re-derived here.  **Do not
    infer that an owner is clean from its absence** — that inference is precisely the failure this sweep
    exists to kill.

---

## 5. TS-side defects (recorded; the native side is handled EXCEPT where noted in item 1)

> ★ **CORRECTION, 2026-11-01.** This section's heading asserted "the native side is handled" for every
> item below.  For **item 1 that was FALSE**: the native had NO refusal for `--time-tree --trait-ctmc`
> and ran 400 dated trait iterations (exit 0, a 401-row trace written) while the TS CLI exits 1.  It was
> missed here because its symptom is a bare `TypeError`, not a thrown "the '<slot>' slot is unset"
> message, so the grep that located its two documented siblings did not locate it.  The refusal is now
> in place (`rust/src/bin/evolmoves/commands/mcmc.rs`, alongside the `--mixdom` and `--summed-out-msa`
> siblings) with the TS throw PINNED in `ts/__tests__/native-cli-tranche0-guards.test.ts`; lifting it
> needs the TS seed fix AND the engine's trait term-op push order.  See
> `doc/findings/tranche-0-guard-audit-2026-11-01.md`.

1. **`--time-tree --trait-ctmc` → raw TypeError.** `ts/phylogeo/trait-ctmc.ts:315 readRate`:
   "Cannot read properties of undefined (reading 'value')".  Owner-independent (reproduces on plain
   `-m lg.json`).  The Mode-2 auto-seeded-plugin unset-slot class, sibling of the documented
   `--time-tree --mixdom` and `--time-tree --summed-out-msa` throws — the re-seed fix at
   `ts/mcmc-runner.ts:3951-3977` does not cover a WRAPPER-owned slot.
   **★ The native now REFUSES this by name (2026-11-01); it previously did not — see the correction above.**
2. **`--gtr` × a BLOCKY (profile-mixture) model** — TS dies with a raw wasm `unreachable`; the native refuses
   cleanly by name.  Neither produces a wrong answer, so this is a diagnosability item.
3. **A model JSON with an explicit diagonal in `subrate`.** OWNERSHIP IS INVERTED from the handover: `lg.json`,
   the repo's own reference, OMITS the diagonal.  A hand-written file that SUPPLIES a negative diagonal leaves
   native unchanged (−38.211) while TS jumps to a nonsensical POSITIVE logL (+19.288).  The "port defect" is
   REFUTED; what remains is a TS input-validation gap.
4. **`--trace` logL under a BINDING length cap.** ONE owner-independent cell, not three owner defects.  The
   `-o` is byte-EQUAL; only `--trace` differs — and TS is the inconsistent tier: it reports 0/60 accepted
   across every move type with constant tree_height / total_tree_length / alignment_length, yet its trace logL
   takes 6 distinct values.  The native stays frozen, which is the behaviour CONSISTENT with zero accepts.
5. **The gapped-codon realign crash** ([[codon-alignment-rewind-bug]]) — pre-existing and already tracked;
   recorded only because it is a CONFOUNDER for this sweep.  Keep every codon-owner probe on a GAPLESS fixture
   until it is fixed; that is also what makes the independent `is_gap_token` finding credible (reproduced on a
   gapless-vs-gapped pair at n=1 with identical branch lengths).

---

## 6. Claims REFUTED by verification (must not be re-opened)

* **"cross-cutting B: hand-written single-class model files diverge, FIXTURE VALIDITY PROVEN."** Invalid
  fixture (non-canonical explicit diagonal).  In canonical form both tiers are bit-identical.
* **"`--gtr --electric-monk --invariable` diverges the same way."** That exact triple is gap-normalized EQUAL
  at it=60 and it=150.
* **"the electric-monk mixture gate is blind BY CONSTRUCTION (forced weights)."** Overstated — the
  default-weight run is also equal at it=40.  The gate was blind because it was too SHORT.
* **"mixfrag: `EngineState::new` drops the override, leaving a one-shot wrong-target window at iteration 1."**
  Refuted twice: `--mixfrag` alone is fully trace-identical (construction is fine), and the error RECURS
  (51/60 rows) because the term-op arms rewrite it on every accepted sub-param move.
* **"cat collateral: native writes lowercase."** Refuted — under `--alphabet` the native output contains ZERO
  lowercase characters; the case difference is specific to a lowercase MODEL alphabet.
* **"native silently DROPS `--calibrate`"** (native-refusal inventory) — does not reproduce; `--calibrate` is
  clade-sensitive and byte-identical on both tiers once the prior is tight enough to bind.  **The inventory
  entry should be retracted in writing**, the same way the codon-slideNode claim was.
* **"partition-rate `-o` differs at byte 31"** — not reproduced; `-o` is byte-equal, only `--trace` differs.
* **"native FREEZES while TS continues"** — mis-assigns the defect; TS is the inconsistent tier.
* **tkfdp axis 0b, "hand-authored DNA C-mixture diverges 1.0565 nat from iteration 1"** — not reproduced
  (TRACE_EQ + STO_EQ at n=8/26/40, both schema forms).
* **All `--adapt-weights` VACUOUS cells** — upgrade to IDENTICAL (non-vacuous).  The cited mechanism was
  wrong: `--adapt-weights-interval` defaults to 200.
* **"the IUPAC defect is on the modelless `--alphabet dna` tree-less path"** — that path is BOTH_REFUSE.  The
  defect is real but lives on the WITH-TREE path.

---

## 7. The gates added

**`ts/__tests__/native-cli-combination-matrix.test.ts`** (extended, not a parallel harness):

* `2026-10-28 sweep: the fixed cells are native == TS (-o AND --trace)` — 16 cells + the replica-bump cell.
  Every cell compares `-o` **and** `--trace` at `--thinning 1`, at DEFAULT move weights, with non-vacuity read
  off the TS acceptance table.  The `+I` cells compare the trace's STATE columns only, with the 1-ULP canary
  declared per-cell.
* `2026-10-28 sweep: the refusals are named, graceful, and TS-matched` — 19 cells, each pinned on the
  **MESSAGE** and (where TS refuses too) on the TS message in the same test, so a TS-side fix makes the gate
  fail and the native refusal can be lifted deliberately.

**Cargo guards:**

* `engine/state.rs mod factor_source_guards` (4) — the SOURCE-TEXT invariant that no move site can re-spell
  the indel or trait factor, plus a scanner tripwire so the guards cannot pass vacuously.
* `engine/move_classes.rs` (2) — `declared_trait_composition_matches_the_target_shapes`,
  `owner_caps_refusal_mirrors_the_engine_assert`.
* `cli/validate_composition.rs` (1) — `substitution_owners_match_plugin_registry`, the drift guard for the
  table whose two wrong rows let a conflicting composition through.
