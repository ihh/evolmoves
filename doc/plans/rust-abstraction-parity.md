# Plan — abstraction parity between the Rust port and the TypeScript

**Status:** DRAFT. Parts 1-2 (TypeScript comprehension + independent review) in progress; parts 3-5
(gap analysis, plan, execution) follow. Catalogue:
`doc/findings/typescript-abstraction-catalog-2026-12-17.md`.

---

## STATUS (2026-12-18)

**Phase 1 is COMPLETE and committed** — I1 (five chain-defining flags with no spec row, + the
population census), I2 (Newick-unsafe taxon names), I3 (`kernel_accept`, 94 sites) — plus a separate
commit repairing five PRE-EXISTING red suites the λ≥μ batch left behind.

**Phase 2 (I5, the slot vocabulary) is SHIPPED.** ⚠ This paragraph said *"MEASURED and prepared,
not yet applied"* for two increments after it landed — the nine renames, the `mixdom` decomposition
split and both census halves are in. Re-read §7's execution log, not this block, for what is done.

**Phase 5's I4, I9 and Phase 6's I12 are SHIPPED** (the `manifest_role` enum, the residents census's
tree walk, the cap-boundary guard). Phase 5's I10/I11 and Phase 6's I13/I14 are untouched.

**Phase 3 is PARTLY SHIPPED and its remaining half is SIZED.** I7a + I7b landed the DECLARATION
layer: all 16 checkpoint residents now implement `SampledSlots`, two plugin-registered codec kinds
the port lacked were added, and three censuses check the declarations (self-consistency, coverage
against the checkpoint list, and the cross-tier kind set). ⛔ **What is NOT done is the CHANNEL:**
there is no `restore_slots`, no `SLOT_CODECS`, no `serialize_extra`, and the `Snapshot` still
carries its 13 bespoke per-model fields which `run.rs` applies at 14 restore blocks. The sequencing
self-check still binds — I6 lands with the layer that consumes it.

★ **THE LAYER DECISION, taken (it is the executor's: §5 says nothing in phase 3 needs the owner).**
The three layers are the `Snapshot` FILE (13 fields), `NativeRunConfig.resume_*` (16 fields, crosses
the wasm boundary) and `run.rs`'s application (85 references, 14 blocks). ⇒ **they move TOGETHER,
not file-layer-first.** ✔ The reason is measured rather than preferred: layer 1's content is DEFINED
by layer 2's shape, so converting the file alone would add a translation step and retire nothing —
the bespoke types would still exist one layer down. The risk that argued for splitting (a wasm-wire
change under the resume path) is answered by the gate rather than by the ordering: ✔ **11 `native-cli-resume*.test.ts`
suites**, asserting straight-N == N/2 + resume-N/2 BYTE-IDENTICAL across the model families, which is
exactly the property a lost or mis-restored slot breaks — and one of them
(`native-cli-resume-cross-tier`, 10 tests) additionally asserts native-resume == TS-resume.  That is
the strongest byte-identity gate in this estate and it sits on the one path that needs it.
⚠ The first draft of this paragraph said *"the 11 suites … and `native-cli-resume-cross-tier` adds 10
more"*, double-counting cross-tier as a twelfth; ✔ `ls` says 11, cross-tier among them.

★ **Where to start reading:** §0 (the binding rule), then §3 (the increments and their forced
ordering), then §6 if you are picking up I5 or §7's I6/I7 groundwork if you are picking up phase 3.

## 0. The binding rule — NO SUNK COSTS

**Owner, 2026-12-17:** *"there should be no sunk costs fallacy here. Just because you spent a long
time implementing things the wrong way in Rust does not let you off the hook for doing it the right
way now. That goes for part 5 too."*

⛔ This rule binds the PLAN and the EXECUTION equally. Concretely, and to be re-read before every
increment:

1. **Existing Rust structure is not evidence that the structure is right.** "Rust already has X" is
   only an argument if X is the abstraction TypeScript has. If X is a Rust-local invention that
   covers the same ground differently, it is a GAP, and the plan says so.
2. **Size is not a reason to decline.** A correct port that is a large refactor is still the port.
   Declining it because it touches many call sites is the shortcut this rule exists to forbid.
   If an item is genuinely too large for one increment, it is SPLIT and every piece is named — it is
   never silently narrowed.
3. **Work already done in this programme is in scope for replacement.** Named explicitly so there is
   no ambiguity later: the per-resident `sampled`/`adapt`/`prior`/`cfg` field-group split
   (increments 1-4 of `doc/proposals/rust-term-abstraction.md`) is a Rust-local invention with NO
   TypeScript counterpart. TypeScript carries term state as NAMED SLOTS owned by terms and
   adaptation state as per-OPERATOR serialised state, through two generic channels. If the parity
   answer is slots + operator-owned adaptation, the field-group split is REPLACED, and survives only
   where it independently earns its place.
4. **Three local commits are unpushed on purpose** (`8058f4ee`, `3d219b23`, `3ad02b9c`). `8058f4ee`
   adds a fourth state-serialisation vocabulary keyed on Rust field names; it is wrong-direction and
   is a candidate for revert, not for extension. The census/guard work inside those commits is
   mechanism-independent and may survive on its own merits — that is a judgement to make per piece,
   not a reason to keep the mechanism.
5. **Byte-identity is a constraint, not a goal.** Every existing gate must stay green, but a green
   gate says nothing about whether the structure is right. The outputs being locked down is what
   makes a structural rewrite SAFE to attempt — it is not a reason to avoid one.

⚠ The failure mode this rule is written against is specific and I have already exhibited it: when
scoping checkpoint/resume I argued AGAINST `set_slot` — the abstraction TypeScript actually has —
on the grounds that it would add "a third naming vocabulary", and built a new mechanism instead.
The reasoning that produces a shortcut will look like engineering judgement at the time.

---

## 1b. The baseline measurement — same volume, a fraction of the structure

Taken before any per-abstraction comparison, as the context every gap sits in.

| | TypeScript | Rust |
|---|---|---|
| source lines (excluding tests) | **126,979** (437 files) | **126,786** (157 files) |
| traits / interfaces with implementors | **~25** | **7** total trait definitions |

⇒ **The port is essentially complete by VOLUME and thin by STRUCTURE.** The line counts differ by
0.15 %; the polymorphic spine differs by roughly a factor of four, and that understates it.

Every trait Rust defines: `DetMath`, `Envelope`, `FsaRng`, `HistoryRead`, `RateMatrix`,
`ResidentState`, `SampledSlots`. ⚠ One of those seven — `ResidentState` — is work from THIS
programme that section 0 clause 3 already marks as a candidate for replacement, so the inherited
spine is six.

Two measurements that make the shape concrete:

- **`RateMatrix` has ONE implementor in Rust and THREE in TypeScript** (dense, blocky, tabulated).
  The polymorphism that lets a mixture *be* a matrix is not there.
- ★★ **There is no Rust trait for a move or an operator at all.** TypeScript's single largest
  abstraction — `Move`/`Operator`, **87 implementors**, each carrying its own `propose`, `adapt`,
  `serializeState`, `descriptor` and `effectClass` — is in Rust a **93-arm `match` inside one
  function** (`engine/state.rs::run_move`), with 104 op-code arms in that file overall.

⇒ the gap is not a handful of missing types. It is that the port expressed as DATA AND CONTROL FLOW
what the original expressed as ABSTRACTIONS, and then grew to the same size.

---

## 1. Method

Parity is established by COMPARISON, not by reading. For every abstraction in the catalogue:
TypeScript marker -> the Rust counterpart or its absence -> a verdict with evidence.

⛔ A verdict of "Rust already covers this" requires a named Rust construct and a measurement. This
estate has recorded that 17 of 17 such claims in a previous audit were overstated, four covering
nothing at all.



---

## 2. The gap analysis (all four slices reported)

### 2.0 A correction up front, and a claimed defect that does NOT reproduce

⛔ **The brief's "TypeScript declares 27 slot names" was WRONG and any sizing against it is wrong.**
27 counts only `slotName:` string literals; most terms declare through `*_SLOT` constants. Measured
over the union of literals and the 93 slot-name constants: **TypeScript declares 107 slot names.**
Rust declares **24**. The gap is ~78 %, not ~11 %.

⚠ **A claimed defect I could not reproduce, recorded with the attempts so nobody re-chases it.**
The state/slots analysis reported that adapted step sizes (`guarded_log_sigma`) are not transported
across a resume, so a checkpoint taken mid-burn-in would resume with every σ reset — and noted
correctly that **0 of the 11 `native-cli-resume*` suites pass `--burn-in`**, which would make such a
hole structurally invisible.

✔ The structural observation is TRUE: there is no `resume_guarded_*` field and `guarded_log_sigma`
appears **0 times** in the `[[bin]]`. ✘ **The defect does not reproduce.** GY94 ω/κ (op codes 16/17,
which DO read `guarded_log_sigma`), straight-300 vs 150+resume-150, compared on the TRACE at
`--thinning 1`: **0 differing rows** with `--burn-in 200` and without.

⚠ **Three of my four probes were INVALID before one worked**, which is the reusable part:
1. `-m lg.json` is not a model name — every run failed, and `cmp` on absent files read as "DIFFER".
   The CONTROL is what caught it (the no-burn-in case "differed" too).
2. `--sample-indel` was the wrong mover — it has its own `resume_indel_sigma` field, so it could not
   have exercised `guarded_log_sigma` at all.
3. Comparing `-o` only — this repo has recorded repeatedly that `-o` is the wrong instrument.
4. Comparing trace tails naively — the resume leg restarts its ITERATION COLUMN at 1, so all 150
   rows "differed" until column 1 was excluded.

⇒ recorded as a **RISK with no demonstrated instance**: the transport is absent by inspection, and
the gate that would notice is absent by measurement, but no configuration tried exhibits it. A
proper probe is owed before any fix.

### 2.1 Slice A — state, slots, terms, checkpoint

| TS abstraction | Rust | verdict |
|---|---|---|
| `StateSlot` + `SLOT_CODECS` open registry (6 kinds, duplicate throws) | `enum SlotValue`, **closed at 4 variants** | DIFFERENT-SHAPE — `ancestral.sequences` and `indel.ordering` are **inexpressible**; a V2 tier move (open runtime registry → closed compile-time enum) |
| `serializeExtra`/`deserializeExtra` generic walk | — | **ABSENT** (`SlotValue` has no `Serialize`; 0 hits for any generic slot serialise) |
| "a new plugin round-trips with zero code outside the plugin" | 12 `Option` fields on `Snapshot` + 12 restore blocks | **ABSENT** |
| `LogTargetTerm` (20 members) | no trait, no struct (2 grep hits, both comments) | **ABSENT** — distributed over 97 `EngineState` fields, 104 `run_move` arms, **169** `full_prior_from_param` call sites |
| 6 ownership validators sharing one fold | `OWNER_CAPS` + hand-written refusals | DIFFERENT-SHAPE — no `Map<resource,claimant[]>` fold anywhere |
| `ForkedRng` brand | `MersenneTwister::fork()` → plain type, 22 call sites | DIFFERENT-SHAPE — **V2 tier move: compile error → convention** |
| 7 resume channels | 2 present, 1 partial, **4 absent** | — |
| slot VOCABULARY | 24 of 107 | **ABSENT (78 %)** |

★ **The sharpest finding, and it is about my own unpushed work.** `checkpoint_residents()` /
`restore_checkpoint_residents()` **already exist** and have **ZERO production consumers** — the only
references are the macro and four census tests. They are keyed on `stringify!($field)`, the **Rust
`EngineState` field name**, which is the fourth vocabulary §0.4 anticipated. ⇒ this confirms clause 3
of the binding rule by measurement rather than by argument.

★★ **A guard whose NAME promises a property it does not check.**
`the_declared_names_are_the_typescript_slot_names` asserts over **4 of the 11 implementors** — and
those four are **exactly the four whose names already match**. The other seven hold **all nine
Rust-local name divergences**, including three that rename canonical `TKF92_SLOT_SPECS` entries
(`mix.weights` → `cmixture.weights`, and two siblings).

⇒ **The ordering is FORCED and it is not the obvious one:** the NAMES must be fixed before the
generic channel lands, because a checkpoint keyed on slot names freezes whatever vocabulary exists
at that moment into every file.

⚠ **And the starting position is better than it looks:** `slot_names()`/`sampled_slots()` have zero
production consumers and the module says so (*"additive and READ-ONLY… nothing in the chain reads a
slot yet"*). The declarations are mostly written; what is missing is three consumers and nine names.

### 2.2 Slice B — moves, dispatch, registries

| TS abstraction | Rust | verdict |
|---|---|---|
| `Operator`, **87 implementors** | — | **ABSENT** — 84 inline `match` arms in `state.rs` |
| `EFFECT_CLASSES` (6) + derived type | `adapt_move_class`: **9 codes → 3 classes**, `_ => None` | **ABSENT** — the **95 term-op codes have no class at all**; `param`/`ordering`/`partition` do not exist; `effect_class` appears in Rust only in comments |
| `MoveDescriptor` (30 fields) + `moveRegistry` (8 consumers) | — | **ABSENT** (2 grep hits, both comments pointing back at TypeScript) |
| `coreMoveRegistry`, 19 entries exhaustive by type | `run_move`, a **3,369-line function** | **ABSENT** — 16 builtin branches + 84 arms, ending `_ => unreachable!()`, a **runtime panic rather than a compile error** |
| `reattachMTM`: ONE engine, 10 of 19 moves parameterised | **7 separate functions** | DIFFERENT-SHAPE |
| `AttachmentProposal` pairing sample+logHR | 4 unpaired free fns; uniform and nn have **no logHR fn at all** | **ABSENT** — and the `Some(beta)/None` branch is repeated at **6 call sites** |
| derived move sets + completeness test | **5 independent hand-maintained enumerations** | DIFFERENT-SHAPE — and they **already disagree** (one lists `tkfdpTopology`, which `run_move` has no arm for) |
| three-valued `logHR` with `NaN ⇒ throw` | **0 NaN guards** | **ABSENT** — a NaN makes the accept test false ⇒ **silent rejection**, the exact bias the throw exists to prevent |
| `OUTPUT_RENDERERS` (3 renderers over the trace) | one hard-wired `engine_rate4site_report` | **ABSENT** — 7 plugins have no native report path |
| `validateComposition` six generic rules | **manifest path PRESENT** (all six, descriptor-driven); **mcmc path** re-spells the registry as 3 CLI-string tables, 3 of 6 rules | SPLIT |
| `selectMove`, class×move weights, diminishing adaptation | faithful ports | **PRESENT** (adaptation's REACH is the gap, not its arithmetic) |

★ **The causal chain the analysis identified:** TypeScript can make `slideNode` and `nni`
parameterisations of `reattachMTM` *because the attachment policy is a value*. In Rust it is an
`Option<f64>` plus two orphan functions, so they cannot be — **hence 7 reattach drivers where
TypeScript has 1.** The attachment gap is the mechanism behind the reattach gap, not a separate item.

⚠ **A silent hazard in the selection scan:** `total` is a hand-written 16-term sum and `acc_w` a
hand-written 16-step chain. A builtin added to one and not the other **leaks selection mass into the
term-op pool silently**.

⚠ **Judgement recorded:** `OWNER_CAPS` is a real improvement on the 48 scattered asserts it replaced
and its 15 guard tests are good work — but a 15×11 owner-by-move boolean matrix is precisely the
O(n²) hand-pairing that §Q1 "compatibility by default" was written to eliminate. It cannot be
replaced until effect classes and the descriptor exist, so it is the LAST item in its slice, derived
from them, with its existing guards re-pointed rather than discarded.

### 2.3 Slice C — kernel numerics and seams

Score across the slice: **PRESENT 14 · DIFFERENT-SHAPE 10 · ABSENT 13.**

★ **The absences cluster by CAUSE, not by directory.** Nine of the thirteen trace to one decision:
a generator, an envelope, a Forward backend, a block scorer and a peel producer are all passed as
**ingredients** rather than as **values that know what they are**. ⇒ *the inner loops are faithful;
the entry points are where the cases came back.*

| item | verdict |
|---|---|
| the n-ary seating kernel (`freeAndWeighColumn`, parameterised by `BlockScorer` + `maxBlockSize`) | **ABSENT** — inlined into one 95-line cap-2 function; the `log |B|` line survives with a comment "log 1 = 0 at cap-2", the **vestige of the n-ary form with the parameterisation removed** |
| `clusterFactorDecomposition → {fSub, fCoupExcess}` (8 TS consumers) | **ABSENT** — two locals summed in place at `tkfdp.rs:433` |
| `CredReduction` (one diff serving both passes) | **ABSENT** — re-derived inline at 2 sites for 2 models, as two half-diffs |
| the 4 cap-boundary loud throws | **0 of 4** — ⛔ see below |
| lossless-key injectivity THROW | **DIFFERENT-SHAPE** — a runtime throw became a doc claim; every Rust key→index map is a silent last-writer-wins insert |
| MASTER REDUCTION discipline | **PRESENT** — 252 "bit-identical" in 40 files, **269 `to_bits()`**, 133 in asserts |
| the host-precompute / pure-kernel 3-tier split | ★ **PRESENT IN FULL** — the same 16-field record feeds the TS reference, WASM and WGSL. **The counter-example: when the port kept an abstraction, it kept it whole** |
| `(N,W)` sufficient-statistic interchange, `ProfileCol`, `gAndDerivs` Taylor arm | **PRESENT** (the last line-for-line — the feared 0/0 re-introduction did not happen) |
| `FSAPipelineBackend` | **ABSENT** — the pipeline is "pure (no wasm)"; the warm-start A/B can only run on one tier |
| `relabelTreeToInputOrder` RE-CHECK | **ABSENT and NOT EXPRESSIBLE** — the invariant belongs to the pipeline but is established in the `[[bin]]`, and the input type carries no name→node map |

⛔⛔ **A LIVE prior/likelihood disagreement, not a missing assertion.** The 4 TS throws exist so the
prior and the likelihood fail loud on the SAME condition. In Rust, on a 3-member block
`tkfdp_sub_logl` reads only members [0] and [1] into the pair marginal and then subtracts `p_smarg`
for **all three** — a silently wrong number — while `tkfdp_log_prior` scores the same block through
the **general** `crp_log_density`, which accepts size 3 happily. **The prior admits n-ary; the
likelihood silently truncates.** Reachable the moment anything constructs a block above cap.

⚠ **And a shipped capability is blocked by it.** `--s-coup`/`--ladder-coup` are declared in the spec
table and then **refused by name** ("the native `--replica` driver does not temper"). ⇒ restoring
that flag is **NOT a replica-driver change**: the quantity it tempers is unreachable because the
decomposition is destroyed before any consumer sees it.

### 2.4 Slice D — enforcement, refusals, CLI, provenance

★ **Rust has MORE enforcement machinery than I credited — 18 guard modules vs TypeScript's 5 lints —
and the census pattern survived better in Rust (5-6 full instances vs 3).** Three structural
properties are gone, and each has produced a measured defect.

**1. Population derivation.** ⚠ **15 of 18 Rust guard modules `include_str!` a HAND-WRITTEN file
list**; only 3 walk the tree. ⇒ a new Rust file is invisible to every guard but those three — the
drift class the guards exist to close, reintroduced *inside the guards*. `resume-safety-guard`'s port
scans **6 of 44** engine files, and its own header notes the hazard is **worse** in Rust
(`FxHashSet` is hash order, not insertion order).

**2. The refusal taxonomy is TypeScript describing Rust, and dies with it.** `ts/refusal-register.ts`
classifies 252 Rust `die()` sites into 9 classes. **Rust has zero refusal classification.** The
`CLASS_DISPOSITION` table, the 4-of-9 prose economy, and the "`permanent-narrowing` absent from the
union by directive" mechanism all have no Rust expression — ⇒ **D-C's only instrument dies with the
TypeScript.** ⚠ And it already covers only **72.6 %**: 94 further `eprintln!; exit(1)` refusals are
outside its population, a set that contains at least one declared capability narrowing.

**3. ★★ The CLI is two independent declarations, and five chain-defining flags have already fallen
through.** `args.rs` is 2197 lines of hand-written clap; `options_spec_table.rs` is a separate
3399-line authored table. ✔ MEASURED on the built binary: spec 375 flags, `--help` 361; the 26
spec-only are the deliberately hidden dynfield family, but **12 are in `--help` with no spec row**,
of which **5 are CHAIN-DEFINING**: `--beta-power` (the stepping-stone temperature, the subject of
this week's tempering rework) and `--weight-trait-{exch,freq,rate,bssvs}`.

✔ Confirmed empirically: `launch` **REFUSES** a manifest carrying `betaPower` — *"a manifest naming
an option that does not exist would run a DIFFERENT analysis than it describes"*. ⇒ on **both tiers**
these five are unreachable through manifest replay, carry no `manifestRole`, and cannot surface in
the web UI. ⚠ The existing `every_mcmc_clap_default_equals_the_spec_default` guard is in full house
style but compares **defaults only** — it passes today with all 12 discrepancies present, because a
flag with no spec row contributes no default pair. ⚠ Also: the binary has **16 subcommands**, the
spec table **9**.

**Other measured gaps:**

| item | verdict |
|---|---|
| `manifestRole` | **CARRIED, NOT READ** — ✔ 0 readers in `rust/src`, and ✔ **no guard checks the value is one of the three literals**, so a typo compiles, serializes and ships |
| `ExecMode<T>` phantom brand | **TIER DOWNGRADE** — a compile-time witness became a **mutable process-global `AtomicU8`** callable from anywhere, with **no `TaggedRun`**, so a result carries no tier evidence. CLAUDE.md records a real cross-test race on it that forced an RAII mitigation. ★ *An RAII guard is a mitigation for a mutable global; it is not a witness* |
| `kernel-firewall-guard` | **build-time lint → PROSE** — `run.rs:601` *states* the property as a true, unchecked sentence, and it is **narrower** than TS's (names only `Instant::now`, not env, fs or ambient randomness) |
| cache registry | **ABSENT, population non-empty** — **7 `thread_local!` + 3 `OnceLock`** caches, none enumerable or resettable; `thread_local!` makes the hazard sharper |
| `assertNewickSafeTaxonNames` | **ABSENT — live divergence.** ✔ MEASURED: a taxon named `a]b` runs at **exit 0** natively and emits `#=GF NH ((a]b:0.11…` — output its own parser can mis-read. TS refuses by name with a remedy |
| `BranchKey` brand | **compile-time brand → bare `type BranchKey = u64`** (zero safety) |
| `CompositionViolation.code` | closed 6-member union → **open runtime `&'static str`** |
| det-math seam | ★ **PRESENT — STRONGER**: a clippy `disallowed_methods` lint denied in CI at three feature sets, vs TypeScript's jest source scan |
| `ForkedRng` | ★ **PRESENT as a DECLARED, REASONED substitution** — `&mut` exclusivity makes the hazard unrepresentable, and the two unported assertions are named with the reason |
| `TargetSpace`/`ProposalSpace` | ★ **PRESENT** — Rust using its type system where TypeScript could not |
| census pattern | ★ **PRESENT, 5-6 instances**, one scoring 5/5 (`wasm_export_census.rs`) — the right template for the refusal register |

⚠ **Scoping note.** The ledger is a declared TypeScript survivor, so most of §T1 being absent is by
directive. But **three ledger items are not ledger-local and do bind the Rust engine**: `ExecMode`'s
type witness (the engine is what is being tiered), `canonicalStateString`/`f64hex` (an injective
state encoding is what makes the bit-exact tier *checkable* — the trajectory digest proves agreement
but does not localise a disagreement), and the epoch chunk-invariance discipline (a property *of the
Rust chain*, currently asserted only by TypeScript). ⇒ if the ledger stays TypeScript, these three
still need Rust homes, or the audit tier's claims outlive their evidence.

---

## 3. The increments

**Sequencing principles, in force order.**

1. ⛔ **RULE 1 (CLAUDE.md):** anything that CAN move a float lands before the work it would
   re-baseline. Measured byte-neutrality is an OUTCOME, not a licence to defer.
2. ⛔ **THE FORCED ORDERING this audit found:** **slot NAMES must be canonical before the generic
   checkpoint channel lands.** A generic channel keyed on names freezes whatever vocabulary exists
   into every checkpoint file on disk; 9 of 24 Rust slot names are Rust-local inventions and 3
   RENAME canonical `TKF92_SLOT_SPECS` entries. Landing the channel first makes the rename a
   file-format migration instead of a refactor.
3. **Live, measured divergences first where they are independent and cheap** — they are reachable
   by a user today, and they are the increments whose gates are easiest to make non-vacuous.
4. **An abstraction lands with its census.** Section 0 clause 4: a port is not done when the
   mechanism exists; it is done when a NEW case is forced through it. Every increment below names
   the guard that makes the next case go through the front door.

### Phase 1 — live defects, independent, cheap

| # | item | size | why first |
|---|---|---|---|
| **I1** | the 5 chain-defining flags with no spec row, **+ widen the clap-vs-spec guard from DEFAULTS to POPULATIONS** | S | ✔ MEASURED live: `launch` refuses any manifest carrying `--beta-power`. The existing guard passes today with all 12 discrepancies present |
| **I2** | `assertNewickSafeTaxonNames` | S | ✔ MEASURED live: `a]b` exits 0 and emits `#=GF NH ((a]b:0.11…` |
| **I3** | the NaN `logHR` guard | XS | TS throws; Rust silently REJECTS — a wrong stationary law reported as a low acceptance rate |
| **I4** | `manifestRole` value guard | XS | 479 rows, 0 readers, no value check: a typo compiles, serializes and ships |

⚠ I1-I4 are **independent of each other and of every later phase**, so they are the increments to
take while the larger designs are still being written.

### Phase 2 — the naming vocabulary (BLOCKS phase 3)

**I5 — slot-name reconciliation.** The 9 Rust-local names are renamed to the canonical TypeScript
ones, and a census compares the two tiers' slot-name sets **as SETS, both directions**, with
`STATED_COUNTS` re-derived exactly. ⚠ The existing
`the_declared_names_are_the_typescript_slot_names` guard **promises this and does not check it** —
it asserts over 4 of 11 implementors, exactly the four whose names already match. Replacing that
guard is part of the increment, not a follow-up.

### Phase 3 — the generic state channel (the abstraction the owner named)

**I6 — `SlotValue` + a `SLOT_CODECS` registry + `serialize_extra`/`deserialize_extra`,** walking
whatever is registered in sorted name order, with `register_slot_codec` refusing a duplicate.

**I7 — route the snapshot through it.** The 16 hand-written `resume_*` fields and the 14 restore
blocks go. ⛔ **Not pure transport:** 10 of the 14 rebuild DERIVED state (`q`/`pi`) or call
`recompute_cur_ll()`, and `summed-out` draws from the rng at construction with no skip-on-resume
guard. Those are the increment, not an obstacle to it.

★ **The deliverable is clause 4's test: a plugin that declares a slot round-trips through
checkpoint, resume and the ledger with no edit outside the plugin.** `8058f4ee`'s
`ResidentCheckpoint` is **superseded** — it is keyed on the Rust `EngineState` field name, a fourth
naming vocabulary, and has zero production consumers. Section 0 clause 1 applies: it is reverted,
not extended.

### Phase 4 — the move/term abstraction

**I8 — a `Term` trait + registry; the 93-arm `run_move` match retires onto it.** This is the
largest single item in the plan and the one section 0 clause 5 was written for. It is NOT attempted
before phases 2-3 land: the arms mutate resident state and fold priors, so the state channel is its
prerequisite, not its sibling.

- ✔ **I8a — the PRIOR half: SHIPPED** (owner decision (a), 2026-12-18). The prior-term registry
  `PriorTerms` + ONE fold; the 170 accept-path call sites and five disagreeing spellings collapse
  onto it; `mixfragSampling` and `goldmanYangKaKs` move to their registered positions. See §9.
- ✔ **I8b — the reattach WEIGHT fold onto the same registry: SHIPPED**, closing plan row
  **W6.A-9b / §A5g** and the `mixfragSampling`/`mixdom` omission this audit found there. ⛔ It was
  NOT the "deliberate re-baseline" this row first called it: measured byte-neutral on 12 of 12
  configurations, because the two missing terms cancel analytically across a topology move. See §10.
- ✔ **I8c — the MOVE half: PARTLY SHIPPED, and the `TERM_OPS` decline is REFUTED on its own ground.**
  Phase 4 removed the prior-fold constraint the 2026-10-29 sweep named, and the re-measurement found
  **FIVE exact-duplicate families covering 26 of `run_move`'s 76 arms and 517 of their lines** — the
  Mode-2 tree-prior scalar slides, now five drivers in `engine/timetree/slides.rs` with a four-test
  census; `run_move` 3339 → 2994 lines.  See §12.  ⚠ The match is NOT retired: 50 arms remain, and
  the residue is not another family (the align/topology kernels, the owner param arms, the Gibbs
  arms, four one-of-a-kind slides).  ⬜ The next candidate, NOT taken, is the ~10-arm owner scalar
  slide, which needs a per-owner generator-rebuild `fn` as well as a prior-slot `fn`.

### Phase 5 — enforcement parity

**I9** guards derive their populations from the tree (15 of 18 read a hand-written file list).
**I10** the refusal taxonomy gets a Rust home — ⛔ **D-C's only instrument currently dies with the
TypeScript**, and already covers 72.6 %. **I11** the three tier downgrades: `ExecMode`'s type
witness, the cache registry (7 `thread_local!` + 3 `OnceLock`), the `BranchKey` brand.

### Phase 6 — kernel numerics

**I12** the 4 cap-boundary throws — ⛔ this closes a LIVE prior/likelihood disagreement, not a
missing assertion.  ~~**I13** the n-ary seating kernel.~~  ~~**I14** `clusterFactorDecomposition`,
which is what actually blocks `--s-coup`/`--ladder-coup`.~~
⛔ **I13 and I14 are BOTH MEASURED to have ZERO reachable consumers, and I14's premise is FALSE — see
§16.**  I14 is the THIRD of three stacked refusals (and the decomposition already exists, fused only
at the return); I13's generality is exercised only by the cap>2 dynfield family, omitted by standing
directive.  The one REAL gap §16 found — `--sample-tkfdp × --replica`, which the reference RUNS — is
downstream of **phase 3's adaptation channel (§17)**, so that comes first.

## 4. Gates

Per CLAUDE.md's artifact tiers, by change surface:

- **`bin/` only** ⇒ cargo + `golden verify` + clippy + typecheck + the touched `native-cli` suites.
- **engine source moves** ⇒ **+ a wasm rebuild and `WASM-PROVENANCE.json` regenerated in the SAME
  commit**, with `npm run test:wasm-tier` reproducing its 4 frozen digests.
- **either leg of a differential gate moves** ⇒ that gate. ⛔ The predicate is *"does the change
  move EITHER leg?"*, never *"did `rust/src/` move?"* — a TS-only validator change reaches the
  jest-hosted backstop with no Rust edit at all (the rule that let 30 failures accumulate).
- **a float can move** ⇒ the ~91-min `engine-logsub-parity` backstop, run and READ before commit.
- **every increment** ⇒ a byte-identity A/B over the config matrix when byte-neutrality is claimed,
  and at least one perturbation proving the new guard BITES.

## 5. What needs the owner

⛔ Nothing in phases 1-3 or 5-6. The TypeScript specifies the shape, and section 0 removes the
"too big a refactor" escape.

✔ **CLOSED (2026-12-18): the owner chose option (a)** — *"I want A. Run the measurement first
anyway, though"*, then *"Yes, i choose A. Proceed"* — and it has SHIPPED: I8a/I8b for the prior half
(§9, §10) and I8c for the move half (§12).

⛔ **THE PARAGRAPH BELOW IS ARCHIVAL — the question as it stood when it was raised, kept for the
reasoning.** Two of its figures are now wrong: the per-arm fold spellings it names are GONE (one
registry, one fold), and the match is 50 spelled-out arms, not 93. Do not quote it as current.

> **ONE decision is owner-level and is reached in phase 4:** the `Term` trait's granularity. TS has
> 87 `Operator` implementors behind one interface; Rust has 93 match arms whose float folds differ
> per arm (`full_prior_from_param` vs `mode2_log_prior_onto` vs a telescoped owner delta). A trait
> that unifies them re-associates those folds ⇒ a deliberate cross-tier re-baseline. **That is the
> owner's call, not the executor's**, and it is raised when phase 4 begins — with the measurement in
> hand, not before.

⚠ What the measurement then showed, and the reason the predicted re-baseline did not happen: the
flat fold is byte-neutral on 39 of 39 configurations (§9) and the slide drivers on 31 of 31 (§12),
because each is the arm body's own float order written once rather than a new one.

---

## 6. Phase-2 measurement — the slot vocabulary (taken 2026-12-18, before any of phase 3)

✔ Measured independently of the gap agents, and agreeing with them: **24** slot names are declared by
Rust's `SampledSlots` implementors, and **9** do not exist anywhere in the TypeScript.

⛔ **The `SampledSlots` trait's own doc asserts the opposite**: *"These are the TypeScript slot names
(`codon.omega`, `raser.gammaAlpha`), NOT the Rust field names — the point is to speak the
reference's vocabulary, since that is what a linkage spec, a checkpoint and a cross-tier census all
key on."* For 9 of 24 that is false. Pattern 8, in code written during this very session.

**Six are plain RENAMES** — the same quantity, a different name:

| Rust | TypeScript |
|---|---|
| `branchOmega.gridOmegas` | `branchSub.classParams` |
| `cmixture.exchangeabilities` | `mix.exchangeabilities` |
| `cmixture.frequencies` | `mix.frequencies` |
| `cmixture.weights` | `mix.weights` |
| `partition.q` | `partition.rates` |
| `tree.ne` | `coalescent.Ne` |

**Two more are renames under a nested TypeScript namespace:** `mixdom.kappaMain` → `mixdom.top.kappa`,
`mixdom.domDist` → `mixdom.top.nu`.

★★ **AND THE NINTH IS NOT A RENAME AT ALL — IT IS A DIFFERENT STATE DECOMPOSITION, which is what
makes the forced ordering load-bearing rather than tidy.** Rust's `mixdom.domains` is a SINGLE flat
`RealArray` interleaving, per domain, `[ins_rate, del_rate, freq…, exch…]`. The reference splits
exactly that state across THREE separately-named, separately-SHAPED slots:

| TypeScript slot | shape |
|---|---|
| `mixdom.indel` | ndom × 2 |
| `mixdom.sub.frequencies` | ndom × A |
| `mixdom.sub.exchangeabilities` | ndom × A(A−1)/2 |

⇒ three consequences, none of which a rename would have: a checkpoint written by one tier is
**unreadable** by the other; a linkage spec that shares `mixdom.sub.frequencies` across families —
which the reference can express, because sharing is per-slot — has **no Rust slot to name**; and a
cross-tier slot census cannot be written at all, because the populations are not in bijection.

⇒ **this is why §3's sequencing puts I5 before I6/I7.** Landing the generic channel first would
freeze Rust's interleaved blob into the on-disk format, and the repair would stop being a refactor
and become a file-format migration.

⚠ **AND THE GUARD THAT CLAIMS TO CHECK THIS DOES NOT.**
`the_declared_names_are_the_typescript_slot_names` asserts over **4 of 11** implementors — exactly
the four whose names already agree. Replacing it with a both-directions census over the full
population is part of I5, not a follow-up: a guard that names the property and checks a subset is
how the nine got written in the first place.

⛔⛔ **AND `slot_names()` / `sampled_slots()` HAVE ZERO PRODUCTION CONSUMERS — only tests read them.**
✔ Measured across `rust/src`. That cuts two ways and both matter:

- it makes **I5 free**: renaming the nine moves no behaviour, breaks no user-facing surface, and
  cannot re-baseline a float — so the one thing standing between the port and the reference's
  vocabulary is the edit itself;
- and it says the `SampledSlots` trait is currently **a declaration nothing reads**, which is the
  same shape as `8058f4ee`'s `ResidentCheckpoint`. ⇒ **I6/I7 is what gives it a consumer**, and
  until then "Rust has the slot abstraction" is a statement about a trait definition, not about the
  engine. ★ That is the clearest statement of what phase 3 is actually for.

---

## 7. Execution log — Phase 1

### I1 — five chain-defining flags with no spec row

✔ MEASURED by diffing the built binary's `mcmc --help` against `options_spec_table.rs`: **12** flags
have no row — 7 native-only tooling, **5 chain-defining** (`--beta-power`,
`--weight-trait-{exch,freq,rate,bssvs}`). Both halves proven chain-defining against a control.
⛔ The spec IS the manifest vocabulary, so a binding flag outside it is unreachable through replay
on both tiers and carries no `manifest_role`.

★ All five were ALREADY declared on the TypeScript side — `trait-ctmc.ts`'s own `MoveDescriptor`s
name `--weight-trait-rate`, `traitCTMCTerm` has always accepted the four weights, and `runMCMC` has
always validated `betaPower`. What was missing was the row and one hop. ⚠ A row WITHOUT the hop
would have been worse: the TS CLI registers commander options generically from the spec, so a row
alone makes it parse the flag and silently ignore it.

⚠ The wider population: **14** `MoveDescriptor.cliFlag` declarations have no spec row and **12 exist
on neither tier** — `--weight-mix-exch` is a stale rename of the shipped `--weight-cmixture-exch`,
so the web Moves panel offers a flag that does nothing. Same drift, seen from the other side.

⚠ **The golden `cli/import-manifest` cell moved, and that is the feature working.** `manifest_builder`
seeds every spec key that has a default, so the manifest went 310 → 315 keys (327 → 332 lines). ✔
Re-MINTED, not regen'd: the mint re-reads the TypeScript bytes in Rust and refused to freeze
anything the reference did not also produce — `certified_by=ts-cli`. ⚠ One cell moved, under the
W1-7 guard's threshold, so no `GOLDEN-REBASELINE:` attestation is owed.

### I2 — the native wrote a file its own parser could not read

✔ MEASURED: on a tree-less Stockholm whose first row is `a:one`, the native exits **0** and writes a
`#=GF NH` the native itself then fails to read (`no branch length for edge (2,5)`). Same for
`:` `,` `(` `)` `;`. The reference refuses all of them at ingest, by name, with a remedy.

⚠⚠ **TWO PROBES WERE INVALID AND THE CONTROL CAUGHT BOTH.** The obvious FASTA fixture makes the
native exit 1 on the SAFE control too (it cannot read a bare FASTA — the W6.A-20 gap), so the
divergence reads as agreement; and `]` is the one metacharacter the native's reader TOLERATES, so
the first probe round-tripped and looked benign. ⚠ Whitespace is unreachable through Stockholm at
all (`a b ACGT…` is read as taxon `a`), so it is covered by the cargo unit tests, which can supply a
name a file format cannot — a cross-tier row there would pass or fail for an unrelated reason.

### I3 — `kernel_accept`, and a partial repair caught by deriving the population from the CALLEE

✔ MEASURED: the accept expression `draw < logAccept && respects_length_cap(h, caps)` was written out
at **94 sites** — **76 of them in `state.rs`**, the term-operator arms the reference explicitly
unifies (*"Route the plugin-operator accept through the SAME single kernelAccept as core moves"*).

⛔⛔ **In Rust a NaN acceptance ratio SILENTLY REJECTS** (`x < NaN` is false), so a target that
failed to evaluate was indistinguishable from a move the chain declined: exit 0, a plausible output
file, and an acceptance rate nobody has a baseline for. The reference THROWS at every one of its
accept sites. ⇒ the port was weaker than the spec at the place a silent weakness is worst.

⚠⚠ **AND THE FIRST PASS COVERED 55 OF THE 94 — the exact failure the change exists to fix,
committed on the change that quotes it.** The 94 are not spelled alike: the draw appears as a bound
`accept_draw` (55), as a bound `ad` (21), and INLINE as `rng.random().dln()` (18). A regex keyed on
the NAME `accept_draw` found 55 and left 39 — *"a guard added to one copy is a guard the next copy
does not have"*. ★ What found the other 39 was changing the question from *"where does this spelling
appear?"* to *"who calls `respects_length_cap`?"* — a population derived from the CALLEE, which has
no caller outside the accept path. **Derive the population from the thing being guarded, never from
the way a call site happens to be written.**

★ `#[track_caller]` rather than a move-name argument: the panic reports the CALL SITE's `file:line`,
which localises more precisely than the reference's hand-written names and — unlike a label passed
at 94 sites — cannot drift from the move it claims to name.

⚠ ONE accept stays inline and says why: `engine_branch_slide_chain` is a standalone §P2 validation
driver with no `CapCfg` at all, so routing it through the shared step would mean inventing a cap it
does not have. It takes the NaN half directly.

### I6 groundwork — two things a naive port of `serializeExtra` gets wrong, both found by generating the fixture from the LIVE reference

The checkpoint wire shape is `{slotName: {kind, value}}`, slot names sorted. ✔ Generated from
`ts/priors.ts serializeExtra` on a map deliberately built OUT of sorted order (a fixture built in
sorted order cannot tell a sorting serialiser from one that preserves insertion order):

**(1) ⛔ JS OBJECT KEY ORDER IS NOT LEXICOGRAPHIC FOR INTEGER-LIKE KEYS.** ✔ MEASURED: a `RealMap`
with keys `9, 10, 2` emits `{"2":…,"9":…,"10":…}` — ascending NUMERIC — while a `StringMap` with
`c:2, a:1, b:10` emits lexicographically. That is ECMAScript's own property-order rule (array-index
keys ascending, then the rest in insertion order, and the codec sorts before inserting). ⚠ The usual
`RealMap` keys are packed numeric `BranchKey`s, so this is the COMMON case, not an edge one — and a
Rust `BTreeMap` or a `sort()` on the pair vector would emit `10, 2, 9`. The reference's own codec
comment says as much ("V8 already forces ascending-numeric JSON emission") and the port has to
reproduce it explicitly.

**(2) ⚠ NUMBER FORMATTING DIFFERS AND CANNOT BE MADE IDENTICAL FOR FREE.** ✔ MEASURED: JS emits `2`
where `serde_json` emits `2.0`; both agree on `-1.5`, `0.1` and `1e-300` (both use the shortest
round-trip form). ⇒ the Rust channel can match the reference's CONTENT and its KEY ORDER exactly,
and cannot match its BYTES without a JS-compatible float printer.

⇒ **I6's cross-tier gate therefore asserts content + key order, and DECLARES the formatting
difference with its measurement** rather than claiming a byte-identity it does not have. ⚠ That is
not a new limitation: cross-tier checkpoint interop is already a named deferral (the TS-exact
`manifestDigest`), and a Rust-written checkpoint is read by Rust. What would be new — and is
avoided — is a gate that *claims* byte-identity and passes because nothing ever compared the bytes.

⚠ **A SHARED gap I1 makes visible without creating:** ✔ MEASURED, `--beta-power` is threaded into
neither tier's `--replica` path (TS's replica driver never reads `betaPower`; the native's
`beta_power` has no occurrence after the replica branch), so `--replica --beta-power 0.5` silently
runs an UNTEMPERED cold rung on both. The native at least range-validates the value first. Symmetric
⇒ not a port divergence, so it is recorded here rather than fixed under a parity increment; it
belongs with the other `--replica` deferrals, which already refuse several flags by name.

⚠ **A SECOND shared gap I2 makes visible without creating, and it is sharper than the first.**
✔ MEASURED: `init` accepts a Newick-unsafe taxon name on BOTH tiers (exit 0) and writes it into the
`#=GF NH` it emits — so **both tiers' `init` produce a file their own `mcmc` then refuses**, with
the identical message, while the safe-name control round-trips on both. The reference's check lives
in `build-run.ts`/`warm-init-input.ts`, which `init` does not route through.

⛔ **NOT fixed here, and the reason is the no-narrowing rule rather than scope.** Adding the check
to the native `init` alone would make the port refuse an input the reference runs — a capability
narrowing, which D-C forbids. It is a defect in the reference that the port now reproduces exactly,
which is what a faithful port is for; closing it is a two-tier change and an owner's call.

### I7 groundwork — the surface, measured

⚠ **PLAN/RECORD CORRECTION.** CLAUDE.md's resident-split landmark says the `Snapshot` *"still
carries 16 hand-written `resume_*` fields and 14 restore blocks"*. ✔ MEASURED: the struct has **20**
fields of which **13 are per-model state** (`indel`, `sub_mix`, `gtr`, `gy94`, `cat`, `raser`,
`mutsel`, `site_omega`, `branch_omega`, `branch_site_omega`, `mutsel_sites`, `mixdom`, `mode2`); the
other 7 are run identity and transport (`version`, `iter`, `num_iterations`, `history`,
`node_names`, `rng_hex`, `fingerprint`) plus the two never-read descriptive ones. `commands/mcmc.rs`
reads **22** distinct `snap.*` fields. ⇒ I7 replaces **13** bespoke types — tuples, `Vec`s, and
dedicated `*ResumeState` structs, one shape per model — with the one channel.

★ **And `SNAPSHOT_VERSION` already exists for exactly this.** The version field landed with the rule
that a v0/v1 file is grandfathered to format 1 and refused by name when the constant moves — written
for *"when W9-6 bumps to 2"*. I7 is that bump: a generic `extra` is a format change, the field is
how an existing checkpoint is refused with a reason instead of being mis-read, and the back-compat
path is already specified and tested.

### ⛔ A SEQUENCING SELF-CHECK: I6 must not land without I7

The gap analysis's sharpest criticism of the port's recent work is that it produced DECLARATIONS
WITH NO CONSUMERS — `8058f4ee`'s `ResidentCheckpoint` (zero production readers) and, as §6 measures,
the whole `SampledSlots` trait (`slot_names()`/`sampled_slots()` are read only by tests). Section 0
clause 4 says the same thing positively: a port is done when a NEW case is forced through the
mechanism, not when the mechanism exists.

⇒ **I6 (the codec) shipped on its own would be a third declaration with no consumer**, and the fact
that it is a faithful port of `serializeExtra` would not change that. They land together: I6 is the
channel, I7 is what makes the engine use it, and the acceptance test is clause 4's — a plugin that
declares a slot round-trips through checkpoint and resume with no edit outside the plugin.

★ **I7 has the enumeration it needs already.** `declare_checkpoint_residents!` (16 residents) was
built by the resident-split increment and is independent of the serialisation shape, so it is kept;
what is superseded is `ResidentCheckpoint` itself, which keys on the Rust `EngineState` FIELD name —
a fourth naming vocabulary, next to the reference's slot names, the Rust field names, and the trace
column names. ⇒ `SampledSlots` grows a `restore_slots` half, the trait gains the round-trip property
a census can assert over every implementor, and `SNAPSHOT_VERSION` bumps to 2 so an existing
checkpoint is refused by name rather than mis-read.

⚠ **AND THE THREE POPULATIONS I7 TOUCHES DO NOT COINCIDE — measured, because assuming they did
would make the channel silently narrower than the hand-written one it replaces.**

| population | size | members |
|---|---|---|
| `declare_checkpoint_residents!` | **16** | gtr · gy94 · raser · mutsel · site_omega · branch_omega · branch_site_omega · mutsel_sites · cat · partition · cmixture · tkfdp · site_nu · mixdom_term · trait_model · summed_out |
| `SampledSlots` implementors | **11** | the ten matching above, **plus `Mode2State`**, which the checkpoint list does not name |
| `Snapshot` per-model fields | **13** | incl. `indel` and `sub_mix`, which are not residents |

⇒ **SIX checkpoint residents cannot declare a slot today** — `site_omega`,
`branch_site_omega`, `mutsel_sites`, `site_nu`, `trait_model`, `summed_out` — and three of those
(`site_omega`, `branch_site_omega`, `mutsel_sites`) DO carry a bespoke `Snapshot` field, so the
generic channel cannot replace the hand-written one until they have an impl. ⇒ I7's real surface is
**13 bespoke fields to retire + 6 `SampledSlots` impls to add + `restore_slots` on all 17**, not a
transport change. ⚠ `Mode2State` is the reverse case: it declares slots and is absent from the
checkpoint enumeration, which is a second thing to reconcile rather than the same one.

⚠ **A TOOLING GOTCHA THAT COST A MEASUREMENT, recorded because it reads as an absence.**
`ts/__tests__/__test_helpers__/native-refusals.ts` is classified `data` by `file(1)` (its ⛔/★ prose
plus the NUL this repo uses as a key separator), and `grep` on it silently returns NOTHING rather
than the usual "Binary file matches". Three greps for `export`, `die(`, and a comment phrase all
came back empty on a file whose `head` plainly contains them — i.e. the tool reported "absent" for
"present". ⇒ use `grep -a` on this repo's heavily-annotated TypeScript, and treat an unexpectedly
empty grep as a question about the tool before a fact about the code.
([[a-silent-gate-is-not-a-passing-gate]], in the measuring instrument rather than in a gate.)

### ⛔⛔ The slot declarations are INCOMPLETE, not merely mis-named — and I5's census cannot see that

✔ MEASURED per namespace, before the rename (so the `mix.*`, `coalescent.*` and `branchSub.*` zeros
are the rename, not an absence):

| namespace | reference declares | Rust declares |
|---|---|---|
| `cat` | 3 (`alphaZ`, `profiles`, `rho`) | **1** |
| `column` | 3 (`catClass`, `partition`, `siteClass`) | **1** |
| `cluster` | 3 | **2** |
| `mixdom` | 5 | 3 (→ 5 after the split) |
| `trait` | 4 | **0** |
| `site` + `siteOmega` + `branchSite` | 7 | **0** |
| `codon`, `raser`, `mutsel`, `partition` | 2/2/2/3 | 2/2/2/3 ✓ |

⇒ the zeros line up exactly with the **six residents that have no `SampledSlots` impl**, and the
partials (`cat` 1-of-3, `column` 1-of-3, `cluster` 2-of-3) are residents that DO declare but declare
less than their own `*ResumeState` carries — `CatResumeState` is four fields and `CatResident`
declares one slot.

⚠ **I5's census is one-directional BY CONSTRUCTION and therefore blind to this.** It asserts every
declared name is a reference name, which catches an invented name and cannot catch a missing one.
The reverse direction is COUNTED rather than failed, for a good reason — the port is incomplete by
plan, so failing on it would be noise — but the count is over the whole vocabulary, not per
resident, so a resident silently declaring half its state does not move it.

★ **I7 is what makes completeness checkable, and it is also what makes it MATTER.** Once the
checkpoint is the slot channel, a resident that under-declares produces a file that silently omits
state, and the resume continues from a state the chain never had — the exact failure the version
field exists to make loud. ⇒ the completeness check belongs with I7, as a per-resident round-trip
property (`restore(serialize(x)) == x` over every implementor), where a dropped slot fails by
construction rather than by anyone remembering to compare two lists.

### ⛔⛔ FIVE PRE-EXISTING RED SUITES, one cause — found by controlling a tier-1 run rather than assuming

Tier-1 was NOT green at HEAD. ✔ Every red was attributed by stashing this session's changes and
re-running: all five fail identically without them, and two further suites
(`cli-posterior-predictive-params`, `cli-checkpoint-resume`) are parallelism-flaky and pass serially.
⚠ CLAUDE.md records this tier as *"370/370 suites, 3271/3271 tests, ZERO SKIPS"*; that figure is
stale and reds have been shipping under it.

**All five trace to the 2026-12-15 λ≥μ batch, and to one sentence in its own landmark:** *"✔ All
NINE shipped model files declare `insrate: 0.01, delrate: 0.01`"*. It repaired those nine. The
population is not nine.

| suite | what the batch left behind |
|---|---|
| `cli.test.ts` | asserts the RETIRED clamp warning (*"adjusted delrate"*, *"TKF92 requires lambda < mu"*) on the premise that `lg.json` has λ==μ — which that batch changed |
| `cli-raser-switch-count.test.ts` | an **inline** fixture `insrate: 0.02, delrate: 0.02` ⇒ the CLI exits 1, three asserts before anything about switch counts |
| `native-cli-final-target.test.ts` | an **inline** `INDEL` constant with λ==μ ⇒ all 13 cells exit 1 |
| `native-cli-loadmodel.test.ts` | a case LABELLED *"λ≥μ adjustment"* feeding λ>μ through a compare-the-tiers body that cannot run when both refuse |
| `unit-census.test.ts` | a different batch, same shape: a ported row cites `stepping_stone.rs::recover_beta0_uses_untempered`, deleted by the 2026-12-16 tempering work |

★ **THE CLASS: the repaired population was the nine files someone enumerated, not the set of places
the retired behaviour was depended on.** [[hand-maintained-list-drift-class]] applied to FIXTURES
and to the tests that asserted the old behaviour — and the register built to catch exactly this
(`unit-census`) was itself red, so it could not report.

✔ All five repaired here: the three fixtures declare `delrate = λ·1.1` bit-identically (the rule the
nine shipped files took), and the two stale assertions are RE-POINTED to the behaviour that replaced
the clamp rather than deleted — including a measured shape difference worth having: at λ≥μ
TypeScript THROWS while the wasm entry point returns an object carrying an `err` key, so a
cross-tier refusal assertion has to name both signals.

⚠ **AND ONE OF MY OWN MEASUREMENTS WAS WRONG THE SAME WAY TWICE.** `grep` returned nothing on a file
`file(1)` calls `data` (reading as "absent"), and a `| head -8` truncated a combined jest run's FAIL
list so a failing suite read as passing — which is why the count here is five rather than the four I
first wrote. ⇒ when a tool reports an absence, check the tool before the code.

### ⚠⚠ CORRECTION to §7's I7 surface — the hand-written channel is THREE layers, not one

My earlier note said CLAUDE.md's *"16 hand-written `resume_*` fields and 14 restore blocks"* was
wrong because the `Snapshot` has 13. ✔ Re-measured: **both are right and they describe DIFFERENT
STRUCTS.** The channel is three layers deep, and I7 has to decide which of them it generalises:

| layer | what it is | size |
|---|---|---|
| `Snapshot` (`bin/evolmoves/snapshot.rs`) | the **FILE** format on disk | **13** per-model fields |
| `NativeRunConfig` (`engine/run.rs`) | the **ENGINE's** wire | **16** `resume_*` fields |
| `engine/run.rs` body | where they are APPLIED | **85** `resume_` references |

⛔⛔ **AND THE MIDDLE LAYER CROSSES THE WASM BOUNDARY** (`NativeRunConfig` appears in
`wasm_api.rs`), so changing its shape changes a cross-tier contract that TypeScript builds. That is
a materially different risk from reshaping a file format the same tier reads back, and it is not
something the earlier sizing accounted for.

⇒ **I7 is bigger than §7 implies and should be re-sized before it is started.** The honest reading
is that it is at least two increments: the `Snapshot`/file layer (same tier reads it back; the
version field already specifies the refusal path) and the `NativeRunConfig`/engine layer (a wasm
contract, so it owes the full cross-tier gate treatment). ⚠ Doing the engine layer first would put a
wasm-wire change under a resume path — the one path where a defect means *a chain continuing from a
state it never had* — which is the worst place in this codebase to be wrong.

★ The measurement that makes this tractable is still the one in §7: 6 of the 16 checkpoint residents
have no `SampledSlots` impl, and three of those carry a bespoke `Snapshot` field. Those six are the
prerequisite for EITHER layer, they are additive, and they are independently checkable by the
round-trip census. ⇒ that is the first increment, whichever layer goes next.

### The six missing `SampledSlots` impls, measured — five are uniform, the sixth needs a new KIND

✔ Every one of the six owners' reference slot names and KINDS read off the TypeScript `stateSchema`:

| resident | reference slots | kinds | `trace_entries()` |
|---|---|---|---|
| `SiteOmega` | `site.omegaClass`, `siteOmega.weights` | StringMap, RealArray | empty |
| `SiteNu` | `site.nuClass`, `siteNu.weights` | StringMap, RealArray | empty |
| `BranchSiteOmega` | `branchSite.siteClass`, `branchSite.weights`, `branchSite.omegas` | StringMap, RealArray ×2 | empty |
| `MutSelSites` | `site.mutselClass`, `siteMutsel.weights`, `siteMutsel.fitness` | StringMap, RealArray ×2 | empty |
| `TraitModel` | `trait.exchangeabilities`, `trait.frequencies`, `trait.rate`, `trait.indicators` | RealArray ×3, IntegerArray | empty |
| `SummedOut` | `ancestral.sequences` | **`AncestralSeqs`** | empty |

⚠ The `trace_entries()` column is EMPTY for all six by construction, not by omission — these are exactly
the six residents the resident-split measured as carrying sampler state while emitting no trace column.

★ **FIVE of the six need no new machinery at all**: their `sampled` groups are already split out
(`z_map` + `weights`, plus `profiles` for MutSelSites), the kinds are ones `SlotValue` already has, and
the names are already in the frozen list. ⛔ **The sixth is a different proposition.**
`ancestral.sequences` declares kind `'AncestralSeqs'` — a SEVENTH codec kind, which Rust's `SlotValue`
enum does not have — and `summed-out` is independently the one owner CLAUDE.md records as costing more
than transport, because it draws its overlay at construction with no skip-on-resume guard.

⇒ the increment is **five impls plus the round-trip census**, with `SummedOut` declared outstanding by
name. ⚠ That is NOT the forbidden "step 4 for a subset": nothing is being wired into a production
restore path here. It is the additive declaration layer, complete for every owner whose kind exists,
with the one owner that needs a new kind named rather than quietly skipped.

★ A side benefit worth having: `siteMutsel.weights` / `siteMutsel.fitness` are in the frozen list, which
is a second, independent confirmation that the extractor read `mutsel-sites.ts` — a file an earlier grep
of mine was too narrow to see, and which I briefly suspected it had missed.

### ⛔⛔ A PREDICATE BUG the five impls expose: "implements the trait" was standing in for "traces"

✔ MEASURED before writing a line of the five impls, by reading what the sibling census actually does.
`residents.rs`'s trace census derives its population as *"every `EngineState` field whose type
implements `SampledSlots`, i.e. every field that HAS trace entries to contribute"* — via
`impls_sampled_slots(ty)`, a TEXT SCAN for `SampledSlots for <Ty>`. Its failure message says the
resident *"contributes trace entries but is NOT in `declare_trace_residents!` — it would be silently
untraced"*.

⛔ **The `i.e.` in that comment is the bug.** Implementing the trait and contributing a trace column
are different properties, and they coincided only because every implementor so far happened to trace.
All five impls added here return an EMPTY `trace_entries()` BY CONSTRUCTION — they are five of the six
residents the resident split measured as carrying sampler state and emitting no trace column — so each
one makes that census fail with a message that is **false in both halves**: they contribute no trace
entries, and they are not silently untraced.

★ This is NOT a cost of the five impls; it is a defect they SURFACE. The census would have fired the
same false failure for anyone adding a `SampledSlots` impl to a non-tracing resident, which is exactly
what the plan calls for in six places. ⚠ And the repair cannot be "bump a count": there is no count —
the assertion is a set difference, and the sets genuinely differ now.

⇒ the fix is the house SELF-DISPOSING ESCAPE LIST: a resident may be declared as implementing the
trait while contributing no trace column, with a reason — and the declaration is CHECKED, by requiring
that resident's `trace_entries` body to be the empty form. A declared exemption whose resident later
grows a trace column goes STALE and fails, so the list empties itself rather than accumulating. That
is the shape `SNAPSHOT_REFUSED` and the refusal register already use here, applied to the one place
where the trait's two populations were conflated.

### ⚠⚠ Two self-inflicted defects in I7a, caught in the same minute, pulling in OPPOSITE directions

Both are about the same line — where a source-scanning census stops reading — and together they are a
better argument for the rule than either alone.

**(1) The census would have failed on its own negative control.** The consistency scraper reads
`slots.rs` as a FILE, and the file contains the synthetic fixture `SampledSlots for Bad1`, whose entire
purpose is to declare a slot it does not emit. ⇒ the production census finds the scraper's own
deliberately-broken input and reports it as a production defect. This estate has been bitten by the
self-match twice before (a `#[test]` counter matching its own needle, then matching the COMMENT
explaining the first one). ⇒ the scan stops at the first `#[cfg(test)]`: an impl inside a test module is
not part of the production surface.

**(2) That same rule immediately hid all five of the impls the increment exists to add.** ✔ MEASURED:
the script APPENDED them to end-of-file, and both files have their `#[cfg(test)]` module well before the
end (`config.rs` line 2096 of 2319; `trait_ctmc.rs` line 272 of 714). So every new impl sat BELOW the
cut and became invisible — silent coverage loss, which is precisely the class the census exists to
close, reintroduced by the fix for (1).

★ The repair is not a smarter predicate but correct PLACEMENT: production impls belong above the test
module. Rust does not care, which is why nothing complained; a census does, and that is the argument for
having one. ⇒ the five impls were MOVED, and `config.rs`'s `#[cfg(test)]` now sits at 2209 with the four
impls at 2101.

⚠ The order in which these two surfaced is luck, and worth saying plainly: had I not checked the
positions, (1)'s fix alone would have left the increment GREEN, with its five additions unmeasured by
the census shipped alongside them. A green census over an empty population is this estate's most-repeated
failure, and it was one unexamined assumption away here.

### I7a — SHIPPED: five impls, a predicate repaired, two censuses that did not exist

Five of the six missing `SampledSlots` impls, the trace-population predicate repaired, a
declaration-consistency census over all fifteen implementors, and the sixth resident declared
outstanding by a self-disposing test.

✔ cargo **907 / 0** (901 → 903 → 907) · `golden verify` **unmoved** · both clippy seam-gates 0 ·
unowned-slot literal **85 → 71**, the arithmetic even.

**What it does NOT do, stated so the next increment is not misread as smaller than it is.** Nothing
here is wired into a production restore path. There is no `restore_slots`, the `Snapshot` still
carries its 13 bespoke fields, `NativeRunConfig` still carries its 16 `resume_*`, and `run.rs` still
applies them at 85 sites. ⇒ **the layer question in the correction above is still open and still owed
a decision**: the file layer and the engine layer are different risks, and the engine layer crosses
the wasm boundary under the resume path.

★ What the increment DOES buy toward either layer is the prerequisite both need: every resident whose
kind already exists can now say what state it holds, and a census checks that what it SAYS matches
what it EMITS. That property had no check for any resident before, and it is the one a transport
layer would have silently depended on.

### ⛔⛔ I7b — the codec registry is EXTENSIBLE and the port read it as one file's four

**The claim that was wrong, and where it lived.** `slots.rs`'s module doc said the value space *"is
`ts/priors.ts`'s registered codec set, exactly: `RealArray`, `IntegerArray`, `StringMap`,
`RealMap`"*, and the `SlotValue` doc repeated it (*"do not extend it without extending that registry
too"*). Both read as a warning against unilateral extension. ✔ MEASURED by scraping every
`registerSlotCodec(` call under `ts/`:

| file | kind | registered by |
|---|---|---|
| `ts/priors.ts` | `RealArray`, `IntegerArray`, `StringMap`, `RealMap` | the core |
| `ts/ancestral-sampling.ts` | **`AncestralSeqs`** | a PLUGIN |
| `ts/indel-ordering.ts` | **`BranchPaths`** | a PLUGIN |

⇒ **SIX kinds across THREE files**, and `registerSlotCodec` is exported precisely so a plugin can
add one — which the reference's own plugins do, twice. The port had four. So the sentence was not
merely imprecise: it scoped the registry to one file and therefore described the port as COMPLETE
against a set it was two kinds short of. That is this programme's recurring Pattern-8 shape, inside
the module whose entire job is to speak the other tier's vocabulary.

★ **And it explains the previous increment's "outstanding" item rather than merely fixing it.** I7a
declared `SummedOutResident` outstanding because its slot `ancestral.sequences` needs kind
`AncestralSeqs`, *"a SEVENTH codec kind"* — and called adding it *"a decision, not a
transcription"*. ✔ With the registry's real extent measured, it is a transcription after all: the
reference registers that kind, in a file the earlier scan did not read.

⚠ **The two plugin kinds share ONE wire shape and are still TWO variants, deliberately.** Both
serialise to `{ [integerKeyString]: number[] }` — `AncestralSeqs` is node → residue indices,
`BranchPaths` is packed `BranchKey` → SMIDE state path. One tagged variant would carry both. They
are kept apart because the cross-tier census is a SET EQUALITY over `kind()` against those six
registrations, and the 1:1 correspondence is what makes that comparison mean anything.

### ⛔⛔ A SEVENTH missing declaration, in a resident the I7a census counted as complete

✔ MEASURED: `MixDomResident` declared **five** slots and holds **six** pieces of sampled state.
`MixDomResumeState` carries `psi` — it must, since `resampleOrdering` drifts ψ and a resume that
reset it would continue a different chain — and `slot_names()` never mentioned it. The reference's
name for it is `indel.ordering`, the slot `withIndelOrdering` owns.

★ **THE CONSISTENCY CENSUS COULD NOT SEE IT, AND THAT IS THE REUSABLE POINT.** I7a's
`every_impl_declares_exactly_the_slots_it_emits` compares `slot_names()` against the KEYS of
`sampled_slots()` — i.e. it checks the declaration is SELF-consistent, which a declaration omitting
a field is. ⇒ **completeness has to be measured against something OUTSIDE the declaration**, and the
resume mirror is exactly that: an independently-derived answer to *"what state must survive a
checkpoint"*. A census comparing a declaration to itself is the shape that passes while a resident
quietly under-declares.

⚠ **AND WHERE THE SLOT IS DECLARED RECORDS A STRUCTURAL DIFFERENCE, not just a field.** In the
reference, `indel.ordering` is owned by **`withIndelOrdering`**, a composable WRAPPER — any indel
model can be composed with ψ-ordering, and the slot travels with the wrapper. The port folded that
wrapper into `MixDomResident`, so ψ is a FIELD of one model and is reusable by nothing. Declaring
the slot on `MixDomResident` is therefore correct *for this port* and is also the audit's own thesis
in miniature: the reference expressed as a reusable abstraction what the port expressed as a field
on the single model that happened to need it first. ⬜ Un-folding it is not this increment's and is
not currently blocking anything — recorded so the next reader knows the attribution is a
consequence of the port's shape rather than the reference's.

### I7b — SHIPPED: the two plugin kinds, the last two declarations, and a COVERAGE census

- **`SlotValue` gains `AncestralSeqs` and `BranchPaths`**, plus `SlotValue::KINDS` so the set is
  comparable rather than described. The two false doc claims are corrected in place, with the
  measurement, rather than deleted.
- **`SummedOutResident` and `MixDomResident` declare their last slots** — `ancestral.sequences` and
  `indel.ordering`. ⇒ **all 16 checkpoint residents can now enumerate their state.**
- **NEW `every_checkpoint_resident_can_declare_its_state`** — the census that says the generic
  channel cannot be NARROWER than the hand-written one it replaces. A resident in
  `declare_checkpoint_residents!` with no `SampledSlots` impl is one the generic path would carry
  NOTHING for; the restore would simply not fire and the resume would succeed with that state RESET.
  ✔ It would have failed naming SIX residents before I7a and ONE before this increment.
- **The self-disposing outstanding test is DELETED**, as its own failure message instructed, and the
  two questions it told the next reader to answer are answered at the work: the variant is
  `SlotValue::AncestralSeqs`, and the construction-time rng draw is **still not skipped**.
- **`ts/__tests__/slot-vocabulary-parity.test.ts` gains the KIND census** (both directions, as sets,
  scraped from the live reference) — the W2-5 shape again: the durable half is the Rust enum, the
  cross-tier half certifies it. ⚠ Its plugin half is pinned SEPARATELY, because a scrape that
  silently stopped resolving constant-valued kinds would leave the set equality passing against a
  four-kind reference — which is the exact state this increment found.

⚠ **IT CHECKS ENUMERABILITY, NOT RESTORABILITY, and that distinction is the next increment.** An
impl says what the state IS; nothing here says it can be put back. That needs `restore_slots` and a
round-trip assertion over every implementor. Said plainly so a green run of the new census is not
read as *"the channel works"*.

⚠ **AND IT DOES NOT LIFT A SINGLE RESUME REFUSAL.** `summed-out` keeps its `SNAPSHOT_REFUSED` row
unchanged: it still has no restore block, and the independent blocker that row names — the overlay
is DRAWN AT CONSTRUCTION with no skip-on-resume guard, backstopped by `run.rs`'s
`!(summed_out && resume_rng_hex)` assert — is untouched.

**✔ PROVEN TO BITE, both new guards, under REALISTIC defect shapes.** The kind census: reverting
`KINDS` to the port's four fails naming both, while the NAME census correctly stays green (a
different question). The coverage census: ⚠ the obvious perturbation — renaming the impl's type —
breaks COMPILATION, so no test runs and cargo reads like a short suite (the trap this estate already
recorded). The valid one reproduces the actual I7a defect: **move the impl BELOW the `#[cfg(test)]`
cut**, which compiles fine and legitimately hides it from the production-only scraper. It fails with
`checkpoint resident(s) ["summed_out (SummedOutResident)"] do not implement SampledSlots`.

**GATES:** cargo **911 / 0 across 32 binaries** (unchanged — **+1** coverage census, **−1** retired
outstanding declaration, the arithmetic even) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
**unmoved** · both clippy seam-gates 0 · typecheck 0 · the unowned-slot literal **71 → 69** (two
slots adopted, 71 − 2 = 69 exactly) · the slots.rs self-count literal **11 → 10**, which fired on
its own when the outstanding test was deleted. ⛔ **ENGINE SOURCE MOVED**, so this carries a **wasm
rebuild + `WASM-PROVENANCE.json` regenerated in the SAME commit**, with `npm run test:wasm-tier`
**4 of 4 digest-bearing cells** reproducing their FROZEN values. ⚠ The artifact hash DID move
(`53a730ce…` → `e3b2e58e…`), so unlike I7a the digest check is a real measurement here rather than a
tautology — a trajectory digest covers every move and every accept of a whole chain. The ~91-min
backstop is **NOT owed**, and that is a statement about the change surface: two additive enum
variants, two additive trait impls with no production caller, and one added declaration — no float
arithmetic is reachable from any of them.

### ⛔⛔ A SIZING CORRECTION FOR I6/I7, measured while I7b was gating: the channel is TWO channels

The slot vocabulary carries a resident's **`sampled`** group. ✔ MEASURED over all 16 checkpoint
residents: **16 carry `sampled` and 12 ALSO carry `adapt`** — `gtr`, `gy94`, `raser`, `mutsel`,
`branch_omega`, `branch_site_omega`, `mutsel_sites`, `partition`, `cmixture`, `tkfdp`,
`mixdom_term`, `trait_model`. (The four without: `site_omega`, `cat`, `site_nu`, `summed_out`.)

⛔ **So a channel built on slots alone would be a NARROWING for three residents in four**, and in
the worst possible direction: an adaptation state silently reset on resume is a chain whose step
sizes restart — it continues, it produces plausible output, and the only symptom is a different
trajectory. The hand-written mirrors it would replace DO carry adaptation and say so: `IndelSnapshot`
holds `sigma`/`window`, `MixDomResumeState` holds `freq_k`/`freq_s`/`train_window`, and the
resident-split landmark records the rule it measured field-for-field — **`GtrResumeState` is EXACTLY
`GtrSampled ∪ GtrAdapt`**.

★ **The reference has two generic channels, not one, and that is the shape to port.**
`serializeExtra` carries the named SLOTS; per-OPERATOR `serializeState()` carries adaptation into the
snapshot's `moveState`. Two channels, each generic, each keyed on a name the reference already owns
— which is also why TS can resume a plugin it has never heard of.

⇒ **I6/I7 is re-sized: `SLOT_CODECS` + `serialize_extra` (the `sampled` half) AND an operator-state
channel (the `adapt` half), landing with the `Snapshot`/`NativeRunConfig`/`run.rs` flip.** Named here
rather than discovered mid-increment, because the failure mode of under-scoping it is not a compile
error — it is a resume that works.

⚠ **AND THE ADAPT HALF IS NOT MERELY THE RESIDENTS'.** The resident-split landmark already records
that `adapt` is INCOMPLETE by construction: the LIVE adapted step sizes live in
`EngineState::guarded_log_sigma`, a flat per-op-code array (37 references in `state.rs`), and a
resident's `sigma` is only the SEED. An operator-state channel is where that array belongs, which is
a point in its favour — but it means the channel's population is OPERATORS, not residents, and those
two enumerations have never been reconciled.

⚠ **A method note, since it cost a measurement here.** The first run of this count said `trait_model`
carries neither group. ✔ FALSE — my throwaway regex matched `pub struct` only, and `TraitModel` is
`pub(crate)`. That is the IDENTICAL blind spot CLAUDE.md already records for the residents census
(*"`struct_body` matched only `pub struct`, blinding every body-reading test to a `pub(crate)`
resident, which `TraitModel` is"*), walked into again in an ad-hoc script minutes after reading it.
⇒ a scraper written for one measurement needs the same visibility rules as the shipped ones, and the
cheap check is that its totals are not suspiciously round.

### ⛔⛔ I7c — writing the INVERSE is what found that the capture was incomplete

`restore_slots` is the half the plan always named (*"`SampledSlots` grows a `restore_slots` half, the
trait gains the round-trip property a census can assert over every implementor"*). Writing it could
not be done against the declarations as they stood, and that is the increment's main result:

| resident | declared | actually holds | found by |
|---|---|---|---|
| `CatResident` | **1** (`cat.profiles`) | **4** — the reference registers `column.catClass`, `cat.profiles`, `cat.alphaZ` and (under CAT-GTR) `cat.rho`, and `CatResumeState` carries all four | writing the inverse |
| `CMixtureResident` | **3** | **4** — `mix.normalize` is registered by the reference exactly as `gtr.normalize` is | the per-term cross-tier comparison |

⇒ a generic channel built on the old declarations would have written a CAT checkpoint with the
column partition, the DP concentration and the shared exchangeabilities MISSING, and the resume would
have **succeeded**. ★ Nothing in the port could have reported that: the capture was self-consistent,
the trace was unaffected, and the hand-written `CatResumeState` — which has all four — is a separate
piece of code that no census related to the declaration.

### ★★ Why the flat-set vocabulary census could not see either, and what replaces it

The shipped name census compares the two tiers' slot names as ONE flat set, so a resident declaring
three of its term's four slots passes — the fourth is declared by *somebody*. ⇒ the comparison has to
be **PER TERM**, which needs a map from a Rust resident to the reference file(s) registering its
term's `stateSchema`. ⚠ That map is hand-written and therefore the drift class this repo keeps paying
for, so every entry is CHECKED on both sides: a stale Rust type throws, a stale TS path throws, and a
mismatch in either direction fails naming the slot. ✔ **PROVEN TO BITE on the real defect**: reverting
CAT to its one slot fails with `CatResident does not declare ["cat.alphaZ","column.catClass"]` while
the flat-set census stays GREEN — which is the discrimination that justifies having both.

### I7c — SHIPPED: `restore_slots` on all 17, two completed declarations, three new censuses

- **`fn restore_slots(&mut self, &SlotList) -> Result<(), String>` on the trait and all 17
  implementors**, written against shared extractors (`reals` · `scalar` · `ints` · `string_map` ·
  `class_map` · `ancestral_seqs` · `branch_paths` · `chunked` · `verify_config_flag`). ⛔ **Every
  failure is a NAMED error, never a skip** — a missing slot, a wrong kind, or a flattened array that
  is not a whole number of rows is a checkpoint that does not fit this run, and the one thing that
  must never happen is a restore that quietly does nothing.
- **A CONFIGURATION slot is VERIFIED, not adopted.** `gtr.normalize` and `mix.normalize` are in the
  reference's `stateSchema` deliberately (*"so the term reads it as a field rather than capturing it
  in a closure"*), so a checkpoint carries them — and they are not sampler state. Adopting one would
  let a checkpoint silently override the user's command line. ⚠ **Unreachable today**, since the
  fingerprint covers every binding flag and is compared before any restore runs; it is the
  `!(summed_out && resume_rng_hex)` shape — a lib-level backstop for a direct-engine or wasm caller.
- **⛔ The width comes from the RESIDENT, the COUNT from the PAYLOAD** (`chunked`). The width is the
  alphabet, fixed by the run; the class count is GROWABLE (the CAT DP adds classes), so deriving the
  count from the resident would silently TRUNCATE a checkpoint written by a longer chain.
- **Three censuses.** (1) `every_impl_restores_every_slot_it_declares` — a source comparison, so it
  needs no instance, which matters because most residents need an alphabet, a model file and a tree
  to build. (2) `capture_then_restore_reproduces_the_payload` — the real round trip on the four
  cheaply-constructible residents, where the **non-vacuity IS the perturbation**: the payload comes
  from resident A and is restored into a B holding DIFFERENT values, so an inverse that skips a field
  leaves B's own value and the comparison fails naming the slot. (3) the per-term cross-tier census
  above. Plus `a_configuration_slot_is_refused_rather_than_adopted`.

⚠ **STILL NOT THE CHANNEL, and the gap is now one item rather than several.** There is no
`SLOT_CODECS`, no `serialize_extra`, and the `Snapshot` still carries 13 bespoke per-model fields.
What changed is that the two halves of the state vocabulary now exist and are checked against each
other and against the reference — which is what makes the wire flip a transport change rather than a
discovery exercise. ⚠ And the **adapt half is still owed**: 12 of 16 residents carry an `adapt` group
the slot channel does not reach (see the sizing correction above).

**⚠ A METHOD NOTE, because it cost a rebuild.** The first insertion pass computed each impl's offset
from the PRE-mutation source and then inserted into the MUTATED string, so in a file with eleven
impls everything after the first landed in the wrong one — `restore_slots` bodies reading
`self.sampled.z_map` inside `MutSelModel`. The compiler caught all of it (duplicate definitions,
missing items, unknown fields), which is the argument for making the inverse a TRAIT METHOD rather
than a free function: a mis-placed free function compiles.

**GATES (I7c):** tier-1 **372 suites / 3289 tests, zero failures** (+3 over I7b: the per-term census, its
map-coverage sibling, and the `NOT_A_STATE_SLOT` staleness guard).  ⚠ The run BEFORE it, taken while the wasm build was
still going, showed ONE red — `smide-forward-shim`, the documented RSS-delta suite — which passes on
the uncontended re-run; the self-inflicted-load case CLAUDE.md already warns about, observed again.
· the **11 `native-cli-resume*` suites 43/43** — run because this is resume-channel work even
though `restore_slots` has no production caller yet, so the claim that the resume path is untouched
is MEASURED rather than reasoned · cargo **914 / 0 across 32 binaries** (911 → 914: the inverse-coverage census, the
round trip, and the configuration-slot refusal) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
**unmoved** · both clippy seam-gates 0 · typecheck 0 · the unowned-slot literal **69 → 66 → 65**
(CAT's three, then `mix.normalize`; both arithmetics even) · the slots.rs self-count **10 → 11 → 13**,
which FIRED on its own at each step.  ⛔ **ENGINE SOURCE MOVED** ⇒ wasm rebuilt +
`WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` **4 of 4** reproducing their
FROZEN digests — the direct measurement that the increment moved no bit, which matters here because
the declarations it changes still have no production consumer.  ⚠ The ~91-min backstop is not owed:
`restore_slots` has no caller, and the two completed declarations are read only by censuses.

### ★★ What the 65 unowned reference slots ACTUALLY are — the sizing for I7's remainder

✔ MEASURED by differencing `REFERENCE_SLOT_NAMES` against every production `slot_names()` body.
The headline number is not 65 units of work; it is four populations with different dispositions:

| population | n | disposition |
|---|---|---|
| **the dated tree priors** — `bdmm.*` 5 · `seirphydyn.*` 5 · `bdsir.*` 4 · `growth.*` 4 · `phydyn.*` 4 · `bdsky.*` 3 · `epiinf.*` 3 · `bd.*` 2 · `fbd.*` 2 · `mascot.*` 2 · `yule.lambda` | **35** | ⛔ **ALL of them live on `Mode2State`, which declares ONE slot (`coalescent.Ne`)** |
| **`dynfield.*`** | **11** | ⛔ NOT work — the cap>2 dynfield family is omitted from the port by standing owner directive |
| **state that is on NO resident** — `indel.rates`, `indel.multiplier`, `rates.gammaAlpha`, `rates.gammaK`, `mixfrag.mixture`, `nt.kappa`, `time.*`, `tree.branchLengths` | **9** | the port keeps these on `EngineState` / `sub.mix` / the config, so there is no resident to declare them |
| **reference test and toy slots** — `legacy.slot`, `private.shared`, `test.subScale`, `toy.counter`, `ovr.scale`, `family.rateMultiplier`, `column.siteClass`, `cluster.toReassign`, `gtr.exch`, `gtr.freq` | **10** | ⚠ these are in the FROZEN list because the transcription scraped the reference's own fixtures alongside its terms; they are not a port gap |

⇒ **`Mode2State` is the CAT finding at ten times the scale, and it is the next declaration gap.**
It declares `coalescent.Ne` and the hand-written `Mode2ResumeState` carries *"the SIMPLE tree priors'
sampled scalars/vectors"* for eleven prior families. Same shape, same consequence: a generic channel
built on the declaration as it stands would write a dated checkpoint with every tree-prior parameter
missing. ⬜ It is NOT taken here because it is a different kind of work — eleven prior families whose
Rust state lives in one struct against eleven separate reference terms, i.e. the reverse of the
resident↔term correspondence every other row has, and it needs the `TreePriorKind` dispatch rather
than a per-resident impl.

⚠ **AND THE FOURTH ROW IS A DEFECT IN THE FROZEN LIST ITSELF, not in the port.** Ten of the 65 are
the reference's own test fixtures and legacy names. They inflate the unowned count and will never be
adopted, so the literal can never reach a meaningful floor. ⬜ Pruning them is a change to a FROZEN
transcription and so owes its own measurement (which names are fixtures is a judgement, and the
cross-tier census would have to stop scraping them too) — named rather than done silently.

### ⛔⛔ `Mode2State` — 216 FIELDS IN ONE STRUCT, declaring ONE slot

✔ MEASURED, and it is §1b's thesis in its purest available form. The reference has **12 separate
tree-prior terms** in `ts/timetree/tree-prior-registry.ts`, each a descriptor owning its own
`stateSchema`; the port has **one `Mode2State` with 216 fields** — 45 move weights, 15 `sample_*`
flags and 156 others — covering **13** `TreePriorKind` variants (`Coalescent` · `Yule` ·
`GrowthExp` · `GrowthLogistic` · `BirthDeath` · `Fbd` · `Bdsky` · `Bdsir` · `Phydyn` · `Epiinf` ·
`Bdmm` · `Masco` · `Seir`), and it declares **`coalescent.Ne`**.  ✔ The 12-vs-13 is not a
discrepancy: `tree-prior-registry.ts` holds the twelve SELECTABLE priors and the constant
coalescent is the DEFAULT, which the registry does not list and `TreePriorKind` does.

⇒ the 35 undeclared tree-prior slots are not 35 oversights; they are one structure. ⚠ And unlike
every other resident, `Mode2State` is NOT split into `sampled`/`adapt`/`prior`/`cfg` — CLAUDE.md
already records why: *"`Mode2State` is re-scoped: not a 4-way field split but ONE `Term` per tree
prior (12, matching `ts/timetree/tree-prior-registry.ts`), declared in `NOT_YET_SPLIT`."*

★ **TWO increments, and the smaller one is available now.** The DECLARATION can be made faithful
without the split: `slot_names`/`sampled_slots`/`restore_slots` dispatch on `tree_prior_kind` and
emit that prior's slots, which is the `TreePriorKind` match every density in that module already
uses. That closes the resume-channel gap — the generic path would otherwise carry nothing for a
dated chain — and leaves the structural question (12 residents, one per prior) where it belongs,
with the `Term` work in phase 4.

⚠ Stated plainly so the smaller one is not mistaken for the larger: a conditional declaration on a
216-field struct is faithful about the STATE and still wrong about the STRUCTURE. It is worth doing
first because a checkpoint written without it is wrong, and a struct shaped wrongly is merely
expensive.

### ⛔⛔ FOUR PRODUCTION REFERENCE SLOTS WERE IN NEITHER LIST — a blind spot the two halves SHARED

Found while sizing `Mode2State`, and it is the sharpest methodological result of the batch.

✔ MEASURED: `REFERENCE_SLOT_NAMES` (the frozen transcription) and the jest extractor that certifies
it both looked for exactly two idioms — a `*_SLOT… = '…'` constant and a `slotName: '…'` schema
entry. A **SYSTEM-OWNED** slot has neither: it is set by a MOVE with a bare literal
(`extra.set('tree.nodeTimes', …)`) and belongs to no term's `stateSchema`. ⇒ **`tree.nodeTimes`,
`tree.clockRates`, `tree.root` and `rates.invariantFraction` were in NEITHER the frozen list nor the
live extraction**, and the cross-tier census passed.

⛔ **A two-sided set comparison cannot catch a blind spot its two sides share.** That is the one
failure mode of the W2-5 shape, and the only defence is to widen the EXTRACTOR on evidence —
which is what the three-of-four being the DATED TREE'S CORE STATE provided: node ages, per-branch
clock rates and the explicit root, i.e. precisely what `Mode2State` holds and could not have
declared, because the names were not in the vocabulary a declaration is checked against.

★ **The unowned literal goes UP, 65 → 69, and that is correct.** Every other move of that literal
recorded a slot being ADOPTED; this one records the vocabulary getting BIGGER because it had been
under-counted. A census whose population is wrong reports a smaller gap than exists, which is worse
than reporting none.

⚠ **ONE false positive, DECLARED rather than regex'd away.** The new pattern is receiver-agnostic —
it cannot tell `extra.set` from `leafAnnotations.get` — so `sampling.date` (a leaf-annotation
feature key) is listed in `NOT_A_STATE_SLOT` with its reason, and the list goes STALE if the
reference stops using the name. A cleverer regex would have hidden the judgement where the next
reader cannot audit it.

⚠ **The third pattern is scoped to PRODUCTION files and the first two are not**, which is why the
frozen list still carries ten of the reference's own test slots (`toy.counter`, `legacy.slot`,
`test.subScale`, …). ⬜ Pruning those is a change to a FROZEN transcription — which names are
fixtures is a judgement, and the extractor would have to stop scraping them too — so it is named,
not done silently.

### I7d — `Mode2State` declares its state, and the JS object key order that made it possible

**The JS object key order, measured rather than assumed.** A map-valued slot serialises to a JSON
OBJECT, and ECMAScript does not order object keys lexicographically. ✔ MEASURED against V8:

```text
  ['9','10','2','b','a','03','-1','1.5']  ->  ["2","9","10","b","a","03","-1","1.5"]
  ['0','b','00']                          ->  ["0","b","00"]
  ['134217732','2','201326596']           ->  ["2","134217732","201326596"]
  ['18446744073709551615','5','b']        ->  ["5","18446744073709551615","b"]
```

⇒ **canonical non-negative decimals come FIRST, ascending NUMERIC; everything else follows.**
⚠ `"03"`, `"00"`, `"-1"` and `"1.5"` are NOT numeric keys, and there is no practical upper bound —
a 20-digit key still sorts numerically, so the spec's "integer index ≤ 2^53−1" wording does NOT
describe V8 and a `u64` parse is the wrong predicate at the top end. The comparison is on the
DIGITS. `sort_js_object_keys` + `SlotValue::{string_map,real_map}`.

★ **It is a NO-OP for every producer that existed, which is why it could land now.** ✔ The five
`StringMap` slots are keyed by `column_coords_key`, which begins with a literal `K`, so their
numeric bucket is empty and the new order reproduces their `sort()` exactly — asserted, not
assumed, because a future coord-key format starting with a digit would change it silently.

**`Mode2State` declares its state: 1 slot → 38.** The three system-owned `tree.*` slots
(`tree.nodeTimes`, `tree.clockRates` — the FIRST `RealMap` producers, and `Node`/`BranchKey`-keyed,
i.e. exactly the case a lexicographic sort gets wrong — plus `tree.root`) and the 35 tree-prior
slots, dispatched on `tree_prior_kind` across all 13 variants with the reference's own conditionals
(FBD's sampled ancestors only at `r < 1`; BDMM/SEIR migration only with an off-diagonal; BDSIR,
PhyDyn and SEIR's population only under `sampleN`; BDMM's origin frequencies only when sampled).

★ **The unowned literal moves 69 → 31 — `69 − 38 = 31` EXACTLY**, and the even arithmetic is the
check that no name was invented; the sibling census confirms each is one the reference declares.
⚠ Of the 31 remaining, **11 are the `dynfield.*` family omitted by standing owner directive** and
ten are the reference's own test and legacy slots, so the genuinely-owed residue is about ten.

★ **EXHAUSTIVENESS IS THE COMPILER'S JOB, not a census's.** All three methods match on
`tree_prior_kind` with no wildcard, so a 14th variant is a COMPILE ERROR in each — stronger than any
test, and the reason the match is written out rather than defaulted. ⚠ What the compiler cannot
catch is an arm that compiles while declaring NOTHING (`=> &[]`), whose parameters would then be
absent from every checkpoint; the sibling census cannot see it either, because the three
unconditional `tree.*` slots satisfy "the body names some slot" on their own. ⇒
`every_tree_prior_kind_declares_at_least_one_slot`, ✔ proven to bite naming the variant.

**⛔⛔ AND A THIRD DECLARATION IDIOM IN THE REFERENCE, found the same way the second was.** The
per-term census failed reporting the three `tree.*` slots as Rust INVENTIONS. ✔ They are declared —
in `TREE_STATE_SLOT_SPECS` (`ts/tree-state.ts`) as object KEYS with a `kind`, described there as
*"reserved names; system-managed by the runner, not claimed by terms"* — an idiom neither
`slotName:` nor `*_SLOT =` matches. ⇒ the extractor is widened a second time, on evidence again.

⚠ **ONE exclusion, declared and self-disposing:** `Mode2State` does not declare
`tree.branchLengths`, and should not — `TREE_STATE_SLOT_SPECS` says it is *"Mode-1 … mutually
exclusive with the Mode-2 `tree.nodeTimes` + `tree.clockRates` slots"*. The row goes STALE if the
reference stops declaring it.

⚠ **STILL WRONG ABOUT THE STRUCTURE, and deliberately.** A conditional declaration on a 216-field
struct is faithful about the STATE; the right shape is one resident per tree prior, matching the
reference's twelve. That is phase-4 work and is not pretended otherwise here: a checkpoint written
without this declaration is WRONG, whereas a struct shaped wrongly is merely expensive.

⚠ **AND IT RETIRED A NOTE THAT SAID SO.** `Mode2State`'s `SampledSlots` impl already carried a
paragraph calling the one-slot declaration *"A DELIBERATELY PARTIAL declaration"* whose proper form
*"means naming each prior's TypeScript slots, which is its own increment."* That increment is this
one, so the note is deleted with it rather than left to read as an open item — the self-disposing
discipline applied to a comment that was never wired to a test. ⬜ One genuinely open question is
split out of it: whether `tree.ne` should be TRACED at all under a non-coalescent prior, where
`self.ne` is whatever it was initialised to and the column is a constant. Changing that moves a
user-visible trace vocabulary and re-baselines every trace-comparing gate, so it is named, not
taken as a rider on a declaration change.

---

## 8. A branch-length-dependent realignment proposal (owner request, 2026-12-18)

Owner: *"add a simple branch-length-dependent proposal scheme for realignment… the probability of
proposing a particular branch should be proportional to `exp(-mu*t)`."*

**What was there.** ✔ MEASURED on both tiers: realignment-target selection is **uniform**.
`align_branch_prefix` draws one `rng()` and indexes the canonical-sorted branch list;
`sample_subtree` picks its seed branch the same way and grows with a CONSTANT expansion probability.
The reference does the same and says so — *"Sample a random branch uniformly from the tree"*
(`ts/mcmc.ts SampleSubtree`). ⇒ a shared property, not a port gap: branch length entered nowhere.

**⛔⛔ WHY A WEIGHT NEEDS NO HASTINGS TERM, which is what makes this cheap and safe.** A non-uniform
selection density normally enters the acceptance ratio: the forward picks `b` with `q(b|H)`, the
reverse with `q(b|H')`, and the move owes `log q(b|H') − log q(b|H)`. ✔ MEASURED: **no realign move
assigns `history.branch_length`** — `align/moves.rs` reads it only for the length cap, and `grep`
finds no write anywhere under `align/`. The weight is a function of branch lengths ALONE, so
`q(b|H') == q(b|H)` EXACTLY and the term cancels to the bit. This is the support-restriction
lemma's sibling: an arbitrary weighting over a quantity the move leaves invariant changes MIXING,
never the stationary law.

⚠ **THE PROPERTY IS NARROW AND IS ASSERTED, not commented.** A weight reading anything a realign
DOES change — the alignment, a column count, a sequence length — would need the Hastings term and
the cancellation would silently stop applying.
`the_weights_are_invariant_under_everything_a_realign_changes` mutates `seq_len` and clears
`pairwise` and requires the weights unmoved, then moves a branch length and requires them to change
(so it is not vacuous).

**⚠ THE REQUESTED FORM POINTS THE OPPOSITE WAY TO THE QUESTION THAT PROMPTED IT, and both are
shipped.** `exp(−μt)` DECREASES with branch length — it realigns SHORT branches more often, because
`exp(−μt)` is the TKF92 per-residue survival probability, so it up-weights the branches whose
alignment is most nearly determined. The quantity that RISES with alignment uncertainty is
`1 − exp(−μt)`, the per-residue deletion probability. ⇒ `BranchPick::SurvivalWeighted` is the form
asked for by name and `BranchPick::IndelOpportunity` is its complement; a test asserts they order
the branches OPPOSITELY, so the two cannot be confused later.

⚠ `1 − exp(−μt)` is computed as `−expm1(−μt)`: ✔ the naive form cancels to EXACTLY 0.0 at
`μt = 1e-18`, which would give every short branch weight zero and could make the whole vector sum
to zero on a short-branch tree. A degenerate vector falls back to uniform rather than panicking.

**⛔ DEFAULT OFF, AND THAT IS THE HOUSE RULE RATHER THAN caution.** A move-proposal change is judged
on **ESS/sec or RFdist/sec, never moves/sec** — F2.10's minimal envelope looked like a 1.14× win on
ms/iter and was a **3× RFdist/sec LOSS**. That measurement has not been taken here, so `uniform`
stays the default. ✔ It is byte-neutral AGAINST THE PRE-CHANGE BINARY, not merely against itself:
**6 of 6 configs** (base · `--gtr` · `--gamma 4` · `--sample-indel` · `--sample-cat` ·
`--time-tree`) byte-identical on `-o` AND the full `--trace --thinning 1`, all non-vacuous (34–52
distinct logL). One rng draw in both modes, deliberately — a weighted pick consuming a different
number of draws would re-phase the chain, which is a different chain rather than a different
proposal.

⬜ **THE MEASUREMENT THAT WOULD SETTLE THE DEFAULT, named and NOT taken:** RFdist/sec and
alignment-ESS/sec for `uniform` vs `opportunity` vs `survival` on a protein fixture, CPU-isolated
([[timed-ab-needs-cpu-isolation]]). Until it exists, neither non-uniform mode has evidence and the
flag is a lever, not a recommendation.

**Surface:** `BranchPick` + `branch_pick_weights` + `pick_weighted_index`
(`engine/align/kernels.rs`), one `MoveCtx`/`EngineState` field, `NativeRunConfig.realign_branch_pick`,
and `--realign-branch-pick uniform|survival|opportunity`. ⛔ An unknown spelling is refused BY NAME
(clap `value_parser` plus a `from_wire` hard error), never a silent fall-back to uniform — the
no-op class `--gpu` already shipped once.

### ⛔ A SHARPER SIZING FOR THE CHANNEL: the reference has THREE, not two

✔ MEASURED in `ts/mcmc-runner.ts`'s snapshot builder, correcting the "two generic channels" note
above:

| channel | shape | keyed by |
|---|---|---|
| `extra` | `{slotName: {kind, value}}`, slot names SORTED | **slot name** |
| `moveState` | `{opKey: <opaque blob>}` from each operator's own `serializeState()` | **`${termName}.${op.name}`** |
| `adaptWindow` | `{opKey: {accepted, proposed}}` | the same operator key |

⇒ the adaptation half is itself two channels — an operator-owned opaque blob and a separate
acceptance window — and both are keyed on an **OPERATOR NAME**, a vocabulary the port does not
currently have. ✔ Rust identifies operators by a `u8` move CODE (`adapt_move_class(code)`), with the
TS-matching names appearing only in the trace writer's column strings.

★ **So the channel's real prerequisite is an operator-name vocabulary, exactly as phase 2 was the
slot-name vocabulary for the state half.** That is the same forced ordering the audit already found
once: a generic channel keyed on names freezes whatever vocabulary exists into every file on disk,
so the names must be canonical FIRST. ⚠ It also means the adaptation channel is nearer to phase 4
(the `Term`/operator abstraction) than to phase 3 — an operator-keyed channel and an operator trait
want the same enumeration.

⬜ **Consequence for sequencing, stated rather than discovered later:** the SLOT half of the channel
(`serialize_extra`/`deserialize_extra` + the `Snapshot` flip for the 13 per-model fields) is
self-contained and can land now. The ADAPTATION half needs the operator-name vocabulary and should
be taken WITH phase 4 rather than bolted onto phase 3 — which means the `Snapshot` keeps a
hand-written adaptation carry in the interim, and that must be said in the commit rather than left
to look like an oversight.

### ★★ I6 — THE CHANNEL EXISTS AND HAS A PRODUCTION CONSUMER

`serialize_extra` / `deserialize_extra` in the reference's own wire shape —
`{slotName: {kind, value}}`, slot names SORTED — plus a generic capture/restore on `EngineState`
driven by `declare_checkpoint_residents!`, and the `Snapshot`'s first bespoke per-model field
RETIRED onto it.

⛔ **THE SEQUENCING SELF-CHECK IS SATISFIED, NOT WAIVED.** It said *"I6 shipped on its own would be
a third declaration with no consumer"*. The consumer is `--sample-cat`'s resume: CAT's run-state no
longer has a `Snapshot` field, and its four slots travel by their REFERENCE names. ✔ PROVEN
LOAD-BEARING: disabling `restore_sampled_slots` turns both CAT byte-identity cells RED while the
fingerprint cell correctly stays green.

**✔ CROSS-TIER, against a fixture generated from the LIVE reference.** `serializeExtra` was run on a
map built deliberately OUT of sorted order with its inner maps out of key order — a fixture built in
sorted order cannot tell a SORTING serialiser from one that preserves insertion order. The port
matches its slot-name order and EVERY map's key order:

```text
  slot names        alpha.ints · ancestral.sequences · beta.realmap · indel.ordering · mid.strmap · zeta.scalar
  beta.realmap      {"2":…,"9":…,"10":…}          ← NUMERIC; a lexicographic sort gives 10,2,9
  mid.strmap        {"a":…,"b":…,"c":…}           ← lexicographic, so the rule is not "always numeric"
  indel.ordering    {"2":…,"134217732":…}         ← packed BranchKeys, same rule
```

⚠ **CONTENT AND ORDER, NOT BYTES, and the difference is measured.** ✔ JS writes `1` where
`serde_json` writes `1.0`; both agree on `-1.5`, `0.1` and `1e-300`. The test ASSERTS the
difference, so a gate cannot silently start claiming a byte-identity it does not have.

**⛔ NOT PURE TRANSPORT, exactly as §3 predicted.** The values go back generically; the *post*-restore
— rebuilding derived `q`/`pi`, re-scoring `cur_ll` through the owner's factor — stays per-resident,
because that is per-resident arithmetic rather than serialisation.

**★ `SNAPSHOT_VERSION` 1 → 2, and the field earned its keep without an edit.** A v1 file carries
`"cat": {...}` and no `extra`, so this build would find nothing and a `--sample-cat` resume would
silently RESET the partition, the profiles and α. That is precisely the bump the constant documents
(*"a new field whose ABSENCE can no longer be treated as 'that feature was off'"*). ✔ And
`a_pre_versioning_checkpoint_still_resumes` **INVERTED BY ITSELF**: it was written to branch on
`snapshot_version() != 1` and now asserts the refusal wording instead — the self-disposing shape
working on its first real bump, with the test re-read rather than edited.

**⚠ WHAT IS NOT DONE, named rather than implied.** Twelve of the thirteen bespoke fields remain.
`indel` and `sub_mix` CANNOT move — their state lives on `EngineState`/`sub.mix`, so no resident
owns those slots (they are two of the fourteen genuinely-unowned names). The other ten can move
their SAMPLED half but carry adaptation too, and the adaptation channel needs the operator-name
vocabulary. ⇒ the next slice is mechanical for the pure-sampled residents and blocked for the rest.

**★ A gate was RE-POINTED and came out STRONGER, which is the only acceptable form of that move.**
`native-cli-resume-cat`'s non-vacuity probe read `snap.cat.profiles`. Its PRIMARY assertion —
straight-200 == 80 + resume-120, byte-for-byte — is UNCHANGED; only the probe reads the format, and
it now also pins that the channel carries CAT under the reference's own slot names with the right
kinds, which the bespoke field could not express.

**⚠⚠ THE BUMP TESTED THE VERSION-TEST MODULE, AND ONE OF FOUR FAILED THE TEST.**
`SNAPSHOT_VERSION` 1 → 2 is the first real exercise of the W6.D-3 machinery, so it is worth
recording which of its tests survived contact. **Three did, untouched**:
`a_pre_versioning_checkpoint_still_resumes` branches on `snapshot_version() != 1` and inverted to
assert the *"predates format versioning"* refusal; the two dormant `SNAPSHOT_VERSION > 1` branches
inside `a_mismatched_version_is_refused_by_name_saying_the_format_changed` went live and are green.
**The fourth, `an_unversioned_checkpoint_is_format_1_and_is_accepted`, went RED**, because it
hardcoded `assert_eq!(SNAPSHOT_VERSION, 1, "if this bumps, the assertion below is the point of the
row")`.

★ That tripwire did its job — it named its own remedy in its own failure message, which is far
better than a silent inversion. But the comparison with its three siblings is the lesson: a test
that must be **hand-edited at a bump** is a test somebody edits on the one day the format is in
flux and the pressure is to make it green. ⇒ rewritten into the bump-proof shape the siblings
already had — the MAPPING (`normalise(0) == 1`, permanent, no constant mentioned) asserted
separately from the ACCEPTANCE, which is now DERIVED over a raw-version sweep:
`snapshot_format_error(raw, …).is_none() ⟺ normalise(raw) == SNAPSHOT_VERSION`. The I6-specific
consequence (a format-1 file has no `extra` channel, so a `--sample-cat` resume would reset the
partition) is kept as a named assertion rather than left to be inferred from the loop.

**⚠ AND TWO DOC COMMENTS EXPIRED AT THE BUMP, both carrying the same reason.**
`normalise_snapshot_version` and the integration test each said a pre-versioning file's CONTENT
*"is exactly today's format, because adding the field is the only change and it is additive"*.
✔ True at v1 and **FALSE at v2**: a v1 file's content is `cat`, which this build cannot read.
★ The repair is the distinction the two had conflated *because at v1 it was invisible*:
`normalise_snapshot_version` answers **"what format IS this file?"** and `format_error_against`
answers **"can this build read that format?"**. The grandfathering itself is unchanged and is
precisely what lets the refusal say *"predates format versioning"* instead of blaming a corrupt
file — i.e. the back-compat path survives its own obsolescence by changing role, from acceptance
to diagnosis.

### ★ THE NEXT SLICE, MEASURED — and it is one field, not ten

The I6 landmark first said *"two of the thirteen cannot move, the other ten can move their SAMPLED
half"*. ✔ Classified properly (scrape each resident struct for a `sampled` / `adapt` group):
**16 of 16 checkpoint residents carry `sampled`, 12 carry `adapt`, 4 are PURE-SAMPLED** —
`site_omega`, `cat`, `site_nu`, `summed_out`.

| bespoke `Snapshot` field | resident | disposition |
|---|---|---|
| `cat` | `CatResident` | ✔ **RETIRED** onto the channel (I6) |
| `gy94`, `raser`, `mutsel`, `site_omega`, `branch_omega`, `branch_site_omega`, `mutsel_sites` | 7 residents | **movable with NO behaviour change** — ✔ MEASURED at the wire: each `final_*` reads ONLY `.sampled.*` |
| `gtr`, `mixdom` | `GtrResumeState`, `MixDomResumeState` | carry REAL K/S block-Gibbs adaptation (`freq_k/freq_s/freq_n_adapt/exch_k/train_window`) ⇒ blocked on the adaptation channel |
| `indel`, `sub_mix` | *(none)* | ⛔ **cannot move** — no resident owns those slots |
| `mode2` | `Mode2State` | ⛔ not in `declare_checkpoint_residents!` (no `sampled` group) — but I7d gave it **38** slot declarations, so adding it is an OPTION, not a blocker |

**⛔⛔ THAT SEVEN-VS-TWO SPLIT OVERTURNED THIS SECTION'S OWN FIRST ANSWER, which said
`site_omega` was the ONE field movable today.** That came from reading each RESIDENT's struct for
an `adapt` group and concluding the eight that have one are blocked. ✔ Re-measured at the WIRE —
what `run.rs` actually assembles — seven of them never touch `.adapt.*`
(`final_gy94` is `(sampled.omega, sampled.kappa)`; `final_branch_omega` is `sampled.grid_omegas`;
and so on), so their bespoke fields ALREADY drop the adapt group and moving them loses nothing
that is not lost today. ★ **The class, hit twice in one session: inferring from a NEIGHBOURING
structure instead of measuring the thing itself.** (The first was a throwaway scraper matching
`pub struct` and missing `pub(crate)`.)

**⛔⛔ The `adapt` groups are NOT one thing, so "blocked on the adaptation channel" must be
re-measured per resident rather than inherited.** `Gy94Adapt`/`RaserAdapt`/`MutSelAdapt` hold an
**initial σ that SEEDS `guarded_log_sigma`** — re-derived from argv on every run, and the
fingerprint already pins argv identical — whereas `GtrAdapt` holds the K/S block-Gibbs state,
which genuinely drifts. ⚠ And what actually drifts for every scalar slide, the live
`EngineState::guarded_log_sigma`, is captured by **NO bespoke field**: ✔ MEASURED, `grep
guarded_log_sigma rust/src/bin/evolmoves/snapshot.rs` returns **0** — although the engine DOES
already emit it, as `MoveChainOut.final_guarded_log_sigma`. A resume today therefore already resets
the live step sizes: PRE-EXISTING, not introduced by the channel, and **already a documented census
row** (`ts/unit-census.ts:2561` — *"it is EMITTED but NOT RESTORED: there is no
`resume_guarded_log_sigma` in `NativeRunConfig` and no field for it in `Snapshot` … the exact
property this suite pins is UNGUARDED on the Rust side for all ~25 guarded slide axes"*), which this
measurement reproduced independently rather than discovered. ⇒ the adaptation channel's real subject
is `guarded_log_sigma`, not the per-resident seed, and its READOUT half already exists.

**★ One refusal is liftable now and one is not, for a reason that is not effort.** Of the five
`SNAPSHOT_REFUSED` owners, **`site-nu` is pure-sampled and the generic path already covers its
resident**, so transport is the whole job — ✔ independently confirmed by the wire: `final_site_nu`
ALREADY exists (`run.rs`, reading `sn.sampled.{z_map, weights}`) and there is simply no `site_nu`
field in `Snapshot` for it to land in, which is the refusal's own stated reason. ⛔ `summed-out` is pure-sampled too and is NOT liftable
by transport: its row names an independent blocker — the ancestral overlay is DRAWN AT CONSTRUCTION
with no skip-on-resume guard. `partition`/`cmixture`/`tkfdp` carry `adapt`.

⚠ **A refusal must not be traded for a sampled-only resume wherever adaptation genuinely drifts.**
A refusal is safe; a chain that resumes with its adaptation silently reset continues and looks
plausible, which is the worse direction.


### ⛔⛔ A doc comment moves the wasm artifact — the artifact-tier rule, corrected by measurement

While gating I6 I reasoned that doc-only edits to engine source owe no wasm rebuild, since comments
cannot reach codegen. ✔ **FALSE.** One doc comment added to `slots.rs` moved
`rust/pkg/evolmoves_bg.wasm` from `063e39f3…` to `a2a83525…`; a **no-change rebuild reproduces
`a2a83525…` exactly**, so the build is deterministic and the comment is the cause.

★ The mechanism is Rust's strict version hash: `#[doc]` attributes are part of crate metadata, so a
doc edit perturbs the SVH, which perturbs mangled symbol names, which perturbs the wasm **name
section**. No instruction changes.

⇒ **`WASM-PROVENANCE.json` answers *"was this artifact built from this source?"*, not *"does this
artifact behave differently?"***. The second question belongs to the FROZEN trajectory digests, and
✔ all four reproduce unchanged (`mcmc/base-dna 3596ac42a66ac461`, `gtr`, `gamma4`, `gy94-codon`;
0 failures). So the bytes moved and no bit of the chain did — which is the distinction the two gates
exist to separate, and it only becomes visible when something moves one without the other.

⚠ Practical consequence for every future increment: **any** edit under `rust/src/engine/`, comments
included, owes `npm run build:wasm` + `write-provenance.mjs` in the same commit, or the next
`test:wasm-tier` exits 2 at the staleness gate.

### ★★ I6b — the seven retirements: twelve bespoke fields became five

`gy94` · `raser` · `mutsel` · `site_omega` · `branch_omega` · `branch_site_omega` · `mutsel_sites`
now travel in `extra`, with their `resume_*` wire fields, restore blocks and plumbing deleted.
`gtr` and `mixdom` keep theirs (real K/S adaptation); `indel`/`sub_mix` cannot move (no resident
owns those slots); `mode2` remains an option rather than a blocker.

**⛔⛔ The headline is a scope discovery the compiler made, not the code.** The `resume_*` wire has
**two** consumers: the checkpoint AND the MC³ per-rung carry in `bin/evolmoves/replica.rs`. I had
measured only the first, so "delete the field" did not compile. ⇒ the fix is the same retirement
applied to the second consumer — `RungCarry` carries `extra` — not an exemption for three fields.
⚠ Carrying every resident there is not a widening: an owner absent from
`carried_across_replica_blocks` is refused for `--replica` upstream, so it can never be resident in
a rung. ★ *A wire is not owned by the first writer you happen to read.*

**⚠ No format bump, and the reason is structural.** `capture_sampled_slots()` walks EVERY
checkpoint resident, so a format-2 file already carried all of them in `extra`, redundantly with
the bespoke fields. Each retirement is a deletion of REDUNDANCY, not a migration; readers of either
vintage find what they need. Bumping would have refused v2 files for no gain.

**⚠ Two defects of my own, both the stale/orphaned-doc class.** Retiring `resume_cat` in the
previous commit deleted the field but not its `///` block, which then attached to `resume_extra` —
documenting the generic channel as CAT's. My deletion pass here repeated it louder, walking up over
`///` but not `#[serde(default)]` and leaving seven orphaned attributes. The region is now
rewritten whole rather than patched.

**✔ Checked before editing, so no state could be lost:** every one of the seven residents'
`slot_names()` covers exactly the fields its bespoke tuple carried, and every one already has a
straight==resume byte-identity gate — the retirement is gated by construction.

**GATES:** cargo 926/0 · both clippy seam-gates 0 · `golden verify` `KNOWN DEFECT=3 OK=41` unmoved
· resume + replica 13 suites / 60 tests · wasm rebuilt + provenance regenerated, `test:wasm-tier`
4 of 4 against frozen digests. W2-1's `SERIALISED_FIELD_COUNT` fired on its own (111 → 104) and was
bumped deliberately.

### ⛔ CORRECTION: `indel` and `sub_mix` are NOT unmovable — the reference HAS slots for both

The I6/I6b records say these two "cannot move, because no resident owns those slots". The second
clause is true and the first does not follow from it. ✔ MEASURED against the frozen
`REFERENCE_SLOT_NAMES`: the reference registers **`indel.rates`** and
**`rates.gammaAlpha` / `rates.gammaK` / `rates.invariantFraction`**. So the slots exist in the
vocabulary; what is missing is a Rust **owner** for them, because λ/μ/r live directly on
`EngineState` and the mixture on `sub.mix` rather than in a resident.

⇒ the next increment is to give them one, which closes two more of the five remaining bespoke
fields and takes four names off the unowned-slot literal — including `rates.invariantFraction`,
one of the four SYSTEM-OWNED slots I7c found in neither list (the other three, `tree.*`, I7d gave
to `Mode2State`).

⚠ The design question is WHERE the impl goes, and it is not free: `declare_checkpoint_residents!`
expects `self.$field.as_ref()` on an `Option` field, which neither `sub.mix` (a plain `MixtureCfg`)
nor the loose `lambda`/`mu`/`r` scalars satisfy. Either the macro grows a non-Option form or the
state moves into a resident — and the second is the shape the reference has, so it is the one to
prefer under the no-sunk-costs rule rather than the one that is least work.

⇒ after that, only **`gtr`** and **`mixdom`** (real K/S adaptation) and **`mode2`** (absent from
the checkpoint declaration) remain, and all three are phase-4-adjacent rather than phase-3 work.

### ★★ I6c — the first resume REFUSAL the channel lifted: `site-nu`

`--sample-raser-persite` could not be checkpointed. Its `SNAPSHOT_REFUSED` row read: *"the per-site
RASER ν-class z-map and weights have no `resume_*` field and no restore block; the generic
checkpoint path covers the resident but is not yet routed here."*

★ **Once the channel existed, routing WAS the whole job — and the lift is two lines.** The resident
is pure-sampled (no `adapt` group), already sat in `declare_checkpoint_residents!`, and already had
`restore_slots` from I7c. So lifting a refusal that had stood since the checkpoint was written came
down to flipping `OwnerCaps::captured_in_snapshot` and deleting the declaration row — **no new
transport at all**. That is the channel paying off in the direction that matters: a capability
restored, not a field tidied.

✔ **MEASURED:** straight-120 == 50+resume-70 **byte-for-byte**, non-vacuous (the half-run differs),
and the checkpoint carries exactly `site.nuClass` (StringMap) + `siteNu.weights` (RealArray) in
`extra`, version 2 — i.e. the state travels under the REFERENCE's own slot names, in a channel
site-ν never had a bespoke field in.

✔ **PROVEN LOAD-BEARING by perturbation**: against the pre-lift binary the new cell FAILS; against
the lifted one the suite is 6/6.

⚠ **AND THE FIRST PROBE WAS INVALID in the way this estate keeps recording.** I ran it against the
percolumn suite's own ECM fixture — but `--sample-raser-persite` is not a codon substitution
factor, so the codon model is refused outright, **both legs exited 1**, and my harness printed
`STRAIGHT == RESUME: NO` plus `non-vacuity: ok` from two failed runs. ⇒ the re-probe refuses to
report a verdict unless every leg exits 0, and site-ν gets its own DNA fixture in a nested
`describe` rather than a row in the codon table. *An invalid probe does not announce itself; in a
sweep it reads as the answer.*

⛔ **The other four refusals do NOT follow**, and the reasons differ: `partition`/`cmixture`/`tkfdp`
carry an `adapt` group, so a sampled-only resume would silently reset their adaptation — strictly
worse than refusing, because a chain that resumes with adaptation reset continues and looks
plausible. `summed-out` is pure-sampled but its row names an INDEPENDENT blocker: the ancestral
overlay is drawn at construction with no skip-on-resume guard, so transport alone is not enough.

---

## 9. Phase 4 — the prior fold (option (a)), shipped as I8a

Owner decision (2026-12-18): ***"I want A. Run the measurement first anyway, though."***

### ★★ The measurement, taken first — and it found THREE orders, not two

The plan said the engine has "three folds" and asked whether a flat registry fold would be
bit-identical to today's `log_prior_full`. ✔ Instrumenting the two live paths against each other,
on `--sample-mixfrag <F=4> --sample-raser --sample-indel`:

```text
  arm path   (param_prior_const)   E + (O + Mfrag) + Mdom
  readout    (log_prior_full)      ((E + O) + Mdom) + Mfrag
  DIFFS = 9 of 200 iterations, worst |Δ| 1.776e-15
  controls: engine_prior = 0 ⇒ 0 diffs;  sub_owner = 0 ⇒ 0 diffs   (the probe has power)
```

⛔ So `log_prior_full`'s own doc — *"Matches the accept arms' `param_prior_const` +
`full_prior_from_param` EXACTLY"* — was **false**, and the per-iteration `logPriors[]` a run reports
were not the priors its accepts were taken against.

⚠ The first probe was **VACUOUS** and said so only because a positive control was added: at the
default `F = 2` mixture `log Γ(2) = 0` and `weight_conc` is hard-coded 1.0, so `mixfrag_log_prior` is
structurally ~1.78e-15 and the two orders agree to the bit. The divergence needed an `F = 4` mixture
AND a co-active substitution owner AND a co-active indel prior — all three, or the probe reports 0
diffs on a defect that is present.

### ⛔⛔ And the reference's registration order matches NEITHER

`ts/run-analysis.ts` pushes its prior terms in this order (read live, not from memory — my first
reading with a hand-written `grep` **missed `tipDatePrior` entirely**, which is why the cross-tier
census below scrapes it instead):

```text
  650 gtrBlockGibbs      714 mixfrag            802 codonSiteOmega   1036 mixdomTrain   1220 exponentialBranchLength
  656 gammaIidRate…      739 mixfragSampling    840 mutSel           1039 mixdom        1233 tabulatedLikelihood
  661 invariableSites    767 cMixtureBlockGibbs 877 mutSelSites      1088 columnCRPCap2 1246 traitCTMC
  685 indelRates         784 goldmanYangKaKs    902 partitionRate    1174 columnDynfield 1398+ [Mode-2 block]
  696 electricMonk                              930 raser            1195 catPoisson
                                                945 raserPerSite
                                                970 branchOmega
                                                995 branchSiteOmega
```

⇒ **`mixfragSampling` (739) is registered BEFORE every substitution owner**, and **GY94 (784) is one
of those owners** — where the engine folded it inside `engine_prior`, i.e. ahead of mixfrag. Both
Rust paths put mixfrag after the owner. So the two orders are not "one right, one wrong": **both were
wrong, in two different ways.**

### ⛔⛔ The real count was EIGHT spellings, and FIVE of them disagreed

Auditing every site that assembles a prior, rather than only the two the plan named:

| # | site | shape | what it omits |
|---|---|---|---|
| 1 | `log_prior_full` | `((E+O)+Mdom)+Mfrag` + bl + T | — |
| 2 | `param_prior_const` + `full_prior_from_param` ×170 | `E+(O+Mfrag)+Mdom` + bl + T | — |
| 3 | `apply_score_accept` | `E+O` + bl + T | **mixfrag, mixdom** |
| 4 | `apply_score_accept_mixdom` | `E+Mdom` + bl | **trait** |
| 5 | `apply_score_accept_summed_out` | `E` + bl | — (owner ≡ 0 there) |
| 6 | `realign_prior_delta` | `E(bl folded IN)+T` | **owner, mixfrag, mixdom**, and bl in the wrong position |
| 7 | the reattach WEIGHT, ×16 | `E(bl folded IN)+(T+O)` | **mixfrag, mixdom** |
| 8 | `current_log_target` | `cur_ll + E(bl IN) + Mdom` | a documented SUBSET, different purpose |

★ Every omission is the **Class-E** pattern this file has now recorded five times: the term is
constant across the move, so it cancels ANALYTICALLY — and not in f64, because a shared addend
changes the fold SEED. `apply_score_accept`'s own comment states that argument for `owner_prior`,
four lines above the line that drops mixfrag.

### What shipped

**`PriorTerms`** (`engine/target.rs`) — one f64 slot per registered prior term, in the reference's
`pushTerm` order, with the full line table in its doc; plus `with_*` single-slot swaps. **The fold is
`PriorTerms::fold_to_bl()` continued by `full_prior_from_param`, and those two expressions are the
only places the order is written.** `param_prior_const: f64` on `MoveCtx` becomes
`prior_terms: PriorTerms`; a param arm now writes `prior_terms.with_gtr(<proposed>)` instead of
re-spelling `engine_prior(…proposed…) + owner_prior`.

⇒ spellings 1-6 collapse onto one. **Spelling 7 does not**, and that is stated rather than implied —
see below.

★ Two slots moved to their registered positions as a result, and both are **deliberate, reachable
behaviour changes**: `mixfragSampling` now folds BEFORE the substitution owner, and GY94 folds AFTER
it rather than inside `engine_prior`. MixFrag owns the INDEL factor, so it composes with every
substitution owner — `--sample-mixfrag --sample-cat`, `--sample-mixfrag --sample-gy-omega` and the
measured `--sample-mixfrag --sample-raser --sample-indel` are ordinary configurations, not exotica.

### Gates (each proven to BITE)

- **`the_prior_registry_folds_left_in_the_reference_registration_order`** — the fold is compared to
  an independently written-out left-fold, bit-for-bit, on a slot vector **found by search** so that
  every observable adjacent transposition moves the result. ✔ Re-introducing the pre-phase-4
  position (mixfrag after the owner) fails it, reporting `3282.1270281584293 vs …275` — the same
  1.8e-15 magnitude as the live measurement. ⚠ Slots 0/1 are DECLARED inert with a proof, not with a
  hedge: `(0+a)+b` vs `(0+b)+a` are equal because IEEE addition is commutative, so no fixture can
  pin that boundary and the reference's choice there carries no information.
- **`the_prior_fold_is_written_in_exactly_two_declared_places`** — a production-only source census
  over every site that reaches `log_bl_prior`, the term a hand-spelled fold cannot avoid naming.
  ✔ Planting a ninth spelling inside `realign_prior_delta` fails it **by name**.
- **`ts/__tests__/prior-term-registration-order.test.ts`** — the CROSS-TIER half, and the one that
  **dies with the reference**: it scrapes the live `pushTerm` sequence and the live `fold_to_bl`
  expression and compares them, with every TS term explicitly dispositioned (both directions, so a
  new term and a stale mapping each fail). ✔ It caught a real ordering detail on its first run —
  `cMixtureBlockGibbs` (767) precedes `goldmanYangKaKs` (784), so the owner slot sits before the GY94
  slot, not after — and it bites on the mixfrag position.

### ✔ Byte-neutrality, and the honest statement of what was measured

**39 of 39 configurations byte-identical** to the pre-change binary on `-o` AND the full
`--trace --thinning 1`: base · gtr · +Γ4 · +I · gtr+Γ4+I · sample-indel · bl-prior · bl-prior+indel ·
cat · raser · raser+indel · mixdom · sample-mixdom · summed-out · electric-monk · time-tree · +yule ·
cmixture · tkfdp · gy94 · site-omega · mutsel · partition · mixfrag fixed · mixfrag sampled ·
mixfrag×raser · mixfrag×cat · mixfrag×gy94 · **and five `F = 4` mixfrag configs** (×raser+indel,
×cat, ×gy94, ×gtr, alone) · and six indel-owner × substitution-owner compositions the accept arms
used to omit a slot for (summed-out×gtr, summed-out×bl-prior, electric-monk×gtr, electric-monk×Γ4,
electric-monk×cat, gtr×bl-prior×indel). All non-vacuous (4-197 distinct logL).

⚠ **That is TRAJECTORY neutrality, not prior-value neutrality, and the difference matters here.**
✔ MEASURED: the native trace has **no prior column** — `log_priors` is computed per iteration in
`engine/run.rs` and never written by the CLI — so a prior-only ~1.8e-15 shift is invisible to this
A/B unless it flips an accept, which it does not at these chain lengths. The quantity that actually
moved is pinned by the cargo order gate instead, which asserts the fold bit-for-bit.

✔ **The A/B harness's POWER is a measured control, not an assumption:** the same comparison run with
one changed seed reports a difference (6 trace rows), so a SAME verdict is a reading rather than a
silent failure to compare.

⚠ **And one more invalid probe, caught before it was written up.** Reading `--dump-engine-config`'s
output I found `mixfrag: null` and nearly recorded a dump defect; the dump nests the engine config
under a `"config"` key and I had read the TOP level. ✔ Re-read correctly it carries the full `F = 4`
mixture — and `weight_conc: 1.0`, which is what makes `log Γ(4) ≈ 1.792` the non-trivial slot value
the divergence needs. *Check the instrument before the code.*

### ⛔ What phase 4 did NOT close, named rather than glossed

**Spelling 7, the reattach WEIGHT fold, is still a second fold** (`engine_prior` survives for its 16
sites). Its shape is `E(bl folded IN) + (T + O)` with **no `mixfragSampling` and no `mixdom` slot at
all**; the accept path's is `registry + bl + T`. ✔ The grouping difference is already MEASURED (8.5 %
of randomised f64 trials, worst 4.55e-13) and carried as plan row **W6.A-9b / §A5g**; the two missing
slots are a NEW instance of the same Class-E omission, found by this audit. Bringing it onto the
registry is a faithfulness fix, and the census above **declares** it as the surviving second fold so
the "one fold" claim stays honest.

⛔⛔ **CORRECTION, measured immediately after I8a was committed.** This section first said moving it
"re-baselines every reattach-family chain carrying an owner, a trait or a sampled mixfrag mixture" —
which was the only stated reason it was deferred as a decision of its own. ✔ MEASURED native-vs-TS,
with the weight fold NON-VACUOUSLY exercised (`reattachMtm 24/76`, `pruneGraft 26/80` proposals)
beside a non-degenerate `F = 4` mixture: **all five configs are byte-identical on `-o` AND the full
trace**, as are the two no-mixfrag controls and the topology-movers-off control. ⇒ the omission is
real and algebraically non-cancelling — the prior sits MID-fold in `reattach_weight`, where 42.3 % of
randomised f64 trials move (worst 9.1e-13) — but it is **UNDEMONSTRATED as a live divergence**.

★ What IS measured and settles the disposition: TS's weight prior is `undatedPriorOf(h) =
priorLogProb(h)` (`mcmc-runner.ts:3393`) — the FULL `sumPrior` — while the engine's is
`engine_prior(…) + (T + O)`, missing the `mixfragSampling` and `mixdom` slots TS carries. That is an
omission, not a grouping preference, so I8b is owed work rather than an owner-level call. It owes its
own byte-neutrality A/B rather than inheriting a "known re-baseline" label.

### ⛔⛔ The full `native-cli` tier found TWO PRE-EXISTING RED SUITES, and the tier figure was stale by 8/115

Running the tier (owed, because the prior fold reaches every accept path) measured **86 suites / 920
tests**, not the **78 / 805** CLAUDE.md recorded — it was last fully measured 2026-12-07. Two suites
were RED, **both attributed by measurement against the pre-change binary**, both repaired here.

**(a) `native-cli-mutsel-topology`** — 7 cells. Its non-vacuity baseline was `--iterations 0`, which
the 2026-12-16 degenerate-parameter guard batch turned into a NAMED REFUSAL (`--iterations must be a
positive finite integer`). ✔ The HEAD binary refuses it identically ⇒ red since that day. ★ Repaired
with a **strictly stronger** leg rather than a re-pointing to something weaker: `--move-stats` reports
the MOVE UNDER TEST's own `accepted / proposed`, where the old baseline only asserted *"the final file
differs from the warm start"* — which the deliberately co-active `treeScale`/`branchSlide` could
satisfy on their own.

**(b) `native-cli-latent-state-refusals`** — it pinned `--checkpoint × --sample-raser-persite` as
REFUSED, and **I6c lifted that refusal one commit earlier** (`c421658e`), which did not re-run this
tier. ★ That red is the DESIGNED signal — a refusal pin should fail the day its refusal is
deliberately retired — so the row is **RE-BASELINED to a runs-clean pin, not loosened**: exit 0 AND
the snapshot's `extra` must carry exactly `site.nuClass` + `siteNu.weights`, so a checkpoint that
silently wrote nothing for the owner still fails. ⛔ The two carries are now SEPARATE columns:
`carried_across_replica_blocks` and `captured_in_snapshot` are different bits over different owner
sets, and site-ν's `--replica` refusal STANDS.

⇒ **The reusable half is this repo's own rule, re-learned: a commit that lifts a refusal owes the
tier that pins it**, and a tier figure nobody re-measures drifts in BOTH directions — here it
under-reported the estate by 8 suites while hiding two reds.

### ✔ The certifying measurement

⛔ The ~91-min `engine-logsub-parity` backstop is **OWED** here, not optional: its predicate is *"can
a float move"*, and this increment re-orders a float fold. ✔ Re-run against the rebuilt wasm:
**1025 / 1025, every one of its 799 `maxHRΔ` readings exactly `0.00e+0`** (89 min). That is the
property a shared-form change has to prove — both tiers moved together, because TS reaches the
engine over the wasm build regenerated in the same commit. Had only Rust moved, those 1025 cases are
exactly what would have gone red.

⚠ **1025, not the 1031 CLAUDE.md recorded** — `bf2db9c8` RETIRED the seven §29 gates (replacing them
with one live-refusal assertion) and that headline was never moved. Re-measure before quoting either.

---

## 10. I8b — the reattach WEIGHT fold joins the registry; W6.A-9b / §A5g CLOSED

The fifteen reattach-family weight priors in `topology/moves.rs` now call the same
`full_prior_from_param` every accept path uses. `MoveCtx.owner_prior_const` is RETIRED (the registry's
`sub_owner` slot is that value), and the hand-summed `weight_prior_const` / `trait_prior_const`
bindings are gone — so no site decides an order any more.

**Why it is owed, settled by reading the reference rather than by preference:** TS's weight prior is
`undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`) — the FULL flat `sumPrior`. The engine's
was `engine_prior(…, bl folded IN, …) + (T + O)`: a different grouping (✔ 8.5 % of randomised f64
trials move, worst 4.55e-13) **and missing the `mixfragSampling` and `mixdom` slots outright**.

### ✔ Byte-neutral: 12 of 12, including every config that activates a slot the fold used to omit

base · reattachMtm · pruneGraft · nni · bl-prior×reattachMtm · **F=4 mixfrag × reattachMtm** ·
**F=4 mixfrag × pruneGraft** · raser×reattachMtm · mutsel×reattachMtm (codon) ·
gtr×bl-prior×reattachMtm · time-tree · sliceBranch — all byte-identical to the pre-I8b binary on `-o`
AND the full trace, all non-vacuous (45-82 distinct logL).

### ⛔⛔ The perturbation lesson: to prove a CANCELLING term reaches a fold, perturb ONE side

My first perturbation added `+7.0` to the mixfrag slot at all fifteen weight sites and the chain was
**byte-identical** — which reads as *"the slot never reaches the weight fold; the change is inert"*.
It is not: that perturbation **cannot bite by construction**, because the same constant lands on
`prior_prime` AND `prior_hist` and cancels analytically in `w − w_home`, leaving only rounding. It was
measuring exactly the thing the term was already measured to do (42.3 % of randomised trials move by
≤ 9.1e-13), i.e. nothing visible in 200 iterations.

★ The perturbation that DOES bite breaks the cancellation — scale the slot on the **candidate side
only** (the nine `h_prime` weight priors): **164 and 195 trace rows move** on the two mixfrag configs,
while the no-mixfrag control is **UNCHANGED** (its mixfrag slot is 0, and 0 × 3 is 0). ⇒ the slot
genuinely reaches the fold, and the 12/12 SAME above is a real measurement rather than a silent no-op.

⇒ **What I8b actually buys, stated precisely:** the engine's weight prior now carries every term TS's
does, at TS's positions. Its measured trajectory impact is zero on 12 configurations, because the two
terms it was missing are constant across a topology move and cancel to within rounding — the Class-E
residual and nothing more. It is a faithfulness fix, not the repair of a measured wrong answer, and
the §A5g gate the deferral named is no longer the only thing that could see it: there is now one fold,
and the cargo order pin + the cross-tier registration census hold it.

### ✔ I8b gates

cargo **929 / 0** · tier-1 **373 suites / 3293 tests** · the full `native-cli` tier **86 suites /
920 tests, 0 failures** (clean on the first pass) · `golden verify` exit 0 `KNOWN DEFECT=3 OK=41`
**unmoved** · both clippy seam-gates 0 · typecheck 0 · the three prior-fold guards green · wasm
rebuilt + `WASM-PROVENANCE.json` regenerated in the SAME commit, `test:wasm-tier` **4 of 4** frozen
digests · the 12-config A/B · and the full `engine-logsub-parity` backstop as the certifying
measurement, **1025 / 1025 with every one of its 799 `maxHRΔ` readings exactly `0.00e+0`**.

---

## 11. I8c sizing — the `TERM_OPS` decline is REFUTED, on the ground it named

⚠⚠ **ITS COUNT IS SUPERSEDED: the families are 26 arms / 517 lines, not the 20 / 373 below.**
The undercount was in the NORMALIZER, three times over — see §12's table.  The REFUTATION stands
and is only strengthened; the numbers in this section are the first of three passes and must not
be quoted.

The 2026-10-29 owner-composition sweep DECLINED a `TERM_OPS` descriptor table for `run_move`'s arms.
Its reasoning, quoted from CLAUDE.md:

> three nominally-similar slides differ in rng draw count/order, mutate-in-place vs clone, whether the
> likelihood is recomputed at all, and — **the binding constraint** — the **float association of the
> prior fold** (`full_prior_from_param(e_prior+trait_prior)` vs
> `mode2_log_prior_onto(param_prior_const+log_bl_prior)` vs a **telescoped**
> `owner_prior−cur+new`). A table would need either a stored per-op fold closure (FORBIDDEN) or
> ~one enum variant per arm: no dedup, large byte-risk, no gain.

⛔ **All three fold spellings it names are GONE.** I8a replaced the telescoped
`owner_prior − cur + new` with a field swap (`with_mixfrag`), deleted the inline
`mode2_log_prior_onto(param_prior_const + log_bl_prior)` spelling, and routed every arm through one
`full_prior_from_param`. ✔ MEASURED over `run_move`'s 83 arms: **80 of 83 fold the registry**; the
three that do not are arms with no prior term at all. The binding constraint no longer exists.

⇒ **the decline must be re-derived, not inherited** — the standing rule this repo learned from W5-51,
where a shipped workstream left 26 rows citing a blocker that no longer applied.

### What the remaining variation actually is, measured

| axis | split |
|---|---|
| prior fold | **80 registry / 3 none** — uniform |
| likelihood recompute | 37 `engine_likelihood` · 6 owner-specific target · 39 none |
| accept | 69 `kernel_accept` · 14 Gibbs-or-deterministic |
| leading rng draw | 17 a genuine INDEX/compound pick · 5 an out-of-support GUARD draw · 61 neither |

The dominant family is a scalar slide — `[index pick?] → sample_normal → [likelihood?] →
kernel_accept`, with the registry fold on both sides — and it is roughly **40 of the 83 arms**. That
is the dedup the decline said did not exist.

### ⚠ Three constraints the decline named that SURVIVE, and they are what a table must express

1. **The out-of-support guard draw consumes rng.** Five arms spend an `rng.random()` on an
   always-false accept when the parameter is already outside its support (e.g. arm 32's `ε ∉ (0,1)`).
   That is not decoration: a table that skipped it would re-phase the chain.
2. **Likelihood recompute is not uniform** — 39 arms never touch `cur_ll` (prior-only params), 37 call
   `engine_likelihood`, 6 call an owner's own target. The #86/#90D wrong-factor class lives here.
3. **mutate-in-place vs clone** differs per arm and decides what a reject must restore.

### ⚠ A caveat on this measurement itself, stated because it already bit

My first pass extracted each arm's rng sequence TEXTUALLY and reported two families of 16 and 14.
✔ That split was partly an artifact: a *guarded* early-reject `rng.random()` appears before
`sample_normal` in the source but only one branch executes. Re-measured by asking whether the leading
draw sits in a branch that returns `NEG_INFINITY`: **5 guard draws, 17 genuine index picks.** ⇒ read
the table above as source-shape counts, and derive any table's arms from the EXECUTED path.

⇒ ★ **That was the FIRST of FIVE corrections to this measurement, every one in the instrument.** §12's
table has the other four and the reading each produced; together they are the argument for stating a
survey's method next to its number.

## 12. I8c — SHIPPED: five drivers for twenty-six arms

Executing §11's conclusion.  `rust/src/engine/timetree/slides.rs`; `run_move` **3339 → 2994 lines**.

### What shipped

| driver | arms | shape (σ · index draw · Jacobian) |
|---|---|---|
| `mode2_log_slide` | 12 — 31, 33, 36, 38, 39, 41-47 | guarded · n/a · `ln x′ − ln x` |
| `mode2_logit_slide` | 4 — 32, 37, 40, 48 | guarded · n/a (+ an out-of-support guard draw) · logit |
| `mode2_vector_z_slide` | 6 — 52, 57, 58, 99, 102, 103 | direct · always · `z` |
| `mode2_unit_z_slide` | 2 — 100, 101 | direct · always (len-1 slot kept as a scalar) · `z` |
| `mode2_vector_log_slide` | 2 — 35, 49 | guarded · always · `ln x′ − ln x` |

26 arms, **517 → 156** lines of arm over **159** lines of driver; the remaining ~165 lines of the module
are its measurement record and ~130 are a census that did not exist before.

### ⚠ §11's count was 20 and the right answer is 26 — FOUR fixes to the normalizer, not the code

§11 reported 20 arms / 373 lines.  Both figures were low, and every undercount was a defect in the
MEASUREMENT:

| fix | what the normalizer was still missing | arms STILL mis-filed as unique | reading |
|---|---|---|---|
| — | (first attempt) | 32, 33, 35, 49, 100, 101 | 20 |
| 1 | trailing (non-line-leading) comments | 32, 33, 35, 49 | 22 |
| 2 | the whitespace a stripped trailing comment leaves | 33, 35, 49 | 23 |
| 3 | local `old`/`new` names outside a hand-written prefix list (`psi_`) | 35, 49 | 24 |
| 4 | a BOUND vs an INLINE accept draw — the same evaluation order, two spellings | — | **26** |

⇒ **20 → 22 → 23 → 24 → 26**, and every intermediate reading looked converged (the groups each pass
found were real).  ★ Record the method with the count: a textual duplicate-detector calls a
near-duplicate unique over whitespace, and its own ignore-lists drift exactly like the lists it hunts.

### ⛔ Arms 50 and 51 stay inline, and the reason is the REFERENCE, not effort

✔ MEASURED in `ts/`: `PositiveVectorSlide` and `ReSlideOperator` evaluate the index draw
unconditionally (`Math.floor(rng() * 1)` still consumes one at length 1), while `DeltaSlideOperator`
and `SamplingProportionSlideOperator` write `this.len === 1 ? 0 : …   // len 1 ⇒ no extra rng`.  The
port reproduces each, so arm 49 drawing where arm 50 does not — both bdmm — is FAITHFUL.
⚠ `--bdmm-intervals` defaults to 1, so this is the common path.  A driver used once is a rename; the
two arms are DECLARED in the census with that measurement, and the census asserts they still HAVE the
skip, so the declaration cannot outlive its reason.

### What is left of `run_move`

76 arms before, **50 spelled out** after.  The residue is not another family: it is the align/topology
movers (each a distinct kernel), the owner param arms (each rebuilding its own generator and prior
slot), the Gibbs arms, and the genuinely one-of-a-kind slides (28 additive, 53 Dirichlet-RW, 50/51).
⬜ The next candidate, if one is wanted, is the **owner scalar slide** — ~10 arms sharing
`σ → z → x′ = x·e^{σz} → logHR = ln x′ − ln x → Δll → Δprior → kernel_accept → commit-on-accept` but
differing in the generator rebuild and the `with_*` slot swap.  That needs a per-owner `fn` for the
rebuild AND one for the prior slot, i.e. a table whose rows carry two selectors and a `SubFactor`
constructor; it is a bigger decision than this one and is NOT taken here.

---

## 13. Phase 5 — I10: the refusal taxonomy gets a Rust home, and the population is WIDER (2026-12-19)

`rust/src/bin/evolmoves/refusals.rs` — a code-aware two-idiom extractor, 301 dispositioned rows, and
an 8-test census, all `#[cfg(test)]` in the crate they describe.  The reference trio
(`ts/refusal-register.ts`, its test, and the `die()`-site extractor) is DELETED.

### Why it had to move, and why a parallel copy was not an option

Slice D named the gap: *"the refusal taxonomy is TypeScript describing Rust, and dies with it …
**Rust has zero refusal classification**"*, so **D-C's only instrument** (*"No capability losses"*)
would not survive the retirement.  Nothing about the artifact is cross-tier — both the rows and the
population they are checked against are facts about `src/bin/evolmoves/` — so this is not a port of
a TypeScript abstraction but a description moving to the thing it describes.  ⇒ authorship MOVES and
the reference copy goes, the W8-1b shape; keeping 301 rows in two places would be the
[[hand-maintained-list-drift-class]] inside the register built to close it.

### ★★ THE FINDING: the reference covered 72.6 % and the missing 27.4 % held TWO MEASURED CAPABILITY GAPS

The reference scanned ONE idiom, `util::die()`.  Its own plan row (W10-5b) had already measured that
**94 further `eprintln!(…); exit(1)` refusals were outside its population**, and named the hazard —
that set contains a declared capability narrowing.  ✔ It contains **two**, and both are REAL:

```text
  evolmoves init -i <codon.fa> -m ecm-rest.json
      reference  exit 0  "Multi-character-token (codon) alphabet detected (61 tokens);
                          warm-starting on codon-tokenized input" + a tree and MSA
      native     exit 1  "codon/multi-char-alphabet init is DEFERRED-BY-NAME in the native port"

  evolmoves calibrate-weights -m ecm-rest.json --input codon-x4.stk --iterations 60 --grid 1
      reference  exit 0  C_topology=1.00  topoESS=9.4
      native     exit 1  "codon/multi-char-alphabet calibrate-weights is DEFERRED-BY-NAME …"
```

⇒ two PORT rows, sized **M** and **S**, that D-C's instrument could not see at all.  ★ The blocker is
the warm-start INGEST, not the DP: `encode_with_gaps_tolerant` walks CHARACTERS while the aligners
index `a = pi.len()`, already 61 and alphabet-agnostic — and the generic fixed-width tokenizer is
ALREADY PORTED (`sequence::alphabet_token_width` / `tokenize_fixed_width`, task #36), as is the full
ECM Q (`model::load_codon_model_file`).  So the port is threading a token width through the decode
and the FSA/BioNJ stages, not new machinery.  `calibrate-weights` FOLLOWS `init` — the identical
`alphabet.iter().any(|t| t.chars().count() != 1)` guard, the same BioNJ warm start — which is why it
is S *on that condition* and the row says so rather than implying independence.

### ⛔⛔ AND THE REFERENCE EXTRACTOR WAS SCRAPING PROSE — four phantom refusals, plus a spliced comment

It read RAW source, with no code-awareness and no test-module cut.  ✔ MEASURED by diffing the two
populations: **four of its 253 "refusals" were the word `die()` inside an EXPLANATORY COMMENT**
(`mcmc.rs` ×3, `score_msa.rs` ×1 — e.g. *"a graceful `die()` fires, not a clap error"*), and a fifth
real message had a comment's text **spliced into its middle** (`v1 supports // FIXED-parameter Mode-1
runs sampled parameters`) because the comment sat inside a `format!` argument list.  One phantom was
the SOLE site of its key, so the reference register carried a row for a refusal the binary cannot
emit.  ⇒ `score_msa.rs ""` is retired as STALE, and the `--samples` row's message is corrected.

⚠ **Latent, not live — until this file existed.**  No `die()` or `exit(1)` sits below a `#[cfg(test)]`
anywhere in the bin crate today, so the missing cut cost nothing.  It stops being latent the moment a
register exists, because a row's `message` field is a string literal full of refusal text: ✔ run
against this tree the reference extractor scrapes **21 phantoms out of `refusals.rs` itself** —
measured against the finished file, where an early draft gave 7, so the count grows with the register.
⇒ the Rust scan truncates every file at its first `#[cfg(test)]`, and **this file's first item is a
`#[cfg(test)]`**, so the uniform rule covers it with no by-name exception.  The census asserts exactly
that: `refusals_in("refusals.rs", <this file>)` is EMPTY, with a non-vacuity leg proving the file does
contain refusal text.

### ⛔ The message of an `exit(1)` is its ENCLOSING BLOCK, and "the nearest preceding `eprintln!`" is wrong in BOTH directions

✔ MEASURED on this source, which is why the rule is structural rather than a heuristic:
`capabilities.rs` prints the error and THEN a `"  Known commands:"` continuation, so the nearest one
is the continuation; `import.rs` prints a header and then two `for` LOOPS of detail, so the nearest
preceding STATEMENT is not an `eprintln!` at all; and `init.rs`'s `if !quiet { eprintln!("Parsing
input FASTA..."); }` sits a few lines above an unrelated exit.  The enclosing BLOCK is the set of
messages that exit path prints, which is the thing a reader checks a disposition against.

⚠ **The first implementation of that rule was wrong and the dump is what caught it.**  The lexer pops
its brace stack before recording, so at the brace CLOSING a block the recorded value is already the
PARENT's — keying on it lands on the first NESTED close, or, in the common `{ eprintln!(…); exit(1); }`
shape that has no nested block, runs to end of file and swallows the whole function's output into one
message.  Replaced by an explicit depth walk.  ⇒ *print the extractor's output and read it before
believing the rule; a scraper that over-collects looks exactly like one that works.*

### ⛔⛔ The module declaration I10 added hid three refusals of its own, and the census passed

The production-only cut is *"everything above the first `#[cfg(test)]`"* — a rule this estate adopted
after a scraper matched its own synthetic fixture and reported a NEGATIVE CONTROL as a production
defect.  ⛔ It is wrong for one shape: **`#[cfg(test)] mod foo;` is a module DECLARATION, not a test
module's body.**  It names another file; everything below it is production.

✔ Adding `#[cfg(test)] mod refusals;` near the top of `main.rs` cut that file above its own three
global-flag refusals — `--fast × --reproducible`, the `--gpu` value check, `--gpu × --reproducible` —
which vanished from the population.  **Every census test stayed green**, because the register had been
built from the same truncated read: the comparison was between two views that shared the defect.
⇒ caught ONLY by reconciling the extractor against a raw count: `grep -c 'exit(1)'` gives 95, minus
`die`'s own definition, against 91 extracted.

★ **Second instance here of the production-only rule hiding exactly what the increment introducing it
was adding** (I7a appended its five `SampledSlots` impls below the cut and the census went blind to
them).  ⇒ the cut now skips a `#[cfg(test)] mod <ident>;` declaration, with a regression test on that
exact shape, and the population is **343 sites / 301 rows**.

⚠ **A two-sided set comparison cannot catch a blind spot its two sides SHARE** — the one failure mode
of this register's shape, and the reason the reconciliation against an independent count is worth
running once per population change rather than trusting the set equality.

⬜ The two sibling sites in `engine/residents.rs` keep the naive rule.  ✔ MEASURED INERT — the only
file in its walk with such a declaration is `engine/mod.rs`, cut at line 119 of 125 with nothing below
but a test-only re-export — and recorded as port-debt **I-5** rather than fixed, because editing engine
source turns a test-tier increment into one owing a wasm rebuild and provenance regeneration for a
defect measured to hide nothing.

★ The three recovered rows forced one widening: `native-only-tooling` now means *a subcommand **or a
top-level global** the reference does not have*.  ✔ The reference's top-level `--help` lists only `-V`
and `-h`, so it has no globals at all; classing them `argument-validation` would be a quiet lie, since
that class's disposition asserts *"the reference validates the same argument"*.

### What the rows say

| class | n | owes prose? |
|---|---|---|
| `error-propagation` | 75 | no |
| `argument-validation` | 60 | no |
| `precondition` | 56 | no |
| `port` | 41 | **yes** (+ size) |
| `native-only-tooling` | 33 | no |
| `mirrored-refusal` | 23 | **yes** |
| `composition-guard` | 8 | **yes** |
| `dropped-because` | 3 | **yes** |
| `internal-invariant` | 2 | no |

**343 sites, 301 distinct keys** — **249 `die()` and 94 `eprintln!; exit(1)`**, which reconciles
exactly with W10-5b's independently measured 94 and with a raw `grep -c 'exit(1)'` (95, minus `die`'s
own definition).  The 226 die-idiom rows were transcribed MECHANICALLY from the
reference's authored prose — nothing retyped, so nothing could be truncated or paraphrased (the W12-0
lesson, where a per-field character cap severed 662 of 1008 register fields mid-sentence) — and
certified field-by-field against the reference before it was deleted: **cls, w6b, size and why
identical on all 226**.

### ★ Two strengthenings over the reference, both from Rust's type system or a derivation

1. **`permanent-narrowing` is unrepresentable, not merely absent.**  The reference left it out of a
   union type, so adding one was a visible edit.  Here it is an enum variant that does not exist AND
   every `match` in the module stops compiling until a new one is handled.
2. **`native-only-tooling` is CHECKED, not asserted per row.**  ✔ The native-only subcommand set was
   DERIVED by diffing the two `--help` command lists (`build-info`, `capabilities`, `golden`,
   `registry`, `simulate`, plus the two `hide = true` harnesses).  The census then checks both
   directions, and the second has teeth: **a `port` or `mirrored-refusal` row inside a subcommand the
   reference does not have is a contradiction**, because such a subcommand can neither narrow nor
   mirror a capability the reference offers.

⚠ And one declared DIFFERENCE: the `lines` field is dropped.  The reference carried it documented
*"for navigation only — the KEY is `file + message`, because line numbers shift"*; a field stale by
construction and load-bearing for nothing is noise, and the census prints LIVE lines when a check
fails, which is when a reader wants them.

### ⚠ A threshold of mine was stricter than the reference's and rejected authored content

My first prose bar was 40 characters; the reference's is 24.  It failed two rows whose `w6b` is terse
because it is precise (`` "W6.B table row — `--adapt-ladder`" ``), and the tempting fix — padding the
prose — would have been editing authored content to satisfy a number I invented.  ⇒ the reference's
bar is carried over, with the reason recorded at the check.  **When a transcription trips a threshold,
check the threshold before editing what it was transcribed from.**

### Proven to BITE (each perturbed, measured, restored)

| perturbation | verdict |
|---|---|
| a NEW `eprintln!; exit(1)` refusal | FAILS naming it + its live line — **the idiom the reference was blind to** |
| REWORD an existing `die()` message | FAILS (stale + missing), which is the designed outcome |
| reclass a `simulate.rs` row as `port` | FAILS: *"a subcommand the REFERENCE DOES NOT HAVE"* |
| narrow the extractor to `die()` alone | FAILS: *"the eprintln!/exit(1) population collapsed to 0"* |
| drop the production-only truncation | FAILS: *"the register scraped ITSELF"* |
| revert the `#[cfg(test)] mod <ident>;` exemption | FAILS by name AND as three stale rows — the defect that hid `main.rs` |

### ⬜ What I10 does NOT do

The 72 new rows are classified from the refusal's own wording plus the derived native-only set, with
**two measured against the reference** (the codon pair) and one (`import`'s composition refusal)
VERIFIED by reading the reference's source — `ts/cli/evolmoves.ts:2294-2298` runs the same
`validateComposition` gate and writes the identical header, per-violation lines and unsupported list.  The remaining 69 are IO wrappers, existence checks and enum
validations whose class is determined by their shape; none is a capability claim.  ⚠ A row that
needed a measurement and did not get one would be a wrongly-dismissed capability, so the classes
owing prose are exactly the ones where that risk lives, and all three carry it.

---

## 14. Phase 5 — I9: a census's POPULATION is the filesystem, not a list of seven (2026-12-19)

`rust/src/engine/source_census.rs` — one shared, memoized walk over `src/engine/` plus one shared
production-only truncation, consumed by the three source-text censuses and by `residents.rs`'s two
inline copies of the cut.  ⛔ No production Rust moved: every edit is inside a `#[cfg(test)]` module.

### The defect is the POPULATION, and these are guards about code that does not exist yet

Each of the three censuses is a *"a NEW arm written the old way is in a NEW function and therefore
still fails"* guard — a positional pick off a hash collection (`tree.rs`), a ninth hand-spelled prior
fold (`target.rs`), a re-spelled likelihood factor (`state.rs`).  ✔ MEASURED: `src/engine/` holds
**46** `.rs` files, two of them test-only modules, so the production population is **44** — and the
three read **7, 6 and 4** of it.  A list of seven cannot see a forty-fifth file, and the thing these
guards protect against is by definition a file that does not exist yet.

★ `tree.rs`'s scope note said it covered *"the ENGINE (`rust/src/engine/`) and this file"* while
reading six engine files.  The walk makes the sentence true.

★★ And `slots.rs::engine_sources` — the ORIGINAL walk — carries a comment calling itself *"the
shared reader … the only place it cannot be forgotten by the next scraper"*.  ✔ Three later scrapers
then COPIED it instead of calling it, and two of them hand-listed their files as well: **the drift
class it names, applied to itself.**  It is shared in fact now.

### ⛔ ONE measured population hole

`engine/target.rs` carries a production `engine_likelihood(` call and was **absent from the
factor-source guard's four-file list**, so a factor re-spelled there was invisible to the guard built
to catch exactly that.  ✔ The site complies today — the hole was in the POPULATION, not the code —
and the perturbation below shows the widened census now names it.

### ⚠⚠ A finding of mine that was WRONG, and how it was caught

I measured that several engine files keep only **21–39 %** of their lines above the first
`#[cfg(test)]` (`indel.rs` 261 of 1198, `tree.rs` 148 of 474, `densities.rs` 2474 of 6351) and nearly
filed it as *"the scrapers are blind to most of their own subject"* — a far bigger claim than I9's.
✔ FALSE: every one of those files puts production FIRST and then a RUN of test modules, so the cut is
correct for all 44.  ⛔ My throwaway brace-matcher said otherwise, and the tell was in its own output:
it reported **"9 of 9 production fns lost"** in a file that is *entirely* `#[cfg(test)]`.  ⇒ when an
instrument reports a defect in a file that cannot have it, fix the instrument before writing up the
subject.

### ★★ The walk needed a derivation the hand lists satisfied by not listing

A file declared `#[cfg(test)] mod X;` is wholly test code, but its own TEXT carries no `#[cfg(test)]`
near the top — the attribute is one file away, on the declaration.  ✔ MEASURED: `engine/tests.rs`
holds **2 `engine_likelihood(` calls and 3 `log_bl_prior(` calls**, and its first `#[cfg(test)]` is at
line **2535**, so a walk that merely production-truncated it would hand those to the factor-source and
prior-fold censuses as PRODUCTION sites and **fail both**.  The hand lists excluded it implicitly, by
never naming it; a walk has to derive the exclusion.

★ **The predicate is the one port-debt I-5 already needs, read the other way round** — *"is this
`#[cfg(test)]` a module DECLARATION?"*  One rule, two uses: it must not truncate at a declaration
(I-5), and a declaration is exactly what marks a file test-only.  ⇒ `engine/mod.rs`'s declaration of
this very module is a live instance of both halves, and the census asserts `engine/mod.rs` still reads
whole.

### ⛔ Widening exposed the DEFINITION, which is not a call site

With `target.rs` in the population the factor guard sees
`pub(crate) fn engine_likelihood(h: &History, sub: &SubFactor, indel: &IndelFactor, …)` — whose
PARAMETERS match none of the permitted argument spellings, so it would be reported as re-spelling both
the indel and the trait factor.  Excluded by name, exactly as the sibling census in `target.rs`
excludes its own `log_bl_prior` definition.

### Proven NON-NARROWING before the conversion, and proven to BITE after

| check | result |
|---|---|
| region the shared cut drops from `tree.rs` | 170 lines, **0** top-level production items |
| region it drops from `state.rs` | 1 line, **0** items |
| `engine/tests.rs` contribution to the residents/slots censuses | **0** of every needle, so excluding it narrows nothing |
| every file each hand list named | still reached (asserted per census, both the shared module's and `residents.rs`'s own) |

| perturbation (all in files the old lists could NOT see) | verdict |
|---|---|
| a positional pick in `engine/coord_keys.rs` | FAILS: *"1 undeclared positional pick"* |
| a `log_bl_prior(` fold in `engine/basic_moves.rs` | FAILS naming `engine/basic_moves.rs::_i9_fold_probe` |
| a hand-spelled `IndelFactor::Rates` in `engine/target.rs` | FAILS naming **`target.rs:716 (fn apply_score_accept)`** — the measured hole |

### ⚠ An over-wide edit of mine DELETED a test, and the suite stayed green

Routing `residents.rs::sources()` onto the shared walk, my index-based cut ran to the *second*
four-space closing brace and took `the_walk_is_a_superset_of_the_hand_written_list_it_replaced` with
it.  ⛔ Nothing went red — the loss showed up only as **cargo reading 943 against the 944 that +3 new
tests implied**.  ⇒ RESTORED, with an added leg (`residents.rs` must still be WALKED, since it is
production and not a test-only module).  ★ It is not subsumed by the shared module's superset test:
that one pins the lists `tree.rs`/`target.rs`/`state.rs` named, this one pins the six that
`residents.rs` named.  Fourth instance here of [[never-edit-by-string-index]] — and the reusable half
is the detection: **reconcile the test COUNT against what the change implies, because a deleted test
is silent.**

---

## 15. Phase 5 — I11: the tier downgrades, and the lesson that was never generalised (2026-12-19)

`rust/src/global_state.rs` — a declared census of the crate's module-level mutable globals, plus the
two RAII guards the measurement showed were owed. ⛔ No production Rust moved beyond two one-line
`#[cfg(test)]` guard types: every edit is inside a `#[cfg(test)]` module or a test body.

### ⛔ TWO PLAN CORRECTIONS, both measured

The row reads **"the cache registry (7 `thread_local!` + 3 `OnceLock`)"**.

**(1) The population is 16, not 10.** ✔ MEASURED over the crate's production source: **16**
module-level mutable or lazy globals, in `engine/`, `kernels/`, `numerics/`, `models/`, `wgpu/` and
`wgpu_host.rs` — **8 process-scoped `static`s and 8 `thread_local!`s**.

**(2) Only TWO of them are caches.** So a *cache* registry would govern an eighth of the real
surface. ★ The dangerous members are the **process-global MODE SWITCHES**, and that is not a guess:
this estate has already paid for one.

### ★★ The finding: ONE of sixteen had a guard

`numerics/exec_mode.rs` carries, in its own comment, the record of a cross-test race — a test mutated
the global `ExecMode` without taking the lock, and it surfaced only when cargo's scheduling shifted.
The fix was `ExecModeGuard` (RAII + a shared lock), and the comment states the rule: *"a lock only
works if every party takes it."*

✔ MEASURED: of the 16 globals, **exactly one had an RAII guard**. The rule was applied to the global
that paid for it and to nothing else.

### ⛔ A LIVE instance in the DEFAULT build

`engine/topology/carried_clv.rs::EDGE_PEEL_PAR_MODE` is a `static AtomicU8` — a PROCESS global, not a
`thread_local!` — and `edge_peel_parallel_bit_identical_to_sequential` drove it with a bare
`set(1) … set(2) … set(0)` trio. Three defects:

1. **Leak on panic.** The restore is a plain line; a panic in either of its two chains left a forced
   scheduling mode set for every later test on that thread.
2. **No lock** — while **six tests in the SAME FILE** take the process-global lock for `ExecMode`.
   Cargo runs tests on parallel threads, so every concurrently-running reattach test read whichever
   value this one had last stored.
3. **★ No non-vacuity check.** The test compares two trajectory hashes and asserts they are equal. If
   both legs took the SAME route the hashes match trivially — *a forced-route A/B is most exposed to
   exactly that*, and nothing asserted the parallel path ran.

⇒ `EdgePeelParGuard`: RAII over the SAME lock, restoring AUTO on drop, plus `mode()` read back after
each leg. `edge_peel_use_par` maps `1 ⇒ true` / `2 ⇒ false` unconditionally, so **the flag still
holding its forced value IS the proof the leg took the route it claims**.

### ⚠ The same class one build flag away

`GPU_POLICY` is mutated **nine times across three tests** with bare restores. Milder, and said so
rather than inflated: all three already hold this lock (for `ExecMode`) so they were serialised, and
all three are `#[cfg(feature = "gpu")]` so the leak cannot reach the canonical `--features cli` run.
⇒ folded onto the guard those tests already hold — ★ **a second guard type over the same lock would
DEADLOCK**, since `std::sync::Mutex` is not reentrant, which is why there is no `GpuPolicyGuard`.

### ⚠ What this does NOT port, and why

TS's registry gives FLUSH, TRACE and VISIBILITY. ✔ MEASURED: FLUSH and TRACE have **no Rust
consumer** — both caches key LOSSLESSLY (`REV_EXP_CACHE` compares the exact `(q_row, pi)` bits;
`PAIR_MATRIX_CACHE`'s FNV digest is only a pre-filter ahead of a full `key_matches`), so a stale
entry is returnable only for an input that rebuilds identically, and every counter already resets at
its own loop start. Inventing 16 fn-pointer `reset`/`size` hooks would be a declaration nothing reads
— the `slot_names()` shape this estate has twice criticised. ⇒ what is owed is **VISIBILITY**.

### ⛔ THREE defects in my own census, each found by running it

| defect | what it was |
|---|---|
| the scanner matched `static` only at LINE START | it found the MULTI-LINE `thread_local! {` form and **missed the one-line `thread_local! { … static X … }`** — reporting `LENGTH_CAP_REJ` and `WHOLE_TREE_PEEL`, both real, as nonexistent |
| the nesting check SELF-MATCHED | it names both guards in string literals, so it flagged the rule itself as an instance of what it forbids — **third occurrence of that class here** |
| my `STATED_PROCESS` literal was 6; derived **8** | I had counted only the MUTABLE process globals, not `models/codon.rs`'s two `OnceLock` tables — the re-derivation caught it, which is why the literal is hand-written |

✔ And a blind-spot check the census itself cannot make: scanning RAW (untruncated) source finds **18**
globals against the production scan's **15**, and all three extras (`SRC`, `SIB`,
`PROCESS_GLOBAL_TEST_LOCK`) are genuinely `#[cfg(test)]` ⇒ **no production global hides below a test
module**, so the production-truncated population is complete.

### ★ The third sub-item — the `BranchKey` brand — MEASURED to protect against nothing reachable

The downgrade is real as stated: TS's is a nominal branded `number`, Rust's is `pub type BranchKey =
u64`. But the defect class the brand closes **does not exist here**, and that is a measurement:

1. TS brands because `Node` and `BranchKey` are **both `number`**. Here `Node` is `u32` and
   `BranchKey` is `u64` — different primitives, and Rust has no implicit widening, so the confusion
   is **already a compile error**.
2. ✔ `: u64` appears 16 times outside `BranchKey`'s own uses, and every one is a hash, seed, counter
   or tie-break in `fsa/`, `detgemm`, `sha256` or a test helper — no engine-path function takes a
   bare `u64` a key could cross into.
3. ✔ The packing arithmetic appears at exactly **three** sites, all inside `make_branch_key` /
   `parse_branch`. Nothing hand-packs a key.

⇒ what a newtype would ADD over **249 mentions and 392 call sites** is that a NON-CANONICAL key
becomes unrepresentable rather than merely never constructed. That property is worth holding, and it
does not need a type to hold it: `branch_key_canonicality` asserts the packing lives in one file,
with a non-vacuity leg pinning its own three sites. ⚠ A newtype would also give `BranchKey` an `Ord`
that LOOKS like the key order — and it is not the sort this estate uses: `analysis/state_lumping.rs`
sorts branch keys **lexicographically on their decimal rendering**, because the reference's
`[...tree].sort()` has no comparator. A type implying numeric order would make that landmine harder
to see.

### ★ And the `ExecMode` type witness, measured the same way

TS's `ExecMode<T>` makes a result carry its tier (`TaggedRun`), so the ledger's `tier` is derived
from the type. ✔ MEASURED, the mismatch it prevents is unreachable here: `detgemm::is_reproducible()`
DERIVES `mode()` — detgemm holds **no global of its own**, so there is one authority, not two drifting
booleans — the mode is set once per process before any computation (`main.rs dispatch()`, or
`golden.rs` forcing Audit for the golden subcommand), and the only labeller (`build_info`) reads that
same global. ⇒ a witness would carry evidence for a disagreement that cannot occur. What the global
DID owe was enumeration and a guard, which is what shipped.

### ⛔⛔ A correction to the byte-identity INSTRUMENT, not just to this increment

I predicted byte-identity (every changed line is `#[cfg(test)]`) and the binary sha MOVED. ✔ MEASURED
section by section: **same size (9 565 680 B), identical `.text` / `.rodata` / `.data` / `.comment`,
ZERO symbol-name differences in both directions** — the sole difference is the **GNU build-id**, a
hash over build INPUTS, and `#[cfg(test)]` items feed crate metadata even when stripped from codegen.

⇒ **a sha MATCH proves identity; a sha MISMATCH proves nothing.** I8c, I9 and I10 used that sha as
their instrument — their matches stand, but a future mismatch must not be read as a regression
without the section diff. Sound instruments in order: frozen trajectory digests (behaviour) > ELF
section + symbol comparison (codegen) > whole-file sha (inputs).

---

## 16. Phase 6 — I13 / I14 SIZED, and both have ZERO reachable consumers (2026-12-19)

⛔ **A PLAN CORRECTION to both rows, measured by running the binary rather than by reading the
catalogue.** Phase 6 reads **I13** *"the n-ary seating kernel"* and **I14**
*"`clusterFactorDecomposition`, which is what actually blocks `--s-coup`/`--ladder-coup`"*.

### ⛔ I14's premise is FALSE: the decomposition is the THIRD constraint, not the first

✔ MEASURED by running each flag against the shipped binary:

```text
  --sample-tkfdp --replica --rungs 2            REFUSED: "--sample-tkfdp — its latent state is not
                                                carried across an inter-swap block boundary, so it
                                                would silently reset at every swap interval"
  --sample-tkfdp --replica --rungs 2 --s-coup   REFUSED: "--s-coup / --ladder-coup configure the
                                                replica COUPLING tempering axis (T_coup), which the
                                                native --replica driver does not temper"
```

The FIRST refusal fires with no `--s-coup` present at all. So the chain is: **(1)** tkfdp is not
replica-carried (`OwnerCaps::carried_across_replica_blocks: false`) · **(2)** the native replica driver
has only TWO axes (`temperature_sub`, `temperature_indel`) and no `final_log_coup_untempered` for a
third swap term · **(3)** the decomposition. ⇒ **shipping I14 alone would unblock nothing.**

### ⛔ And the decomposition ALREADY EXISTS — only the return fuses it

`engine/submodels/tkfdp.rs::tkfdp_sub_logl` accumulates `f_sub` and `f_coup` as SEPARATE variables,
in the reference's own shape, and returns `f_sub + f_coup`. Exposing the pair is a one-line change —
and would be **a declaration nothing reads**, the `slot_names()` shape this estate has now criticised
three times.

✔ MEASURED, all FOUR of the reference's consumers of the split are unreachable in the port:

| TS consumer | reachable natively? |
|---|---|
| `column-crp.ts:176` `logProbDecomposed` → `.fCoupExcess` (the T_coup axis) | ⛔ refused — constraints (1) + (2) above |
| `reassign.ts:601/602` `repairBookkeeping` | ⛔ `--tkfdp-realign` is refused by name; TKF-DP is FIXED-alignment in the engine |
| `reassign.ts:768/769` `annealedRepairBookkeeping` | ⛔ same |
| `dynfield-repair.ts:138/139` | ⛔ cap>2 dynfield is OMITTED by standing owner directive |

### ⛔ I13's generality has no reachable INPUT either

✔ MEASURED: the Rust sweep is **already n-ary almost everywhere** — it calls
`tkfdp_block_cluster_id(&remaining)` (commented *"n-ary (cap-2 never reaches this)"*) and weighs
`log(members.len())` (*"log 1 = 0 at cap-2"*). What is cap-2-hardcoded is exactly two things: the
`members.len() >= 2` cap test, and the BLOCK SCORER `tkfdp_ppmarg`, which takes two columns.

⇒ the deliverable would be an n-ary block marginal. ✔ But its one generality-exercising consumer is
the reference's latent-field model at `MAX_BLK=3` — the census row says so in those words — i.e.
**dynfield, omitted by directive**; and the cap-2 sampler only ever builds two-key cluster ids. So an
n-ary marginal would have **no reachable input**, and **I12 already shipped the correct guard for
exactly that**: a loud assert whose own message reads *"Use the n-ary decomposition, do not widen
this."* Replacing a correct refusal with unreachable generality is a regression in honesty.

### ★ The REAL gap is constraint (1), and it is a capability the reference has

`--sample-tkfdp × --replica` is the only one of the three that is a **capability loss** under D-C
rather than an absent abstraction. ✔ MEASURED on the resident: `TkfDpSampled` is
`{partition, potts_slot, alpha_z}` — which the **generic `RungCarry.extra` slot channel already
transports** (I6b) — while `TkfDpAdapt` is `{potts_sigma, potts_win}`, a genuinely DRIFTING Metropolis
slide width, not an argv-derived seed. ⇒ it needs the treatment `RungCarry.gtr` already has for the
one other genuinely-drifting adapt group, which is why the carry is not free and the refusal is honest.

### ★★ The reference RUNS it — and the gap is blocked on PHASE 3, not phase 6

✔ MEASURED with a control, because the first probe was the recorded invalid-probe shape: at `-n 6` the
reference hit a **300 s timeout (124) without printing a refusal**, which reads like a hang caused by
the composition. Re-run at `-n 2` beside a no-`--replica` control:

```text
  CONTROL  ts-cli --sample-tkfdp                        exit 0, output written
  PROBE    ts-cli --sample-tkfdp --replica --rungs 2    exit 0, output written
```

⇒ the timeout was the FIXTURE'S COST (tkfdp chains are expensive), not a refusal. **The reference runs
the composition the native refuses**, so this is a capability loss under D-C rather than a mirrored
narrowing.

**⛔ And it is blocked on the ADAPTATION channel, i.e. phase 3's remaining half.** ✔ MEASURED on the
resident: `TkfDpResident`'s `SampledSlots` impl is COMPLETE for the sampled half — `slot_names()` =
`["column.partition", "cluster.pottsMatrix", "cluster.alphaZ"]`, with a matching `restore_slots` and a
round-trip test — and `replica.rs:98` already threads `cfg.resume_extra = cc.extra`, capturing
`out.final_extra` back at `:108`. So the sampled half would carry today.

What does NOT carry is `TkfDpAdapt { potts_sigma, potts_win }`, and its exclusion is DELIBERATE, with
the reason written at the impl: *"`potts_win` is operator ADAPTATION state and is deliberately NOT a
slot: TypeScript carries adaptation in `Operator.serializeState()`, a separate channel, and conflating
the two is what would make a shared-parameter decision under `--families` silently wrong."*

⇒ carrying tkfdp sampled-only would reset `potts_sigma` to its template at EVERY swap block — precisely
the trade I6c refused (*"a refusal is safe, whereas a chain that resumes with its adaptation reset
continues and looks plausible"*). **The phase-6 capability is downstream of the phase-3 adaptation
channel**, which also owes the 12-of-16 residents whose `adapt` groups the slot channel does not reach
(I7c) and the surviving `SNAPSHOT_REFUSED` rows. ⇒ **do phase 3's adaptation half before phase 6.**

---

## 17. Phase 3's remaining half — the ADAPTATION channel, SIZED (2026-12-19)

The phase-6 measurement above lands here: the one real capability gap it found
(`--sample-tkfdp × --replica`) is downstream of this. ⇒ sized now, from the reference's PRODUCER.

### The reference's channel

✔ `ts/mcmc-runner.ts:4591` / `:5163` — a `Record<string, unknown>` keyed `${termName}.${op.name}`,
built DUCK-TYPED (`if (typeof m.serializeState === 'function')`), so *"stateless moves contribute
nothing"*. Each blob is that operator's own `serializeState()` (step sizes, round-robin cursors,
running counts), restored as `resumeMoveState`.

### ⛔ The Rust side has TWO adaptation storages, and they are in OPPOSITE states

**(1) `EngineState::guarded_log_sigma`** — an `FxHashMap<usize, f64>` keyed by OP CODE, read by
**21 call sites** through `guarded_slide_sigma`. ✔ It IS emitted (`MoveChainOut.final_guarded_log_sigma`,
`run.rs:1576`, sorted) and restored **NOWHERE**: `grep` in `snapshot.rs` finds ONE hit and it is a
COMMENT saying no field captures it; `replica.rs` finds **ZERO**. ⇒ a resume AND every replica swap
block reset the live step sizes. (Already a census row: *"EMITTED but NOT RESTORED … UNGUARDED on the
Rust side for all ~25 guarded slide axes"*.)

**(2) Per-resident `adapt` groups** (e.g. `TkfDpAdapt { potts_sigma, potts_win }`, adapted in place at
`state.rs:2198`). ★★ **A COMPLETE, CORRECT TRANSPORT FOR THESE ALREADY EXISTS AND NOTHING CALLS IT.**
✔ MEASURED: `impl_resident_state!($ty, sampled, adapt)` gives `ResidentCheckpoint { sampled, adapt }`
with BOTH `checkpoint_state()` and `restore_checkpoint_state()`, instantiated for **16 residents**;
`EngineState::checkpoint_residents()` / `restore_checkpoint_residents()` walk them all and carry a
composition-mismatch guard (*"the checkpoint carries 'X' state but this run has no such resident"*).
Their production caller count is **ZERO** — every `grep` hit is a test-assertion message or the macro
definition. The shipped slot channel (`capture_sampled_slots`/`restore_sampled_slots`) has 2.

⇒ this is I7b's *"the same shape as `8058f4ee`'s `ResidentCheckpoint`, superseded not extended"*,
MEASURED: superseded for the SAMPLED half, and left in place UNWIRED for the ADAPT half — the
`slot_names()` shape at the scale of a whole channel.

### ⇒ The increment is mostly WIRING, not building

1. Decide the adapt transport: wire `checkpoint_residents`/`restore_checkpoint_residents`, or retire
   them and give the slot channel an adapt sibling. ⛔ Do NOT leave both — two mechanisms for one
   fact is the drift class this estate keeps paying for.
2. Carry `guarded_log_sigma` — the op-code-keyed map nothing captures — in BOTH the snapshot and the
   replica block carry.
3. ⚠ The NAME vocabulary (`termName.opName`) is needed only for a cross-tier comparison or a
   `--families` shared-parameter decision; for the restore path the op CODE is the engine's own
   identity and is sufficient. Size those separately rather than as one row.

**Consumers, all measured real:** the ~21-25 guarded slide axes that silently reset today; the
surviving `SNAPSHOT_REFUSED` rows (partition / cmixture / tkfdp, all refused because *adaptation would
reset*); and `--sample-tkfdp × --replica`, which the reference RUNS.

### ⛔ The two adaptation storages are gated DIFFERENTLY — one latent, one LIVE

A probe aimed at demonstrating a live resume defect through `guarded_log_sigma` came back NULL, and
chasing the null is what separated the two cases.

✔ MEASURED on `--sample-gy-omega --sample-gy-kappa` (codes 16/17, both in `GUARDED_SLIDE_CODES`),
400 iterations, checkpoint at 200:

```text
                       final log_likelihood      straight vs 200+resume-200
  native  -b 0         -112.58360525979363       IDENTICAL (every trace column, and -o)
  native  -b 150       -112.58360525979363       IDENTICAL
  ts-cli  -b 0         -112.58360525979363       —
  ts-cli  -b 150       -112.58360525979363       —
```

★ **All four agree to the last digit.** So (a) the port is bit-faithful to the reference on this
chain at both burn-ins, and (b) **BOTH tiers are burn-in-INDEPENDENT here** — the guarded adaptation
does not fire on either, so no probe through this family could have detected a carry defect, and
there is no cross-tier faithfulness divergence to chase.

⚠ **Two of my own probe errors, both caught by a control rather than by reading.** (1) The first
comparison used `-o`, the layer this estate has twice measured BLIND — ω/κ are substitution
parameters, not history. (2) Switching to the trace was confounded twice over: the native does not
APPEND to the trace on resume, and the resumed leg renumbers its iteration column, so a naive `cmp`
differs at byte 1 for reasons that have nothing to do with the chain.

⇒ **the two storages must be scoped separately:**

| storage | gate | status |
|---|---|---|
| `EngineState::guarded_log_sigma` (21 axes) | `if iter < burn_in` — ✔ measured INERT at the default `-b 0`, and inert on BOTH tiers above | un-restored hole is **LATENT** ⇒ hardening, like I9/I11 |
| per-resident `adapt` (`potts_sigma`, trait `rate_sigma`, gtr K/S, mixdom `train_window`, …) | ⛔ NONE — the site's own comment reads *"fired at the hundred-boundary (iter 99 even burnIn=0)"* | genuinely drifts in any run ≥100 iterations ⇒ un-restored hole is **LIVE** |

★ And that VINDICATES the existing refusals rather than overturning them: `SNAPSHOT_REFUSED`'s
partition / cmixture / tkfdp rows, and the `--sample-tkfdp × --replica` refusal, all rest on
*"adaptation would silently reset"* — and the adaptation they name is the UNGATED kind, so the
refusals are correct and necessary, not conservatism. ⇒ wiring the adapt transport is what lifts
them; `guarded_log_sigma` rides along as hardening.

---

## 18. Phase 3's adaptation channel — SHIPPED, and it lifted three refusals (2026-12-19)

`Snapshot.adapt`, the sibling of `Snapshot.extra`. The slot channel carries every resident's SAMPLED
state under the reference's own slot names; the reference carries ADAPTATION on a separate channel
(`Operator.serializeState()`), and now so does the port.

### What shipped

`ResidentState::restore_adapt_only` (generated from the SAME field list as the existing capture, so
the two cannot disagree about which groups travel) · `EngineState::capture_adapt_state` /
`restore_adapt_state` · `NativeRunConfig::resume_adapt` · `MoveChainOut::final_adapt` ·
`Snapshot.adapt`. ⇒ `--partition`, `--sample-cmixture` and `--sample-tkfdp` can CHECKPOINT and RESUME,
where all three were refused outright.

⚠ **No format bump, and that is a property rather than a choice:** `#[serde(default)]` means a
snapshot written before this field loads and resumes exactly as it did, with adaptation reset — i.e.
absent means what it has always meant. The gate proves it by STRIPPING the field and requiring exit 0.

### ★★ The carry is LOAD-BEARING, and only ONE instrument can see it

✔ MEASURED on `--sample-cmixture`, straight-800 vs 400+resume-400:

```text
                               sampled (extra)     adapt
  straight-800                 87d4f9f096638a63    3bc7fb8c203f3f06
  400+resume, WITH adapt       87d4f9f096638a63    3bc7fb8c203f3f06   ✔ identical
  400+resume, adapt STRIPPED   3e9f6094ff834bfb    6438bfc9ead354b3   ✗ diverged
```

⛔ **And `-o` is BYTE-IDENTICAL in all three.** So a gate comparing only the output file would pass
against the exact defect this channel exists to fix. The gate therefore reads the CHECKPOINT, and
PINS `-o` as same-under-the-defect so a later reader cannot "simplify" it into vacuity.
⚠ That trap caught me THREE times while measuring this increment (once on gy94, twice on cmixture)
before I stopped reaching for `-o`.

### ⛔ Lifting a refusal exposed a PRE-EXISTING panic it had been masking

`--partition` resumed with `panicked at run.rs: slot 'partition.freqs' is a flattened per-class array,
but this resident has no class to take the row width from`. ✔ The cause: `restore_slots` reads the row
width from the CURRENT resident's `freqs`, which is legitimately EMPTY under the DEFAULT
`--partition-model linked-rate` (rates only), so `chunked` got width 0 and refused outright. **An
empty payload at width 0 is ZERO ROWS** — the width is unknowable only for a NON-empty one. Fixed
there, with the measurement at the guard. ⇒ partition's declaration row claiming *"the generic path
covers the resident"* was MEASURABLY FALSE, and nothing could see it while the refusal stood.

### ⚠ Two scope notes, measured

**`--partition`'s `adapt` group is READ but never WRITTEN** — the sites that look like its adapt
(`exch_kappa`/`freq_kappa` at `state.rs:2218/2224`) belong to the TRAIT model. So its *"adaptation
would reset"* rationale guarded something that never fires; the lift stands on the sampled half.
**`--sample-tkfdp` is too slow here to run past the adaptation boundary** (n=150 exceeded 600 s), so
its cell proves the refusal is gone and the generic channel round-trips, and the DRIFT is proven on
cmixture through the same mechanism. The gate says so rather than implying coverage it lacks.

### Still owed in phase 3 (both DESELECTED, with reasons)

**`guarded_log_sigma`** (21 axes) — ✔ measured INERT at the default (`if iter < burn_in`), and
burn-in-independent on BOTH tiers, so it is hardening, not capability. **The replica-block adapt
carry** — would lift `--sample-tkfdp × --replica`, one flag. Neither is on `--families`' path.
