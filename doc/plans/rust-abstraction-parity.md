# Plan — abstraction parity between the Rust port and the TypeScript

**Status:** DRAFT. Parts 1-2 (TypeScript comprehension + independent review) in progress; parts 3-5
(gap analysis, plan, execution) follow. Catalogue:
`doc/findings/typescript-abstraction-catalog-2026-12-17.md`.

---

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

## 2. The gap analysis (two of four slices reported)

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

### Phase 3 — the generic state channel (the abstraction the user named)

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

### Phase 5 — enforcement parity

**I9** guards derive their populations from the tree (15 of 18 read a hand-written file list).
**I10** the refusal taxonomy gets a Rust home — ⛔ **D-C's only instrument currently dies with the
TypeScript**, and already covers 72.6 %. **I11** the three tier downgrades: `ExecMode`'s type
witness, the cache registry (7 `thread_local!` + 3 `OnceLock`), the `BranchKey` brand.

### Phase 6 — kernel numerics

**I12** the 4 cap-boundary throws — ⛔ this closes a LIVE prior/likelihood disagreement, not a
missing assertion. **I13** the n-ary seating kernel. **I14** `clusterFactorDecomposition`, which is
what actually blocks `--s-coup`/`--ladder-coup`.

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

⬜ **ONE decision is owner-level and is reached in phase 4:** the `Term` trait's granularity. TS has
87 `Operator` implementors behind one interface; Rust has 93 match arms whose float folds differ
per arm (`full_prior_from_param` vs `mode2_log_prior_onto` vs a telescoped owner delta). A trait
that unifies them re-associates those folds ⇒ a deliberate cross-tier re-baseline. **That is the
owner's call, not the executor's**, and it is raised when phase 4 begins — with the measurement in
hand, not before.
