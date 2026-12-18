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
