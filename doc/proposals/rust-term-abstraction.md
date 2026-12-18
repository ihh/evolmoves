# Design proposal — restore the TERM abstraction in the Rust engine

**Status:** ⬜ PROPOSED (2026-12-17). Design only; no spec change — `doc/tex/` specifies the
*model*, and this is how the Rust tier organises its code.

**Supersedes a conclusion, not a document.** `doc/proposals/rust-slot-scope-for-families.md`
(APPROVED 2026-12-15) argued Rust should not port `LogTargetTerm`. That argument does not hold,
and §1 says why. Its *other* conclusion — that `--families` slot scope keys on slot NAME and
needs no term — is correct and is kept.

---

## 1. The argument that was accepted, and why it fails

The approved proposal's §1 reads: porting `LogTargetTerm` *"would import a closure-shaped
abstraction into the tier that deliberately lacks one — and ⛔ CLAUDE.md's HARD RULE forbids the
closure form outright."*

⛔ **That conflates the TypeScript IMPLEMENTATION with the ABSTRACTION.** A TS term is an object
literal whose `logProb` is a closure over the factory's parameters. The *abstraction* is: a named
thing that owns some slots and can score a state. Only the closure fails to translate.

✔ **CLAUDE.md permits the method form, verbatim (line 76):** *"A class **method** reading
`this.params` (a public `readonly` field) is also fine — the state is a readable field, not
buried."* A trait with `fn log_prob(&self, state) -> f64` reads its own fields. It is the
permitted shape, not an exception to the rule.

✔ **And the engine already uses trait objects** — `SampledSlots`, `dyn Envelope`, `dyn
SubOverride`. Polymorphism is existing practice here, so a `Term` trait is not a new idiom.

⇒ the rule forbids **buried state**. It does not mandate match tables, and it does not forbid
the abstraction. The premise did not support the conclusion.

## 2. What the field-based alternative actually costs — MEASURED

The same plugin must be named in four declarations:

| declaration | per-plugin fields |
|---|---|
| `EngineState` | 17 |
| `MoveChainOut` (`final_*`) | 44 |
| `NativeRunConfig` (`resume_*`) | 16 |
| the `MoveChainOut` struct literal (`run.rs:1663`) | one line, **1,751 characters** |

⛔ **Forgetting any one of them COMPILES.** ✔ MEASURED 2026-12-17: deleting one entry from the
trace writer's resident array leaves **all 7 slot-census tests green**. The file's own comment
records that this already happened once — *"`--gtr`'s parameters went untraced until a later
increment noticed"*. The 2026-12-15 batch fixed that instance and left the mechanism.

⚠ **And four residents are outside the abstraction entirely** — `SiteOmegaResident`,
`SiteNuResident`, `BranchSiteOmegaResident`, `MutSelSitesResident` have no `SampledSlots` impl,
so their state is neither declared nor generically traceable. Nothing reports that.

## 3. Separating sampler state from machinery

⛔ **Owner requirement (Ian, 2026-12-17): *"I also don't want extraneous information bundled with
real sampler state. That is, temporary variables, caches, pre-computed values."*** — and
*"the code structure should mirror the clean math presentation."*

★★ **THE SPEC ALREADY MAKES THE DISTINCTION, and it is sharper than "state vs scratch pad".**
⚠ Adaptation state is **NOT** auxiliary state in `doc/tex/main.tex`'s sense, and the two have
DIFFERENT correctness arguments:

| | **auxiliary** (the spec's usage) | **adaptation** |
|---|---|---|
| what | state paths φ, the forward/matched-reverse trajectories πᵢ/σᵢ, `u_f ~ U(0,1)` (`main.tex:437-438, 2551, 3279-3304, 4223-4257`) | σ_κ, σ_s, σ_r, the block K/S (`:3923, :3936, :4030, :4047, :6478`) |
| lifetime | drawn INSIDE one proposal | persists ACROSS iterations |
| enters the Hastings ratio | yes — and is MARGINALIZED OUT | never |
| why it is correct | DB holds on the AUGMENTED space | *"diminishing adaptation"* — stated five times |

⇒ an auxiliary variable is part of the target (augmented); an adaptation parameter is a property
of the KERNEL and is in no target at all. The chain is not π-reversible while it adapts; validity
comes from the adaptation vanishing, not from integrating anything out.

★ **So the four-way split mirrors the spec rather than inventing a taxonomy**, with one subtlety
worth stating because it reads the other way: an **OWNED auxiliary** — MixDom's indel ordering ψ,
the summed-out ancestral sequences — IS `sampled`, even though the spec and `ts/priors.ts` both
call it "auxiliary". It is persistent, it has its own move (`resampleOrdering`), and
`withIndelOrdering` composes it INTO the target: it is chain state of the AUGMENTED chain. The
per-proposal auxiliaries above never persist in a resident at all, so they are outside this
taxonomy entirely — they live and die inside one move.

| group | the spec's object |
|---|---|
| `sampled` | the chain's position: what π is over, INCLUDING owned auxiliaries in the augmented target |
| `adapt` | kernel tuning, outside π, justified by diminishing adaptation |
| `prior` / `cfg` | fixed model inputs and hyperparameters |

⛔ **That is the mathematical reason the split is not cosmetic, and the reason increment 4 must not
restore `adapt` on resume as if it were chain position:** restoring a step size is resuming the
KERNEL, which is legitimate; restoring it INTO the target would be asserting it is part of π.

✔ MEASURED — `GtrModel`'s 16 fields:

| class | n | fields |
|---|---|---|
| **SAMPLED** | **2** | `exch`, `freq` |
| ADAPT | 7 | `freq_k`, `freq_s`, `freq_n_adapt`, `freq_last_tput`, `freq_k_dir`, `freq_win`, `exch_k`, `exch_win` |
| PRIOR | 4 | `w_freq`, `a_pi`, `w_exch`, `a_rho` |
| CONFIG | 2 | `normalize`, `b_rho` |

Across the 13 residents in `submodels/config.rs`: **184 fields**, of which the declared slot
counts total ~16 (GTR 3, GY94 2, RASER 2, MutSel 2, CAT 1, Partition 3, CMixture 3). ⚠ A slot may
be a vector, so fields and slots are not comparable one-to-one — the honest statement is that
**sampler state is a small minority of every resident**, exactly as the owner says.

⇒ a `Term` must expose its sampled state separately from the adaptation counters, priors and
derived caches it also holds.

⛔ **Owner decision (Ian, 2026-12-17): *"Separate adaptation state from sampler state per-resident
as the trait lands"*** — not as its own pass afterward.

⇒ increments 1 and 2 are not "add a trait impl"; each resident is **split as its trait lands**:

```rust
pub struct GtrModel {
    pub sampled: GtrSampled,   // exch, freq                     ← slots() returns these
    pub adapt:   GtrAdapt,     // freq_k/_s/_n_adapt/_last_tput/_k_dir/_win, exch_k/_win
    pub prior:   GtrPrior,     // w_freq, a_pi, w_exch, a_rho
    pub cfg:     GtrCfg,       // normalize, b_rho
}
```

★ That is what makes `slots()` honest rather than a convention: sampler state is a FIELD, not a
subset someone remembers to return. The checkpoint, the trace and the linkage spec then read
`sampled` and nothing else, instead of each re-deriving its own answer.

⚠ **Byte-neutrality is by construction but must still be measured**, because a field move changes
struct layout and therefore what LLVM may do with it: each split is proven by a pre/post binary A/B
over configs exercising that resident, `-o` AND the full `--trace --thinning 1`.

## 4. Proposed shape

```rust
pub trait Term {
    fn name(&self) -> &'static str;              // the TS term name
    fn slots(&self) -> Vec<(String, SlotValue)>; // REAL sampler state only
    fn set_slot(&mut self, name: &str, v: SlotValue) -> Result<(), SlotError>;
    fn log_prob(&self, state: &ChainState) -> f64;
    fn trace_entries(&self) -> Vec<(String, f64)>;

    /// The TERM OPERATORS this term owns — moves on ITS OWN SLOTS. Several per term is the
    /// normal case (§5), not an exception. ⛔ NOT the structural moves: those stay on the runner.
    fn operators(&self) -> &[OpCode];
    fn run_operator(&mut self, op: OpCode, ctx: &MoveCtx, rng: &mut Rng) -> MoveOutcome;
}
```

- `slots` / `set_slot` are the read **and write** halves the 2026-12-15 batch left at read-only;
  `set_slot` is what lets checkpoint reload stop being hand-written per plugin.
- `log_prob(&self, …)` reads its own fields. Not a closure. ✔ Permitted by the rule as quoted.
- `EngineState` holds `terms: Vec<Box<dyn Term>>` plus a name index, replacing the 17 fields.

⚠ **What stays:** `OWNER_CAPS` keeps its composition/refusal rows (a term cannot answer "may I
compose with +Γ" about *another* term), and the option-spec registry is unaffected.

## 5. Move ownership — decided, and why the 2026-10-29 decline does not block it

⛔ **Owner decision (Ian, 2026-12-17): *"The intent is that a term should carry its own moves."***

★ **A term owning SEVERAL moves is the TS model, not a complication** — `LogTargetTerm.operators`
is an `Operator[]`, documented as *"Operators on this term's slots, or joint with `history`"*.
✔ MEASURED: **48 operators across 16 terms**, mean 3, max 11 (`dynfield`); GTR 2
(freq/exch block-Gibbs), trait-CTMC 4, CAT 3. So "design several moves for one term" is what the
field is FOR, and ownership does not constrain move design.

⛔⛔ **BUT THERE ARE TWO POPULATIONS, and only one of them is a term's to own.** ✔ MEASURED:

| population | what it mutates | owner | n (TS / Rust) |
|---|---|---|---|
| **term operators** | that term's own SLOTS | the **term** | 48 / **85** |
| **structural moves** | the **History** (alignment, topology, branch lengths) | the **runner** | 19 / **19** |

`ts/moves/core-moves.ts` holds the 19 structural `MoveDescriptor`s and imports `LogTargetTerm`
only as a CONTEXT type (`anchorTerm`, `terms[]` handed to the dispatch ctx) — never as an owner.
A structural move mutates state no single term owns, so no term can own it. ★ And the Rust
dispatcher ALREADY encodes the same split: `term_axes` is a separate selection pool whose own
comment states the normalizer is `builtins + Σ(term_axes)`, *"STRUCTURALLY identical to TS
`selectMove`"*. ⇒ the boundary is not new work — it is already there, unnamed.

⇒ **increment 6 is scoped to the 85 term-op arms.** The 19 structural arms stay on the runner.

⚠ A related design was **DECLINED AS MEASURED** on 2026-10-29 and must not be confused with this
one. What was declined is a `TERM_OPS` **descriptor table** — op behaviour as *data*, dispatched by
a generic driver. Its binding constraint, measured: the 81 arms do not share a fold shape. Three
spellings are live —

```
full_prior_from_param(e_prior + trait_prior)        // the common arm
mode2_log_prior_onto(param_prior_const + log_bl_prior)   // the dated arms
owner_prior − cur + new                              // TELESCOPED, in the owner arms
```

— and `+` is not associative in f64, so one generic driver must pick ONE, re-baselining the others.
The table would therefore need a stored per-op fold **closure** (⛔ forbidden by the HARD RULE) or
~one enum variant per arm (no dedup, large byte-risk, no gain).

★ **Ownership is a different operation: it RELOCATES an arm body, it does not UNIFY arms.** Each
arm's expression moves verbatim into a method on the term that owns it — same operands, same
order, same association — so byte-neutrality holds **by construction**, exactly as it does for the
`full_prior_from_param` routing already shipped (78 sites re-pointed at one derivation, bit-neutral,
because the body was the same float ops). The three fold spellings SURVIVE the move, each inside the
term that uses it. ⇒ the measured obstacle to the table is not an obstacle to ownership, and the
decline stands for what it declined.

⛔ **It is still the increment most able to move a float**, so it carries the heaviest obligations
(§7: the full backstop, and every unclear owner NAMED) and lands LAST.

## 6. Sizing

**L**, splittable; increments 1-5 are byte-neutral refactors.

| increment | content | size |
|---|---|---|
| 1 | `Term` trait + impls for the 11 declared residents, **each split sampled/adapt/prior/cfg as it lands** | L |
| 2 | the four UNDECLARED residents (`SiteOmega`, `SiteNu`, `BranchSiteOmega`, `MutSelSites`) join, same split | M |
| 3 | `EngineState` → `Vec<Box<dyn Term>>`; the four declarations collapse | M |
| 4 | the CHECKPOINT pair + route checkpoint/resume through it (⛔ **NOT `set_slot`** — see the correction below) | M |
| 5 | the trace writer + linkage spec read `sampled` directly; the source-scrape census retires BY SUCCESS | S |
| 6 | **move ownership**: the **85 term-op** arms relocate onto their terms, bodies verbatim; the 19 structural arms stay on the runner (⛔ §7: unclear owners NAMED, not guessed) | L |

⬜ Increment 4 changes the checkpoint format (versioned — `Snapshot.version` already exists).

⛔⛔ **SHAPE CORRECTION, measured while scoping increment 4: the mechanism is NOT `set_slot`.**
This section specified a string-keyed per-slot setter.  ✔ The thing increment 4 is FOR —
checkpoint/resume — does not want per-slot writes at all; it wants the WHOLE `sampled` + `adapt`
groups, because that is exactly what a resume must restore.  A string-keyed setter would introduce
a **THIRD naming vocabulary** (after the TS slot names and the Rust field names) with nothing
checking it, and it could not express the one field the groups do carry and the slot map does not.
⇒ shipped as `ResidentCheckpoint { sampled, adapt }` + a capture/restore pair generated from ONE
field list, so the two directions cannot disagree about which groups travel.
★ `set_slot` is NOT dropped — it is simply not what the checkpoint needs, and it should be sized by
the consumer that actually wants per-slot writes rather than by this one.

★ **AND THE RULE THE SPLIT MADE STATABLE, which is what increment 4 rests on.**  ✔ MEASURED both
ways, field for field: `GtrResumeState` is EXACTLY `GtrSampled ∪ GtrAdapt` (10 fields) and
`CatResumeState` is EXACTLY `CatSampled ∪ CatAdapt` (4).  ⇒

> a checkpoint carries `sampled` + `adapt`; `prior` and `cfg` come from the command line.

That is §3's adaptation/auxiliary distinction applied rather than a second convention: restoring a
step size RESUMES THE KERNEL, which is legitimate; restoring a prior hyperparameter would let a
checkpoint silently OVERRIDE the user's flags, which is the run-identity fingerprint's job to
REFUSE.  ⚠ Before the split the rule could not be written down — "which fields does the checkpoint
carry" was a hand-written ten-field list per resident with nothing relating it to anything.

⚠ **AND THE CHECKPOINT POPULATION IS NOT THE TRACE POPULATION** — measured, in both directions, so
one declaration could not serve both.  **16 residents carry a `sampled` group and only 10 of them
contribute trace entries**: six have sampler state and emit NO trace column (`site_omega`,
`branch_site_omega`, `mutsel_sites`, `site_nu`, `trait_model`, `summed_out`), and `mode2` traces
while having no `sampled` group at all.  ⇒ increment 3's `declare_trace_residents!` gained a
SIBLING, `declare_checkpoint_residents!`, rather than being widened.

⛔ **What increment 4 still owes, stated rather than implied:** the restore is NOT yet routed
through the generic path — the `Snapshot` still carries 16 hand-written `resume_*` fields and 14
restore blocks, and **10 of those 14 rebuild DERIVED state** (`q`/`pi`) or call `recompute_cur_ll()`,
so the flip is not pure transport and cannot be a search-and-replace.  Until it lands, the five
`captured_in_snapshot: false` refusals stand, now DECLARED per owner with the reason
(`SNAPSHOT_REFUSED`) and checked: a row goes STALE the day its bool flips.  ⚠ One of the five costs
more than transport — `summed-out` has a construction-time rng draw with no skip-on-resume guard.

⛔⛔ **SIZING CORRECTION, measured while executing increment 1: `Mode2State` is not a resident that
needs splitting — it is TWELVE TERMS FLATTENED INTO ONE STRUCT.**  ✔ MEASURED: 196 fields, ~10×
any other resident, and they decompose cleanly by TREE PRIOR — `seir` 27, `bdmm` 25, `bdsir` 15,
`masco` 13, `phydyn` 12, `epiinf` 11, `bdsky` 11, `growth` 9, `bd` 7, `fbd` 4, `yule` 3, plus the
clock and the dated move weights.  ★ And TS already has them as **12 separate `LogTargetTerm`s**
(`ts/timetree/tree-prior-registry.ts`: `yule-tree-prior`, `birth-death-tree-prior`, `fbd-`, `bdsky-`,
`bdsir-`, `bdmm-`, `masco-`, `phydyn-`, `seir-phydyn-`, `epiinf-`, `growth-coalescent-exp/-logistic`),
selected by `selectTreePrior`.
⇒ the right treatment is NOT a 4-way field split of one struct; it is **one `Term` per tree prior**,
which is what the abstraction is for and what makes the 196 fields stop being one object.  That is
its own increment, sized separately, and is DEFERRED out of increment 1 rather than absorbed.

⚠ **A SECOND MEASURED LIMIT on "separate adaptation state per resident": part of it is not IN a
resident.**  ✔ The LIVE adapted step sizes live in `EngineState::guarded_log_sigma`, a flat array
indexed by OP CODE (37 references in `state.rs`); a resident's `sigma` field is only the SEED that
array is initialised from (`config.rs:564`/`:704` say so).  ⇒ a resident's `adapt` group is
incomplete by construction, and the natural home for a per-op adapted σ is the term that owns that
op — i.e. **increment 6 absorbs `guarded_log_sigma`**, and until then `adapt` means "the adaptation
state this resident holds", not "all of this term's adaptation state".

## 7. Obligations

- ⛔ **Byte-neutral, measured per increment.** Trace column ORDER is observable output; term order
  must reproduce the current writer's order exactly. Proof = a pre/post binary A/B over configs
  exercising every resident, on `-o` AND the full `--trace --thinning 1`, plus `golden verify`
  unmoved.
- ⛔ **Increment 6 additionally owes the full `engine-logsub-parity` backstop** (~91 min). It moves
  the arms that produce `log_hr`, and the three fold spellings are exactly what the backstop's
  `maxHRΔ` sees. A pre/post A/B is necessary and not sufficient there: it samples configs, where the
  backstop sweeps the fold compositions.
- ⛔ **Increment 6 must NAME every arm whose owner is a judgement call, in the increment, with the
  reason.** Which term owns an op code is not always obvious (§8), and an arm assigned silently is
  an ownership decision nobody reviewed — the shape that produced the 77 hand-maintained fields in
  the first place. An arm whose owner is unclear is DECLARED and left on `run_move` until it is
  settled; it is not guessed at to keep the increment tidy.
- ⛔ Engine source moves ⇒ a wasm rebuild + `WASM-PROVENANCE.json` in the SAME commit.
- ⛔ **TS is NOT retrofitted** (owner, 2026-12-17): *"No need to retrofit TS unless this change
  breaks equality of TS and Rust outputs, which it shouldn't."* It does not — the change is internal
  organisation, not arithmetic. The 125 TS `logProb:` closures stay; CLAUDE.md's standing exemption
  should stop being cited as a reason the Rust tier has no terms.
- The census guard inverts: once `EngineState` holds a collection, "a resident the writer forgot" is
  unrepresentable, and the source-scrape guard retires BY SUCCESS rather than being deleted.

## 8. What is still open

⬜ **Which op codes a term owns is not always obvious**, and increment 6 must answer it per arm
rather than assume. The dated arms (19-24, 34) read `Mode2State` but fold a tree-prior term's
density; the ancestral op (108) belongs to a term that owns BOTH likelihood factors. Expect a
handful of arms whose owner is a judgement call. ⇒ §7 makes naming them an obligation of that
increment; this row records that the question exists and is not yet answered.

★ **The boundary is WHAT A MOVE MUTATES, not what motivated it — and TS has a worked example.**
`tkfdpTopology` is an NNI-plus-realign that exists only because the TKF-DP term exists, and TS
still files it as a runner `MoveDescriptor`, because it moves the History. ⇒ "this move was added
for term X" is NOT sufficient grounds to hand it to X. Expect the same call on the dated arms
(19-24, 34), which fold a tree-prior term's density but move node times.
