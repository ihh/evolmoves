# Design proposal — how Rust expresses global-vs-per-family slot scope (W6.B `--families`)

**Status:** ✔ **APPROVED (Ian, 2026-12-15)** — both §7 questions decided: **(1) duplicated residents**
(Option A), on the explicit understanding that its invariant is only safe BECAUSE the `writes`
declaration makes it checkable; **(2) land `writes` NOW** as its own field, sharing the CENSUS
PATTERN with the `claims` registry rather than the field itself. Design only; no spec change (`\secref{linkage}` already specifies the
target — this is how the Rust tier expresses it).

**Why first:** `--families` is the largest W6.B item (~15 owed census rows, 1406 lines of TS
across two distinct samplers) and the only one blocked on a *decision* rather than on effort.
Three census rows name the decision explicitly: *"a prior DESIGN decision with no Rust answer
yet"*, *"a decision on how Rust represents the global-vs-perFamily slot scope"*, and the
*"no-LogTargetTerm re-expression"* the sharing suites need.

---

## 1. The apparent blocker, and why it is smaller than it looks

✔ MEASURED: `LogTargetTerm`, `StateSlot` and `CollectionOperator` have **0 occurrences** under
`rust/src/`. The whole TS multifamily design sits on terms-with-scoped-slots over a
`CollectionState`, and Rust has no such substrate. Porting it wholesale would import a
closure-shaped abstraction into the tier that deliberately lacks one — and ⛔ CLAUDE.md's HARD
RULE forbids the closure form outright.

★ **But the scope layer does not need it.** `ts/linkage.ts` is 98 lines and `LinkageSpec` is
already PURE DATA — a `Map<string, SlotScope>` plus a default — keyed by **slot NAME**, not by
term identity. Its own header is emphatic that this is deliberate:

> *"This is deliberately NOT a property baked into a term's `stateSchema` by the plugin author:
> the SAME plugin must be shareable or not depending on the analysis … Making linkage a runtime
> spec means an arbitrary partition of parameters between shared/per-family is a configuration
> choice, never a code change."*

⇒ scope is a RUNTIME CONFIG over slot names. Rust already has that vocabulary: ✔ **30 distinct
slot names** are emitted by `run.rs:1370-1440` (`gtr.exch{i}`, `gtr.freq{a}`, `codon.omega`,
`raser.nu`, `tkfdp.alphaZ`, `tkfdp.potts{i}`, `mixdom.lambda{d}`, `tree.ne`, …). The names,
and the residents holding their values, are already there.

## 2. What Rust actually lacks

Not a term abstraction. **A declared relation between a MOVE and the slots it WRITES.**

✔ MEASURED: `adapt_move_class` (`engine/adapt.rs:182`) maps only the 9 structural movers into 3
classes; the **83 term-op arms** in `run_move` have no slot mapping at all. So Rust today cannot
answer *"which moves write `gtr.exch`?"*, and that is the one question the linkage split needs,
because:

- a slot resolved `global` must have **no per-family mover** (else F families each walk their own
  copy of a shared parameter), and
- it must have **exactly one collection-level mover**, accepted against the whole collection.

In TS that partition is `splitTermsByLinkage`, which works because a TERM owns its slots. Rust's
equivalent unit is the move arm, so the relation must be declared there.

## 3. The proposed shape

**(a) `SlotScope` + `LinkageSpec`, a direct data port.** No abstraction invented:

```rust
pub enum SlotScope { Global, PerFamily }
pub struct LinkageSpec {
    pub scope_by_slot: FxHashMap<String, SlotScope>,
    pub default_scope: SlotScope,          // PerFamily, as in TS
}
pub fn resolve_scope(slot: &str, declared: Option<SlotScope>, spec: &LinkageSpec) -> SlotScope
```

`resolve_scope` is the SINGLE source of truth, exactly as `ts/linkage.ts` makes it, so the two
consumers — WHERE a slot lives, and WHETHER its prior is counted once — cannot diverge.

**(b) `writes: &'static [&'static str]` on each move arm's descriptor.** The move→slot relation,
declared once per arm, read by the linkage split. ⛔ A hand-maintained side table is REFUSED:
this estate has measured that shape drift 7/7 times, and the census guards exist because of it.
The declaration belongs with the arm, and a census test must compare the declared slot names
against the names `run.rs` actually emits, BOTH directions, so a new slot or a renamed one fails.

**(c) The collection, as N `EngineState`s with DUPLICATED global residents.** ⛔ NOT a borrowed
shared resident: `EngineState` owns its residents, and threading a lifetime through 83 arms is a
large, byte-risky refactor for no semantic gain. Duplication is EXACTLY equivalent provided the
global move is the only writer of global slots — which (b) makes checkable rather than hoped for.

**(d) The global move, mirroring `globalMetropolisStep` verbatim:**

```
log A  =  Σ_f [ LL_f(proposed) − LL_f(current) ]        per-family DATA likelihood
        + [ globalPrior(proposed) − globalPrior(current) ]   the shared prior, ONCE
        + logHR
```

⛔⛔ **The load-bearing property is that the global prior enters as a SINGLE difference, never
summed over families.** Counting it `F` times targets `globalPrior^F` and skews the stationary
law. `ts/multifamily-mcmc.ts:510-535` says so in as many words, and the TS DB gate checks it;
the Rust port must carry a gate that FAILS when the prior is summed F times, or the one property
that distinguishes a shared parameter from F independent copies is untested.

## 4. ★ This converges with the deferred `claims` registry

`doc/proposals/centralized-ownership-registry.md` proposes `claims: &[ResourceName]` on a plugin
descriptor, read by one conflict fold. **(b) above is the same shape**: a declaration attached to
the thing that does the work, read by one mechanism, census-checked against reality. The two
should land together rather than as two parallel inventions of the same idea — and the ownership
registry was already deferred to Rust-only this session, so there is no sequencing conflict.

⚠ They are NOT the same relation and must not be merged into one field: ownership answers *"who
supplies resource X"* (a clash is an error), scope answers *"is slot X shared"* (a runtime
configuration choice). Collapsing them would re-create the `ownsIndel`-vs-`indel-rate-prior`
granularity error that broke MixFrag.

## 5. Scope of this increment — what it does NOT do

- ⛔ No `CollectionState`, no `StateSlot`, no `LogTargetTerm` in Rust. If a later increment needs
  a term-like unit, that is its own decision with its own proposal.
- ⛔ Mode (b), the SHARED-TREE sampler (`multifamily-sharedtree.ts`, 841 lines), is out. It
  imports from mode (a), so (a) lands first regardless.
- ⛔ `--family-workers` (the parallel path) is out: it is a concurrency question on top of a
  correct serial sampler, and the TS CLI already refuses several compositions.

## 6. Increments, each with its gate

| # | work | gate |
|---|---|---|
| 1 | `SlotScope`/`LinkageSpec`/`resolve_scope` | transcribed unit tests; `linkUnlinked` ⇒ every slot PerFamily |
| 2 | ~~`writes` declarations~~ → **SHIPPED 2026-12-20 as a GLOBAL-SLOT REGISTRY + derived suppression** (see the correction below) | ✔ proven to bite: a live shared mover aborts by name; the suppression is pinned to touch no per-family mover |
| 3 | the collection + UNCOUPLED families | ★ **N=1 byte-identical to a plain `mcmc` run** — the TS invariant `multifamily-n1-bit-identical` already pins this shape, and it is what makes the scaffolding provably neutral |
| 4 | the global move | the `globalMetropolisStep` acceptance, **plus a gate that fails when the shared prior is summed F times** |

## 7. Open questions for the owner

1. **Is the duplicated-resident design acceptable**, or do you want the borrowed-shared-resident
   refactor despite its cost? Duplication is equivalent only while (b) holds; the alternative
   makes it structural at the price of a lifetime through 83 arms.
2. **Should `writes` land on the move arms, or wait for the `claims` registry** so one mechanism
   carries both declarations? Landing (b) first means a second declarative field appears before
   the registry that would house it.

---

## 8. ⛔ CORRECTION applied when increment 2 shipped (2026-12-20)

**§3(b)'s `writes` on all 89 arms was designed and REJECTED on a measurement.** ✔ Only **13 of the
50** term-op arms assign a resident field inside their own accept block; the rest write through a
helper taking `&mut`, and the 26 driver arms are not in that `match` at all. An *"every arm declares
what it assigns"* census is therefore VACUOUS for ~17 arms — it would have to be trusted by hand
exactly where the stakes are highest.

**What shipped instead** is narrower and FULLY checkable: a `GLOBAL_SLOTS_*` registry naming each
shared slot and the weight fields that write it, with `global_slots(cfg)` read by the user-visible
note, by the `LinkageSpec` (`resolve_scope`'s first production consumer), and by a derived
`suppress_global_movers` whose effect is RE-READ from the built config by
`assert_global_movers_suppressed`. That is the property §7's approval actually named — "the global
move is the only writer of global slots" — and it fails loudly instead of silently targeting
`globalPrior^F`.

**⚠ §3(b)'s stated census population is also stale.** It says to compare against "the names `run.rs`
actually emits"; those are the **TRACE COLUMN** names, a different vocabulary. The canonical slot
names are `slot_names()` + the frozen `REFERENCE_SLOT_NAMES`, which postdates this proposal.

**⚠ What is still NOT checked, stated rather than implied:** a slot that SHOULD be global and is
simply absent from the registry. No mechanism can know the modeller's intent; what the registry buys
is that adding a shared parameter is a ONE-PLACE edit, and forgetting the suppression aborts.
