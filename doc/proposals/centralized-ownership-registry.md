# Design proposal — one ownership registry, declared where the CLI flag is declared

**Status:** PROPOSED.  Design only; no spec change (this is implementation structure).

**Owner's direction (2026-12-15):** *"it seems odd to me that each situation where there's
something that plugins can claim ownership over is being tested separately … plugins
currently register CLI arguments, so they also should be able to register ownership."*

---

## 1. The problem, measured

Ownership is declared in **two different places depending on which resource it is**, and
one resource is declared nowhere.  That --- not the duplicated fold --- is the root cause.

| fact | declared on | visible to |
|---|---|---|
| `ownsSubstitution`, `ownsIndel` | `FactorPluginDescriptor` / `PluginDescriptor` (REGISTRY) | `checkFactorExclusivity` (reads descriptors, at CLI time) |
| `ownsTreePrior` | `LogTargetTerm` (RUNTIME OBJECT) | `validateTreePriorOwnership` (reads terms, at runner start) |
| who supplies the branch-length prior | **nowhere** | **nothing** |

Consequences, all MEASURED:

- `--time-tree --bl-prior-rate 10` runs on BOTH tiers, exit 0, no warning, triple-counting
  the same quantity (iid Exp prior on lengths DERIVED as `B = rho*dur`, on top of the
  coalescent prior on durations and the UCLN prior on rates).
- The CLI-time check cannot see the tree prior; the runtime check cannot see the
  substitution/indel factors.  Neither can see the branch-length prior.
- `exclusiveGroup` is a single string and is INADEQUATE: `mixdom` and `sampleMixdom` each
  own BOTH the substitution and indel factors but can name only one group.

Six separate folds implement the same `Map<resource, claimant[]>` -> error-if->1 logic,
accreted one per feature over three weeks and never unified:

| validator | introduced |
|---|---|
| `validateCanonicalSlotOwnership` | 2026-06-10 |
| `validateLikelihoodOverrideOwnership` | 2026-06-11 |
| `validateMoveWeightOverrideOwnership` | 2026-06-24 |
| `validateTreePriorOwnership` | 2026-06-30 |
| `checkFactorExclusivity` (x2 folds) | (factor-registry) |

They are called from FOUR sites (`mcmc-runner.ts:2147`, `:2148`, `:4025`, `:4308`) plus the
CLI.  There is no single "check ownership" step.

## 2. The design

**One declaration.**  The descriptor already registers `cliFlag` (its own comment says
*"for the user-facing flag --- for error messages"*, which is exactly what a clash message
needs).  Add beside it:

```ts
readonly claims?: readonly ResourceName[];
```

subsuming `ownsSubstitution`, `ownsIndel`, `ownsTreePrior` and `exclusiveGroup` --- and
fixing `exclusiveGroup`'s inadequacy, since `claims` is a LIST.

**One fold.**

```ts
function detectClashes(claimants: {name: string, flag?: string, claims: ResourceName[]}[]):
    {resource: ResourceName, owners: string[]}[]
```

**Two projections into it, sharing the vocabulary and the fold:**

- `claimsFromOpts(opts)` --- descriptors x active CLI flags.  CLI time, clean `exit 1`.
- `claimsFromTerms(terms)` --- runner start, `throw`.  The backstop for library / wasm
  callers that bypass the CLI.

`build()` STAMPS `term.claims` from the descriptor, so both projections read the SAME
field and cannot drift.  A library caller constructing a term directly still carries
claims, so the runtime backstop keeps working.

**Per-resource message templates are DATA**, not code --- one table keyed by
`ResourceName`, so a new resource brings its own wording.

## 3. The resource vocabulary

Static (closed enum):
`substitution-factor`, `indel-factor`, `tree-prior`, `branch-length-prior`,
`indel-rate-prior`.

Dynamic (string-keyed, same fold): canonical slot names, likelihood-factor names,
move-operator names.

⚠ `branch-length-prior` is the new one.  Declaring it on BOTH
`exponentialBranchLengthPrior` and every genealogy term closes the live bug **as a side
effect of the declaration** --- which is the test that the mechanism is the right one.

## 4. What stays separate --- and why

**(A) Single-claim validity checks.**  Not clashes: they inspect ONE claim for
well-formedness.  (i) slot KIND mismatch (declared kind != canonical kind); (ii) an
override naming a factor nothing consumes, so it is silently dead.  Same pass, separate
functions, because a conflict fold structurally cannot express them.

**(B) ⛔ The `supersedes` relation --- a DIFFERENT relation, and the one that must not be
conflated with ownership.**  Electric Monk does not CLAIM the indel-rate prior; it makes
it VACUOUS.  The two claim DIFFERENT resources (`indel-factor` vs `indel-rate-prior`), so
no clash fold can ever see it.  It needs its own declared field:

```ts
readonly supersedes?: readonly ResourceName[];
```

★ MEASURED, and this is why the distinction is load-bearing: `--mixfrag --sample-indel`
exits 0 with empty stderr --- it COMPOSES, and is gated byte-identical (Tranche-0).
MixFrag claims `indel-factor` but supersedes NOTHING, because it still USES lambda/mu.
A blanket `ownsIndel => refuse --sample-indel` would be a REGRESSION.  `factor-registry.ts:449-453`
already documents exactly this distinction in prose; `supersedes` makes it declarative.

There are **14** hand-written pairwise refusals of this shape today (3 TS + 11 Rust).

**(C) Two call sites.**  Different INPUTS (descriptors+opts vs terms) and different
timing; not different mechanisms.  They share the vocabulary, the fold and the messages.

## 5. Measured costs

| | |
|---|---|
| refusal register rows | **217** total; `composition-guard` class **7**; ownership-CLASH shape **1**; supersedes shape **2** ⇒ message churn is tiny |
| code | ~20 lines of fold replacing ~120 across 5 functions |
| declarations to add | `claims` on ~19 descriptors (13 declare `ownsTreePrior`, 6 `ownsIndel`) |
| behaviour change in increment 1 | ONE: `--time-tree --bl-prior-rate` starts refusing (currently silently wrong) |

## 6. Increments

1. **Ownership registry.**  `claims` + one fold + two projections; fold in all six;
   declare `branch-length-prior`.  Behaviour change confined to the one live bug.
2. **`supersedes`.**  Convert the 14 pairwise refusals ONE AT A TIME with each existing
   message PINNED, since a mis-classified supersession is a behaviour change.
3. **Spec amendment + `--bl-prior-rate` default flip** (`doc/proposals/decouple-indel-and-branch-length-hyperparameters.md`),
   independent of 1 and 2.

## 7. Open questions

- Should `claims` REPLACE `ownsSubstitution`/`ownsIndel`/`exclusiveGroup` outright, or be
  derived from them for one release?  Replacing is cleaner; deriving is a smaller diff.
  Recommend replacing, with a census test pinning the derived-vs-declared equality at the
  moment of the switch (the `owner_caps_match_plugin_registry` precedent).
- The Rust side has its own copies (`OWNER_CAPS`, `commands/mcmc.rs` refusals).  Increment 1
  is TS-only; the Rust mirror is its own increment, and `owner_caps_match_plugin_registry`
  already cross-checks the two registries, so it is the natural place to extend.
