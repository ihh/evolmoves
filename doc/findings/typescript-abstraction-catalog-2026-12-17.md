# The TypeScript abstraction catalogue — pass 1

**Purpose.** A comprehension audit of the TypeScript, on its own terms. What abstract structures
are in it, what polymorphism they provide, who implements and consumes them.

⛔ **This document makes NO claim about Rust.** That comparison is step 2 and is deliberately not
started, so that the catalogue is a record of what exists rather than a list of what I happened to
notice was missing.

## Method, and why it is reading and not grepping

Greps were used to build the *reading list* — to find every file that declares an interface, an
`implements` clause, or a registry — not to substitute for reading it. The distinction matters
because this project has already recorded that reading-based audits over-state coverage (a previous
pass found 17 of 17 "Rust already covers this" claims overstated, four covering nothing), and
because my first attempt at a mechanical slot comparison returned zero for TypeScript — I had
matched the wrong field name, and a silent zero reads exactly like "nothing missing."

## Coverage of this pass — stated so the gaps are visible

| area | status |
|---|---|
| `ts/priors.ts` (1356 lines) | **read in full** — the core |
| `ts/moves/` (descriptor, registry, core-moves, move) | read |
| `ts/plugin-registry.ts`, `ts/factor-registry.ts`, `ts/timetree/tree-prior-registry.ts` | read |
| `ts/options-spec.ts`, `ts/evolbrew/manifest-builder.ts`, `ts/output-renderers.ts` | read |
| `ts/mcmc-runner.ts` (5265), `ts/mcmc.ts` (3090) | **declarations surveyed, bodies NOT read** |
| `ts/substmodels/` (31), `ts/timetree/` (20), `ts/cluster/` (24) | **import-measured as implementors** (§M6); individual models unread |
| `ts/io/`, `ts/fsa/`, `ts/ledger/`, `ts/cache/` | **sampled** — seams found are in §K; not exhausted |
| `ts/wasm/`, `ts/webgpu/`, `web/src/` | **seams read** (§M4, §M5); panel/dispatcher bodies unread |

Estate size: **437 files, ~127,000 lines** excluding tests. This pass covers the abstraction-defining
core; the unread areas are mostly *implementors* of what is catalogued here, but that is an
expectation, not a measurement, and pass 2 must check it.

---

## A. State: named slots and their codecs

**A1. `StateSlot { kind, value }` + the codec registry.** A term's sampled state is not a field on a
struct; it is an entry in `ChainState.extra: Map<string, StateSlot>`, keyed by slot name. The `kind`
tag names a codec in `SLOT_CODECS`, registered through `registerSlotCodec(kind, codec)`, which
*throws* on a duplicate registration. Four built-in kinds: `RealArray`, `IntegerArray`, `StringMap`,
`RealMap`.

**A2. `serializeExtra` / `deserializeExtra` — the generic round-trip.** These walk *whatever is in
the map*, in **sorted slot-name order**, dispatching each value to its codec. They know nothing
about any particular term. The sorting is deliberate and documented: a checkpoint's bytes (and any
digest over them) must be a function of content, not of `Map` insertion order. The `StringMap` and
`RealMap` codecs sort their keys internally for the same reason.

★ The consequence is the thing worth naming: **a new plugin's state round-trips through checkpoint,
resume and the ledger with zero code written anywhere outside that plugin.**

**A3. `ChainState { history, extra }`** — the whole chain state, passed to every pure function.

**A4. `CollectionState { families, globalExtra }` + `mergedExtra`.** Hierarchical linkage: a slot is
scoped `'global'` (one copy, read by every family's target, so a shared prior is counted once) or
`'perFamily'`. Default is per-family, so single-family runs are unaffected; with no global slots
`mergedExtra` returns the family map **by reference**, making a 1-family collection byte-identical
to the ordinary path. A slot declared in both scopes throws.

**A5. `TKF92_SLOT_SPECS` — the canonical parameter-slot registry.** Separate from the codec
registry. It maps a canonical slot name to how `tkf92ParamsFromState` folds that slot's value into
the assembled model parameters. A term that samples e.g. a GTR frequency vector simply *declares the
canonical slot name* in its `stateSchema`; the likelihood reads it. This replaced an earlier
`paramsOverlay` method whose semantics were order-dependent last-writer-wins.

## B. The term abstraction

**B1. `LogTargetTerm`.** The central abstraction: a *stateless model definition* contributing
additively to the log target. Roughly twenty members, each a declaration rather than a behaviour:

- `name`, `stateSchema[]` (slotName, kind, scope), `logProb(state)`
- `operators[]`, `collectionOperators?[]`
- `requiredConstraints: Partial<TreeConstraints>`
- `sampleInitial(rng, partial)`, `sampleHistoryComponents?(…)`
- declarative flags: `providesTimeCalibration?`, `ownsTreePrior?`, `clockHyper?`
- seams: `logProbDecomposed?`, `attachmentPolicy?`, `onHistoryProposed?`,
  `realignDecoupledFactors?`, `proposeRealignAnchors?`, `isValidHistory?`,
  `likelihoodFactorOverrides?`, `moveWeightOverrides?`, `multiFamilyLatentLogProb?`

Every optional member is documented with the invariant *"absent on every term ⇒ the moves are
bit-identical"*, so the framework grows by addition without re-baselining.

**B2. Likelihood-factor override registry.** A term may *replace* a piece of the data likelihood —
`'substitution-felsenstein'` or `'indel-pairhmm'` — by registering an override. At most one term may
own a factor. An override returns the **untempered** value and the likelihood applies the
temperature outside.

**B3. `factorOverrideTerm(opts)`** — the blessed constructor for the common "own a factor, sample
nothing" plugin, replacing hand-rolled boilerplate.

**B4. Type-narrowing predicates.** `isStateful`, `isFactorOverriding`, `isMoveWeighting`,
`isDecomposable`, `isHistoryHooking`, and the companion marker interfaces (`FactorOverridingTerm`,
`MoveWeightingTerm`, `DecomposableTerm`). Capability is *detected*, not hard-coded per plugin name.

**B5. The ownership-validator family — run at chain start, each a loud throw.**
`validateCanonicalSlotOwnership` (no two terms own a canonical slot; declared `kind` must match the
registry), `validateLikelihoodOverrideOwnership` (one owner per factor — and an override naming an
*unrecognised* factor is rejected too, because an override nothing consumes is silently dead),
`validateMoveWeightOverrideOwnership`, `validateTreePriorOwnership` (so two genealogy priors cannot
silently double-count), `validateCalibrationMandate`.

★ This family is itself an abstraction: **composition errors are caught declaratively at startup by
reading what terms declare**, rather than producing a plausible wrong answer at run time.

## C. Moves, operators, and compatibility-by-default

**C1. `Operator`** — `name`, `constraints: MoveConstraints`, `effectClass?`, `weight?`,
`kind?: 'mh' | 'gibbs'`, `propose(state, rng, params?)`, `adapt?(args)`. A `'gibbs'` operator is
accepted deterministically and its `logHR` ignored. `Move extends Operator`. **87 implementors.**

**C2. `CollectionOperator`** — proposes a shared global parameter by pooling sufficient statistics
across *all* families; accepted through one DB-validated global Metropolis step, so correctness is
inherited however approximate the pooled proposal is.

**C3. The adaptation protocol.** `adapt?(OperatorAdaptArgs)` with `acceptanceRate` measured *since
the previous call*, `iter`, `isBurnIn`. The runner calls it on a fixed cadence during burn-in and
stops afterwards, to preserve detailed balance. Operators own their own step sizes.

**C4. `EFFECT_CLASSES` — a runtime tuple from which the `EffectClass` type is derived.** One source
of truth: the tuple and the union cannot drift. Six classes: topology, branchLength, alignment,
param, ordering, partition.

**C5. `TreeConstraints` + `MoveConstraints.preserves` — admissibility as a computation.** A state
carries structural properties (`ultrametric`, `tipDated`, `fixedTotalBranchLength`, `fixedTopology`,
`derivedBranchLengths`); a move declares which it preserves; **a move is admissible iff every
constraint the state requires is in `preserves`**. The stated design driver is that composition
guards include a new move *automatically* instead of each guard hand-listing move names.

**C6. `MoveDescriptor` + `moveRegistry`** — ~25 declarative fields per move: `samples`/`preserves`
(effect classes), `kind`, `cost` (asymptotic profile), `db` status, `modes`, `chainTypes`,
`defaultOn`/`defaultWeight`, `specRef` into the LaTeX, `policyDeps`, `canPreserveAlignment`,
`whenToEnable`, `fixes`, and `compat: MoveCompatRule[]` where each rule is a **predicate** over a
compatibility context with a severity and a human reason. Described as *the single source the move
matrix, the UI grey-out and the CLI reject all read*. `coreDescriptor` and `paramSlideDescriptor` are
factories that generate descriptors.

**C7. Derived move sets with a completeness test.** Base sets are authored
(`MODE1_TOPOLOGY_MOVES`, `ALIGNMENT_MOVES`, …) and composite sets are **derived by spread**
(`FIXED_ALIGNMENT_DISABLED_MOVES`, `ELECTRIC_MONK_DISABLED_MOVES`, `TOPOLOGY_MOVES`), with a
`mode2-move-guards` test asserting the classification covers every builtin move — the comment names
`tkfdpTopology` as the move that was once silently missed.

**C8. Global policies.** `GlobalPolicyKey` + `PolicyDep` with an `activeWhen` predicate, so a knob
surfaces in the UI only when it actually bites (β only under likelihood-weighted attachment).

## D. Plugin description — one descriptor, many consumers

**D1. `PluginDescriptor`** (~28 fields): CLI integration (`flagKey`, `cliFlag`, `exclusiveGroup(s)`,
`impliesTimeTree`, `requiredOptionKeys`, `conflictsWith`, `disablesMoves`, `optionMasters`),
presentation (`displayName`, `description`, `doc`, `priority`), and inference description
(`parameters: ParameterDescriptor[]`, `outputs: OutputType[]`, `operators`,
`requiresLeafAnnotations`, `intrinsicSampling`).

**D2. Specialisations.** `FactorPluginDescriptor extends PluginDescriptor` (+ `factorComposition`,
`ownsSubstitution`/`ownsIndel`) in `factorPluginRegistry`, with `checkFactorExclusivity` replacing
scattered per-plugin "mutually exclusive with X||Y||Z" lists. `TreePriorDescriptor extends
PluginDescriptor` (+ a lazy `build`) in `treePriorRegistry`, with `selectTreePrior(opts)` replacing
a per-prior `if/else` chain. ⇒ **adding a tree prior is a registry entry, not scattered CLI edits.**

**D3. `ParameterDescriptor.semanticType`** — `'real' | 'positive-real' | 'rate' | 'probability' |
'simplex' | 'matrix' | 'count'`. A *statistical* type, not a storage type.

**D4. `OutputType` — a closed, curated enum + `OUTPUT_TYPE_TABLE`.** Nine artifact types forming a
systematic grid ({site, node} × {label, quantity}, plus trajectory, coupling-matrix,
scalar-posterior, timed-tree, alignment). Each row maps type → file format → renderer → meaning.
The documented intent: *a plugin picks from the menu, it never names a widget or invents a type*, so
a handful of renderers cover the whole roadmap and the unit is a testable file format rather than a
"visualisation modality."

## E. Reporting

`ReportSource` (an `outputType`, a name, a label, and an `extract(sample)`) + `Renderer` +
`OUTPUT_RENDERERS: Map<OutputType, Renderer>`. Three renderers cover the grid by averaging over the
**trace**, not the final state. Adding a trace-rendering plugin is one builder; the driver loop is
generic.

## F. CLI and manifest

**F1. `OptionSpec` + `OPTION_SPECS` — 479 entries.** Each carries `command`, `key`, `cliFlag`,
`kind`, `group` (a UI heading), `help`, `mandatory`, `choices`, `default`, and **`manifestRole:
'binding' | 'non-binding' | 'tier-forcing'`** — whether the option binds a run's identity, which is
what the checkpoint fingerprint and the posted manifest read.

**F2. `RunManifest` + `buildRunManifest` + `validateComposition`.** A run is reducible to a
declarative manifest, replayable by `launch`, with composition validation producing structured
`CompositionViolation`s rather than ad-hoc errors.

## G. Terms as data — the worker boundary

`LogTargetTermSpec` + `term-codec` + `BuildTermContext`: a term is serialisable to a tagged spec and
rebuilt on the other side of a worker boundary. This is what lets replica rungs and multi-family
workers carry plugin terms at all.

## H. Numerical polymorphism

| abstraction | implementors | what it buys |
|---|---|---|
| `RateMatrix` | `DenseRateMatrix`, `BlockyRateMatrix`, `TabulatedRateMatrix` | a mixture is a matrix; `expBlocks()` keeps block-diagonals sparse |
| `PairHMM` | `SmidePairHMM`, `TriadHMM` | one Forward/traceback framework over both |
| `AlignmentEnvelope` | Full, Coord, Banded, Local, StatePath | DP search-space restriction as a parameter |
| `SmideForwardLike` | **5** (TS full, TS linear-space, WASM, WebGPU, …) | the same Forward interface across every compute tier, with an optional `free()` for explicitly-managed buffers |
| `AlphabetMapping` / `ObservedFunction` | incl. `LatentAlphabetMapping` | latent-state expansion (covarion/compound alphabets) without the kernel knowing |

## I. Tempering as named axes

`TKF92Params.temperatures: Map<string, Real>` — tempering axes are *named* and open
(`'sub'`, `'indel'`, plugin-defined like `'coup'`), with a documented lookup order falling back to
legacy fields. `LogTargetTerm.logProbDecomposed` returns a per-axis breakdown and
`sumTermLogProbsTempered` applies `1/T_axis` per axis, in **sorted axis order** for reproducibility.
A term without the method contributes one scalar at the default axis.

## J. Other registries and ports

- `LEAF_ANNOTATION_SPECS` + `registerLeafAnnotationKind` — per-leaf data kinds (dates, demes, traits)
- `StoragePort` with 3 implementors (in-memory, SQLite, DynamoDB) — the ledger's persistence seam
- `ProposalReadyModel` + `proposalModelRegistry`
- `ColumnCache<V>`, `PairLikelihoodCache` — caching as an interface
- `RunHost` — the MCP/agent execution seam

## K. Seams found in the "unread" directories (sampled, not exhausted)

**K1. `FSAPipelineBackend`** (`ts/fsa/pipeline.ts`) — the warm-start pipeline's compute backend as a
record of functions (`pairPosteriors`, `sequenceAnnealing`, `distancesFromMSA`, `bionj`,
`fitchPresence`), with an **optional** accelerated member (`pairViterbi?`) whose absence falls back
to the TypeScript reference. A backend is data, swapped wholesale; `defaultFsaBackend` is one value.

**K2. `CovariationModel` + `BlockScorer`** (`ts/cluster/covariation-model.ts`) — a two-level seam.
The model declares `name` and **`maxBlockSize`** (cap-2 Potts: 2; a latent dynamic field: `Infinity`)
and `prepare(history, ctx, opts)` returns a `BlockScorer` bound to one (history, params, coupling
field) exposing `singletonLogLik`, `blockLogLik`, `couplingExcess`. ★ This is what lets one sampler
drive both the capped and uncapped covariation models: **the sampler caps at `min(prior cap, model
cap)`** rather than knowing which model it has.

**K3. `KernelCacheHandle` + the cache registry** (`ts/cache/cache-registry.ts`) — every kernel cache
registers a named handle (`reset()`, `size()`, optional `stats()`), module-qualified
(`felsenstein.expByParams`). Caches become centrally enumerable and resettable instead of each being
a private module variable someone must remember.

**K4. `ExecMode<T extends LedgerTier>` — a phantom-branded type witness** (`ts/ledger/exec-mode.ts`).
The most type-level abstraction in the codebase. `ExecMode<'wasm-f64'>` and `ExecMode<'gpu-f32'>` are
mutually non-assignable and obtainable *only* from `bitExactMode()` / `acceleratedMode()`, which also
configure the backend so the tag is truthful. A result is wrapped as `TaggedRun<T, R>` and the
ledger's `tier` field is **derived from the type, never free-form**. Its header states the design:
three independent layers meet at one concept — the constructor configures honestly, the type gate
prevents signing anything else, and an empirical determinism harness proves the claim.

⚠ **A negative finding, recorded so pass 2 does not look for a seam that was never there:** the
interop export writers (`ts/io/writers.ts` — BEAST log, TreeAnnotator Nexus, BAli-Phy MAP, MrBayes
`.t`/`.p`, Newick) are **plain per-format functions, not a registry**. The registry-backed output
path is the `OutputType` → renderer table (D4/E); these interop writers sit outside it.

## L. Abstractions that are NOT polymorphism — pass 2

Polymorphism was the starting point and it is not the whole of it. Re-reading for *clean
abstractions regardless of shape* turns up a second family: disciplines made structural, algebras,
canonicalisations, and named invariants.

**L1. Branded types that turn a convention into a compile error.** Three, each nominal (obtainable
only from a blessed constructor):

- **`ForkedRng`** (`ts/rng.ts`) — the sharpest. `forkRng` consumes exactly one parent draw to seed a
  fresh independent stream. A function declaring its parameter as `ForkedRng` **cannot be handed the
  shared master stream**, because a plain `RandomNumberGenerator` is not assignable to it. ⇒ the
  async-RNG-interleaving hazard — two concurrent operations drawing from one stream, so the draw
  *order* depends on microtask scheduling and differs across JS engines — becomes a **compile error
  at the call site** instead of a latent cross-engine nondeterminism bug. "Fork before an async RNG
  consumer" stops being a convention somebody must remember.
- **`BranchKey`** — a branded packed integer (`min·2²⁶+max`), so `(i,j)` and `(j,i)` are the same
  value by construction and an unbranded number cannot be passed as one.
- **`ExecMode<T>`** — §K4.

**L2. The single-acceptance kernel.** `MoveProposal` + `kernelAccept`. A move computes its proposed
history and its *full* log-Hastings ratio, and draws its accept randomness **at the same stream
position** the old in-move accept used — but it does **not decide acceptance**. One function makes
the single decision, composing any extra Hastings factor (the move-type selection ratio). The header
cites the spec: every move algorithm returns a history and a ratio, and *the kernel* does the one
acceptance. `kernelAccept` is PURE and draws no RNG. A structural reject leaves `acceptDraw`
undefined so no RNG is consumed at all — a zero-density reject and an unlucky draw stay
distinguishable. ★ A Gibbs move with a state-dependent selection ratio **throws** rather than being
silently composed: the abstraction refuses the case it cannot handle correctly.

**L3. An algebra of history edits.** `AddBranch`, `DeleteBranch`, `SplitBranch`, `MergeBranches`,
`MakeSubtree`, `MakePairGuide`, `BuildMSA` — every topology and alignment move is *composed from
these*, rather than editing the history structure itself.

**L4. An alignment algebra, applied systematically.** `PairwiseAlignment.transpose()` and
`.compose()` give alignments a category-like structure (the spec writes `a^T` and `a ∘ b`). What
makes it an abstraction rather than two methods is that **orientation is carried consistently
through every object that has one**: `transposeSmideHMM`, `transposeSmideEnvelope`,
`transposePairHMMParams`, `TransposeSmideStatePath`. A branch can be scored in either direction
because every participating object knows how to flip.

**L5. Canonical content hashing — identity separated from representation.**
`ts/cache/canonical-hash.ts`: `canonicalizeTree` assigns ids 1, 2, 3… in a fixed traversal order, so
**the project's `Node` numbering becomes irrelevant to every downstream hash**. Then `columnDataHash`
and `treeHash` are content-addressed, and `contentKeyedEdgePeel` / `contentKeyedWholeTreePeel` memoise
on content. Two structurally identical computations share a cache entry whatever the node ids. The
tree hash is deliberately **bit-exact** on branch lengths (quantised cross-tree caching is named as
not-yet-done rather than approximated).

**L6. The deterministic-math seam.** Every transcendental goes through `Util.*` → `detmath` → the
WASM libm, so native and browser compute the same bits. ⇒ **a lint rule forbids calling
`Math.{exp,log,log1p,expm1,pow}` or `detmath.*` directly.** The convention is enforced by a tool, not
by review.

**L7. The kernel reproducibility firewall.** The kernel is a pure function of (manifest, checkpoint):
no environment variables, wall-clock, filesystem or ambient randomness reaches a kernel move —
enforced by a guard test, not by discipline.

**L8. Copy-on-first-write state.** `applyHistoryProposedHooks` never mutates the old extra map, and
when no term patches anything it returns **the same reference** — so the no-op path allocates
nothing and is bit-identical.

**L9. Named invariants — concepts that were given a name and are then cited.** These are abstractions
in the sense that matters most here: a piece of reasoning compressed into a term the code can refer
to. Counted across the source: **augmented-MH (18), dimension-matching (14), the reverse-E-step
firewall (11), matched-reverse (10), the support-restriction lemma (7), diminishing adaptation (5),
copy-on-first-write (2)**, plus the kernel and reproducibility firewalls. A new move does not
re-derive why its Hastings ratio is correct; it names which lemma it rests on.

**L10. Canonical ordering as a global rule.** Not one function but one *rule* applied everywhere an
order could leak into bytes or draws: sorted slot names in `serializeExtra`, sorted keys in the
`StringMap`/`RealMap` codecs, sorted axes in `sumTermLogProbsTempered`, canonical child order in the
directed topology, canonical enumeration anywhere an RNG indexes a set. The stated reason is
constant: a serialized artifact or an RNG draw must be a function of CONTENT, never of insertion
history.

## M. Structural abstractions found on the second reading

**M1. The proposal / target separation.** *"The MCMC PROPOSAL always uses the cheap base TKF92
model; the accept/reject uses the pluggable target, so every move's Hastings ratio carries the extra
`π*/π_base` factor automatically — no separate multiplier, the kernels evaluate `π*` directly."*
⇒ an arbitrarily expensive or exotic target can be installed **without touching a single move
kernel**, and correctness is inherited rather than re-argued per move.

**M2. A declared mathematical property unlocks a framework optimisation.** `PluggableFinalTarget`
accepts *either* a wholesale `substitutionLogL` *or* `columnLogProb` + `perColumnCacheable`. If the
plugin declares its substitution factor column-factorizable, the **runner** drives the column loop
and wraps it in the cross-evaluation memo; the plugin writes only the per-column function. ⚠ And the
contract is stated precisely — `columnLogProb` must be pure in (sub-model, tree, branches,
leaf-residue pattern), because the memo key omits `extra`, so a state-dependent implementation would
serve stale values and must use the wholesale form instead. **The plugin declares a property; the
framework supplies the consequence.**

**M3. A SECOND slot registry, for system-owned tree state.** `TREE_STATE_SLOT_SPECS`
(`ts/tree-state.ts`) explicitly mirrors `TKF92_SLOT_SPECS`, generalised from model parameters to
tree state. Two consequences worth naming:

- **Slot ownership is a two-tier namespace.** `'tree.branchLengths'` / `'tree.nodeTimes'` /
  `'tree.clockRates'` are **system-owned** — the runner manages their lifecycle and
  `validateCanonicalSlotOwnership` deliberately does *not* apply, because that validator is for
  term-owned slots.
- **The tree parameterisation is derived from which slots are present, not from a mode flag.**
  `isTimeTreeMode(extra)` is `extra.has('tree.nodeTimes') && extra.has('tree.clockRates')`;
  `branchLengthsFromState` assembles the map from whichever representation is live;
  `validateTreeStateMode` enforces that the two are mutually exclusive. Free-branch-lengths and
  dated-time-tree are not an enum the code switches on — they are two *shapes of the same state map*.

**M4. The compute tier as a consulted policy.** A `gpu-policy` module holds the policy and per-kernel
predicates (`forwardGpuEnabled`, `felsensteinGpuEnabled`, `triadGapGpuEnabled`), and tier-dispatching
entry points share an `*Auto` naming convention (`holmesRubinEStepAuto`, `pairViterbiAuto`,
`initialAlignmentPipelineAuto`, `forwardBackwardLinearSpaceAuto`, `holmesRubinGtrMixtureEStepAuto`).
Which tier runs is a policy question answered in one place per kernel, not a scattered conditional —
and it is what `ExecMode` (§K4) can configure honestly.

**M5. One descriptor, many consumers — measured, not assumed.** `web/src/panels/model-helpers.ts`
imports `moveRegistry`, `MoveDescriptor`, `MoveCompatContext`, `GLOBAL_POLICIES` and
`exclusiveGroupsOf` **directly from `ts/`**, and states that everything in it is derived from
`registry.json` plus the option spec, so the Sampler panel renders *"with no hand-edited list"*. The
same descriptors drive the CLI's refusals, the manifest builder's composition validation and the
UI's grey-out.

**M6. The implementor directories are, as expected, implementors — now measured rather than assumed.**
**22 of 31** files in `ts/substmodels/` and **17 of 20** in `ts/timetree/` import from `ts/priors.ts`,
using `LogTargetTerm` (16), `ChainState` (14), `EffectClass` (14), `Operator` (11) and
`LikelihoodFactorOverride` (9). ⇒ those directories mostly *instantiate* the catalogued abstractions
rather than introducing new ones — with `CovariationModel`/`BlockScorer` (§K2) the notable exception.

## N. The guard-test house style — a convention turned into a build failure

Not an interface, but one of the most characteristic abstractions in the project, and it names
itself: `cache-registry-guard`'s header calls it *"the house style of `kernel-firewall-guard` /
`resume-safety-guard`"*, and `test-tier-partition`'s header states the idea outright —
**"THE TEST-TIER PARTITION, as an assertion instead of as prose."**

**The shape.** A test takes a property that would otherwise live in a doc comment, derives the
POPULATION it should hold over (by scanning source text or the filesystem), and requires every member
either to satisfy it or to be a DECLARED exemption carrying a reason. The property stops being a
review item and becomes a build failure.

**Members, by what each enforces:**

| guard | the property it converts into a failure |
|---|---|
| `kernel-firewall-guard` | the MCMC kernel reads **no ambient input** — no env var, clock, filesystem or ambient randomness |
| `detmath-seam-guard` | **no native transcendental**: every `exp`/`log`/`expm1`/`pow` goes through the `Util.*` seam |
| `cache-registry-guard` | **no hidden global cache** — a module-scope cache-named `Map` must register, so it is flushable and observable |
| `felsenstein-order-invariance` | the substitution likelihood is a **pure function of content**, not of insertion order |
| `mcmc-resume-invariance` | straight-run == checkpoint+resume, **bit-identically, for every move type** |
| `mode2-move-guards` | the move classification **covers every builtin move** (the comment names `tkfdpTopology` as the one once missed) |
| `test-tier-partition` | the three jest tiers **exactly partition** the estate — no overlap, no gap |
| `factor-composition` | the derived `conflictsWith` / `disablesMoves` still follow from **the one declarative bit** |
| `golden-cell-argv` | a deliberate cross-tier mirror **has not drifted** from its original |

**★ The exemption discipline is what makes these honest.** `cache-registry-guard` does not simply
assert; it enumerates what is exempt and why — `WeakMap` (keyed by object identity, so it cannot
return a wrong value for different content, and it self-GCs), populated-once registries (stable
lookups, never stale), function-local caches (per-invocation, not a global singleton). An exemption
is a named case with a reason, never a blanket.

**N2. The census variant.** The same idea with a hand-written declaration on one side:
`refusal-register`, `stat-successor-register`, `unit-census` each pair a hand-authored table with a
population DERIVED from the filesystem or the source, compared **as sets in both directions** —
missing *and* stale — plus hand-written `STATED_COUNTS` that the test re-derives exactly. ⇒ a row
cannot be added silently, a row cannot outlive its subject, and a published figure cannot drift from
the thing it counts.

⚠ Measured: **172** of the 564 test files read source or the filesystem as their subject, so this is
a pervasive style rather than a handful of special cases.

## O. Declared properties ABOUT a move, not just its behaviour

`MoveDescriptor` carries facts about a move that are usually left in prose or in someone's head.
Each is a declaration a consumer can act on.

**O1. `specRef` — the code↔spec correspondence as data.** ✔ **20** moves carry
`specRef: '\\secref{alignsubtree}'` and the like, naming the LaTeX section that specifies them.
Since `doc/tex/main.tex` is the definitive specification, this makes "which part of the spec does
this implement" a machine-readable link rather than a comment.

**O2. `DbStatus` — the VALIDATION EVIDENCE a move rests on**, declared per move:
`'gibbs-exact' | 'db-validated' | 'sbc-validated' | 'experimental'`. The kind of correctness
argument behind a move is a field, so a UI or a reviewer can ask "what is this move's evidence?"
without reading its tests. ⚠ `coreDescriptor` defaults it to `'db-validated'`, so most rows inherit
rather than state it — worth noting, since an inherited claim is weaker than a declared one.

**O3. `MoveCost` — asymptotic complexity as structured data**, not a comment:
`total` (total work, e.g. `'T·L·B'`), **`span`** (the parallel depth — *what cannot be
parallelised*, e.g. `'log L'` for an associative scan), `memory`, and a scannable
`class: 'cheap' | 'moderate' | 'expensive'`. ★ The `span` field is the forward-looking one: it is
exactly the quantity a GPU or vectorised port needs, recorded at the point the move is declared.

**O4. `MoveClass = EffectClass` — a deliberate non-duplication, stated as such.** The effort-
allocation bucket is *the same taxonomy* as the runtime effect class, "NOT a parallel one", and a
move's class defaults to its primary effect `samples[0]`. The comment exists because the obvious
thing — a second, UI-facing taxonomy — is what they chose against.

## P. The refusal / deferral taxonomy — the one neither of us named

A whole abstraction for **how the system declines to do something**. I had not looked for this
category at all, and it is among the most developed things in the codebase.

**P1. `DEFERRED-BY-NAME` — a pervasive discipline, not a phrase.** ✔ MEASURED: **118** occurrences
across `ts/`. The rule it encodes: when something is not implemented, **refuse by name, saying what
is missing** — never fail silently, never pretend, never produce a plausible wrong answer. A
deferral is a first-class, greppable artifact.

**P2. The refusal TAXONOMY** (`ts/refusal-register.ts`). `RefusalClass` has nine members (`port`,
`mirrored-refusal`, `composition-guard`, `dropped-because`, `precondition`, `argument-validation`,
`error-propagation`, `native-only-tooling`, `internal-invariant`). What makes it an abstraction
rather than an enum:

- **`CLASS_DISPOSITION` — what each class *means*, written once.** The disposition lives with the
  class, not paraphrased per row.
- **`CLASSES_OWING_PROSE` — only 4 of the 9 owe a per-row reason.** The other five are disposed of
  *by their class alone*, on the stated grounds that a per-row paraphrase of "this wraps an IO
  error" forty-three times is the placeholder text that makes a register worse than absent. ⇒ the
  taxonomy decides where explanation is owed.
- **`W6B_NOT_APPLICABLE` — a sentinel exempt from the prose-length floor**, because it is the most
  informative value the field can hold and padding it into a sentence would turn a check into noise.
  ⚠ And the test asserts the sentinel is **actually used**, so the exemption cannot become a silent
  hole — and that it never appears on a capability-gap row, which by definition has a disposition.
- **`UNSIZED_PORT_ROWS` — an escape hatch that must name the NEXT ACTION**, kept honest only by
  being rare. Its single current entry says the refusal *could not be made to fire*, records what
  was measured, and ends "a size before that would be a guess."

**P3. ★★ The sharpest mechanism in the file: a missing union member as the enforcement.**
`permanent-narrowing` is **absent from `RefusalClass` BY DIRECTIVE, not by oversight**. The comment
states the consequence: *"Adding a member here is a visible edit to a union type — which is what a
request for an owner exception should look like."*

⇒ a permanent capability narrowing cannot be slipped into a data file as a row. It requires changing
a TYPE, in a diff someone reviews. **The policy is enforced by the shape of the type system rather
than by a rule anybody has to remember.** This is the same instinct as `ForkedRng` (§L1) and the
guard house style (§N), applied to project governance rather than to code.

## Q. The named architectural principles, and one abstraction DESIGNED but not yet built

The project's own design records name the principles behind the code. These are abstractions in the
strongest sense: a stated goal that many individual mechanisms serve.

**Q1. "Compatibility by default"** (`doc/plans/compatibility-by-default.md`, 2026-06-29). The
organising principle behind §C. Its diagnosis: features are **cross-cutting** (a plugin touches
factor ownership, slot scope, tempering and move effect at once) but their interactions were
*discovered one pair at a time and patched at the point of collision* — O(n²) hand-pairing nobody
pays in full. ⇒ the goal: **adding a feature should compose, or fail loudly at build/chain-start,
never silently mis-run at runtime.**

It names three failure modes, which is what makes it operational rather than aspirational:
1. **hand-maintained lists go stale** — and it names a live example it had just found
   (`TOPOLOGY_MOVES` omitting `tkfdpTopology`);
2. **silent failure** — `moveWeights[mk] = 0` gives no signal when the list is incomplete; the chain
   just runs a subtly wrong sampler. *Contrast a `throw` at chain start.*
3. **the pluggable surface is invisible to the guards** — built-in-move guards key off static
   name-sets, and **term operators bypass them entirely**.

⇒ `EffectClass`, `TreeConstraints`/`preserves`, the derived move sets and the completeness test are
all instruments of this one principle.

**Q2. ★★ The centralised ownership registry — DESIGNED, MEASURED, and deferred to Rust by
directive.** (`doc/proposals/centralized-ownership-registry.md`.) Owner's direction, 2026-12-15:
*"it seems odd to me that each situation where there's something that plugins can claim ownership
over is being tested separately … plugins currently register CLI arguments, so they also should be
able to register ownership."*

The measured diagnosis: ownership is declared in **two different places depending on the resource**
(`ownsSubstitution`/`ownsIndel` on the registry descriptor; `ownsTreePrior` on the runtime term) and
one resource — *who supplies the branch-length prior* — is declared **nowhere**, which is why
`--time-tree --bl-prior-rate 10` triple-counted the same quantity on both tiers at exit 0. **Six
validators implement the same `Map<resource, claimant[]> → error-if-more-than-one` fold**, accreted
one per feature over three weeks, called from four sites.

The design: one `claims?: readonly ResourceName[]` on the descriptor (subsuming `ownsSubstitution`,
`ownsIndel`, `ownsTreePrior` **and** `exclusiveGroup` — and fixing the latter's inadequacy, since a
plugin owning two factors can name only one group); **one** `detectClashes` fold; two projections
into it (CLI-time from descriptors×flags, runner-start from terms) with `build()` stamping
`term.claims` so they cannot drift; per-resource message templates as **data**.

⚠ And it isolates a relation that must NOT be conflated with ownership: **`supersedes`**. Electric
Monk does not *claim* the indel-rate prior, it makes it *vacuous* — different resources, so no clash
fold can ever see it. ✔ MEASURED as load-bearing: `--mixfrag --sample-indel` composes and is gated
byte-identical, because MixFrag claims the indel factor but supersedes nothing (it still uses λ/μ);
a blanket "owns-indel ⇒ refuse --sample-indel" would be a regression. **14 hand-written pairwise
refusals of this shape exist today — 3 in TypeScript and 11 in Rust.**

⇒ This is not an abstraction to port. It is one TypeScript **identified and specified** and
deliberately left for Rust to build, since the TypeScript is being retired.

**Q2b. ✔ APPROVED and not yet built: `writes` — the move→slot relation.**
(`doc/proposals/rust-slot-scope-for-families.md`, approved by the owner 2026-12-15.)

TypeScript expresses global-vs-per-family slot scope through `splitTermsByLinkage`, which works
because **a TERM owns its slots**. The equivalent unit in a port whose moves are match arms is the
move arm, so the relation must be declared there. The approved shape: `writes: &[&str]` on each move
arm's descriptor, read by the linkage split, with a **census comparing the declared slot names
against the names the runner actually emits, in BOTH directions**, so a new or renamed slot fails.
⛔ A hand-maintained side table is explicitly refused, on the recorded grounds that this estate has
measured that shape drift 7 times out of 7.

Two further decisions in it that bind any plan:
- the collection is N states with **duplicated** global residents, which is exactly equivalent
  *provided the global move is the only writer of global slots* — and the `writes` declaration is
  what makes that checkable rather than hoped for;
- ⛔⛔ the shared prior enters the global accept as a **single difference, never summed over
  families** — counting it F times targets `globalPrior^F` and skews the stationary law. The port
  owes a gate that FAILS when it is summed.

**★ Q2 and Q2b are the same pattern, and the proposal says so**: *"a declaration attached to the
thing that does the work, read by one mechanism, census-checked against reality"* — and they should
land together rather than as two parallel inventions of it. ⚠ But they are **not the same relation**
and must not be merged into one field: ownership answers *"who supplies resource X"* (a clash is an
error), scope answers *"is slot X shared"* (a configuration choice). Collapsing them would recreate
the owns-indel-vs-indel-rate-prior granularity error that broke MixFrag.

**Q3. Context — a separate audit already queued.** `doc/plans/spec-vs-rust-audit.md` (owner-
requested 2026-12-12, not started) covers a *different* question: Rust-vs-LaTeX-spec violations, two
of which were found by chasing a performance gap rather than by reading the spec. Not this
catalogue's subject, but it should not be rediscovered as if new.

## R. The runner (`ts/mcmc-runner.ts`) — audited in full

### R1. One reattachment ENGINE, parameterised

**`reattachMTM` + `ReattachOpts`** (`:2798` / `:2895`). `ReattachOpts` is a bundle of orthogonal
axes — `realign`, `K` (length tries), `pendant`, `attach` (4-way), `dated?`, `batch?`, three
envelope flags. ✔ MEASURED: **10 of the 19 built-in core moves are parameterisations of this one
function** (pruneGraft(Align), nni(Align), slideNode(Align), reattachMtm, timeValidSlide(Mtm) route
through it directly; `batchReattach` via a 10-line delegator). ⇒ one DB-validated MTM acceptance
algebra, and the reductions (`N=1 carried` ⇒ `reattachMTM{K:1,likelihood}`; dated `N=1 uniform` ⇒
`timeValidSlide`) are correctness ANCHORS, not coincidences.

**`AttachmentProposal`** (`:435`) — a two-method interface pairing `sample()` with
`logHRContribution()`. ★ The pairing is the abstraction: an implementor that samples non-uniformly
must supply the matching reverse density, so correctness is LOCAL to the implementor. **4
implementors** (uniform, nn, distance-weighted, likelihood-weighted), **2 consumption sites**.

**The `Candidate` / wrapper algebra** (`:3305`, `:3311`, `:3403`, `:3332`) — a candidate is a length
tuple with its Jacobian-already-folded forward and reverse densities. `undatedWrapper` is the
free-branch-length coordinate; `makeDatedWrapper` is a factory bound to a state giving the
node-age × clock-rate coordinate. **`reattachWeight` is written once and is blind to which
coordinate produced the candidate.** ⇒ Mode-1 and Mode-2 share the entire MTM acceptance, and a new
coordinate is a new wrapper, not a new move.

**`InvariantAttachment`** (`:108`) — structurally `AttachmentPoint` MINUS `targetBranch`, existing so
the persistence predicates are a pure function of the INVARIANT attachment, never of a sampled
guide. ★ **A detailed-balance obligation encoded in a type signature**: reading a sampled quantity
in a direction-symmetric predicate becomes a type error. The discipline is precise — the pin-column
function deliberately does NOT take this type, with a note saying the pin set is state-dependent per
direction.

### R2. One accept for the alignment family

**`buildAlignProposal`** (`:2211`) — the single place an alignment-family proposal is finished: fire
the repair hook, fold `priorDelta + hookLogHR`, draw `acceptDraw` last. **4 call sites covering 6
move types.** The invariant licensing the sharing is stated: the neighbourhood-SELECTION probability
cancels because the topology is unchanged, "so every flavour shares this identical accept".

**The realign-DECOUPLING protocol** (`:2177`, `:2269`, `:4134`) — a plugin declares
`realignDecoupledFactors`; the framework strips exactly those overrides from the `TargetConfig`
handed to the kernel, fires `onHistoryProposed`, and takes the prior delta on the PATCHED extra so
the repair's proposal ratio and the patched prior cancel. **6 declaring plugins.** ⇒ a plugin owning
a coupling factor gets correct moving-alignment sampling by declaring one array. ⚠ The protocol is
FENCED, not assumed: two guards refuse the un-DB-validated composition, keyed on the DECLARED
capability rather than on an observed non-zero hook ratio.

**`RealignEnvProposers`** (`:2189`) — the PRESENCE of the triple is itself the signal switching the
repair from born-only re-draw to key-preserving relabel; because the hook consumes RNG the runner
enforces **at most one declaring term** and throws naming the count.

### R3. The three-valued reject contract, and no silent rejection

**`acceptDraw: undefined` = "no proposal, no RNG drawn"** (`:2062`, `rejectP` at `:2924`) — **16
sites**, 15 through one helper. ⇒ the RNG stream position is a function of what the move actually
did, which is what makes bit-exact resume possible at all.

**The `logHR` contract is genuinely three-valued** (`:4780`): `undefined` = structural skip,
`-Infinity` = genuine zero-density reject, **`NaN` = kernel bug**. The runner THROWS on NaN with
iteration and move context, because `log(rng()) < NaN` is always false and would silently reject and
bias the chain. Backed by a sibling rule: a kernel exception is **propagated, never swallowed as a
rejection**.

**Post-acceptance reversion is ONE rollback with TWO triggers** (`:4801`) — the length cap and
Extension G's history-validity predicate feed a single `_forcedReject` with one
`{currentLL, currentPrior}` rollback, explicitly so "a third post-acceptance reversion cannot
reintroduce the defect by forgetting to roll back". The comment records the measured bug it closes.

### R4. ★★ The SEVEN-CHANNEL snapshot/resume contract (`:960`, `:1605`)

Not a data bag: **seven independent save/restore channels, each with a declared absent-⇒-legacy
fallback, whose UNION is the bit-exactness claim.** Measured: `resumeIter`, `resumeRngCallCount`,
`resumeRngState` (exact MT position, takes precedence over replay), **`resumeMoveState` (per-op
`serializeState`/`restoreState`, keyed `${termName}.${op.name}`)**, **`resumeAdaptWindow`
(mid-window acceptance counters)**, `resumeLogLikelihood` (adopted only if it agrees to `1e-9`
relative, else the fresh value wins), `resumeExtra` (with a PARTIAL path that re-seeds only terms
whose declared slots are absent, so a full resume consumes no RNG). Plus `manifestHash`, a
run-identity stamp that makes resume REFUSE a checkpoint from a different run, and `traceRecords`, an
explicitly HOST-OWNED slot the runner never writes.

⇒ Enforced by `mcmc-resume-invariance.test.ts`, **13 cases** asserting straight-N == N/2 + resume-N/2
byte-identically. ★ Adaptation state is carried **per operator**, keyed by name — not as a field
group on a model struct.

**`CheckpointStore`** — a 2-method port with **3 adapters**, where the interface and the in-memory
adapter live in their own fs-free module *solely* so a static import cannot drag `fs` into a browser
bundle; the Node adapter is reached through a guarded lazy require with an `import type` edge only.

### R5. The dispatch and weighting spine

**`CoreMove` / `coreMoveRegistry`** (`moves/core-moves.ts:119`) — `{ descriptor, execute(ctx) }` in a
`Record<Exclude<MoveType,'termOperator'>, CoreMove>`: **19 entries, EXHAUSTIVE BY TYPE**, so adding a
`MoveType` without a registry entry is a compile error. Replaces an ~18-branch `else if` chain.
**`MoveExecContext`** is a 43-field capability bundle rebuilt once per iteration, of which **13
fields are typed `typeof <the real function>`** so an argument-order drift is a COMPILE error — and
it doubles as the import-cycle break.

**`MoveSelection` + `selectMove`** (`:4511`) — a tagged union over built-ins and plugin operators,
one cumulative-weight scan, so kernel moves and plugin moves share ONE proposal budget. The draw is
one `Uniform(0, Σw)` per iteration ⇒ selection is **state-independent**, which is exactly why
`kernelAccept`'s `extraLogHR` is 0 today and why it refuses to compose a non-zero ratio onto a Gibbs
move.

**The class×move product weight and its ORTHOGONALITY invariant** (`:4247`, `:4446`, `:5080`) —
`w_i = C_class · m_i`, where adaptation renormalises **per class to a fixed class total**, so the
adapter redistributes WITHIN a class and can never disturb the user's cross-class balance. Absent
`classWeights` ⇒ `w_i = m_i` bit-exactly.

**The diminishing-adaptation contract** (`:1186`) — `reweightMovesByESJD` compresses the
Roberts-Rosenthal validity argument into three parameters (decaying gain, per-step clamps, an
ergodicity floor applied by RESERVING floor mass before proportional distribution — the comment names
the naive ordering as the bug that hides). ★ `mixedAdaptScores` does not reimplement it: it returns a
SYNTHETIC score so the tested reweighter is reused verbatim. **Two adaptation regimes with
deliberately different freeze rules**, each justified in code: operator step sizes freeze after
burn-in ("validated only under burn-in freeze"); the move mix continues, justified by the
diminishing-adaptation argument.

### R6. Three "removed abstraction" disciplines

**No derived-state cache** (`:3975`) — recorded as a rule: there is no `currentParams` mirror and no
rebuild-on-accept invariant; `tkf92ParamsFromState` returns by identity as the zero-cost fast path
and everything re-derives from the live extra. ⇒ the sampled-parameter ↔ likelihood coupling cannot
go stale, because there is nothing to invalidate.

**β enters at ONE site** (`:3969`) — injected once as `temperatureSub = 1/β` so the existing
tempering axis carries it, making "substitution-only" and "universal" true BY CONSTRUCTION. The
comment records the previous shape (one multiplier at `evalLL`, reaching only 3 move arms, so a hot
rung had no single stationary law) and the runner refuses β combined with an explicit temperature.

**The boundary-clock inversion** (`:1455`, `:4650`) — `shouldStop` is "the ONLY caller-driven early
stop"; a wall-clock budget is converted at the BOUNDARY so the kernel reads no ambient time and its
trajectory is machine-independent. `cooperativeYield` is its necessary companion (an all-microtask
loop never drains the task queue, so a Stop message is never delivered), documented as consuming no
RNG. ⚠ The firewall guard exempts this file BY NAME as the run-orchestration tier, with the
exemption's scope written out.

**`traceStopESS`** — ONE function owns the whole convergence-stop decision (auto-burn-in cut, lugsail
logL ESS, lag-bounded structure ESS, frozen-quantity guard) behind a 4-valued metric selector, with
**3 consumers**: the single-chain stop, the replica cold chain, and the CLI report. ⇒ "has this
converged?" is answered identically in all three.

⚠ **Correction to my earlier assumption:** replica exchange and multi-family are NOT in this file.
What it contributes to them is `buildTargetConfig` (so the swap criterion scores the same
distribution the rungs sample), the three `final*` channels for per-rung continuity, and
`moveWeightAdaptCount0` so the adaptation gain keeps decaying across blocks instead of resetting.

## S. The move kernels (`ts/mcmc.ts`), `ts/cluster/`, `ts/fsa/`

### S1. The augmented-MH framework, as actual structure

**The sampler/density PAIR — 4 of them.** Each kernel is a matched pair: a stochastic sampler
returning `(draw, logProb)`, and a `log*Prob` that re-derives that density for a SUPPLIED draw.
`SamplePaths`/`logSampledPathsProb`, `SampleMidpoint`/`logSampledMidpointPathProb`,
`AlignNodes`/`logAlignNodesProb`, `SplitAndAlign`/`logSplitAndAlignProb`. The contract is an
**inverse identity** — the density must equal the number the sampler returned for its own draw — and
it is TESTED as such in four suites. ⇒ **every move's reverse density is the forward sampler's twin
called on the other frame**; no move re-derives a reverse density by hand. ★ The composition is
mirrored call-for-call: `logSplitAndAlignProb` = `logSampledMidpointPathProb` + `logAlignNodesProb`,
exactly as `SplitAndAlign` = `SampleMidpoint` + `AlignNodes`.

**The matched-reverse involution IS the peel/rewind pair** (`:1761` / `:2150`) — not ad hoc per move.
`AlignSubtreeRecordSplits` peels leaves off recording an auxiliary trajectory;
`AlignSubtreeRewindSplits` replays that list **in reverse index order**. Two PARALLEL `BranchPaths`
are maintained throughout — `sampledPaths` (the forward auxiliary, fed to the REVERSE density) and
`postRebuildPaths` (fed to the FORWARD one). ⇒ **the involution is a property of the data structure
(two path sets, one reversed list), not of each move's algebra.**

**`BranchPaths`** (`:117`) — the orientation algebra made structural: every path stored canonically
`lo→hi`, `get(anc,desc)` transposes on read and `set` normalises on write. ⇒ the orientation
convention is decided in exactly two methods and a move that re-roots a region is free. 4 consuming
modules.

**The envelope-coordinate proposer PAIR** `(proposeEnvCoords, logEnvCoordsProposalProb)` (`:2305`) —
an optional paired parameter folded in as `logQ(coords|h′) − logQ(coords|h)`, **both evaluated at the
same coords the forward drew**. 2 implementors: the spec default, and TKF-DP's pinned-pair built
per move from the live partition with its cancellation argument written in.

**`buildMinimalEnv` is a BUILDER, not a value** (`:2548`) — passed as a function so each direction
constructs its OWN envelope. ⛔ The comment states why a shared set is a DB violation: it would be
satisfied by construction forward while pinning a match the reverse cannot un-make, giving
`q(H′→H)=0` against a finite computed density. Companion: **`nearFarEndpoints`**, a
direction-INVARIANT topology query replacing an untrustworthy `l`/`n` labelling, 8 call sites, each
paired fwd/rev.

**Two DB firewall guards, deliberately ASYMMETRIC** (`:719`, `:1971`). The envelope-membership guard
returns `-∞` for a path that leaves the envelope — *"the scored density must be 0 for a path the
sampler cannot produce"*. The forward-underflow guard rejects when the FORWARD components are
non-finite and **explicitly does not catch a NaN from the target**, so a target NaN *"still surfaces
loudly as a real kernel bug rather than being masked"*. ★ **The asymmetry is the abstraction.**

**The three-sum association discipline** (`:1021`) — `logSub`, `logIndel` and `logTrait` accumulate
in SEPARATE canonical-order sums, combined only at the end, so the result is bit-identical to the
component functions. The comment records the measurement: a single interleaved accumulator differed
by ~1e-14 and was *"the align/topology/treeScale chain-logHR floor."*

⚠ **TWO HONEST FINDINGS OF DUPLICATION IN TYPESCRIPT ITSELF** — recorded so the port is not held to a
standard the original does not meet:
- **The `h₁/h₂/p₁/p₂` vocabulary is a NAMED INVARIANT, not a shared computation.** Three breakdown
  types name the same four roles with the same LaTeX symbols, and every kernel's accept is
  `(h₂−h₁) + (p₁−p₂) + (π′−π)` — but no function takes the four terms and returns the ratio. The
  arithmetic is retyped **three times**, and one copy is PINNED (*"Float expression preserved EXACTLY
  so the bit-identical golden still holds"*). The vocabulary travels; the arithmetic does not.
- **`PruneGraft` (`:1869`) is a FOURTH, older implementation** of `pruneGraftForward`'s algorithm
  with **zero production consumers** — 5 call sites, all tests and DB harnesses.

**`PGAForwardBreakdown`** (`:2475`) — a 17-field regraft forward-construction contract including the
`w_z` decomposition, so a multiple-try caller forms MTM weights without re-deriving the augmented
densities. **3 implementors + 1 dispatcher.** ⇒ one accept rule serves three structurally different
proposals.

### S2. `ts/cluster/` — a three-layer factoring, and two project-wide disciplines

**Layer C: the model-agnostic seating kernel** (`reassign.ts:138`) — `freeAndWeighColumn` is
parameterised ONLY by `(BlockScorer, maxBlockSize)` and weighs the CRP predictive over every block
below cap. ⇒ the n-ary form is written once and **cap-2 falls out bit-identically** (`log 1 = 0`).
ONE operator class serves both `--sample-tkfdp` and `--sample-dynfield`.

**★★ The MASTER REDUCTION discipline — a project-wide convention, tooling-enforced.** Whenever a
general form is introduced, the specialised form it replaces is shown to fall out **bit-identically**,
and that identity is PINNED by a test. ✔ MEASURED: the literal phrase in 3 files; "bit-identical" in
**18 of 24** cluster files (60 occurrences); **9 instances verified** (CRP density → cap-2; block ids
→ pair ids; n-ary seating → pair weight; rate bins → single bin; archetype field → free tensor;
annealed repair → plain repair; `p_pmarg` at `H≡0` → the singleton sum). Enforced with actual
`Object.is` assertions. ⇒ a generalisation is not merely believed to preserve behaviour; the old form
is a *checked special case of the new one*.

**★★ The reverse-E-step FIREWALL, realised as a NAMING CONVENTION.** A data-informed proposal may use
an arbitrarily clever sufficient statistic **provided** it is a deterministic function of state and
the Hastings ratio recomputes it at the PROPOSED point — *"DB holds for ANY choice of the occupancy
statistic (its quality only affects mixing, never correctness)"*. The convention: `alphaFwd` →
draw → `alphaRev` → `logHR = logQ(old|alphaRev) − logQ(new|alphaFwd)`. ✔ MEASURED **12 sites across
8 files**, spanning both blind Dirichlet random walks and genuine E-steps — which is what makes it a
SHAPE rather than a model detail. One site escalates it to a tabulated *"four-count-state firewall
table"* for a reversible-jump split/merge.

**`clusterFactorDecomposition → {fSub, fCoupExcess}`** — the single place the cluster factor splits
into a partition-INDEPENDENT half and a coupling half. ⇒ one decision serves 4 consumers that would
otherwise each re-derive it, and it is what makes **three-axis tempering** (`1/T_sub` and `1/T_coup`
separately) expressible at all.

**`CredReduction`** — the column-identity diff (created / destroyed / persisting), whose load-bearing
property is in its type doc: *"the persisting partition is identical whether read off H or H′ … so
the cancellation in the accept ratio is exact."* One reduction serves both passes.

**The lossless-key injectivity guard** — blocks are keyed by a lossless `columnCoordsKey`, and the
builder **throws** if two distinct columns share one, with the reasoning stated: collisions are
impossible BY CONSTRUCTION, so this is a true invariant assertion, not a probabilistic net. ⚠ The doc
records that diffing by the fixed-width content hash instead *would* collide duplicate-content
columns and misclassify the diff.

**The cap-boundary LOUD-THROW discipline** — 4 sites throw on a block above cap, with the reason:
*"keeping both the prior and the likelihood fail-loud on the SAME condition prevents a silent
prior/likelihood disagreement over what a block is."*

**The host-precompute / pure-kernel split** (`dynfield-kernel.ts`) — a flat typed-array input record
plus a pure arithmetic kernel, deliberately so *"the parity tests feed the SAME precompute to the TS
reference, the Rust/WASM kernel, and the WGSL kernel"*. ★ Its header names this as mirroring two
PRIOR instances, so it is a recurring project pattern for making a three-tier port testable.

### S3. `ts/fsa/` — interchange types as the seam

**`(N, W)` — the sufficient-statistic interchange.** Expected transition counts + expected emission
counts are the ONLY interface between "how you got the alignment evidence" and "how you fit τ".
✔ **4 structurally different producers** (full-matrix FB, rolling-strip FB, profile FB, and a
deterministic walk with no FB at all) feeding **1 objective** with 4+1 consumers. ⇒ one τ objective,
four evidence sources.

**The aligner tag + `{colAssignments, nCols}`** — a 3-way tag selects the warm-start algorithm; all
three produce the same interchange and feed identical downstream stages, so a warm-start A/B is a
one-word change. ⚠ Orthogonal to `FSAPipelineBackend`: that swaps the DP TIER, this swaps the
ALGORITHM, and the docs say so.

**`ProfileCol`** — sequences and profiles go through ONE pair HMM; the generalisation lives in the
emission-table builder alone. ⇒ progressive profile alignment reuses the pairwise machinery wholesale.

**`relabelTreeToInputOrder`** — the module-wide invariant *leaf `names[i]` is node `i`* is established
in exactly one place, and RE-CHECKED on a user-supplied tree with an error naming the fix.

**`gAndDerivs`** — `g(x) = (eˣ−1)/x` with a Taylor arm, so TKF91's β has **no λ=μ singularity and no
branch**. ★ The project's "reformulate, don't clamp" rule applied — and worth flagging for any port,
because the obvious transcription re-introduces the 0/0.

## T. `ts/ledger/`, `ts/io/`, `ts/cli/`, `ts/evolbrew/`, `web/src/`

### T1. The ledger — identity, canonicalisation and trust

**★★ THE CONCORDANCE INVARIANT** (`block.ts:150`) — `blockId` is a pure function of the TRANSITION
fields alone. Code/platform provenance (signed, separate digest) and the PoW nonce (unsigned) ride
ALONGSIDE, deliberately outside the id. ⇒ two honest clients on different machines and builds that
produce the same bit-exact transition get the SAME blockId, which is what makes cross-implementation
confirmation mean anything. ★ Every later feature that wants to attach something to a block is
forced to answer "inside the id or alongside it", and the answer is written down once. **Cited at 13
further sites.**

**`digestFields` + domain separation** (`:129`) — `sha256(domain ‖ len₃₂(f)‖f …)`, length-prefixed so
no two distinct field vectors collide, with **5 domain constants** across the protocol. ⇒ a signature
minted for one sub-protocol can never satisfy another.

**Two DIFFERENT canonicalisations, for two different jobs.** `canonicalJson` (`:170`, sorted keys,
`undefined` dropped) is the **forward-compatibility crux**: a verifier canonicalises *whatever keys
arrive*, so provenance records can grow optional fields with no flag day, and the attestation becomes
non-strippable (dropping it flips the digest branch). `canonicalStateString`/`f64hex`
(`state-digest.ts:197`) is for STATE: every number as raw 64-bit hex, injective, deliberately free of
`JSON.stringify`'s NaN/±Infinity lossiness. ⇒ the state hash distinguishes NaN, ±∞, ±0 and any
last-ULP difference — which is exactly what makes the bit-exact tier *checkable* and the f32 tier's
divergence *visible*.

**★ The EPOCH chunk-invariance discipline** (`epoch.ts:155`) — `runEpoch` overrides exactly three
fields (`burnIn: 0`, `adaptMoveWeights: false`, `resumeIter: 0`) and the comment states why: that
combination makes the trajectory **iteration-index-independent**, so chunk₁+chunk₂ is bit-identical
to one continuous run. ⇒ the entire partial-epoch design falls out of one invariant; 997 + 3 yields a
block bit-identical to 1000. Paired with `verifyCheckpointChain`, which makes the stored trace
**self-verifying** against the signed chain.

**`ledger-safe.ts` — `manifestRole` as a DERIVED pre-flight** (`:99`), stating "there is no
hand-maintained key list here". ✔ MEASURED **418 binding / 60 non-binding / 1 tier-forcing** over the
479 specs. The sub-abstraction worth naming is **`isActiveValue`** — ONE definition of "deliberately
active" (boolean ⇒ only `true`; valued ⇒ defined and ≠ its coerced default), exported specifically so
provenance reuses it rather than duplicating.

**The structurally-DERIVED "broad gate" rule** (`plugin-provenance.ts:112`) — within an exclusive
group with >1 member active, keep the one selected by its OWN specific flag and drop members active
only via a shared gate, where **"broad" is derived** (a `flagKey` shared by ≥2 descriptors). ⇒ no
hand-written list of "which flags are defaults" — and the worked example is exactly the case such a
list would get wrong.

**`runDeterminismHashVector`** (`determinism-harness.ts:35`) — a PINNED fixture + move mix returning a
state hash every *k* iterations, as a pure function of `(seed, numIter, hashEvery)`. ⇒ cross-engine
determinism becomes a **measurable number**, run from **3 distinct hosts** (Node CI gate, a browser
page, a Playwright V8-vs-JSC spec). ★ It is named as the *empirical* leg of a three-layer argument
whose compile-time leg is the `ExecMode` brand.

**`execModeToLedgerTier`** (`exec-mode.ts:100`) — a deliberate MANY-TO-ONE projection from a 3-value
performance mode onto a 2-value trust tier, with the decision not to widen the tier written down: a
reordered CPU-f64 run is no more cross-engine reproducible than a GPU run, so both are the
statistical class. ⇒ a performance concept is prevented from leaking into a trust concept that would
ripple into signing, storage and quorum.

**Capability URLs** (`storage.ts:27`) — two independently-shareable unguessable tokens per manifest
resolved through ONE port method returning `{manifest, kind}`, with each view **re-checking the
kind**. ⇒ visibility control with no auth server and no accounts. **`consolidateKeys`**
(`reputation.ts:199`) — union-find over MUTUAL key claims so one participant's keys are one graph
node; the mutuality requirement is the load-bearing part, and the same consolidation governs both
reputation and rank, so "you cannot cross-sign your way out of a burn".

### T2. `ts/io/` — seams and refusals

**`FileResolver`** (`file-resolver.ts:20`) — `(path) => string`, 2 implementors, **12 production call
sites**. ⇒ every user-input read goes through one injected function, so the same code runs on Node and
in a browser with an upload map.

**`pamlToJSON`** (`paml-matrix.ts:118`) — the canonical empirical-matrix funnel: 6 built-ins, external
`.dat` files and the +F variants all become ONE JSON shape with one normalisation convention and one
amino-acid ordering decided once. ⇒ a new empirical model is a file plus one switch arm.

**`StockholmAnnotations`** (`stockholm-annotations.ts:48`) — a symmetric codec over all four Stockholm
markup grains, whose header states its intended mapping onto the `OutputType` grid
(`scalar-posterior ↔ GF`, `site-* ↔ GC`, `node-* ↔ GS`). ⚠ That wiring is explicitly DEFERRED — the
codec exists, the grid mapping is prose.

**`assertNewickSafeTaxonNames`** (`taxon-names.ts:56`) — ★ a **refusal instead of an escape**: quoting
is not an option because the parser cannot read it back, so names containing Newick metacharacters
are refused at ingest, at both the CLI and the web entry point.

**`UnsupportedConstruct`** (`beast-import.ts:51`) — `{construct, reason}` where the reason must name
the closest alternative. **11 push sites.** ⇒ a BEAST construct with no equivalent is *recorded*,
never dropped — the discipline that makes the compatibility matrix honest.

⚠ **Two negative findings confirmed:** the export writers are **5 standalone functions with no
registry, no format tag, no dispatch** — two of them near-identical TSV emitters. And the BEAST
importer's XML→flag half is **hand-written per construct**, an ordered if/else whose ORDER is
load-bearing (the code says so: match the specific model before the generic substring, or a
structured coalescent silently selects a panmictic prior). Only the flag→config half is
registry-derived.

### T3. `ts/cli/` — the CLI is GENERATED, and the contract is checked at module load

**`applyOptionSpecs`** (`evolmoves.ts:511`) — ✔ **9 of 11 commands are registered from
`OPTION_SPECS`**; the only hand-written options in the file are 3 on `import`. ★★ And it ENFORCES the
key↔flag contract at CLI-BUILD time: `commanderAttributeName` mirrors commander's own derivation and
a mismatch **throws at module load**, with a message naming the failure class it prevents — *"This is
a DEAD option — reads of `opts.<key>` are always undefined, so the flag is silently ignored"*, citing
the real bug. A convention enforced by tooling, and not even deferred to a test.

**`informational.ts:81`** — a registry-derived SHADOW PARSER: a second commander instance built from
the same specs, purely to decide whether this invocation is `--help`/`--version` before the compute
graph loads. ⚠ The reason it is a parser and not a regex is stated: *"a required value such as
`-o --help` is a filename, not a help request"*.

**`validMcmcOptionKeys`** — the manifest's valid-key set derived from the specs, so `readManifest`
REJECTS a key the CLI does not understand instead of silently applying a default.

### T4. `ts/evolbrew/` — composition validation is a TABLE

**`validateComposition`** (`manifest-builder.ts:152`) — ✔ **six generic rules, each reading ONE
declarative descriptor field**, with no per-plugin special-casing anywhere in the function:
`exclusiveGroup`, `conflictsWith`, `requiresGroup`, `alphabetKinds`, `requiresInput`,
`requiredOptionKeys`. `CompositionViolation.code` is a closed 6-member machine-readable vocabulary so
a consumer can branch on the KIND of illegality, and the fail-loud wrapper aggregates ALL violations
rather than reporting the first. ⇒ adding a plugin needs no edit here.

**`buildOwnershipMap`** (`:269`) — one derivation from three descriptor fields replacing
per-panel hand-clearing, and the comment records what it replaced: **six separate UI bugs**.

**`isNegationBoolean`** (`options-spec.ts:152`) — the `--no-` convention as a derived predicate, so
the coercion and the manifest emission stay in step automatically. The comment records the bug it
fixed: the web previously serialised every negation boolean as literal `false`, which `launch` reads
as "feature OFF", silently disabling a default-on feature.

### T5. `web/src/` — mostly registry-derived, measured

✔ All five panel groups are built from descriptor FIELDS alone; hard-coded plugin names across the
whole of `web/src` measure **24 occurrences in 3 files**, four of which are *annotated as deliberate*.
Notables: `enforceRequirements` runs the SAME `requiresGroup` field as `validateComposition`'s rule to
a **fixpoint** (a drop can cascade) — one field, two enforcement points; `scalarsFromExtra`
auto-discovers any numeric slot as a plot series, so a newly-sampled parameter appears in the live
dashboard with no UI edit; `sampler-protocol.ts` is two discriminated unions as ONE source of truth
for the worker boundary, consumed by 15 files; `RegistryFile` **refuses** a registry whose schema
version exceeds what the app supports, naming both.

⚠ **The honest summary of the gap:** the registry supplies membership, activation, conflicts,
requirements, labels and within-group ordering; the UI still supplies **sub-group titles and their
order** — the one field a descriptor could carry and does not.

### T6. ⚠⚠ THREE MEASURED DUPLICATIONS — where TypeScript CLAIMS an abstraction it does not have

Recorded because a port must follow the reality, not the doc comment, and because these are the
clearest evidence that "the TypeScript has it" needs measuring too.

1. **`web/src/data-input.ts` duplicates `ts/io/warm-init-input.ts`** — whose header states it exists
   *"so BOTH the browser AND the CLI share one implementation with zero divergence"*. ✘ The browser
   file does not import it. **9 functions, 6 byte-identical copies, and one BEHAVIOURAL drift**:
   the shared `tokenizerFor` routes through the central fixed-width tokeniser (placeholder handling,
   throws on a dangling final column, throws on a token mixing gap and non-gap, central gap set); the
   browser copy is a bare slice loop. ⇒ **for a codon alignment the browser silently chunks where the
   CLI refuses.**
2. **The browser run path does not use `buildRunFromConfig`**, which is positioned as its
   counterpart; the browser has an independent implementation whose fidelity is stated as a
   convention — *"mirroring the CLI … EXACTLY"* — with nothing enforcing it.
3. **`web/src/results-export.ts` re-implements two of the kernel writers**, and they have **already
   diverged in format** (rooted + TRANSLATE block vs unrooted + inline labels). ★ This is the direct
   consequence of the missing writer registry: there is no format tag either side could dispatch on.

## U. `ts/substmodels/`, `ts/timetree/`, `ts/phylogeo/` — and the limits of "follow the TypeScript"

53 files, 18,311 lines. ⚠ **This section inverts the expectation I recorded in §M6.** Those
directories do instantiate the catalogued abstractions — but they are also where TypeScript's own
duplication is concentrated, and a port that "follows the pattern" would be porting copy-paste.

### U1. Genuine shared machinery

**`block-gibbs.ts` — the data-informed block-conditional ENGINE.** Holds both conditional families as
reusable MATCHED PAIRS (sampler + its density): the Gamma block and the Dirichlet sub-simplex. ★ The
pairing is what makes the reverse-E-step firewall expressible at all. Its header states the adoption
discipline — each function is *"a verbatim lift of the inline arithmetic… same operation order, same
rng draw sequence"* — so adoption was byte-identical. **7 production consumers.**
`BlockGibbsStats` is deliberately a STRUCTURAL interface, not importing the concrete stats type, so
single-class and mixture statistics both satisfy it with no dependency.

**`holmes-rubin.ts`** — the E-step in four flavours feeding those conditionals. **5 consumers.**

**`expm.ts` — a bit-identity seam that DOCUMENTS the invariants making it one**: 1-norm is max
absolute COLUMN sum; the scaling exponent by a doubling loop, not `ceil(log2)`; fixed Padé-13, no
adaptive order; LU pivoting where the LOWEST-index row wins ties (strict `>`); matmul `k` ascending.
★ And it records a deliberate NON-optimisation: no `n===1` `Math.exp` fast path, because a libm call
would reintroduce a cross-tier seam. **5 consumers.** ⚠ Not universal — one site still calls mathjs
`expm`.

**`mascot.ts` exports the structured-model trio** (`migrationGenerator`, `PositiveVectorSlide`,
`leafDemes`) so the structured coalescent, structured birth-death and structured SEIR share one
deme/migration layer — a `phylogeo/` plugin supplying machinery to `timetree/`.

**`bdsky.ts` as LAYERING, not utility reuse** — `bdsir.ts` calls `bdskyLogDensity` directly, because
BDSIR *is* BDSKY with per-interval rates pinned by a deterministic SIR solve, and the code says so by
composition.

**The mixture-as-a-matrix-type encoding** (`gamma.ts`, `invariable.ts`) — a rate mixture is a
`BlockyRateMatrix` over an augmented alphabet, so the existing column DP marginalises the rate class
for free. ⇒ *"No bespoke rate-mixture mode in the likelihood factory."* Driven by SLOT PRESENCE in
the 14-entry canonical slot registry; only **2 sites** construct a blocky matrix.

### U2. ⚠⚠ PATTERNS REPEATED RATHER THAN ABSTRACTED — all measured

| pattern | copies | note |
|---|---|---|
| multiplicative log-space RW slide | **14** sites | identical arithmetic + identical `logSigma` convention |
| …of which classes literally named `LogSlideOperator` | **4** | identical fields, constructor, `propose()`, `adapt()` — differing in **two string literals** and a slot-reader signature |
| logit-space slide on a bounded proportion | **6** | under two different class names |
| blind Dirichlet/simplex random walk | **6** | one has a `max(x,1e-12)` floor the others lack |
| Robbins-Monro adaptation `logSigma += (1/√iter)(acc−0.44)` | **26** | across 15 files |
| multiplicative adaptation `σ *= exp(acc−0.44)` | **6** + 4 elsewhere | a second convention |
| block-size adaptation (target 0.30, gain 0.5) | **3** | a third convention |
| the adaptation CLAMP | **7** under 3 names | ⛔ **with two different upper bounds, 5 and 10 — invisible at every call site** |
| `Exp(rate)` log-prior `log(rate) − rate·x` | **15** inline | one loop written verbatim in 3 files |
| Box-Muller standard normal | **15** local definitions | vs **3** files importing the exported one; three doc comments acknowledge the copy in writing |
| `readScalar` | **10** definitions, **3 incompatible signatures** | which is precisely why the four `LogSlideOperator` copies textually differ |
| hand-rolled RK4 integrator | **5** | each re-implements step control, grid, bail-out and interpolation |
| `*TermFixed*` variants | **12** | one per tree prior, longhand, no shared constructor |
| `ColumnLLCache` | **4** | two structurally identical **including a 15-line doc comment copied verbatim** |
| per-site reassign-Gibbs operator | **4** | two `propose()` bodies identical line-for-line but for a slot constant |
| the Gibbs `MoveDescriptor` factory shape | **4** | identical signature, and **three carry the same verbatim comment** explaining why `paramSlideDescriptor` cannot be reused. ★ The shape was discovered four times and never promoted. |

★ **TypeScript's own intent is visible in the dead exports.** `ScalarLogSlideOperator` is **exported**
from `goldman-yang.ts` and **imported by nobody**; `drawErlang` is exported with the reason in its doc
(*"so sibling terms reuse the SAME draw stream rather than copy it"*) and **1 of its 2 candidate
consumers adopted it**. The abstraction was reached for and not finished.

### U3. ★★ A LIVE NUMERICAL DIVERGENCE, found by this audit

**The LogNormal density has TWO inequivalent float spellings.** Six byte-identical private
`logNormalLogPdf` copies live in the tree priors (`0.5·log(2π)` inline, `((lx−M)²)/(2σ²)`); one
exported `lognormalLogDensity` in `clocks.ts` is **algebraically different** (precomputed
`LOG_SQRT_2PI`, `0.5·z²` with `z = (log x − M)/σ`).

✔ **MEASURED over 20,000 varied `(x, M, σ)`: they differ BITWISE on 7,723 — 38.6 %.**

⇒ in a project whose port mandate is `maxHRΔ = 0.00e+0`, "the LogNormal density" is two different
functions split between the clock and the tree priors. This is a finding about TypeScript, not about
the port, and it is recorded here because any Rust unification must pick one spelling deliberately
and will re-baseline whichever side it does not pick.

### U4. A ceremonial required field

**`requiredConstraints` is declared by 35 of 53 files and is `{}` in every one.** Its only
decision-reader was deleted, with the note recording that it *"had ZERO callers, no production term
ever populated it non-empty (so its active-constraint set was always empty ⇒ a no-op)"*. **35
declarations, zero readers.** ⇒ a port should not reproduce it as a required member without deciding
whether it is live.

### U5. The registry that is NOT a single source

`treePriorRegistry` has **12 members**, and `selectTreePrior` genuinely removes the CLI's
mutual-exclusion and construction logic (2 call sites). ⚠ But **`build` and `buildSpec` each restate
the same opts→term mapping, 12 times each**, and the descriptor's own doc DECLARES the obligation
rather than deriving it: *"`buildTerm(buildSpec(opts, ctx))` must equal `build(opts, ctx)` (pinned by
the drift-guard test)"*. A **third** table in `term-codec.ts` maps the spec tag to a builder — that
one *is* clean tag dispatch. ⇒ the duplication is held in agreement by a TEST, not removed.

⇒ **Implication for the plan.** "Follow the TypeScript" is the right instruction for its
abstractions; it is not an instruction to reproduce 14 copies of a slide operator or two spellings of
a density. Where TypeScript reached for an abstraction and stopped — the dead exported
`ScalarLogSlideOperator`, the four-times-rediscovered descriptor factory, the half-adopted
`drawErlang` — its intent is legible, and the Rust port should finish the job rather than copy the
repetition.

## V. Core kernel + orchestration — the remaining two audits

### V1. ★★ THE SHARPEST TEST FOR THE RUST COMPARISON

**The dominant pattern in the kernel is "erase the case BEFORE the consumer sees it."** Four
instances, measured:

| what is erased | where | so that |
|---|---|---|
| block identity (single / +Γ / +I / profile mixture) | `blockMembers` derived once from `getConnectedComponents()` | the peel's inner loop is ONE uniform iteration — **no `if (mixture) … else if (invariant)` anywhere in it**. The invariant class is not a special case; it is a dense matrix whose rates happen to be zero |
| leaf vs subtree vs edge-midpoint | `LogProfile` (**44 files**) | a residue, a sequence and a whole subtree's marginal are the SAME type to the pair HMM — which is why `AlignNodes` can align two *internal* nodes |
| TCS vs SPS objective | `ColumnDAG.weight` | the decoder maximises a summed weight and is objective-AGNOSTIC; a third objective is a weight assignment, not a decoder change |
| whole-tree sweep vs per-edge sweep | `ContentKeyedWholeTreePeel.forEdge` re-presents one sweep in the per-edge SHAPE | the entire downstream seam is unchanged and already validated |

⛔ **The test this gives us: if the port preserved the TYPES but reintroduced per-case branching at
any of these four points, the abstraction is GONE even though the signatures match.** A gap analysis
that only compares type names would score these as present.

**V2. Three enforcement tiers coexist, and only one is in the type system.** Compile-time (the
`BranchKey`/`ForkedRng` brands, role types); build-time lint (**5** source scans:
kernel-firewall, resume-safety, cache-registry, detmath-seam, desym-single-source); runtime
(`isValidHistory`, the compose throws, `GetPairwiseEnvelopeCoordinates`'s refusal). ⇒ **a port that
moved an invariant BETWEEN tiers — a lint become a runtime check, a throw become a silent fallback —
is a real change even where behaviour on valid input is identical.**

### V3. New kernel abstractions

**`linSpaceSampleOrScore` + `LinSpaceMode`** — ★ the sampler/density pairing turned from an
obligation into a THEOREM. One function, one `{kind:'sample'} | {kind:'score'}` tag, **one cut
schedule and one arithmetic path**, so *"score(sampled path) === sampled logProb to the last bit"*.
Compare the **9 sampler/density pairs** elsewhere, which are held together only by naming.
**`SmideForwardLike.traceback` returns `{path, logProb}`** at the type level — **23 sites** — so a
backend cannot be added without supplying its density.

**`insideOutsideMessages` + `pullUp`** — ONE message primitive with the law stated: *every*
Felsenstein message is a `pullUp`, reading the transition matrix as `logT[s_b][s_a]` — and it names
the trap it closes (`pullDown` coincides only for a SYMMETRIC Q; for a non-symmetric reversible Q it
is wrong). Compressed reasoning preventing a specific, plausible, silent bug.

**`RateMatrix`'s uniform `C ≥ 1` mixture view** — `getNumClasses()`/`getClassWeight()`/
`getClassDense()` with the declared contract that *every* matrix is a mixture, a non-mixture being
the degenerate `C=1` case, so consumers that marginalise over classes *"need not special-case dense
vs mixture"*. **`expBlocks()`** is the sparsity seam, with the rule stated as a prohibition: the full
augmented matrix *"must never be used on the hot loop for a mixture"*.

**Optional-capability methods as a PATTERN, not a one-off** — `RateMatrix.logExpBlocks?` and
`AlignmentEnvelope.coordBounds?`: presence selects a faster path, absence falls back bit-identically.
⚠ And one site deliberately *declines* `coordBounds` because a single band triple cannot express
per-lane bounds — *"which was the earlier divergence bug"*.

**`ExtendedAlphabet`** — an observed symbol is a SET of base states, composed into the peel by one
function, with the invariant that *"degenerate indices are pure observation labels… never internal
states, never index the rate matrix"*. ⇒ a degenerate tip is a multi-one-hot leaf vector, not a
model change.

**The partial-order MSA** — `MSAColumn = Map<Node, SeqPos>`: absence is first-class, not a gap
character. The representational choice everything rests on.

**`MTState` / `CheckpointableRNG`** — the RNG as a first-class checkpointable object (624 words +
index, hex codec), because *"a plain seed is NOT enough… the bit-exact re-run requires the EXACT
stream position"*.

⚠ **`GapBlock`** (`hmm.ts:577`) is a genuine abstraction with **ZERO consumers** — kept deliberately,
per an archived decision. A port must decide whether to carry it.

### V4. ★★ THE HEADLINE FROM ORCHESTRATION: `run-analysis.ts` is NOT registry-driven

✔ MEASURED in its 1787 lines: **37 top-level hand-written `if (opts.<flag>)` plugin branches** —
11 move-disable, 26 term-registration — against **6 registry-driven dispatch sites** total. Every one
of the 11 move-disable plugins appears AGAIN in the term pass. 31 `pushTerm` calls over 29 spec types.

⇒ the move-disable pass is **half-converted** (a generic `factorPluginRegistry` loop reading
`disablesMoves` was added *underneath* the pre-existing hand-written blocks, which are retained for
genuinely per-plugin behaviour); the **term-registration pass is not converted at all**.

★ What IS abstracted there is the single-source rule: `pushTerm(spec)` builds the live term FROM its
own spec via `buildTerm`, so `priorTerms[i] === buildTerm(priorTermSpecs[i])` by construction, and it
builds first so a throw leaves neither array half-updated.

⇒ **This is decisive for the plan.** "Follow the TypeScript" cannot mean "port `run-analysis.ts`'s
shape" — its shape is 37 hand-written branches. It means port the abstractions it *reaches for*
(`selectTreePrior`, the `disablesMoves` loop, `pushTerm`'s single-source rule) and finish what it
started.

### V5. Other orchestration findings

**The worker-boundary transport triple** — there is NO single "portable chain" type; a chain crosses
as four independent codecs. ★ And the load-bearing claim is that **transport is AVOIDED, not
generalised**: a worker OWNS its particle for the whole run and a swap is a RELABELING on the main
thread, because a cigar round-trip permutes node ids on a topology move. The same
`deserializeExtra(serializeExtra(E))` round-trip doubles as the per-rung DEEP CLONE — one mechanism,
two jobs.

**`LinkageSpec` + `resolveScope`** — per-slot scope as a RUNTIME spec, deliberately not baked into
`stateSchema`, because the same plugin must be shareable or not depending on the analysis.
`splitOverrideTerm` is term-generic and slot-driven with an exhaustiveness guard (an undeclared slot
**throws by name**) — ⚠ but its POLICY is 5 hand-written plugin arms.

**`ProposalReadyModel`** — 12 entries, with `alphabetKind()` a DERIVED classifier (a pure shape test
on the alphabet) so alphabet kind is never declared and cannot drift from the data.

**`run-analysis.ts`'s purity/injection split** — fs-free by contract with 9 resolved inputs + 9
hooks, consumed by **4 independent hosts** (Node CLI, MCP server, browser worker, evolbrew).

**`nn-features.ts`** — the invariance obligation is stated as *"the ONE correctness obligation"* AND
enforced: 6 tests, three asserting **bit-identical** vectors under permutation and relabelling, and
every v1 feature is invariant BY CONSTRUCTION (a count or a canonical-key-addressed length).
`FEATURE_SCHEMA_VERSION` travels in every logged row so an offline replay can reject a mismatched
featurizer.

**Refuse-rather-than-substitute ACROSS A FILE BOUNDARY** — `#=GF param.unsimulable` is written into
the samples trace so a later posterior-predictive run REFUSES a trace it cannot honour instead of
silently substituting. The no-silent-fallback rule enforced across invocations.

### V6. More hand-written-where-a-registry-would-do (measured)

| site | shape |
|---|---|
| `run-analysis.ts` | **37** hand-written branches vs **6** registry dispatches (above) |
| `plugin-reports.ts` | **10** `if (opts.X)` branches in front of a general sink — though `PluginDescriptor.outputs` already declares what each plugin produces |
| `ReplicaWorkerBlockConfig` | **23** scalar fields hand-mirrored from `MCMCConfig`; nothing derives the set, so a new chain-affecting option silently fails to reach a parallel rung |
| `SAMPLED_PARAM_SLOTS` | **12** names hand-mirroring a **14**-key registry, with **nothing pairing them** — a new canonical slot is silently absent from every `--samples` record |
| `model-selectors.ts` | the resolver is registry-driven; the advertised name list is hardcoded **three times** |
| `ts/wasm/` | a uniform *documented* wrapper shape across **9** kernels with **no mechanical enforcement** — the availability flag appears in 2 of 9, the opt-out in 4 of 9, `*Auto` in 5 of 9, and **nothing requires a parity test** (the 9 suites under `ts/wasm/__test__/` are in NO register) |

## W. CORRECTIONS from the independent adversarial review

An independent reviewer re-measured 24 of this catalogue's numeric/absolute claims and swept the
areas its coverage table omits. ⚠ **379 of the 435 non-test `ts/*.ts` files are not named anywhere
in this document**, and four of four omitted directories it sampled contained real abstractions — so
the "mostly implementors" expectation in §M6 should NOT be extended to the remainder.

### W1. ⛔⛔ A CATEGORY ERROR: §P1's `DEFERRED-BY-NAME` does not belong in a TypeScript catalogue

§P1 calls it *"a pervasive discipline"* of the TypeScript on the strength of 118 occurrences.
✔ RE-MEASURED per file, non-test: **44 in `refusal-register.ts`, 12 in `unit-census.ts`, 3 in
`stat-successor-register.ts`, 1 in `desym.ts`** — and the other 58 are in `ts/__tests__/`.

⇒ three of those four files are hand-written REGISTER DATA TABLES whose rows describe **the Rust
port's** deferrals. **Exactly ONE occurrence sits in a TypeScript module that does any work.** The
discipline is real, but it belongs to the port and to the registers that track it, not to the
subject of this audit. §P1 should be read as describing the *registers*, not the TypeScript.

### W2. Claims that were WRONG

| claim | measured | note |
|---|---|---|
| §O1 "**20** moves carry `specRef`" | **19** — all 19 registry entries, none missing | |
| §U2 "`ScalarLogSlideOperator` … **imported by nobody**" | imported by **2 test files**, where it is THE operator the Move-state contract guard asserts against | ⇒ the "reached for and not finished" reading is weaker than stated |
| §U4 "`requiredConstraints` … **35 declarations**" | **35 FILES** ✓ but **60 declarations across 43 files** repo-wide | scope understated; "zero readers" is right for DECISIONS, 2 sites propagate it |
| §V4 "**31** `pushTerm` calls over **29** spec types" | **32** calls, **33** distinct types | the stated figures invert the relation |
| §U3 LogNormal "differs bitwise on **38.6 %**" | the DIVERGENCE is real; the percentage is **13.0 / 23.3 / 31.4 / 43.6 %** over four plausible input distributions | ⇒ **the number is unreproducible without its sampling distribution**, which was never reported. The finding stands; the figure must not be quoted |
| §V6 `ReplicaWorkerBlockConfig` "**23** fields; **nothing derives the set**" | **22** fields — and ★ the derivation EXISTS on the sibling path: `cloneableFamilyConfig` strips **17** named fields and forwards `...rest`, so **84 of 101** reach the family worker BY DERIVATION | ⇒ the finding is not "nothing derives it" but *"the abstraction exists and is applied on one of two parallel paths"* — which is actionable where the stated version is not |
| §O2 `DbStatus` "most rows inherit" | **all 19** core moves are `'db-validated'`; `'experimental'` is uninhabited repo-wide | ⇒ on the core registry it is a CONSTANT. It carries information only on the **38-file plugin descriptor population this catalogue does not cover** |
| §N "**172** of 564 test files read source/fs" | denominator ✓; numerator measures **199** | the style is MORE pervasive than stated |
| §L9 invariant counts | 3 of 7 are **2-3× low** (reverse-E-step 11→22, support-restriction 7→22, diminishing adaptation 5→16) | all three UNDERSTATE, so the claim is weaker than reality |

### W3. Two structural corrections

**§R1's `AttachmentProposal` pairing has a counterexample.** `multifamily-sharedtree.ts:594` calls
`.sample()` and **never** `.logHRContribution()`, relying on a COMMENT (`// uniform NNI, symmetric`)
to justify omitting the reverse density — exactly the reasoning the pairing exists to make
unnecessary, at a consumer this catalogue did not count.

**§T6's duplication table is missing its worst member.** `ts/postproc/mcc.ts`
(`maximumCladeCredibility`) has **ZERO production consumers**; the live decoder is
`tree-consensus.ts` with 3. ⛔ And they are **not interchangeable**: one keys clades on unrooted
canonicalised bipartitions, the other on the **rooted, uncomplemented** descendant-leaf set — so for
any clade larger than half the leaves they record different keys and **can select a different MCC
tree from the same sample**. Both carry their own test file and census row.

### W4. Abstractions the catalogue MISSED (reviewer's finds, measured)

- **`checkStateContract`** (`moves/move.ts:41`) — §C1 gave `Move` one line. It is a GUARD enforcing
  two invariants: a move with `adapt()` MUST expose `serializeState`/`restoreState` (else its
  adaptation escapes the checkpoint), and `descriptor.adapts` MUST agree with reality — a
  declaration-vs-behaviour cross-check, with planted-defect tests. ★ Its header states the
  no-closures rule in the project's own terms: a closure has OPACITY and HIDDEN MUTABLE STATE.
- **A SECOND `MoveDescriptor` population**: **38 files outside `ts/moves/`** declare descriptors, and
  the 23-key well-formedness guard loops `moveRegistry` ONLY — so it checks 19 and never the 38,
  which are hand-authored and therefore the higher drift risk.
- **Subtractive types (`Omit<T,K>`) as a FOURTH compile-error mechanism**, 4 production sites, each
  for a different purpose — including `ClaimBody = Omit<BlockClaim,'tier'>`, which is **the mechanism
  behind §K4's own claim** that the ledger tier is "derived from the type".
- **`ts/tier-usage.ts`** — the no-silent-fallback rule made structural: `recordTier` at 18 sites so
  "did this run fall back?" is recorded metadata, plus `setRequiredTier` turning a slow fallback into
  a THROW (motive recorded: *"the tsx WASM-load bug ran everything on TS for ages, unnoticed"*).
- **`ts/desym.ts`** — §V2 named only its lint. The module is the abstraction: one place the `√π`
  de-symmetrisation lives, so the ill-conditioning guard cannot be forgotten at a new site; its
  header records that exempting the "safe" direction structurally **cannot work**.
- **`ts/tkf-params-codec.ts`** — §V5 asserted "four independent codecs" without naming them. This one
  recomputes the diagonal on rebuild rather than trusting the wire, and never densifies a blocky
  matrix to cross a thread.
- **`distanceTraceESS<T>` + the FROZEN-QUANTITY invariant** — generic over sample type AND distance,
  with a frozen trace defended by **three different sentinel encodings chosen so each consumer's
  arithmetic does the right thing** (`{frozen}`, `+Infinity`, `NaN`).
- **`ToolAdapter.iterationUnit`** — a required interface member whose four answers are
  incommensurable, citing the BAli-Phy false-alarm finding BY NAME and printed in the same table row
  as every per-iteration number. ★ This repo's most-repeated false alarm, encoded as a type.
- **`AGENT_TOOLS`** — the plugin registry's FOURTH consumer; the LLM's category enum is DERIVED from
  `allPlugins()`, and the closed-world tool set is what makes "the agent physically cannot post to
  the ledger" a verifiable safety property.
- **"counted ONCE"** — **23 non-test citations across 7 files**, with a debug channel built to make
  it FALSIFIABLE. It outranks three of the seven invariants §L9 lists and appears there once, as a
  parenthetical.
- **`combineShouldStop` returns `undefined` when nothing is active** — an identity element, so the
  uncapped path is not merely equivalent but literally the same code path. 9 sites, 8 files.
- **The DIGEST-vs-LOSSLESS key taxonomy** — 8 exported `*Hash` (FNV digests) vs 5 `*Key` (injective),
  paired explicitly, with the rule stated: a digest where a collision costs a recomputable miss, an
  injective key where it would return a WRONG value. A sentinel makes the packed key injective and a
  residue ≥255 **throws rather than silently collide**.
- Plus ~15 more in the reviewer's §1.13, incl. the deny-list rest-destructure, the balanced-split
  tie-break, the MEA backbone's four exemptions, `SummaryFn` registry-as-parameter, the set-once
  policy family, the `globalThis` code-split singleton, and the positional-block-seed rule
  (⚠ which **nothing derives** — the serial/parallel pair are two transcriptions whose agreement
  *is* the byte-identity claim).

---

## Honest notes

**Not everything here is purely declarative, and the catalogue should not pretend otherwise.** The
runner carries authored base move-name sets alongside the derived ones; they are layered (authored
atoms, derived composites, a completeness test) rather than flat, but they are still names.

**The closure style is the known exception**, already ruled on: many terms are built by factories
returning objects whose methods close over parameters. That is the one TypeScript pattern explicitly
*not* to port.

**Pass 1 is not complete.** The implementor-heavy directories — `substmodels/`, `timetree/`,
`cluster/`, `io/`, `fsa/`, `ledger/`, `cache/`, `wasm/`, `webgpu/`, and `web/src/` — have not been
read, nor the bodies of the two largest files. Abstractions local to those areas are not yet in this
catalogue.
