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
