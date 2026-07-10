# Compatibility by default — a proactive architecture against combinatorial breakage

_Written 2026-06-29.  Motivated by the recurring pattern this session: each new
feature (Mode-2 × new moves, multi-family × plugins, multi-family × block-Gibbs
substitution) generated a combinatorial incompatibility, discovered ad hoc and
patched with a bespoke guard.  This plan makes compatibility the **default**:
adding a feature should compose, or fail loudly at build/chain-start — never
silently mis-run at runtime._

## 1. Diagnosis

Features in EvolMoves are **cross-cutting** (a plugin touches factor-ownership,
slot-scope, tempering, and move-effect at once), but their interactions are
**discovered one pair at a time and patched at the point of collision**.  There
is no single place that knows the full active feature set and decides whether it
composes — so every new feature must be hand-paired against every existing one
(O(n²)), a burden nobody pays in full.  Guards then fail in three ways:

1. **Hand-maintained lists go stale.** e.g. the Mode-2 disable-list silently
   missed `tkfdpTopology` + the branch-length moves (fixed this session by
   deriving from canonical sets, `mcmc-runner.ts:1203`).  **Still live:** the
   TKF-DP fixed-alignment disable-list (`cli/evolmoves.ts:476-482`, a literal
   13-move array) and a *second* topology set `TOPOLOGY_MOVES`
   (`mcmc-runner.ts:37`, RF-jump attribution) — **verified already stale: it
   omits `tkfdpTopology`**.
2. **Silent failure.** `moveWeights[mk]=0` / no-op guards give no signal when
   their list is incomplete; the chain just runs a subtly-wrong sampler.  Contrast
   a `throw` at chain start.
3. **The pluggable surface is invisible to the guards.** All built-in-move guards
   key off static name-sets; **term operators bypass them entirely.**
   `Operator.constraints` exists (`priors.ts:276`) and `checkMoveCompatibility`
   is written to validate it (`priors.ts:998`) — but **the runner never reads
   `op.constraints` and `checkMoveCompatibility` has zero callers** (verified).
   So a plugin (and tomorrow's neural kernel) declares nothing and
   composes-or-corrupts at runtime.

**The good guards — the model to replicate** — are all *{fail-loud} ×
{derived-predicate}*: `validateTreeStateMode`, `validateCalibrationMandate`,
`validateLikelihoodOverrideOwnership`, `validateCanonicalSlotOwnership`,
`validateMoveWeightOverrideOwnership`, the multi-family throws.  Each computes a
predicate over the present state and throws one clear error at start.

## 2. The cross-cutting axes — is a new feature FORCED to declare its position?

| Axis | First-class? | Forced to declare? | Failure on omission |
|---|---|---|---|
| 1. Tree mode (1/2) | slot-presence | builtins **yes** (completeness test); term ops **no** | term-op: silent clockRates/nodeTimes corruption |
| 2. Single/multi-family | `LinkageSpec`/`SlotScope` | no (safe default perFamily) | loud runtime throw |
| 3. Factor ownership | registry | yes for known factors | silent no-op for unknown factor name |
| 4. Move EFFECT class (topo/brlen/align/param/ordering/partition) | builtins yes; **term ops no** | builtins **yes** | feeds axes 1/2 silent gaps; no param/ordering/partition class exists |
| 5. Operator kind (mh/gibbs) | `Operator.kind` | no (default mh) | loud throw on global Gibbs; no MH-fallback declaration |
| 6. Slot scope (global/perFamily) | `resolveScope` | no (safe default) | mixed-scope-intra-term throws (composition hole) |
| 7. Tempering axes | registry over legacy scalars | **no** | silent temper-at-1 on a new/typo'd axis |
| 8. Host (CLI/web) | `OPTION_SPECS` | yes for core CLI options | **no web consumer exists**; plugin flags bypass the typed projection |
| 9. Proposal-kernel type (builtin/termOp/neural) | term-op yes; builtin hand-coded; **neural absent** | new builtin: 6 hand-edited sites, 1 test | silent dead move; neural has no home |

**Pattern behind every bug this session:** the biting axes (Mode-2×moves,
multi-family×override, multi-family×Gibbs) are exactly where the **built-in side
is build-enforced but the term-operator/plugin side is not.**  The single missing
primitive is a **per-operator capability descriptor, checked by a generalized
`checkMoveCompatibility` that the runner actually calls.**

## 3. The principle

> Make every cross-cutting interaction a **declared capability**, checked by a
> **single composition layer**, enforced by a **completeness test** — so adding a
> feature without declaring its interactions fails at build or chain-start, never
> silently at runtime.

This is not new architecture; it **generalizes the `BUILTIN_MOVE_TYPES` +
`mode2-move-guards` discipline** (single source of truth + completeness test that
fails the build) onto the seven axes where it is currently absent, and extends it
to term operators.

### (a) Capability descriptors
Generalize the fragments that already exist (`MoveConstraints`, `stateSchema`,
`requiredConstraints`) into one surface.  For an **Operator** (the lever — it's
the pluggable surface AND the neural home):
- **`effectClass`**: `{topology, branchLength, alignment, param, ordering, partition}` — what it mutates. *The single most important addition.*
- **`requires`**: extend `TreeConstraints` (`priors.ts:46`) with the distinctions the guards actually use — **`fixedTopology`** (MixDom) and **`derivedBranchLengths`** (Mode-2).
- **`kind`** (exists) + **`hasMHVariant`** (so the multi-family runner composes instead of throwing).
- **`slotScopes`**, **`requiresBackend?`** (`cpu|gpu|neural|remote`).

For a **term/plugin**: fold in `likelihoodFactorOverrides`, `stateSchema[].scope`,
introduced tempering axes, decoupled-repair flag.  For a **mode**: formalize
`requires` + `incompatibleEffectClasses` as data, not the imperative disable-list.

### (b) Single composition layer
One `validateComposition({mode, families, plugins, moves, host})` at chain start
that **replaces the scattered per-pair guards** with derived checks over the
descriptors: iterate **all** moves (builtin AND term-op) and abort any whose
`effectClass` violates the mode's `incompatibleEffectClasses` (subsumes the stale
hand-lists + the missing term-op Mode-2 gate); run the ownership predicates;
check family-scope, using `hasMHVariant` to compose-not-throw; derive the
parallel-transport rule ("function-valued config field ⇒ serial") instead of the
E1–E8 hand-enumerated throws.

> **UPDATE (S2.2, 2026-07-09):** the config-expressible half of this layer SHIPPED as
> `validateComposition` / `assertComposition` in `ts/evolbrew/manifest-builder.ts` (the pure
> two-form gate the builder/CLI/importer/MCP funnel through; `buildRunManifest` enforces it).
> The seed named here — `checkMoveCompatibility` — was NOT wired but DELETED: it had zero
> callers, no term ever populated `requiredConstraints` non-empty (⇒ always a no-op), and its
> documented empty-`preserves` footgun made it un-wirable as written.  Its mode / fixed-topology
> axis is fully covered by `validateTermOpModeCompatibility` (wired at runner startup); the
> constraint-preservation axis remains RUNTIME-only (needs live terms/state), outside the
> config-level gate.

### (c) Completeness tests
Generalize `mode2-move-guards.test.ts` to all axes: every builtin AND term-op
factory has a non-empty `effectClass`; every class is in the closed enum; every
`OPTION_SPECS` mcmc key is in the typed config; every tempering axis is
registered.  Collapse the duplicate `TOPOLOGY_MOVES` (`:37`) into the canonical
effect-class sets with a test asserting they derive from one source.

### (d) Combination-matrix smoke harness
`{mode1,mode2} × {none,mixfrag,tkfdp,mixdom} × {single,multi-family} ×
{serial,replica}` ≈ 64 cells, each a 5-iter chain on a tiny fixture; assert each
cell **runs cleanly or throws cleanly** (never corrupts).  New plugin/mode = new
row/column, auto-checked.

### (e) Host parity
`OPTION_SPECS` is the right registry but has no web consumer and the conflict
logic is CLI-only imperative.  Add declarative `conflictsWith`/`requires`/`host?`
to `OptionSpec`; extend the typed config to cover plugin flags; lift the CLI
action body into a host-agnostic `buildRunFromConfig(parsed, fileResolver,
termRegistry)` both hosts call (`kind:'file'` resolves via injected resolver:
CLI=`fs`, web=upload map).

### (f) The neural-kernel contract (compatible by construction)
A learned kernel is authored as a term `Operator` that MUST: declare
`effectClass` (⇒ auto-gated by Mode-2/fixed-topology — closes the largest gap);
return a correct `logHR` (⇒ composes with M-H, inherits whatever factor is
installed, as long as it only proposes History/slots and never hardcodes
scoring); declare `kind:'mh'` (+ `hasMHVariant` if shared); declare
`requiresBackend` (fail-loud if absent); and the interface needs **`proposeAsync?`**
(a forward pass is async; the term-op path calls `propose` synchronously today,
`mcmc-runner.ts:2920`).

## 4. Prioritized proactive plan

**Tier (i) — cheap, high-leverage, do now (≈1–2 days; mostly wiring machinery that already exists):**
1. **Wire `checkMoveCompatibility` into runner startup + read `op.constraints`.** Highest leverage; closes the term-op blind spot behind axes 1/4.
2. **Extend `TreeConstraints`/`MoveConstraints` with `fixedTopology`/`derivedBranchLengths`; add `effectClass` to `Operator`.** Lets (1) express the needed distinctions.
3. **Convert silent guards to fail-loud:** the TKF-DP hand-list (`cli/evolmoves.ts:476`) → derive from canonical sets; the unrecognised-factor whitelist → throw; the duplicate `TOPOLOGY_MOVES` (`:37`) → derive (it's already stale).
4. **Extend the completeness-test pattern to term ops + the effect-class enum.**

**Tier (ii) — medium, before broad multi-family/multi-plugin work:**
5. The unified `validateComposition` layer (3b).
6. The combination-matrix smoke harness (3d).
7. Host-parity prep: typed plugin config + declarative `conflictsWith`/`requires` on `OptionSpec` (3e.1–2).

**Tier (iii) — larger, sequence later:**
8. `buildRunFromConfig` extraction + `proposeAsync` + `requiresBackend` (the gate for web host + neural kernel).
9. Full capability-driven runner (effect-classes drive selection/dispatch/reporting; collapse the two move-tracks).

### Sequencing vs Inc 5b / Seam 1
Inc 5b just hit exactly this class of problem, so the next increment will too.
**Land items 1–2 as part of Inc 5b** (so its new units declare capabilities);
**do items 3–4 before Seam 1**; schedule Tier (ii) as the first work *after* Seam
1, before the multi-family/multi-plugin combinatorics widen.  Do **not** block
Inc 5b on Tier (ii)/(iii) — that's over-correction.

## 5. Key files
`ts/priors.ts` (`checkMoveCompatibility` :998 [uncalled — wire it],
`Operator`/`MoveConstraints`/`TreeConstraints` :274/:59/:46 [extend], ownership
validators :725/:779/:844); `ts/mcmc-runner.ts` (effect-class sets :1203,
duplicate `TOPOLOGY_MOVES` :37 [stale — collapse], term-op dispatch reads no
constraints, sync `op.propose` :2920 [needs async]); `ts/cli/evolmoves.ts` (F2
stale hand-list :476, B2–B4 `||`-chains); `ts/multifamily-mcmc.ts` (throws
:155–176 [make `hasMHVariant`-aware]); `ts/replica-mcmc.ts` (E1–E8 hand
list :667–718); `ts/options-spec.ts` (`OPTION_SPECS` — no conflict/host fields,
no web consumer); `ts/linkage.ts` (`resolveScope` :38); `ts/tree-state.ts`
(mode validators); `ts/__tests__/mode2-move-guards.test.ts` (the completeness
template).
