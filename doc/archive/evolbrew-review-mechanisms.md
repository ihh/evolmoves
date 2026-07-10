# EvolBrew review fixes — reusable mechanisms (not patches)

The adversarial UI review surfaced 13 confirmed bugs. Rather than 13 patches, they reveal **8 reusable
mechanisms** + several existing hard-codings to abstract. This is the design spec for the fix pass.
Directive (Ian, 2026-07-03): abstract, don't hard-code; and retire existing hard-coded logic where a
mechanism now covers it.

_2026-07-03._

---

## M1 — Option-ownership-aware manifest emission  (fixes A: findings 1, 3, 5, 8, 10, 11)
**Bug class:** deselecting a plugin leaves its value in `optValues`; `buildManifestOptions` overlays
EVERY defined optValue unconditionally (manifest-builder.ts:149-151) → the deselected model is silently
re-emitted, bypassing `validateSelection`, and the user can't clear it (its input is unmounted).
**Mechanism:** every option key is OWNED by exactly one plugin (its `flagKey` ∪ `optionKeys`; global
options like iterations/seed/input are owned by nobody). Build an ownership map once. In
`buildManifestOptions`, when overlaying optionValues, **skip any optValue whose owning plugin is not in
`activePlugins`** (unowned/global options always pass). One central rule.
**Abstracts away:** the per-panel hand-clearing hacks — `TreesPanel.selectDated/selectFree` clearing
`blPriorRate` (TreesPanel.tsx:52-53,65-66) becomes unnecessary; REMOVE it. No panel should ever hand-prune
optValues again.
**Reconcile:** the base-indel "Sample the indel parameters" group currently `setOpt('sampleIndel')`
directly — change it to `selectPlugin('indel-rates', true)` so its keys are owned+active (like the
promote group already does `selectPlugin('gtr')`). Then ownership emits them; deselect drops them.

## M2 — One declarative conflict source, shared UI ↔ builder ↔ CLI  (fixes B: finding 2)
**Bug:** `validateSelection` only rejects shared `exclusiveGroups`, but the CLI ALSO forbids
`--sample-cmixture` + `--gamma`/`--invariable` (which carry no group) — cli/evolmoves.ts:1477. UI accepts
a combo the CLI exit-1s on, with no in-UI error.
**Mechanism:** a declarative `conflictsWith?: string[]` on the descriptor (plugin names it conflicts with
beyond group membership). `pluginsConflict` (plugin-registry.ts) returns true if groups intersect OR
either lists the other in `conflictsWith` (symmetric). `validateSelection` + the UI `selectPlugin`
conflict-clear + the CLI's `checkFactorExclusivity` all read this ONE source.
**Abstracts away:** the CLI's hard-coded cmixture-vs-gtr/gamma/invariable list (move it into
`conflictsWith` on the cmixture descriptor; the CLI check derives from it).

## M3 — Cross-group wayfinding/hint notes  (fixes B: finding 4; + round-2 MASCO-in-Phylogeography)
**Bug/need:** MixDom (owns subst+indel) → the Indel panel shows nothing selected and clicking TKF92
silently deletes the substitution model. And Phylogeography should say "MASCO is under Trees" even when
inactive.
**Mechanism:** generalise the existing "selected elsewhere" note into a descriptor-declared cross-group
note: `groupNotes?: { group: string; whenActive?: string; always?: string }[]`. A panel for `group`
renders each plugin's note (active-state → "X is selected under Y"; wayfinding → "X lives under Y"). MASCO
→ phylogeography note; MixDom/summed-out → an indel-group note explaining it owns the indel factor and
lives under Substitution (so the Indel radio shows a note, not a silent-delete trap).
**Abstracts:** the current ad-hoc `RADIO_PANEL_LABEL` "elsewhere" logic folds into this.

## M4 — Master-gated sampleable quantity  (fixes C: finding 6)
**Bug:** the Goldman-Yang promote's "κ" toggle sets `weightGyKappa`, but the kernel gates κ on the
separate boolean `sampleGyKappa` (cli:1513) — so κ never samples.
**Mechanism:** a descriptor mapping `optionMasters?: Record<weightKey, masterBooleanKey>` (e.g.
`{weightGyKappa: 'sampleGyKappa'}`). `sampleControls`/`proposalControls`: a quantity with a master flag,
when toggled, sets BOTH the master (`true`/`undefined`) and the weight. Generalises the fixed/sampled
`sampledFlagKey` idea to per-quantity opt-in.

## M5 — Requirement-based clearing (plugin dependencies)  (fixes D: finding 7)
**Bug:** a clock is only cleared by "Free branch lengths", but a MASCO/BDMM tree prior can be removed from
OUTSIDE Trees (selecting Lemey clears MASCO's tree-prior group) → the clock persists with no dated tree.
**Mechanism:** a descriptor `requiresGroup?: string` (the clock requires an active `tree-prior`). After
ANY selection change, `useModelSelection` runs an invariant pass: drop any selected plugin whose
`requiresGroup` has no active member. Reusable dependency-clearing (also covers future "X needs Y").

## M6 — Collapse hides from the a11y tree too  (fixes E: finding 9)
**Bug:** `.collapse.collapsed` hides visually but leaves the sub-form in the tab order → keyboard users
tab into invisible fields.
**Mechanism:** the `Collapse` component sets `inert` + `aria-hidden` (and/or `hidden` after the
transition) when closed. One component fix; already reusable.

## M7 — Intrinsic-sampling descriptor flag  (fixes F: finding 12; + round-2 coupling-matrix)
**Bug:** the "nothing will be sampled" warning fires for dynfield/tkfdp even though their DP Gibbs sweeps
are ALWAYS on; and `coupling-matrix` is greyed when "fully fixed" though the coupling is always inferred.
**Mechanism:** a descriptor flag `intrinsicSampling?: boolean` (dynfield, tkfdp). The "nothing checked"
warning is suppressed when `intrinsicSampling`; `pluginFullyFixed` returns false for such plugins (so
`INFERRED_OUTPUTS` like coupling-matrix are not greyed). One flag fixes both.

## M8 — Required-option declaration + validation + error-styled inputs  (fixes G: finding 13; + round-2 empty-input styling)
**Bug:** BDMM/MASCO need a required `--*-deme-data` file (a separate option, not the flagKey); the manifest
builds without it and the run fails. And empty required value-flag inputs surface only in the manifest
pane, not on the input.
**Mechanism:** descriptors declare `requiredOptionKeys?: string[]` (e.g. bdmm → `bdmmDemeData`). The
builder validates them when the plugin is active (like it validates a value-flag flagKey) → a clear
build-error. The UI knows which option keys are required-and-empty and **error-styles those inputs**
(same color as the message) — the general "missing required input" affordance the round-2 batch asked for.

---

## Descriptor schema additions (all optional, back-compatible)
`conflictsWith?: string[]` · `groupNotes?: {group,whenActive?,always?}[]` ·
`optionMasters?: Record<string,string>` · `requiresGroup?: string` · `intrinsicSampling?: boolean` ·
`requiredOptionKeys?: string[]`. Emitted through `emit-registry` (full spread — automatic). The
registry-test gets validity assertions (every referenced key resolves; conflictsWith is symmetric or
made symmetric at read).

## Existing hard-codings to abstract in this pass (per the directive)
- `TreesPanel` blPriorRate hand-clear → **removed** by M1.
- CLI `checkFactorExclusivity` cmixture list → **moved into** `conflictsWith` (M2).
- The "selected elsewhere" `RADIO_PANEL_LABEL` note → **folded into** `groupNotes` (M3).
- `PROMOTE_TARGETS` hard-coded list → **derive** from the union of `proposalModelRegistry[*].promote.targetPlugin`.
- (Left as intentional UI presentation, per the earlier ruling: `TREE_PRIOR_SUBGROUPS`,
  `SUBST_FACTOR_SUBGROUPS`, `OPTION_LABELS` — hard-coded UI grouping/labels that data can't express.)

## Implementation phases (coupled — sequential)
1. **Kernel/registry + builder**: the 6 descriptor fields; set them on the relevant plugins; M1 ownership
   emission + M8 required-option validation + M2 conflictsWith in validateSelection/pluginsConflict;
   abstract the CLI checkFactorExclusivity onto conflictsWith; regen registry; registry-test assertions.
2. **UI** (on top of phase 1): remove the hand-clearing (M1); M3 groupNotes rendering; M4 optionMasters in
   sampleControls; M5 requiresGroup clearing in useModelSelection; M6 Collapse inert; M7 warning +
   coupling-matrix greying; M8 error-styled required inputs; base-indel → selectPlugin('indel-rates');
   PROMOTE_TARGETS derivation.
