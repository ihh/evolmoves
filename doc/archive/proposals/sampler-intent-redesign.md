# Sampler panel, reorganized around intent — design proposal

**Status:** SHIPPED (incs 1-4, 2026-07-11). Increments 1-3 landed as commit `37584187`; increment 4
(per-class ESS guidance, §6.4 / §2 layer 4 / §7) landed 2026-07-11 — the live dashboard now shows a per-move-class
"Mixing efficiency" strip (ESS-per-second) with a plain-language "a class is starving → raise its effort lever"
suggestion (`web/src/panels/ess-guidance.ts` pure derivation + `sampler.worker.ts:computeClassEss` + the
`DashboardPanel.tsx:ClassEssPanel` render; DB-neutral diagnostics readout). The proposal's own only-deferred item,
"Auto-balance classes" (§2 optional / §7), remains deliberately off-by-default and unbuilt.
**Goal:** the MCMC-kernel section of the EvolBrew config page is the last part still organized around
*obscurely-named settings buried in the UI* rather than *what the user is trying to accomplish*. This
proposal reorganizes it so the default path expresses **intent**, not numbers, and obscure knobs surface
**only when an active move actually consumes them**. It builds directly on the move de-closuring / `MoveDescriptor`
work ([[../proposals/move-descriptor-schema.md]]) and the registry-driven Moves panel already shipped.

---

## 1. The taxonomy (what we're actually distinguishing)

Every knob in the kernel config is one of three things; today they're all flattened into a jungle of flags:

- **Goal** — what the user wants (joint align+tree, aggressive topology exploration, "go fast when safe",
  fixed tree + sample alignment). Always visible; the top tier.
- **Move** — a proposal that serves goals. The registry-driven Moves panel (shipped): enable + weight,
  grouped by effect class, compat grey-out from descriptors.
- **Tuning parameter** — a knob, in one of two *scopes*:
  - **local** — owned by one move (BMTR's candidate-N / external / realign). Lives under that move.
  - **global policy** — shared by several moves (band width, realign-vs-preserve, attachment rule). Should
    live **once**, surfaced on demand.

The core UX bug: global policies are presented as if they belonged nowhere and everywhere at once, and move
weights force the user to originate numbers they have no basis for.

---

## 2. Move weights — a class × move product model

Replace the flat vector of ~15 move weights with a **product decomposition**:

```
w_i = C_{class(i)} · m_i          with   Σ_{i ∈ class} m_i = 1   (m normalized WITHIN class)
```

- `C_class` = **the class's share of total effort** (Alignment / Topology / Branch-lengths / Parameters /
  Phylodynamics) — the user's lever, a small strip of interpretable sliders. This *is* a goal control
  ("spend more effort on topology").
- `m_i` = **the mix within a class** ("of the topology budget, NNI vs SPR vs BMTR") — an expert/adaptive
  concern the user should rarely touch.

**Why the within-class normalization matters:** adaptive move weighting targets the `m_i` and, because they
renormalize within a class, **can never disturb the user's cross-class `C_class` balance**. Without it,
adapting one move's weight silently changes its class's total share and fights the user's slider. Division of
labor: **user owns `C_class`, adaptation owns `m_i`.** (Compatible with the reproducibility rules — adaptation
is burn-in-only and frozen during ledger epochs, unchanged.)

### The "user doesn't know the numbers" problem — four layers

You can't delete the effort-allocation choice (it's real), but the user should rarely have to *originate* a
number:

1. **Sane defaults nobody touches.** Ship a validated default `C_class` profile (what the M3 hyperparameter
   screen was for). Sliders are for steering, not setup; the honest default is "leave them."
2. **Intent presets, not numbers.** Expose the class balance as named goals that *set* the sliders —
   "Balanced", "Hard topology", "Fixed tree — sample alignment", "Refine parameters". The user picks what
   they're doing; the numbers are a consequence. This is the single biggest simplification.
3. **Adaptation carries the within-class mix** (`m_i`) automatically — the user never thinks NNI-vs-SPR-vs-BMTR.
4. **Diagnostics close the loop.** The real answer to "they don't know the weights" is *they shouldn't have to
   up front*. Surface the already-tracked structure-ESS **per class** as ESS-per-second; when a class lags,
   say so in plain language ("topology is mixing slowly; try shifting effort toward it") with a one-click
   "rebalance toward topology" that nudges `C_topology`. The knowledge lives in the tool's observation, not the
   user's foresight.

Mental model: **pick a goal preset → run → the tool watches mixing and suggests a rebalance if a class is
starving.** The class sliders remain for the expert override; the default path never requires a number.

**Optional (off by default):** an "auto-balance classes" mode that lets adaptation also move `C_class`
(target equal ESS-rate across classes / maximize the bottleneck). Kept off — auto-tuning the cross-class
balance changes the sampler's character and is harder to make robust than within-class adaptation.

---

## 3. Global policies — a registration mechanism

- A `GLOBAL_POLICIES` registry: `{ key, label, control, default, summary }` — e.g. `bandWidth`,
  `preserveAlignmentsWhenSafe`, `reattachAttach` (+ `reattachAttachBeta`).
- `MoveDescriptor.policyDeps: { policy: string; activeWhen?: (moveSettings) => boolean }[]` — a move
  **declares** which global policies it reads, optionally conditional on its own settings. The `activeWhen`
  predicate is exactly "depends on band width in setting A but not B".
- The UI shows a policy control **iff some *active* move has a dep on it whose `activeWhen` holds** (union over
  active moves). Obscure knobs surface only when an active move consumes them. This reuses the same
  descriptor-derived logic that already drives compat grey-out.

### The headline intent: "Preserve alignments when DB-safe" (default on)

Collapses a pile of realign/weight micro-decisions into one intent: *for every detach-reattach move, use the
non-realigning variant wherever it's DB-valid for all reattachment points; realign only where required.*

- The exact "safe without realignment" condition is **per-move**, so each move declares a capability —
  `MoveDescriptor.canPreserveAlignment: 'always' | 'conditional' | 'never'` — and the switch honors it.
- Per the BMTR realign DB audit (`doc/findings/bmtr-realign-db-residues-through-to-L.md`), the realign path is
  *exact* and the no-realign path is *−∞-guarded symmetrically* — so this switch chooses **speed, never
  correctness**. Band width, if surfaced, carries a note about its defer-pendant interaction (the finite-band
  caveat from that audit).

---

## 4. The UI flow — three tiers, progressive disclosure

- **Goals** (always visible): a handful of intents — what to sample, the class-balance preset,
  speed-vs-accuracy ("preserve alignments when safe"), topology aggressiveness.
- **Moves** (the registry panel, shipped): grouped by effect class; default-on shown, the rest under a "more
  movers" disclosure; per-move local tuning appears when the move is enabled (done for BMTR).
- **Tuning** (one shared "Sampler tuning" area): the class-weight sliders + only those global policies the
  active moves depend on.

Nothing buried; policies appear where relevant; the default view is goals + default moves.

---

## 5. Data model — what `MoveDescriptor` gains

Pure-data additions (the panel derives everything from them, as it already does for compat):

- `class: EffectClass` (or reuse `samples[0]`'s bucket) — for the class×move grouping + `C_class`.
- `defaultMoveWeight` within-class (the seed `m_i`) — already present as `defaultWeight`; reinterpret as
  within-class.
- `policyDeps: { policy; activeWhen? }[]` — global-policy dependence (conditional).
- `canPreserveAlignment: 'always' | 'conditional' | 'never'` — for the preserve-alignments intent.

Plus two new registries: `GLOBAL_POLICIES` and the class-preset table (`preset → { C_class }`).

---

## 6. Implementation increments (build order)

1. **Data + derived visibility** — add `policyDeps` + `canPreserveAlignment` + `class` to `MoveDescriptor`; a
   `GLOBAL_POLICIES` registry; a derived-visibility function (mirror the compat derivation). No UI yet.
2. **Class × move weights** — the product model in the weight assembly (`w_i = C_class · m_i`,
   within-class-normalized); retarget adaptive weighting to `m_i`; the class-slider strip + presets in the
   panel.
3. **Global policy surfacing** — render the union of active-move policy deps as the shared tuning controls;
   wire "preserve alignments when safe" to each move's realign selection (honoring `canPreserveAlignment`);
   surface band width + the attachment rule as policies.
4. **Per-class ESS guidance** — per-class structure-ESS-per-second on the dashboard + the plain-language
   "class starving → rebalance" suggestion with a one-click nudge.

Each increment is independently shippable; (1) is pure data and unblocks the rest.

---

## 7. Open questions / caveats

- **Default `C_class` profile** — needs a re-run of the (stale) M3 hyperparameter screen to ground the
  defaults + the presets on current-kernel evidence.
- **"Auto-balance classes"** — deferred; robustness of adapting the cross-class balance is unproven.
- **`canPreserveAlignment` per move** — must be filled honestly per move (some topology moves cannot preserve
  DB-safely for certain reattachments); the DB audit's condition is the reference.
- **Preset ↔ manifest** — presets are UI sugar that resolve to concrete `C_class` values; only the resolved
  weights enter the manifest (a preset is not itself a binding option — it's a shortcut that sets bindings).
