# State-migration playbook

A template for "this state should live in `ChainState.extra`, not as a
History field" migrations.  Proven on F3.2 Phase 1 (branch lengths,
2026-06-11); reusable for F2.6 seqLen and any future state migration.

## When to apply

You have a History field (`history.branchLength`, `history.seqLen`, ...)
that:

- Multiple plugins want to read (so it shouldn't be plugin-owned in
  `extra` keyed by plugin name).
- Has multiple proposed representations (e.g., free branch lengths vs
  derived-from-node-times under different modes).
- Is being mutated by operators in ways that make snapshot/resume,
  cross-plugin composition, or future representation alternatives hard.

The migration moves state ownership to a canonical slot in
`ChainState.extra`, accessed via a factory function (analogous to
`tkf92ParamsFromState`).  Consumers continue reading `history.<field>`
as a derived view; operators write to `extraPatch` instead of mutating
`history.<field>` directly.

## Pre-work: capture a bit-identicality baseline

Before touching any production code, write a regression test that pins
the pre-migration chain trajectory.  Pattern (from
`ts/__tests__/branch-length-migration-bit-identical.test.ts`):

1. Run a seeded chain (`seed = …`, `numIterations = 30`,
   `moveWeights = { every-move-type: 1 }`).
2. Per iter, capture: `iter`, `moveType`, `logHR`, `accepted`,
   post-move per-`<field>` values.
3. Encode each `Real` as 16-hex-char IEEE 754 bits (`new
   Float64Array(buf)[0] = x; bytes.map(toHex).join('')`).  This is
   bit-exact comparison, not "within tolerance".
4. Write the trace to a golden JSON in `ts/__tests__/__data__/`.
5. On subsequent runs, deserialize the golden and assert exact match.
6. Add an env-var escape (`EVOLMOVES_WRITE_<X>_GOLDEN=1`) to recapture.

The golden file is checked in.  After each migration stage, the test must
pass — any RNG-consumption drift, any numerical regression, fails fast
with a per-iter mismatch report.

## The four-stage migration

### Stage A — slot infrastructure, no operator changes

**Goal:** Establish the canonical slot + factory; operators continue
mutating `history.<field>` directly.  Zero behavioural change.

Steps:

1. New module `ts/<thing>-state.ts` exporting:
   - `<X>_STATE_SLOT_SPECS` registry of canonical slot names + kinds + docs
     (analogous to `TKF92_SLOT_SPECS`).
   - `<thing>FromState(extra, history, base)` factory: reads the slot
     if set, else returns base.
   - `<thing>StateSlot(value)` helper that wraps a value in a
     `StateSlot` (defensive copy if mutable).
2. Runner:
   - At chain start, populate `currentExtra.set('<canonical-slot>',
     <thing>StateSlot(initialHistory.<field>))` after term sampleInitial.
   - After every accepted move, mirror `current.<field>` into the slot
     (`currentExtra.set('<canonical-slot>',
     <thing>StateSlot(current.<field>))`).
3. Snapshot/resume: exclude system-managed slots from serialization
   (they regenerate on resume from `history.<field>`).  Avoids inflating
   snapshot files with redundant data.

Verify: bit-identical test passes (no behavioural change).

### Stage B — migrate the simplest, self-contained operators

**Goal:** Operators that DON'T compose History primitives (e.g.,
TreeScaling, BranchSliding for F3.2) return their new state via
`proposedExtra` instead of mutating `history.<field>` directly.

Steps:

1. For each migration-candidate operator:
   - Add a `proposed<Field>` field to the return.
   - Continue setting `h_prime.<field>` for backward compatibility
     (dual-write).
2. Runner dispatch site for each operator:
   - On accept, wrap the new field value in an extraPatch:
     `patchedExtra.set('<canonical-slot>',
     <thing>StateSlot(result.proposed<Field>))`.
   - Set `outcome.proposedExtra = patchedExtra`.

Verify: bit-identical test passes.

### Stage C — migrate dispatcher-level callers of composite operators

**Goal:** Operators that compose History primitives (e.g., PG/PGA/NNI for
F3.2) carry their new state through dispatchers.  Underlying primitives
still build new History objects inline; dispatchers are the migration
seam.

Steps:

1. Add `currentExtra: Map<string, StateSlot>` parameter to each
   dispatcher function (default to `emptyExtraState()` for backward
   compat).
2. New helper `with<X>Slot(hookExtra, currentExtra, h_prime)`: merges
   the slot into a (possibly hook-produced) proposedExtra.  Returns a
   fresh map.
3. Update each dispatcher's accept-path return:
   `proposedExtra: with<X>Slot(hookExtra, currentExtra, h_prime)`.
4. Update iter-loop call sites to pass `currentExtra` to each
   dispatcher.

Verify: bit-identical test passes.

### Stage D — refactor for forward extension

**Goal:** Extract the parts of move kernels that will diverge between
the current Mode 1 and a planned Mode 2 (or any future variant) into
named helpers.  Pure code re-org.

Steps:

1. Identify the seam.  For F3.2 it was attachment-point selection in
   PG/PGA/NNI/NNIAlign.
2. Extract into a top-level helper with a mode-aware signature
   (Mode-1-only implementation initially):
   ```typescript
   function propose<X>Point(rng, history, /* options */): <Result> | null
   ```
3. Replace the inline code in each kernel with a call to the helper.
4. Document in the helper's docstring what Mode 2 will need to add
   (state-aware filtering, non-trivial logQ density, etc.).

Verify: bit-identical test passes — the helper must consume RNG in the
SAME ORDER as the inline code.

## Commit hygiene

One commit per stage.  Each commit must:

- Have a clear "Stage X — <what>" subject line.
- Reference the prior stage's commit hash in the body for traceability.
- Report fast-suite test count (e.g., "all 725 fast-suite tests pass
  including the bit-identicality regression").
- Be revert-safe: dropping any single stage's commit leaves the chain in
  a working state (provably so via the bit-identical test against the
  current HEAD's golden).

## When NOT to use this playbook

- Pure additions (new state that doesn't replace anything): the
  canonical slot can just go in directly; no migration needed.
- Behavioural CHANGES (not refactors): the regression test should NOT
  pass by definition.  Design separate validation (oracle comparisons,
  SBC, etc.).
- One-off operator tweaks (a new MH step on an existing field): just
  write the kernel; the canonical-slot mechanism gives no benefit at
  that scale.

## Done?

When all four stages are committed and the bit-identicality test
passes at HEAD:

- The new canonical slot is the conceptual source of truth.
- `history.<field>` remains populated for backward compatibility.
- Future consumers can rely on `<thing>FromState(extra, history, base)`.
- Phase 2 work (the actual representation extension that motivated the
  migration) can begin — extending the factory function to dispatch on
  multiple sets of slots, adding the second-representation operators,
  etc.

The F3.2 migration arc — commits `611ebfd` → `3174022` → `496054b` →
`125df75` — is the worked example.
