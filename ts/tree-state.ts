/**
 * F3.2 prerequisite — canonical tree-state slot registry + branch-length
 * factory.
 *
 * Architectural pattern: mirrors the F5.5 Phase 3a `TKF92_SLOT_SPECS` +
 * `tkf92ParamsFromState` mechanism in `ts/tkf.ts`, generalised to tree
 * state.  Canonical slots in `ChainState.extra` declare the "ingredients"
 * (today: just the branch lengths themselves; with Phase 2 of F3.2 the
 * time-tree slots `'tree.nodeTimes'` and `'tree.clockRates'` will join the
 * registry), and a factory function reads the slots and assembles a
 * `BranchLengthMap` for downstream consumers (Felsenstein, Pair-HMM).
 *
 * Stage A of the F3.2 migration (this commit): infrastructure only.  The
 * runner populates the `'tree.branchLengths'` slot at chain start from
 * `initialHistory.branchLength` and mirrors `history.branchLength` into
 * the slot after each accepted move.  Operators continue to mutate
 * `history.branchLength` directly as today.  Subsequent stages migrate
 * operators to write via `extraPatch` instead.
 *
 * Slot ownership: `'tree.branchLengths'` is SYSTEM-OWNED — no
 * `LogTargetTerm` claims it via `stateSchema`.  The runner manages the
 * slot's lifecycle directly.  `validateCanonicalSlotOwnership` is NOT
 * applied to this slot (the validator is for term-owned slots).
 */
import { BranchLengthMap, Tree } from './tree';
import { StateSlot } from './priors';

/** Spec for a canonical tree-state slot. */
export interface TreeStateSlotSpec {
    kind: string;
    doc: string;
}

/** Canonical tree-state slot registry.  Reserved names; system-managed by
 *  the runner, not claimed by terms.  See module doc for the architectural
 *  pattern. */
export const TREE_STATE_SLOT_SPECS = {
    'tree.branchLengths': {
        kind: 'RealMap',
        doc: 'Canonical per-branch length storage: `Map<BranchKey, Real>` where keys are the canonical `makeBranchKey(min, max)` BranchKey values from `ts/tree.ts`.  System-owned (the runner manages the slot lifecycle); no LogTargetTerm should claim this in its stateSchema.  Phase 2 of F3.2 adds the mutually-exclusive `tree.nodeTimes` + `tree.clockRates` slots for time-tree mode; presence of `tree.branchLengths` indicates Mode 1 (free-branch unrooted tree).',
    },
} as const satisfies Record<string, TreeStateSlotSpec>;

/** Type of a canonical tree-state slot name. */
export type TreeStateSlotName = keyof typeof TREE_STATE_SLOT_SPECS;

/**
 * F3.2 factory function: assemble a `BranchLengthMap` from chain extra-state.
 *
 * Stage A (this commit): if the `'tree.branchLengths'` slot is set, return
 * its value (a `Map<BranchKey, Real>`); else fall through to
 * `baseBranchLengths` (typically the initial-history branch lengths).  No
 * Mode 2 dispatch yet.
 *
 * The factory always returns the SAME Map object on identity-fast-path when
 * no relevant slot is present — analogous to `tkf92ParamsFromState`'s
 * baseParams identity short-circuit.
 *
 * @param extra              The chain's `ChainState.extra` map.
 * @param tree               Current tree topology (unused in Stage A; reserved
 *                           for Mode 2's time-tree branch-length derivation).
 * @param baseBranchLengths  Fallback when no canonical slot is set.
 * @returns                  Assembled `BranchLengthMap`.
 */
export function branchLengthsFromState(
    extra: Map<string, StateSlot>,
    _tree: Tree,
    baseBranchLengths: BranchLengthMap,
): BranchLengthMap {
    const slot = extra.get('tree.branchLengths');
    if (slot === undefined) return baseBranchLengths;
    return slot.value as BranchLengthMap;
}

/**
 * F3.2 Stage A helper: build a `'tree.branchLengths'` `StateSlot` from a
 * `BranchLengthMap`.  Used by the runner at chain start to seed the slot,
 * and after each accepted move to mirror `history.branchLength` into the
 * slot.  The map is COPIED defensively so subsequent mutations to
 * `history.branchLength` don't alias into the snapshot.
 */
export function branchLengthsStateSlot(bl: BranchLengthMap): StateSlot {
    return { kind: 'RealMap', value: new Map(bl) };
}
