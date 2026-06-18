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
import { BranchLengthMap, Tree, Node, BranchKey, makeBranchKey, GetTreeNodes, Parent, degree } from './tree';
import { StateSlot } from './priors';
import { Real } from './mathutil';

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
        doc: 'Mode-1 (free-branch unrooted tree) canonical per-branch length storage: `Map<BranchKey, Real>` where keys are the canonical `makeBranchKey(min, max)` BranchKey values from `ts/tree.ts`.  System-owned (the runner manages the slot lifecycle); no LogTargetTerm should claim this in its stateSchema.  Mutually exclusive with the Mode-2 `tree.nodeTimes` + `tree.clockRates` slots.',
    },
    // --- F3.2 Phase 2 / F3 time-tree (Mode 2) slots (\secref{timetree}) ---
    // Presence of BOTH `tree.nodeTimes` and `tree.clockRates` selects Mode 2;
    // `branchLengthsFromState` then DERIVES B_n = clockRate_n * (t_parent - t_n)
    // (\eqref{eq:timetreebranchlength}).  Mutually exclusive with Mode 1
    // (`tree.branchLengths`) — enforced by `validateTreeStateMode`.
    'tree.nodeTimes': {
        kind: 'RealMap',
        doc: 'Mode-2 node ages: `Map<Node, Real>`, time before present (leaves at 0 unless tip-dated; root oldest).  Stored with numeric `Node` keys; `nodeTimesFromState` coerces snapshot-restored string keys back to `Node`.',
    },
    'tree.clockRates': {
        kind: 'RealMap',
        doc: 'Mode-2 per-branch clock rates: `Map<BranchKey, Real>`, one rate per parent-edge.  Paired with `tree.nodeTimes`.',
    },
    'tree.root': {
        kind: 'IntegerArray',
        doc: 'Mode-2 root node, stored as a length-1 `[root]` IntegerArray (the oldest node; orients the parent/child of every branch for the length derivation).',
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
    tree: Tree,
    baseBranchLengths: BranchLengthMap,
): BranchLengthMap {
    // Mode 2 (\secref{timetree}): both time-tree slots present ⇒ DERIVE the
    // branch lengths from node ages + clock rates.  Checked first so a chain
    // that (erroneously) carries both Mode-1 and Mode-2 slots still derives;
    // `validateTreeStateMode` rejects that configuration at chain start.
    if (extra.has('tree.nodeTimes') && extra.has('tree.clockRates')) {
        return deriveBranchLengths(extra, tree);
    }
    const slot = extra.get('tree.branchLengths');
    if (slot === undefined) return baseBranchLengths;
    return slot.value as BranchLengthMap;
}

/** `true` iff the chain is in Mode 2 (time-tree): both node-times and
 *  clock-rates slots are populated. */
export function isTimeTreeMode(extra: Map<string, StateSlot>): boolean {
    return extra.has('tree.nodeTimes') && extra.has('tree.clockRates');
}

/** Read the Mode-2 node ages, coercing snapshot-restored string keys back to
 *  numeric `Node` (the `RealMap` codec deserializes object keys as strings). */
export function nodeTimesFromState(extra: Map<string, StateSlot>): Map<Node, Real> | undefined {
    const slot = extra.get('tree.nodeTimes');
    if (slot === undefined) return undefined;
    const raw = slot.value as Map<Node | string, Real>;
    const out = new Map<Node, Real>();
    for (const [k, v] of raw) out.set(typeof k === 'number' ? k : Number(k), v);
    return out;
}

/** Read the Mode-2 per-branch clock rates (string keys coerced to `BranchKey`). */
export function clockRatesFromState(extra: Map<string, StateSlot>): Map<BranchKey, Real> | undefined {
    const slot = extra.get('tree.clockRates');
    if (slot === undefined) return undefined;
    const raw = slot.value as Map<BranchKey | string, Real>;
    const out = new Map<BranchKey, Real>();
    for (const [k, v] of raw) out.set((typeof k === 'number' ? k : Number(k)) as BranchKey, v);
    return out;
}

/** Read the Mode-2 root node from the `tree.root` slot. */
export function rootFromState(extra: Map<string, StateSlot>): Node | undefined {
    const slot = extra.get('tree.root');
    if (slot === undefined) return undefined;
    const arr = slot.value as number[];
    return arr.length > 0 ? arr[0] : undefined;
}

/** Build the Mode-2 `'tree.nodeTimes'` slot (defensive copy). */
export function nodeTimesStateSlot(t: Map<Node, Real>): StateSlot {
    return { kind: 'RealMap', value: new Map(t) };
}
/** Build the Mode-2 `'tree.clockRates'` slot (defensive copy). */
export function clockRatesStateSlot(r: Map<BranchKey, Real>): StateSlot {
    return { kind: 'RealMap', value: new Map(r) };
}
/** Build the Mode-2 `'tree.root'` slot. */
export function rootStateSlot(root: Node): StateSlot {
    return { kind: 'IntegerArray', value: [root] };
}

/**
 * Mode-2 branch-length derivation: `B_n = clockRate_n * (t_parent - t_n)` for
 * each branch, oriented by the `tree.root` slot (\eqref{eq:timetreebranchlength}).
 * Throws if a required slot is absent or a node age / clock rate is missing for
 * a branch the tree contains.
 */
export function deriveBranchLengths(extra: Map<string, StateSlot>, tree: Tree): BranchLengthMap {
    const nodeTimes = nodeTimesFromState(extra);
    const clockRates = clockRatesFromState(extra);
    const root = rootFromState(extra);
    if (nodeTimes === undefined) throw new Error('deriveBranchLengths: tree.nodeTimes slot absent');
    if (clockRates === undefined) throw new Error('deriveBranchLengths: tree.clockRates slot absent');
    if (root === undefined) throw new Error('deriveBranchLengths: tree.root slot absent (Mode 2 is rooted)');
    const out: BranchLengthMap = new Map();
    for (const n of GetTreeNodes(tree)) {
        if (n === root) continue;
        const p = Parent(n, tree, root);
        if (p === null) continue; // non-root node always has a parent; defensive
        const bk = makeBranchKey(n, p);
        const tp = nodeTimes.get(p);
        const tn = nodeTimes.get(n);
        const rate = clockRates.get(bk);
        if (tp === undefined || tn === undefined) throw new Error(`deriveBranchLengths: missing node age for branch ${bk}`);
        if (rate === undefined) throw new Error(`deriveBranchLengths: missing clock rate for branch ${bk}`);
        out.set(bk, rate * (tp - tn));
    }
    return out;
}

/**
 * Start-of-run validator (\secref{timetree}): a chain's tree-state must be
 * exactly one of Mode 1 (`tree.branchLengths`) or Mode 2 (`tree.nodeTimes` +
 * `tree.clockRates` + `tree.root`).  Throws on a mixed or incomplete
 * configuration.  Returns the resolved mode.
 */
export function validateTreeStateMode(extra: Map<string, StateSlot>): 'mode1' | 'mode2' {
    const hasBL = extra.has('tree.branchLengths');
    const hasNT = extra.has('tree.nodeTimes');
    const hasCR = extra.has('tree.clockRates');
    const hasRoot = extra.has('tree.root');
    const mode2Any = hasNT || hasCR || hasRoot;
    if (hasBL && mode2Any) {
        throw new Error('tree-state mode conflict: both Mode-1 (tree.branchLengths) and Mode-2 (tree.nodeTimes/clockRates/root) slots are present; exactly one mode is allowed.');
    }
    if (mode2Any) {
        if (!(hasNT && hasCR && hasRoot)) {
            const missing = [!hasNT && 'tree.nodeTimes', !hasCR && 'tree.clockRates', !hasRoot && 'tree.root'].filter(Boolean).join(', ');
            throw new Error(`incomplete Mode-2 tree state: missing ${missing} (need all of tree.nodeTimes, tree.clockRates, tree.root).`);
        }
        return 'mode2';
    }
    return 'mode1';
}

/** Minimal view of a term for the calibration check: just whether it declares
 *  itself a rate–time calibration source.  (Structural type to keep tree-state
 *  decoupled from the full `LogTargetTerm` in priors.ts.) */
export interface CalibrationCapableTerm {
    providesTimeCalibration?: boolean;
}

/**
 * F3 rate–time calibration mandate (\secref{calibration}): a Mode-2 (time-tree)
 * chain MUST carry at least one calibration source, because aligned sequence
 * data constrains only the products `B_n = clockRate_n * dur_n` — the rate and
 * time axes are jointly unidentified from likelihood alone.  The four sources:
 *   (1) tip dates — at least one leaf with a nonzero sampling age in
 *       `tree.nodeTimes` (input data, detected structurally here);
 *   (2) a node-age (MRCA) prior, (3) a prior on the overall clock rate, or
 *       (4) an informative tree prior whose parameters fix the height scale —
 *       each a `LogTargetTerm` declaring `providesTimeCalibration = true`.
 * Throws if none of (1)–(4) is present.  Mode-1 callers should not invoke this.
 */
export function validateCalibrationMandate(
    terms: ReadonlyArray<CalibrationCapableTerm>,
    extra: Map<string, StateSlot>,
    tree: Tree,
): void {
    // Source (1): tip dates — any leaf (degree <= 1) carries a nonzero age.
    let hasTipDates = false;
    const nodeTimes = nodeTimesFromState(extra);
    if (nodeTimes !== undefined) {
        for (const n of GetTreeNodes(tree)) {
            if (degree(n, tree) <= 1) {
                const t = nodeTimes.get(n);
                if (t !== undefined && t > 0) { hasTipDates = true; break; }
            }
        }
    }
    // Sources (2)–(4): a term declares itself a calibration source.
    const hasTermCalibration = terms.some(t => t.providesTimeCalibration === true);
    if (!hasTipDates && !hasTermCalibration) {
        throw new Error(
            'Mode-2 (time-tree) chain lacks a rate–time calibration source (\\secref{calibration}): ' +
            'provide tip dates (a nonzero leaf age), a node-age prior, a prior on the overall clock rate, ' +
            'or an informative tree prior (e.g. the constant-size coalescent).');
    }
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
