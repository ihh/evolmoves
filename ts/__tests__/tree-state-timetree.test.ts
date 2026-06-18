/**
 * F3 time-tree (Mode 2) representation layer (\secref{timetree}).  Covers the
 * derived branch lengths B_n = clockRate_n * (t_parent - t_n), the Mode-1
 * fallback (unchanged), the mode mutual-exclusion validator, and the
 * snapshot-restored string-key coercion in the node-time accessor.
 */
import { makeBranchKey, BranchKey, Node, Tree, BranchLengthMap } from '../tree';
import { StateSlot } from '../priors';
import {
    branchLengthsFromState, deriveBranchLengths, branchLengthsStateSlot,
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    nodeTimesFromState, isTimeTreeMode, validateTreeStateMode,
} from '../tree-state';

// 3-leaf rooted tree: leaves 0,1,2 (age 0); internal 3 = parent(0,1) at 0.5;
// root 4 at 1.0, parent of 3 and 2.
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const root: Node = 4;
const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0.5], [4, 1.0]]);
const clockRates = new Map<BranchKey, number>([
    [makeBranchKey(0, 3), 2.0],
    [makeBranchKey(1, 3), 3.0],
    [makeBranchKey(3, 4), 1.5],
    [makeBranchKey(2, 4), 0.5],
]);
const mode2Extra = (): Map<string, StateSlot> => new Map<string, StateSlot>([
    ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
    ['tree.clockRates', clockRatesStateSlot(clockRates)],
    ['tree.root', rootStateSlot(root)],
]);

describe('F3 time-tree representation (Mode 2)', () => {
    it('derives B_n = rate * (t_parent - t_child)', () => {
        const bl = deriveBranchLengths(mode2Extra(), tree);
        expect(bl.get(makeBranchKey(0, 3))!).toBeCloseTo(2.0 * 0.5, 12); // dur 0.5
        expect(bl.get(makeBranchKey(1, 3))!).toBeCloseTo(3.0 * 0.5, 12); // dur 0.5
        expect(bl.get(makeBranchKey(3, 4))!).toBeCloseTo(1.5 * 0.5, 12); // dur t4-t3 = 0.5
        expect(bl.get(makeBranchKey(2, 4))!).toBeCloseTo(0.5 * 1.0, 12); // dur t4-t2 = 1.0
        expect(bl.size).toBe(4);
    });

    it('branchLengthsFromState dispatches to Mode 2 when both slots present', () => {
        const bl = branchLengthsFromState(mode2Extra(), tree, new Map());
        expect(bl.get(makeBranchKey(2, 4))!).toBeCloseTo(0.5, 12);
        expect(isTimeTreeMode(mode2Extra())).toBe(true);
    });

    it('Mode 1 unchanged: no time-tree slots -> base (identity fast path) or slot', () => {
        const base: BranchLengthMap = new Map([[makeBranchKey(0, 3), 0.7]]);
        expect(branchLengthsFromState(new Map(), tree, base)).toBe(base); // identity
        const slotted = new Map<string, StateSlot>([['tree.branchLengths', branchLengthsStateSlot(base)]]);
        expect(branchLengthsFromState(slotted, tree, new Map()).get(makeBranchKey(0, 3))).toBe(0.7);
        expect(isTimeTreeMode(slotted)).toBe(false);
    });

    it('validateTreeStateMode: mode1 / mode2 / conflict / incomplete', () => {
        expect(validateTreeStateMode(new Map([['tree.branchLengths', branchLengthsStateSlot(new Map())]]))).toBe('mode1');
        expect(validateTreeStateMode(new Map())).toBe('mode1'); // empty = Mode 1 default
        expect(validateTreeStateMode(mode2Extra())).toBe('mode2');
        const conflict = mode2Extra();
        conflict.set('tree.branchLengths', branchLengthsStateSlot(new Map()));
        expect(() => validateTreeStateMode(conflict)).toThrow(/mode conflict/);
        const incomplete = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ]);
        expect(() => validateTreeStateMode(incomplete)).toThrow(/incomplete Mode-2/);
    });

    it('node-time accessor coerces snapshot-restored string keys', () => {
        // After a serialize->deserialize round-trip the RealMap codec yields
        // STRING keys; the accessor must coerce them back to numeric Node.
        const stringKeyed = new Map<string, number>();
        for (const [k, v] of nodeTimes) stringKeyed.set(String(k), v);
        const extra = new Map<string, StateSlot>([['tree.nodeTimes', { kind: 'RealMap', value: stringKeyed }]]);
        const nt = nodeTimesFromState(extra)!;
        expect(nt.get(3)).toBe(0.5);
        expect(nt.get(4)).toBe(1.0);
    });

    it('derivation throws on incomplete Mode-2 state (missing root)', () => {
        const noRoot = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
            ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ]);
        expect(() => deriveBranchLengths(noRoot, tree)).toThrow(/tree.root slot absent/);
    });
});
