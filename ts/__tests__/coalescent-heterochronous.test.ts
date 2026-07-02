/**
 * F3.5 heterochronous (serial) coalescent (`\secref{coalescent}`, Rodrigo-Felsenstein 1999):
 * `coalescentIntervals` builds `S = Σ_i C(k_i,2) w_i` over the merged sampling+coalescence
 * timeline (k up at each dated tip going back, down at each coalescence).  Checks the
 * merged-timeline S against hand values, the Kingman reduction (contemporaneous = the old walk),
 * and translation invariance.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { coalescentIntervals, coalescentLogDensity, coalescentLogDensityFromS } from '../timetree/coalescent';

// 3-leaf tree: leaves 0,1,2; internal 3 = parent(0,1); root 4 = parent(3,2).
const tree: Tree = new Set<BranchKey>([
    makeBranchKey(0, 3), makeBranchKey(1, 3), makeBranchKey(3, 4), makeBranchKey(2, 4),
]);
const NT = (l0: number, l1: number, l2: number, i3: number, i4: number) =>
    new Map<Node, number>([[0, l0], [1, l1], [2, l2], [3, i3], [4, i4]]);

describe('coalescentIntervals — heterochronous merged timeline', () => {
    it('contemporaneous (all leaves at 0): S = 3·0.5 + 1·0.5 = 2.0 (Kingman)', () => {
        const { N, S } = coalescentIntervals(tree, NT(0, 0, 0, 0.5, 1.0));
        expect(N).toBe(3);
        expect(S).toBeCloseTo(3 * 0.5 + 1 * 0.5, 12);   // C(3,2)·0.5 + C(2,2)·0.5
    });

    it('dated tip C@0.3: S = C(2,2)·0.3 + C(3,2)·0.2 + C(2,2)·0.5 = 1.4', () => {
        // Below C's sampling only {A,B} are extant (k=2); above it k=3 until the first coalescence.
        const { S } = coalescentIntervals(tree, NT(0, 0, 0.3, 0.5, 1.0));
        expect(S).toBeCloseTo(1 * 0.3 + 3 * 0.2 + 1 * 0.5, 12);
    });

    it('matches the contemporaneous coalescentLogDensity when all leaves are 0', () => {
        const nt = NT(0, 0, 0, 0.5, 1.0);
        const { N, S } = coalescentIntervals(tree, nt);
        for (const Ne of [0.5, 1.0, 2.7]) {
            expect(coalescentLogDensityFromS(S, N, Ne)).toBeCloseTo(coalescentLogDensity([0.5, 1.0], N, Ne), 12);
        }
    });

    it('single sampling time (all leaves at the SAME age a): reduces to Kingman shifted by a', () => {
        // All 3 tips at age a=0.2 ⇒ from a it is the contemporaneous walk: S = 3·(t3−a) + 1·(t4−t3).
        const a = 0.2;
        const { S } = coalescentIntervals(tree, NT(a, a, a, 0.5, 1.0));
        expect(S).toBeCloseTo(3 * (0.5 - a) + 1 * (1.0 - 0.5), 12);
    });

    it('translation invariant: shifting ALL node ages by a constant leaves S unchanged', () => {
        const s0 = coalescentIntervals(tree, NT(0, 0, 0.3, 0.5, 1.0)).S;
        const s1 = coalescentIntervals(tree, NT(0.7, 0.7, 1.0, 1.2, 1.7)).S;   // +0.7 everywhere
        expect(s1).toBeCloseTo(s0, 12);
    });

    it('a dated tip OLDER than a coalescence raises k across it (order matters)', () => {
        // C sampled at 0.6, ABOVE the (0,1) coalescence at 0.5: over [0.5,0.6] only ONE lineage
        // (the {0,1} ancestor) is extant ⇒ C(1,2)=0 contributes nothing there.
        const { S } = coalescentIntervals(tree, NT(0, 0, 0.6, 0.5, 1.0));
        // intervals: [0,0.5] k=2 → C(2,2)·0.5=0.5; [0.5,0.6] k=1 → 0; [0.6,1.0] k=2 → C(2,2)·0.4=0.4.
        expect(S).toBeCloseTo(1 * 0.5 + 0 + 1 * 0.4, 12);
    });
});
