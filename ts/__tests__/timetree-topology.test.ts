/**
 * F3 increment 6 groundwork — time-valid attachment density (\secref{timevalidspr}).
 * Pure unit checks of the valid-edge enumeration and the attachment log-density
 * on a hand-computed 4-leaf timed tree.  (The full augmented-MH subtree-slide
 * that consumes these is tracked in the increment-6 handoff note.)
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { timeValidEdges, timeValidAttachmentLogDensity, sampleTimeValidAttachment } from '../timetree/topology';
import { seededRNG } from '../rng';

const mk = makeBranchKey;
// ((A,B)X,(C,D)Y)R: leaves 0..3 @0; X=4 @0.3; Y=5 @0.5; R=6 @1.0.
const tree: Tree = new Set<BranchKey>([mk(0, 4), mk(1, 4), mk(2, 5), mk(3, 5), mk(4, 6), mk(5, 6)]);
const root: Node = 6;
const times = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0.3], [5, 0.5], [6, 1.0]]);

describe('timeValidEdges (\\secref{timevalidspr})', () => {
    it('all 6 edges valid for a young pruned subtree (xAge=0.2); widths hand-checked', () => {
        const edges = timeValidEdges(tree, times, root, 0.2);
        expect(edges.length).toBe(6);
        const w = new Map(edges.map(e => [e.edge, e.width]));
        expect(w.get(mk(0, 4))!).toBeCloseTo(0.1, 12); // (0.2,0.3)
        expect(w.get(mk(1, 4))!).toBeCloseTo(0.1, 12);
        expect(w.get(mk(2, 5))!).toBeCloseTo(0.3, 12); // (0.2,0.5)
        expect(w.get(mk(3, 5))!).toBeCloseTo(0.3, 12);
        expect(w.get(mk(4, 6))!).toBeCloseTo(0.7, 12); // (max(0.2,0.3)=0.3, 1.0)
        expect(w.get(mk(5, 6))!).toBeCloseTo(0.5, 12); // (max(0.2,0.5)=0.5, 1.0)
        expect(edges.reduce((a, e) => a + e.width, 0)).toBeCloseTo(2.0, 12);
    });

    it('cherry edges drop out when the pruned subtree is older than them (xAge=0.4)', () => {
        const edges = timeValidEdges(tree, times, root, 0.4);
        const keys = new Set(edges.map(e => e.edge));
        expect(keys.has(mk(0, 4))).toBe(false); // t_parent 0.3 < 0.4
        expect(keys.has(mk(1, 4))).toBe(false);
        expect(keys.has(mk(2, 5))).toBe(true);  // 0.5 > 0.4
        expect(keys.has(mk(4, 6))).toBe(true);  // window (max(0.4,0.3)=0.4, 1.0)
        expect(edges.length).toBe(4);
        const wCherryY = edges.find(e => e.edge === mk(2, 5))!.width;
        expect(wCherryY).toBeCloseTo(0.1, 12); // (0.4, 0.5)
    });

    it('no valid edge when the pruned subtree is older than the root (needs the WB root case)', () => {
        expect(timeValidEdges(tree, times, root, 1.5).length).toBe(0);
    });

    it('windowLo respects max(xAge, t_child); windowHi = t_parent', () => {
        const e = timeValidEdges(tree, times, root, 0.2).find(x => x.edge === mk(5, 6))!;
        expect(e.parent).toBe(6); expect(e.child).toBe(5);
        expect(e.windowLo).toBeCloseTo(0.5, 12); // max(0.2, t_5=0.5)
        expect(e.windowHi).toBeCloseTo(1.0, 12); // t_6
    });
});

describe('time-valid attachment density', () => {
    it('log-density is −log(|edges| · width); reused for forward and reverse', () => {
        const edges = timeValidEdges(tree, times, root, 0.2);
        const chosen = edges.find(e => e.edge === mk(2, 5))!; // width 0.3, 6 edges
        expect(timeValidAttachmentLogDensity(edges, chosen)).toBeCloseTo(-Math.log(6) - Math.log(0.3), 12);
        expect(timeValidAttachmentLogDensity([], chosen)).toBe(-Infinity);
    });

    it('sampleTimeValidAttachment draws an age in the window with the matching density', () => {
        const edges = timeValidEdges(tree, times, root, 0.2);
        const rng = seededRNG(20260617);
        for (let i = 0; i < 5000; i++) {
            const { edge, age, logDensity } = sampleTimeValidAttachment(rng, edges);
            expect(age).toBeGreaterThanOrEqual(edge.windowLo - 1e-12);
            expect(age).toBeLessThanOrEqual(edge.windowHi + 1e-12);
            expect(logDensity).toBeCloseTo(-Math.log(edges.length) - Math.log(edge.width), 12);
        }
    });

    it('sampled edges are uniform over the valid set (chi-square sanity)', () => {
        const edges = timeValidEdges(tree, times, root, 0.2); // 6 equally-likely edges
        const rng = seededRNG(42);
        const counts = new Map<BranchKey, number>();
        const M = 60000;
        for (let i = 0; i < M; i++) {
            const { edge } = sampleTimeValidAttachment(rng, edges);
            counts.set(edge.edge, (counts.get(edge.edge) ?? 0) + 1);
        }
        const expected = M / edges.length;
        for (const e of edges) {
            expect(counts.get(e.edge)!).toBeGreaterThan(expected * 0.9);
            expect(counts.get(e.edge)!).toBeLessThan(expected * 1.1);
        }
    });
});
