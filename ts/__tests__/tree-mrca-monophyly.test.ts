/**
 * `tree.ts` MRCA + monophyly helpers (F3.3 / Extension I `\secref{pluggableattach}`).
 * The rooted-clade primitives a monophyly constraint is built on.
 */
import { makeBranchKey, BranchKey, Node, Tree, mrca, isMonophyletic, Descendants, degree } from '../tree';

/** Correct root-oriented subtree-leaf set (NOT `Leaves`, which re-roots at its arg). */
function subtreeLeaves(m: Node, T: Tree, root: Node): Set<Node> {
    const out = new Set<Node>();
    for (const d of Descendants(m, T, root)) if (degree(d, T) === 1) out.add(d);
    return out;
}

// Balanced 4-leaf tree: leaves 0,1,2,3; 4=parent(0,1), 5=parent(2,3), root 6=parent(4,5).
const balanced: Tree = new Set<BranchKey>([
    makeBranchKey(0, 4), makeBranchKey(1, 4),
    makeBranchKey(2, 5), makeBranchKey(3, 5),
    makeBranchKey(4, 6), makeBranchKey(5, 6),
]);
const R = 6;
const S = (...xs: number[]) => new Set<Node>(xs);

describe('mrca', () => {
    it('single leaf ⇒ itself', () => { expect(mrca(S(0), balanced, R)).toBe(0); });
    it('cherry ⇒ its parent', () => {
        expect(mrca(S(0, 1), balanced, R)).toBe(4);
        expect(mrca(S(2, 3), balanced, R)).toBe(5);
    });
    it('cross-clade pair ⇒ root', () => { expect(mrca(S(0, 2), balanced, R)).toBe(6); });
    it('all leaves ⇒ root', () => { expect(mrca(S(0, 1, 2, 3), balanced, R)).toBe(6); });
    it('order-independent (any start member)', () => {
        expect(mrca(S(3, 2), balanced, R)).toBe(5);
        expect(mrca(S(2, 0, 3, 1), balanced, R)).toBe(6);
    });
    it('throws on empty set', () => { expect(() => mrca(S(), balanced, R)).toThrow(/empty/); });
});

describe('isMonophyletic', () => {
    it('true for real clades', () => {
        expect(isMonophyletic(S(0), balanced, R)).toBe(true);          // singleton tip
        expect(isMonophyletic(S(0, 1), balanced, R)).toBe(true);       // cherry
        expect(isMonophyletic(S(2, 3), balanced, R)).toBe(true);       // cherry
        expect(isMonophyletic(S(0, 1, 2, 3), balanced, R)).toBe(true); // whole tree
    });
    it('false for non-clades (MRCA subtends extra leaves)', () => {
        expect(isMonophyletic(S(0, 2), balanced, R)).toBe(false);
        expect(isMonophyletic(S(0, 1, 2), balanced, R)).toBe(false);
        expect(isMonophyletic(S(1, 3), balanced, R)).toBe(false);
    });
    it('empty set is vacuously a clade', () => { expect(isMonophyletic(S(), balanced, R)).toBe(true); });
    it('consistent with the root-oriented subtree leaves of the MRCA', () => {
        for (const set of [S(0, 1), S(2, 3), S(0, 2), S(0, 1, 2)]) {
            const m = mrca(set, balanced, R);
            const lm = subtreeLeaves(m, balanced, R);
            expect(isMonophyletic(set, balanced, R)).toBe(lm.size === set.size);
        }
    });
});

// Caterpillar: leaves 0,1,2,3; 4=parent(0,1), 5=parent(4,2), root 6=parent(5,3).
// Clades: {0,1}, {0,1,2}, {0,1,2,3}. NOT {2,3}, NOT {1,2}.
const caterpillar: Tree = new Set<BranchKey>([
    makeBranchKey(0, 4), makeBranchKey(1, 4),
    makeBranchKey(4, 5), makeBranchKey(2, 5),
    makeBranchKey(5, 6), makeBranchKey(3, 6),
]);
describe('isMonophyletic (caterpillar — nested clades)', () => {
    it('nested clades are monophyletic', () => {
        expect(isMonophyletic(S(0, 1), caterpillar, 6)).toBe(true);
        expect(isMonophyletic(S(0, 1, 2), caterpillar, 6)).toBe(true);
        expect(isMonophyletic(S(0, 1, 2, 3), caterpillar, 6)).toBe(true);
    });
    it('non-nested sets are not', () => {
        expect(isMonophyletic(S(2, 3), caterpillar, 6)).toBe(false);
        expect(isMonophyletic(S(1, 2), caterpillar, 6)).toBe(false);
        expect(isMonophyletic(S(0, 2), caterpillar, 6)).toBe(false);
    });
});
