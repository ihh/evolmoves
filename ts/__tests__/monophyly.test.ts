/**
 * F3.3 monophyly constraint (Extension I, `\secref{pluggableattach}`).
 *
 * The DB-critical piece is `graftKeepsClades` — the candidate-filter predicate.  It is
 * validated against an INDEPENDENT brute force: build the FULL regrafted tree (with the
 * pruned subtree's real multi-leaf structure) and test `isMonophyletic` directly.  The
 * collapsed predicate must agree with the full-tree answer for every candidate edge.
 */
import { makeBranchKey, BranchKey, Node, Tree, isMonophyletic, parseBranch, GetTreeNodes } from '../tree';
import { graftKeepsClades, monophylyConstraintTerm, resolveClades, firstNonConformingClade } from '../timetree/monophyly';

// Original tree, rooted at 8:
//   x-subtree: leaves 0,1 under x=5;  j=6 = parent(x, c=2);  i=7 = parent(j, d=3);
//   root 8 = parent(i, e=4).
// Prune j=6, neighbour x=5 (i=7 toward root, k=2), giving the contracted tree Tprime.
const X = new Set<Node>([0, 1]);                 // pruned subtree leaves
const xNode = 5;
// Tprime (x-subtree + j removed, i–k contracted): 7 joins {2,3,8}, 8 joins {7,4}. Root 8.
const Tprime: Tree = new Set<BranchKey>([
    makeBranchKey(2, 7), makeBranchKey(3, 7), makeBranchKey(7, 8), makeBranchKey(4, 8),
]);
const ROOT = 8;
const xSubtreeBranches = [makeBranchKey(0, 5), makeBranchKey(1, 5)];

const S = (...xs: number[]) => new Set<Node>(xs);

/** Build the FULL regrafted tree (real x-subtree) for grafting x onto edge (l,n) of Tprime. */
function fullRegraft(l: Node, n: Node): Tree {
    let jNew = xNode;
    for (const nd of GetTreeNodes(Tprime)) if (nd > jNew) jNew = nd;
    jNew += 1;
    const t = new Set<BranchKey>(Tprime);
    t.delete(makeBranchKey(l, n));
    t.add(makeBranchKey(l, jNew)); t.add(makeBranchKey(jNew, n)); t.add(makeBranchKey(jNew, xNode));
    for (const b of xSubtreeBranches) t.add(b);        // x's real subtree
    return t;
}

/** Oriented candidate edges of Tprime (parent, child) rooted at ROOT. */
const edges: { parent: Node; child: Node }[] = [
    { parent: 8, child: 7 }, { parent: 8, child: 4 },
    { parent: 7, child: 2 }, { parent: 7, child: 3 },
];

describe('graftKeepsClades vs brute-force full-tree monophyly', () => {
    // Clades over the REAL leaves (laminar with X={0,1}): =X, X⊂C, disjoint, and multi.
    const cladeSets = [S(0, 1), S(0, 1, 2), S(2, 3), S(0, 1, 2, 3)];
    for (const clade of cladeSets) {
        it(`agrees for every candidate edge — clade {${[...clade].join(',')}}`, () => {
            for (const e of edges) {
                const collapsed = graftKeepsClades(Tprime, ROOT, xNode, X, e, [clade]);
                const full = isMonophyletic(clade, fullRegraft(e.parent, e.child), ROOT);
                expect(collapsed).toBe(full);
            }
        });
    }

    it('multiple clades: AND of per-clade brute force', () => {
        const clades = [S(0, 1), S(0, 1, 2), S(2, 3)];
        for (const e of edges) {
            const collapsed = graftKeepsClades(Tprime, ROOT, xNode, X, e, clades);
            const full = clades.every((c) => isMonophyletic(c, fullRegraft(e.parent, e.child), ROOT));
            expect(collapsed).toBe(full);
        }
    });
});

describe('graftKeepsClades — expected feasible edges (hand-checked)', () => {
    const feasible = (clade: Set<Node>) =>
        edges.filter((e) => graftKeepsClades(Tprime, ROOT, xNode, X, e, [clade]))
             .map((e) => `${e.parent}->${e.child}`).sort();
    it('C = X = {0,1}: every edge feasible (moved subtree keeps the clade)', () => {
        expect(feasible(S(0, 1)).length).toBe(edges.length);
    });
    it('C = {0,1,2} (X⊂C): only grafting onto the parent-edge of leaf 2', () => {
        expect(feasible(S(0, 1, 2))).toEqual(['7->2']);
    });
    it('C = {2,3} (disjoint from X): only grafting OUTSIDE the {2,3} subtree', () => {
        expect(feasible(S(2, 3))).toEqual(['8->4', '8->7']);
    });
    it('empty clade list ⇒ all feasible', () => {
        for (const e of edges) expect(graftKeepsClades(Tprime, ROOT, xNode, X, e, [])).toBe(true);
    });
});

describe('monophylyConstraintTerm', () => {
    // A tiny history whose nodeName maps a..e to the leaves of `fullRegraft` at an edge.
    const tree = fullRegraft(8, 7);   // some valid full tree with leaves 0,1,2,3,4
    const nameToNode = new Map<string, number>([['a', 0], ['b', 1], ['c', 2], ['d', 3], ['e', 4]]);
    const nodeToName = new Map<number, string>([...nameToNode].map(([k, v]) => [v, k] as [number, string]));
    const history: any = { tree, nodeName: { nameToNode, nodeToName }, branchLength: new Map(), pairwise: undefined, seqs: new Map(), seqLen: new Map() };

    const stateOf = (h: any) => ({ history: h, extra: new Map() });   // Mode-1 (max-id root)

    it('resolveClades maps taxon names to leaf nodes', () => {
        const r = resolveClades([{ name: 'ab', taxa: ['a', 'b'] }], history);
        expect(r[0]).toEqual(S(0, 1));
    });
    it('logProb = 0 when the constrained clade is monophyletic', () => {
        const term = monophylyConstraintTerm({ clades: [{ name: 'ab', taxa: ['a', 'b'] }] });
        expect(term.logProb(stateOf(history) as any)).toBe(0);
    });
    it('logProb = −∞ when it is not a clade', () => {
        const term = monophylyConstraintTerm({ clades: [{ name: 'ce', taxa: ['c', 'e'] }] });
        // {c,e} = {2,4}: not a clade under the max-id root (their MRCA subtends more leaves).
        expect(term.logProb(stateOf(history) as any)).toBe(-Infinity);
    });
    it('firstNonConformingClade reports the violated clade / null', () => {
        const root = 9;  // max-id root of fullRegraft(8,7)
        expect(firstNonConformingClade([{ name: 'ab', taxa: ['a', 'b'] }], history, root)).toBeNull();
        expect(firstNonConformingClade([{ name: 'ce', taxa: ['c', 'e'] }], history, root)).toBe('ce');
    });
    it('resolveClades throws on an unknown taxon', () => {
        const term = monophylyConstraintTerm({ clades: [{ taxa: ['a', 'zzz'] }] });
        expect(() => term.logProb(stateOf(history) as any)).toThrow(/not found/);
    });
});
