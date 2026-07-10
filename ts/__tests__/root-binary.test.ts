/**
 * Tree-arity plugin-compatibility (`PluginDescriptor.requiresBinaryTree`) — the warm-start
 * root normalisation (Layer 1, `ts/timetree/root-binary.ts`) + the density clean-reject (Layer 2).
 *
 * Regression for the shared crash where a BioNJ warm start (UNROOTED binary: every internal node
 * degree 3) was handed to a pairwise structured coalescent (MASCO / SEIR-PhyDyn / BDMM), whose
 * per-node `Children()` recursion threw on the designated degree-3 "root".
 */
import { Tree, Node, BranchKey, makeBranchKey, degree, Children, GetTreeNodes } from '../tree';
import { History, BuildMSA } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { insertBinaryRoot } from '../timetree/root-binary';
import { mascotLogDensity } from '../phylogeo/mascot';

// An unrooted binary tree on 5 leaves (0..4) with internal nodes 5,6,7 — ALL degree 3.
//   5:{0,1,6}   6:{5,2,7}   7:{6,3,4}
const EDGES: [number, number][] = [[0, 5], [1, 5], [5, 6], [2, 6], [6, 7], [3, 7], [4, 7]];
const L = 2;

function identity(): PairwiseAlignment {
    return new PairwiseAlignment([[0, 0], [1, 1]], L, L);
}
function unrootedHistory(): History {
    const tree: Tree = new Set<BranchKey>(EDGES.map(([a, b]) => makeBranchKey(a, b)));
    const branchLength = new Map<BranchKey, number>();
    const pairwise = new PairwiseAlignmentMap();
    const seqLen = new Map<Node, number>();
    const seqs = new Map<Node, number[]>();
    const nodeToName = new Map<Node, string>(), nameToNode = new Map<string, Node>();
    for (const n of new Set<number>(EDGES.flat())) {
        seqLen.set(n, L);
        nodeToName.set(n, `n${n}`); nameToNode.set(`n${n}`, n);
        if (n <= 4) seqs.set(n, [0, 1]);   // leaves carry a sequence
    }
    for (const [a, b] of EDGES) { branchLength.set(makeBranchKey(a, b), 0.1); pairwise.set(a, b, identity()); }
    return { tree, branchLength, seqLen, pairwise, seqs, nodeName: { nodeToName, nameToNode } };
}

describe('insertBinaryRoot — warm-start root normalisation (Layer 1)', () => {
    it('an unrooted (all-degree-3) tree becomes rooted-binary: root degree 2, every internal node binary', () => {
        const h = unrootedHistory();
        const oldRoot = 5;                    // the smallest-index degree-3 node the Mode-2 setup picks
        expect(degree(oldRoot, h.tree)).toBe(3);
        const nBefore = GetTreeNodes(h.tree).size;

        const { history, root } = insertBinaryRoot(h, oldRoot);

        // Exactly one node added (the inserted binary root).
        expect(GetTreeNodes(history.tree).size).toBe(nBefore + 1);
        // The new root has degree 2.
        expect(degree(root, history.tree)).toBe(2);
        // EVERY internal node is binary (exactly two children from the new root).
        for (const n of GetTreeNodes(history.tree)) {
            const kids = Children(n, history.tree, root);
            if (kids.length > 0) expect(kids.length).toBe(2);   // internal ⇒ binary
        }
    });

    it('is alignment-lossless: the leaf MSA is unchanged (ρ is an identity copy)', () => {
        const h = unrootedHistory();
        const before = BuildMSA(h).length;
        const { history } = insertBinaryRoot(h, 5);
        // The inserted root is an identity copy on one edge ⇒ no new indel columns among the leaves.
        expect(BuildMSA(history).length).toBe(before);
    });

    it('is a no-op when the root is already degree ≤ 2', () => {
        const h = unrootedHistory();
        const { history, root } = insertBinaryRoot(h, 5);            // now rooted-binary (root degree 2)
        const again = insertBinaryRoot(history, root);
        expect(again.root).toBe(root);
        expect(GetTreeNodes(again.history.tree).size).toBe(GetTreeNodes(history.tree).size);
    });
});

describe('structured-coalescent density clean-reject on a non-binary node (Layer 2)', () => {
    it('mascotLogDensity returns −∞ (not a throw) when the root is degree 3', () => {
        const h = unrootedHistory();
        const root = 5;                                   // degree-3 ⇒ out of support
        // Ages: leaves at 0, internals increasing; a degree-3 root is the out-of-support condition.
        const nodeTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 1.0], [6, 0.6], [7, 0.3]]);
        const demeOf = new Map<Node, number>([[0, 0], [1, 1], [2, 0], [3, 1], [4, 0]]);
        let ld: number | undefined;
        expect(() => { ld = mascotLogDensity(h.tree, nodeTimes, demeOf, [1, 1], [0.3, 0.3]); }).not.toThrow();
        expect(ld).toBe(-Infinity);
    });
});
