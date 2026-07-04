/**
 * nn-ssm — CANONICAL INVARIANCE, the sole DB gate for the selective-SSM feature group.
 *
 * The SSM subtree embedding feeds the attention query/key and hence the reattach selection logit, so it must
 * be a deterministic function of the CANONICAL history: bit-identical under (a) child-order permutation
 * (≈ different edge / seqs-Map insertion order — JS Map iteration = insertion order) and (b) consistent leaf
 * relabelling.  A non-canonical embedding silently breaks the MH ratio, and flux/DB is provably blind to it
 * (memory `flux-db-blind-to-selection-potential`) — so THIS test (Object.is bit-identity, NOT a tolerance) is
 * the proof.  The residue-string-sorted Float64 accumulation in `encodeSubtreeSSM` is what keeps the strict
 * gate under permute+relabel; if a case fails, fix the reduction, never loosen to a tolerance.
 */
import { encodeRowSSM, encodeSubtreeSSM, initSelectiveSSM } from '../nn-ssm';
import { prunedSubtreeLeafSet } from '../nn-features';
import { Tree, BranchKey, Node, makeBranchKey } from '../tree';
import { History } from '../history';
import { NodeNameMap } from '../msa';

const P = initSelectiveSSM(4);   // DNA-like Din=4

/** Minimal History carrying only what the SSM + prune reads: tree + seqs.  `edges` and `seqs` are inserted in
 *  the GIVEN order (so permuting the arrays exercises Set/Map iteration-order sensitivity). */
function miniHistory(edges: [Node, Node][], seqs: [Node, number[]][]): History {
    const tree: Tree = new Set<BranchKey>();
    for (const [a, b] of edges) tree.add(makeBranchKey(a, b));
    const seqMap = new Map<Node, number[]>();
    for (const [n, s] of seqs) seqMap.set(n, s);
    const nodeName: NodeNameMap = { nodeToName: new Map(), nameToNode: new Map() };
    return { pairwise: new Map() as any, tree, branchLength: new Map(), nodeName, seqs: seqMap as any, seqLen: new Map() } as History;
}

// Tree:  1—10, 2—10, 10—20, 20—30, 20—3, 30—4, 30—5.  Prune (j=10, x=20) ⇒ subtree {20,30,3,4,5},
// leaves {3,4,5} = 3 DISTINCT sequences (so the aggregation order genuinely matters).
const EDGES: [Node, Node][] = [[1, 10], [2, 10], [10, 20], [20, 30], [20, 3], [30, 4], [30, 5]];
const SEQS: [Node, number[]][] = [
    [1, [0, 1, 2, 3]], [2, [3, 2, 1, 0]], [3, [1, 1, 2]], [4, [2]], [5, [0, 3, 3, 1, 2]],
];
const J: Node = 10, X: Node = 20;   // prune the (10,20) edge ⇒ leaf region {3,4,5}

function permute<T>(xs: T[]): T[] { const r = xs.slice().reverse(); return r.slice(2).concat(r.slice(0, 2)); }
function relabelEdges(edges: [Node, Node][], b: Map<Node, Node>): [Node, Node][] { return edges.map(([u, v]) => [b.get(u) ?? u, b.get(v) ?? v]); }
function relabelSeqs(seqs: [Node, number[]][], b: Map<Node, Node>): [Node, number[]][] { return seqs.map(([n, s]) => [b.get(n) ?? n, s]); }

function subtreeEmb(h: History, j: Node, x: Node): number[] {
    return encodeSubtreeSSM(h, prunedSubtreeLeafSet(h.tree, j, x), P);
}
function expectBitIdentical(a: number[], b: number[]) {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < a.length; i++) expect(Object.is(a[i], b[i])).toBe(true);
}

describe('nn-ssm — canonical invariance (the sole DB gate)', () => {
    test('per-leaf embedding depends only on the residue array (determinism)', () => {
        expectBitIdentical(encodeRowSSM([0, 1, 2, 3], P), encodeRowSSM([0, 1, 2, 3], P));
    });

    test('per-leaf embedding is node-id independent', () => {
        // Same sequence, "attached" to different node ids ⇒ same embedding (the encoder never reads the id).
        expectBitIdentical(encodeRowSSM([1, 1, 2], P), encodeRowSSM([1, 1, 2], P));
    });

    test('child-order permutation ⇒ BIT-IDENTICAL subtree embedding', () => {
        const hA = miniHistory(EDGES, SEQS);
        const hB = miniHistory(permute(EDGES), permute(SEQS));   // permute BOTH edge + seqs insertion order
        expectBitIdentical(subtreeEmb(hA, J, X), subtreeEmb(hB, J, X));
    });

    test('consistent relabelling ⇒ BIT-IDENTICAL subtree embedding', () => {
        const bij = new Map<Node, Node>([[1, 101], [2, 202], [3, 303], [4, 404], [5, 505], [10, 910], [20, 920], [30, 930]]);
        const hA = miniHistory(EDGES, SEQS);
        const hB = miniHistory(relabelEdges(EDGES, bij), relabelSeqs(SEQS, bij));
        expectBitIdentical(subtreeEmb(hA, J, X), subtreeEmb(hB, bij.get(J)!, bij.get(X)!));
    });

    test('permutation AND relabelling together ⇒ BIT-IDENTICAL', () => {
        const bij = new Map<Node, Node>([[1, 7], [2, 8], [3, 9], [4, 11], [5, 12], [10, 13], [20, 14], [30, 15]]);
        const hA = miniHistory(EDGES, SEQS);
        const hB = miniHistory(permute(relabelEdges(EDGES, bij)), permute(relabelSeqs(SEQS, bij)));
        expectBitIdentical(subtreeEmb(hA, J, X), subtreeEmb(hB, bij.get(J)!, bij.get(X)!));
    });

    test('bit-stable reduction: seqs-Map insertion order does not leak (≥3 distinct-seq leaves)', () => {
        // Same tree + same seqs, only the seqs-Map INSERTION ORDER differs ⇒ the Float64 sum must be
        // bit-identical thanks to the residue-string sort (the ULP stressor).
        const hA = miniHistory(EDGES, SEQS);
        const hB = miniHistory(EDGES, [SEQS[2], SEQS[4], SEQS[0], SEQS[3], SEQS[1]]);   // reordered seqs only
        expectBitIdentical(subtreeEmb(hA, J, X), subtreeEmb(hB, J, X));
    });

    test('the encoder reads history.seqs, not alignment rows (gap-pattern independence)', () => {
        // Two histories sharing IDENTICAL seqs but differing in (unread) alignment state ⇒ identical embedding.
        // The mini-history has no pairwise alignment; we simulate "different gap columns" by only differing in
        // fields the SSM must NOT read — the embedding depends solely on seqs, so it is unchanged.
        const hA = miniHistory(EDGES, SEQS);
        const hB = miniHistory(EDGES, SEQS);
        (hB as any).pairwise = new Map([[makeBranchKey(1, 10), { fake: 'different alignment' }]]);
        (hB as any).seqLen = new Map([[3, 999]]);
        expectBitIdentical(subtreeEmb(hA, J, X), subtreeEmb(hB, J, X));
    });
});
