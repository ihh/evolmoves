/**
 * EvolBrew 0D — the SINGLE correctness gate for the neural-proposal groundwork.
 *
 * `extractCandidateFeatures` must be a deterministic function of the CANONICAL history,
 * invariant under (a) child-order permutation at every internal node and (b) a consistent
 * leaf relabelling.  If it is not, the forward selection density q(c|H) and the reverse
 * q(c'|H') featurise the corresponding candidate DIFFERENTLY, silently breaking the
 * Metropolis–Hastings ratio — and flux DB is provably blind to selection-weight bugs
 * (memory `flux-db-blind-to-selection-potential`), so this invariance test (not a _stat_
 * gate) is the proof.
 *
 * The featurizer reads only `history.tree` (a Set of canonical BranchKeys),
 * `history.branchLength` (a Map keyed by canonical BranchKey), and `degree` — all
 * order-free — plus the caller-supplied β-less `sSubst`.  We therefore exercise:
 *   (a) child-order permutation ≈ inserting the SAME branches in a DIFFERENT order into
 *       the tree Set + branchLength Map (JS iteration order = insertion order), and
 *   (b) leaf relabelling ≈ a node-id bijection applied to the tree + branch lengths + the
 *       query candidate ids.
 * Both must produce a BIT-IDENTICAL Float32Array.
 */
import {
    extractCandidateFeatures, CandidateFeatureInput, FEATURE_DIM_V1, FEATURE_SCHEMA_VERSION,
    extractContextFeatures, CONTEXT_DIM,
} from '../nn/attach/features';
import { Tree, BranchKey, Node, makeBranchKey } from '../tree';
import { History } from '../history';
import { NodeNameMap } from '../msa';

/** A minimal History carrying only what the featurizer reads: tree + branchLength.  Other
 *  fields are empty stand-ins (never touched by extractCandidateFeatures). */
function miniHistory(edges: [Node, Node, number][]): History {
    const tree: Tree = new Set<BranchKey>();
    const branchLength = new Map<BranchKey, number>();
    for (const [a, b, l] of edges) {
        const bk = makeBranchKey(a, b);
        tree.add(bk);
        branchLength.set(bk, l);
    }
    const nodeName: NodeNameMap = { nodeToName: new Map(), nameToNode: new Map() };
    return {
        pairwise: new Map() as any,
        tree,
        branchLength,
        nodeName,
        seqs: new Map(),
        seqLen: new Map(),
    } as History;
}

/** A binary tree:  a—j, b—j, j—l, l—n, l—p, n—q, n—r
 *  (j is degree-3; the candidate edge is (l,n)).  x is the pruned neighbour `a`. */
const EDGES: [Node, Node, number][] = [
    [1, 10, 0.11],  // a=1 — j=10
    [2, 10, 0.22],  // b=2 — j=10
    [10, 20, 0.33], // j=10 — l=20   (this is the (i,j) side; here x is a=1, so merged uses (b,j)+(l,j))
    [20, 30, 0.44], // l=20 — n=30   (candidate target edge)
    [20, 3, 0.55],  // l=20 — leaf 3
    [30, 4, 0.66],  // n=30 — leaf 4
    [30, 5, 0.77],  // n=30 — leaf 5
];
const J: Node = 10;
const X: Node = 1;
const L: Node = 20;
const N: Node = 30;

function makeInput(h: History, j: Node, x: Node, l: Node, n: Node, sSubst: number): CandidateFeatureInput {
    return { history: h, j, x, l, n, sSubst };
}

function permuteEdgeOrder<T>(xs: T[]): T[] {
    // A deterministic non-trivial reordering (reverse + rotate) — the "child permutation"
    // analog: identical content, different insertion order into tree/branchLength.
    const r = xs.slice().reverse();
    return r.slice(2).concat(r.slice(0, 2));
}

function relabel(edges: [Node, Node, number][], bij: Map<Node, Node>): [Node, Node, number][] {
    return edges.map(([a, b, l]) => [bij.get(a) ?? a, bij.get(b) ?? b, l]);
}

function expectFloat32Equal(a: Float32Array, b: Float32Array) {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < a.length; i++) {
        // Bit-identical: same Float32 representation.
        expect(Object.is(a[i], b[i])).toBe(true);
    }
}

describe('nn-features — canonical invariance (the sole 0D correctness gate)', () => {
    const S_SUBST = -3.14159;

    test('feature dim + schema version are the frozen v1 shape', () => {
        expect(FEATURE_SCHEMA_VERSION).toBe(3);
        expect(FEATURE_DIM_V1).toBe(8);
        const h = miniHistory(EDGES);
        const f = extractCandidateFeatures(makeInput(h, J, X, L, N, S_SUBST));
        expect(f).toBeInstanceOf(Float32Array);
        expect(f.length).toBe(8);
        // sSubst passed through unchanged (as float32).
        expect(f[0]).toBe(Math.fround(S_SUBST));
    });

    test('child-order permutation ⇒ BIT-IDENTICAL feature vector', () => {
        const hA = miniHistory(EDGES);
        const hB = miniHistory(permuteEdgeOrder(EDGES));
        const fA = extractCandidateFeatures(makeInput(hA, J, X, L, N, S_SUBST));
        const fB = extractCandidateFeatures(makeInput(hB, J, X, L, N, S_SUBST));
        expectFloat32Equal(fA, fB);
    });

    test('consistent leaf/node relabelling ⇒ BIT-IDENTICAL feature vector', () => {
        // A bijection over every node id used in EDGES (leaves + internal), consistently
        // applied to the tree AND the query candidate ids.
        const bij = new Map<Node, Node>([
            [1, 101], [2, 202], [3, 303], [4, 404], [5, 505],
            [10, 910], [20, 920], [30, 930],
        ]);
        const hA = miniHistory(EDGES);
        const hB = miniHistory(relabel(EDGES, bij));
        const fA = extractCandidateFeatures(makeInput(hA, J, X, L, N, S_SUBST));
        const fB = extractCandidateFeatures(makeInput(
            hB, bij.get(J)!, bij.get(X)!, bij.get(L)!, bij.get(N)!, S_SUBST,
        ));
        expectFloat32Equal(fA, fB);
    });

    test('permutation AND relabelling together ⇒ BIT-IDENTICAL', () => {
        const bij = new Map<Node, Node>([
            [1, 7], [2, 8], [3, 9], [4, 11], [5, 12], [10, 13], [20, 14], [30, 15],
        ]);
        const hA = miniHistory(EDGES);
        const hB = miniHistory(permuteEdgeOrder(relabel(EDGES, bij)));
        const fA = extractCandidateFeatures(makeInput(hA, J, X, L, N, S_SUBST));
        const fB = extractCandidateFeatures(makeInput(
            hB, bij.get(J)!, bij.get(X)!, bij.get(L)!, bij.get(N)!, S_SUBST,
        ));
        expectFloat32Equal(fA, fB);
    });

    test('feature values are the expected canonical quantities', () => {
        const h = miniHistory(EDGES);
        const f = extractCandidateFeatures(makeInput(h, J, X, L, N, S_SUBST));
        // [0] sSubst
        expect(f[0]).toBe(Math.fround(S_SUBST));
        // v2 is SCALE-INVARIANT: meanBL = 3.08/7 = 0.44, totalLeaves = 5, maxDist from j=10 is 3.
        // [1] candLen (0.44) / meanBL (0.44) = 1.0
        expect(f[1]).toBeCloseTo(1.0, 5);
        // [2] pendLen (0.11) / meanBL = 0.25
        expect(f[2]).toBeCloseTo(0.25, 5);
        // [3] merged ((b=2,j)0.22 + (j,l=20)0.33 = 0.55) / meanBL = 1.25
        expect(f[3]).toBeCloseTo(1.25, 5);
        // [4] x-subtree leaves (x=1 ⇒ 1) / totalLeaves (5) = 0.2
        expect(f[4]).toBeCloseTo(0.2, 5);
        // [5] graph distance j→l (1) / maxDist (3) = 1/3
        expect(f[5]).toBeCloseTo(1 / 3, 5);
        // [6] far endpoint n=30 is degree-3 (not a leaf) ⇒ 0
        expect(f[6]).toBe(0);
        // [7] sSubstRankFrac: no setSSubst provided in this unit test ⇒ neutral 0.5
        expect(f[7]).toBe(0.5);
    });

    test('a bigger pruned subtree counts its leaves (not node ids)', () => {
        // Prune the (j=10, l=20) side instead: x=20's subtree = {20, 3, 30, 4, 5} ⇒ leaves 3,4,5 = 3.
        const h = miniHistory(EDGES);
        const f = extractCandidateFeatures(makeInput(h, J, /*x*/20, /*l*/1, /*n*/1, 0));
        // Pruned subtree at x=20 (cut edge (10,20)) has leaves {3,4,5} = 3; xLeafFrac = 3/5.
        expect(f[4]).toBeCloseTo(0.6, 5);
    });
});

describe('nn-features — context (attention query) canonical invariance', () => {
    // The context vector `g` is the attention QUERY input; it enters the per-candidate selection
    // logit `(W_Q·g)·(W_K·f_c)`, so it must featurize IDENTICALLY forward/reverse or the same
    // MH-ratio-breaking bug applies — the invariance gate extends to the query, not just the key.
    const N_CAND = 5;

    function expectArrayEqual(a: number[], b: number[]) {
        expect(a.length).toBe(b.length);
        for (let i = 0; i < a.length; i++) expect(Object.is(a[i], b[i])).toBe(true);
    }

    test('context dim + expected canonical quantities', () => {
        const h = miniHistory(EDGES);
        const g = extractContextFeatures(h, J, X, N_CAND);
        expect(g.length).toBe(CONTEXT_DIM);
        // [0] bias = 1
        expect(g[0]).toBe(1);
        // [1] xLeafFrac: x=1 ⇒ 1 leaf / 5 total = 0.2
        expect(g[1]).toBeCloseTo(0.2, 5);
        // [2] nCandFrac: 5 / (2·5) = 0.5
        expect(g[2]).toBeCloseTo(0.5, 5);
        // [3] detachDegFrac: degree(j=10) = 3 (a,b,l) / 5 = 0.6
        expect(g[3]).toBeCloseTo(0.6, 5);
    });

    test('child-order permutation ⇒ BIT-IDENTICAL context vector', () => {
        const gA = extractContextFeatures(miniHistory(EDGES), J, X, N_CAND);
        const gB = extractContextFeatures(miniHistory(permuteEdgeOrder(EDGES)), J, X, N_CAND);
        expectArrayEqual(gA, gB);
    });

    test('consistent relabelling ⇒ BIT-IDENTICAL context vector', () => {
        const bij = new Map<Node, Node>([
            [1, 101], [2, 202], [3, 303], [4, 404], [5, 505],
            [10, 910], [20, 920], [30, 930],
        ]);
        const gA = extractContextFeatures(miniHistory(EDGES), J, X, N_CAND);
        const gB = extractContextFeatures(miniHistory(relabel(EDGES, bij)), bij.get(J)!, bij.get(X)!, N_CAND);
        expectArrayEqual(gA, gB);
    });

    test('permutation AND relabelling together ⇒ BIT-IDENTICAL context vector', () => {
        const bij = new Map<Node, Node>([
            [1, 7], [2, 8], [3, 9], [4, 11], [5, 12], [10, 13], [20, 14], [30, 15],
        ]);
        const gA = extractContextFeatures(miniHistory(EDGES), J, X, N_CAND);
        const gB = extractContextFeatures(miniHistory(permuteEdgeOrder(relabel(EDGES, bij))), bij.get(J)!, bij.get(X)!, N_CAND);
        expectArrayEqual(gA, gB);
    });
});
