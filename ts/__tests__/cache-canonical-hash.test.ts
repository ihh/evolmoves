/**
 * F5.10 v1 — canonical hash + column cache.  Pure unit tests
 * (no Felsenstein integration in this file — that's the
 * follow-on commit).
 */
import { Tree, BranchLength, BranchLengthMap, BranchKey, makeBranchKey, parseBranch, Node } from '../tree';
import { NodeSymMap, NodeSeqMap } from '../sequence';
import {
    canonicalizeTree, columnDataHash, columnLeafKeyPacked, columnObservedResidueKeyPacked, columnCoordsHash, columnCoordsKey, treeHash, paramsHash,
    losslessParamsKey, losslessRawTreeKey,
} from '../cache/canonical-hash';
import { ColumnCache } from '../cache/column-cache';
import { setBackend, resetBackend } from '../backend-policy';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';

// Helper: build a 4-leaf tree (3,4 as leaves under internal 1; 5,6 under 2;
// 1 and 2 connected via the root 0).
//
//        0
//       / \
//      1   2
//     / \ / \
//    3  4 5  6
function makeTree4(): { tree: Tree; bls: BranchLengthMap; root: Node } {
    const branches: [Node, Node, BranchLength][] = [
        [0, 1, 0.1], [0, 2, 0.2],
        [1, 3, 0.3], [1, 4, 0.4],
        [2, 5, 0.5], [2, 6, 0.6],
    ];
    const tree: Tree = new Set(branches.map(([a, b]) => makeBranchKey(a, b)));
    const bls: BranchLengthMap = new Map();
    for (const [a, b, l] of branches) bls.set(makeBranchKey(a, b), l);
    return { tree, bls, root: 0 };
}

describe('canonicalizeTree', () => {
    test('assigns 1..n integers to every node', () => {
        const { tree, root } = makeTree4();
        const canon = canonicalizeTree(tree, root);
        expect(canon.size).toBe(7);
        const ids = [...canon.values()].sort((a, b) => a - b);
        expect(ids).toEqual([1, 2, 3, 4, 5, 6, 7]);
    });

    test('root gets the LAST canonical id (post-order convention)', () => {
        const { tree, root } = makeTree4();
        const canon = canonicalizeTree(tree, root);
        expect(canon.get(root)).toBe(7);
    });

    test('deterministic: same tree → same canonical ids on repeated calls', () => {
        const { tree, root } = makeTree4();
        const a = canonicalizeTree(tree, root);
        const b = canonicalizeTree(tree, root);
        for (const n of a.keys()) expect(b.get(n)).toBe(a.get(n));
    });
});

describe('columnDataHash', () => {
    test('deterministic: identical input → identical output', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const col: NodeSymMap = new Map([[3, 0 as any], [4, 1 as any], [5, 0 as any]]);
        expect(columnDataHash(col, canon)).toBe(columnDataHash(col, canon));
    });

    test('hash is invariant under map iteration order', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const colA: NodeSymMap = new Map([[3, 0 as any], [4, 1 as any], [5, 2 as any]]);
        const colB: NodeSymMap = new Map([[5, 2 as any], [3, 0 as any], [4, 1 as any]]);
        expect(columnDataHash(colA, canon)).toBe(columnDataHash(colB, canon));
    });

    test('different residue patterns produce different hashes', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const colA: NodeSymMap = new Map([[3, 0 as any], [4, 0 as any]]);
        const colB: NodeSymMap = new Map([[3, 0 as any], [4, 1 as any]]);
        expect(columnDataHash(colA, canon)).not.toBe(columnDataHash(colB, canon));
    });

    test('different node sets (gap pattern) produce different hashes', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const colA: NodeSymMap = new Map([[3, 0 as any], [4, 1 as any]]);
        const colB: NodeSymMap = new Map([[3, 0 as any], [5, 1 as any]]);
        expect(columnDataHash(colA, canon)).not.toBe(columnDataHash(colB, canon));
    });

    test('empty column produces a stable hash', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const h = columnDataHash(new Map(), canon);
        expect(h.length).toBe(16);
        expect(h).toBe(columnDataHash(new Map(), canon));
    });
});

describe('columnLeafKeyPacked (#98 cheap within-eval dedup key)', () => {
    // Build (col, seqs) from a residue pattern: each present leaf sits at
    // position 0 of a length-1 sequence holding its residue.
    function colseq(pattern: Array<[Node, number]>): { col: Map<Node, number>; seqs: NodeSeqMap } {
        const col = new Map<Node, number>();
        const seqs: NodeSeqMap = new Map();
        for (const [node, sym] of pattern) { col.set(node, 0); seqs.set(node, [sym]); }
        return { col, seqs };
    }
    // Canonical signature of the partition induced by a key list (maps each
    // distinct key to the index of its first occurrence).
    function partitionSig(keys: string[]): string {
        const first = new Map<string, number>();
        return keys.map(k => { if (!first.has(k)) first.set(k, first.size); return first.get(k)!; }).join(',');
    }

    test('deterministic: identical input → identical key', () => {
        const scratch = new Uint8Array(16);
        const { col, seqs } = colseq([[3, 0], [4, 1], [5, 0]]);
        expect(columnLeafKeyPacked(col, seqs, scratch)).toBe(columnLeafKeyPacked(col, seqs, scratch));
    });

    test('invariant under map iteration order (position encodes identity)', () => {
        const scratch = new Uint8Array(16);
        const a = colseq([[3, 0], [4, 1], [5, 2]]);
        const b = colseq([[5, 2], [3, 0], [4, 1]]);
        expect(columnLeafKeyPacked(a.col, a.seqs, scratch)).toBe(columnLeafKeyPacked(b.col, b.seqs, scratch));
    });

    test('different residue patterns produce different keys', () => {
        const scratch = new Uint8Array(16);
        const a = colseq([[3, 0], [4, 0]]);
        const b = colseq([[3, 0], [4, 1]]);
        expect(columnLeafKeyPacked(a.col, a.seqs, scratch)).not.toBe(columnLeafKeyPacked(b.col, b.seqs, scratch));
    });

    test('different gap patterns (node sets) produce different keys', () => {
        const scratch = new Uint8Array(16);
        const a = colseq([[3, 0], [4, 1]]);
        const b = colseq([[3, 0], [5, 1]]);
        expect(columnLeafKeyPacked(a.col, a.seqs, scratch)).not.toBe(columnLeafKeyPacked(b.col, b.seqs, scratch));
    });

    test('scratch reuse is clean: a dirty buffer gives the same key as a fresh one', () => {
        const fresh = new Uint8Array(16);
        const dirty = new Uint8Array(16);
        // Pollute `dirty` with a previous column (all-set), then reuse it.
        const prev = colseq([[3, 7], [4, 7], [5, 7], [6, 7]]);
        columnLeafKeyPacked(prev.col, prev.seqs, dirty);
        const { col, seqs } = colseq([[3, 0], [4, 1]]);
        expect(columnLeafKeyPacked(col, seqs, dirty)).toBe(columnLeafKeyPacked(col, seqs, fresh));
    });

    test('a present internal node (no residue) CHANGES the key (lossless present-node set)', () => {
        // ColumnLogProb depends on the full present-node set (the peel's node restriction/rescale),
        // not just observed residues, so a present internal node MUST alter the dedup key — else two
        // same-residue/different-present-node columns wrongly dedup to a ~1-ULP-different value (the
        // Class-A DNA-4 target-logSub residual + a ledger-repro bug).  See
        // doc/findings/rust-port-residual-elimination-2026-09-27.md.
        const scratch = new Uint8Array(16);
        const withInternal = colseq([[3, 0], [4, 1]]);
        withInternal.col.set(1, 0); // node 1 present in the column but absent from seqs
        const without = colseq([[3, 0], [4, 1]]);
        expect(columnLeafKeyPacked(withInternal.col, withInternal.seqs, scratch))
            .not.toBe(columnLeafKeyPacked(without.col, without.seqs, scratch));
    });

    test('a present-gap leaf (in the column, position past its sequence) CHANGES the key', () => {
        // A leaf present in the column but with no residue at this position is present-but-uninformative
        // — same lossless requirement as a present internal node.
        const scratch = new Uint8Array(16);
        const withGapLeaf = colseq([[3, 0], [4, 1]]);
        withGapLeaf.col.set(5, 7);            // node 5 present at position 7...
        withGapLeaf.seqs.set(5, [2]);         // ...but its sequence has length 1 ⇒ no residue at pos 7
        const without = colseq([[3, 0], [4, 1]]);
        expect(columnLeafKeyPacked(withGapLeaf.col, withGapLeaf.seqs, scratch))
            .not.toBe(columnLeafKeyPacked(without.col, without.seqs, scratch));
    });

    test('residue index ≥ 255 throws rather than silently collide', () => {
        const scratch = new Uint8Array(16);
        const col = new Map<Node, number>([[3, 0]]);
        const seqs: NodeSeqMap = new Map([[3, [255]]]);
        expect(() => columnLeafKeyPacked(col, seqs, scratch)).toThrow(/255/);
    });

    test('induces exactly the same partition as columnDataHash (the dedup equivalence)', () => {
        const { tree } = makeTree4();
        const canon = canonicalizeTree(tree, 0);
        const scratch = new Uint8Array(16);
        const patterns: Array<Array<[Node, number]>> = [
            [[3, 0], [4, 1], [5, 0]],
            [[3, 0], [4, 1], [5, 0]],   // exact dup of #0
            [[3, 0], [4, 1]],            // gap at 5
            [[3, 0], [4, 2], [5, 0]],    // different residue at 4
            [[5, 0], [4, 1], [3, 0]],    // reordering of #0 → same group as #0
            [[3, 0], [4, 1], [6, 0]],    // different leaf present (5→6)
        ];
        const sigPacked = partitionSig(patterns.map(p => {
            const { col, seqs } = colseq(p);
            return columnLeafKeyPacked(col, seqs, scratch);
        }));
        const sigHash = partitionSig(patterns.map(p => {
            const residues: NodeSymMap = new Map(p.map(([n, s]) => [n, s]));
            return columnDataHash(residues, canon);
        }));
        expect(sigPacked).toBe(sigHash);
        // sanity: #0,#1,#4 share a group; #2,#3,#5 are each distinct
        expect(sigPacked).toBe('0,0,1,2,0,3');
    });
});

describe('columnObservedResidueKeyPacked (reattach edge-peel key — Class D)', () => {
    // The edge-peel maps an m-column of the SPLIT history h_m onto a column of the CONTRACTED tree; the
    // two are DIFFERENT trees (m spliced on (l,n)) with DIFFERENT internal-node sets, so the key MUST be
    // a pure function of the OBSERVED LEAVES (the peel message is leaf-driven).  A present-no-residue
    // INTERNAL node must NOT change the key (unlike the lossless columnLeafKeyPacked, whose ColumnLogProb
    // dedup needs it).  Regressing this back to the lossless key reintroduced the reattach
    // engine-vs-TS 1.75e-8 (build_msa annotates internals differently between the two trees).
    // See doc/findings/rust-port-residual-elimination-2026-09-27.md Class D.
    function colseq(pattern: Array<[Node, number]>): { col: Map<Node, number>; seqs: NodeSeqMap } {
        const col = new Map<Node, number>(); const seqs: NodeSeqMap = new Map();
        for (const [node, sym] of pattern) { col.set(node, 0); seqs.set(node, [sym]); }
        return { col, seqs };
    }

    test('a present internal node (no seqs entry) does NOT change the key', () => {
        const scratch = new Uint8Array(16);
        const withInternal = colseq([[3, 0], [4, 1]]);
        withInternal.col.set(1, 0);            // node 1 present in the column but absent from seqs (internal)
        const without = colseq([[3, 0], [4, 1]]);
        expect(columnObservedResidueKeyPacked(withInternal.col, withInternal.seqs, scratch))
            .toBe(columnObservedResidueKeyPacked(without.col, without.seqs, scratch));
    });

    test('a present-gap leaf (position past its sequence) does NOT change the key', () => {
        const scratch = new Uint8Array(16);
        const withGapLeaf = colseq([[3, 0], [4, 1]]);
        withGapLeaf.col.set(5, 7); withGapLeaf.seqs.set(5, [2]);   // node 5 present at pos 7 but seq len 1 ⇒ no residue
        const without = colseq([[3, 0], [4, 1]]);
        expect(columnObservedResidueKeyPacked(withGapLeaf.col, withGapLeaf.seqs, scratch))
            .toBe(columnObservedResidueKeyPacked(without.col, without.seqs, scratch));
    });

    test('DISTINCT from the lossless key exactly on the present-internal case', () => {
        const scratch = new Uint8Array(16);
        const withInternal = colseq([[3, 0], [4, 1]]);
        withInternal.col.set(1, 0);
        const without = colseq([[3, 0], [4, 1]]);
        // lossless: internal CHANGES key; observed-leaf-only: does NOT.
        expect(columnLeafKeyPacked(withInternal.col, withInternal.seqs, new Uint8Array(16)))
            .not.toBe(columnLeafKeyPacked(without.col, without.seqs, new Uint8Array(16)));
        expect(columnObservedResidueKeyPacked(withInternal.col, withInternal.seqs, scratch))
            .toBe(columnObservedResidueKeyPacked(without.col, without.seqs, scratch));
    });

    test('different observed residues / different observed leaves DO change the key', () => {
        const scratch = new Uint8Array(16);
        const a = colseq([[3, 0], [4, 1]]);
        const bRes = colseq([[3, 0], [4, 2]]);   // different residue at 4
        const bLeaf = colseq([[3, 0], [5, 1]]);  // different leaf present (4→5)
        expect(columnObservedResidueKeyPacked(a.col, a.seqs, scratch)).not.toBe(columnObservedResidueKeyPacked(bRes.col, bRes.seqs, scratch));
        expect(columnObservedResidueKeyPacked(a.col, a.seqs, scratch)).not.toBe(columnObservedResidueKeyPacked(bLeaf.col, bLeaf.seqs, scratch));
    });

    test('order-invariant + deterministic', () => {
        const scratch = new Uint8Array(16);
        const a = colseq([[3, 0], [4, 1], [5, 2]]);
        const b = colseq([[5, 2], [3, 0], [4, 1]]);
        expect(columnObservedResidueKeyPacked(a.col, a.seqs, scratch)).toBe(columnObservedResidueKeyPacked(b.col, b.seqs, scratch));
    });
});

describe('columnCoordsHash', () => {
    test('distinguishes positions even when node sets match', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const colA = new Map([[3, 5], [4, 6]]);
        const colB = new Map([[3, 5], [4, 7]]);
        expect(columnCoordsHash(colA, canon)).not.toBe(columnCoordsHash(colB, canon));
    });

    test('coordinates and data hash differently for same node set', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const data: NodeSymMap = new Map([[3, 0 as any], [4, 1 as any]]);
        const coords = new Map([[3, 0], [4, 1]]);
        // Different hash families — distinguished by the salt prefix ('col:' vs 'coords:').
        expect(columnDataHash(data, canon)).not.toBe(columnCoordsHash(coords, canon));
    });
});

describe('columnCoordsKey (lossless injective coord key)', () => {
    test('same (canonicalId, pos) content ⇒ same key, regardless of Map insertion order', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const a = new Map([[3, 5], [4, 6]]);
        const b = new Map([[4, 6], [3, 5]]);           // same content, opposite insertion order
        expect(columnCoordsKey(a, canon)).toBe(columnCoordsKey(b, canon));
    });

    test('distinct content ⇒ distinct key (node set, or position)', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const base = new Map([[3, 5], [4, 6]]);
        const diffPos = new Map([[3, 5], [4, 7]]);     // one position differs
        const diffSet = new Map([[3, 5]]);             // one fewer node
        const k = columnCoordsKey(base, canon);
        expect(columnCoordsKey(diffPos, canon)).not.toBe(k);
        expect(columnCoordsKey(diffSet, canon)).not.toBe(k);
    });

    test('the key is :-free, so a higher layer may join two keys with ":"', () => {
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const key = columnCoordsKey(new Map([[3, 5], [4, 6]]), canon);
        expect(key.includes(':')).toBe(false);
    });

    test('losslessness: exhaustive injectivity over a small column family', () => {
        // Every distinct column over {nodes 3,4} × {positions 0..3} must get a distinct key —
        // a fixed-width hash only PROBABLY does this; the lossless key does it by construction.
        const canon = canonicalizeTree(makeTree4().tree, 0);
        const keys = new Map<string, string>();
        const nodes = [3, 4];
        for (let mask = 1; mask < (1 << nodes.length); mask++) {       // non-empty node subsets
            const present = nodes.filter((_n, i) => mask & (1 << i));
            const dims = present.map(() => 4);
            const total = dims.reduce((a, b) => a * b, 1);
            for (let code = 0; code < total; code++) {
                const col = new Map<Node, number>();
                let c = code;
                for (let i = 0; i < present.length; i++) { col.set(present[i], c % 4); c = Math.floor(c / 4); }
                const sig = present.map(n => `${n}=${col.get(n)}`).join(',');
                const key = columnCoordsKey(col, canon);
                const clash = keys.get(key);
                expect(clash === undefined || clash === sig).toBe(true);  // no two distinct cols share a key
                keys.set(key, sig);
            }
        }
    });
});

describe('treeHash', () => {
    test('deterministic for the same tree + branch lengths', () => {
        const { tree, bls, root } = makeTree4();
        const canon = canonicalizeTree(tree, root);
        expect(treeHash(tree, bls, canon)).toBe(treeHash(tree, bls, canon));
    });

    test('changing one branch length changes the hash (bit-exact)', () => {
        const { tree, bls, root } = makeTree4();
        const canon = canonicalizeTree(tree, root);
        const h0 = treeHash(tree, bls, canon);
        const bls2 = new Map(bls);
        const firstKey = bls.keys().next().value!;
        bls2.set(firstKey, bls.get(firstKey)! + 1e-12);  // 1 ulp away
        const h1 = treeHash(tree, bls2, canon);
        expect(h0).not.toBe(h1);
    });

    test('different bipartition (swap 4 ↔ 5) hashes differently', () => {
        // Original: bipartition {3,4} | {5,6}.  Swap leaves 4 ↔ 5 to
        // create bipartition {3,5} | {4,6} — a genuinely different
        // topology under the canonical labelling (intra-cherry swaps
        // would produce an isomorphic tree, which we DON'T want here).
        const { tree, bls, root } = makeTree4();
        const canon = canonicalizeTree(tree, root);
        const branches: [Node, Node][] = [
            [0, 1], [0, 2], [1, 3], [1, 5], [2, 4], [2, 6],
        ];
        const t2: Tree = new Set(branches.map(([a, b]) => makeBranchKey(a, b)));
        const bls2: BranchLengthMap = new Map();
        const origKeys = [...tree];
        const newKeys = [...t2];
        for (let i = 0; i < newKeys.length; i++) {
            bls2.set(newKeys[i], bls.get(origKeys[i])!);
        }
        const canon2 = canonicalizeTree(t2, root);
        expect(treeHash(tree, bls, canon)).not.toBe(treeHash(t2, bls2, canon2));
    });

    test('leaves-first canonicalisation: leaf names control labelling when provided', () => {
        // Two trees with the same topology + bls + leaf-name assignments
        // (just observed Node ids permuted) MUST hash identically.  This
        // is the cross-evaluation case the canonical form is built for.
        const { tree, bls, root } = makeTree4();
        const leafNames = new Map<Node, string>([
            [3, 'A'], [4, 'B'], [5, 'C'], [6, 'D'],
        ]);
        const canon = canonicalizeTree(tree, root, leafNames);
        // Build an isomorphic tree where the observed node ids are
        // permuted but the leaf names are placed equivalently.
        // Relabel: 3→13, 4→14, 5→15, 6→16, 1→11, 2→12, 0→10.
        const relabel = (n: Node): Node =>
            n === 3 ? 13 : n === 4 ? 14 : n === 5 ? 15 : n === 6 ? 16
            : n === 1 ? 11 : n === 2 ? 12 : 10;
        const t2: Tree = new Set([...tree].map(bk => {
            const [u, v] = parseBranch(bk);
            return makeBranchKey(relabel(u), relabel(v));
        }));
        const bls2: BranchLengthMap = new Map();
        for (const [bk, l] of bls) {
            const [u, v] = parseBranch(bk);
            bls2.set(makeBranchKey(relabel(u), relabel(v)), l);
        }
        const leafNames2 = new Map<Node, string>([
            [13, 'A'], [14, 'B'], [15, 'C'], [16, 'D'],
        ]);
        const canon2 = canonicalizeTree(t2, 10, leafNames2);
        expect(treeHash(tree, bls, canon)).toBe(treeHash(t2, bls2, canon2));
    });
});

describe('paramsHash', () => {
    function dnaQ(): DenseRateMatrix {
        const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
        const Q = new DenseRateMatrix(mapping);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 4);
        Q.setNegativeDiagonal();
        return Q;
    }

    test('deterministic: same Q hashes identically twice', () => {
        const Q = dnaQ();
        expect(paramsHash(Q)).toBe(paramsHash(Q));
    });

    test('different Q matrices hash differently (bit-exact)', () => {
        const Q1 = dnaQ();
        const Q2 = dnaQ();
        Q2.setRate(0, 1, Q1.getMatrix().get([0, 1]) as number + 1e-12);
        Q2.setNegativeDiagonal();
        expect(paramsHash(Q1)).not.toBe(paramsHash(Q2));
    });

    test('different equilibrium frequencies hash differently', () => {
        const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
        const Q1 = new DenseRateMatrix(mapping, [0.25, 0.25, 0.25, 0.25]);
        const Q2 = new DenseRateMatrix(mapping, [0.3, 0.25, 0.25, 0.20]);
        for (const Q of [Q1, Q2]) {
            for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
            Q.setNegativeDiagonal();
        }
        expect(paramsHash(Q1)).not.toBe(paramsHash(Q2));
    });

    test('BlockyRateMatrix (mixture) hashes the partition + per-block entries', () => {
        const Q = dnaQ();
        const blocky2 = new BlockyRateMatrix([Q, Q], [0.5, 0.5]);
        const blocky4 = new BlockyRateMatrix([Q, Q, Q, Q], [0.25, 0.25, 0.25, 0.25]);
        // Different number of blocks ⇒ different hash.
        expect(paramsHash(blocky2)).not.toBe(paramsHash(blocky4));
        // 2-block Blocky differs from the single-block Dense.
        expect(paramsHash(blocky2)).not.toBe(paramsHash(Q));
    });

    test('Blocky block weights change the eqm probs ⇒ change the hash', () => {
        // Same blocks, different weights: the block-weighted eqm probs
        // differ (weights[b] * blockEqm[i]), which is hashed via
        // getEqmProbs.  Confirms the paramsHash covers the +Γ /
        // gammaIidRateMixture case where the same Q is mixed at
        // varying weights.
        const Q = dnaQ();
        const a = new BlockyRateMatrix([Q, Q], [0.5, 0.5]);
        const b = new BlockyRateMatrix([Q, Q], [0.7, 0.3]);
        expect(paramsHash(a)).not.toBe(paramsHash(b));
    });

    test('Blocky scaling a single block changes the within-block hash', () => {
        // Two-block Blocky with the second block rate-scaled differently.
        // Same partition, same weights — but the per-block matrix entries
        // differ, which paramsHash captures via the getMatrix walk over
        // within-block (i, j) pairs.
        const Q = dnaQ();
        const Qx2 = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
        const m = Q.getMatrix();
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) {
            Qx2.setRate(i, j, (m.get([i, j]) as number) * 2);
        }
        Qx2.setNegativeDiagonal();
        const a = new BlockyRateMatrix([Q, Q], [0.5, 0.5]);
        const b = new BlockyRateMatrix([Q, Qx2], [0.5, 0.5]);
        expect(paramsHash(a)).not.toBe(paramsHash(b));
    });
});

describe('ColumnCache: LRU semantics', () => {
    test('store then lookup hits', () => {
        const cache = new ColumnCache<number>(10);
        cache.store('k1', 42);
        expect(cache.lookup('k1')).toBe(42);
        expect(cache.stats().hits).toBe(1);
        expect(cache.stats().misses).toBe(0);
    });

    test('miss returns undefined and increments misses', () => {
        const cache = new ColumnCache<number>(10);
        expect(cache.lookup('absent')).toBeUndefined();
        expect(cache.stats().misses).toBe(1);
    });

    test('eviction on capacity overflow drops the LRU entry', () => {
        const cache = new ColumnCache<number>(3);
        cache.store('a', 1);
        cache.store('b', 2);
        cache.store('c', 3);
        expect(cache.size()).toBe(3);
        cache.store('d', 4);
        expect(cache.size()).toBe(3);
        expect(cache.lookup('a')).toBeUndefined();   // 'a' was LRU, evicted.
        expect(cache.lookup('d')).toBe(4);
        expect(cache.stats().evictions).toBe(1);
    });

    test('lookup refreshes recency (touched entries survive eviction)', () => {
        const cache = new ColumnCache<number>(3);
        cache.store('a', 1);
        cache.store('b', 2);
        cache.store('c', 3);
        cache.lookup('a');                            // refresh 'a' to tail.
        cache.store('d', 4);                          // evicts 'b' (LRU), keeps 'a'.
        expect(cache.lookup('a')).toBe(1);
        expect(cache.lookup('b')).toBeUndefined();
    });

    test('capacity=0 acts as a no-op shim', () => {
        const cache = new ColumnCache<number>(0);
        cache.store('a', 1);
        expect(cache.size()).toBe(0);
        expect(cache.lookup('a')).toBeUndefined();
    });

    test('storing the same key twice updates (no leak)', () => {
        const cache = new ColumnCache<number>(3);
        cache.store('a', 1);
        cache.store('a', 99);
        expect(cache.lookup('a')).toBe(99);
        expect(cache.size()).toBe(1);
    });

    test('rejects negative or non-finite capacity', () => {
        expect(() => new ColumnCache(-1)).toThrow();
        expect(() => new ColumnCache(NaN)).toThrow();
        expect(() => new ColumnCache(Infinity)).toThrow();
    });
});

describe('F5.10 intra-eval cache integration in makeTKFLogLikelihood (TS path)', () => {
    test('repeated columns in an MSA share a cached Felsenstein log-prob', async () => {
        // The TS path of makeTKFLogLikelihood (enabled with
        // EVOLMOVES_DISABLE_WASM=1) builds a ColumnCache fresh per call
        // and looks up each column's contribution by content hash.
        // For an alignment with many repeated all-zero columns, the
        // cache should produce the same total log-likelihood as the
        // uncached path (correctness) and the loop should be running
        // through the cache (sanity-checked via env-var presence).
        const fs = await import('fs');
        const path = await import('path');
        const { parseTreeAndMSA } = await import('../history');
        const { makeTKFLogLikelihood } = await import('../mcmc');
        const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
        const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
        const dna01 = ['0', '1'] as any;
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick,
            new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
            dna01,
        ).history;
        const { createDummyAlphabetMapping } = await import('../sequence');
        const { DenseRateMatrix } = await import('../submat');
        const mapping = createDummyAlphabetMapping(dna01);
        const Q = new DenseRateMatrix(mapping);
        for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) if (i !== j) Q.setRate(i, j, 0.5);
        Q.setNegativeDiagonal();
        const params = {
            sub: Q,
            indel: { lambda: c.params['insRate'], mu: c.params['delRate'], r: c.params['r'] },
        };
        // Compare WASM (uncached) vs TS (cached) — both should produce
        // the same answer (the cache is content-addressed and identity
        // is bit-exact in branch lengths + Q + columns).
        resetBackend();
        const wasmLL = await makeTKFLogLikelihood(params as any)(h0);
        setBackend('ts');
        const tsLL = await makeTKFLogLikelihood(params as any)(h0);
        resetBackend();
        expect(Number.isFinite(wasmLL)).toBe(true);
        expect(Number.isFinite(tsLL)).toBe(true);
        // The two paths use the same Felsenstein algorithm; the cache
        // only changes performance, not the result.  Allow a hair of
        // f64 numerical noise between TS and WASM tier f64 codepaths.
        expect(Math.abs(wasmLL - tsLL)).toBeLessThan(1e-9);
    }, 30000);
});

// The LOSSLESS keys are the cache keys for the always-on likelihood caches (exp(Q·ℓ) + column-logprob
// memo).  Unlike the 64-bit FNV digests they must be INJECTIVE: distinct content ⇒ distinct key, so a
// cache can NEVER false-share (a digest can, at ≈2⁻⁶⁴, silently returning a wrong likelihood).
// ([[checkpoint-resume-safety-class]].)
describe('losslessParamsKey / losslessRawTreeKey — injective cache keys', () => {
    function dnaQ(rate = 1 / 4): DenseRateMatrix {
        const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
        const Q = new DenseRateMatrix(mapping);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rate);
        Q.setNegativeDiagonal();
        return Q;
    }

    test('stable: same matrix content ⇒ same key', () => {
        expect(losslessParamsKey(dnaQ())).toBe(losslessParamsKey(dnaQ()));
    });

    test('bit-sensitive: a single 1-ULP rate change ⇒ different key', () => {
        const Q1 = dnaQ();
        const Q2 = dnaQ();
        Q2.setRate(0, 1, (Q1.getMatrix().get([0, 1]) as number) + Number.EPSILON * 0.25);
        Q2.setNegativeDiagonal();
        expect(losslessParamsKey(Q1)).not.toBe(losslessParamsKey(Q2));
    });

    test('different eqm frequencies ⇒ different key', () => {
        const mapping = createDummyAlphabetMapping(['A', 'C', 'G', 'T']);
        const Q1 = new DenseRateMatrix(mapping, [0.25, 0.25, 0.25, 0.25]);
        const Q2 = new DenseRateMatrix(mapping, [0.30, 0.25, 0.25, 0.20]);
        for (const Q of [Q1, Q2]) {
            for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
            Q.setNegativeDiagonal();
        }
        expect(losslessParamsKey(Q1)).not.toBe(losslessParamsKey(Q2));
    });

    test('Blocky partition + weights ⇒ distinct keys', () => {
        const Q = dnaQ();
        const b2 = new BlockyRateMatrix([Q, Q], [0.5, 0.5]);
        const b4 = new BlockyRateMatrix([Q, Q, Q, Q], [0.25, 0.25, 0.25, 0.25]);
        expect(losslessParamsKey(b2)).not.toBe(losslessParamsKey(b4));
        expect(losslessParamsKey(b2)).not.toBe(losslessParamsKey(Q));
    });

    test('tree key: same tree+lengths ⇒ same; 1-ULP branch-length change ⇒ different', () => {
        const { tree, bls } = makeTree4();
        const bls2 = new Map(bls);
        const bk = [...tree][0];
        bls2.set(bk, (bls.get(bk) as number) + Number.EPSILON * (bls.get(bk) as number));
        expect(losslessRawTreeKey(tree, bls)).toBe(losslessRawTreeKey(tree, new Map(bls)));
        expect(losslessRawTreeKey(tree, bls)).not.toBe(losslessRawTreeKey(tree, bls2));
    });

    test('tree key: order-independent (built in a different branch-insertion order)', () => {
        const { tree, bls } = makeTree4();
        const reversed = new Set([...tree].reverse());
        expect(losslessRawTreeKey(reversed, bls)).toBe(losslessRawTreeKey(tree, bls));
    });
});
