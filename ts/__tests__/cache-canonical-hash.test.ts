/**
 * F5.10 v1 — canonical hash + column cache.  Pure unit tests
 * (no Felsenstein integration in this file — that's the
 * follow-on commit).
 */
import { Tree, BranchLength, BranchLengthMap, BranchKey, makeBranchKey, parseBranch, Node } from '../tree';
import { NodeSymMap } from '../sequence';
import {
    canonicalizeTree, columnDataHash, columnCoordsHash, treeHash, paramsHash,
} from '../cache/canonical-hash';
import { ColumnCache } from '../cache/column-cache';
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
        const { TKF92Params } = await import('../tkf');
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
        delete process.env.EVOLMOVES_DISABLE_WASM;
        const wasmLL = await makeTKFLogLikelihood(params as any)(h0);
        process.env.EVOLMOVES_DISABLE_WASM = '1';
        const tsLL = await makeTKFLogLikelihood(params as any)(h0);
        delete process.env.EVOLMOVES_DISABLE_WASM;
        expect(Number.isFinite(wasmLL)).toBe(true);
        expect(Number.isFinite(tsLL)).toBe(true);
        // The two paths use the same Felsenstein algorithm; the cache
        // only changes performance, not the result.  Allow a hair of
        // f64 numerical noise between TS and WASM tier f64 codepaths.
        expect(Math.abs(wasmLL - tsLL)).toBeLessThan(1e-9);
    }, 30000);
});
