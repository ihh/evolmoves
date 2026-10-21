/**
 * #35 — cross-eval per-column substitution-likelihood memo.
 *
 * Pins (a) `rawTreeHash` is a deterministic, bit-exact, order-invariant function
 * of (topology, branch-length bits); (b) the memo store's outer context LRU is
 * bounded; (c) — the load-bearing tests — `felsensteinMSALogLikelihoodAsync` with
 * the memo ON is BYTE-identical to memo-OFF (cold and warm), and actually reuses
 * columns across evaluations at a fixed `(params.sub, tree, root)` context while
 * correctly MISSING when the context changes (branch length, params, root).
 *
 * WGSL is forced off so the deterministic f64 WASM/TS path (where the memo lives)
 * runs; the memo deliberately does not touch the GPU scalar-reduction path.
 */
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { precomputeFelsensteinParams } from '../felsenstein';
import { felsensteinMSALogLikelihoodAsync, setColumnMemoDisabledForTest, setForceTsFallback } from '../wasm/felsenstein-wasm';
import { setGpuPolicy, resetGpuPolicy } from '../gpu-policy';
import { rawTreeHash } from '../cache/canonical-hash';
import {
    columnMemoInner, columnMemoContextHash, columnMemoContextHashFor, columnMemoStats, resetColumnMemo,
} from '../cache/column-memo';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { cigarTreeToHistory } from '../cigartree';
import { GetTreeNodes, Tree, BranchLengthMap, makeBranchKey } from '../tree';

function makeUniformQ(alphabet: Alphabet, off = 1): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, off / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
}
function makeBalancedTreeNewick(L: number, bl: number): { newick: string; internals: string[] } {
    const internals: string[] = [];
    let counter = 0;
    function rec(start: number, end: number): string {
        if (end - start === 1) return `L${start}:${bl}`;
        const mid = (start + end) >> 1;
        const name = `I${counter++}`;
        internals.push(name);
        return `(${rec(start, mid)},${rec(mid, end)})${name}:${bl}`;
    }
    return { newick: rec(0, L) + ';', internals };
}
function makeFixture(L: number, alphabet: Alphabet, cols: number, conservedFrac: number) {
    const k = alphabet.length;
    let prev = 24680;
    const rng = () => { prev = (prev * 1664525 + 1013904223) % 2147483647; return prev / 2147483647; };
    const seqs: Record<string, string> = {};
    for (let i = 0; i < L; i++) seqs[`L${i}`] = '';
    for (let c = 0; c < cols; c++) {
        if (rng() < conservedFrac) for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[0];
        else for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[Math.floor(rng() * k)];
    }
    const { newick, internals } = makeBalancedTreeNewick(L, 0.1);
    const stk = new Map<string, string>();
    for (let i = 0; i < L; i++) stk.set(`L${i}`, seqs[`L${i}`]);
    for (const name of internals) stk.set(name, '*'.repeat(cols));
    return parseTreeAndMSA(newick, stk as any, alphabet).history;
}
const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const PROTEIN: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');

/** Next representable f64 above `x` (x finite, positive here) — no BigInt. */
function nextUp(x: number): number {
    const f = new Float64Array(1); f[0] = x;
    const u = new Uint32Array(f.buffer); // little-endian: u[0]=low32, u[1]=high32
    if (u[0] === 0xffffffff) { u[0] = 0; u[1] = (u[1] + 1) >>> 0; } else { u[0] = (u[0] + 1) >>> 0; }
    return f[0];
}

function rootOf(h: History): number { const ns = Array.from(GetTreeNodes(h.tree)); return ns[ns.length - 1]; }
async function evalLL(h: History, p: TKF92Params): Promise<number> {
    const root = rootOf(h);
    const prefels = precomputeFelsensteinParams(p.sub, h.branchLength, h.tree, root);
    return felsensteinMSALogLikelihoodAsync(h, p.sub, root, BuildMSA(h), prefels);
}

describe('rawTreeHash', () => {
    const t: Tree = new Set([makeBranchKey(0, 4), makeBranchKey(1, 4), makeBranchKey(4, 5), makeBranchKey(2, 5), makeBranchKey(3, 5)]);
    const bl: BranchLengthMap = new Map([...t].map((b, i) => [b, 0.1 * (i + 1)]));
    test('deterministic', () => { expect(rawTreeHash(t, bl)).toBe(rawTreeHash(t, bl)); });
    test('insertion-order invariant', () => {
        const t2: Tree = new Set([...t].reverse());
        const bl2: BranchLengthMap = new Map([...t].map(b => [b, bl.get(b)!]));
        expect(rawTreeHash(t2, bl2)).toBe(rawTreeHash(t, bl));
    });
    test('bit-exact: one branch +1 ulp changes the hash', () => {
        const b0 = [...t][0];
        const bl2 = new Map(bl); bl2.set(b0, nextUp(bl.get(b0)!));
        expect(rawTreeHash(t, bl2)).not.toBe(rawTreeHash(t, bl));
    });
});

describe('columnMemo store', () => {
    test('outer context LRU is bounded (≤ 4 contexts)', () => {
        resetColumnMemo();
        for (let i = 0; i < 8; i++) columnMemoInner(columnMemoContextHash('p', 't' + i, 0));
        expect(columnMemoStats().contexts).toBeLessThanOrEqual(4);
        resetColumnMemo();
    });
});

describe('felsensteinMSALogLikelihoodAsync column memo (#35)', () => {
    beforeAll(() => { setGpuPolicy('neither'); });   // f64 determinism (GPU off)
    afterAll(() => { resetGpuPolicy(); });
    afterEach(() => { setForceTsFallback(false); setColumnMemoDisabledForTest(false); resetColumnMemo(); });

    async function llMemoOff(h: History, p: TKF92Params): Promise<number> {
        setColumnMemoDisabledForTest(true);
        resetColumnMemo();
        const v = await evalLL(h, p);
        setColumnMemoDisabledForTest(false);
        return v;
    }

    test.each([['protein', PROTEIN], ['DNA', DNA]] as const)(
        '%s: memo-ON (cold + warm) is BYTE-identical to memo-OFF', async (_label, alph) => {
            const h = makeFixture(8, alph, 200, 0.4);
            const p = makeUniformQ(alph);
            const off = await llMemoOff(h, p);
            resetColumnMemo();
            const onCold = await evalLL(h, p);       // populates memo
            const onWarm = await evalLL(h, p);        // all hits, kernel skipped
            expect(Object.is(onCold, off)).toBe(true);
            expect(Object.is(onWarm, off)).toBe(true);
            expect(columnMemoStats().hits).toBeGreaterThan(0); // warm eval reused columns
        });


    test('a different ancestral extent cannot reuse the previous representative column value', async () => {
        // Two columns from the serial/parallel replica gate have the same leaf A
        // observation, but different pruning paths. Their f64 answers differ.
        const h = cigarTreeToHistory({
    "node": 8,
    "id": "I3",
    "cigar": "8I",
    "child": [
        {
            "node": 1,
            "id": "L1",
            "distance": 0.0339424180785135,
            "cigar": "8M",
            "sequence": "TCCCATTC"
        },
        {
            "node": 7,
            "id": "I2",
            "distance": 0.0001537685290650126,
            "cigar": "8M",
            "child": [
                {
                    "node": 5,
                    "id": "I0",
                    "distance": 0.863248933179351,
                    "cigar": "1M1D2M2I4M",
                    "child": [
                        {
                            "node": 2,
                            "id": "L2",
                            "distance": 0.16902326748935936,
                            "cigar": "1I2M2I1M1D1M4D",
                            "sequence": "CTCCATG"
                        },
                        {
                            "node": 0,
                            "id": "L0",
                            "distance": 0.07636530674298281,
                            "cigar": "1D8M",
                            "sequence": "CTTCATGC"
                        }
                    ]
                },
                {
                    "node": 6,
                    "id": "I1",
                    "distance": 0.02549465739319237,
                    "cigar": "8M",
                    "child": [
                        {
                            "node": 4,
                            "id": "L4",
                            "distance": 0.019461287024094644,
                            "cigar": "8M",
                            "sequence": "TCTCATTC"
                        },
                        {
                            "node": 3,
                            "id": "L3",
                            "distance": 0.012310361563441403,
                            "cigar": "8M",
                            "sequence": "TCTCATTC"
                        }
                    ]
                }
            ]
        }
    ]
}, DNA);
        const p = makeUniformQ(DNA, 4 / 3);
        const root = 8;
        const fels = precomputeFelsensteinParams(p.sub, h.branchLength, h.tree, root);
        const leafOnly = new Map([[2, 4]]);
        const ancestral = new Map([[5, 3], [2, 4]]);
        const evaluate = (col: Map<number, number>) =>
            felsensteinMSALogLikelihoodAsync(h, p.sub, root, [col, col], fels);
        setColumnMemoDisabledForTest(true);
        const expectedLeaf = await evaluate(leafOnly);
        const expectedAncestral = await evaluate(ancestral);
        expect(expectedLeaf).not.toBe(expectedAncestral);
        setColumnMemoDisabledForTest(false);
        resetColumnMemo();
        expect(await evaluate(leafOnly)).toBe(expectedLeaf);
        expect(await evaluate(ancestral)).toBe(expectedAncestral);
        expect(await evaluate(leafOnly)).toBe(expectedLeaf);
        expect(columnMemoStats().hits).toBe(1);
    });

    test.each([false, true])('tree insertion order is NOT part of the pruning context — kernel + memo are order-invariant (issue #65; force TS: %s)', async (forceTs) => {
        setForceTsFallback(forceTs);
        const h = parseTreeAndMSA('(A:0.1,B:0.2,C:0.3)R;',
            new Map([['A', 'AA'], ['B', 'CC'], ['C', 'GG'], ['R', '**']]) as never, DNA).history;
        const reversed: History = { ...h, tree: new Set([...h.tree].reverse()) };
        const q = new DenseRateMatrix(createDummyAlphabetMapping(DNA));
        const p: TKF92Params = { sub: q, indel: { lambda: 0.03, mu: 0.035, r: 0.6 } };
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
            if (i !== j) q.setRate(i, j, Math.abs(i - j) === 2 ? 0.3 : 0.1);
        }
        q.setNegativeDiagonal();
        const root = Math.max(...GetTreeNodes(h.tree));
        const evaluate = (state: History) => felsensteinMSALogLikelihoodAsync(state, p.sub, root,
            BuildMSA(state), precomputeFelsensteinParams(p.sub, state.branchLength, state.tree, root));
        setColumnMemoDisabledForTest(true);
        const expected = await evaluate(h), expectedReversed = await evaluate(reversed);
        // Issue #65 fix (ts/tree.ts computeDirectedTopology canonical child-order sort, task #12): the
        // Felsenstein kernel sums the degree-3 root's three child terms in CONTENT order (ascending node id),
        // so a reversed tree-Set gives the BITWISE-equal logL on BOTH the WASM and TS paths — and the memo
        // context is order-invariant too (no insertion-order term needed; losslessRawTreeKey is content-keyed).
        expect(expected).toBe(expectedReversed);
        expect(columnMemoContextHashFor(p.sub, h.tree, h.branchLength, root))
            .toBe(columnMemoContextHashFor(p.sub, reversed.tree, reversed.branchLength, root));
        setColumnMemoDisabledForTest(false);
        resetColumnMemo();
        expect(await evaluate(h)).toBe(expected);
        expect(await evaluate(reversed)).toBe(expectedReversed);
        expect(await evaluate(h)).toBe(expected);
    });

    test('warm re-eval of the same state reuses every unique column (no new kernel work)', async () => {
        const h = makeFixture(8, PROTEIN, 200, 0.4);
        const p = makeUniformQ(PROTEIN);
        resetColumnMemo();
        await evalLL(h, p);                       // cold: all groups miss → computed
        const s1 = columnMemoStats();
        expect(s1.misses).toBeGreaterThan(0);
        expect(s1.hits).toBe(0);
        await evalLL(h, p);                        // warm: all groups hit
        const s2 = columnMemoStats();
        expect(s2.misses).toBe(s1.misses);         // zero new kernel columns
        expect(s2.hits - s1.hits).toBe(s1.misses); // reused exactly the cold-computed set
    });

    test('context switch (tree A → B → A): B misses, back-to-A re-hits, all totals == memo-OFF', async () => {
        const h = makeFixture(8, PROTEIN, 150, 0.4);
        const p = makeUniformQ(PROTEIN);
        // tree B: same topology, one branch length perturbed by +1 ulp.
        const b0 = [...h.tree][0];
        const hB: History = { ...h, branchLength: new Map(h.branchLength) };
        hB.branchLength.set(b0, nextUp(h.branchLength.get(b0)!));

        const offA = await llMemoOff(h, p);
        const offB = await llMemoOff(hB, p);
        resetColumnMemo();
        const a1 = await evalLL(h, p);
        const hitsAfterA = columnMemoStats().hits;
        const b1 = await evalLL(hB, p);     // different context → fresh bucket
        const a2 = await evalLL(h, p);      // A bucket survived LRU → re-hits
        expect(Object.is(a1, offA)).toBe(true);
        expect(Object.is(b1, offB)).toBe(true);
        expect(Object.is(a2, offA)).toBe(true);
        expect(columnMemoStats().hits).toBeGreaterThan(hitsAfterA); // A re-hit on the 3rd eval
        expect(columnMemoStats().contexts).toBe(2);
    });

    test('param isolation (Q1 → Q2 → Q1): Q2 does not reuse Q1 values', async () => {
        const h = makeFixture(8, PROTEIN, 150, 0.4);
        const p1 = makeUniformQ(PROTEIN, 1.0);
        const p2 = makeUniformQ(PROTEIN, 2.0); // different rate matrix ⇒ different values + context
        const off1 = await llMemoOff(h, p1);
        const off2 = await llMemoOff(h, p2);
        expect(off1).not.toBeCloseTo(off2, 6); // sanity: the two params really differ
        resetColumnMemo();
        const v1 = await evalLL(h, p1);
        const v2 = await evalLL(h, p2);
        const v1again = await evalLL(h, p1);
        expect(Object.is(v1, off1)).toBe(true);
        expect(Object.is(v2, off2)).toBe(true);
        expect(Object.is(v1again, off1)).toBe(true);
    });
});
