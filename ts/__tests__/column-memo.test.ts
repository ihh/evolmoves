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
import { felsensteinMSALogLikelihoodAsync } from '../wasm/felsenstein-wasm';
import { rawTreeHash } from '../cache/canonical-hash';
import {
    columnMemoInner, columnMemoContextHash, columnMemoStats, resetColumnMemo,
} from '../cache/column-memo';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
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
    const savedWgsl = process.env.EVOLMOVES_DISABLE_WGSL;
    beforeAll(() => { process.env.EVOLMOVES_DISABLE_WGSL = '1'; });
    afterAll(() => { if (savedWgsl === undefined) delete process.env.EVOLMOVES_DISABLE_WGSL; else process.env.EVOLMOVES_DISABLE_WGSL = savedWgsl; });
    afterEach(() => { delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO; resetColumnMemo(); });

    async function llMemoOff(h: History, p: TKF92Params): Promise<number> {
        process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = '1';
        resetColumnMemo();
        const v = await evalLL(h, p);
        delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO;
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
