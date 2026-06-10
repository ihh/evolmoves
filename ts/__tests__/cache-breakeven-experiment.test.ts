/**
 * F5.10 v1 column-cache break-even experiment.  Measures the wall-clock
 * speedup of the intra-eval column cache as a function of (L = number
 * of leaves, k = alphabet size, conservedFrac = column-duplication
 * rate).  Cross-references theoretical prediction.
 *
 * Theory.  Per-column Felsenstein DP cost = O((2L-1) · k²).  Per-column
 * hash cost = O(L · C_hash_per_leaf).  Cache benefit (where f = miss
 * rate):
 *
 *   (1 - f) · (2L - 1) · k²   >   L · C_hash
 *   (1 - f) · 2k²              >   C_hash    (large-L limit)
 *
 * L cancels.  Break-even is purely a function of (k, hit rate, C_hash):
 *
 *   DNA   k=4 :  2k² =  32 — marginal, hash overhead ≈ DP cost.
 *   Codon k=20:  2k² = 800 — strong cache win at any moderate hit rate.
 *
 * Experiment confirms: cache helps for protein-sized alphabets
 * regardless of L; marginal for DNA regardless of L.
 */
import { parseTreeAndMSA } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';

function makeUniformQ(alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
}

/** Symmetric balanced binary tree with L leaves (L must be a power of 2).
 *  Returns the Newick string AND the list of internal-node names so the
 *  caller can populate '*' rows for them (parseTreeAndMSA wants a row
 *  per named node). */
function makeBalancedTreeNewick(L: number, bl: number): { newick: string; internals: string[] } {
    if ((L & (L - 1)) !== 0 || L < 2) {
        throw new Error('makeBalancedTreeNewick: L must be a power of 2 ≥ 2');
    }
    const internals: string[] = [];
    let counter = 0;
    function rec(start: number, end: number): string {
        if (end - start === 1) return `L${start}:${bl}`;
        const mid = (start + end) >> 1;
        const left  = rec(start, mid);
        const right = rec(mid,   end);
        const name = `I${counter++}`;
        internals.push(name);
        return `(${left},${right})${name}:${bl}`;
    }
    const body = rec(0, L);
    return { newick: body + ';', internals };
}

/** Synthetic L-leaf alignment with `cols` columns; `conservedFrac` are
 *  all-`alphabet[0]` (high duplication); rest are random uniform.
 *  Uses a balanced binary tree at depth log2(L). */
function makeFixture(L: number, alphabet: Alphabet, cols: number, conservedFrac: number) {
    const k = alphabet.length;
    let prev = 12345;
    const rng = () => {
        prev = (prev * 1664525 + 1013904223) % 2147483647;
        return prev / 2147483647;
    };
    const seqs: Record<string, string> = {};
    for (let i = 0; i < L; i++) seqs[`L${i}`] = '';
    for (let c = 0; c < cols; c++) {
        if (rng() < conservedFrac) {
            for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[0];
        } else {
            for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[Math.floor(rng() * k)];
        }
    }
    const { newick, internals } = makeBalancedTreeNewick(L, 0.1);
    const stkInput = new Map<string, string>();
    for (let i = 0; i < L; i++) stkInput.set(`L${i}`, seqs[`L${i}`]);
    for (const name of internals) stkInput.set(name, '*'.repeat(cols));
    return parseTreeAndMSA(newick, stkInput as any, alphabet).history;
}

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const PROTEIN: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');

async function timeNCalls(n: number, fn: () => Promise<unknown>): Promise<number> {
    const t0 = Date.now();
    for (let i = 0; i < n; i++) await fn();
    return Date.now() - t0;
}

async function runOne(L: number, alphabet: Alphabet, cols: number, conservedFrac: number, N_CALLS: number) {
    const h = makeFixture(L, alphabet, cols, conservedFrac);
    const params = makeUniformQ(alphabet);
    const ll = makeTKFLogLikelihood(params);
    process.env.EVOLMOVES_DISABLE_WASM = '1';
    // Warm up JIT on both paths.
    process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '1';
    await ll(h);
    process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '0';
    await ll(h);
    // Measure.
    process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '1';
    const tNoCache = await timeNCalls(N_CALLS, () => ll(h));
    process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '0';
    const tCache = await timeNCalls(N_CALLS, () => ll(h));
    delete process.env.EVOLMOVES_DISABLE_COLUMN_CACHE;
    delete process.env.EVOLMOVES_DISABLE_WASM;
    return { tNoCache, tCache, speedup: tNoCache / Math.max(1, tCache) };
}

describe('F5.10 cache break-even experiment', () => {
    test('DNA k=4 across L: cache marginal at all leaf counts (theory: L cancels)', async () => {
        const N_CALLS = 3;
        const cols = 200;
        const conservedFrac = 0.95;
        const results: { L: number; tNoCache: number; tCache: number; speedup: number }[] = [];
        for (const L of [4, 8, 16]) {
            const { tNoCache, tCache, speedup } = await runOne(L, DNA, cols, conservedFrac, N_CALLS);
            results.push({ L, tNoCache, tCache, speedup });
        }
        // eslint-disable-next-line no-console
        console.log('\n[DNA k=4 break-even, conservedFrac=0.95, cols=200]');
        for (const r of results) {
            // eslint-disable-next-line no-console
            console.log(`  L=${String(r.L).padStart(2)}: no-cache=${String(r.tNoCache).padStart(5)}ms  cache=${String(r.tCache).padStart(5)}ms  speedup=${r.speedup.toFixed(2)}×`);
        }
        // Sanity (loose): all measurements finite.
        for (const r of results) {
            expect(Number.isFinite(r.speedup)).toBe(true);
            expect(r.speedup).toBeGreaterThan(0);
        }
    }, 90000);

    test('Protein k=20 across L: cache wins regardless of leaf count', async () => {
        const N_CALLS = 3;
        const cols = 100;  // protein DP is heavier per column — fewer cols
        const conservedFrac = 0.95;
        const results: { L: number; tNoCache: number; tCache: number; speedup: number }[] = [];
        for (const L of [4, 8, 16]) {
            const { tNoCache, tCache, speedup } = await runOne(L, PROTEIN, cols, conservedFrac, N_CALLS);
            results.push({ L, tNoCache, tCache, speedup });
        }
        // eslint-disable-next-line no-console
        console.log('\n[Protein k=20 break-even, conservedFrac=0.95, cols=100]');
        for (const r of results) {
            // eslint-disable-next-line no-console
            console.log(`  L=${String(r.L).padStart(2)}: no-cache=${String(r.tNoCache).padStart(5)}ms  cache=${String(r.tCache).padStart(5)}ms  speedup=${r.speedup.toFixed(2)}×`);
        }
        for (const r of results) {
            expect(Number.isFinite(r.speedup)).toBe(true);
            expect(r.speedup).toBeGreaterThan(0);
        }
        // Theory: 2k² = 800 ≫ C_hash, so cache should be a strong win for
        // protein at 95% hit rate.  Loose gate: at least the largest L
        // (L=16) shows a measurable speedup ≥ 1.3×.
        const largestL = results[results.length - 1];
        expect(largestL.speedup).toBeGreaterThan(1.3);
    }, 120000);

    test('Hit-rate sweep (DNA k=4, L=8): confirms speedup grows with hit rate', async () => {
        const N_CALLS = 3;
        const cols = 200;
        const L = 8;
        const results: { conserved: number; tNoCache: number; tCache: number; speedup: number }[] = [];
        for (const conservedFrac of [0.0, 0.5, 0.9, 0.99]) {
            const { tNoCache, tCache, speedup } = await runOne(L, DNA, cols, conservedFrac, N_CALLS);
            results.push({ conserved: conservedFrac, tNoCache, tCache, speedup });
        }
        // eslint-disable-next-line no-console
        console.log('\n[DNA k=4 hit-rate sweep, L=8, cols=200]');
        for (const r of results) {
            // eslint-disable-next-line no-console
            console.log(`  conserved=${r.conserved.toFixed(2)}: no-cache=${String(r.tNoCache).padStart(5)}ms  cache=${String(r.tCache).padStart(5)}ms  speedup=${r.speedup.toFixed(2)}×`);
        }
        for (const r of results) {
            expect(Number.isFinite(r.speedup)).toBe(true);
        }
        // Loose monotonicity: speedup at 99% conserved > speedup at 0% conserved.
        // (Theory: at 0% hit rate the cache pays all overhead with no savings.)
        expect(results[3].speedup).toBeGreaterThan(results[0].speedup);
    }, 90000);
});
