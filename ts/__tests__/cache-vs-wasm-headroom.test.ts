/**
 * Headroom check: TS+cache vs WASM (no cache) on the conserved-column
 * fixture, both DNA and protein.  Answers "do benchmarks (which use the
 * WASM path by default) actually benefit from the column cache, or
 * would they be net-faster forcing TS+cache?"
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

function makeBalancedTreeNewick(L: number, bl: number): { newick: string; internals: string[] } {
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

describe('TS+cache vs WASM-no-cache headroom', () => {
    test('compare three paths on conserved fixture (DNA + protein)', async () => {
        const N_CALLS = 4;
        const conservedFrac = 0.95;
        const cases: { label: string; alphabet: Alphabet; L: number; cols: number }[] = [
            { label: 'DNA k=4 L=4', alphabet: DNA, L: 4, cols: 200 },
            { label: 'DNA k=4 L=16', alphabet: DNA, L: 16, cols: 200 },
            { label: 'Protein k=20 L=4', alphabet: PROTEIN, L: 4, cols: 100 },
            { label: 'Protein k=20 L=16', alphabet: PROTEIN, L: 16, cols: 100 },
        ];
        const lines: string[] = [];
        for (const c of cases) {
            const h = makeFixture(c.L, c.alphabet, c.cols, conservedFrac);
            const params = makeUniformQ(c.alphabet);
            const ll = makeTKFLogLikelihood(params);
            // Warm up all three paths.
            process.env.EVOLMOVES_DISABLE_WASM = '1';
            process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '1';
            await ll(h);
            process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '0';
            await ll(h);
            delete process.env.EVOLMOVES_DISABLE_WASM;
            await ll(h);
            // Measure.
            process.env.EVOLMOVES_DISABLE_WASM = '1';
            process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '1';
            const tTsNoCache = await timeNCalls(N_CALLS, () => ll(h));
            process.env.EVOLMOVES_DISABLE_COLUMN_CACHE = '0';
            const tTsCache = await timeNCalls(N_CALLS, () => ll(h));
            delete process.env.EVOLMOVES_DISABLE_WASM;
            delete process.env.EVOLMOVES_DISABLE_COLUMN_CACHE;
            const tWasm = await timeNCalls(N_CALLS, () => ll(h));
            const line = `  ${c.label.padEnd(18)} TS=${String(tTsNoCache).padStart(5)}ms  TS+cache=${String(tTsCache).padStart(5)}ms  WASM=${String(tWasm).padStart(5)}ms  | WASM/(TS+cache)=${(tWasm/Math.max(1,tTsCache)).toFixed(2)}×`;
            lines.push(line);
        }
        // eslint-disable-next-line no-console
        console.log('\n[Headroom: which path is fastest?]');
        for (const l of lines) {
            // eslint-disable-next-line no-console
            console.log(l);
        }
    }, 240000);
});
