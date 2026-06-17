/**
 * Diagnostic: where is the per-evalLL time spent on the WASM path?
 *
 * Decomposes makeTKFLogLikelihood into:
 *   (a) precomputeFelsensteinParams — exp(Q·t) per branch
 *   (b) felsensteinMSALogLikelihoodAsync — the kernel call itself
 *   (c) the indel pair-HMM term (TKF92JointPairHMM construction +
 *       logPathProb across pairs)
 *
 * Hypothesis: at high col counts with conserved alignments, dedup
 * cuts (b) but (a) and (c) are the actual bottlenecks for small
 * trees, so dedup looks like a no-op on WASM.
 */
import { parseTreeAndMSA, BuildMSA } from '../history';
import { precomputeFelsensteinParams } from '../felsenstein';
import { felsensteinMSALogLikelihoodAsync } from '../wasm/felsenstein-wasm';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { GetTreeNodes } from '../tree';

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
    return { newick: rec(0, L) + ';', internals };
}

function makeFixture(L: number, alphabet: Alphabet, cols: number, conservedFrac: number) {
    const k = alphabet.length;
    let prev = 12345;
    const rng = () => { prev = (prev * 1664525 + 1013904223) % 2147483647; return prev / 2147483647; };
    const seqs: Record<string, string> = {};
    for (let i = 0; i < L; i++) seqs[`L${i}`] = '';
    for (let c = 0; c < cols; c++) {
        if (rng() < conservedFrac) for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[0];
        else for (let i = 0; i < L; i++) seqs[`L${i}`] += alphabet[Math.floor(rng() * k)];
    }
    const { newick, internals } = makeBalancedTreeNewick(L, 0.1);
    const stkInput = new Map<string, string>();
    for (let i = 0; i < L; i++) stkInput.set(`L${i}`, seqs[`L${i}`]);
    for (const name of internals) stkInput.set(name, '*'.repeat(cols));
    return parseTreeAndMSA(newick, stkInput as any, alphabet).history;
}

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const PROTEIN: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');

async function timeN<T>(n: number, fn: () => Promise<T>): Promise<number> {
    const t0 = Date.now();
    for (let i = 0; i < n; i++) await fn();
    return Date.now() - t0;
}

describe('WASM bottleneck breakdown', () => {
    test('decompose makeTKFLogLikelihood time on conserved fixture', async () => {
        const N = 8;
        const cases: { label: string; alphabet: Alphabet; L: number; cols: number }[] = [
            { label: 'DNA k=4 L=4   cols=200', alphabet: DNA, L: 4, cols: 200 },
            { label: 'DNA k=4 L=16  cols=200', alphabet: DNA, L: 16, cols: 200 },
            { label: 'Protein L=4   cols=100', alphabet: PROTEIN, L: 4, cols: 100 },
            { label: 'Protein L=16  cols=100', alphabet: PROTEIN, L: 16, cols: 100 },
            { label: 'DNA k=4 L=4   cols=2000', alphabet: DNA, L: 4, cols: 2000 },
            { label: 'Protein L=4   cols=1000', alphabet: PROTEIN, L: 4, cols: 1000 },
        ];
        const lines: string[] = [];
        for (const c of cases) {
            const h = makeFixture(c.L, c.alphabet, c.cols, 0.95);
            const params = makeUniformQ(c.alphabet);
            const nodes = Array.from(GetTreeNodes(h.tree));
            const root = nodes[nodes.length - 1];
            const msa = BuildMSA(h);

            // Warm up.
            const prefels0 = precomputeFelsensteinParams(params.sub, h.branchLength, h.tree, root);
            await felsensteinMSALogLikelihoodAsync(h, params.sub, root, msa, prefels0);

            // (a) precomputeFelsensteinParams alone.
            const tPre = await timeN(N, async () => {
                return precomputeFelsensteinParams(params.sub, h.branchLength, h.tree, root);
            });

            // (b) felsensteinMSALogLikelihoodAsync alone (using pre-built
            // fels), with dedup forced on vs forced off.  Dedup's production
            // gate is "max rate-matrix block ≥ 2" (auto on for any real
            // alphabet, incl. DNA, since the #98 packed key made it cheap
            // enough to pay off there too) but we override both ways here to
            // make the per-alphabet tradeoff visible.
            const prefels = precomputeFelsensteinParams(params.sub, h.branchLength, h.tree, root);
            process.env.EVOLMOVES_FORCE_WASM_DEDUP = '1';
            delete process.env.EVOLMOVES_DISABLE_WASM_DEDUP;
            const tKernelDedup = await timeN(N, async () => {
                return felsensteinMSALogLikelihoodAsync(h, params.sub, root, msa, prefels);
            });
            delete process.env.EVOLMOVES_FORCE_WASM_DEDUP;
            process.env.EVOLMOVES_DISABLE_WASM_DEDUP = '1';
            const tKernelNoDedup = await timeN(N, async () => {
                return felsensteinMSALogLikelihoodAsync(h, params.sub, root, msa, prefels);
            });
            delete process.env.EVOLMOVES_DISABLE_WASM_DEDUP;

            const line = `  ${c.label.padEnd(26)} pre=${String(tPre).padStart(5)}ms  kernel(no-dedup)=${String(tKernelNoDedup).padStart(5)}ms  kernel(dedup)=${String(tKernelDedup).padStart(5)}ms`;
            lines.push(line);
        }
        // eslint-disable-next-line no-console
        console.log('\n[WASM breakdown: precompute vs kernel, N=8 calls each]');
        for (const l of lines) {
            // eslint-disable-next-line no-console
            console.log(l);
        }
    }, 240000);
});
