/**
 * #98 — column-dedup correctness regression for the production path
 * `felsensteinMSALogLikelihoodAsync`.
 *
 * The dedup groups identical MSA columns by {@link columnLeafKeyPacked}, runs
 * the kernel once per unique column, and re-weights by multiplicity.  This test
 * pins that the dedup'd total equals the un-dedup'd total, for BOTH protein
 * (always dedup'd) and DNA (newly dedup'd after the #98 cheap key lowered
 * DEDUP_MIN_BLOCK_SIZE to 2).
 *
 * Note on tolerance: dedup sums `Σ mult·v` whereas no-dedup sums `Σ v` with the
 * duplicates expanded, so the two differ only by floating-point summation
 * ORDER (multiply-once vs add-repeatedly) — agreement is to ~1e-9, not bit-
 * exact.  Bit-exactness of the *grouping itself* (the thing #98 changed) is
 * pinned separately by `cache-canonical-hash.test.ts` (columnLeafKeyPacked
 * induces the same partition as the old columnDataHash key).
 *
 * WGSL is disabled so the comparison runs on the deterministic f64 WASM/TS
 * kernel (GPU f32 would reorder the reduction).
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
        const left = rec(start, mid);
        const right = rec(mid, end);
        const name = `I${counter++}`;
        internals.push(name);
        return `(${left},${right})${name}:${bl}`;
    }
    return { newick: rec(0, L) + ';', internals };
}

/** Build a History whose MSA has many duplicate columns (conservedFrac of the
 *  columns are all-`alphabet[0]`, the rest random) so dedup has something to do. */
function makeFixture(L: number, alphabet: Alphabet, cols: number, conservedFrac: number) {
    const k = alphabet.length;
    let prev = 98765;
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

async function dedupVsNoDedup(alphabet: Alphabet): Promise<{ on: number; off: number; cols: number }> {
    const h = makeFixture(8, alphabet, 200, 0.4);
    const params = makeUniformQ(alphabet);
    const nodes = Array.from(GetTreeNodes(h.tree));
    const root = nodes[nodes.length - 1];
    const msa = BuildMSA(h);
    const prefels = precomputeFelsensteinParams(params.sub, h.branchLength, h.tree, root);

    const saved = {
        dis: process.env.EVOLMOVES_DISABLE_WASM_DEDUP,
        force: process.env.EVOLMOVES_FORCE_WASM_DEDUP,
        wgsl: process.env.EVOLMOVES_DISABLE_WGSL,
    };
    process.env.EVOLMOVES_DISABLE_WGSL = '1'; // f64 determinism
    try {
        // AUTO-gated dedup (no FORCE): protein block 20 and DNA block 4 both now
        // clear DEDUP_MIN_BLOCK_SIZE=2, so this exercises the production gate.
        delete process.env.EVOLMOVES_FORCE_WASM_DEDUP;
        delete process.env.EVOLMOVES_DISABLE_WASM_DEDUP;
        const on = await felsensteinMSALogLikelihoodAsync(h, params.sub, root, msa, prefels);
        // dedup OFF
        process.env.EVOLMOVES_DISABLE_WASM_DEDUP = '1';
        const off = await felsensteinMSALogLikelihoodAsync(h, params.sub, root, msa, prefels);
        return { on, off, cols: msa.length };
    } finally {
        if (saved.dis === undefined) delete process.env.EVOLMOVES_DISABLE_WASM_DEDUP; else process.env.EVOLMOVES_DISABLE_WASM_DEDUP = saved.dis;
        if (saved.force === undefined) delete process.env.EVOLMOVES_FORCE_WASM_DEDUP; else process.env.EVOLMOVES_FORCE_WASM_DEDUP = saved.force;
        if (saved.wgsl === undefined) delete process.env.EVOLMOVES_DISABLE_WGSL; else process.env.EVOLMOVES_DISABLE_WGSL = saved.wgsl;
    }
}

describe('felsensteinMSALogLikelihoodAsync column dedup (#98)', () => {
    test('protein: auto-dedup total == no-dedup total', async () => {
        const { on, off, cols } = await dedupVsNoDedup(PROTEIN);
        expect(cols).toBeGreaterThan(1);
        expect(Number.isFinite(on)).toBe(true);
        // ~summation-order agreement (relative ~1e-12); abs ≈ a few × 1e-9 here.
        expect(Math.abs(on - off)).toBeLessThan(1e-6);
    });

    test('DNA: newly-gated auto-dedup total == no-dedup total', async () => {
        const { on, off, cols } = await dedupVsNoDedup(DNA);
        expect(cols).toBeGreaterThan(1);
        expect(Number.isFinite(on)).toBe(true);
        expect(Math.abs(on - off)).toBeLessThan(1e-6);
    });
});
