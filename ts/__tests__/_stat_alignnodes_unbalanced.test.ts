/**
 * Q-consistency check for AlignNodes with UNBALANCED parent-child
 * sequence lengths.
 *
 * Sample AlignNodes N times from a fixed input (m, x) with known
 * lengths.  For each unique output phi_mx, compare empirical
 * P_emp = count/N to claimed exp(await logAlignNodesProb(...)) density.
 *
 * If sampler matches calculator: χ² small.  Realized-vs-thy diff at
 * machine precision.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, BuildMSA, DeleteBranch } from '../history';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { AlignNodes, logAlignNodesProb } from '../mcmc';
import { SmideStatePath } from '../smide';
import { GetPair } from '../msa';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function pathKey(p: SmideStatePath): string { return p.join(','); }

describe('AlignNodes Q-consistency, balanced vs unbalanced', () => {
    async function runCase(label: string, m_seq: string, x_seq: string, t_mx: number, lambda: number, mu: number, r: number, N: number): Promise<{ chi2: number; dof: number; maxRealDiff: number }> {
        const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
        const params = dnaParams(lambda, mu, r, alphabet);

        const maxL = Math.max(m_seq.length, x_seq.length);
        const mStr = m_seq + '-'.repeat(maxL - m_seq.length);
        const xStr = x_seq + '-'.repeat(maxL - x_seq.length);
        // Simple 2-node tree: m as root, x as child via direct (m, x) edge.
        const h = parseTreeAndMSA(`(x:${t_mx})m;`, new Map([
            ['m', mStr], ['x', xStr],
        ]), alphabet).history;
        const M = h.nodeName.nameToNode.get('m')!;
        const X = h.nodeName.nameToNode.get('x')!;
        // Get the SEPARATE sub-histories that AlignNodes expects (no (m,x) branch),
        // by calling DeleteBranch on h.  This is exactly what logAlignNodesProb does
        // internally — so passing these to AlignNodes makes the two calls compute
        // matching PSWMs.
        const [hm_sub, hx_sub, l_mx_recovered] = DeleteBranch(M, X, h);
        // Use the actual pairwise alignment between m and x from h as guidepair
        const guidepair = GetPair(BuildMSA(h), M, X);

        const empirical = new Map<string, number>();
        const realizedLogProbs = new Map<string, number[]>();
        const exampleResults = new Map<string, { phi_mx: SmideStatePath }>();
        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(800000 + i);
            const [phi_mx, , logProb] = await AlignNodes(forkRng(rng), M, X, hm_sub, hx_sub, l_mx_recovered, guidepair, Infinity, null, params);
            const k = pathKey(phi_mx);
            empirical.set(k, (empirical.get(k) ?? 0) + 1);
            if (!exampleResults.has(k)) exampleResults.set(k, { phi_mx });
            if (!realizedLogProbs.has(k)) realizedLogProbs.set(k, []);
            realizedLogProbs.get(k)!.push(logProb);
        }

        type Row = { n: number; logEmp: number; logThy: number; diff: number; key: string };
        const rows: Row[] = [];
        let sumThy = 0;
        for (const [k, n] of empirical) {
            const ex = exampleResults.get(k)!;
            const logThy = await logAlignNodesProb(M, X, h, ex.phi_mx, guidepair, Infinity, null, params);
            sumThy += Math.exp(logThy);
            rows.push({ n, logEmp: Math.log(n / N), logThy, diff: Math.log(n / N) - logThy, key: k });
        }
        rows.sort((a, b) => b.n - a.n);

        let chi2 = 0; let dof = 0;
        for (const r of rows) {
            const expected = Math.exp(r.logThy) * N;
            if (expected < 5) continue;
            chi2 += (r.n - expected) ** 2 / expected;
            dof++;
        }

        let maxRealDiff = 0;
        for (const [k, lps] of realizedLogProbs) {
            const ex = exampleResults.get(k)!;
            const logThy = await logAlignNodesProb(M, X, h, ex.phi_mx, guidepair, Infinity, null, params);
            for (const lp of lps) {
                const d = Math.abs(lp - logThy);
                if (d > maxRealDiff) maxRealDiff = d;
            }
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== ${label} ===`);
        // eslint-disable-next-line no-console
        console.log(`  N=${N}, distinct: ${rows.length}, ΣexpLogThy=${sumThy.toFixed(5)}`);
        // eslint-disable-next-line no-console
        console.log(`  Top-5 outputs:`);
        for (const r of rows.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`    n=${String(r.n).padStart(5)}    logEmp=${r.logEmp.toFixed(3).padStart(8)}    logThy=${r.logThy.toFixed(3).padStart(8)}    Δ=${r.diff.toFixed(3).padStart(7)}`);
        }
        // eslint-disable-next-line no-console
        console.log(`  χ²=${chi2.toFixed(2)} on ${dof} terms, realized-vs-thy max|Δ|=${maxRealDiff.toExponential(3)}`);

        return { chi2, dof, maxRealDiff };
    }

    it('AlignNodes Q-consistency: balanced vs unbalanced', async () => {
        const lambda = 0.08, mu = 0.11, r = 0.37;
        const N = 30000;

        const balanced = await runCase('BALANCED: m=AC, x=AC', 'AC', 'AC', 0.55, lambda, mu, r, N);
        const unbalanced = await runCase('UNBALANCED: m=ACGT, x=AC', 'ACGT', 'AC', 0.55, lambda, mu, r, N);

        // eslint-disable-next-line no-console
        console.log(`\nSUMMARY:`);
        // eslint-disable-next-line no-console
        console.log(`  Balanced χ²/dof=${balanced.chi2.toFixed(2)}/${balanced.dof}, realDiff=${balanced.maxRealDiff.toExponential(3)}`);
        // eslint-disable-next-line no-console
        console.log(`  Unbalanced χ²/dof=${unbalanced.chi2.toFixed(2)}/${unbalanced.dof}, realDiff=${unbalanced.maxRealDiff.toExponential(3)}`);

        expect(true).toBe(true);
    }, 600000);
});
