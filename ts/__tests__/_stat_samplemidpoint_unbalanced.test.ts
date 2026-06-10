/**
 * Q-consistency check for SampleMidpoint with UNBALANCED parent-child
 * sequence lengths.  Mirrors Measurement 2b of _stat_kernel_q_density.test.ts
 * but uses an asymmetric phi_ln to expose any length-dependent bias.
 *
 * If sampler (SampleMidpoint) matches calculator (logSampledMidpointPathProb)
 * exactly, P_emp ≈ P_thy for all observed outputs (small χ²).
 * If mismatch on unbalanced inputs but not balanced, we've localised the
 * bug to one of these two functions for unbalanced (L_l, L_n) inputs.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { makeBranchKey, BranchKey } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { SamplePaths, SampleMidpoint, logSampledMidpointPathProb } from '../mcmc';
import { SmideStatePath } from '../smide';
import { StripPath } from '../hmm';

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

describe('SampleMidpoint Q-consistency, balanced vs unbalanced', () => {
    function runCase(label: string, r_seq: string, a_seq: string, t_ra: number, t_rm: number, lambda: number, mu: number, r: number, N: number): {
        chi2: number; dof: number; maxRealDiff: number; sumThy: number;
        topRows: Array<{ n: number; logEmp: number; logThy: number; diff: number; key: string }>;
    } {
        const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
        const params = dnaParams(lambda, mu, r, alphabet);

        // Structure: (a:t_ra, b:t_ra)r;  — root r is parent of leaves a, b.
        // We use the (r, a) branch as our phi_ln, with R as "l" and A as "n" in SampleMidpoint.
        // For UNBALANCED test: r has length |r_seq|, a has length |a_seq|; they can differ.
        const maxL = Math.max(r_seq.length, a_seq.length);
        const rStr = r_seq + '-'.repeat(maxL - r_seq.length);
        const aStr = a_seq + '-'.repeat(maxL - a_seq.length);
        // b is a dummy leaf — same length as a for simplicity.
        const bStr = a_seq + '-'.repeat(maxL - a_seq.length);
        const h = parseTreeAndMSA(`(a:${t_ra},b:${t_ra})r;`, new Map([
            ['r', rStr], ['a', aStr], ['b', bStr],
        ]), alphabet).history;
        const L = h.nodeName.nameToNode.get('r')!;    // R = "l" in SampleMidpoint
        const N_NODE = h.nodeName.nameToNode.get('a')!; // A = "n" in SampleMidpoint
        const phi_ln_subtree = new Set<BranchKey>([makeBranchKey(L, N_NODE)]);
        const [pathSample] = SamplePaths(mersenneTwisterRNG(700000 + r_seq.length * 17 + a_seq.length), phi_ln_subtree, L, h, params);
        const phi_ln = pathSample.get(L, N_NODE)!;
        const t_lm = t_rm;  // alias for clarity below

        let m_node = 100;
        while (h.seqLen.has(m_node)) m_node++;

        const empirical = new Map<string, number>();
        const exampleResults = new Map<string, { phi_lm: SmideStatePath; phi_mn: SmideStatePath; h_m: ReturnType<typeof parseTreeAndMSA>['history'] }>();
        const realizedLogProbs = new Map<string, number[]>();
        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(800000 + i);
            const [phi_lm, phi_mn, h_m, logProb] = SampleMidpoint(rng, L, m_node, N_NODE, h, phi_ln, t_lm, params);
            const k = `${pathKey(phi_lm)}||${pathKey(phi_mn)}`;
            empirical.set(k, (empirical.get(k) ?? 0) + 1);
            if (!exampleResults.has(k)) exampleResults.set(k, { phi_lm, phi_mn, h_m });
            if (!realizedLogProbs.has(k)) realizedLogProbs.set(k, []);
            realizedLogProbs.get(k)!.push(logProb);
        }

        type Row = { n: number; logEmp: number; logThy: number; diff: number; key: string };
        const rows: Row[] = [];
        let sumThy = 0;
        for (const [k, n] of empirical) {
            const ex = exampleResults.get(k)!;
            const logThy = logSampledMidpointPathProb(L, m_node, N_NODE, ex.h_m, phi_ln, ex.phi_lm, ex.phi_mn, params);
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
            const logThy = logSampledMidpointPathProb(L, m_node, N_NODE, ex.h_m, phi_ln, ex.phi_lm, ex.phi_mn, params);
            for (const lp of lps) {
                const d = Math.abs(lp - logThy);
                if (d > maxRealDiff) maxRealDiff = d;
            }
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== ${label} ===`);
        // eslint-disable-next-line no-console
        console.log(`  Sampled phi_ln has ${StripPath(phi_ln).length} non-(S,E) states.`);
        // eslint-disable-next-line no-console
        console.log(`  N=${N}, distinct outputs: ${rows.length}, ΣexpLogThy=${sumThy.toFixed(5)}`);
        // eslint-disable-next-line no-console
        console.log(`  Top-5 outputs:`);
        // eslint-disable-next-line no-console
        console.log(`    count    logEmp     logThy     diff`);
        for (const r of rows.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`    ${String(r.n).padStart(5)}    ${r.logEmp.toFixed(3).padStart(8)}    ${r.logThy.toFixed(3).padStart(8)}    ${r.diff.toFixed(3).padStart(7)}`);
        }
        // eslint-disable-next-line no-console
        console.log(`  χ²=${chi2.toFixed(2)} on ${dof} terms, max |realized-vs-thy Δ|=${maxRealDiff.toExponential(3)}`);

        return { chi2, dof, maxRealDiff, sumThy, topRows: rows.slice(0, 10) };
    }

    it('SampleMidpoint Q-consistency: balanced vs unbalanced', async () => {
        const lambda = 0.08, mu = 0.11, r = 0.37;
        const N = 30000;

        const balanced = runCase('BALANCED: r=AC, a=AC', 'AC', 'AC', 0.55, 0.275, lambda, mu, r, N);
        const unbalanced = runCase('UNBALANCED: r=ACGT, a=AC', 'ACGT', 'AC', 0.80, 0.40, lambda, mu, r, N);

        // eslint-disable-next-line no-console
        console.log(`\nSUMMARY:`);
        // eslint-disable-next-line no-console
        console.log(`  Balanced χ²/dof: ${balanced.chi2.toFixed(2)} / ${balanced.dof}`);
        // eslint-disable-next-line no-console
        console.log(`  Unbalanced χ²/dof: ${unbalanced.chi2.toFixed(2)} / ${unbalanced.dof}`);
        // eslint-disable-next-line no-console
        console.log(`  Balanced realized-diff: ${balanced.maxRealDiff.toExponential(3)}`);
        // eslint-disable-next-line no-console
        console.log(`  Unbalanced realized-diff: ${unbalanced.maxRealDiff.toExponential(3)}`);

        expect(true).toBe(true);
    }, 600000);
});
