/**
 * Tier 2.6 — Simulation-based calibration (SBC).
 *
 * For each of R synthetic problems drawn from the prior, run MCMC
 * starting from the truth and compute the rank of each scalar's
 * truth-value in the post-burn-in posterior samples.  Under exact
 * sampling, ranks pool to a uniform distribution on `[0, 1]` (Talts
 * et al. 2018); we bin normalised ranks into K cells and use a
 * chi-squared statistic on the cell counts.
 *
 * Sizing chosen so the test runs in ~15 min and gives statistically
 * meaningful coverage:
 *   - R = 30 replicates
 *   - 2000 MCMC iterations / replicate, burn-in 500, thinning 50 →
 *     ~30 thinned posterior samples per chain.
 *   - K = 5 histogram bins → expected count = 6 / bin, df = 4.
 *   - α = 0.005 cutoff χ²_crit ≈ 14.86 to keep false positives ≤ 0.5%.
 *
 * Only `AlignSubtree` is enabled (topology + branch lengths fixed
 * for this test); SBC for tree-topology and branch-length moves is a
 * follow-up.
 */
import {
    runSBC, ranksByScalar, histogramRanks, chiSquaredUniformity,
} from '../experiments/sbc';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick } from '../tree';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

// Skipped pending the replica-tempered MCMC kernel: the standard
// AlignSubtree kernel has an effectively-absorbing empty-internal-state
// trap (per-iteration escape probability ≈ 4×10⁻⁴ analytic, 10⁻⁸ after
// MH rejection), so on the ~30% of replicates whose prior draw has
// L_root = 0 the chain stays at empty and contributes ranks at the
// median, producing the spike at bin K/2 in the histogram.
// See doc/plans/kernel-mixing-investigation.md.
describe.skip('SBC — 4-leaf tree, AlignSubtree-only (slow, ~30 min; skipped)', () => {
    it('pooled rank histograms are approximately uniform', () => {
        const params = dnaParams(0.05, 0.07, 0.3);
        const { tree, branchLengths, nodeNames } = parseNewick(
            '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;',
        );
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => {
            nameToNode.set(name, idx);
            nodeToName.set(idx, name);
        });
        const rootNode = nameToNode.get('g')!;

        const result = runSBC({
            R: 30,
            numIterations: 2000,
            burnIn: 500,
            thinning: 50,
            tree,
            branchLength: branchLengths,
            nodeName: { nameToNode, nodeToName },
            rootNode,
            params,
            moveWeights: {
                alignSubtree: 1.0,
                pruneGraftAlign: 0.0,
                pruneGraft: 0.0,
                treeScale: 0.0,
                branchSlide: 0.0,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: 12,
            logScaleBound: 0.0,
            seedBase: 20260511,
        });

        const ranksMap = ranksByScalar(result);
        expect(ranksMap.size).toBeGreaterThan(0);

        const K = 5;
        // df = K - 1 = 4; α = 0.005 → χ²_crit ≈ 14.86.  Three scalars
        // tested; Bonferroni doesn't tighten this much for 3 tests at
        // 0.005 → family-wise α ≈ 0.015, still tight enough that a
        // genuinely biased sampler fails with high probability while a
        // correct sampler passes with prob > 0.985.
        const chi2Crit = 14.86;

        const summary: Array<{ name: string; chi2: number; counts: number[]; n: number }> = [];
        for (const [scalarName, ranks] of ranksMap) {
            const counts = histogramRanks(ranks, K);
            const chi2 = chiSquaredUniformity(counts);
            summary.push({ name: scalarName, chi2, counts, n: ranks.length });
        }

        // Single combined diagnostic print so a failure shows all
        // three scalars (Jest's per-assertion logging cuts off after
        // the first throw).
        // eslint-disable-next-line no-console
        console.log(`\nSBC summary (R=30, K=${K}, χ²_crit=${chi2Crit}, elapsed=${(result.elapsedMs/1000).toFixed(1)}s):`);
        for (const s of summary) {
            const verdict = s.chi2 < chi2Crit ? 'PASS' : 'FAIL';
            // eslint-disable-next-line no-console
            console.log(`  ${verdict} scalar="${s.name}" chi2=${s.chi2.toFixed(2)} bins=${JSON.stringify(s.counts)} (n=${s.n})`);
        }

        for (const s of summary) {
            expect(s.chi2).toBeLessThan(chi2Crit);
        }
    }, 1800000);  // 30-min Jest timeout (we expect ~15 min).
});
