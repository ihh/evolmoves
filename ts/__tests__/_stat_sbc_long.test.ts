/**
 * Tier 2.6 — Simulation-based calibration (SBC), long fixture variant.
 *
 * Companion to `_stat_sbc.test.ts`: same SBC machinery (Talts et al.
 * 2018 ranks → uniformity chi-squared), but on a larger fixture
 * where the prior produces alignments long enough for ratio-based
 * scalars (here, mean pairwise identity across leaf pairs) to be
 * informative.
 *
 * Fixture choice rationale:
 *   - Branches at ~1.0 expected substitutions/site (vs. 0.1-0.3 in
 *     the small fixture); at TKF92(λ=0.3, μ=0.4, r=0.5) this gives
 *     ~0.3-0.5 indels per branch ⇒ alignments averaging 8-20
 *     columns with non-trivial gap structure.
 *   - 4-leaf tree (same topology as the small fixture).
 *
 * Sizing:
 *   - R = 30 replicates
 *   - 5000 MCMC iterations / replicate, burn-in 1000, thinning 100 →
 *     ~40 thinned posterior samples per chain.
 *   - K = 5 histogram bins, df = 4, expected count per bin = 6.
 *   - α = 0.005 cutoff χ²_crit ≈ 14.86 (Bonferroni-safe for 2
 *     scalars).
 *   - Both `logLikelihood` and `meanPairwiseIdentity` from
 *     `richScalars()` are tested.
 *
 * Only `AlignSubtree` is enabled (topology + branch lengths fixed).
 *
 * Expected runtime: ~45-60 min.  This is a heavyweight stat test;
 * keep it in the long suite (`npm run test:stat`).
 *
 * STATUS: SKIPPED.  This fixture surfaced a separate AlignSubtree
 * traceback bug ("No valid traceback path found" thrown from
 * `SmideForwardMatrix.traceback` via `AlignNodes` →
 * `SplitAndAlign` → `AlignSubtreeRewindSplits`) that crashes the
 * chain mid-run before SBC ranks can complete.  Re-enable once
 * that traceback dead-end is investigated and fixed; it is not a
 * simulator-side issue (the simulator now produces valid
 * histories per the recent enum-mismatch fix in
 * `ts/simulator.ts`).
 */
import {
    runSBC, ranksByScalar, histogramRanks, chiSquaredUniformity, richScalars,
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

describe.skip('SBC long — 4-leaf tree, AlignSubtree-only, rich scalars', () => {
    it('pooled rank histograms are approximately uniform for logL and pairwise identity', () => {
        const params = dnaParams(0.3, 0.4, 0.5);
        const { tree, branchLengths, nodeNames } = parseNewick(
            '((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g;',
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
            numIterations: 5000,
            burnIn: 1000,
            thinning: 100,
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
            bandWidth: 20,
            logScaleBound: 0.0,
            seedBase: 20260530,
            scalars: richScalars(params),
        });

        const ranksMap = ranksByScalar(result);
        expect(ranksMap.size).toBeGreaterThanOrEqual(2);

        const K = 5;
        // df = K-1 = 4; α = 0.005 → χ²_crit ≈ 14.86.  Bonferroni for
        // 2 scalars is α/2 = 0.0025 → χ²_crit ≈ 16.42 — use the
        // looser cutoff and rely on the per-scalar print to flag
        // marginal failures.
        const chi2Crit = 14.86;

        const summary: Array<{ name: string; chi2: number; counts: number[]; n: number }> = [];
        for (const [scalarName, ranks] of ranksMap) {
            const counts = histogramRanks(ranks, K);
            const chi2 = chiSquaredUniformity(counts);
            summary.push({ name: scalarName, chi2, counts, n: ranks.length });
        }

        // eslint-disable-next-line no-console
        console.log(`\nSBC long summary (R=30, K=${K}, χ²_crit=${chi2Crit}, elapsed=${(result.elapsedMs/1000).toFixed(1)}s):`);
        for (const s of summary) {
            const verdict = s.chi2 < chi2Crit ? 'PASS' : 'FAIL';
            // eslint-disable-next-line no-console
            console.log(`  ${verdict} scalar="${s.name}" chi2=${s.chi2.toFixed(2)} bins=${JSON.stringify(s.counts)} (n=${s.n})`);
        }

        for (const s of summary) {
            expect(s.chi2).toBeLessThan(chi2Crit);
        }
    }, 4800000);  // 80-min Jest timeout (we expect ~45-60 min).
});
