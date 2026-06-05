/**
 * Tier 2.6 — SBC, long fixture, mixed-moves variant.
 *
 * Companion to `_stat_sbc_long.test.ts`: same fixture (4-leaf tree,
 * λ=0.3/μ=0.4/r=0.5), same scalars (logLikelihood +
 * meanPairwiseIdentity), but enables `AlignSubtree`,
 * `PruneGraftAlign`, and `PruneGraft` simultaneously.  Tests that the
 * mixed-move cocktail samples from the right joint posterior, not
 * just AlignSubtree-only.
 *
 * `TreeScaling` and `BranchSliding` are not enabled here — their
 * branch-length-marginal correctness is checked via the mixed-labeled
 * DB tests, not SBC.
 *
 * Sizing matches `_stat_sbc_long.test.ts`.  Expected runtime ~45-60
 * min in the long suite (`npm run test:stat`).
 */
import {
    collectSBC, ranksByScalar, histogramRanks, chiSquaredUniformity, richScalars,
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

describe('SBC long — 4-leaf tree, mixed AS/PGA/PG, rich scalars', () => {
    it('pooled rank histograms are approximately uniform for logL and pairwise identity', async () => {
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

        const result = await collectSBC({
            R: 30,
            numIterations: 5000,
            burnIn: 1000,
            thinning: 100,
            tree,
            branchLength: branchLengths,
            nodeName: { nameToNode, nodeToName },
            rootNode,
            params,
            // Equal-weight cocktail of the three alignment/topology moves.
            moveWeights: {
                alignSubtree: 1.0,
                pruneGraftAlign: 1.0,
                pruneGraft: 1.0,
                treeScale: 0.0,
                branchSlide: 0.0,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: 20,
            logScaleBound: 0.0,
            seedBase: 20260531,
            scalars: richScalars(params),
            // PGA/PG preserve total tree branch length but vary
            // individual branches; the chain's stationary marginal
            // over `BranchLengthMap` is uniform on the simplex with
            // fixed total `Σ ℓ`.  Draw the truth from that simplex
            // so simulator and chain share a manifold; otherwise SBC
            // fails even when the kernel is correct.
            sampleBranchLengthsPerReplicate: true,
        });

        const ranksMap = ranksByScalar(result);
        expect(ranksMap.size).toBeGreaterThanOrEqual(2);

        const K = 5;
        const chi2Crit = 14.86;  // α=0.005, df=4.

        const summary: Array<{ name: string; chi2: number; counts: number[]; n: number }> = [];
        for (const [scalarName, ranks] of ranksMap) {
            const counts = histogramRanks(ranks, K);
            const chi2 = chiSquaredUniformity(counts);
            summary.push({ name: scalarName, chi2, counts, n: ranks.length });
        }

        // eslint-disable-next-line no-console
        console.log(`\nSBC long mixed summary (R=30, K=${K}, χ²_crit=${chi2Crit}, elapsed=${(result.elapsedMs/1000).toFixed(1)}s):`);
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
