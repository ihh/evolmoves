/**
 * Simulation-based calibration (SBC, Talts et al. 2018) for the TKF92
 * indel-parameter resampling moves (`ts/substmodels/indel-rates.ts`,
 * \secref{indelparam}).  The gold-standard joint check that the three moves
 * (κ / rate / r) sample the correct posterior over (λ, μ, r).
 *
 * Per replicate: draw (λ*,μ*,r*) ~ prior, simulate a history with them on a
 * FIXED tree, then run an MCMC that resamples ONLY the indel params (the term
 * operators; no alignment/topology/branch-length moves) and rank each truth
 * param among the posterior draws.  Under correct sampling the normalised ranks
 * pool to Uniform[0,1] → small χ².  A wrong Jacobian / prior would pile ranks at
 * an end → large χ².
 *
 * Replicates whose simulated leaves are near-empty (no indel signal) are
 * rejected before the chain; this conditions on a DATA event, which is SBC-valid
 * because `θ* | data ~ p(θ|data)` holds for every data value, hence within any
 * data-defined subset.  `_stat_` ⇒ excluded from the fast suite.
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { TKF92Params } from '../tkf';
import { SimulateHistory } from '../simulator';
import { History } from '../history';
import { ChainState } from '../priors';
import { parseNewick } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { resetFelsensteinCaches } from '../cache/felsenstein-cache';
import { resetColumnMemo } from '../cache/column-memo';
import { mersenneTwisterRNG } from '../rng';
import { Real } from '../mathutil';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaSub(): DenseRateMatrix {
    const M = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) M.setRate(i, j, 0.2);
    M.setNegativeDiagonal();
    return M;
}
const EMPTY: ChainState = { history: null as never, extra: new Map() };
const minLeafLen = (h: History): number =>
    Math.min(...Array.from(h.seqs.keys()).map((n) => h.seqLen.get(n) ?? 0));
const normRank = (x: Real, xs: Real[]): Real =>
    xs.length ? xs.filter((s) => s < x).length / xs.length : 0.5;

describe('_stat_ SBC: indel-parameter resampling recovers the prior posterior', () => {
    it('normalised ranks of λ, μ, r pool to uniform (χ² small)', async () => {
        const R = 40;            // replicates
        const NITER = 1600;
        const BURN = 400;        // iters (adapt tunes σ here; samples taken after)
        const THIN = 4;
        const K = 4;             // rank-histogram bins
        const CHI2_CRIT = 16.3;  // χ²_{3, 0.999} — loose vs MC noise, tight vs a real bug
        const h = 1 / 0.1;       // λ ~ Exp(mean 0.1)
        // κ ∈ [0.6, 0.9] ⇒ E[length] ∈ [1.5, 9]: informative but finite (the bare
        // U(0,1) κ prior has infinite-mean length and OOMs the simulator at κ→1).
        // SAME range in truth-draw AND chain ⇒ SBC-valid.
        const KRANGE: [number, number] = [0.6, 0.9];

        const sub = dnaSub();
        const { tree, branchLengths, nodeNames } = parseNewick(
            '((a:0.6,b:0.6)e:0.6,(c:0.6,d:0.6)f:0.6)g;',
        );
        const nameToNode = new Map<string, number>();
        const nodeToName = new Map<number, string>();
        nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
        const rootNode = nameToNode.get('g')!;
        const baseParams: TKF92Params = { sub, indel: { lambda: 0.1, mu: 0.12, r: 0.3 } };

        const ranks: Record<'lambda' | 'mu' | 'r', Real[]> = { lambda: [], mu: [], r: [] };

        for (let rep = 0; rep < R; rep++) {
            const rng = mersenneTwisterRNG(40_001 + rep);
            // Draw a truth (λ*,μ*,r*) ~ prior and simulate; reject near-empty data.
            let truth: Real[] | null = null;
            let hTrue: History | null = null;
            for (let attempt = 0; attempt < 60 && truth === null; attempt++) {
                const cand = indelRatesPrior({ lambdaPriorRate: h, kappaRange: KRANGE })
                    .sampleInitial(rng, EMPTY).get('indel.rates')!.value as Real[];
                const pTrue: TKF92Params = { sub, indel: { lambda: cand[0], mu: cand[1], r: cand[2] } };
                const sim = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, pTrue, 400);
                if (minLeafLen(sim) >= 2) { truth = cand; hTrue = sim; }
            }
            if (truth === null || hTrue === null) continue;   // no informative draw (rare)

            // Chain: resample ONLY the indel params (term ops), fixed history.
            const samples: Real[][] = [];
            const chainTerm = indelRatesPrior({
                lambdaPriorRate: h, kappaRange: KRANGE,
                init: { lambda: truth[0], mu: truth[1], r: truth[2] },
            });
            const cfg: MCMCConfig = {
                seed: 70_001 + rep, numIterations: NITER, thinning: 1, burnIn: BURN,
                params: baseParams,
                moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0 },
                subtreeExpansionProb: 0.5, bandWidth: Infinity,
                priorTerms: [chainTerm],
                recordSampledHistories: false,
                onSampleState: (_cur, extra, iter) => {
                    if (iter >= BURN && iter % THIN === 0) {
                        const v = extra.get('indel.rates')!.value as Real[];
                        samples.push([v[0], v[1], v[2]]);
                    }
                },
            } as MCMCConfig;
            await runMCMC(hTrue, cfg);

            ranks.lambda.push(normRank(truth[0], samples.map((s) => s[0])));
            ranks.mu.push(normRank(truth[1], samples.map((s) => s[1])));
            ranks.r.push(normRank(truth[2], samples.map((s) => s[2])));

            // Continuously-resampled (λ,μ,r) churn the param-keyed caches and the
            // tight await-loop starves GC → unbounded heap over R reps.  Clear the
            // module caches and force a collection at each rep boundary so peak
            // memory is one rep's footprint, not R×.  (Run with --expose-gc.)
            resetFelsensteinCaches();
            resetColumnMemo();
            (globalThis as { gc?: () => void }).gc?.();
        }

        const summary: string[] = [];
        let worst = 0;
        for (const name of ['lambda', 'mu', 'r'] as const) {
            const counts = histogramRanks(ranks[name], K);
            const chi2 = chiSquaredUniformity(counts);
            worst = Math.max(worst, chi2);
            summary.push(`${name}: n=${ranks[name].length} counts=[${counts.join(',')}] χ²=${chi2.toFixed(2)}`);
        }
        // eslint-disable-next-line no-console
        console.log('indel-SBC ranks (K=4):\n  ' + summary.join('\n  '));
        for (const name of ['lambda', 'mu', 'r'] as const) {
            expect(ranks[name].length).toBeGreaterThanOrEqual(R - 5);   // few rejected reps OK
            expect(chiSquaredUniformity(histogramRanks(ranks[name], K))).toBeLessThan(CHI2_CRIT);
        }
        expect(worst).toBeLessThan(CHI2_CRIT);
    }, 600_000);
});
