/**
 * F3 increment 5 — Mode-2 end-to-end recovery with the REAL likelihood.
 *
 * The first test that exercises the FULL Mode-2 target together: the TKF92
 * data-likelihood (reading the DERIVED branch lengths B_n = rho_n·dur_n), the
 * fixed-Ne coalescent tree prior, the UCLN clock prior, AND all the moves —
 * alignment (AlignSubtree) alongside the time-axis (node-height slide,
 * times-scaling) and rate-axis (up-down, clock-rate slide/swap) moves.
 *
 * A 4-leaf timed dataset is simulated from the prior (coalescent times × UCLN
 * rates → derived branch lengths → forward TKF92 simulation), and a Mode-2 chain
 * is started at the truth.  We then assert that the chain (a) runs all move types
 * with non-trivial acceptance, (b) is correctly NORMALISED — under the
 * deliberately short (weakly-informative) simulated sequences the posterior
 * total tree length must sit at the analytic coalescent×UCLN prior mean
 * E[Σ B_n] = E[ρ]·E[total duration] = e^{σ²/2}·2 Ne H_{N−1} (a wrong coalescent
 * or UCLN density, or a wrong move Jacobian, would miss it), and (c) genuinely
 * mixes (positive total-length variance).  Cold-start recovery on
 * strongly-informative data and full rank-SBC are the natural follow-ups.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { NodeNameMap } from '../msa';
import { History } from '../history';
import { runMCMC } from '../mcmc-runner';
import { SimulateHistory } from '../simulator';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { timeTreeMovesTerm, timeTreeRateMovesTerm } from '../timetree/moves';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { seededRNG } from '../rng';

const mk = makeBranchKey;

describe('Mode-2 end-to-end recovery (real likelihood, all moves)', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    function dnaParams(): TKF92Params {
        const mapping = createDummyAlphabetMapping(alphabet);
        const Q = new DenseRateMatrix(mapping);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 4);
        Q.setNegativeDiagonal();
        return { sub: Q, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
    }
    // 4-leaf balanced topology ((A,B)X,(C,D)Y)R: leaves 0..3, X=4,Y=5,R=6.
    const tree: Tree = new Set<BranchKey>([mk(0, 4), mk(1, 4), mk(2, 5), mk(3, 5), mk(4, 6), mk(5, 6)]);
    const root: Node = 6;
    const nodeName: NodeNameMap = {
        nodeToName: new Map([[0, 'A'], [1, 'B'], [2, 'C'], [3, 'D'], [4, 'X'], [5, 'Y'], [6, 'R']]),
        nameToNode: new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3], ['X', 4], ['Y', 5], ['R', 6]]),
    };

    function expDraw(rng: () => number, rate: number): number {
        let u = rng(); while (u <= 0) u = rng();
        return -Math.log(u) / rate;
    }
    // Box–Muller standard normal.
    function normalDraw(rng: () => number): number {
        let u = rng(); while (u <= 0) u = rng();
        return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
    }

    it('recovers the analytic coalescent×UCLN prior-mean total length while all moves mix', async () => {
        const Ne = 0.6, M = 0.0, sigma = 0.4;
        const truthRng = seededRNG(20260617);
        // Coalescent node ages: waiting times Exp(C(k,2)/Ne), k=4,3,2.
        const w1 = expDraw(truthRng, 6 / Ne), w2 = expDraw(truthRng, 3 / Ne), w3 = expDraw(truthRng, 1 / Ne);
        const tX = w1, tY = w1 + w2, tR = w1 + w2 + w3; // X youngest, R oldest (one ranked history)
        const truthTimes = new Map<Node, number>([[0, 0], [1, 0], [2, 0], [3, 0], [4, tX], [5, tY], [6, tR]]);
        const truthRates = new Map<BranchKey, number>();
        for (const bk of tree) truthRates.set(bk, Math.exp(M + sigma * normalDraw(truthRng)));
        const truthExtra = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(truthTimes)],
            ['tree.clockRates', clockRatesStateSlot(truthRates)],
            ['tree.root', rootStateSlot(root)],
        ]);
        const truthBL = deriveBranchLengths(truthExtra, tree);
        const truthTotal = [...truthBL.values()].reduce((a, b) => a + b, 0);

        // Forward-simulate the leaf sequences from the truth genealogy.
        const truth: History = SimulateHistory(truthRng, tree, truthBL, root, nodeName, dnaParams(), 120);

        // Mode-2 chain started at the truth extra-state; conditions on the leaf seqs.
        const TOTAL = 60_000, BURN = 10_000;
        let n = 0, sumTotal = 0, sumTotalSq = 0;
        const res = await runMCMC(truth, {
            seed: 20260618, numIterations: TOTAL, params: dnaParams(),
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            subtreeExpansionProb: 0.6,
            moveWeights: { alignSubtree: 3, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            resumeExtra: truthExtra,
            priorTerms: [
                constantCoalescentTermFixedNe(Ne),
                uclnClockTerm({ logMean: M, logSd: sigma }),
                timeTreeMovesTerm({ logScaleBound: 0.5 }),
                timeTreeRateMovesTerm({ logScaleBound: 0.5 }),
            ],
            onSampleState: (h: History, _extra: Map<string, StateSlot>, iter: number) => {
                if (iter < BURN) return;
                const total = [...h.branchLength.values()].reduce((a, b) => a + b, 0);
                n += 1; sumTotal += total; sumTotalSq += total * total;
            },
        } as any);

        const meanTotal = sumTotal / n, varTotal = sumTotalSq / n - meanTotal * meanTotal;
        const acc = res.acceptanceCounts;
        // Analytic prior mean of the total tree length: E[ρ]·E[Σ dur] with
        // E[ρ]=e^{σ²/2} (lognormal) and E[Σ dur]=2 Ne Σ_{i=1}^{N-1} 1/i (Kingman, N=4).
        const N = 4;
        let harmonic = 0; for (let i = 1; i < N; i++) harmonic += 1 / i;
        const priorMeanTotal = Math.exp(sigma * sigma / 2) * 2 * Ne * harmonic;
        // eslint-disable-next-line no-console
        console.log(`mode2 recovery: truthTotal=${truthTotal.toFixed(3)} priorMeanTotal=${priorMeanTotal.toFixed(3)} ` +
            `meanTotal=${meanTotal.toFixed(3)} varTotal=${varTotal.toExponential(2)} n=${n} | ` +
            `termOp acc=${acc.termOperator.accepted}/${acc.termOperator.proposed} ` +
            `alignSubtree acc=${acc.alignSubtree.accepted}/${acc.alignSubtree.proposed}`);

        // (a) all move classes ran and accepted at least sometimes (Mode-2 integration:
        //     alignment + time + rate moves compose under the real likelihood)
        expect(acc.alignSubtree.proposed).toBeGreaterThan(0);
        expect(acc.alignSubtree.accepted).toBeGreaterThan(0);
        expect(acc.termOperator.proposed).toBeGreaterThan(0);
        expect(acc.termOperator.accepted).toBeGreaterThan(0);
        // (b) correctly normalised: posterior total ≈ analytic prior mean (weak data)
        expect(Math.abs(meanTotal - priorMeanTotal) / priorMeanTotal).toBeLessThan(0.25);
        // (c) the chain genuinely explores (not frozen)
        expect(varTotal).toBeGreaterThan(0);
        expect(n).toBeGreaterThan(0);
    });
});
