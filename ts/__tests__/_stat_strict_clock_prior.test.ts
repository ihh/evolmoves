/**
 * F3 STRICT clock (\secref{strictclock}) — stationary DB gate on the shared rate.
 *
 * A prior-only (target ≡ 1, betaPower=0) chain on a 3-leaf timed tree under a
 * fixed-Ne coalescent (node ages) × strict-clock (ONE shared rate ρ) prior, mixed
 * by node-height slide + times-scaling + the STRICT up-down.  Two independent
 * marginals must be recovered:
 *   - the node ages: t_P ~ Exp(3/Ne), gap (t_R − t_P) ~ Exp(1/Ne);
 *   - the single shared log-rate: log ρ ~ N(M, σ²).
 *
 * The strict up-down is the SOLE mover of ρ (per-branch slide/swap are dropped
 * under strict), so this pins its κ↓=1 Jacobian exponent `s^(N−2)`.  With the
 * UCLN κ↓=2N−2 exponent the shared-rate marginal is biased by ~0.75 nat (mean
 * only — the variance is unaffected), which this test catches.  This mirrors
 * `_stat_timetree_clock_prior` (UCLN) with the strict-clock substitution.
 *
 * It ALSO asserts the all-rates-equal invariant holds at EVERY recorded state
 * (no move ever desynchronises the shared rate).
 */
import { Node } from '../tree';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { LogTargetTerm, StateSlot } from '../priors';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    nodeTimesFromState, clockRatesFromState,
} from '../tree-state';
import { nodeHeightSlideOp, timesScalingOp, upDownOp } from '../timetree/moves';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { strictClockTerm } from '../timetree/clocks';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

describe('Mode-2 coalescent×STRICT-clock prior recovery (betaPower=0); pins the strict up-down κ↓=1 Jacobian', () => {
    const alphabet: Alphabet = ['0', '1'];
    function dnaParams(): TKF92Params {
        const mapping = createDummyAlphabetMapping(alphabet);
        const Q = new DenseRateMatrix(mapping);
        Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
        return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
    }
    const h0: History = parseTreeAndMSA(
        '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
        new Map([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']] as any),
        alphabet,
    ).history;
    const id = (name: string): Node => h0.nodeName.nameToNode.get(name)!;
    const P = id('P'), R = id('R');

    it('recovers Exp(3/Ne), Exp(1/Ne) node ages and N(M,σ²) SHARED log-rate; rates stay equal', async () => {
        const Ne = 1.0, M = 0.2, sigma = 0.5;
        const shared = Math.exp(M); // start all rates EQUAL (the strict invariant)
        const slots = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(new Map<Node, number>(
                [...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]),
            ))],
            ['tree.clockRates', clockRatesStateSlot(new Map([...h0.tree].map(bk => [bk, shared])))],
            ['tree.root', rootStateSlot(R)],
        ]);
        // Strict-clock move bundle: node-height slide + times-scaling + STRICT up-down.
        // NO clock-rate slide/swap (they would break the all-rates-equal invariant).
        const moves: LogTargetTerm = {
            name: 'testStrictRateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
            operators: [
                nodeHeightSlideOp(), timesScalingOp({ logScaleBound: 0.7 }),
                upDownOp({ logScaleBound: 0.7, strict: true }),
            ],
            sampleInitial: () => new Map<string, StateSlot>(),
        };

        const TOTAL = 700_000, BURN = 70_000;
        let n = 0, sumP = 0, sumGap = 0;
        let sumLogR = 0, sumLogRsq = 0;
        let maxRateSpread = 0;
        await runMCMC(h0, {
            seed: 20260703, numIterations: TOTAL, params: dnaParams(),
            betaPower: 0,
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            resumeExtra: slots,
            // ⛔⛔ `electricMonkIndelTarget()` is REQUIRED alongside `betaPower: 0` since
            //    2026-12-16: β is the SUBSTITUTION temperature now, so it zeroes logSub and leaves
            //    logIndel LIVE.  ⚠ EMPTY SEQUENCES DO NOT remove it either — TKF92 still scores the
            //    empty→empty alignment per branch, and that score depends on the BRANCH LENGTH,
            //    i.e. on the very ages/rates this cell recovers.  Turning a model off is not a
            //    tempering question; this is the honest switch (a constant-zero indel factor).
            priorTerms: [electricMonkIndelTarget(), constantCoalescentTermFixedNe(Ne), strictClockTerm({ logMean: M, logSd: sigma }), moves],
            onSampleState: (_h: History, extra: Map<string, StateSlot>, iter: number) => {
                if (iter < BURN) return;
                const nt = nodeTimesFromState(extra)!;
                const tP = nt.get(P)!, tR = nt.get(R)!, gap = tR - tP;
                n += 1; sumP += tP; sumGap += gap;
                const rates = [...clockRatesFromState(extra)!.values()];
                maxRateSpread = Math.max(maxRateSpread, Math.max(...rates) - Math.min(...rates));
                const lr = Math.log(rates[0]); // all equal ⇒ any entry is ρ
                sumLogR += lr; sumLogRsq += lr * lr;
            },
        } as any);
        expect(n).toBeGreaterThan(0);

        const meanP = sumP / n, meanGap = sumGap / n;
        const meanLogR = sumLogR / n, varLogR = sumLogRsq / n - meanLogR * meanLogR;
        // eslint-disable-next-line no-console
        console.log(`strict-clock recovery: meanP=${meanP.toFixed(4)} (exp 0.3333) meanGap=${meanGap.toFixed(4)} (exp 1.0) ` +
            `meanLogR=${meanLogR.toFixed(4)} (exp ${M}) varLogR=${varLogR.toFixed(4)} (exp ${(sigma * sigma).toFixed(4)}) ` +
            `maxRateSpread=${maxRateSpread.toExponential(2)} n=${n}`);
        // The all-rates-equal invariant held at every recorded state (bit-identical copies).
        expect(maxRateSpread).toBe(0);
        // Node ages (times-scaling + strict up-down as the height movers):
        expect(meanP).toBeCloseTo(Ne / 3, 1);   // |.-0.3333| < 0.05
        expect(meanGap).toBeCloseTo(Ne, 1);      // |.-1.0|    < 0.05
        // The SHARED log-rate marginal — pins κ↓=1 (the UCLN κ↓=2N−2 biases the mean ~0.75):
        expect(Math.abs(meanLogR - M)).toBeLessThan(0.03);
        expect(varLogR).toBeGreaterThan(sigma * sigma - 0.04);
        expect(varLogR).toBeLessThan(sigma * sigma + 0.04);
    });
});
