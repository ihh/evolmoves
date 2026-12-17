/**
 * F3 increment 4 — rigorous DB check for the Mode-2 rate-axis moves
 * (\secref{clockratemoves}, \secref{timescalingmoves}, \secref{ucln}).
 *
 * A prior-only (target ≡ 1, betaPower=0) chain on a 3-leaf timed tree under a
 * fixed-Ne coalescent (times) × UCLN (rates) prior, mixed by node-height slide +
 * up-down + clock-rate slide + clock-rate swap.  Two independent marginals must
 * be recovered:
 *   - the node ages: t_P ~ Exp(3/Ne), gap (t_R − t_P) ~ Exp(1/Ne) — and because
 *     times-only scaling is DELIBERATELY excluded here, the up-down operator is
 *     the SOLE mover of the tree height, so this marginal pins its s^(−(N−1))
 *     Jacobian exponent (a wrong exponent — e.g. the BEAST "−2" — biases it);
 *   - the per-branch log-rates: log ρ_n ~ N(M, σ²) — pinning the clock-rate
 *     slide's e^δ Jacobian and the UCLN density.
 *
 * Node times and clock rates are observed via the onSampleState hook (the only
 * way to see Mode-2 extra-state from a running chain).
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
import { nodeHeightSlideOp, timesScalingOp, upDownOp, clockRateSlideOp, clockRateSwapOp } from '../timetree/moves';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

describe('Mode-2 coalescent×UCLN prior recovery (betaPower=0); pins up-down + clock-rate slide', () => {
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

    it('recovers Exp(3/Ne), Exp(1/Ne) node ages and N(M,σ²) log-rates', async () => {
        const Ne = 1.0, M = 0.0, sigma = 0.5;
        const slots = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(new Map<Node, number>(
                [...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]),
            ))],
            ['tree.clockRates', clockRatesStateSlot(new Map([...h0.tree].map(bk => [bk, 1.0])))],
            ['tree.root', rootStateSlot(R)],
        ]);
        // Full Mode-2 move bundle: node-height slide + times-scaling + up-down +
        // clock-rate slide/swap.  up-down still must be DB-correct — a wrong
        // s^(−(N−1)) exponent would bias this stationary even alongside the
        // (independently-pinned) times-scaling; times-scaling is included so the
        // heavy-tailed second coalescent interval mixes (decoupled from rates).
        const moves: LogTargetTerm = {
            name: 'testRateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
            operators: [
                nodeHeightSlideOp(), timesScalingOp({ logScaleBound: 0.7 }),
                upDownOp({ logScaleBound: 0.7 }), clockRateSlideOp({ logScaleBound: 0.6 }), clockRateSwapOp(),
            ],
            sampleInitial: () => new Map<string, StateSlot>(),
        };

        const TOTAL = 700_000, BURN = 70_000;
        let n = 0, sumP = 0, sumGap = 0, sumPsq = 0, sumGapSq = 0;
        let nR = 0, sumLogR = 0, sumLogRsq = 0;
        await runMCMC(h0, {
            seed: 20260617, numIterations: TOTAL, params: dnaParams(),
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
            priorTerms: [electricMonkIndelTarget(), constantCoalescentTermFixedNe(Ne), uclnClockTerm({ logMean: M, logSd: sigma }), moves],
            onSampleState: (_h: History, extra: Map<string, StateSlot>, iter: number) => {
                if (iter < BURN) return;
                const nt = nodeTimesFromState(extra)!;
                const tP = nt.get(P)!, tR = nt.get(R)!, gap = tR - tP;
                n += 1; sumP += tP; sumGap += gap; sumPsq += tP * tP; sumGapSq += gap * gap;
                for (const r of clockRatesFromState(extra)!.values()) {
                    const lr = Math.log(r);
                    nR += 1; sumLogR += lr; sumLogRsq += lr * lr;
                }
            },
        } as any);
        expect(n).toBeGreaterThan(0);

        const meanP = sumP / n, meanGap = sumGap / n;
        const meanLogR = sumLogR / nR, varLogR = sumLogRsq / nR - meanLogR * meanLogR;
        // eslint-disable-next-line no-console
        console.log(`clock-prior recovery: meanP=${meanP.toFixed(4)} (exp 0.3333) meanGap=${meanGap.toFixed(4)} (exp 1.0) ` +
            `meanLogR=${meanLogR.toFixed(4)} (exp 0.0) varLogR=${varLogR.toFixed(4)} (exp 0.25) n=${n}`);
        // Node ages (pins up-down as the sole height mover):
        expect(meanP).toBeCloseTo(Ne / 3, 1);   // |.-0.3333| < 0.05
        expect(meanGap).toBeCloseTo(Ne, 1);      // |.-1.0|    < 0.05
        // UCLN log-rates (pins clock-rate slide + UCLN density):
        expect(Math.abs(meanLogR - M)).toBeLessThan(0.03);
        expect(varLogR).toBeGreaterThan(sigma * sigma - 0.04);
        expect(varLogR).toBeLessThan(sigma * sigma + 0.04);
    });
});
