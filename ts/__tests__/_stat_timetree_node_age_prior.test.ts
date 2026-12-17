/**
 * F3 increment 3 — rigorous DB check for the Mode-2 time-axis moves
 * (\secref{nodeheightslide}, \secref{timescalingmoves}).
 *
 * Per the LaTeX implementation note (\secref{timetreehyper}): the scaling
 * Jacobian exponent is pinned by a prior-only (target ≡ 1, betaPower=0) chain
 * whose stationary distribution must be the tree prior.  Here the tree prior is
 * a fixed-Ne Kingman coalescent on a 3-leaf timed tree, whose internal node ages
 * have a known law: with N=3 contemporaneous tips and effective size Ne, the
 * first-coalescence age t_P ~ Exp(C(3,2)/Ne)=Exp(3/Ne) and the second-minus-first
 * gap (t_R − t_P) ~ Exp(C(2,2)/Ne)=Exp(1/Ne), independent.  A wrong times-scaling
 * exponent (e.g. the BEAST "−2") would bias these means by tens of percent.
 *
 * Node ages are read straight off the derived branch lengths (clock rate ≡ 1, so
 * B(A,P)=t_P and B(C,R)=t_R) via the runner's onIterStart hook — no per-sample
 * history storage.
 */
import { makeBranchKey, Node } from '../tree';
import { History } from '../history';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { timeTreeMovesTerm } from '../timetree/moves';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

const mk = makeBranchKey;

describe('Mode-2 node-age prior recovery (fixed-Ne coalescent, betaPower=0)', () => {
    const alphabet: Alphabet = ['0', '1'];
    function dnaParams(): TKF92Params {
        const mapping = createDummyAlphabetMapping(alphabet);
        const Q = new DenseRateMatrix(mapping);
        Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
        return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
    }
    // Named internal nodes P (=parent(A,B)) and R (=root) so we can pull node ids.
    const h0: History = parseTreeAndMSA(
        '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
        new Map([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']] as any),
        alphabet,
    ).history;
    const id = (name: string): Node => h0.nodeName.nameToNode.get(name)!;
    const A = id('A'), C = id('C'), P = id('P'), R = id('R');
    const bkAP = mk(A, P), bkCR = mk(C, R);

    it('stationary internal ages match Exp(3/Ne) and Exp(1/Ne) [pins the s^(N-1) Jacobian]', async () => {
        const Ne = 1.0;
        const slots = new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(new Map<Node, number>(
                [...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]),
            ))],
            ['tree.clockRates', clockRatesStateSlot(new Map([...h0.tree].map(bk => [bk, 1.0])))],
            ['tree.root', rootStateSlot(R)],
        ]);

        const TOTAL = 400_000;
        const BURN = 40_000;
        let n = 0, sumP = 0, sumGap = 0, sumPsq = 0, sumGapSq = 0;
        const res = await runMCMC(h0, {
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
            priorTerms: [electricMonkIndelTarget(), constantCoalescentTermFixedNe(Ne), timeTreeMovesTerm({ logScaleBound: 0.7 })],
            onIterStart: (iter: number, _mt: unknown, current: History) => {
                if (iter < BURN) return;
                const tP = current.branchLength.get(bkAP)!;   // = t_P  (rate 1)
                const tR = current.branchLength.get(bkCR)!;   // = t_R
                const gap = tR - tP;
                n += 1; sumP += tP; sumGap += gap; sumPsq += tP * tP; sumGapSq += gap * gap;
            },
        } as any);
        expect(res).toBeDefined();
        expect(n).toBeGreaterThan(0);

        const meanP = sumP / n, meanGap = sumGap / n;
        const varP = sumPsq / n - meanP * meanP, varGap = sumGapSq / n - meanGap * meanGap;
        // Exp(3/Ne): mean Ne/3 = 0.3333, var (Ne/3)^2 = 0.1111.
        // Exp(1/Ne): mean Ne   = 1.0,    var Ne^2     = 1.0.
        // eslint-disable-next-line no-console
        console.log(`node-age prior recovery: meanP=${meanP.toFixed(4)} (exp 0.3333) varP=${varP.toFixed(4)} (exp 0.1111) ` +
            `meanGap=${meanGap.toFixed(4)} (exp 1.0) varGap=${varGap.toFixed(4)} (exp 1.0) n=${n}`);
        expect(meanP).toBeCloseTo(Ne / 3, 1);          // |.-0.3333| < 0.05
        expect(meanGap).toBeCloseTo(Ne, 1);            // |.-1.0| < 0.05
        // Variances looser (heavier MC noise on second moments).
        expect(varP).toBeGreaterThan(0.07); expect(varP).toBeLessThan(0.16);
        expect(varGap).toBeGreaterThan(0.7); expect(varGap).toBeLessThan(1.35);
    });
});
