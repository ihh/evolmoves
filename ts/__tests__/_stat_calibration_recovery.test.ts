/**
 * F3.3 calibration-density RECOVERY (`\secref{nodecalibration}`; Heled-Drummond correction,
 * corrected density `\secref{calibratedtreeprior}` in `doc/tex/phylodynamics.tex`).
 *
 * The calibration has NO sampled hyperparameter, so this is a node-age-recovery harness (NOT the
 * param-SBC harness): a prior-only (betaPower=0) Mode-2 chain whose ONLY moves are the node-time
 * moves, with a fixed-Ne coalescent tree prior × a ROOT-age calibration.  Two claims:
 *
 *   (1) CORRECTED (Heled-Drummond): the calibrated root age recovers the calibration density
 *       EXACTLY — the tree prior's own marginal on the root is divided out, so the root marginal is
 *       the user's lognormal.  Recovered mean/variance/quantiles match the lognormal.
 *   (2) NAIVE (default): the root marginal is instead the PRODUCT lognormal × P_tree,marg (the
 *       double count) — its mean matches the numerically-integrated product density and is pulled
 *       AWAY from the lognormal mean.  (So the correction is doing real work, and the test is not
 *       vacuous.)
 *
 * Mirrors `_stat_timetree_node_age_prior` (same fixed-Ne coalescent, betaPower=0, node ages read
 * off the derived branch lengths at clock rate 1 via onIterStart).
 */
import { makeBranchKey, Node } from '../tree';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { timeTreeMovesTerm } from '../timetree/moves';
import { constantCoalescentTermFixedNe, coalescentRootAgeMarginalProvider, coalescentRootAgeMarginalLogDensity } from '../timetree/coalescent';
import { nodeAgeCalibrationTerm, calibrationLogDensity } from '../timetree/calibration';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

const mk = makeBranchKey;

describe('Mode-2 calibration-density recovery (root-age calibration, betaPower=0)', () => {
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
    const A = id('A'), C = id('C'), P = id('P'), R = id('R');
    const bkCR = mk(C, R);   // branch length = t_R (root age) at clock rate 1

    const Ne = 0.8;
    const family = { kind: 'lognormal' as const, logMean: 0.0, logSd: 0.5 };
    // lognormal(0, 0.5): mean = e^{σ²/2}, var = (e^{σ²}−1)e^{σ²}.
    const sig2 = 0.5 * 0.5;
    const lnMean = Math.exp(sig2 / 2);
    const lnVar = (Math.exp(sig2) - 1) * Math.exp(sig2);

    function seedSlots(): Map<string, StateSlot> {
        return new Map<string, StateSlot>([
            ['tree.nodeTimes', nodeTimesStateSlot(new Map<Node, number>(
                [...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.4 : n === R ? 1.0 : 0]),
            ))],
            ['tree.clockRates', clockRatesStateSlot(new Map([...h0.tree].map(bk => [bk, 1.0])))],
            ['tree.root', rootStateSlot(R)],
        ]);
    }

    async function rootMoments(correction: boolean, total: number, burn: number, seed: number): Promise<{ mean: number; varr: number; qs: number[]; n: number }> {
        const cal = nodeAgeCalibrationTerm({
            taxa: ['A', 'B', 'C'], family,
            treePriorMarginalLogDensity: correction ? coalescentRootAgeMarginalProvider(3, Ne) : undefined,
        });
        let n = 0, sum = 0, sumSq = 0;
        const samples: number[] = [];
        await runMCMC(h0, {
            seed, numIterations: total, params: dnaParams(),
            betaPower: 0,
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            resumeExtra: seedSlots(),
            // ⛔⛔ `electricMonkIndelTarget()` is REQUIRED alongside `betaPower: 0` since
            //    2026-12-16: β is the SUBSTITUTION temperature now, so it zeroes logSub and leaves
            //    logIndel LIVE.  ⚠ EMPTY SEQUENCES DO NOT remove it either — TKF92 still scores the
            //    empty→empty alignment per branch, and that score depends on the BRANCH LENGTH,
            //    i.e. on the very ages/rates this cell recovers.  Turning a model off is not a
            //    tempering question; this is the honest switch (a constant-zero indel factor).
            priorTerms: [electricMonkIndelTarget(), constantCoalescentTermFixedNe(Ne), timeTreeMovesTerm({ logScaleBound: 0.7 }), cal],
            onIterStart: (iter: number, _mt: unknown, current: History) => {
                if (iter < burn) return;
                const tR = current.branchLength.get(bkCR)!;
                n += 1; sum += tR; sumSq += tR * tR;
                if (n % 20 === 0) samples.push(tR);
            },
        } as any);
        samples.sort((a, b) => a - b);
        const q = (p: number): number => samples.length ? samples[Math.min(samples.length - 1, Math.floor(p * samples.length))] : NaN;
        return { mean: sum / n, varr: sumSq / n - (sum / n) ** 2, qs: [q(0.25), q(0.5), q(0.75)], n };
    }

    it('CORRECTED recovers the lognormal calibration density; NAIVE gives the double-counted product', async () => {
        const TOTAL = Number(process.env.CAL_REC_ITERS) || 400_000;
        const BURN = 40_000;

        // (1) corrected: root age ~ lognormal(0, 0.5).
        const corr = await rootMoments(true, TOTAL, BURN, 20260710);
        // lognormal quantiles: exp(μ + σ·z_p), z_{.25}=-0.6745, z_{.5}=0, z_{.75}=0.6745.
        const lnQ = [0.25, 0.5, 0.75].map((p) => Math.exp(0 + 0.5 * ({ 0.25: -0.6745, 0.5: 0, 0.75: 0.6745 } as any)[p]));
        // eslint-disable-next-line no-console
        console.log(`\n=== calibration recovery (CORRECTED): mean=${corr.mean.toFixed(4)} (exp ${lnMean.toFixed(4)}) ` +
            `var=${corr.varr.toFixed(4)} (exp ${lnVar.toFixed(4)}) q=[${corr.qs.map(x => x.toFixed(3))}] (exp [${lnQ.map(x => x.toFixed(3))}]) n=${corr.n} ===`);
        expect(corr.n).toBeGreaterThan(0);
        expect(corr.mean).toBeCloseTo(lnMean, 1);      // |.-1.133| < 0.05
        expect(corr.varr).toBeGreaterThan(0.5 * lnVar);
        expect(corr.varr).toBeLessThan(1.6 * lnVar);
        for (let i = 0; i < 3; i++) expect(Math.abs(corr.qs[i] - lnQ[i])).toBeLessThan(0.12);

        // (2) naive: root marginal ∝ lognormal(t)·P_tree,marg(t) (the double count).  Compute its
        // mean by numerical integration and check the chain matches THAT — and that it differs from
        // the lognormal mean (so the correction is doing real work).
        const naive = await rootMoments(false, Math.floor(TOTAL / 2), Math.floor(BURN / 2), 20260711);
        let Z = 0, m1 = 0;
        const dt = 0.002, tMax = 40;
        for (let t = dt / 2; t < tMax; t += dt) {
            const w = Math.exp(calibrationLogDensity(t, 0, family) + coalescentRootAgeMarginalLogDensity(3, Ne, t));
            if (Number.isFinite(w)) { Z += w * dt; m1 += t * w * dt; }
        }
        const naiveMean = m1 / Z;
        // eslint-disable-next-line no-console
        console.log(`=== calibration recovery (NAIVE): mean=${naive.mean.toFixed(4)} (product-density exp ${naiveMean.toFixed(4)}; ` +
            `lognormal mean ${lnMean.toFixed(4)}) n=${naive.n} ===`);
        expect(naive.mean).toBeCloseTo(naiveMean, 1);              // chain reproduces the product density
        expect(Math.abs(naiveMean - lnMean)).toBeGreaterThan(0.1); // the double count is a real bias
    }, 3600000);
});
