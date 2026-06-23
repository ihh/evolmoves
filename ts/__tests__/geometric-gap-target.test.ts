/**
 * #157: the mixture-of-geometrics gap-length INDEL target (ts/geometric-gap-target.ts)
 * — the worked example for the generalised PluggableFinalTarget (independent
 * sub/indel halves + target-owned state + operators + live `extra` threading).
 *
 * Coverage:
 *   1. historyGapLengths — gap-run extraction on hand fixtures.
 *   2. gapMixtureLogL    — the C=1 closed form and the C=2 mixture, vs hand calc.
 *   3. Composition       — the indel-only override RESPONDS to its owned slot
 *                          (read via boundExtra) and leaves the substitution
 *                          factor untouched (independent halves).
 *   4. DB / conjugacy    — a term-op-ONLY chain (only the target's owned-state
 *                          operator fires) samples q from the EXACT analytic
 *                          posterior Beta(a+G, b+S−G).  This is the detailed-
 *                          balance check that the owned-state operator + the
 *                          extra-threaded override are correct together.
 */
import { makeGeometricGapTarget, historyGapLengths, gapMixtureLogL } from '../geometric-gap-target';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
import { runReplicaMCMC } from '../replica-mcmc';
import { SimulateHistory } from '../simulator';
import { parseNewick, makeBranchKey } from '../tree';
import { PairwiseAlignment } from '../pairalign';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { TKF92Params } from '../tkf';
import { History } from '../history';

const SLOT = 'geomgap.params';

function dnaParams(lambda = 0.1, mu = 0.13, r = 0.6): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const rate = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.25);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda, mu, r } };
}

// seed 9 yields a rich gap-length spread [1,2,2,2,3,3,3,4] (G=8, S=20), so the
// conjugate posterior Beta(a+G, b+S−G) exercises BOTH the q and (1−q) data terms.
function gappyHistory(params: TKF92Params, seed = 9): History {
    const { tree, branchLengths, nodeNames } = parseNewick('((A:0.5,B:0.5):0.3,(C:0.5,D:0.5):0.3)R:0;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
    return SimulateHistory(mersenneTwisterRNG(seed), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, params, 200);
}

const mean = (xs: number[]): number => xs.reduce((s, x) => s + x, 0) / xs.length;
const variance = (xs: number[]): number => {
    const m = mean(xs);
    return xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length;
};

describe('#157 geometric-gap indel target', () => {
    it('historyGapLengths extracts maximal gap runs (interior + terminal)', () => {
        // ancestor len 3, descendant len 5, matches (0↔1),(2↔4):
        //   leading insertion of length 1, then a deletion of length 1 and an
        //   insertion of length 2 between the two matched columns.
        const h1 = {
            pairwise: new Map([[makeBranchKey(0, 1), new PairwiseAlignment([[0, 1], [2, 4]], 3, 5)]]),
            seqLen: new Map([[0, 3], [1, 5]]),
        } as unknown as History;
        expect(historyGapLengths(h1).sort()).toEqual([1, 1, 2]);

        // single match (0↔0) with ancestor len 2 / descendant len 3 ⇒ a terminal
        // deletion of length 1 and a terminal insertion of length 2.
        const h2 = {
            pairwise: new Map([[makeBranchKey(0, 1), new PairwiseAlignment([[0, 0]], 2, 3)]]),
            seqLen: new Map([[0, 2], [1, 3]]),
        } as unknown as History;
        expect(historyGapLengths(h2).sort()).toEqual([1, 2]);
    });

    it('gapMixtureLogL: C=1 closed form and C=2 mixture match a hand computation', () => {
        // C=1: G·log q + (S−G)·log(1−q), G=3, S=4.
        const l1 = gapMixtureLogL([1, 1, 2], [0.3], 1);
        expect(l1).toBeCloseTo(3 * Math.log(0.3) + 1 * Math.log(0.7), 12);

        // C=2: per gap, log[w·q1·(1−q1)^{ℓ−1} + (1−w)·q2·(1−q2)^{ℓ−1}].
        const w = 0.4, q1 = 0.3, q2 = 0.6;
        const p1 = w * q1 + (1 - w) * q2;                       // ℓ=1
        const p2 = w * q1 * (1 - q1) + (1 - w) * q2 * (1 - q2);  // ℓ=2
        const l2 = gapMixtureLogL([1, 2], [w, q1, q2], 2);
        expect(l2).toBeCloseTo(Math.log(p1) + Math.log(p2), 12);

        // out-of-support params ⇒ −Infinity.
        expect(gapMixtureLogL([1], [1.5], 1)).toBe(-Infinity);
    });

    it('indel-only override responds to its owned slot and leaves substitution untouched', async () => {
        const params = dnaParams();
        const h = gappyHistory(params);
        const lengths = historyGapLengths(h);
        expect(lengths.length).toBeGreaterThan(0);   // fixture really has gaps
        const target = makeGeometricGapTarget({ components: 1 });
        const compFor = (q: number) => makeTargetLogLikelihoodComponents(params, {
            finalTarget: target,
            boundExtra: new Map([[SLOT, { kind: 'RealArray', value: [q] }]]),
        })(h);
        const A = await compFor(0.3);
        const B = await compFor(0.7);
        // Substitution factor is base TKF92 ⇒ identical across the two q values.
        expect(A.logSub).toBe(B.logSub);
        // Indel factor is the override, reads q from boundExtra ⇒ differs, and
        // equals the model evaluated at that q.
        expect(A.logIndel).not.toBe(B.logIndel);
        expect(A.logIndel).toBeCloseTo(gapMixtureLogL(lengths, [0.3], 1), 10);
        expect(B.logIndel).toBeCloseTo(gapMixtureLogL(lengths, [0.7], 1), 10);
    });

    it('DB/conjugacy: a term-op-only chain samples q ~ Beta(a+G, b+S−G)', async () => {
        const params = dnaParams();
        const h = gappyHistory(params);
        const lengths = historyGapLengths(h);
        const G = lengths.length;
        const S = lengths.reduce((s, l) => s + l, 0);
        expect(G).toBeGreaterThan(0);

        const a = 2, b = 2;
        const target = makeGeometricGapTarget({ components: 1, betaA: a, betaB: b, init: [0.5], qSigma: 0.5 });

        const BURN = 2000, ITERS = 12000;
        const samples: number[] = [];
        await runMCMC(h, {
            seed: 314159, numIterations: ITERS, thinning: 1, burnIn: BURN,
            params,
            moveWeights: { alignSubtree: 0, pruneGraft: 0, pruneGraftAlign: 0 },
            subtreeExpansionProb: 0.5, bandWidth: Infinity,
            finalTarget: target,
            recordSampledHistories: false,
            onSampleState: (_c: unknown, extra: Map<string, { value: unknown }>, iter: number) => {
                if (iter >= BURN) samples.push((extra.get(SLOT)!.value as number[])[0]);
            },
        } as any);

        // Exact conditional posterior (history fixed): q ∝ q^{a+G−1}(1−q)^{b+S−G−1}.
        const alpha = a + G, beta = b + (S - G);
        const meanT = alpha / (alpha + beta);
        const varT = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1));
        const meanS = mean(samples), varS = variance(samples);
        // eslint-disable-next-line no-console
        console.log(`geomgap DB: G=${G} S=${S} → Beta(${alpha},${beta})  mean ${meanS.toFixed(4)} vs ${meanT.toFixed(4)}  var ${varS.toExponential(2)} vs ${varT.toExponential(2)}`);
        expect(samples.length).toBeGreaterThan(8000);
        // MC tolerances (base substitution cancels in the accept ratio ⇒ the target
        // is EXACTLY Beta(a+G,b+S−G); a wrong Jacobian/override would shift the mean
        // by O(0.1), far beyond these bands).
        expect(Math.abs(meanS - meanT)).toBeLessThan(0.01);
        expect(Math.abs(varS - varT) / varT).toBeLessThan(0.2);  // variance within 20%
    }, 60_000);

    it('#160: owned-state target runs on a serial replica (guard gone) + state PERSISTS across blocks', async () => {
        const params = dnaParams();
        const h = gappyHistory(params);   // G=8, S=20
        // Strong Beta(40,4) prior (mean 0.91) ⇒ posterior ~Beta(48,16), mean ~0.75,
        // FAR from the init 0.5.  swapInterval=5 ⇒ ~5-step blocks: a SINGLE block
        // from 0.5 cannot reach the posterior, so the cold rung only gets there if
        // the owned q PERSISTS across blocks (and rides swaps) rather than resetting
        // to init each block.  History moves OFF ⇒ q is the only sampled quantity.
        const target = makeGeometricGapTarget({ components: 1, betaA: 40, betaB: 4, init: [0.5], qSigma: 0.5 });
        const res = await runReplicaMCMC(h, {
            seed: 4242, numIterations: 1600, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0 } as any,
            subtreeExpansionProb: 0.5, bandWidth: Infinity, thinning: 1, burnIn: 0,
            temperatures: { sub: [1, 1.4], indel: [1, 1.4] }, swapInterval: 5,
            finalTarget: target,
        } as any);
        // Guard removed ⇒ the run completes; the swap criterion evaluated the
        // override against each rung's bound extra ⇒ finite cold log-Ls.
        expect(res.coldTrace.logLikelihood.length).toBeGreaterThan(0);
        for (const ll of res.coldTrace.logLikelihood) expect(Number.isFinite(ll)).toBe(true);
        // The cold (T=1) rung owns the geomgap slot and sampled it to its posterior.
        const q = (res.finalChainExtras[0]!.get('geomgap.params')!.value as number[])[0];
        // eslint-disable-next-line no-console
        console.log(`#160 replica cold q = ${q.toFixed(3)} (init 0.5, posterior mean ~0.75)`);
        expect(q).toBeGreaterThan(0.65);   // persisted toward the posterior, not stuck near 0.5
        expect(q).toBeLessThan(1);
        expect(res.swapStats[0].proposed).toBeGreaterThan(0);
    }, 60_000);
});
