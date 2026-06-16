/**
 * Statistical correctness of the slice engine (`ts/slice.ts`, #93,
 * \secref{slicesample} / \secref{slicesamplemulti}).
 *
 * Slice sampling is an auxiliary-variable Gibbs move: run as a Markov chain it
 * must converge to exp(g).  We validate against analytic targets — a single
 * Gaussian for `sliceSample`, and a 3-sheet Gaussian mixture for
 * `sliceSampleMulti` (marginal sheet probabilities AND within-sheet moments).  A
 * bug in the ported BAli-Phy bracket search / ∝-width shrink would shift these.
 *
 * `_stat_`-prefixed: lives in the slow suite (it is a long Monte-Carlo chain),
 * but it is cheap (Gaussian evaluations) and runs in a few seconds.
 */
import { sliceSample, sliceSampleMulti, SliceSheet } from '../slice';
import { mersenneTwisterRNG } from '../rng';

describe('sliceSample — univariate invariance', () => {
    it('samples N(μ, σ²) with the right mean and variance', () => {
        const mu = 1.3, sigma = 0.8;
        const sheet: SliceSheet = {
            logDensity: (x) => -((x - mu) ** 2) / (2 * sigma * sigma),
        };
        const rng = mersenneTwisterRNG(20260616);
        let x = 0;
        let n = 0, sum = 0, sumSq = 0;
        const burn = 2000;
        const iters = 400000;
        for (let i = 0; i < iters; i++) {
            x = sliceSample(sheet, x, /*w*/ 1.0, /*m*/ 10, rng);
            if (i >= burn) { n++; sum += x; sumSq += x * x; }
        }
        const mean = sum / n;
        const variance = sumSq / n - mean * mean;
        expect(mean).toBeCloseTo(mu, 1);                 // ±0.05
        expect(variance).toBeCloseTo(sigma * sigma, 1);  // ±0.05
    });

    it('respects bounds (truncated normal has the shifted mean)', () => {
        // N(0,1) truncated to [0.5, ∞): density ∝ exp(−x²/2) for x ≥ 0.5.
        const sheet: SliceSheet = {
            logDensity: (x) => (x >= 0.5 ? -(x * x) / 2 : -Infinity),
            lower: 0.5,
            upper: 10,
        };
        const rng = mersenneTwisterRNG(99);
        let x = 1.0;
        let n = 0, sum = 0;
        for (let i = 0; i < 300000; i++) {
            x = sliceSample(sheet, x, 1.0, 10, rng);
            expect(x).toBeGreaterThanOrEqual(0.5);
            if (i >= 2000) { n++; sum += x; }
        }
        // E[X | X≥0.5] for N(0,1) = φ(0.5)/(1−Φ(0.5)) = 0.3521/0.3085 ≈ 1.141.
        expect(sum / n).toBeCloseTo(1.141, 1);
    });
});

describe('sliceSampleMulti — joint (sheet, coordinate) invariance', () => {
    it('recovers the analytic sheet marginals and within-sheet moments', () => {
        // Three Gaussian sheets g_k(x) = a_k − (x−μ_k)²/(2σ²), σ=1.
        // Joint P(k,x) ∝ exp(g_k(x)); marginal P(k) ∝ exp(a_k)·σ·√(2π).
        const mu = [-2, 0, 2];
        const sigma = 1.0;
        const a = [0, Math.log(2), Math.log(0.5)];   // relative masses 1 : 2 : 0.5
        const sheets: SliceSheet[] = mu.map((m, k) => ({
            logDensity: (x: number) => a[k] - ((x - m) ** 2) / (2 * sigma * sigma),
            lower: -20,
            upper: 20,
        }));
        const massRaw = a.map((ak) => Math.exp(ak));   // σ√(2π) common → cancels
        const massTot = massRaw.reduce((s, v) => s + v, 0);
        const pAnalytic = massRaw.map((v) => v / massTot);

        const rng = mersenneTwisterRNG(20260616);
        let curSheet = 0;
        const curX = mu.slice();   // per-sheet carried coordinate; seed = the mode

        const visits = [0, 0, 0];
        const sums = [0, 0, 0];
        const sumSq = [0, 0, 0];
        let n = 0;
        const burn = 5000;
        const iters = 600000;
        for (let i = 0; i < iters; i++) {
            // home = current sheet at its live coordinate; others seeded at their mode.
            const X0 = curX.slice();
            const res = sliceSampleMulti(sheets, curSheet, X0, /*w*/ 1.0, /*m*/ 10, /*maxEvals*/ 64, rng);
            curSheet = res.sheet;
            curX[res.sheet] = res.x;
            if (i >= burn) {
                visits[curSheet]++;
                sums[curSheet] += res.x;
                sumSq[curSheet] += res.x * res.x;
                n++;
            }
        }

        const pEmp = visits.map((v) => v / n);
        // Sheet marginals.
        for (let k = 0; k < 3; k++) expect(pEmp[k]).toBeCloseTo(pAnalytic[k], 1);
        // Within-sheet moments.
        for (let k = 0; k < 3; k++) {
            const mean = sums[k] / visits[k];
            const variance = sumSq[k] / visits[k] - mean * mean;
            expect(mean).toBeCloseTo(mu[k], 1);
            expect(variance).toBeCloseTo(sigma * sigma, 1);
        }
    });

    it('a budget that starves the bracket search never biases (only loses efficiency)', () => {
        // Same target, maxEvals=1 ⇒ no non-home sheet is ever searched (every move
        // either stays on the home sheet or re-positions within it).  The chain is
        // reducible across sheets here, but EACH sheet's within-sheet marginal must
        // still be exactly N(μ_k, 1) — capping must not distort the home draw.
        const mu = 0.7, sigma = 1.0;
        const sheets: SliceSheet[] = [{
            logDensity: (x: number) => -((x - mu) ** 2) / (2 * sigma * sigma),
            lower: -20, upper: 20,
        }, {
            logDensity: (x: number) => -((x - 5) ** 2) / 2, lower: -20, upper: 20,
        }];
        const rng = mersenneTwisterRNG(7);
        let x = mu;
        let n = 0, sum = 0, sumSq = 0;
        for (let i = 0; i < 300000; i++) {
            const res = sliceSampleMulti(sheets, 0, [x, 5], 1.0, 10, /*maxEvals*/ 1, rng);
            expect(res.sheet).toBe(0);   // never escapes home with a 1-eval budget
            x = res.x;
            if (i >= 2000) { n++; sum += x; sumSq += x * x; }
        }
        const mean = sum / n;
        expect(mean).toBeCloseTo(mu, 1);
        expect(sumSq / n - mean * mean).toBeCloseTo(sigma * sigma, 1);
    });
});
