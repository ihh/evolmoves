/**
 * F2.8 Inc 3 — the cross-family global-parameter Metropolis step.
 *
 * `globalMetropolisStep` resamples the shared global parameters with all
 * families' histories/local state fixed, accepting over
 *   Σ_f [LL_f(prop) − LL_f(cur)] + [globalPrior(prop) − globalPrior(cur)] + logHR
 * — the eq:linkage-target ratio differenced in the global block, with the shared
 * prior counted ONCE.
 *
 * Two gates:
 *  (1) deterministic — the acceptance log-ratio equals the counted-ONCE formula
 *      (and is distinguishable from the F×-counted value), plus accept/reject/null.
 *  (2) exact-oracle DB — on a discrete-grid global parameter with an injected,
 *      tractable per-family likelihood + prior, a long chain's empirical
 *      distribution matches the EXACT posterior π(θ) ∝ exp(Σ_f LL_f(θ)+prior(θ))
 *      to the MC floor, AND is clearly distinguishable from the posterior a
 *      prior-counted-twice (buggy) kernel would target.  This is where "counted
 *      once" is empirically validated.
 */
import { globalMetropolisStep, GlobalMoveTarget } from '../multifamily-mcmc';
import { StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const gExtra = (theta: number): Map<string, StateSlot> =>
    new Map([['theta', { kind: 'RealArray', value: [theta] }]]);
const getTheta = (g: Map<string, StateSlot>): number => (g.get('theta')!.value as number[])[0];

function makeTarget(
    famLL: (theta: number) => number[],
    prior: (theta: number) => number,
): GlobalMoveTarget {
    return {
        familyDataLogLik: (g) => famLL(getTheta(g)),
        globalLogPrior: (g) => prior(getTheta(g)),
    };
}

describe('globalMetropolisStep — acceptance formula (counted once)', () => {
    // F=2 families. ΔLL = (11-10)+(21-20) = 2. ΔglobalPrior = prior(1)-prior(0).
    const famLL = (theta: number) => [10 + theta, 20 + theta];

    test('logAccept = ΣΔLL + ΔglobalPrior (ONCE), not + F·ΔglobalPrior', async () => {
        const target = makeTarget(famLL, (theta) => -2 * theta); // prior(0)=0, prior(1)=-2
        const cur = gExtra(0);
        const currentLL = famLL(0); // [10, 20]
        const res = await globalMetropolisStep(
            () => 0.5, cur, currentLL, { proposed: gExtra(1), logHR: 0 }, target,
        );
        // counted once: 2 + (-2) = 0.  counted twice would be 2 + 2*(-2) = -2.
        expect(res.logAccept).toBeCloseTo(0, 12);
        expect(res.logAccept).not.toBeCloseTo(-2, 6);
        // logAccept = 0 ⇒ log(0.5) = -0.69 < 0 ⇒ accept; cache updated to proposed.
        expect(res.accepted).toBe(true);
        expect(getTheta(res.globalExtra)).toBe(1);
        expect(res.currentLL).toEqual([11, 21]);
    });

    test('logHR enters once; symmetric (logHR=0) vs biased', async () => {
        const target = makeTarget(famLL, () => 0); // flat prior
        const res = await globalMetropolisStep(
            () => 0.5, gExtra(0), famLL(0), { proposed: gExtra(1), logHR: -0.7 }, target,
        );
        // ΣΔLL = 2, ΔPrior = 0, logHR = -0.7 ⇒ 1.3
        expect(res.logAccept).toBeCloseTo(1.3, 12);
    });

    test('reject leaves global + cache unchanged; null proposal auto-rejects', async () => {
        const target = makeTarget(famLL, (theta) => -10 * theta); // strongly disfavours theta=1
        const cur = gExtra(0);
        const rej = await globalMetropolisStep(
            () => 0.5, cur, famLL(0), { proposed: gExtra(1), logHR: 0 }, target,
        );
        expect(rej.logAccept).toBeCloseTo(2 - 10, 12); // -8
        expect(rej.accepted).toBe(false);
        expect(rej.globalExtra).toBe(cur);
        expect(rej.currentLL).toEqual([10, 20]);

        const nul = await globalMetropolisStep(() => 0.0001, cur, famLL(0), null, target);
        expect(nul.accepted).toBe(false);
        expect(nul.logAccept).toBe(-Infinity);
    });

    test('family-count mismatch throws', async () => {
        const target = makeTarget((theta) => [theta], () => 0); // returns 1 value
        await expect(
            globalMetropolisStep(() => 0.5, gExtra(0), [0, 0], { proposed: gExtra(1), logHR: 0 }, target),
        ).rejects.toThrow(/familyDataLogLik returned/);
    });
});

describe('globalMetropolisStep — exact-oracle detailed-balance gate', () => {
    test('chain matches the EXACT posterior (prior counted once) and is distinguishable from the prior-counted-twice posterior', async () => {
        const G = 21; // grid theta ∈ {0..20}
        const F = 2;
        // Injected per-family data log-likelihoods: family 0 peaks at 6, family 1 at 14.
        const llF = (theta: number, peak: number) => -0.5 * ((theta - peak) / 4) ** 2;
        const famLL = (theta: number) => [llF(theta, 6), llF(theta, 14)];
        // Informative shared prior, pulling toward theta=3.
        const prior = (theta: number) => -0.5 * ((theta - 3) / 5) ** 2;
        const target = makeTarget(famLL, prior);

        // Exact posteriors over the grid (correct = prior once; buggy = prior x F).
        const softmaxGrid = (logw: number[]) => {
            const m = Math.max(...logw);
            const w = logw.map((x) => Math.exp(x - m));
            const Z = w.reduce((a, b) => a + b, 0);
            return w.map((x) => x / Z);
        };
        const sumFam = (theta: number) => famLL(theta).reduce((a, b) => a + b, 0);
        const exactCorrect = softmaxGrid([...Array(G).keys()].map((t) => sumFam(t) + prior(t)));
        const exactBuggy = softmaxGrid([...Array(G).keys()].map((t) => sumFam(t) + F * prior(t)));
        const tv = (p: number[], q: number[]) => 0.5 * p.reduce((a, x, i) => a + Math.abs(x - q[i]), 0);
        // Sanity: the two oracles genuinely differ, so the gate can tell them apart.
        expect(tv(exactCorrect, exactBuggy)).toBeGreaterThan(0.1);

        // Run the chain: symmetric ±1 random walk on the grid (out-of-bounds ⇒ null ⇒ stay).
        const rng = mersenneTwisterRNG(20260629);
        const STEPS = 80000;
        const BURN = 5000;
        const counts = new Array<number>(G).fill(0);
        let theta = 10;
        let curLL = famLL(theta);
        for (let s = 0; s < STEPS; s++) {
            const step = rng() < 0.5 ? -1 : 1;
            const cand = theta + step;
            const proposal = cand < 0 || cand >= G ? null : { proposed: gExtra(cand), logHR: 0 };
            const res = await globalMetropolisStep(rng, gExtra(theta), curLL, proposal, target);
            if (res.accepted) { theta = getTheta(res.globalExtra); curLL = res.currentLL; }
            if (s >= BURN) counts[theta]++;
        }
        const total = STEPS - BURN;
        const emp = counts.map((c) => c / total);

        const tvCorrect = tv(emp, exactCorrect);
        const tvBuggy = tv(emp, exactBuggy);
        // The chain samples the COUNTED-ONCE posterior to the MC floor...
        expect(tvCorrect).toBeLessThan(0.04);
        // ...and is clearly farther from the prior-counted-twice posterior.
        expect(tvBuggy).toBeGreaterThan(0.1);
        expect(tvCorrect).toBeLessThan(tvBuggy);
    });
});
