/**
 * Detailed-balance / correctness of the logNormal-MULTIPLIER pendant proposal used by
 * reattachMTM (`ℓ' = ℓ·exp(σ·N(0,1))`), which replaced the fixed-rate `Exp(rate)` draw whose
 * `rate` was a run constant derived from the INITIAL branch lengths (and so drifted on resume;
 * 2026-07-14).  This pins the proposal MATH in isolation:
 *   (1) the density integrates to 1 (it is a proper probability density in the target length);
 *   (2) the inversion symmetry that makes the reattach home/reverse weight DB-correct
 *       (`logDensity(a,b) − logDensity(b,a) = −log a + log b`, i.e. exactly the multiplier Jacobian);
 *   (3) a Metropolis chain using ONLY this proposal + its Hastings ratio recovers a known target
 *       (Gamma) — the decisive detailed-balance check for the sample/density/Jacobian together.
 * The reattach-move INTEGRATION (that these are wired per-direction with the right source) is
 * covered by the exact 'inherited' reduction (Gate 1 of _stat_db_reattach_mtm) + the flux gate.
 */
import { logNormalMultiplierSample, logNormalMultiplierLogDensity } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

describe('logNormal-multiplier pendant proposal', () => {
    it('density integrates to 1 over the target length (proper density)', () => {
        // ∫₀^∞ q(t | source) dt = 1.  Integrate on a log grid (dt = t·dlog) for a few sources/σ.
        for (const [source, sigma] of [[1, 1], [0.4, 0.75], [3, 0.5]] as [number, number][]) {
            let integral = 0;
            const dlog = 0.002;
            for (let lg = -12; lg <= 12; lg += dlog) {
                const t = source * Math.exp(lg);
                integral += Math.exp(logNormalMultiplierLogDensity(t, source, sigma)) * t * dlog;
            }
            expect(integral).toBeCloseTo(1, 3);
        }
    });

    it('inversion symmetry ⇒ the Hastings ratio is exactly the multiplier Jacobian', () => {
        // logDensity(a,b) − logDensity(b,a) = −log a + log b  (the squared-log terms cancel).
        // This is why the reattach reverse (home) weight — which evaluates the density with the
        // proposed-state pendant as source — yields exactly the `−log ℓ` Jacobian and DB holds.
        for (const [a, b, sigma] of [[2, 1, 1], [0.3, 1.7, 0.6], [5, 4, 0.9]] as [number, number, number][]) {
            const diff = logNormalMultiplierLogDensity(a, b, sigma) - logNormalMultiplierLogDensity(b, a, sigma);
            expect(diff).toBeCloseTo(-Math.log(a) + Math.log(b), 12);
        }
    });

    it('non-positive length is out of support (−∞)', () => {
        expect(logNormalMultiplierLogDensity(0, 1, 1)).toBe(-Infinity);
        expect(logNormalMultiplierLogDensity(1, 0, 1)).toBe(-Infinity);
        expect(logNormalMultiplierLogDensity(-0.5, 1, 1)).toBe(-Infinity);
    });

    it('Metropolis chain with the multiplier proposal recovers a Gamma target (DB)', () => {
        // Target Gamma(shape k, rate b): mean k/b, var k/b².  Accept with the multiplier Hastings:
        //   logHR = [logπ(x') − logπ(x)] + [logDensity(x | x') − logDensity(x' | x)].
        const logGamma = (x: number, k: number, b: number): number => (x > 0 ? (k - 1) * Math.log(x) - b * x : -Infinity);
        for (const [k, b] of [[2, 1], [3, 2]] as [number, number][]) {
            const rng = mersenneTwisterRNG(20260714);
            const sigma = 1.0;
            let x = k / b, sum = 0, sum2 = 0;
            const N = 200000;
            for (let i = 0; i < N; i++) {
                const xp = logNormalMultiplierSample(rng, x, sigma);
                const logHR = (logGamma(xp, k, b) - logGamma(x, k, b))
                    + (logNormalMultiplierLogDensity(x, xp, sigma) - logNormalMultiplierLogDensity(xp, x, sigma));
                if (Math.log(rng()) < logHR) x = xp;
                sum += x; sum2 += x * x;
            }
            const mean = sum / N, varr = sum2 / N - mean * mean;
            expect(mean).toBeCloseTo(k / b, 1);         // within ~0.05 of the exact mean
            expect(varr).toBeCloseTo(k / (b * b), 1);   // within ~0.05 of the exact variance
        }
    });
});
