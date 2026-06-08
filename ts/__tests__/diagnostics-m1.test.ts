/**
 * M1 convergence-diagnostic upgrades (Vats & Knudson R̂_L, lugsail ESS, Geweke,
 * auto-burn-in, distance-trace ESS) — validated on synthetic traces with known
 * properties.  Fixture-based validation (converged DNA κ=0.98 vs non-converged
 * bimodal) is a separate, longer check; this pins the estimators' behaviour.
 */
import { seededRNG } from '../rng';
import {
    vatsKnudsonRHat, lugsailESS, lugsailBatchMeansVariance,
    geweke, autoBurnIn, effectiveSampleSize,
} from '../diagnostics';

/** Box–Muller standard normal from a [0,1) RNG. */
function gaussianStream(rng: () => number): () => number {
    return () => {
        const u1 = Math.max(rng(), 1e-12), u2 = rng();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
}
function whiteNoise(n: number, seed: number, mean = 0): number[] {
    const g = gaussianStream(seededRNG(seed));
    return Array.from({ length: n }, () => mean + g());
}
/** Stationary AR(1): x_t = ρ x_{t-1} + √(1−ρ²) ε_t (unit marginal variance). */
function ar1(n: number, rho: number, seed: number): number[] {
    const g = gaussianStream(seededRNG(seed));
    const out: number[] = []; let x = g();
    const s = Math.sqrt(1 - rho * rho);
    for (let i = 0; i < n; i++) { x = rho * x + s * g(); out.push(x); }
    return out;
}

const N = 2000;

describe('M1 diagnostics: Vats–Knudson R̂_L + lugsail ESS', () => {
    it('white noise: R̂ ≈ 1 (multi-chain and single-chain)', () => {
        const a = whiteNoise(N, 1), b = whiteNoise(N, 2);
        expect(vatsKnudsonRHat([a, b])).toBeGreaterThan(0.95);
        expect(vatsKnudsonRHat([a, b])).toBeLessThan(1.06);
        expect(vatsKnudsonRHat([a])).toBeLessThan(1.06);       // single-chain capable
    });

    it('white noise: lugsail ESS ≈ N (iid ⇒ τ̂²_L ≈ s²)', () => {
        const ess = lugsailESS([whiteNoise(N, 3)]);
        expect(ess).toBeGreaterThan(0.4 * N);
        expect(ess).toBeLessThan(3.0 * N);   // lugsail is a noisy ESS estimator for iid
    });

    it('AR(1) ρ=0.9: ESS ≪ N and consistent with Geyer ESS', () => {
        const x = ar1(N, 0.9, 4);
        const essLug = lugsailESS([x]);
        const essGeyer = effectiveSampleSize(x);
        expect(essLug).toBeLessThan(0.3 * N);                  // IACT≈19 ⇒ ESS≈100
        // same order of magnitude as the independent Geyer estimator
        expect(essLug).toBeGreaterThan(0.2 * essGeyer);
        expect(essLug).toBeLessThan(5 * essGeyer);
        // two independent stationary AR(1) chains still calibrate (R̂≈1)
        expect(vatsKnudsonRHat([x, ar1(N, 0.9, 5)])).toBeLessThan(1.1);
    });

    it('two non-mixed modes: flagged at the VK threshold (≈1.01), ESS tiny', () => {
        const a = whiteNoise(N, 6, 0), b = whiteNoise(N, 7, 5);  // means 0 vs 5
        // R̂_L ≈ √(1 + m/ESS): with m=2 and a tiny ESS this is only ≈1.1, NOT >1.5
        // — but the VK termination threshold is ≈1.01, so 1.1 IS "non-converged".
        expect(vatsKnudsonRHat([a, b])).toBeGreaterThan(1.05);
        expect(lugsailESS([a, b])).toBeLessThan(0.05 * N);       // chains barely inform the target
    });

    it('lugsail variance is finite and positive on a real trace', () => {
        const v = lugsailBatchMeansVariance([ar1(N, 0.7, 8)]);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThan(0);
    });
});

describe('M1 diagnostics: Geweke + auto-burn-in', () => {
    it('stationary trace: Geweke does not flag', () => {
        expect(geweke(whiteNoise(N, 9)).stationary).toBe(true);
    });

    it('trending trace: Geweke flags non-stationarity', () => {
        const drift = whiteNoise(N, 10).map((x, i) => x + (5 * i) / N); // linear drift 0→5
        const g = geweke(drift);
        expect(g.stationary).toBe(false);
        expect(Math.abs(g.z)).toBeGreaterThan(2);
    });

    it('auto-burn-in: finds a cut for a burn-in-then-stationary trace', () => {
        // first 30% ramps 5→0, then stationary white noise around 0
        const burn = Math.floor(N * 0.3);
        const tail = whiteNoise(N - burn, 11, 0);
        const ramp = Array.from({ length: burn }, (_, i) => 5 * (1 - i / burn) + 0.3 * Math.cos(i));
        const trace = [...ramp, ...tail];
        const r = autoBurnIn(trace);
        expect(r.stationary).toBe(true);
        expect(r.burnIn).toBeGreaterThan(0);
        expect(r.burnIn).toBeLessThan(N * 0.55);
        // the chosen suffix is itself Geweke-stationary
        expect(geweke(trace.slice(r.burnIn)).stationary).toBe(true);
    });

    it('auto-burn-in: burn-in 0 for an already-stationary trace', () => {
        expect(autoBurnIn(whiteNoise(N, 12)).burnIn).toBe(0);
    });
});
